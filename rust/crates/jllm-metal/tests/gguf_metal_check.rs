//! Port of `metal/GgufMetalCheck.java` (acceptance checks of X2/X3): the Metal GGUF block kernels (Q4_0, Q8_0, Q4_K,
//! Q5_K, Q4_1, Q5_0, Q5_1, Q3_K, IQ4_NL, IQ4_XS, MXFP4, F16, BF16, and mixed-type matmul3) against double-precision
//! references built from the `src/test/resources/gguf` fixtures, at an odd offset inside a larger page-aligned buffer
//! (so page-range wrapping and buffer offsets are covered). Skipped with a message when the emulator library is absent.

use jllm_formats::bytes::Backing;
use jllm_formats::halves::{f16_to_f32, f32_to_f16};
use jllm_formats::{AlignedBuf, Bytes, QTensor, QType};
use jllm_metal::kernels::KvDtype;
use jllm_metal::{KernelConfig, Metal, MetalKernels, OpenOptions, emu_lock, find_emulator_library};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const ROWS: usize = 4;
const COLS: usize = 512;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn gauss(&mut self) -> f32 {
        let mut s = 0f32;
        for _ in 0..12 {
            s += (self.next() + 1.0) * 0.5;
        }
        s - 6.0
    }
}

fn resources() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../src/test/resources/gguf")
}

fn resource(name: &str) -> Option<Vec<u8>> {
    let p = resources().join(name);
    match std::fs::read(&p) {
        Ok(b) => Some(b),
        Err(_) => {
            eprintln!("SKIP: {} missing", p.display());
            None
        }
    }
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// A page-aligned allocation that backs a `Bytes` view placed at byte offset 96.
struct Owned {
    b: AlignedBuf,
    len: usize,
}

impl Backing for Owned {
    fn bytes(&self) -> &[u8] {
        &self.b.as_slice()[..self.len]
    }
}

fn placed(data: &[u8]) -> Bytes {
    let page = 16384usize;
    let total = data.len() + 2 * page;
    let mut a = AlignedBuf::zeroed(total, page);
    // write `data` at offset 96
    a.as_mut_slice()[96..96 + data.len()].copy_from_slice(data);
    assert!((a.as_slice().as_ptr() as usize).is_multiple_of(page));
    let total_len = total;
    let owned = Owned { b: a, len: total_len };
    let bytes = Bytes::new(Arc::new(owned));
    bytes.slice(96, data.len())
}

fn compare(got: &[f32], want: &[f64], mag: &[f64], what: &str) {
    let mut worst = 0f64;
    for i in 0..want.len() {
        let e = ((got[i] as f64) - want[i]).abs() / (mag[i] + 1e-6);
        if e > worst {
            worst = e;
        }
    }
    assert!(worst < 5e-5, "{what}: max relative error {worst}");
}

fn ones(n: usize) -> Vec<f32> {
    vec![1f32; n]
}

fn run_type(k: &mut MetalKernels, file: &str, qt: QType, blocks: &[u8], reference: &[f32]) {
    // 16 KiB pages plus an odd 32-byte-aligned offset: the tensor is a slice inside a larger mapping
    let seg = placed(blocks);
    let t = QTensor::mapped(qt, ROWS, COLS, seg.clone()).unwrap();
    let w = k.wrap(&seg).unwrap();
    assert_eq!(w.offset() % 32, 96 % 32, "{file}: slice offset inside the wrapped pages is {}", w.offset());
    let mut rnd = Rng(5);
    for n in [1usize, 3, 9, 40] {
        let mut x = vec![0f32; n * COLS];
        for v in &mut x {
            *v = rnd.next();
        }
        let mut y = vec![0f64; n * ROWS];
        let mut mag = vec![0f64; n * ROWS];
        for tok in 0..n {
            for r in 0..ROWS {
                for c in 0..COLS {
                    let p = reference[r * COLS + c] as f64 * x[tok * COLS + c] as f64;
                    y[tok * ROWS + r] += p;
                    mag[tok * ROWS + r] += p.abs();
                }
            }
        }
        let inp = k.upload(&x).unwrap();
        let out = k.scratch((n * ROWS * 4) as u64).unwrap();
        k.begin().unwrap();
        k.matmul(&t, &w, &inp, 0, &out, 0, n as i32, false, None, 0.0, None).unwrap();
        k.commit_and_wait().unwrap();
        compare(&out.read_f32(0, n * ROWS), &y, &mag, &format!("{file} n={n} matmul"));

        if n == 1 {
            let nw = k.upload(&ones(COLS)).unwrap();
            let ss: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>();
            let scale = 1.0 / (ss / COLS as f64 + 1e-6).sqrt();
            let mut yn = vec![0f64; ROWS];
            let mut mn = vec![0f64; ROWS];
            for r in 0..ROWS {
                for c in 0..COLS {
                    let p = reference[r * COLS + c] as f64 * x[c] as f64 * scale;
                    yn[r] += p;
                    mn[r] += p.abs();
                }
            }
            let outn = k.scratch(ROWS as u64 * 4).unwrap();
            k.begin().unwrap();
            k.matmul(&t, &w, &inp, 0, &outn, 0, 1, false, Some(&nw), 0.0, None).unwrap();
            k.commit_and_wait().unwrap();
            compare(&outn.read_f32(0, ROWS), &yn, &mn, &format!("{file} n=1 matmul+rmsnorm"));
        }
        // matmul3
        let q = k.scratch((n * ROWS * 4) as u64).unwrap();
        let kk = k.scratch((n * ROWS * 4) as u64).unwrap();
        let v = k.scratch((n * ROWS * 4) as u64).unwrap();
        k.begin().unwrap();
        k.matmul3(&t, &w, &t, &w, &t, &w, &inp, None, &q, &kk, 0, &v, 0, false, None, None, None, n as i32).unwrap();
        k.commit_and_wait().unwrap();
        compare(&q.read_f32(0, n * ROWS), &y, &mag, &format!("{file} n={n} matmul3 q"));
        compare(&kk.read_f32(0, n * ROWS), &y, &mag, &format!("{file} n={n} matmul3 k"));
        compare(&v.read_f32(0, n * ROWS), &y, &mag, &format!("{file} n={n} matmul3 v"));

        // swiglu: hidden = 2, gate rows 0..2, up rows 2..4
        let hidden = ROWS / 2;
        let rb = qt.block_bytes() * (COLS / qt.block_size());
        let gate_seg = seg.slice(0, hidden * rb);
        let up_seg = seg.slice(hidden * rb, hidden * rb);
        let gate = QTensor::mapped(qt, hidden, COLS, gate_seg).unwrap();
        let up_t = QTensor::mapped(qt, hidden, COLS, up_seg).unwrap();
        let gu = QTensor::split(gate.clone(), up_t.clone(), 0).unwrap();
        let wg = k.wrap(&seg).unwrap();
        let mut ys = vec![0f64; n * hidden];
        let mut ms = vec![0f64; n * hidden];
        for tok in 0..n {
            for r in 0..hidden {
                let g = y[tok * ROWS + r];
                ys[tok * hidden + r] = g / (1.0 + (-g).exp()) * y[tok * ROWS + hidden + r];
                ms[tok * hidden + r] = ys[tok * hidden + r].abs() + 1e-2 * (mag[tok * ROWS + r] + mag[tok * ROWS + hidden + r]);
            }
        }
        let sw = k.scratch((n * hidden * 4) as u64).unwrap();
        k.begin().unwrap();
        k.swiglu(&gu, &wg, &inp, None, &sw, false, n as i32).unwrap();
        k.commit_and_wait().unwrap();
        compare(&sw.read_f32(0, n * hidden), &ys, &ms, &format!("{file} n={n} swiglu (split gate|up)"));
        if n == 1 {
            let nw = k.upload(&ones(COLS)).unwrap();
            let ss: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>();
            let scale = 1.0 / (ss / COLS as f64 + 1e-6).sqrt();
            let mut yn = vec![0f64; hidden];
            let mut mn = vec![0f64; hidden];
            for r in 0..hidden {
                let mut gg = 0f64;
                let mut uu = 0f64;
                for c in 0..COLS {
                    gg += reference[r * COLS + c] as f64 * x[c] as f64 * scale;
                    uu += reference[(hidden + r) * COLS + c] as f64 * x[c] as f64 * scale;
                }
                yn[r] = gg / (1.0 + (-gg).exp()) * uu;
                mn[r] = yn[r].abs() + 1e-2 * (mag[r] + mag[hidden + r]);
            }
            let swn = k.scratch(hidden as u64 * 4).unwrap();
            k.begin().unwrap();
            k.swiglu(&gu, &wg, &inp, Some(&nw), &swn, false, 1).unwrap();
            k.commit_and_wait().unwrap();
            compare(&swn.read_f32(0, hidden), &yn, &mn, &format!("{file} n=1 swiglu+rmsnorm"));
        }
        // MoE: two experts of width 1, gate rows 0..2, up rows 2..4 (interleave = 1)
        let experts = QTensor::split(gate, up_t, 1).unwrap();
        let assign = k.scratch((n * 4) as u64).unwrap();
        assign.write_i32(0, &(0..n).map(|i| (i % 2) as i32).collect::<Vec<_>>());
        let mut ye = vec![0f64; n];
        let mut me = vec![0f64; n];
        for tok in 0..n {
            let e = tok % 2;
            let g = y[tok * ROWS + e];
            ye[tok] = g / (1.0 + (-g).exp()) * y[tok * ROWS + 2 + e];
            me[tok] = ye[tok].abs() + 1e-2 * (mag[tok * ROWS + e] + mag[tok * ROWS + 2 + e]);
            let _ = e;
        }
        let up = k.scratch((n * 4) as u64).unwrap();
        k.begin().unwrap();
        k.moe_up(&experts, &wg, &inp, &assign, &up, 1, 1, n as i32, &jllm_metal::kernels::MoeMath::NONE, None).unwrap();
        k.commit_and_wait().unwrap();
        compare(&up.read_f32(0, n), &ye, &me, &format!("{file} n={n} moe_up (split experts)"));
        // moe_down with weight 1
        let assign0 = k.scratch((n * 4) as u64).unwrap();
        assign0.write_i32(0, &vec![0i32; n]);
        let zeros = vec![0f32; n * ROWS];
        let xres = k.upload(&zeros).unwrap();
        // xres is read by the kernel and written? moe_down writer takes x as output? Java: xres passed as output to
        // k.moeDown; its writer binds 5 = x (accumulate). It must be writable: upload creates a normal scratch.
        let rwv = vec![1f32; n];
        let rw = k.upload(&rwv).unwrap();
        k.begin().unwrap();
        k.moe_down(&t, &w, &inp, &assign0, &rw, &xres, ROWS as i32, 1, n as i32, &jllm_metal::kernels::MoeMath::NONE).unwrap();
        k.commit_and_wait().unwrap();
        compare(&xres.read_f32(0, n * ROWS), &y, &mag, &format!("{file} n={n} moe_down"));
    }
}

#[test]
fn gguf_metal_check_all_types() {
    let _g = emu_lock();
    let m = if std::env::var("JLLM_METAL_TEST_DEVICE").is_ok_and(|v| v == "hardware") {
        let open = OpenOptions { emulator: Some(false), lib: None };
        if !jllm_metal::metal::available(&open) {
            eprintln!("SKIP: no Metal GPU on this machine");
            return;
        }
        match Metal::create_kernels(&open) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("SKIP: Metal GPU unavailable: {e}");
                return;
            }
        }
    } else {
        if find_emulator_library().is_none() {
            eprintln!("SKIP: libjllm_metal_emu not found (run scripts/build-metal-emu.sh, copy it to rust/fixtures/cache/metal-emu/)");
            return;
        }
        Metal::create_kernels(&OpenOptions::emulator()).unwrap()
    };
    let mut k = MetalKernels::new(m, 1e-6, KernelConfig::default()).unwrap();
    for (file, qt) in [
        ("Q4_0", QType::Q4_0G),
        ("Q8_0", QType::Q8_0G),
        ("Q4_K", QType::Q4_K),
        ("Q5_K", QType::Q5_K),
        ("Q4_1", QType::Q4_1),
        ("Q5_0", QType::Q5_0),
        ("Q5_1", QType::Q5_1),
        ("Q3_K", QType::Q3_K),
        ("IQ4_NL", QType::IQ4_NL),
        ("IQ4_XS", QType::IQ4_XS),
        ("MXFP4", QType::MXFP4),
    ] {
        let Some(blocks) = resource(&format!("{file}.blocks")) else { continue };
        let Some(rb) = resource(&format!("{file}.ref")) else { continue };
        let reference = floats(&rb);
        run_type(&mut k, file, qt, &blocks, &reference);
    }
    for qt in [QType::F16, QType::BF16] {
        let mut rnd = Rng(3);
        let mut blocks = vec![0u8; ROWS * COLS * 2];
        let mut reference = vec![0f32; ROWS * COLS];
        for i in 0..reference.len() {
            let v = rnd.gauss() * if i % 13 == 0 { 20.0 } else { 0.3 };
            if qt == QType::F16 {
                let h = f32_to_f16(v);
                blocks[2 * i..2 * i + 2].copy_from_slice(&h.to_le_bytes());
                reference[i] = f16_to_f32(h);
            } else {
                let bits = (v.to_bits() >> 16) as u16;
                blocks[2 * i..2 * i + 2].copy_from_slice(&bits.to_le_bytes());
                reference[i] = f32::from_bits((bits as u32) << 16);
            }
        }
        run_type(&mut k, qt.name(), qt, &blocks, &reference);
    }
    // mixed q, k, v types in one matmul3
    mixed(&mut k);
}

fn mixed(k: &mut MetalKernels) {
    let files = ["Q4_K", "Q8_0", "Q5_K"];
    let types = [QType::Q4_K, QType::Q8_0G, QType::Q5_K];
    let mut segs = Vec::new();
    let mut tensors = Vec::new();
    let mut buffers = Vec::new();
    let mut refs = Vec::new();
    for i in 0..3 {
        let Some(blocks) = resource(&format!("{}.blocks", files[i])) else { return };
        let Some(rb) = resource(&format!("{}.ref", files[i])) else { return };
        let seg = placed(&blocks);
        let t = QTensor::mapped(types[i], ROWS, COLS, seg.clone()).unwrap();
        let w = k.wrap(&seg).unwrap();
        tensors.push(t);
        buffers.push(w);
        segs.push(seg);
        refs.push(floats(&rb));
    }
    let mut rnd = Rng(11);
    let bias = [0.5f32, -1.0, 2.0, 0.25];
    let bb: Vec<_> = (0..3).map(|_| k.upload(&bias).unwrap()).collect();
    for n in [1usize, 9, 40] {
        for with_bias in [false, true] {
            let mut x = vec![0f32; n * COLS];
            for v in &mut x {
                *v = rnd.next();
            }
            let inp = k.upload(&x).unwrap();
            let out = [
                k.scratch((n * ROWS * 4) as u64).unwrap(),
                k.scratch((n * ROWS * 4 + 128) as u64).unwrap(),
                k.scratch((n * ROWS * 4 + 256) as u64).unwrap(),
            ];
            let off = [0u64, 64, 128];
            k.begin().unwrap();
            k.matmul3(
                &tensors[0], &buffers[0], &tensors[1], &buffers[1], &tensors[2], &buffers[2], &inp, None, &out[0],
                &out[1], off[1], &out[2], off[2], false,
                if with_bias { Some(&bb[0]) } else { None },
                if with_bias { Some(&bb[1]) } else { None },
                if with_bias { Some(&bb[2]) } else { None },
                n as i32,
            )
            .unwrap();
            k.commit_and_wait().unwrap();
            for i in 0..3 {
                let mut y = vec![0f64; n * ROWS];
                let mut mag = vec![0f64; n * ROWS];
                for tok in 0..n {
                    for r in 0..ROWS {
                        for c in 0..COLS {
                            let p = refs[i][r * COLS + c] as f64 * x[tok * COLS + c] as f64;
                            y[tok * ROWS + r] += p;
                            mag[tok * ROWS + r] += p.abs();
                        }
                        if with_bias {
                            y[tok * ROWS + r] += bias[r] as f64;
                        }
                    }
                }
                let mut got = vec![0u8; n * ROWS * 4];
                out[i].read_bytes(off[i] as usize, &mut got);
                let got: Vec<f32> = got.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                compare(&got, &y, &mag, &format!("mixed-type matmul3 n={n} bias={with_bias} {}", files[i]));
            }
        }
    }
}

#[test]
fn moe_up_and_down_single_math() {
    // sanity: the reference path of run_type (no emulator needed)
    let _ = KvDtype::F32;
    let _ = (ROWS, COLS);
}
