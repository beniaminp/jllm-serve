//! The `vision.metal` kernel writers of `MetalKernels` (work package V4: `vit_gemm`, `vit_norm`, `vit_attention` /
//! `vit_attention_mma_d*`, `vit_rope`, `vit_gated`, `vit_act`, `vit_add`, `vit_gather`, `vit_gather_mean`) through
//! `EmuDevice` against f64 CPU references. Skipped with a message when the emulator library is absent.

use jllm_formats::halves::{f16_to_f32, f32_to_f16};
use jllm_metal::shader::Shader;
use jllm_metal::{KernelConfig, Metal, MetalKernels, OpenOptions, emu_lock, find_emulator_library};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }
}

fn setup() -> Option<(std::sync::MutexGuard<'static, ()>, MetalKernels)> {
    let g = emu_lock();
    if std::env::var("JLLM_METAL_TEST_DEVICE").is_ok_and(|v| v == "hardware") {
        let open = OpenOptions { emulator: Some(false), lib: None };
        if !jllm_metal::metal::available(&open) {
            eprintln!("SKIP: no Metal GPU on this machine");
            return None;
        }
        let m = match Metal::create(&open, "", Shader::Vision) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("SKIP: Metal GPU unavailable: {e}");
                return None;
            }
        };
        let k = MetalKernels::new(m, 1e-6, KernelConfig::default()).expect("kernels");
        return Some((g, k));
    }
    if find_emulator_library().is_none() {
        eprintln!("SKIP: libjllm_metal_emu not found (run scripts/build-metal-emu.sh, copy it to rust/fixtures/cache/metal-emu/)");
        return None;
    }
    let m = Metal::create(&OpenOptions::emulator(), "", Shader::Vision).expect("vision emulator context");
    let k = MetalKernels::new(m, 1e-6, KernelConfig::default()).expect("kernels");
    Some((g, k))
}

fn half_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| f32_to_f16(*x).to_le_bytes()).collect()
}

fn round_half(v: f32) -> f32 {
    f16_to_f32(f32_to_f16(v))
}

fn max_diff(got: &[f32], want: &[f32]) -> f64 {
    got.iter()
        .zip(want)
        .map(|(g, w)| f64::from(*g - *w).abs())
        .fold(0.0, f64::max)
}

fn max_abs(v: &[f32]) -> f64 {
    v.iter().fold(0.0, |m, x| m.max(f64::from(*x).abs()))
}

#[test]
fn vision_gemm_norm_elementwise_and_gather() {
    let Some((_g, mut k)) = setup() else { return };
    let mut rng = Rng(0x517a1);
    // vit_gemm: x [m][ldx], half weights [n][k], bias, output stride ldo, activation silu + accumulate
    let (m, n, kk, ldx, ldo) = (9usize, 17, 12, 16, 20);
    let x = rng.vec(m * ldx);
    let w = rng.vec(n * kk);
    let bias = rng.vec(n);
    let old_out = rng.vec(m * ldo);
    let xb = k.upload(&x).unwrap();
    let wb = k.metal.new_buffer_zeroed((n * kk * 2) as u64, false).unwrap();
    wb.write_bytes(0, &half_bytes(&w));
    let bb = k.upload(&bias).unwrap();
    let ob = k.upload(&old_out).unwrap();
    k.begin().unwrap();
    k.vit_gemm(&xb, &wb, Some(&bb), &ob, m as i32, n as i32, kk as i32, ldx as i32, ldo as i32, 2, true).unwrap();
    k.commit_and_wait().unwrap();
    let got = ob.read_f32(0, m * ldo);
    let mut want = old_out.clone();
    for t in 0..m {
        for c in 0..n {
            let mut s = 0.0f64;
            for j in 0..kk {
                s += f64::from(round_half(x[t * ldx + j])) * f64::from(round_half(w[c * kk + j]));
            }
            let v = s + f64::from(bias[c]);
            let act = v / (1.0 + (-v).exp());
            want[t * ldo + c] = (f64::from(want[t * ldo + c]) + act) as f32;
        }
    }
    let err = max_diff(&got, &want);
    assert!(err < 2e-3 * max_abs(&want).max(1.0), "vit_gemm max err {err}");

    // vit_norm: LayerNorm with weight + bias over 3 rows of 72
    let (rows, cols) = (3usize, 72usize);
    let x = rng.vec(rows * cols);
    let nw = rng.vec(cols);
    let nb = rng.vec(cols);
    let (xb, wb, bb) = (k.upload(&x).unwrap(), k.upload(&nw).unwrap(), k.upload(&nb).unwrap());
    let ob = k.upload(&vec![0f32; rows * cols]).unwrap();
    k.begin().unwrap();
    k.vit_norm(&xb, &ob, Some(&wb), Some(&bb), rows as i32, cols as i32, false, 1e-5).unwrap();
    k.commit_and_wait().unwrap();
    let got = ob.read_f32(0, rows * cols);
    let mut want = vec![0f32; rows * cols];
    for r in 0..rows {
        let row: Vec<f64> = x[r * cols..(r + 1) * cols].iter().map(|v| f64::from(*v)).collect();
        let mean = row.iter().sum::<f64>() / cols as f64;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / cols as f64;
        let scale = 1.0 / (var + 1e-5).sqrt();
        for c in 0..cols {
            want[r * cols + c] = (((row[c] - mean) * scale) * f64::from(nw[c]) + f64::from(nb[c])) as f32;
        }
    }
    let err = max_diff(&got, &want);
    assert!(err < 2e-5 * max_abs(&want).max(1.0), "vit_norm LayerNorm max err {err}");

    // vit_norm: RMSNorm without a bias
    let ob = k.upload(&vec![0f32; rows * cols]).unwrap();
    k.begin().unwrap();
    k.vit_norm(&xb, &ob, Some(&wb), None, rows as i32, cols as i32, true, 1e-5).unwrap();
    k.commit_and_wait().unwrap();
    let got = ob.read_f32(0, rows * cols);
    for r in 0..rows {
        let row: Vec<f64> = x[r * cols..(r + 1) * cols].iter().map(|v| f64::from(*v)).collect();
        let ms = row.iter().map(|v| v * v).sum::<f64>() / cols as f64;
        let scale = 1.0 / (ms + 1e-5).sqrt();
        for c in 0..cols {
            want[r * cols + c] = ((row[c] * scale) * f64::from(nw[c])) as f32;
        }
    }
    let err = max_diff(&got, &want);
    assert!(err < 2e-5 * max_abs(&want).max(1.0), "vit_norm RMSNorm max err {err}");

    // elementwise: vit_add, vit_gated (act 2), vit_act (act 1)
    let n = 100usize;
    let a = rng.vec(n);
    let b = rng.vec(n);
    let (ab, bb) = (k.upload(&a).unwrap(), k.upload(&b).unwrap());
    k.begin().unwrap();
    k.vit_add(&ab, &bb, n as i32).unwrap();
    k.commit_and_wait().unwrap();
    assert!(max_diff(&ab.read_f32(0, n), &(0..n).map(|i| a[i] + b[i]).collect::<Vec<_>>()) < 1e-6);

    let ab = k.upload(&a).unwrap();
    k.begin().unwrap();
    k.vit_gated(&ab, &bb, n as i32, 2).unwrap();
    k.commit_and_wait().unwrap();
    let want: Vec<f32> = (0..n).map(|i| (a[i] / (1.0 + (-a[i]).exp())) * b[i]).collect();
    assert!(max_diff(&ab.read_f32(0, n), &want) < 2e-5 * max_abs(&want).max(1.0));

    let ab = k.upload(&a).unwrap();
    k.begin().unwrap();
    k.vit_act(&ab, n as i32, 1).unwrap();
    k.commit_and_wait().unwrap();
    let want: Vec<f32> = a
        .iter()
        .map(|&x| {
            let xd = f64::from(x);
            let u = (0.7978845608028654 * xd * (1.0 + 0.044715 * xd * xd)).clamp(-20.0, 20.0);
            let e = (2.0 * u).exp();
            (0.5 * xd * (1.0 + (e - 1.0) / (e + 1.0))) as f32
        })
        .collect();
    assert!(max_diff(&ab.read_f32(0, n), &want) < 2e-5 * max_abs(&want).max(1.0));

    // vit_rope: t=4, heads=2, dh=16
    let (t, heads, dh) = (4usize, 2usize, 16usize);
    let x = rng.vec(t * heads * dh);
    let half = dh / 2;
    let mut cs = vec![0f32; t * half * 2];
    for r in 0..t {
        for j in 0..half {
            let a = 0.3 * (r + j) as f64;
            cs[(r * half + j) * 2] = a.cos() as f32;
            cs[(r * half + j) * 2 + 1] = a.sin() as f32;
        }
    }
    let (xb, cb) = (k.upload(&x).unwrap(), k.upload(&cs).unwrap());
    k.begin().unwrap();
    k.vit_rope(&xb, &cb, t as i32, heads as i32, dh as i32).unwrap();
    k.commit_and_wait().unwrap();
    let got = xb.read_f32(0, x.len());
    let mut want = x.clone();
    for r in 0..t {
        for h in 0..heads {
            for j in 0..half {
                let o = (r * heads + h) * dh;
                let x0 = x[o + j];
                let x1 = x[o + j + half];
                let c = cs[(r * half + j) * 2];
                let s = cs[(r * half + j) * 2 + 1];
                want[o + j] = x0 * c - x1 * s;
                want[o + j + half] = x0 * s + x1 * c;
            }
        }
    }
    assert!(max_diff(&got, &want) < 1e-5, "vit_rope max err {}", max_diff(&got, &want));

    // vit_gather and vit_gather_mean
    let (src, width, rows) = (5usize, 12usize, 3usize);
    let input = rng.vec(src * width);
    let idx = vec![4i32, 0, 2];
    let ib = k.metal.new_buffer_zeroed(12, false).unwrap();
    ib.write_i32(0, &idx);
    let ibuf = k.upload(&input).unwrap();
    let ob = k.upload(&vec![0f32; rows * width]).unwrap();
    k.begin().unwrap();
    k.vit_gather(&ibuf, &ob, &ib, rows as i32, width as i32).unwrap();
    k.commit_and_wait().unwrap();
    let got = ob.read_f32(0, rows * width);
    let mut want = vec![0f32; rows * width];
    for r in 0..rows {
        want[r * width..(r + 1) * width].copy_from_slice(&input[idx[r] as usize * width..(idx[r] as usize + 1) * width]);
    }
    assert!(max_diff(&got, &want) < 1e-6);

    let idx = vec![0i32, 1, 2, 3, 4, 0];
    let ib = k.metal.new_buffer_zeroed(24, false).unwrap();
    ib.write_i32(0, &idx);
    let mrows = 3usize;
    let ob = k.upload(&vec![0f32; mrows * width]).unwrap();
    k.begin().unwrap();
    k.vit_gather_mean(&ibuf, &ob, &ib, mrows as i32, width as i32, 2).unwrap();
    k.commit_and_wait().unwrap();
    let got = ob.read_f32(0, mrows * width);
    let mut want = vec![0f32; mrows * width];
    for r in 0..mrows {
        for c in 0..width {
            want[r * width + c] = (input[idx[2 * r] as usize * width + c] + input[idx[2 * r + 1] as usize * width + c]) / 2.0;
        }
    }
    assert!(max_diff(&got, &want) < 1e-6);
}

fn check_attention(k: &mut MetalKernels, t: usize, heads: usize, dh: usize, windows: bool) {
    let mut rng = Rng((t * 31 + heads * 17 + dh) as u64 + 1);
    let dim = heads * dh;
    let q = rng.vec(t * dim);
    let kk = rng.vec(t * dim);
    let v = rng.vec(t * dim);
    let mut lo = vec![0i32; t];
    let mut hi = vec![t as i32; t];
    if windows {
        for i in 0..t {
            lo[i] = (i / 4 * 4) as i32;
            hi[i] = ((i / 4 + 1) * 4).min(t) as i32;
        }
    }
    let (qb, kb, vb) = (k.upload(&q).unwrap(), k.upload(&kk).unwrap(), k.upload(&v).unwrap());
    let lb = k.metal.new_buffer_zeroed(4 * t as u64, false).unwrap();
    let hb = k.metal.new_buffer_zeroed(4 * t as u64, false).unwrap();
    lb.write_i32(0, &lo);
    hb.write_i32(0, &hi);
    let ob = k.upload(&vec![0f32; t * dim]).unwrap();
    let scale = 1.0f32 / (dh as f64).sqrt() as f32;
    k.begin().unwrap();
    k.vit_attention(&qb, &kb, &vb, &ob, &lb, &hb, t as i32, heads as i32, dh as i32, scale).unwrap();
    k.commit_and_wait().unwrap();
    let got = ob.read_f32(0, t * dim);
    let mut want = vec![0f32; t * dim];
    let mma = matches!(dh, 64 | 72 | 80 | 128);
    for h in 0..heads {
        for i in 0..t {
            let keys: Vec<usize> = (lo[i] as usize..hi[i] as usize).collect();
            let mut scores = Vec::with_capacity(keys.len());
            for &j in &keys {
                let mut s = 0.0f64;
                for d in 0..dh {
                    s += f64::from(q[i * dim + h * dh + d]) * f64::from(kk[j * dim + h * dh + d]);
                }
                scores.push(s * f64::from(scale));
            }
            let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
            let sum: f64 = ex.iter().sum();
            for d in 0..dh {
                let mut o = 0.0f64;
                for (n, &j) in keys.iter().enumerate() {
                    o += ex[n] / sum * f64::from(v[j * dim + h * dh + d]);
                }
                want[i * dim + h * dh + d] = o as f32;
            }
        }
    }
    let err = max_diff(&got, &want);
    let tolerance = if mma { 5e-3 } else { 2e-5 };
    assert!(
        err < tolerance * max_abs(&want).max(1.0),
        "vit_attention t={t} heads={heads} dh={dh} windows={windows} (mma={mma}): max err {err}"
    );
}

#[test]
fn vision_attention_all_head_sizes() {
    let Some((_g, mut k)) = setup() else { return };
    check_attention(&mut k, 8, 2, 16, false);
    check_attention(&mut k, 8, 2, 16, true);
    for dh in [64usize, 72, 80, 128] {
        check_attention(&mut k, 8, 1, dh, false);
        check_attention(&mut k, 9, 1, dh, true);
    }
}
