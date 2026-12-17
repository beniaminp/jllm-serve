//! Real kernels of `kernels.metal` driven through `EmuDevice` against Rust CPU references (docs/30 §30.9.3 slice C: the
//! kernels of a dense Qwen3 decode step), and decode record + replay against direct dispatch.
//!
//! Skipped with a message when the emulator library is absent (`scripts/build-metal-emu.sh`, copy to
//! `rust/fixtures/cache/metal-emu/`, or `JLLM_METAL_EMU_LIB`).

use jllm_formats::{QTensor, QType};
use jllm_metal::kernels::{AttnExtra, KvDtype};
use jllm_metal::shader::Shader;
use jllm_metal::{KernelConfig, MetalKernels, Metal, OpenOptions, emu_lock, find_emulator_library};
use std::sync::MutexGuard;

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

fn setup(cfg: KernelConfig) -> Option<(MutexGuard<'static, ()>, MetalKernels)> {
    let g = emu_lock();
    if std::env::var("JLLM_METAL_TEST_DEVICE").is_ok_and(|v| v == "hardware") {
        let open = OpenOptions { emulator: Some(false), lib: None };
        if !jllm_metal::metal::available(&open) {
            eprintln!("SKIP: no Metal GPU on this machine");
            return None;
        }
        let m = match Metal::create(&open, "#define JLLM_ATTN_GROUPS 1\n", Shader::Kernels) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("SKIP: Metal GPU unavailable: {e}");
                return None;
            }
        };
        return Some((g, MetalKernels::new(m, 1e-6, cfg).expect("kernels")));
    }
    if find_emulator_library().is_none() {
        eprintln!("SKIP: libjllm_metal_emu not found (run scripts/build-metal-emu.sh, copy it to rust/fixtures/cache/metal-emu/)");
        return None;
    }
    let m = Metal::create(&OpenOptions::emulator(), "#define JLLM_ATTN_GROUPS 1\n", Shader::Kernels).expect("emulator context");
    Some((g, MetalKernels::new(m, 1e-6, cfg).expect("kernels")))
}

fn weights(rng: &mut Rng, t: QType, rows: usize, cols: usize) -> QTensor {
    let data: Vec<f32> = rng.vec(rows * cols);
    QTensor::quantize(t, rows, cols, &move |r, out| out.copy_from_slice(&data[r * cols..(r + 1) * cols])).unwrap()
}

fn dequant(t: &QTensor) -> Vec<Vec<f32>> {
    (0..t.rows())
        .map(|r| {
            let mut v = vec![0f32; t.cols()];
            t.dequantize_row(r, &mut v);
            v
        })
        .collect()
}

fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let tol = 2e-3 * w.abs().max(1.0);
        assert!((g - w).abs() <= tol, "{what}[{i}]: got {g}, want {w}");
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (*x as f64) * (*y as f64)).sum::<f64>() as f32
}

fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len() as f64;
    let s = 1.0 / (ss + eps as f64).sqrt();
    x.iter().zip(w).map(|(v, g)| (*v as f64 * s) as f32 * g).collect()
}

#[test]
fn embed_token_q8_q4() {
    let Some((_g, mut k)) = setup(KernelConfig::default()) else { return };
    let mut rng = Rng(11);
    for t in [QType::Q8_0, QType::Q4_0] {
        let (rows, cols) = (10, 96);
        let e = weights(&mut rng, t, rows, cols);
        let wb = k.wrap(e.data()).unwrap();
        let toks = k.metal.new_buffer(16).unwrap();
        toks.write_i32(0, &[0, 7, 3, 0]);
        let x = k.metal.new_buffer(cols as u64 * 4).unwrap();
        k.begin().unwrap();
        k.embed_token(&e, &wb, &toks, 1, &x, cols as i32, 0.5).unwrap();
        k.commit_and_wait().unwrap();
        let mut want = vec![0f32; cols];
        e.dequantize_row(7, &mut want);
        want.iter_mut().for_each(|v| *v *= 0.5);
        close(&x.read_f32(0, cols), &want, &format!("embed {t:?}"));
    }
}

#[test]
fn rmsnorm_rows() {
    let Some((_g, mut k)) = setup(KernelConfig::default()) else { return };
    let mut rng = Rng(5);
    let (n, w) = (3usize, 128usize);
    let x = rng.vec(n * w);
    let g = rng.vec(w);
    let (xb, gb, ob) = (k.upload(&x).unwrap(), k.upload(&g).unwrap(), k.metal.new_buffer((n * w * 4) as u64).unwrap());
    k.begin().unwrap();
    k.rmsnorm(&xb, 0, &gb, &ob, n as i32, w as i32).unwrap();
    k.commit_and_wait().unwrap();
    let want: Vec<f32> = (0..n).flat_map(|r| rms(&x[r * w..(r + 1) * w], &g, 1e-6)).collect();
    close(&ob.read_f32(0, n * w), &want, "rmsnorm");
}

#[test]
fn matmul_q8_q4_all_paths() {
    let Some((_g, mut k)) = setup(KernelConfig::default()) else { return };
    let mut rng = Rng(7);
    let (rows, cols) = (40usize, 128usize);
    for t in [QType::Q8_0, QType::Q4_0] {
        let w = weights(&mut rng, t, rows, cols);
        let d = dequant(&w);
        let wb = k.wrap(w.data()).unwrap();
        // n = 1: multi-row matvec; n = 3: tokens tile; n = 9: tiled prefill; n = 33: simdgroup-matrix prefill
        for n in [1usize, 3, 9, 33] {
            let x = rng.vec(n * cols);
            let (xb, ob) = (k.upload(&x).unwrap(), k.metal.new_buffer((n * rows * 4) as u64).unwrap());
            k.begin().unwrap();
            k.matmul(&w, &wb, &xb, 0, &ob, 0, n as i32, false, None, 0.0, None).unwrap();
            k.commit_and_wait().unwrap();
            let want: Vec<f32> = (0..n).flat_map(|i| d.iter().map(|r| dot(r, &x[i * cols..(i + 1) * cols])).collect::<Vec<_>>()).collect();
            close(&ob.read_f32(0, n * rows), &want, &format!("matmul {t:?} n={n}"));
        }
        // the plain one-row decode kernel too
        k.mv_rows = 1;
        let x = rng.vec(cols);
        let (xb, ob) = (k.upload(&x).unwrap(), k.metal.new_buffer((rows * 4) as u64).unwrap());
        k.begin().unwrap();
        k.matmul(&w, &wb, &xb, 0, &ob, 0, 1, false, None, 0.0, None).unwrap();
        k.commit_and_wait().unwrap();
        close(&ob.read_f32(0, rows), &d.iter().map(|r| dot(r, &x)).collect::<Vec<_>>(), "matmul one-row");
        k.mv_rows = 4;
        // fused rmsnorm + bias + accumulate
        let g = rng.vec(cols);
        let bias = rng.vec(rows);
        let (gb, bb) = (k.upload(&g).unwrap(), k.upload(&bias).unwrap());
        let init = rng.vec(rows);
        let ob = k.upload(&init).unwrap();
        k.begin().unwrap();
        k.matmul(&w, &wb, &xb, 0, &ob, 0, 1, true, Some(&gb), 0.0, Some(&bb)).unwrap();
        k.commit_and_wait().unwrap();
        let xn = rms(&x, &g, 1e-6);
        let want: Vec<f32> = d.iter().enumerate().map(|(i, r)| init[i] + dot(r, &xn) + bias[i]).collect();
        close(&ob.read_f32(0, rows), &want, "matmul norm+bias+acc");
    }
}

#[test]
fn matmul3_and_swiglu() {
    let Some((_g, mut k)) = setup(KernelConfig::default()) else { return };
    let mut rng = Rng(21);
    let cols = 64usize;
    let (rq, rk, rv) = (32usize, 16usize, 16usize);
    for t in [QType::Q8_0, QType::Q4_0] {
        let (wq, wk, wv) = (weights(&mut rng, t, rq, cols), weights(&mut rng, t, rk, cols), weights(&mut rng, t, rv, cols));
        let (bq, bk, bv) = (k.wrap(wq.data()).unwrap(), k.wrap(wk.data()).unwrap(), k.wrap(wv.data()).unwrap());
        let x = rng.vec(cols);
        let g = rng.vec(cols);
        let (xb, gb) = (k.upload(&x).unwrap(), k.upload(&g).unwrap());
        let (qo, ko, vo) = (k.metal.new_buffer(4 * rq as u64).unwrap(), k.metal.new_buffer(4 * (rk as u64 + 8)).unwrap(), k.metal.new_buffer(4 * rv as u64).unwrap());
        // fused norm (single token), k written at an offset of 8 floats
        k.begin().unwrap();
        k.matmul3(&wq, &bq, &wk, &bk, &wv, &bv, &xb, Some(&gb), &qo, &ko, 32, &vo, 0, false, None, None, None, 1).unwrap();
        k.commit_and_wait().unwrap();
        let xn = rms(&x, &g, 1e-6);
        for (w, out, off, name) in [(&wq, &qo, 0usize, "q"), (&wk, &ko, 8, "k"), (&wv, &vo, 0, "v")] {
            let want: Vec<f32> = dequant(w).iter().map(|r| dot(r, &xn)).collect();
            close(&out.read_f32(off, w.rows()), &want, &format!("matmul3 {t:?} {name}"));
        }
        // swiglu on a stacked gate|up tensor
        let hidden = 24usize;
        let gu = weights(&mut rng, t, 2 * hidden, cols);
        let gb2 = k.wrap(gu.data()).unwrap();
        let ob = k.metal.new_buffer(4 * hidden as u64).unwrap();
        k.begin().unwrap();
        k.swiglu(&gu, &gb2, &xb, None, &ob, false, 1).unwrap();
        k.commit_and_wait().unwrap();
        let d = dequant(&gu);
        let want: Vec<f32> = (0..hidden)
            .map(|i| {
                let (a, b) = (dot(&d[i], &x), dot(&d[hidden + i], &x));
                a / (1.0 + (-a).exp()) * b
            })
            .collect();
        close(&ob.read_f32(0, hidden), &want, &format!("swiglu {t:?}"));
    }
}

fn rope_tables(max_pos: usize, half: usize) -> (Vec<f32>, Vec<f32>) {
    let mut c = Vec::new();
    let mut s = Vec::new();
    for p in 0..max_pos {
        for i in 0..half {
            let a = p as f32 * 10000f32.powf(-(i as f32) / half as f32);
            c.push(a.cos());
            s.push(a.sin());
        }
    }
    (c, s)
}

#[test]
fn rope_kv_put_argmax() {
    let Some((_g, mut k)) = setup(KernelConfig::default()) else { return };
    let mut rng = Rng(3);
    let (hd, nh, nkv, pos) = (64usize, 4usize, 2usize, 5usize);
    let half = hd / 2;
    let (cos, sin) = rope_tables(pos + 1, half);
    let (cb, sb) = (k.upload(&cos).unwrap(), k.upload(&sin).unwrap());
    let q = rng.vec(nh * hd);
    let kst = rng.vec(nkv * hd);
    let (qb, kb) = (k.upload(&q).unwrap(), k.upload(&kst).unwrap());
    let ko = k.metal.new_buffer((nkv * hd * 4) as u64).unwrap();
    k.begin().unwrap();
    k.rope(false, false, &qb, &kb, 0, &ko, 0, None, None, &cb, &sb, hd as i32, (nh * hd) as i32, (nkv * hd) as i32, nh as i32, nkv as i32, pos as i32, 0, half as i32, 1).unwrap();
    k.commit_and_wait().unwrap();
    let rot = |h: &[f32]| -> Vec<f32> {
        let mut o = h.to_vec();
        for i in 0..half {
            let (c, s) = (cos[pos * half + i], sin[pos * half + i]);
            o[i] = h[i] * c - h[i + half] * s;
            o[i + half] = h[i + half] * c + h[i] * s;
        }
        o
    };
    let wq: Vec<f32> = q.chunks(hd).flat_map(rot).collect();
    let wk: Vec<f32> = kst.chunks(hd).flat_map(rot).collect();
    close(&qb.read_f32(0, nh * hd), &wq, "rope q");
    close(&ko.read_f32(0, nkv * hd), &wk, "rope k");

    // kv_put f32 and half into a two-row cache
    let cache = k.metal.new_buffer(2 * 4 * 16).unwrap();
    let src = rng.vec(16);
    let sb = k.upload(&src).unwrap();
    k.begin().unwrap();
    k.kv_put(false, &sb, 0, &cache, 64, 16).unwrap();
    k.commit_and_wait().unwrap();
    assert_eq!(cache.read_f32(16, 16), src);
    let hc = k.metal.new_buffer(64).unwrap();
    k.begin().unwrap();
    k.kv_put(true, &sb, 0, &hc, 0, 16).unwrap();
    k.commit_and_wait().unwrap();
    let mut raw = vec![0u8; 32];
    hc.read_bytes(0, &mut raw);
    for (i, v) in src.iter().enumerate() {
        let h = half_bits(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]));
        assert!((h - v).abs() <= v.abs() * 1e-3 + 1e-6, "kv_put_h[{i}] {h} vs {v}");
    }

    // argmax: lowest index among equal maxima
    let mut v = rng.vec(1000);
    v[123] = 5.0;
    v[700] = 5.0;
    let (vb, tb) = (k.upload(&v).unwrap(), k.metal.new_buffer(16).unwrap());
    k.begin().unwrap();
    k.argmax(&vb, 1000, &tb, 2).unwrap();
    k.commit_and_wait().unwrap();
    assert_eq!(tb.read_i32(2, 1), vec![123]);
}

/// IEEE half -> f32 (the kernel writes `half`); no `half` crate dependency needed for one test.
fn half_bits(h: u16) -> f32 {
    let (s, e, m) = ((h >> 15) as u32, ((h >> 10) & 31) as i32, (h & 1023) as f32);
    let v = if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
    if s == 1 { -v } else { v }
}

#[allow(clippy::too_many_arguments)]
fn attention_ref(q: &[f32], kc: &[f32], vc: &[f32], nh: usize, nkv: usize, hd: usize, ctx: usize, scale: f32) -> Vec<f32> {
    let kvd = nkv * hd;
    let mut out = Vec::new();
    for h in 0..nh {
        let kv = h / (nh / nkv);
        let sc: Vec<f64> = (0..ctx).map(|p| dot(&q[h * hd..(h + 1) * hd], &kc[p * kvd + kv * hd..p * kvd + (kv + 1) * hd]) as f64 * scale as f64).collect();
        let m = sc.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
        let z: f64 = e.iter().sum();
        for d in 0..hd {
            out.push((0..ctx).map(|p| e[p] / z * vc[p * kvd + kv * hd + d] as f64).sum::<f64>() as f32);
        }
    }
    out
}

#[test]
fn attention_dec_and_attention_t() {
    let Some((_g, mut k)) = setup(KernelConfig::default()) else { return };
    let mut rng = Rng(9);
    let (hd, nh, nkv) = (64usize, 4usize, 2usize);
    let kvd = nkv * hd;
    for pos in [0usize, 20, 70] {
        let ctx = pos + 1;
        let (kc, vc, q) = (rng.vec(ctx * kvd), rng.vec(ctx * kvd), rng.vec(nh * hd));
        let scale = 1.0 / (hd as f32).sqrt();
        let want = attention_ref(&q, &kc, &vc, nh, nkv, hd, ctx, scale);
        let (kb, vb, qb) = (k.upload(&kc).unwrap(), k.upload(&vc).unwrap(), k.upload(&q).unwrap());
        // 70 positions with a 32-key chunk: three splits, then attention_combine
        let part = k.metal.new_buffer((nh * 64 * (hd + 2) * 4) as u64).unwrap();
        let out = k.metal.new_buffer((nh * hd * 4) as u64).unwrap();
        k.begin().unwrap();
        k.decode_attention(KvDtype::F32, &qb, 0, &kb, &vb, &part, &out, 0, nh as i32, nkv as i32, hd as i32, pos as i32, ctx as i32, scale, kvd as i32, 0, 0.0).unwrap();
        k.commit_and_wait().unwrap();
        close(&out.read_f32(0, nh * hd), &want, &format!("attention_dec pos={pos}"));
        // the established kernel
        let scores = k.metal.new_buffer((nh * ctx * 32 * 4) as u64).unwrap();
        let out2 = k.metal.new_buffer((nh * hd * 4) as u64).unwrap();
        k.begin().unwrap();
        k.attention("attention_g2_d64", 2, &qb, &kb, &vb, &out2, &scores, nh as i32, nkv as i32, hd as i32, hd as i32, pos as i32, ctx as i32, scale, (nh * hd) as i32, kvd as i32, kvd as i32, (nh * hd) as i32, 0, 0.0, 1, AttnExtra::NONE).unwrap();
        k.commit_and_wait().unwrap();
        close(&out2.read_f32(0, nh * hd), &want, &format!("attention_t pos={pos}"));
    }
}

/// A miniature decode step (embed, norm, projection, rope into the cache, attention, argmax) at position `pos`.
struct Mini {
    emb: QTensor,
    emb_b: jllm_metal::Buffer,
    wq: QTensor,
    wq_b: jllm_metal::Buffer,
    g: jllm_metal::Buffer,
    cos: jllm_metal::Buffer,
    sin: jllm_metal::Buffer,
    toks: jllm_metal::Buffer,
    x: jllm_metal::Buffer,
    xn: jllm_metal::Buffer,
    q: jllm_metal::Buffer,
    kc: jllm_metal::Buffer,
    vc: jllm_metal::Buffer,
    part: jllm_metal::Buffer,
    att: jllm_metal::Buffer,
}

const HD: usize = 64;
const NH: usize = 2;
const DIM: usize = 128;
const VOCAB: usize = 50;
const MAXPOS: usize = 100;

fn mini(k: &mut MetalKernels) -> Mini {
    let mut rng = Rng(77);
    let emb = weights(&mut rng, QType::Q8_0, VOCAB, DIM);
    let wq = weights(&mut rng, QType::Q8_0, NH * HD, DIM);
    let (emb_b, wq_b) = (k.wrap(emb.data()).unwrap(), k.wrap(wq.data()).unwrap());
    let g = k.upload(&rng.vec(DIM)).unwrap();
    let (c, s) = rope_tables(MAXPOS, HD / 2);
    let (cos, sin) = (k.upload(&c).unwrap(), k.upload(&s).unwrap());
    let row = (HD * 4) as u64;
    let (kc, vc) = (k.metal.new_buffer(MAXPOS as u64 * row).unwrap(), k.metal.new_buffer(MAXPOS as u64 * row).unwrap());
    // k and v caches: one kv head, one row of HD floats per position
    vc.write_f32(0, &rng.vec(MAXPOS * HD));
    kc.write_f32(0, &rng.vec(MAXPOS * HD));
    k.row_indexed(&kc, row);
    k.row_indexed(&vc, row);
    let m = Mini {
        emb,
        emb_b,
        wq,
        wq_b,
        g,
        cos,
        sin,
        toks: k.metal.new_buffer(64).unwrap(),
        x: k.metal.new_buffer(DIM as u64 * 4).unwrap(),
        xn: k.metal.new_buffer(DIM as u64 * 4).unwrap(),
        q: k.metal.new_buffer((NH * HD * 4) as u64).unwrap(),
        kc,
        vc,
        part: k.metal.new_buffer((NH * 64 * (HD + 2) * 4) as u64).unwrap(),
        att: k.metal.new_buffer((NH * HD * 4) as u64).unwrap(),
    };
    m.toks.write_i32(0, &[3, 0, 0, 0]);
    m
}

fn mini_body(m: &Mini, k: &mut MetalKernels, pos: i32, slot_in: i32, _slot_out: i32) -> jllm_metal::Result<()> {
    let row = (HD * 4) as u64;
    k.embed_token(&m.emb, &m.emb_b, &m.toks, slot_in, &m.x, DIM as i32, 1.0)?;
    k.rmsnorm(&m.x, 0, &m.g, &m.xn, 1, DIM as i32)?;
    k.matmul(&m.wq, &m.wq_b, &m.xn, 0, &m.q, 0, 1, false, None, 0.0, None)?;
    // rope: q in place; k (the first head of q, as a stand-in key) goes straight into the cache row of this position
    k.rope(false, false, &m.q, &m.q, 0, &m.kc, pos as u64 * row, None, None, &m.cos, &m.sin, HD as i32, (NH * HD) as i32, (NH * HD) as i32, NH as i32, 1, pos, 0, (HD / 2) as i32, 1)?;
    k.kv_put(false, &m.xn, 0, &m.vc, pos as u64 * row, HD as i32)?;
    let scale = 1.0 / (HD as f32).sqrt();
    k.decode_attention(KvDtype::F32, &m.q, 0, &m.kc, &m.vc, &m.part, &m.att, 0, NH as i32, 1, HD as i32, pos, MAXPOS as i32, scale, HD as i32, 0, 0.0)?; // ctx = capacity, not a step variable (as MetalBackend)
    // the "logits": attention output of head 0 against the embedding table, then argmax into the next ring slot
    k.matmul(&m.emb, &m.emb_b, &m.att, 0, &m.xn, 0, 1, false, None, 0.0, None).ok();
    Ok(())
}

fn run_mini(replay: bool, steps: i32) -> (Vec<f32>, Vec<f32>, Vec<i32>, u64) {
    let cfg = KernelConfig { replay, replay_verify_all: false, ..KernelConfig::default() };
    let (_g, mut k) = setup(cfg).expect("emulator");
    let m = mini(&mut k);
    let mut toks_seen = Vec::new();
    let logits = k.metal.new_buffer((VOCAB * 4) as u64).unwrap();
    for pos in 1..=steps {
        let (si, so) = ((pos - 1) % 2, pos % 2);
        let m = &m;
        let lg = logits;
        k.begin().unwrap();
        k.step(0xA11CE, pos, si, so, &mut |k: &mut MetalKernels| {
            mini_body(m, k, pos, si, so)?;
            // logits = emb . att[0..DIM) would need DIM wide rows; use the first head padded: att has HD wide rows, so
            // project the normalised input instead (a real vector of DIM floats)
            k.matmul(&m.emb, &m.emb_b, &m.xn, 0, &lg, 0, 1, false, None, 0.0, None)?;
            k.argmax(&lg, VOCAB as i32, &m.toks, so)
        })
        .unwrap();
        k.commit_and_wait().unwrap();
        toks_seen.push(m.toks.read_i32(so as usize, 1)[0]);
    }
    (m.att.read_f32(0, NH * HD), m.kc.read_f32(0, MAXPOS * HD), toks_seen, k.replayed_steps())
}

#[test]
fn decode_replay_equals_direct_dispatch() {
    if std::env::var("JLLM_METAL_TEST_DEVICE").is_err() && find_emulator_library().is_none() {
        eprintln!("SKIP: libjllm_metal_emu not found");
        return;
    }
    let (att_d, kc_d, toks_d, replayed_d) = run_mini(false, 5);
    let (att_r, kc_r, toks_r, replayed_r) = run_mini(true, 5);
    assert_eq!(replayed_d, 0);
    assert!(replayed_r >= 3, "steps 3..5 must come from the recording, got {replayed_r}");
    assert_eq!(att_d, att_r, "attention output");
    assert_eq!(kc_d, kc_r, "k cache");
    assert_eq!(toks_d, toks_r, "argmax tokens");
}

#[test]
fn decode_program_patches_and_diff() {
    use jllm_metal::program::{DecodeProgram, PatchKind};
    use jllm_metal::BufHandle;
    let h = BufHandle(0x1000 as *mut _);
    let mut p = DecodeProgram::new();
    let c = p.add("k", 3, &[h], &[16], &[1, 0, 0, 0, 9, 0, 0, 0], 0, [1, 1, 1], [32, 1, 1], 0).unwrap();
    p.patch(c, PatchKind::Param, 1, jllm_metal::Var::Pos, 4, 1);
    p.patch(c, PatchKind::Offset, 0, jllm_metal::Var::Pos, 16, 8);
    let mut q = DecodeProgram::new();
    q.add("k", 3, &[h], &[16 + 8 * 7], &[1, 0, 0, 0, 11, 0, 0, 0], 0, [1, 1, 1], [32, 1, 1], 0).unwrap();
    assert!(p.first_difference(&q).is_some());
    p.apply(&[7, 0, 0]);
    assert_eq!(p.first_difference(&q), None);
    assert_eq!(p.commands()[0].offs[0], 72);
    assert_eq!(std::mem::size_of::<jllm_metal::JMCmd>(), 384);
}
