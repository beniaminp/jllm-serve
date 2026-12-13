//! `CpuMatmul` (CpuMatmul.java): every path against the f64 dot of the dequantized rows, the few-rows and deterministic
//! contracts of docs/07 §7.4.1 / §7.14, and a full matvec of real Qwen3 rows (skipped when the models are not downloaded).

mod common;
use common::*;
use jllm_cpu::int8::TYPES;
use jllm_cpu::{CpuMatmul, Level, ThreadPool};
use jllm_formats::{GgufFile, QTensor, QType, codec};
use std::sync::Arc;

fn pool(n: usize) -> Arc<ThreadPool> {
    Arc::new(ThreadPool::new(n))
}

/// f64 reference and sum |w x| of row r against token t of `inp`.
fn reference(w: &QTensor, r: usize, x: &[f32]) -> (f64, f64) {
    let mut row = vec![0f32; w.cols()];
    w.dequantize_row(r, &mut row);
    let (mut d, mut a) = (0f64, 0f64);
    for i in 0..row.len() {
        let p = row[i] as f64 * x[i] as f64;
        d += p;
        a += p.abs();
    }
    (d, a)
}

#[test]
fn every_path_matches_the_f64_reference() {
    let mut rng = Rng(31);
    let p = pool(3);
    for t in TYPES.iter().copied().chain([QType::F16, QType::BF16]) {
        let cols = if t.block_size() == 256 { 512 } else { 224 };
        for rows in [17usize, 40] {
            let w = if matches!(t, QType::F16 | QType::BF16) {
                let mut d = vec![0u8; rows * cols * 2];
                for c in d.chunks_exact_mut(2) {
                    let v = rng.gauss() * 0.2;
                    c.copy_from_slice(&if t == QType::F16 { jllm_formats::halves::f32_to_f16(v) } else { (v.to_bits() >> 16) as u16 }.to_le_bytes());
                }
                QTensor::mapped(t, rows, cols, jllm_formats::Bytes::from_vec(d)).unwrap()
            } else {
                random_tensor(t, rows, cols, &mut rng, false)
            };
            for n in [1usize, 2, 3, 5, 9] {
                for int8 in [true, false] {
                    for acc in [false, true] {
                        let inp = gaussian(n * cols, &mut rng);
                        let base = gaussian(n * rows, &mut rng);
                        let mut out = base.clone();
                        let mut mm = CpuMatmul::new(p.clone(), int8, false);
                        mm.mul(&w, &inp, &mut out, n, acc);
                        let used_int8 = int8 && mm.use_int8(&w) && n <= mm.few_rows().max(1);
                        for tk in 0..n {
                            for r in 0..rows {
                                let (d, abs) = reference(&w, r, &inp[tk * cols..(tk + 1) * cols]);
                                let want = d + if acc { base[tk * rows + r] as f64 } else { 0.0 };
                                let got = out[tk * rows + r] as f64;
                                let tol = if used_int8 { 8e-3 } else { 3e-5 } * (abs + 1e-3 + base[tk * rows + r].abs() as f64);
                                assert!((got - want).abs() <= tol, "{t} n={n} int8={int8} acc={acc} t={tk} r={r}: {got} vs {want}");
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn few_rows_pass_is_each_tokens_single_token_result_bit_for_bit() {
    let mut rng = Rng(12);
    let p = pool(3);
    for t in TYPES {
        let cols = if t.block_size() == 256 { 1024 } else { 1056 };
        let rows = 333;
        let w = random_tensor(t, rows, cols, &mut rng, false);
        for tokens in [2usize, 3] {
            for acc in [false, true] {
                let inp = gaussian(tokens * cols, &mut rng);
                let base = gaussian(tokens * rows, &mut rng);
                let mut lone = base.clone();
                let mut mm = CpuMatmul::new(p.clone(), true, false);
                for k in 0..tokens {
                    mm.mul(&w, &inp[k * cols..(k + 1) * cols], &mut lone[k * rows..(k + 1) * rows], 1, acc);
                }
                mm.set_few_rows(3);
                let mut few = base.clone();
                mm.mul(&w, &inp, &mut few, tokens, acc);
                assert_eq!(bits(&few), bits(&lone), "{t} {tokens} tokens acc={acc}");
                // deterministic mode: the same, whatever few_rows says
                let mut det = CpuMatmul::new(p.clone(), true, true);
                det.set_few_rows(0);
                let mut d = base.clone();
                det.mul(&w, &inp, &mut d, tokens, acc);
                assert_eq!(bits(&d), bits(&lone), "{t} deterministic");
                // with the switch off the float tiles run: int8 rounding apart
                mm.set_few_rows(0);
                let mut tiles = base.clone();
                mm.mul(&w, &inp, &mut tiles, tokens, acc);
                let scale = lone.iter().fold(0f32, |m, v| m.max(v.abs()));
                let worst = tiles.iter().zip(&lone).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                assert!(worst <= 0.02 * scale, "{t}: tiles differ by {worst} of outputs up to {scale}");
            }
        }
    }
}

#[test]
fn results_do_not_depend_on_the_thread_count_or_the_level() {
    let mut rng = Rng(8);
    let w = random_tensor(QType::Q4_K, 100, 512, &mut rng, false);
    let inp = gaussian(512, &mut rng);
    let mut a = vec![0f32; 100];
    CpuMatmul::new(pool(1), true, false).mul(&w, &inp, &mut a, 1, false);
    let mut b = vec![0f32; 100];
    CpuMatmul::new(pool(4), true, false).mul(&w, &inp, &mut b, 1, false);
    assert_eq!(bits(&a), bits(&b));
    // float path: bits identical on every CPU by construction (8-lane model); here: thread count only
    let mut c = vec![0f32; 100];
    let mut d = vec![0f32; 100];
    CpuMatmul::new(pool(1), false, false).mul(&w, &inp, &mut c, 1, false);
    CpuMatmul::new(pool(4), false, false).mul(&w, &inp, &mut d, 1, false);
    assert_eq!(bits(&c), bits(&d));
    let _ = Level::detected();
}

#[test]
fn real_qwen3_rows_match_the_f64_dot() {
    let dir = fixture_dir().join("../cache/models");
    let mut checked = 0;
    let p = pool(4);
    for name in ["Qwen3-0.6B-Q8_0", "Qwen3-0.6B-Q4_0", "Qwen3-0.6B-Q4_K_M", "Qwen3-0.6B-Q6_K"] {
        let path = dir.join(format!("{name}.gguf"));
        if !path.exists() {
            eprintln!("SKIP: {} not downloaded (xtask/scripts/fetch-models.sh)", path.display());
            continue;
        }
        let g = GgufFile::open(&path).unwrap();
        // the three shapes of the Qwen3-0.6B decode: 1024x1024 is attn_output's input side, 3072x1024 the MLP, 151936x1024 the head
        for tname in ["blk.3.ffn_gate.weight", "blk.3.attn_q.weight", "blk.3.ffn_down.weight", "token_embd.weight"] {
            let t = g.tensor(tname).unwrap();
            let Some(qt) = codec::native_type(t.ggml_type) else { continue };
            let w = QTensor::mapped(qt, t.rows() as usize, t.cols() as usize, g.data(t)).unwrap();
            let mut rng = Rng(77);
            let x = gaussian(w.cols(), &mut rng);
            for int8 in [true, false] {
                let mut out = vec![0f32; w.rows()];
                CpuMatmul::new(p.clone(), int8, false).mul(&w, &x, &mut out, 1, false);
                let stride = if w.rows() > 10_000 { 997 } else { 7 };
                for r in (0..w.rows()).step_by(stride) {
                    let (d, abs) = reference(&w, r, &x);
                    let tol = if int8 { 5e-3 } else { 2e-5 } * abs + 1e-6;
                    assert!((out[r] as f64 - d).abs() <= tol, "{name} {tname} int8={int8} row {r}: {} vs {d} (sum|wx| {abs})", out[r]);
                }
                checked += 1;
            }
        }
    }
    eprintln!("{checked} real-weight matvecs checked");
}
