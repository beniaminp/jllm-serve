//! The `audio.metal` kernels behind `WhisperMetal` (work package A6), driven through `MetalKernels`'s audio writers
//! and the emulator against scalar f64 references (the Rust twin of the `audio.metal` part of
//! `scripts/metal-emu/kernel_tests.py`).
//!
//! Skipped with a message when the emulator library is absent.

use jllm_formats::halves::{f16_to_f32, f32_to_f16};
use jllm_metal::kernels::MetalKernels;
use jllm_metal::shader::AUDIO;
use jllm_metal::{KernelConfig, Metal, OpenOptions, emu_lock};

fn setup() -> Option<(std::sync::MutexGuard<'static, ()>, MetalKernels)> {
    if jllm_metal::find_emulator_library().is_none() {
        eprintln!("SKIP: libjllm_metal_emu not found (run scripts/build-metal-emu.sh)");
        return None;
    }
    let g = emu_lock();
    let m = Metal::create_from_source(&OpenOptions::emulator(), AUDIO).expect("audio.metal context");
    let k = MetalKernels::new(m, 1e-5, KernelConfig::default()).expect("kernels");
    Some((g, k))
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

fn close(got: &[f32], want: &[f32], rel: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let scale = want.iter().fold(1f64, |m, &v| m.max((v as f64).abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0f64, |m, (&a, &b)| m.max((a as f64 - b as f64).abs()));
    assert!(worst <= rel * scale, "{what}: max abs diff {worst} (scale {scale})");
}

fn to_half_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect()
}

/// Uploads floats as little-endian half bytes and reads them back as floats (the f16 round trip).
fn upload_half(k: &mut MetalKernels, v: &[f32]) -> (jllm_metal::Buffer, Vec<f32>) {
    let b = k.scratch(v.len() as u64 * 2).unwrap();
    b.write_bytes(0, &to_half_bytes(v));
    let rounded: Vec<f32> = v.iter().map(|&x| f16_to_f32(f32_to_f16(x))).collect();
    (b, rounded)
}

fn gelu_ref(v: f64) -> f64 {
    0.5 * v * (1.0 + erf_ref(v / std::f64::consts::SQRT_2))
}

fn erf_ref(x: f64) -> f64 {
    // Abramowitz-Stegun 7.1.26 is only 1e-7; use a Taylor series for |x| small and erfc for the tail
    let sign = x.signum();
    let x = x.abs();
    let mag = if x < 4.0 {
        let mut sum = 0.0;
        let mut term = x;
        for n in 0..200 {
            sum += term / (2 * n + 1) as f64;
            term *= -x * x / (n + 1) as f64;
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    } else {
        1.0
    };
    sign * mag
}

#[test]
fn wh_gemm_all_four_instantiations() {
    let Some((_g, mut k)) = setup() else { return };
    let mut rng = Rng(11);
    for (variant, half_w, half_tile) in [
        ("wh_gemm_hh", true, true),
        ("wh_gemm_hf", true, false),
        ("wh_gemm_fh", false, true),
        ("wh_gemm_ff", false, false),
    ] {
        let (rows, cols, ntok, batch) = (70usize, 100usize, 37usize, 1usize);
        let w = rng.vec(batch * rows * cols, 0.3);
        let x = rng.vec(batch * ntok * cols, 1.0);
        let bias = rng.vec(rows, 1.0);
        let flags = 1i32; // bias
        let (wb, w_ref): (jllm_metal::Buffer, Vec<f32>) = if half_w {
            upload_half(&mut k, &w)
        } else {
            (k.upload(&w).unwrap(), w.clone())
        };
        let (xb, _) = (k.upload(&x).unwrap(), ());
        let out = k.scratch(ntok as u64 * rows as u64 * 4).unwrap();
        let bb = k.upload(&bias).unwrap();
        k.begin().unwrap();
        k.wh_gemm(
            variant,
            rows as i32,
            cols as i32,
            ntok as i32,
            cols as i32,
            cols as i32,
            rows as i32,
            flags,
            0,
            0,
            0,
            batch as i32,
            &wb,
            &xb,
            &out,
            Some(&bb),
        )
        .unwrap();
        k.commit_and_wait().unwrap();
        let got = out.read_f32(0, ntok * rows);
        let mut want = vec![0f32; ntok * rows];
        for t in 0..ntok {
            for r in 0..rows {
                let mut s = bias[r] as f64;
                for c in 0..cols {
                    let wv = if half_tile && !half_w {
                        f16_to_f32(f32_to_f16(w[r * cols + c])) as f64
                    } else {
                        w_ref[r * cols + c] as f64
                    };
                    s += x[t * cols + c] as f64 * wv;
                }
                want[t * rows + r] = s as f32;
            }
        }
        close(&got, &want, 2e-5, variant);
    }

    // gelu + accumulate + ragged shapes
    let (rows, cols, ntok) = (100usize, 80usize, 5usize);
    let w = rng.vec(rows * cols, 0.3);
    let x = rng.vec(ntok * cols, 1.0);
    let out0 = rng.vec(ntok * rows, 1.0);
    let (wb, w_ref) = upload_half(&mut k, &w);
    let xb = k.upload(&x).unwrap();
    let ob = k.upload(&out0).unwrap();
    k.wh_gemm(
        "wh_gemm_hh",
        rows as i32,
        cols as i32,
        ntok as i32,
        cols as i32,
        cols as i32,
        rows as i32,
        2 | 4,
        0,
        0,
        0,
        1,
        &wb,
        &xb,
        &ob,
        None,
    )
    .unwrap();
    let got = ob.read_f32(0, ntok * rows);
    let mut want = vec![0f32; ntok * rows];
    for t in 0..ntok {
        for r in 0..rows {
            let s: f64 = (0..cols).map(|c| x[t * cols + c] as f64 * w_ref[r * cols + c] as f64).sum();
            want[t * rows + r] = (out0[t * rows + r] as f64 + gelu_ref(s)) as f32;
        }
    }
    close(&got, &want, 2e-5, "wh_gemm_hh gelu+acc");
}

#[test]
fn wh_layernorm_im2col_split_softmax_embed_add() {
    let Some((_g, mut k)) = setup() else { return };
    let mut rng = Rng(12);

    // layernorm, in place and out of place, with an input offset
    let (n, d) = (5usize, 384usize);
    let x = rng.vec(n * d, 3.0);
    let (g, b) = (rng.vec(d, 1.0), rng.vec(d, 1.0));
    let (xb, gb, bb) = (k.upload(&x).unwrap(), k.upload(&g).unwrap(), k.upload(&b).unwrap());
    let ob = k.scratch((n * d * 4) as u64).unwrap();
    k.wh_layernorm(&xb, 0, &ob, &gb, Some(&bb), n as i32, d as i32, 1e-5).unwrap();
    let got = ob.read_f32(0, n * d);
    let mut want = vec![0f32; n * d];
    for t in 0..n {
        let row = &x[t * d..(t + 1) * d];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
        let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
        let inv = 1.0 / (var + 1e-5).sqrt();
        for i in 0..d {
            want[t * d + i] = ((row[i] as f64 - mean) * inv * g[i] as f64 + b[i] as f64) as f32;
        }
    }
    close(&got, &want, 3e-5, "wh_layernorm");
    // in place gives the same bytes
    let ip = k.upload(&x).unwrap();
    k.wh_layernorm(&ip, 0, &ip, &gb, Some(&bb), n as i32, d as i32, 1e-5).unwrap();
    assert_eq!(ip.read_f32(0, n * d), got, "wh_layernorm in place");
    // input byte offset: row at offset 4 * d is row 1 of x
    let ob2 = k.scratch((d * 4) as u64).unwrap();
    k.wh_layernorm(&xb, 4 * d as u64, &ob2, &gb, Some(&bb), 1, d as i32, 1e-5).unwrap();
    close(&ob2.read_f32(0, d), &got[d..2 * d], 1e-6, "wh_layernorm offset");

    // im2col_mel / im2col_s2
    let (c, t) = (5usize, 11usize);
    let mel = rng.vec(c * t, 1.0);
    let emb = k.upload(&mel).unwrap();
    let colb = k.scratch((t * c * 3 * 4) as u64).unwrap();
    k.wh_im2col_mel(&emb, &colb, t as i32, c as i32, t as i32).unwrap();
    let got = colb.read_f32(0, t * c * 3);
    let mut want = vec![0f32; t * c * 3];
    for tt in 0..t {
        for ch in 0..c {
            for tap in 0..3 {
                let i = tt as isize + tap as isize - 1;
                if (0..t as isize).contains(&i) {
                    want[(tt * c + ch) * 3 + tap] = mel[ch * t + i as usize];
                }
            }
        }
    }
    assert_eq!(got, want, "wh_im2col_mel");
    let (tin, t2) = (12usize, 6usize);
    let h = rng.vec(tin * c, 1.0);
    let hb = k.upload(&h).unwrap();
    let col2 = k.scratch((t2 * c * 3 * 4) as u64).unwrap();
    k.wh_im2col_s2(&hb, &col2, t2 as i32, c as i32, tin as i32).unwrap();
    let got = col2.read_f32(0, t2 * c * 3);
    let mut want = vec![0f32; t2 * c * 3];
    for tt in 0..t2 {
        for ch in 0..c {
            for tap in 0..3 {
                let i = 2 * tt as isize + tap as isize - 1;
                if (0..tin as isize).contains(&i) {
                    want[(tt * c + ch) * 3 + tap] = h[i as usize * c + ch];
                }
            }
        }
    }
    assert_eq!(got, want, "wh_im2col_s2");

    // split_heads
    let (n, heads, hd, cap, pos0) = (7usize, 3usize, 8usize, 12usize, 2usize);
    let d = heads * hd;
    let (q, kk, v) = (rng.vec(n * d, 1.0), rng.vec(n * d, 1.0), rng.vec(n * d, 1.0));
    let scale = 0.125f32;
    let (qb, kb, vb) = (k.upload(&q).unwrap(), k.upload(&kk).unwrap(), k.upload(&v).unwrap());
    let qhb = k.scratch((n * d * 4) as u64).unwrap();
    let khb = k.scratch((heads * cap * hd * 4) as u64).unwrap();
    let vtb = k.scratch((heads * cap * hd * 4) as u64).unwrap();
    khb.write_f32(0, &vec![7f32; heads * cap * hd]);
    vtb.write_f32(0, &vec![7f32; heads * cap * hd]);
    k.wh_split_heads(&qb, &kb, &vb, &qhb, &khb, &vtb, n as i32, heads as i32, hd as i32, cap as i32, pos0 as i32, scale, true, true)
        .unwrap();
    let got_q = qhb.read_f32(0, n * d);
    let got_k = khb.read_f32(0, heads * cap * hd);
    let got_v = vtb.read_f32(0, heads * cap * hd);
    for t in 0..n {
        for h in 0..heads {
            for e in 0..hd {
                assert_eq!(got_q[(h * n + t) * hd + e], q[t * d + h * hd + e] * scale);
                assert_eq!(got_k[(h * cap + pos0 + t) * hd + e], kk[t * d + h * hd + e]);
                assert_eq!(got_v[(h * hd + e) * cap + pos0 + t], v[t * d + h * hd + e]);
            }
        }
    }
    for h in 0..heads {
        for p in 0..pos0 {
            for e in 0..hd {
                assert_eq!(got_k[(h * cap + p) * hd + e], 7.0);
                assert_eq!(got_v[(h * hd + e) * cap + p], 7.0);
            }
        }
    }

    // softmax causal and not
    for &(nn, hh, len, causal, p0) in &[(9usize, 2usize, 70usize, true, 3usize), (9, 2, 70, false, 0)] {
        let s = rng.vec(hh * nn * len, 4.0);
        let sb = k.upload(&s).unwrap();
        k.wh_softmax(&sb, nn as i32, hh as i32, len as i32, causal, p0 as i32).unwrap();
        let got = sb.read_f32(0, hh * nn * len);
        let mut want = vec![0f32; hh * nn * len];
        for h in 0..hh {
            for t in 0..nn {
                let vis = if causal { len.min(p0 + t + 1) } else { len };
                let row = &s[(h * nn + t) * len..(h * nn + t + 1) * len];
                let m = row[..vis].iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let e: Vec<f64> = row[..vis].iter().map(|&x| ((x as f64) - m as f64).exp()).collect();
                let z: f64 = e.iter().sum();
                for j in 0..vis {
                    want[(h * nn + t) * len + j] = (e[j] / z) as f32;
                }
            }
        }
        close(&got, &want, 1e-6, "wh_softmax");
    }

    // embed half and float
    for half in [true, false] {
        let (nn, d, vocab, pos0) = (5usize, 40usize, 30usize, 3usize);
        let table = rng.vec(vocab * d, 1.0);
        let pos = rng.vec(20 * d, 1.0);
        let toks: Vec<i32> = (0..nn).map(|i| ((i * 7 + 3) % vocab) as i32).collect();
        let (tb, table_ref): (jllm_metal::Buffer, Vec<f32>) = if half {
            upload_half(&mut k, &table)
        } else {
            (k.upload(&table).unwrap(), table.clone())
        };
        let pb = k.upload(&pos).unwrap();
        let tokb = k.scratch((nn * 4) as u64).unwrap();
        tokb.write_i32(0, &toks);
        let xb = k.scratch((nn * d * 4) as u64).unwrap();
        k.wh_embed(half, &tb, &pb, &tokb, &xb, nn as i32, d as i32, pos0 as i32).unwrap();
        let got = xb.read_f32(0, nn * d);
        let mut want = vec![0f32; nn * d];
        for t in 0..nn {
            for i in 0..d {
                want[t * d + i] = table_ref[toks[t] as usize * d + i] + pos[(pos0 + t) * d + i];
            }
        }
        assert_eq!(got, want, "wh_embed half={half}");
    }

    // wh_add
    let n = 100usize;
    let a = rng.vec(n, 1.0);
    let b = rng.vec(n, 1.0);
    let ab = k.upload(&a).unwrap();
    let bb = k.upload(&b).unwrap();
    k.wh_add(&ab, &bb, n as i32).unwrap();
    let got = ab.read_f32(0, n);
    let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    assert_eq!(got, want, "wh_add");
}
