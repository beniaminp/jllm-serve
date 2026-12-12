//! The quantizers and the QTensor layout against the Java engine's output (`fixtures/golden/quant`, written by
//! `xtask/scripts/gen-quant-golden.sh`), re-expressions of `Q2KCheck`, `Q6KCheck` (docs/30 §30.9.4 F2), and the
//! engine's Q4_0 / Q8_0 quantizers against the `gguf` package's.
#![allow(clippy::needless_range_loop)] // the checks mirror the Java loops
mod common;

use common::*;
use jllm_formats::halves::f32_to_f16;
use jllm_formats::qtensor::{self, PAGE};
use jllm_formats::{q2k, q6k};
use jllm_formats::{Bytes, QTensor, QTensorBuilder, QType};

fn qtype_of(name: &str) -> QType {
    QType::ALL.into_iter().find(|t| t.name() == name).unwrap()
}

/// Java's QTensor.quantize bytes, dequantized rows and dot products are reproduced bit for bit.
#[test]
fn quantizers_match_java_bit_for_bit() {
    let dir = golden().join("quant");
    let index = read_json(&dir.join("index.json"));
    let cases = index.as_object().unwrap();
    assert_eq!(cases.len(), 12);
    for (name, e) in cases {
        let t = qtype_of(e.str("type", ""));
        let rows = e.num("rows", 0) as usize;
        let cols = e.num("cols", 0) as usize;
        let input = read_f32(&dir.join(format!("{name}.in.f32")));
        let want_q = std::fs::read(dir.join(format!("{name}.q"))).unwrap();
        let want_deq = read_f32(&dir.join(format!("{name}.deq.f32")));
        let q = QTensor::quantize(t, rows, cols, &|r, dst| dst.copy_from_slice(&input[r * cols..(r + 1) * cols])).unwrap();

        // the layout functions
        assert_eq!(q.scales_offset() as i64, e.num("scales_offset", -1), "{name} scales offset");
        assert_eq!(q.byte_size() as i64, e.num("byte_size", -1), "{name} byte size");
        assert_eq!(qtensor::byte_size(t, rows, cols) as i64, e.num("byte_size", -1), "{name} byte_size()");
        assert_eq!(q.row_offset(1) as i64, e.num("row_offset_1", -1), "{name} row offset");
        assert_eq!(q.data().len() % PAGE, 0, "{name} is padded to pages");
        assert_eq!(q.data().as_ptr() as usize % PAGE, 0, "{name} is page aligned");
        assert_eq!(want_q.len() as i64, e.num("q_bytes", -1));

        // the bytes (blocks, scales)
        let got = &q.data()[..want_q.len()];
        if let Some(i) = got.iter().zip(&want_q).position(|(a, b)| a != b) {
            panic!("{name}: byte {i} of {}: got {:#04x}, Java {:#04x}", want_q.len(), got[i], want_q[i]);
        }
        // everything after the scale region is zero padding
        assert!(q.data()[want_q.len()..].iter().all(|&b| b == 0), "{name} padding");

        // dequantization
        let mut row = vec![0f32; cols];
        for r in 0..rows {
            q.dequantize_row(r, &mut row);
            if let Some((i, a, b)) = first_diff(&row, &want_deq[r * cols..(r + 1) * cols]) {
                panic!("{name} row {r} element {i}: got {a}, Java {b}");
            }
        }

        // the scalar reference dot product
        if let Some(bits) = e.list("dot_bits") {
            let x = read_f32(&dir.join(format!("{name}.x.f32")));
            for r in 0..rows {
                let d = match t {
                    QType::Q2_K => q2k::dot_row(q.row_bytes(r), cols, &x),
                    QType::Q6_K => q6k::dot_row(q.row_bytes(r), cols, &x),
                    _ => unreachable!(),
                };
                assert_eq!(d.to_bits() as i64, bits[r].as_i64().unwrap(), "{name} dot of row {r}: {d}");
            }
        }
        eprintln!("ok {name}: {} bytes", want_q.len());
    }
}

/// `Q2KCheck` / `Q6KCheck`: a Q2_K / Q6_K tensor's layout for a row length that is a multiple of 256 and one that is not.
#[test]
fn k_quant_layouts() {
    for (t, bytes, block) in [(QType::Q2_K, 84usize, 256usize), (QType::Q6_K, 210, 256)] {
        for cols in [1024usize, 320] {
            let src = vec![0.25f32; cols];
            let q = QTensor::quantize(t, 8, cols, &|_, d| d.copy_from_slice(&src)).unwrap();
            let nsb = cols.div_ceil(block);
            assert_eq!(q.blocks_per_row(), nsb);
            assert_eq!(q.byte_size(), PAGE, "{t} {cols}: no scale region, one page");
            assert_eq!(q.row_offset(1), nsb * bytes);
        }
    }
}

fn lcg(seed: u64) -> impl FnMut() -> f64 {
    // a deterministic uniform [0, 1) source (the Java checks use java.util.Random; the bounds below do not depend on it)
    let mut s = seed;
    move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 11) as f64) / ((1u64 << 53) as f64)
    }
}

fn gaussian(u: &mut impl FnMut() -> f64) -> f64 {
    let (a, b) = (u().max(1e-12), u());
    (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
}

fn f16r(v: f32) -> f32 {
    jllm_formats::halves::f16_to_f32(f32_to_f16(v))
}

/// Q2KCheck.exactRoundTrip: rows on the Q2_K grid come back to float rounding.
#[test]
fn q2k_exact_round_trip_of_on_grid_rows() {
    for cols in [1024usize, 320] {
        let mut u = lcg(7);
        let rows = 8;
        let mut src = vec![vec![0f32; cols]; rows];
        for r in 0..rows {
            let mut sb = 0;
            while sb * q2k::BLOCK < cols {
                let d = f16r(0.0005 + 0.004 * u() as f32);
                let dmin = f16r(0.0005 + 0.004 * u() as f32);
                let nsub = q2k::BLOCK.min(cols - sb * q2k::BLOCK) / q2k::SUB;
                let mut sc: Vec<i32> = (0..nsub).map(|_| 1 + (u() * 15.0) as i32).collect();
                let mut m: Vec<i32> = (0..nsub).map(|_| (u() * 16.0) as i32).collect();
                sc[(u() * nsub as f64) as usize] = 15; // d = max(scale)/15 and dmin = max(min)/15 must land on d / dmin
                m[(u() * nsub as f64) as usize] = 15;
                for j in 0..nsub {
                    for l in 0..q2k::SUB {
                        let q = if l == 0 { 0 } else if l == 1 { 3 } else { (u() * 4.0) as i32 };
                        src[r][sb * q2k::BLOCK + j * q2k::SUB + l] = d * sc[j] as f32 * q as f32 - dmin * m[j] as f32;
                    }
                }
                sb += 1;
            }
        }
        let q = QTensor::quantize(QType::Q2_K, rows, cols, &|r, d| d.copy_from_slice(&src[r])).unwrap();
        let mut back = vec![0f32; cols];
        let mut max_err = 0f32;
        for r in 0..rows {
            q.dequantize_row(r, &mut back);
            for i in 0..cols {
                max_err = max_err.max((back[i] - src[r][i]).abs());
            }
        }
        assert!(max_err <= 1e-6, "q2k exact round trip of on-grid rows (cols {cols}): max error {max_err}");
    }
}

/// Q6KCheck.exactRoundTrip.
#[test]
fn q6k_exact_round_trip_of_on_grid_rows() {
    for cols in [1024usize, 320] {
        let mut u = lcg(7);
        let rows = 8;
        let mut src = vec![vec![0f32; cols]; rows];
        for r in 0..rows {
            let mut sb = 0;
            while sb * q6k::BLOCK < cols {
                // one sub-block has |scale| = 128 d so that the quantizer's d = -max_scale / 128 lands on d0
                let d0 = f16r(0.0002 + 0.002 * u() as f32);
                let nsub = q6k::BLOCK.min(cols - sb * q6k::BLOCK) / q6k::SUB;
                let mut k: Vec<i32> = (0..nsub).map(|_| 1 + (u() * 127.0) as i32).collect();
                k[(u() * nsub as f64) as usize] = 128;
                for j in 0..nsub {
                    let minus_at = (u() * 16.0) as usize;
                    for l in 0..q6k::SUB {
                        let q = if l == minus_at {
                            -32
                        } else if l == (minus_at + 1) % q6k::SUB {
                            31
                        } else {
                            (u() * 64.0) as i32 - 32
                        };
                        src[r][sb * q6k::BLOCK + j * q6k::SUB + l] = d0 * k[j] as f32 * q as f32;
                    }
                }
                sb += 1;
            }
        }
        let q = QTensor::quantize(QType::Q6_K, rows, cols, &|r, d| d.copy_from_slice(&src[r])).unwrap();
        let mut back = vec![0f32; cols];
        let mut max_rel = 0f32;
        for r in 0..rows {
            q.dequantize_row(r, &mut back);
            let amax = src[r].iter().fold(0f32, |m, v| m.max(v.abs()));
            for i in 0..cols {
                max_rel = max_rel.max((back[i] - src[r][i]).abs() / amax);
            }
        }
        assert!(max_rel <= 1e-5, "q6k exact round trip of on-grid rows (cols {cols}): max error {max_rel} of the row max");
    }
}

fn gaussian_rows(seed: u64, rows: usize, cols: usize) -> Vec<Vec<f32>> {
    let mut u = lcg(seed);
    (0..rows)
        .map(|_| {
            let mut row: Vec<f32> = (0..cols).map(|_| (gaussian(&mut u) * 0.02) as f32).collect();
            let at = (u() * cols as f64) as usize;
            row[at] *= 6.0; // one outlier per row, as in real attention matrices
            row
        })
        .collect()
}

/// Q2KCheck.randomRows: error bounds of the format and the dot product against dequantize-then-dot in f64.
#[test]
fn q2k_random_rows_error_bounds() {
    for cols in [1024usize, 320] {
        let (rows, src) = (64, gaussian_rows(11, 64, cols));
        let q = QTensor::quantize(QType::Q2_K, rows, cols, &|r, d| d.copy_from_slice(&src[r])).unwrap();
        let mut u = lcg(5);
        let x: Vec<f32> = (0..cols).map(|_| (u() * 2.0 - 1.0) as f32).collect();
        let mut back = vec![0f32; cols];
        let (mut sum_err2, mut sum_w2, mut worst_ratio, mut worst_dot) = (0f64, 0f64, 0f32, 0f64);
        for r in 0..rows {
            q.dequantize_row(r, &mut back);
            let mut sb = 0;
            while sb * q2k::BLOCK < cols {
                let n = q2k::BLOCK.min(cols - sb * q2k::BLOCK);
                let (mut widest, mut max_err) = (0f32, 0f32);
                for j in 0..n / q2k::SUB {
                    let (mut lo, mut hi) = (f32::MAX, -f32::MAX);
                    for l in 0..q2k::SUB {
                        let i = sb * q2k::BLOCK + j * q2k::SUB + l;
                        lo = lo.min(src[r][i].min(0.0)); // the min is clamped to <= 0 by the format
                        hi = hi.max(src[r][i]);
                        let e = (back[i] - src[r][i]).abs();
                        max_err = max_err.max(e);
                        sum_err2 += (e as f64).powi(2);
                        sum_w2 += (src[r][i] as f64).powi(2);
                    }
                    widest = widest.max(hi - lo);
                }
                worst_ratio = worst_ratio.max(max_err / widest);
                sb += 1;
            }
            let (mut refd, mut mag) = (0f64, 0f64);
            for i in 0..cols {
                refd += back[i] as f64 * x[i] as f64;
                mag += (back[i] as f64 * x[i] as f64).abs();
            }
            let scalar = q2k::dot_row(q.row_bytes(r), cols, &x) as f64;
            worst_dot = worst_dot.max((scalar - refd).abs() / mag);
        }
        let rms_rel = (sum_err2 / sum_w2).sqrt();
        assert!(worst_ratio <= 0.3, "q2k random rows (cols {cols}): max error = {worst_ratio:.3} x widest sub-block range");
        assert!(worst_dot <= 1e-4, "q2k scalar dot vs dequantize-then-dot (cols {cols}): {worst_dot:e}");
        eprintln!("q2k cols {cols}: max error {worst_ratio:.3} x range, rms {:.1}% of rms weight", 100.0 * rms_rel);
    }
}

/// Q6KCheck.randomRows.
#[test]
fn q6k_random_rows_error_bounds() {
    for cols in [1024usize, 320] {
        let (rows, src) = (64, gaussian_rows(11, 64, cols));
        let q = QTensor::quantize(QType::Q6_K, rows, cols, &|r, d| d.copy_from_slice(&src[r])).unwrap();
        let mut u = lcg(5);
        let x: Vec<f32> = (0..cols).map(|_| (u() * 2.0 - 1.0) as f32).collect();
        let mut back = vec![0f32; cols];
        let (mut sum_err2, mut sum_w2, mut worst_ratio, mut worst_dot) = (0f64, 0f64, 0f32, 0f64);
        for r in 0..rows {
            q.dequantize_row(r, &mut back);
            let mut sb = 0;
            while sb * q6k::BLOCK < cols {
                let n = q6k::BLOCK.min(cols - sb * q6k::BLOCK);
                let (mut amax, mut max_err) = (0f32, 0f32);
                for i in sb * q6k::BLOCK..sb * q6k::BLOCK + n {
                    amax = amax.max(src[r][i].abs());
                    let e = (back[i] - src[r][i]).abs();
                    max_err = max_err.max(e);
                    sum_err2 += (e as f64).powi(2);
                    sum_w2 += (src[r][i] as f64).powi(2);
                }
                worst_ratio = worst_ratio.max(max_err / amax);
                sb += 1;
            }
            let (mut refd, mut mag) = (0f64, 0f64);
            for i in 0..cols {
                refd += back[i] as f64 * x[i] as f64;
                mag += (back[i] as f64 * x[i] as f64).abs();
            }
            let scalar = q6k::dot_row(q.row_bytes(r), cols, &x) as f64;
            worst_dot = worst_dot.max((scalar - refd).abs() / mag);
        }
        let rms_rel = (sum_err2 / sum_w2).sqrt();
        assert!(worst_ratio <= 0.04, "q6k random rows (cols {cols}): max error = {worst_ratio:.4} x super-block max");
        assert!(rms_rel <= 0.03, "q6k rms error under 3% of the rms weight ({rms_rel})");
        assert!(worst_dot <= 1e-4, "q6k scalar dot vs dequantize-then-dot (cols {cols}): {worst_dot:e}");
    }
}

/// Q6KCheck.zeroRow.
#[test]
fn q6k_zero_row_stays_zero() {
    let q = QTensor::quantize(QType::Q6_K, 2, 512, &|_, d| d.fill(0.0)).unwrap();
    let mut back = vec![1f32; 512];
    q.dequantize_row(1, &mut back);
    assert!(back.iter().all(|&v| v == 0.0));
    assert!(q.data().iter().all(|&b| b == 0));
}

/// The engine's Q4_0 / Q8_0 quantizers against the `gguf` package's (same scheme; the engine keeps the f32 scale, the
/// file an f16 of it; gaussian input has no exact halves, where Java's `Math.round` and numpy's rounding differ).
#[test]
fn q4_0_and_q8_0_agree_with_the_gguf_package() {
    let dir = golden().join("quantizer-gguf");
    let index = read_json(&dir.join("index.json"));
    for (name, e) in index.as_object().unwrap() {
        let t = qtype_of(e.str("type", ""));
        let rows = e.num("rows", 0) as usize;
        let cols = e.num("cols", 0) as usize;
        let input = read_f32(&dir.join(e.str("in", "")));
        let theirs = std::fs::read(dir.join(e.str("bin", ""))).unwrap();
        let q = QTensor::quantize(t, rows, cols, &|r, d| d.copy_from_slice(&input[r * cols..(r + 1) * cols])).unwrap();
        let (bb, fb) = if t == QType::Q4_0 { (16, 18) } else { (32, 34) }; // engine block bytes, file block bytes
        let nb = cols / 32;
        for r in 0..rows {
            for b in 0..nb {
                let file_block = &theirs[(r * nb + b) * fb..(r * nb + b + 1) * fb];
                let their_d = u16::from_le_bytes([file_block[0], file_block[1]]);
                assert_eq!(f32_to_f16(q.scale(r, b)), their_d, "{name} row {r} block {b}: scale");
                let mine = &q.row_bytes(r)[b * bb..(b + 1) * bb];
                assert_eq!(mine, &file_block[2..], "{name} row {r} block {b}: quants");
            }
        }
    }
}

/// Java `Math.round` on exact halves (docs in QTensor.quantizeBlockQ8): -2.5 -> -2, 2.5 -> 3, unlike C's roundf.
#[test]
fn q8_0_rounds_halves_up() {
    let mut row = vec![0f32; 32];
    row[0] = 127.0; // d = 1
    row[1] = 2.5;
    row[2] = -2.5;
    row[3] = 0.5;
    row[4] = -0.5;
    let q = QTensor::quantize(QType::Q8_0, 1, 32, &|_, d| d.copy_from_slice(&row)).unwrap();
    assert_eq!(q.scale(0, 0), 1.0);
    let b = q.row_bytes(0);
    assert_eq!((b[0] as i8, b[1] as i8, b[2] as i8, b[3] as i8, b[4] as i8), (127, 3, -2, 1, 0));
}

#[test]
fn layout_of_a_small_q4_0_tensor() {
    // the doc comment's example: rows = 2, cols = 64 -> 2 blocks of 16 bytes per row, scales at 64, one page
    assert_eq!(qtensor::blocks_per_row(QType::Q4_0, 64), 2);
    assert_eq!(qtensor::scales_offset(QType::Q4_0, 2, 64), 64);
    assert_eq!(qtensor::byte_size(QType::Q4_0, 2, 64), PAGE);
    assert_eq!(qtensor::scales_offset(QType::Q8_0, 3, 64), 192); // 3 * 2 * 32 = 192, already a multiple of 64
    assert_eq!(qtensor::scales_offset(QType::Q4_0, 3, 32), 64); // 48 rounded up to 64
    // 1000 x 4096 Q8_0: 4 096 000 bytes of blocks, 512 000 of scales, 4 608 000 rounded up to 282 pages
    assert_eq!(qtensor::byte_size(QType::Q8_0, 1000, 4096), 282 * PAGE);
    let q = QTensor::quantize(QType::Q4_0, 2, 64, &|r, d| {
        for (i, v) in d.iter_mut().enumerate() {
            *v = (i as f32 - 31.5) * (r + 1) as f32;
        }
    })
    .unwrap();
    assert_eq!(q.scale(1, 1), q.scale(1, 1)); // readable
    assert_eq!(q.scale_offset(1), 64 + 2 * 4);
    assert!(q.scale(0, 0) > 0.0 && q.scale(1, 0) > q.scale(0, 0));
    // an engine Q4_0 tensor wrapped again by view() is the same tensor
    let again = QTensor::view(QType::Q4_0, 2, 64, q.data().clone()).unwrap();
    let (mut a, mut b) = (vec![0f32; 64], vec![0f32; 64]);
    q.dequantize_row(1, &mut a);
    again.dequantize_row(1, &mut b);
    assert_eq!(a, b);
    assert!(QTensor::view(QType::Q4_0, 2, 64, Bytes::from_vec(vec![0; 100])).is_err());
}

#[test]
fn mapped_views_check_their_size_and_geometry() {
    let ok = QTensor::mapped(QType::Q8_0G, 2, 64, Bytes::from_vec(vec![0; 2 * 2 * 34])).unwrap();
    assert!(ok.is_mapped() && !ok.is_split());
    assert!(QTensor::mapped(QType::Q8_0G, 2, 64, Bytes::from_vec(vec![0; 100])).is_err());
    assert!(QTensor::mapped(QType::Q8_0G, 2, 40, Bytes::from_vec(vec![0; 2 * 34])).is_err());
    assert!(QTensor::mapped(QType::Q4_0, 1, 32, Bytes::from_vec(vec![0; 16])).is_err(), "engine layouts are not views");
    assert!(QTensor::mapped(QType::Q2_K, 1, 256, Bytes::from_vec(vec![0; 84])).is_ok());
    assert!(QTensor::quantize(QType::Q4_K, 1, 256, &|_, _| {}).is_err(), "the engine does not quantize to GGUF types");
    assert!(QTensor::quantize(QType::Q8_0, 1, 33, &|_, _| {}).is_err());
    assert!(QTensorBuilder::try_new(QType::Q4_K, 1, 100).is_err());
}

/// `setRows`, `gatherExperts`, `split` / `partOf` / `partRow`.
#[test]
fn rows_experts_and_split_tensors() {
    let (rows, cols) = (6usize, 64usize);
    let src = |r: usize, d: &mut [f32]| {
        for (i, v) in d.iter_mut().enumerate() {
            *v = ((r * 31 + i * 7) % 23) as f32 - 11.0;
        }
    };
    for t in [QType::Q4_0, QType::Q8_0, QType::Q2_K] {
        let full = QTensor::quantize(t, rows, cols, &src).unwrap();
        // gather experts [4, 1] out of 3 experts of 2 rows each
        let g = full.gather_experts(&[2, 0], 2).unwrap();
        assert_eq!((g.rows(), g.cols()), (4, cols));
        let (mut a, mut b) = (vec![0f32; cols], vec![0f32; cols]);
        for (i, e) in [2usize, 0].into_iter().enumerate() {
            for k in 0..2 {
                g.dequantize_row(i * 2 + k, &mut a);
                full.dequantize_row(e * 2 + k, &mut b);
                assert_eq!(a, b, "{t} expert {e} row {k}");
            }
        }
        assert_eq!(g.byte_size(), qtensor::byte_size(t, 4, cols));
        // set_rows: copy two tensors into one of the stacked layout
        let top = QTensor::quantize(t, 3, cols, &src).unwrap();
        let bottom = QTensor::quantize(t, 3, cols, &|r, d| src(r + 3, d)).unwrap();
        let mut b = QTensorBuilder::new(t, 6, cols);
        b.set_rows(0, &top).unwrap();
        b.set_rows(3, &bottom).unwrap();
        assert!(b.set_rows(4, &bottom).is_err());
        let stacked = b.finish();
        let (mut x, mut y) = (vec![0f32; cols], vec![0f32; cols]);
        for r in 0..6 {
            stacked.dequantize_row(r, &mut x);
            full.dequantize_row(r, &mut y);
            assert_eq!(x, y, "{t} stacked row {r}");
        }
        assert_eq!(stacked.data().as_slice(), full.data().as_slice(), "{t}: stacking is byte-identical to quantizing at once");
    }

    // split GGUF views: dense (interleave 0) and per expert
    let mk = |seed: u8| {
        let bytes: Vec<u8> = (0..4 * 2 * 34).map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed)).collect();
        // d = 1.0 in every block so that the values are finite
        let mut bytes = bytes;
        for blk in bytes.chunks_exact_mut(34) {
            blk[0] = 0x00;
            blk[1] = 0x3C;
        }
        QTensor::mapped(QType::Q8_0G, 4, 64, Bytes::from_vec(bytes)).unwrap()
    };
    let (gate, up) = (mk(1), mk(2));
    let dense = QTensor::split(gate.clone(), up.clone(), 0).unwrap();
    assert!(dense.is_split() && dense.rows() == 8 && dense.interleave() == 0);
    assert_eq!(dense.part_row(5), 1);
    assert_eq!(dense.part_of(5).data().as_slice(), up.data().as_slice());
    assert_eq!(dense.part_of(3).data().as_slice(), gate.data().as_slice());
    assert_eq!(dense.byte_size(), gate.byte_size() + up.byte_size());
    let experts = QTensor::split(gate.clone(), up.clone(), 2).unwrap(); // 2 experts, m = 2: rows e*4 + k
    let want = [(false, 0), (false, 1), (true, 0), (true, 1), (false, 2), (false, 3), (true, 2), (true, 3)];
    for (r, (is_up, row)) in want.into_iter().enumerate() {
        assert_eq!(experts.part_row(r), row, "logical row {r}");
        let part = experts.part_of(r);
        assert_eq!(part.data().as_slice(), if is_up { up.data().as_slice() } else { gate.data().as_slice() });
    }
    // dequantizing through the split equals dequantizing the part
    let (mut a, mut b) = (vec![0f32; 64], vec![0f32; 64]);
    experts.dequantize_row(6, &mut a);
    up.dequantize_row(2, &mut b);
    assert_eq!(a, b);
    // gather: expert 1 then expert 0
    let g = experts.gather_experts(&[1, 0], 4).unwrap();
    assert!(g.is_split() && g.rows() == 8);
    g.dequantize_row(0, &mut a);
    gate.dequantize_row(2, &mut b);
    assert_eq!(a, b);
    g.dequantize_row(6, &mut a); // gathered expert 1 (= original 0), up half, its first row
    up.dequantize_row(0, &mut b);
    assert_eq!(a, b);
    assert!(dense.gather_experts(&[0], 4).is_err());
    // invalid stacks
    assert!(QTensor::split(gate.clone(), mk(3).clone(), 3).is_err()); // 4 rows % 3
    let q4 = QTensor::quantize(QType::Q4_0, 4, 64, &|_, d| d.fill(1.0)).unwrap();
    assert!(QTensor::split(q4.clone(), q4, 0).is_err(), "engine layouts cannot be split");
    assert!(QTensor::split(dense.clone(), dense, 0).is_err(), "a split tensor cannot be split again");
}
