//! The int8 kernels of every level this CPU offers against the scalar level and against an f64 dot product of the
//! dequantized row (NativeCpuCheck.java: "exact" cases with unit scales, random scales within 3e-5 of sum |w x|, odd
//! row counts, activation offsets, accumulation, split tensors).

mod common;
use common::*;
use jllm_cpu::int8::{self, TYPES};
use jllm_cpu::{Activation, Level};
use jllm_formats::{QTensor, QType};

fn cols_for(t: QType) -> Vec<usize> {
    if t.block_size() == 256 { vec![256, 768, 2048] } else { vec![32, 96, 160, 1056, 2048] }
}

/// sum |w_i x_i| of the row against the dequantized activation, and the f64 dot product.
fn reference(w: &QTensor, r: usize, a: &Activation, xb: usize) -> (f64, f64) {
    let cols = w.cols();
    let mut row = vec![0f32; cols];
    w.dequantize_row(r, &mut row);
    let (mut dot, mut abs) = (0f64, 0f64);
    for (i, &wv) in row.iter().enumerate() {
        let b = xb + i / 32;
        let x = a.q()[xb * 32 + i] as f64 * a.d()[b] as f64;
        dot += wv as f64 * x;
        abs += (wv as f64 * x).abs();
    }
    (dot, abs)
}

#[test]
fn scalar_level_equals_the_f64_dot_of_the_dequantized_row() {
    let mut rng = Rng(12345);
    for t in TYPES {
        for cols in cols_for(t) {
            let w = random_tensor(t, 5, cols, &mut rng, false);
            let mut a = Activation::new();
            a.quantize(&gaussian(cols, &mut rng));
            for r in 0..5 {
                let got = int8::dot_row(Level::Scalar, &w, r, &a, 0) as f64;
                let (want, abs) = reference(&w, r, &a, 0);
                assert!((got - want).abs() <= 2e-5 * abs + 1e-30, "{t} {cols} row {r}: {got} vs {want} (sum|wx| {abs})");
            }
        }
    }
}

#[test]
fn every_level_is_exact_with_unit_scales() {
    let mut rng = Rng(777);
    let levels = Level::all_supported();
    println!("levels: {levels:?}");
    for t in TYPES {
        let k = t.block_size() == 256;
        for cols in if k { vec![256, 512] } else { vec![32, 96, 160, 256] } {
            for rows in [1, 3, 7] {
                for small in [false, true] {
                    if k && !small && !matches!(t, QType::Q8_0) {
                        // full-range activations against 6-bit sub-block scales leave the exact range of f32
                        continue;
                    }
                    let w = random_tensor(t, rows, cols, &mut rng, true);
                    let x = exact_activation(cols, if small { 7 } else { 127 }, &mut rng);
                    let mut a = Activation::new();
                    a.quantize(&x);
                    assert_eq!(a.d()[0], 1.0);
                    for r in 0..rows {
                        let want = int8::dot_row(Level::Scalar, &w, r, &a, 0);
                        let (dot, _) = reference(&w, r, &a, 0);
                        assert_eq!(want as f64, dot, "{t} scalar is not the exact integer, {rows}x{cols} row {r}");
                        for &l in &levels {
                            let got = int8::dot_row(l, &w, r, &a, 0);
                            assert_eq!(got.to_bits(), want.to_bits(), "{t} {l} {rows}x{cols} small={small} row {r}: {got} vs {want}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn every_level_is_close_with_random_scales() {
    let mut rng = Rng(4242);
    for t in TYPES {
        for cols in cols_for(t) {
            for rows in [1, 5, 13] {
                let w = random_tensor(t, rows, cols, &mut rng, false);
                let mut a = Activation::new();
                a.quantize(&gaussian(cols, &mut rng));
                for r in 0..rows {
                    let want = int8::dot_row(Level::Scalar, &w, r, &a, 0);
                    let (_, abs) = reference(&w, r, &a, 0);
                    for l in Level::all_supported() {
                        let got = int8::dot_row(l, &w, r, &a, 0);
                        assert!((got - want).abs() as f64 <= 3e-5 * abs + 1e-30, "{t} {l} {rows}x{cols} row {r}: {got} vs {want}");
                    }
                }
            }
        }
    }
}

#[test]
fn offsets_accumulate_and_untouched_outputs() {
    let mut rng = Rng(99);
    for t in TYPES {
        let cols = if t.block_size() == 256 { 512 } else { 160 };
        let w = random_tensor(t, 11, cols, &mut rng, false);
        let xblock = 3;
        let mut a = Activation::new();
        a.quantize(&gaussian(cols + xblock * 32, &mut rng));
        for l in Level::all_supported() {
            let mut out: Vec<f32> = (0..20).map(|i| i as f32 * 0.25).collect();
            let base = out.clone();
            int8::dot_rows(l, &w, 2, 9, &a, xblock, &mut out[5..], true);
            for i in 0..20 {
                let r = i as i64 - 5 + 2;
                if !(2..9).contains(&r) {
                    assert_eq!(out[i], base[i], "{t} {l}: output {i} outside the rows changed");
                    continue;
                }
                let (dot, abs) = reference(&w, r as usize, &a, xblock);
                let want = base[i] as f64 + dot;
                assert!((out[i] as f64 - want).abs() <= 3e-5 * (abs + base[i].abs() as f64), "{t} {l} row {r}: {} vs {want}", out[i]);
            }
        }
    }
}

#[test]
fn split_tensors_route_rows_across_the_part_boundaries() {
    let mut rng = Rng(5);
    for t in [QType::Q4_0G, QType::Q8_0G, QType::Q4_K, QType::Q5_K, QType::Q6_K, QType::Q4_1, QType::Q3_K, QType::IQ4_NL] {
        for interleave in [0usize, 6] {
            let cols = if t.block_size() == 256 { 256 } else { 96 };
            let a1 = random_tensor(t, 24, cols, &mut rng, false);
            let a2 = random_tensor(t, 24, cols, &mut rng, false);
            let Ok(w) = QTensor::split(a1, a2, interleave) else { continue };
            let mut a = Activation::new();
            a.quantize(&gaussian(cols, &mut rng));
            for l in Level::all_supported() {
                for (r0, r1) in [(0, 48), (3, 31), (5, 7), (23, 25), (11, 12)] {
                    let mut out = vec![f32::NAN; r1 - r0];
                    int8::dot_rows(l, &w, r0, r1, &a, 0, &mut out, false);
                    for r in r0..r1 {
                        let (dot, abs) = reference(&w, r, &a, 0);
                        assert!((out[r - r0] as f64 - dot).abs() <= 3e-5 * abs + 1e-30, "{t} {l} il={interleave} row {r}");
                    }
                }
            }
        }
    }
}

#[test]
fn has_kernel_reports_the_levels_tables() {
    for t in TYPES {
        assert!(int8::has_kernel(Level::Scalar, t));
        for l in Level::all_supported() {
            if l != Level::Scalar {
                // Q2_K has no AArch64 NEON / dotprod kernel: `kernel` falls back to scalar there (docs 05, PORTING C2).
                let aarch64_fallback = cfg!(target_arch = "aarch64") && t == QType::Q2_K && matches!(l, Level::Neon | Level::NeonDotprod);
                assert_eq!(int8::has_kernel(l, t), !aarch64_fallback, "{t} {l}");
            }
        }
    }
    assert!(!int8::has_kernel(Level::Scalar, QType::F16));
}
