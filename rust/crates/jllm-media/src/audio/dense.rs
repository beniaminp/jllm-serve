//! Port of `audio/Dense.java`: the dense weight matrix of the audio models and the element-wise kernels that go with it.
//!
//! The Java `Dense.mul` is a register-tiled product of its own (4 weight rows x 4 tokens over the Vector API). Here the
//! product is `jllm_cpu::dense::matmul_f32` (the `gemm` crate, docs/30 §30.5), which is the library the plan names for
//! dense f32 weights; the bias and the residual add are applied after it, as Java does. `layer_norm`, `gelu` (with
//! Eigen's float `erf`) and `add_in_place` are the Java code line for line, so their rounding is the Java rounding.
//! Rules: [AGENTS.md](../../../AGENTS.md); chapter: `rust/docs/15-whisper.md`.

#![forbid(unsafe_code)]

use jllm_base::{Error, Result};
use jllm_cpu::ThreadPool;
use jllm_cpu::dense::matmul_f32;

/// A weight matrix `[rows][cols]` in the Hugging Face `[out, in]` layout, with an optional bias. Always resident
/// (the Java code keeps a memory-mapped variant for checkpoints bigger than `audio.resident-mb`; not ported yet).
#[derive(Clone, Debug)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub w: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    /// Whether the checkpoint stored this matrix as `F32` (Java `SafeTensors.Tensor.dtype() == F32`): the Metal
    /// loader (`WhisperMetal.up`) keeps float tiles in `exact` mode only for such matrices; an `F16`/other checkpoint
    /// matrix or a matrix built from raw floats (`Mat::new`, Java's `t == null`) uses half weight tiles. CPU
    /// multiplication ignores this flag (the values in `w` are already floats).
    pub source_f32: bool,
}

impl Mat {
    /// `Mat.of(w, rows, cols, bias)`: the values must be exactly `rows * cols`. Raw floats (`t == null` in Java).
    pub fn new(w: Vec<f32>, rows: usize, cols: usize, bias: Option<Vec<f32>>) -> Result<Mat> {
        Mat::with_source_f32(w, rows, cols, bias, false)
    }

    /// A matrix loaded from a checkpoint tensor; `source_f32` records whether its dtype was `F32`.
    pub fn with_source_f32(
        w: Vec<f32>,
        rows: usize,
        cols: usize,
        bias: Option<Vec<f32>>,
        source_f32: bool,
    ) -> Result<Mat> {
        if w.len() != rows * cols {
            return Err(Error::invalid(format!("matrix {rows}x{cols} has {} values", w.len())));
        }
        if let Some(b) = &bias
            && b.len() != rows
        {
            return Err(Error::invalid(format!(
                "bias of a {rows}x{cols} matrix has {} values",
                b.len()
            )));
        }
        Ok(Mat {
            rows,
            cols,
            w,
            bias,
            source_f32,
        })
    }

    /// Row `r` into `dst` (`Mat.row`: embeddings).
    pub fn row_into(&self, r: usize, dst: &mut [f32]) {
        dst.copy_from_slice(&self.w[r * self.cols..(r + 1) * self.cols]);
    }

    /// `out[t * rows + r] (+)= bias[r] + dot(W[r], x[t * cols ..])` for the `n` rows of `x` (`Dense.mul` with
    /// contiguous operands). `add` adds the result to `out` (a residual connection) instead of overwriting it.
    pub fn apply(&self, pool: &ThreadPool, x: &[f32], n: usize, out: &mut [f32], add: bool) {
        let mut y = vec![0f32; n * self.rows];
        matmul_f32(pool, &self.w, self.rows, self.cols, x, n, &mut y, false);
        for t in 0..n {
            for r in 0..self.rows {
                // Java: `r[..] + bias`, then `out = out + v` for a residual: the same two roundings
                let mut v = y[t * self.rows + r];
                if let Some(b) = &self.bias {
                    v += b[r];
                }
                let o = &mut out[t * self.rows + r];
                *o = if add { *o + v } else { v };
            }
        }
    }
}

/// `Dense.layerNorm`: each of the `n` rows of length `d` of `x` normalised into `out`. The mean and the variance are
/// accumulated in double (as Java does), the normalisation is in float: `(x - m) * inv * gamma + beta`.
pub fn layer_norm(x: &[f32], n: usize, d: usize, gamma: &[f32], beta: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    for t in 0..n {
        let row = &x[t * d..(t + 1) * d];
        let mut mean = 0f64;
        for &v in row {
            mean += v as f64;
        }
        mean /= d as f64;
        let mut var = 0f64;
        for &v in row {
            let c = v as f64 - mean;
            var += c * c;
        }
        var /= d as f64;
        let inv = (1.0 / (var + eps as f64).sqrt()) as f32;
        let m = mean as f32;
        for i in 0..d {
            out[t * d + i] = (row[i] - m) * inv * gamma[i] + beta.map_or(0f32, |b| b[i]);
        }
    }
}

/// `Dense.gelu`: the exact GELU `x * (1 + erf(x / sqrt 2)) / 2`, in place.
pub fn gelu(x: &mut [f32]) {
    for v in x.iter_mut() {
        // 0.70710678118654752 rounded to float is FRAC_1_SQRT_2 (Java's literal)
        *v = 0.5f32 * *v * (1f32 + erf(*v * std::f32::consts::FRAC_1_SQRT_2));
    }
}

/// Eigen's rational approximation of `erf` in float (the one `Dense.erf` uses, so CPU and Metal share it).
/// Argument clamped to `[-4, 4]`; relative error about 1e-7 against the exact function.
#[allow(clippy::excessive_precision)]
pub fn erf(x: f32) -> f32 {
    let x = x.clamp(-4.0, 4.0);
    let x2 = x * x;
    let mut p = -2.72614225801306e-10f32;
    p = p * x2 + 2.77068142495902e-08f32;
    p = p * x2 - 2.10102402082508e-06f32;
    p = p * x2 - 5.69250639462346e-05f32;
    p = p * x2 - 7.34990630326855e-04f32;
    p = p * x2 - 2.95459980854025e-03f32;
    p = (p * x2 - 1.60960333262415e-02f32) * x;
    let mut q = -1.45660718464996e-05f32;
    q = q * x2 - 2.13374055278905e-04f32;
    q = q * x2 - 1.68282697438203e-03f32;
    q = q * x2 - 7.37332916720468e-03f32;
    q = q * x2 - 1.42647390514189e-02f32;
    p / q
}

/// `Dense.add`: `y[i] += x[i]`.
pub fn add_in_place(y: &mut [f32], x: &[f32]) {
    for (a, b) in y.iter_mut().zip(x) {
        *a += *b;
    }
}

/// `y[i] *= s`.
pub fn scale_in_place(y: &mut [f32], s: f32) {
    for v in y.iter_mut() {
        *v *= s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// erf in f64 by its Taylor series (the reference: |x| <= 4 keeps the cancellation below 1e-9).
    fn erf_series(x: f64) -> f64 {
        let mut sum = 0f64;
        let mut term = x; // (-1)^n x^(2n+1) / n!
        for n in 0..200 {
            sum += term / (2 * n + 1) as f64;
            term *= -x * x / (n + 1) as f64;
        }
        2.0 / std::f64::consts::PI.sqrt() * sum
    }

    #[test]
    fn erf_approximation_is_within_float_accuracy() {
        let mut worst = 0f64;
        for i in -400..=400 {
            let x = i as f64 / 100.0;
            let got = erf(x as f32) as f64;
            worst = worst.max((got - erf_series(x)).abs());
        }
        // Eigen's rational form: about 1e-7 in float; asserted with headroom
        assert!(worst < 1e-6, "worst absolute error {worst}");
    }

    #[test]
    fn gelu_is_x_times_the_normal_cdf() {
        let xs: Vec<f32> = (-30..=30).map(|i| i as f32 / 5.0).collect();
        let mut y = xs.clone();
        gelu(&mut y);
        for (x, g) in xs.iter().zip(&y) {
            let want = 0.5 * *x as f64 * (1.0 + erf_series(*x as f64 / std::f64::consts::SQRT_2));
            assert!((*g as f64 - want).abs() < 2e-6, "gelu({x}) = {g}, want {want}");
        }
    }

    #[test]
    fn layer_norm_normalises_and_applies_gamma_beta() {
        let (n, d) = (3usize, 5usize);
        let x: Vec<f32> = (0..n * d).map(|i| ((i * 7 % 11) as f32 - 4.0) * 0.5).collect();
        let gamma = vec![2.0f32; d];
        let beta = vec![0.25f32; d];
        let mut out = vec![0f32; n * d];
        layer_norm(&x, n, d, &gamma, Some(&beta), 1e-5, &mut out);
        for t in 0..n {
            let row = &x[t * d..(t + 1) * d];
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / d as f64;
            let var = row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / d as f64;
            for i in 0..d {
                let want = (row[i] as f64 - mean) / (var + 1e-5).sqrt() * 2.0 + 0.25;
                assert!((out[t * d + i] as f64 - want).abs() < 1e-5, "row {t} col {i}");
            }
        }
    }

    #[test]
    fn mat_apply_is_bias_plus_product_and_adds_for_a_residual() {
        // W = [[1, 2], [3, 4], [5, 6]], bias [10, 20, 30], x = [[1, 1], [0, 2]]
        let m = Mat::new(vec![1., 2., 3., 4., 5., 6.], 3, 2, Some(vec![10., 20., 30.])).unwrap();
        let pool = ThreadPool::new(2);
        let x = [1f32, 1., 0., 2.];
        let mut out = vec![0f32; 6];
        m.apply(&pool, &x, 2, &mut out, false);
        assert_eq!(out, vec![13., 27., 41., 14., 28., 42.]);
        m.apply(&pool, &x, 2, &mut out, true);
        assert_eq!(out, vec![26., 54., 82., 28., 56., 84.]);
    }

    #[test]
    fn a_matrix_with_the_wrong_size_is_refused() {
        let err = Mat::new(vec![0.0; 5], 2, 3, None).unwrap_err();
        assert_eq!(err.to_string(), "matrix 2x3 has 5 values");
    }
}
