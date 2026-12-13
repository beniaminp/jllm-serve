//! Port of `audio/Fft.java`, replaced by `rustfft`.
//!
//! The Java class is a hand-written mixed-radix complex FFT in double precision (any length, a plain DFT for large
//! prime factors). `rustfft` computes the same transform for every length (mixed radix, Rader, Bluestein) in
//! double precision; the results agree with the Java ones to about 1e-12 relative (see `tests/audio.rs`), which is
//! far below what the log-mel front end (float output) can see. The API keeps the Java shape: separate real and
//! imaginary arrays in and out, the input left untouched, thread-safe once built.

use rustfft::num_complex::Complex;
use rustfft::{Fft as RustFft, FftPlanner};
use std::sync::Arc;

/// A forward complex FFT of a fixed length.
pub struct Fft {
    n: usize,
    plan: Arc<dyn RustFft<f64>>,
}

impl Fft {
    /// Plans a transform of `n` points.
    ///
    /// # Panics
    /// When `n` is 0 (the Java constructor throws `IllegalArgumentException("fft size 0")`).
    pub fn new(n: usize) -> Fft {
        assert!(n >= 1, "fft size {n}");
        Fft { n, plan: FftPlanner::<f64>::new().plan_fft_forward(n) }
    }

    /// The number of points.
    pub fn size(&self) -> usize {
        self.n
    }

    /// Forward transform of `(xr, xi)` into `(yr, yi)`, all of length `n`; `x` is left untouched.
    pub fn forward(&self, xr: &[f64], xi: &[f64], yr: &mut [f64], yi: &mut [f64]) {
        let n = self.n;
        assert!(xr.len() >= n && xi.len() >= n && yr.len() >= n && yi.len() >= n);
        let mut buf: Vec<Complex<f64>> = (0..n).map(|i| Complex::new(xr[i], xi[i])).collect();
        self.plan.process(&mut buf);
        for (i, c) in buf.iter().enumerate() {
            yr[i] = c.re;
            yi[i] = c.im;
        }
    }
}
