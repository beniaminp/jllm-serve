//! Dense f32 matrix products for the weights that are not quantized blocks (the media models, docs/30 §30.5): the
//! `gemm` crate, run single-threaded inside the engine's own [`ThreadPool`] tasks (its own threading must not fight the
//! pool, docs/30 §30.5).
//!
//! Measured on the development machine (4 cores, `bench_matvec --gemm`, rust/docs/05-cpu-kernels.md §5.8): for an f32
//! matrix-vector product `gemm` in pool tasks reads 135 - 165 GB/s from cache and 43 GB/s from memory (151936 x 1024),
//! against 44 - 52 and 18 GB/s for the 8-lane row dots of [`crate::vector::dot`]; so dense f32 weights use this module and the
//! quantized and F16 / BF16 LLM weights keep their own kernels (gemm has no bfloat16, and its f16 form accumulates and
//! stores in f16). `gemm` sums in its own order: results differ from [`crate::vector::dot`] in the last bits.

use crate::pool::ThreadPool;

#[derive(Clone, Copy)]
struct P(*mut f32);
// SAFETY: tasks write disjoint row ranges of the output
unsafe impl Send for P {}
unsafe impl Sync for P {}
impl P {
    fn ptr(self) -> *mut f32 {
        self.0
    }
}

/// `y[m, r] = sum_k w[r, k] * x[m, k]` for `m < n` vectors: `w` is `rows x cols` row major, `x` is `n x cols`, `y` is
/// `n x rows` (row-major per vector, like [`crate::CpuMatmul`]'s output). `acc` adds to `y` instead of overwriting it.
pub fn matmul_f32(pool: &ThreadPool, w: &[f32], rows: usize, cols: usize, x: &[f32], n: usize, y: &mut [f32], acc: bool) {
    assert!(w.len() >= rows * cols && x.len() >= n * cols && y.len() >= n * rows);
    let yp = P(y.as_mut_ptr());
    pool.for_range(rows, 64, |r0, r1| {
        let m = r1 - r0;
        // C (m x n, element (r, v) at y[v * rows + r0 + r]) = W_chunk (m x cols) * X^T (cols x n)
        // SAFETY: the pointers cover the matrices (asserted above); the destination column of vector v at rows r0..r1 is
        // written by this task only; `gemm` is called single-threaded.
        unsafe {
            gemm::gemm(
                m, n, cols, yp.ptr().add(r0), rows as isize, 1, acc, w.as_ptr().add(r0 * cols), 1, cols as isize, x.as_ptr(),
                cols as isize, 1, 1.0, 1.0, false, false, false, gemm::Parallelism::None,
            );
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_a_naive_product() {
        let (rows, cols, n) = (131usize, 70usize, 5usize);
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i * 31 % 17) as f32 - 8.0) * 0.05).collect();
        let x: Vec<f32> = (0..n * cols).map(|i| ((i * 13 % 11) as f32 - 5.0) * 0.1).collect();
        let pool = ThreadPool::new(3);
        for acc in [false, true] {
            let mut y: Vec<f32> = (0..n * rows).map(|i| i as f32 * 0.01).collect();
            let base = y.clone();
            matmul_f32(&pool, &w, rows, cols, &x, n, &mut y, acc);
            for v in 0..n {
                for r in 0..rows {
                    let want: f64 = (0..cols).map(|k| w[r * cols + k] as f64 * x[v * cols + k] as f64).sum::<f64>()
                        + if acc { base[v * rows + r] as f64 } else { 0.0 };
                    assert!((y[v * rows + r] as f64 - want).abs() < 1e-4, "v{v} r{r}: {} vs {want}", y[v * rows + r]);
                }
            }
        }
    }
}
