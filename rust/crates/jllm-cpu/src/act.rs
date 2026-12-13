//! The activation quantizer of `jllm_cpu.c` (`jllm_cpu_quantize`) and the buffers `NativeCpu.Activation` held.
//!
//! The activation vector of a matmul is quantized once to Q8_0-like blocks of 32: `q` int8 in natural order, `d` one f32
//! scale per block (`max|x| / 127`) and `s` the int32 sum of each block's `q` (for the K-quants' min terms, Q4_0's -8
//! offset and Q4_1 / Q5_1's `m` term). `q = rint(x * (1 / d))`, ties to even, exactly like `Int8Kernels.quantize`.
//!
//! Java's `Int8Kernels` stores the block in a permuted `short` layout for its 16-bit lanes; the C library (and this
//! crate) keeps the natural int8 order, so `Int8Kernels.permutedIndex` is only needed to read Java fixtures.

use crate::level::Level;

/// Weights per activation block.
pub const QK: usize = 32;

/// A quantized activation vector, reusable (the buffers grow, they are never shrunk).
#[derive(Clone, Debug, Default)]
pub struct Activation {
    q: Vec<i8>,
    d: Vec<f32>,
    s: Vec<i32>,
    n: usize,
}

impl Activation {
    pub fn new() -> Activation {
        Activation::default()
    }

    /// Number of quantized elements.
    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// The int8 values, natural order.
    pub fn q(&self) -> &[i8] {
        &self.q[..self.n]
    }

    /// One scale per 32 elements.
    pub fn d(&self) -> &[f32] {
        &self.d[..self.n / QK]
    }

    /// The sum of the 32 values of each block.
    pub fn s(&self) -> &[i32] {
        &self.s[..self.n / QK]
    }

    /// Quantizes `x` (a multiple of 32 long) with the best kernel of this CPU.
    pub fn quantize(&mut self, x: &[f32]) {
        self.quantize_at(Level::active(), x);
    }

    /// Quantizes `x` with the kernel of `level` (every level gives the same bits).
    pub fn quantize_at(&mut self, level: Level, x: &[f32]) {
        assert!(x.len().is_multiple_of(QK), "activation of {} elements is not a multiple of {QK}", x.len());
        let n = x.len();
        if self.q.len() < n {
            self.q.resize(n, 0);
            self.d.resize(n / QK, 0.0);
            self.s.resize(n / QK, 0);
        }
        self.n = n;
        match level {
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 | Level::AvxVnni | Level::Avx512Vnni if level.supported() => {
                // SAFETY: the level was checked to be supported, so AVX2 / FMA are available; the slices have
                // n, n / 32 and n / 32 elements (resized above).
                unsafe { x86::quantize(x, &mut self.q[..n], &mut self.d[..n / QK], &mut self.s[..n / QK]) }
            }
            _ => quantize_scalar(x, &mut self.q[..n], &mut self.d[..n / QK], &mut self.s[..n / QK]),
        }
    }
}

/// The reference quantizer: `jllm_cpu_quantize` of the C library.
pub fn quantize_scalar(x: &[f32], q: &mut [i8], d: &mut [f32], s: &mut [i32]) {
    for (b, xb) in x.chunks_exact(QK).enumerate() {
        let mut amax = 0f32;
        for &v in xb {
            let a = v.abs();
            amax = if a > amax { a } else { amax };
        }
        let dd = amax / 127.0;
        let id = if dd != 0.0 { 1.0 / dd } else { 0.0 };
        d[b] = dd;
        let mut sum = 0i32;
        for j in 0..QK {
            let v = (xb[j] * id).round_ties_even() as i32;
            q[b * QK + j] = v as i8;
            sum += v;
        }
        s[b] = sum;
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::QK;
    use std::arch::x86_64::*;

    /// AVX2 quantizer, bit-identical to [`super::quantize_scalar`]: `vcvtps2dq` rounds to nearest even under the
    /// default MXCSR, which is `rintf`.
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn quantize(x: &[f32], q: &mut [i8], d: &mut [f32], s: &mut [i32]) {
        let sign = _mm256_set1_ps(-0.0);
        let fix = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for b in 0..x.len() / QK {
            // SAFETY (whole body): block b of x / q is inside the slices; the loads and stores are unaligned.
            let p = x.as_ptr().add(b * QK);
            let v0 = _mm256_loadu_ps(p);
            let v1 = _mm256_loadu_ps(p.add(8));
            let v2 = _mm256_loadu_ps(p.add(16));
            let v3 = _mm256_loadu_ps(p.add(24));
            // `a > amax ? a : amax`: max_ps(a, amax) returns its second operand when either is NaN, like the C code
            let mut m = _mm256_setzero_ps();
            m = _mm256_max_ps(_mm256_andnot_ps(sign, v0), m);
            m = _mm256_max_ps(_mm256_andnot_ps(sign, v1), m);
            m = _mm256_max_ps(_mm256_andnot_ps(sign, v2), m);
            m = _mm256_max_ps(_mm256_andnot_ps(sign, v3), m);
            let mut t = [0f32; 8];
            _mm256_storeu_ps(t.as_mut_ptr(), m);
            let mut amax = 0f32;
            for a in t {
                amax = if a > amax { a } else { amax };
            }
            let dd = amax / 127.0;
            let id = if dd != 0.0 { 1.0 / dd } else { 0.0 };
            d[b] = dd;
            let idv = _mm256_set1_ps(id);
            let i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, idv));
            let i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, idv));
            let i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, idv));
            let i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, idv));
            let sum = _mm256_add_epi32(_mm256_add_epi32(i0, i1), _mm256_add_epi32(i2, i3));
            let mut st = [0i32; 8];
            _mm256_storeu_si256(st.as_mut_ptr() as *mut __m256i, sum);
            s[b] = st.iter().sum();
            // |q| <= 127, so the saturating packs never saturate; the lane-crossing permute restores the order
            let p01 = _mm256_packs_epi32(i0, i1);
            let p23 = _mm256_packs_epi32(i2, i3);
            let bytes = _mm256_packs_epi16(p01, p23);
            let bytes = _mm256_permutevar8x32_epi32(bytes, fix);
            _mm256_storeu_si256(q.as_mut_ptr().add(b * QK) as *mut __m256i, bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gauss(n: usize, seed: u64) -> Vec<f32> {
        let mut r = seed;
        (0..n)
            .map(|_| {
                let mut s = 0.0;
                for _ in 0..4 {
                    r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    s += (r >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                }
                s * 2.0
            })
            .collect()
    }

    #[test]
    fn worked_example_of_one_block() {
        // amax 2.54 -> d = 2.54/127 = 0.02, id = 50: 1.27 -> 63.5 -> 64 (ties to even), -0.01 -> -0.5 -> 0, 2.54 -> 127
        let mut x = vec![0f32; 32];
        x[0] = 2.54;
        x[1] = 1.27;
        x[2] = -0.01;
        x[3] = -1.0;
        let mut a = Activation::new();
        a.quantize_at(Level::Scalar, &x);
        let d = 2.54f32 / 127.0;
        assert_eq!(a.d()[0], d);
        let id = 1.0 / d;
        assert_eq!(&a.q()[..4], &[(2.54f32 * id).round_ties_even() as i8, (1.27f32 * id).round_ties_even() as i8, 0, -50]);
        assert_eq!(a.q()[0], 127);
        assert_eq!(a.s()[0], a.q().iter().map(|&v| v as i32).sum::<i32>());
    }

    #[test]
    fn ties_go_to_even_and_zero_blocks_are_zero() {
        let mut x = vec![0f32; 64];
        // d = 127/127 = 1, id = 1: 0.5 -> 0, 1.5 -> 2, 2.5 -> 2, -0.5 -> 0, -1.5 -> -2
        x[0] = 127.0;
        x[1] = 0.5;
        x[2] = 1.5;
        x[3] = 2.5;
        x[4] = -0.5;
        x[5] = -1.5;
        let mut a = Activation::new();
        a.quantize_at(Level::Scalar, &x);
        assert_eq!(&a.q()[..6], &[127, 0, 2, 2, 0, -2]);
        assert_eq!(a.d()[1], 0.0);
        assert!(a.q()[32..].iter().all(|&v| v == 0));
        assert_eq!(a.s()[1], 0);
    }

    #[test]
    fn every_level_quantizes_alike() {
        for n in [32usize, 96, 1056, 4096] {
            for seed in 1..6 {
                let mut x = gauss(n, seed);
                if seed == 3 {
                    x.iter_mut().for_each(|v| *v *= 1e-30); // tiny
                }
                if seed == 4 {
                    x[5] = -1e20; // huge
                }
                let mut r = Activation::new();
                r.quantize_at(Level::Scalar, &x);
                for l in Level::all_supported() {
                    let mut a = Activation::new();
                    a.quantize_at(l, &x);
                    assert_eq!(a.q(), r.q(), "{l} q n={n} seed={seed}");
                    assert_eq!(a.s(), r.s(), "{l} s");
                    let (da, dr): (Vec<u32>, Vec<u32>) =
                        (a.d().iter().map(|f| f.to_bits()).collect(), r.d().iter().map(|f| f.to_bits()).collect());
                    assert_eq!(da, dr, "{l} d");
                }
            }
        }
    }
}
