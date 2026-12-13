//! Port of the float paths of cpu/GgufKernels.java, Q2KKernels.java, Q6KKernels.java and the Q4_0 / Q8_0 half of
//! `VectorKernels.dotRow` / `dequantRow`: a quantized weight row times a float activation.
//!
//! Java widens the quantized bytes to floats in vector registers and consumes them with FMAs (`d * sum(q x)` per block).
//! Here a row is decoded with the exact scalar decoders of `jllm-formats` (the semantic definition of every format, checked
//! bit for bit against the `gguf` package) and the decoded floats go through the 8-lane [`vector::dot`]. The two differ
//! by float rounding only (`(q d) x` against `d (q x)`: about 1e-6 of the sum of the absolute products), which the tests
//! bound. Decoding a row costs one pass over a cache-resident scratch row; these paths are the prefill tiles and the
//! decode fallback for types without an int8 kernel, not the decode hot path (that is [`crate::int8`]).
//!
//! F16 and BF16 rows are not decoded first: they are converted 16 elements at a time straight into the dot's lane
//! accumulators.

use crate::vector::{self, lane_sum8};
use jllm_formats::halves::{bf16_to_f32, f16_to_f32};
use jllm_formats::{QTensor, QType};

/// Dequantizes row `r` of `w` (any type, split tensors included) into `dst[..cols]`.
pub fn dequant_row(w: &QTensor, r: usize, dst: &mut [f32]) {
    w.dequantize_row(r, dst);
}

/// Dot product of row `r` of `w` with `x[..cols]`; `scratch` (grown to `cols` when needed) holds the decoded row.
pub fn dot_row(w: &QTensor, r: usize, x: &[f32], scratch: &mut Vec<f32>) -> f32 {
    if w.is_split() {
        return dot_row(w.part_of(r), w.part_row(r), x, scratch);
    }
    let cols = w.cols();
    match w.qtype() {
        QType::F16 => dot_halves(w.row_bytes(r), &x[..cols], false),
        QType::BF16 => dot_halves(w.row_bytes(r), &x[..cols], true),
        _ => {
            if scratch.len() < cols {
                scratch.resize(cols, 0.0);
            }
            w.dequantize_row(r, &mut scratch[..cols]);
            vector::dot(&scratch[..cols], &x[..cols])
        }
    }
}

#[inline(always)]
fn dot_halves_imp(row: &[u8], x: &[f32], bf: bool) -> f32 {
    let n = x.len();
    let conv = |i: usize| {
        let h = u16::from_le_bytes([row[2 * i], row[2 * i + 1]]);
        if bf { bf16_to_f32(h) } else { f16_to_f32(h) }
    };
    let mut a0 = [0f32; 8];
    let mut a1 = [0f32; 8];
    let mut i = 0;
    while i + 16 <= n {
        for l in 0..8 {
            a0[l] = conv(i + l).mul_add(x[i + l], a0[l]);
            a1[l] = conv(i + 8 + l).mul_add(x[i + 8 + l], a1[l]);
        }
        i += 16;
    }
    let mut s = lane_sum8([0, 1, 2, 3, 4, 5, 6, 7].map(|l| a0[l] + a1[l]));
    while i < n {
        s += conv(i) * x[i];
        i += 1;
    }
    s
}

/// F16C / AVX2 form of [`dot_halves_imp`]: eight halves converted per instruction (`vcvtph2ps`, exact like
/// `f16_to_f32`; bfloat16 is a 16-bit shift), the same two 8-lane FMA accumulators, so the bits are the same.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_halves_avx(row: &[u8], x: &[f32], bf: bool) -> f32 {
    use std::arch::x86_64::*;
    let n = x.len();
    assert!(row.len() >= 2 * n);
    // SAFETY (whole body): every load stays below 2 * n bytes of `row` and n floats of `x` (asserted / loop bounds)
    unsafe {
        let load = |i: usize| {
            let h = _mm_loadu_si128(row.as_ptr().add(2 * i) as *const __m128i);
            if bf { _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16)) } else { _mm256_cvtph_ps(h) }
        };
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        let mut i = 0;
        while i + 16 <= n {
            a0 = _mm256_fmadd_ps(load(i), _mm256_loadu_ps(x.as_ptr().add(i)), a0);
            a1 = _mm256_fmadd_ps(load(i + 8), _mm256_loadu_ps(x.as_ptr().add(i + 8)), a1);
            i += 16;
        }
        let mut t = [0f32; 8];
        _mm256_storeu_ps(t.as_mut_ptr(), _mm256_add_ps(a0, a1));
        let mut s = lane_sum8(t);
        while i < n {
            let h = u16::from_le_bytes([row[2 * i], row[2 * i + 1]]);
            s += if bf { bf16_to_f32(h) } else { f16_to_f32(h) } * x[i];
            i += 1;
        }
        s
    }
}

/// `sum(half[i] * x[i])` for a row of IEEE halves (or bfloat16 with `bf`), same lane order as [`vector::dot`].
pub fn dot_halves(row: &[u8], x: &[f32], bf: bool) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c") {
            // SAFETY: the features were detected
            return unsafe { dot_halves_avx(row, x, bf) };
        }
    }
    dot_halves_imp(row, x, bf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_half_dot_is_the_generic_one_bit_for_bit() {
        let mut r = 12345u64;
        let mut rnd = || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        for n in [0usize, 1, 7, 16, 33, 256, 1000] {
            let row: Vec<u8> = (0..2 * n).map(|_| rnd() as u8).collect();
            let x: Vec<f32> = (0..n).map(|_| (rnd() % 2000) as f32 * 1e-3 - 1.0).collect();
            for bf in [false, true] {
                // random half bit patterns include NaN / inf: compare as bits, NaN payloads aside
                let (a, b) = (dot_halves(&row, &x, bf), dot_halves_imp(&row, &x, bf));
                assert!(a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()), "n={n} bf={bf}: {a} vs {b}");
            }
        }
    }
}
