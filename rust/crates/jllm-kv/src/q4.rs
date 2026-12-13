//! Port of `model/KvQ4.java`: the arithmetic of the q4 KV cache (`backend.kv-dtype=q4`).
//!
//! Shared by the CPU cache, the Metal host code and the tests; the Metal kernels `kv_store_q4` and the `*_q4`
//! attention kernels compute the same operations in the same order, so a value stored by either backend has the same
//! bits. The math is in docs/07 §7.13; in short:
//!
//! * **Rotation.** Each kv head's K row (after QK-norm and RoPE) is multiplied by the Walsh-Hadamard matrix of
//!   [`block`] = the largest power of two dividing `head_dim` (the whole row for 64 / 128 / 256, blocks of 32 for
//!   96), *unnormalized*: only additions and subtractions, `H.H = B.I`. The queries get the same rotation inside
//!   attention and the score scale is divided by `B` (a power of two, so exactly).
//! * **Quantization.** Groups of [`GROUP`] = 32 consecutive values of a (rotated) row, symmetric with 16 levels at the
//!   odd multiples of half a step ("mid-rise"): `d = half(max|x| / 7.5)`, `code = clamp(rint(x / d + 7.5), 0, 15)`,
//!   `x^ = (code - 7.5) * d`. In a stored group of 16 bytes, byte `j` holds element `j` in its low nibble and element
//!   `j + 16` in its high nibble (the ggml Q4_0 order), and the scale is an IEEE half.
//! * **Row layout** (Metal cache rows and saved caches): `kv_dim / 2` bytes of nibbles (head after head, group after
//!   group) followed by `kv_dim / 32` halves (the scales in the same order): 0.5625 bytes per value.
#![forbid(unsafe_code)]

use jllm_formats::halves::{f16_to_f32, f32_to_f16};
use jllm_formats::javamath;
use std::sync::OnceLock;

/// Values per quantization group (and per scale).
pub const GROUP: usize = 32;

/// Whether keys (and queries) are Hadamard-rotated: on, except for the accuracy study of docs/07 §7.13, which sets
/// `-Djllm.kv.q4.rotate=false` in Java to measure what the rotation buys. Here the switch is the environment variable
/// `JLLM_KV_Q4_ROTATE=false` (a JVM system property has no counterpart in Rust). Read once; the CPU cache and the
/// Metal kernels follow it alike.
pub fn rotate_enabled() -> bool {
    static ROTATE: OnceLock<bool> = OnceLock::new();
    *ROTATE.get_or_init(|| !std::env::var("JLLM_KV_Q4_ROTATE").is_ok_and(|v| v.eq_ignore_ascii_case("false")))
}

/// What the score scale is divided by: [`block`] with the rotation, 1 without.
pub fn scale_divisor(head_dim: usize) -> usize {
    if rotate_enabled() { block(head_dim) } else { 1 }
}

/// Whether a head width can be stored as q4 (whole groups); other widths fall back to q8.
pub const fn supports(head_dim: usize) -> bool {
    head_dim.is_multiple_of(GROUP)
}

/// The Walsh-Hadamard block: the largest power of two dividing `head_dim` (`Integer.lowestOneBit`; 0 for 0).
pub const fn block(head_dim: usize) -> usize {
    head_dim & head_dim.wrapping_neg()
}

/// Unnormalized Walsh-Hadamard transform of each block of [`block`] values of `x[o .. o + head_dim)`, in place:
/// butterflies of stride 1, 2, 4, ... in that order, `(a, b) -> (a + b, a - b)`.
pub fn rotate(x: &mut [f32], o: usize, head_dim: usize) {
    let b = block(head_dim);
    if b == 0 {
        return;
    }
    let mut bo = o;
    while bo < o + head_dim {
        let mut h = 1;
        while h < b {
            let mut i = bo;
            while i < bo + b {
                for j in i..i + h {
                    let u = x[j];
                    let w = x[j + h];
                    x[j] = u + w;
                    x[j + h] = u - w;
                }
                i += 2 * h;
            }
            h <<= 1;
        }
        bo += b;
    }
}

/// The scale of the group `x[o .. o + 32)` as half bits: `half(max|x| / 7.5)`.
pub fn scale_bits(x: &[f32], o: usize) -> u16 {
    let mut a = 0f32;
    for v in &x[o..o + GROUP] {
        a = javamath::max(a, v.abs());
    }
    f32_to_f16(a / 7.5)
}

/// The 4-bit code of `x` with scale `d`: `clamp(rint(x / d + 7.5), 0, 15)`, 8 when `d` is 0.
#[inline]
pub fn code(x: f32, d: f32) -> u8 {
    if d == 0.0 {
        return 8;
    }
    let r = (x / d + 7.5).round_ties_even();
    // (int) Math.max(0f, Math.min(15f, r)): NaN propagates through min / max and the int cast makes it 0
    javamath::max(0.0, javamath::min(15.0, r)) as i32 as u8
}

/// The value a code stands for: `(code - 7.5) * d`.
#[inline]
pub fn value(code: u8, d: f32) -> f32 {
    (f32::from(code) - 7.5) * d
}

/// Quantizes the `n` values `x[o ..]` (whole groups) into the row layout: nibbles at `nib[no + group * 16 ..]`, scales
/// as halves at `sc[so + group]`.
pub fn quantize(x: &[f32], o: usize, n: usize, nib: &mut [u8], no: usize, sc: &mut [u16], so: usize) {
    for gi in 0..n / GROUP {
        let go = o + gi * GROUP;
        let bits = scale_bits(x, go);
        let d = f16_to_f32(bits);
        sc[so + gi] = bits;
        for j in 0..GROUP / 2 {
            nib[no + gi * 16 + j] = code(x[go + j], d) | (code(x[go + j + 16], d) << 4);
        }
    }
}

/// Inverse of [`quantize`]: the `n` dequantized values into `x[o ..]`.
pub fn dequantize(nib: &[u8], no: usize, sc: &[u16], so: usize, n: usize, x: &mut [f32], o: usize) {
    for gi in 0..n / GROUP {
        let d = f16_to_f32(sc[so + gi]);
        for j in 0..GROUP / 2 {
            let b = nib[no + gi * 16 + j];
            x[o + gi * GROUP + j] = value(b & 15, d);
            x[o + gi * GROUP + j + 16] = value(b >> 4, d);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_is_the_lowest_set_bit() {
        assert_eq!([block(64), block(96), block(128), block(256), block(80), block(0)], [64, 32, 128, 256, 16, 0]);
        assert!(supports(96) && !supports(80));
    }

    #[test]
    fn hadamard_twice_is_block_times_identity() {
        let mut x: Vec<f32> = (0..96).map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0).collect();
        let orig = x.clone();
        rotate(&mut x, 0, 96);
        assert_ne!(x, orig);
        rotate(&mut x, 0, 96);
        for (a, b) in x.iter().zip(&orig) {
            assert!((a - 32.0 * b).abs() < 1e-3, "{a} vs 32 * {b}");
        }
    }

    #[test]
    fn hadamard_of_four() {
        // stride 1: (a+b, a-b); stride 2 next. [1 2 3 4] -> [3 -1 7 -1] -> [10 -2 -4 0]
        let mut x = vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0];
        // head_dim 4 has block 4; the trailing zeros stay out of the transform
        rotate(&mut x, 0, 4);
        assert_eq!(&x[..4], &[10.0, -2.0, -4.0, 0.0]);
    }

    #[test]
    fn mid_rise_levels_worked_example() {
        // max|x| = 7.5 -> d = 1 exactly; codes of -7.5 .. 7.5 are 0 .. 15
        let mut x = [0f32; 32];
        for (i, v) in x.iter_mut().enumerate().take(16) {
            *v = i as f32 - 7.5;
        }
        x[16] = 7.5;
        let mut nib = [0u8; 16];
        let mut sc = [0u16; 1];
        quantize(&x, 0, 32, &mut nib, 0, &mut sc, 0);
        assert_eq!(f16_to_f32(sc[0]), 1.0);
        assert_eq!(nib[0] & 15, 0);
        assert_eq!(nib[15] & 15, 15);
        assert_eq!(nib[0] >> 4, 15); // element 16 = 7.5
        let mut back = [0f32; 32];
        dequantize(&nib, 0, &sc, 0, 32, &mut back, 0);
        assert_eq!(&back[..16], &x[..16]);
        assert_eq!(back[16], 7.5);
    }

    #[test]
    fn zero_group_and_nan_codes() {
        assert_eq!(code(1.0, 0.0), 8);
        assert_eq!(code(f32::NAN, 1.0), 0);
        assert_eq!(code(1e9, 1.0), 15);
        assert_eq!(code(-1e9, 1.0), 0);
        assert_eq!(value(8, 2.0), 1.0);
    }

    #[test]
    fn error_is_within_half_a_step() {
        let x: Vec<f32> = (0..64).map(|i| ((i * 29 % 61) as f32 - 30.0) / 3.0).collect();
        let mut nib = [0u8; 32];
        let mut sc = [0u16; 2];
        quantize(&x, 0, 64, &mut nib, 0, &mut sc, 0);
        let mut back = [0f32; 64];
        dequantize(&nib, 0, &sc, 0, 64, &mut back, 0);
        for (g, &bits) in sc.iter().enumerate() {
            let d = f16_to_f32(bits);
            for i in g * 32..g * 32 + 32 {
                assert!((x[i] - back[i]).abs() <= d * 0.5 + 1e-4, "{} {}", x[i], back[i]);
            }
        }
    }
}
