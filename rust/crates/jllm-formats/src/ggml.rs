//! Port of model/Ggml.java: the ggml block formats the engine computes with in place, with scalar reference
//! dequantizers.
//!
//! They are byte-compatible with llama.cpp's `block_q4_0`, `block_q8_0`, `block_q4_K`, `block_q5_K`, `block_q4_1`,
//! `block_q5_0`, `block_q5_1`, `block_q3_K`, `block_iq4_nl`, `block_iq4_xs` and `block_mxfp4` ([`crate::q2k`] and
//! [`crate::q6k`] are the same for their formats) and decode to exactly the floats of llama.cpp's
//! `dequantize_row_*`. They are the semantic definition the SIMD and Metal kernels are checked against.
//! Layouts (all little endian, scales are f16):
//!
//! ```text
//!   Q4_0  18 B / 32 w   f16 d | u8 qs[16]                      w[j] = (lo(qs[j]) - 8) d,  w[j+16] = (hi(qs[j]) - 8) d
//!   Q8_0  34 B / 32 w   f16 d | i8 qs[32]                      w[j] = qs[j] d
//!   Q4_K 144 B / 256 w  f16 d | f16 dmin | u8 sc[12] | u8 qs[128]
//!   Q5_K 176 B / 256 w  f16 d | f16 dmin | u8 sc[12] | u8 qh[32] | u8 qs[128]
//! ```
//!
//! Every function takes the bytes of one row (it may be followed by more bytes), the number of weights `cols` of the
//! row, and the output `dst` (at least `cols` long). They panic when a slice is too short or `cols` is not a multiple
//! of the block size: [`crate::QTensor`] validates sizes once, when a tensor is built.
//!
//! Float operations are written in the order the Java code (and C) evaluates them; Rust never fuses `a*b+c`, which
//! matches `-ffp-contract=off`.
#![forbid(unsafe_code)]

use crate::halves::{bf16_to_f32, f16_to_f32};

pub const Q4_0_BYTES: usize = 18;
pub const Q8_0_BYTES: usize = 34;
pub const QK_K: usize = 256;
pub const Q4_K_BYTES: usize = 144;
pub const Q5_K_BYTES: usize = 176;
/// Offset of `dmin` in a K-quant block; `d` is at 0.
pub const K_DMIN: usize = 2;
pub const K_SCALES: usize = 4;
pub const Q4_K_QS: usize = 16;
pub const Q5_K_QH: usize = 16;
pub const Q5_K_QS: usize = 48;
pub const Q4_1_BYTES: usize = 20;
pub const Q5_0_BYTES: usize = 22;
pub const Q5_1_BYTES: usize = 24;
pub const Q3_K_BYTES: usize = 110;
pub const Q6_K_BYTES: usize = 210;
pub const IQ4_NL_BYTES: usize = 18;
pub const IQ4_XS_BYTES: usize = 136;
pub const MXFP4_BYTES: usize = 17;

/// ggml's `kvalues_iq4nl`: the 16 non-linear levels of IQ4_NL / IQ4_XS (a nibble indexes this table).
pub const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
/// ggml's `kvalues_mxfp4`: the e2m1 values of MXFP4, doubled (the block scale carries the factor 1/2).
pub const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// The f16 at byte offset `off` (no alignment is assumed: blocks are 18 or 34 bytes long).
#[inline]
pub fn f16(b: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

#[inline]
pub fn bf16(b: &[u8], off: usize) -> f32 {
    bf16_to_f32(u16::from_le_bytes([b[off], b[off + 1]]))
}

#[inline]
fn le32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Validates a row and returns (its blocks' bytes, the first `cols` of dst).
#[inline]
fn row<'a, 'b>(src: &'a [u8], cols: usize, dst: &'b mut [f32], block: usize, bytes: usize) -> (&'a [u8], &'b mut [f32]) {
    assert!(cols.is_multiple_of(block), "row of {cols} weights is not a multiple of the block size {block}");
    let n = cols / block * bytes;
    assert!(src.len() >= n, "row needs {n} bytes, got {}", src.len());
    assert!(dst.len() >= cols, "row needs room for {cols} floats, got {}", dst.len());
    (&src[..n], &mut dst[..cols])
}

/// Dequantizes the Q4_0 row of `cols` weights at the start of `src` into `dst`.
pub fn dequant_q4_0(src: &[u8], cols: usize, dst: &mut [f32]) {
    let (src, dst) = row(src, cols, dst, 32, Q4_0_BYTES);
    for (blk, out) in src.chunks_exact(Q4_0_BYTES).zip(dst.chunks_exact_mut(32)) {
        let d = f16(blk, 0);
        for j in 0..16 {
            let v = blk[2 + j] as i32;
            out[j] = ((v & 0xF) - 8) as f32 * d;
            out[j + 16] = ((v >> 4) - 8) as f32 * d;
        }
    }
}

pub fn dequant_q8_0(src: &[u8], cols: usize, dst: &mut [f32]) {
    let (src, dst) = row(src, cols, dst, 32, Q8_0_BYTES);
    for (blk, out) in src.chunks_exact(Q8_0_BYTES).zip(dst.chunks_exact_mut(32)) {
        let d = f16(blk, 0);
        for j in 0..32 {
            out[j] = (blk[2 + j] as i8) as f32 * d;
        }
    }
}

/// The 6-bit scale (`.0`) and min (`.1`) of sub-block `j` of a K-quant block whose 12 scale bytes are `sc`
/// (llama.cpp's `get_scale_min_k4`).
#[inline]
pub fn scale_min(sc: &[u8], j: usize) -> (u32, u32) {
    if j < 4 {
        ((sc[j] & 63) as u32, (sc[j + 4] & 63) as u32)
    } else {
        let a = sc[j + 4] as u32;
        ((a & 0xF) | ((sc[j - 4] as u32 >> 6) << 4), (a >> 4) | ((sc[j] as u32 >> 6) << 4))
    }
}

pub fn dequant_q4_k(src: &[u8], cols: usize, dst: &mut [f32]) {
    let (src, dst) = row(src, cols, dst, QK_K, Q4_K_BYTES);
    for (blk, out) in src.chunks_exact(Q4_K_BYTES).zip(dst.chunks_exact_mut(QK_K)) {
        let d = f16(blk, 0);
        let dmin = f16(blk, K_DMIN);
        let sc = &blk[K_SCALES..K_SCALES + 12];
        for g in 0..4 {
            let qs = &blk[Q4_K_QS + 32 * g..Q4_K_QS + 32 * g + 32];
            let (s1, mm1) = scale_min(sc, 2 * g);
            let d1 = d * s1 as f32;
            let m1 = dmin * mm1 as f32;
            let (s2, mm2) = scale_min(sc, 2 * g + 1);
            let d2 = d * s2 as f32;
            let m2 = dmin * mm2 as f32;
            let o = &mut out[64 * g..64 * g + 64];
            for l in 0..32 {
                let v = qs[l] as u32;
                o[l] = d1 * (v & 0xF) as f32 - m1;
                o[l + 32] = d2 * (v >> 4) as f32 - m2;
            }
        }
    }
}

pub fn dequant_q5_k(src: &[u8], cols: usize, dst: &mut [f32]) {
    let (src, dst) = row(src, cols, dst, QK_K, Q5_K_BYTES);
    for (blk, out) in src.chunks_exact(Q5_K_BYTES).zip(dst.chunks_exact_mut(QK_K)) {
        let d = f16(blk, 0);
        let dmin = f16(blk, K_DMIN);
        let sc = &blk[K_SCALES..K_SCALES + 12];
        let qh = &blk[Q5_K_QH..Q5_K_QH + 32];
        for g in 0..4 {
            let qs = &blk[Q5_K_QS + 32 * g..Q5_K_QS + 32 * g + 32];
            let (s1, mm1) = scale_min(sc, 2 * g);
            let d1 = d * s1 as f32;
            let m1 = dmin * mm1 as f32;
            let (s2, mm2) = scale_min(sc, 2 * g + 1);
            let d2 = d * s2 as f32;
            let m2 = dmin * mm2 as f32;
            let o = &mut out[64 * g..64 * g + 64];
            for l in 0..32 {
                let v = qs[l] as u32;
                let h = qh[l] as u32;
                o[l] = d1 * ((v & 0xF) + (((h >> (2 * g)) & 1) << 4)) as f32 - m1;
                o[l + 32] = d2 * ((v >> 4) + (((h >> (2 * g + 1)) & 1) << 4)) as f32 - m2;
            }
        }
    }
}

/// Q4_1: f16 d | f16 m | u8 qs[16] (20 B / 32 w), w = q d + m.
pub fn dequant_q4_1(src: &[u8], cols: usize, dst: &mut [f32]) {
    let (src, dst) = row(src, cols, dst, 32, Q4_1_BYTES);
    for (blk, out) in src.chunks_exact(Q4_1_BYTES).zip(dst.chunks_exact_mut(32)) {
        let d = f16(blk, 0);
        let m = f16(blk, 2);
        for j in 0..16 {
            let v = blk[4 + j] as i32;
            out[j] = (v & 0xF) as f32 * d + m;
            out[j + 16] = (v >> 4) as f32 * d + m;
        }
    }
}

/// Q5_0: f16 d | u8 qh[4] | u8 qs[16] (22 B / 32 w), w = (q5 - 16) d.
pub fn dequant_q5_0(src: &[u8], cols: usize, dst: &mut [f32]) {
    let (src, dst) = row(src, cols, dst, 32, Q5_0_BYTES);
    for (blk, out) in src.chunks_exact(Q5_0_BYTES).zip(dst.chunks_exact_mut(32)) {
        let d = f16(blk, 0);
        let qh = le32(blk, 2);
        for j in 0..16 {
            let v = blk[6 + j] as u32;
            out[j] = (((v & 0xF) | (((qh >> j) & 1) << 4)) as i32 - 16) as f32 * d;
            out[j + 16] = (((v >> 4) | (((qh >> (j + 16)) & 1) << 4)) as i32 - 16) as f32 * d;
        }
    }
}

/// Q5_1: f16 d | f16 m | u8 qh[4] | u8 qs[16] (24 B / 32 w), w = q5 d + m.
pub fn dequant_q5_1(src: &[u8], cols: usize, dst: &mut [f32]) {
    let (src, dst) = row(src, cols, dst, 32, Q5_1_BYTES);
    for (blk, out) in src.chunks_exact(Q5_1_BYTES).zip(dst.chunks_exact_mut(32)) {
        let d = f16(blk, 0);
        let m = f16(blk, 2);
        let qh = le32(blk, 4);
        for j in 0..16 {
            let v = blk[8 + j] as u32;
            out[j] = ((v & 0xF) | (((qh >> j) & 1) << 4)) as f32 * d + m;
            out[j + 16] = ((v >> 4) | (((qh >> (j + 16)) & 1) << 4)) as f32 * d + m;
        }
    }
}

/// The sixteen 6-bit scales of a Q3_K block from its 12 scale bytes (llama.cpp's kmask1/kmask2 shuffle), as stored:
/// the caller subtracts 32.
fn q3_k_scales(blk: &[u8]) -> [i32; 16] {
    let a0 = le32(blk, 96);
    let a1 = le32(blk, 100);
    let tmp = le32(blk, 104);
    let k1 = 0x0303_0303u32;
    let k2 = 0x0f0f_0f0fu32;
    let s2 = ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4);
    let s3 = ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4);
    let s0 = (a0 & k2) | ((tmp & k1) << 4);
    let s1 = (a1 & k2) | (((tmp >> 2) & k1) << 4);
    let words = [s0, s1, s2, s3];
    let mut sc = [0i32; 16];
    for (i, s) in sc.iter_mut().enumerate() {
        *s = ((words[i >> 2] >> (8 * (i & 3))) & 0xFF) as u8 as i8 as i32;
    }
    sc
}

/// Q3_K: u8 hmask[32] | u8 qs[64] | u8 scales[12] | f16 d (110 B / 256 w). Sixteen 6-bit scales (minus 32), each for
/// 16 weights; a weight is the 2-bit quant minus 4 unless its hmask bit is set.
pub fn dequant_q3_k(src: &[u8], cols: usize, dst: &mut [f32]) {
    let (src, dst) = row(src, cols, dst, QK_K, Q3_K_BYTES);
    for (blk, out) in src.chunks_exact(Q3_K_BYTES).zip(dst.chunks_exact_mut(QK_K)) {
        let d = f16(blk, 108);
        let sc = q3_k_scales(blk);
        let mut is = 0;
        let mut m = 1u32;
        let mut o = 0;
        for n in 0..2 {
            let q = &blk[32 + 32 * n..32 + 32 * n + 32];
            for j in 0..4 {
                let shift = 2 * j;
                let dl = d * (sc[is] - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let hm = blk[l] as u32;
                    out[o] = dl * (((q[l] as u32 >> shift) & 3) as i32 - if hm & m != 0 { 0 } else { 4 }) as f32;
                    o += 1;
                }
                let dl = d * (sc[is] - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let hm = blk[16 + l] as u32;
                    out[o] = dl * (((q[16 + l] as u32 >> shift) & 3) as i32 - if hm & m != 0 { 0 } else { 4 }) as f32;
                    o += 1;
                }
                m <<= 1;
            }
        }
    }
}

/// Q6_K: u8 ql[128] | u8 qh[64] | i8 scales[16] | f16 d (210 B / 256 w), w = d sc (q6 - 32).
pub fn dequant_q6_k(src: &[u8], cols: usize, dst: &mut [f32]) {
    let (src, dst) = row(src, cols, dst, QK_K, Q6_K_BYTES);
    for (blk, out) in src.chunks_exact(Q6_K_BYTES).zip(dst.chunks_exact_mut(QK_K)) {
        let d = f16(blk, 208);
        for half in 0..2 {
            let ql = &blk[64 * half..64 * half + 64];
            let qh = &blk[128 + 32 * half..128 + 32 * half + 32];
            let sc = &blk[192 + 8 * half..192 + 8 * half + 8];
            let y = &mut out[128 * half..128 * half + 128];
            for l in 0..32 {
                let is = l / 16;
                let h = qh[l] as i32;
                let lo0 = ql[l] as i32;
                let lo1 = ql[l + 32] as i32;
                let q1 = ((lo0 & 0xF) | ((h & 3) << 4)) - 32;
                let q2 = ((lo1 & 0xF) | (((h >> 2) & 3) << 4)) - 32;
                let q3 = ((lo0 >> 4) | (((h >> 4) & 3) << 4)) - 32;
                let q4 = ((lo1 >> 4) | (((h >> 6) & 3) << 4)) - 32;
                y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
            }
        }
    }
}

/// IQ4_NL: f16 d | u8 qs[16] (18 B / 32 w), w[j] = d kvalues[lo(qs[j])], w[j+16] = d kvalues[hi(qs[j])].
pub fn dequant_iq4_nl(src: &[u8], cols: usize, dst: &mut [f32]) {
    let (src, dst) = row(src, cols, dst, 32, IQ4_NL_BYTES);
    for (blk, out) in src.chunks_exact(IQ4_NL_BYTES).zip(dst.chunks_exact_mut(32)) {
        let d = f16(blk, 0);
        for j in 0..16 {
            let v = blk[2 + j] as usize;
            out[j] = d * KVALUES_IQ4NL[v & 0xF] as f32;
            out[j + 16] = d * KVALUES_IQ4NL[v >> 4] as f32;
        }
    }
}

/// IQ4_XS: f16 d | u16 scales_h | u8 scales_l[4] | u8 qs[128] (136 B / 256 w). Eight 32-weight sub-blocks, each with a
/// 6-bit scale `ls = lo4(scales_l[ib/2], ib%2) | 2 bits of scales_h << 4`, `w = d (ls - 32) kvalues[q]`.
pub fn dequant_iq4_xs(src: &[u8], cols: usize, dst: &mut [f32]) {
    let (src, dst) = row(src, cols, dst, QK_K, IQ4_XS_BYTES);
    for (blk, out) in src.chunks_exact(IQ4_XS_BYTES).zip(dst.chunks_exact_mut(QK_K)) {
        let d = f16(blk, 0);
        let sh = u16::from_le_bytes([blk[2], blk[3]]) as u32;
        for ib in 0..8 {
            let ls = (((blk[4 + ib / 2] as u32) >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            let dl = d * (ls as i32 - 32) as f32;
            let qs = &blk[8 + 16 * ib..8 + 16 * ib + 16];
            let o = &mut out[32 * ib..32 * ib + 32];
            for j in 0..16 {
                let v = qs[j] as usize;
                o[j] = dl * KVALUES_IQ4NL[v & 0xF] as f32;
                o[j + 16] = dl * KVALUES_IQ4NL[v >> 4] as f32;
            }
        }
    }
}

/// ggml's `ggml_e8m0_to_fp32_half`: 2^(e - 128) (e8m0 is a bare exponent; the table values are doubled).
#[inline]
pub fn e8m0_half(e: u32) -> f32 {
    f32::from_bits(if e < 2 { 0x0020_0000u32 << e } else { (e - 1) << 23 })
}

/// MXFP4: u8 e | u8 qs[16] (17 B / 32 w), w[j] = kvalues[lo(qs[j])] 2^(e-128), w[j+16] = kvalues[hi(qs[j])] 2^(e-128).
pub fn dequant_mxfp4(src: &[u8], cols: usize, dst: &mut [f32]) {
    let (src, dst) = row(src, cols, dst, 32, MXFP4_BYTES);
    for (blk, out) in src.chunks_exact(MXFP4_BYTES).zip(dst.chunks_exact_mut(32)) {
        let d = e8m0_half(blk[0] as u32);
        for j in 0..16 {
            let v = blk[1 + j] as usize;
            out[j] = KVALUES_MXFP4[v & 0xF] as f32 * d;
            out[j + 16] = KVALUES_MXFP4[v >> 4] as f32 * d;
        }
    }
}

/// F16 matrix viewed as blocks of 32 halves (64 B / 32 w).
pub fn dequant_f16(src: &[u8], cols: usize, dst: &mut [f32]) {
    assert!(src.len() >= 2 * cols && dst.len() >= cols, "F16 row of {cols} weights does not fit");
    for (i, o) in dst[..cols].iter_mut().enumerate() {
        *o = f16(src, 2 * i);
    }
}

/// BF16 matrix viewed as blocks of 32 bfloat16 (64 B / 32 w).
pub fn dequant_bf16(src: &[u8], cols: usize, dst: &mut [f32]) {
    assert!(src.len() >= 2 * cols && dst.len() >= cols, "BF16 row of {cols} weights does not fit");
    for (i, o) in dst[..cols].iter_mut().enumerate() {
        *o = bf16(src, 2 * i);
    }
}

/// F32 row (little endian).
pub fn dequant_f32(src: &[u8], cols: usize, dst: &mut [f32]) {
    assert!(src.len() >= 4 * cols && dst.len() >= cols, "F32 row of {cols} weights does not fit");
    for (o, c) in dst[..cols].iter_mut().zip(src.chunks_exact(4)) {
        *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ramp of the worked examples in docs/06 §6.12: byte j has low nibble j and high nibble 15 - j.
    const RAMP: [u8; 16] = [0xF0, 0xE1, 0xD2, 0xC3, 0xB4, 0xA5, 0x96, 0x87, 0x78, 0x69, 0x5A, 0x4B, 0x3C, 0x2D, 0x1E, 0x0F];

    fn run(f: fn(&[u8], usize, &mut [f32]), blk: &[u8], cols: usize) -> Vec<f32> {
        let mut out = vec![0f32; cols];
        f(blk, cols, &mut out);
        out
    }

    #[test]
    fn q4_1_worked_example() {
        let mut blk = vec![0x00, 0x38, 0x00, 0xBC]; // d = 0.5, m = -1
        blk.extend_from_slice(&RAMP);
        let w = run(dequant_q4_1, &blk, 32);
        for j in 0..16 {
            assert_eq!(w[j], j as f32 * 0.5 - 1.0);
            assert_eq!(w[j + 16], (15 - j) as f32 * 0.5 - 1.0);
        }
        assert_eq!(&w[..4], &[-1.0, -0.5, 0.0, 0.5]);
        assert_eq!(w[16], 6.5);
    }

    #[test]
    fn q5_0_worked_example() {
        let mut blk = vec![0x00, 0x34, 0xAA, 0xAA, 0xFF, 0x00]; // d = 0.25, qh = 0x00FFAAAA
        blk.extend_from_slice(&RAMP);
        let w = run(dequant_q5_0, &blk, 32);
        let want_lo = [-4.0, 0.25, -3.5, 0.75, -3.0, 1.25, -2.5, 1.75, -2.0, 2.25, -1.5, 2.75, -1.0, 3.25, -0.5, 3.75];
        let want_hi = [3.75, 3.5, 3.25, 3.0, 2.75, 2.5, 2.25, 2.0, -2.25, -2.5, -2.75, -3.0, -3.25, -3.5, -3.75, -4.0];
        assert_eq!(&w[..16], &want_lo);
        assert_eq!(&w[16..], &want_hi);
    }

    #[test]
    fn q5_1_worked_example() {
        let mut blk = vec![0x00, 0x34, 0x00, 0xC0, 0xAA, 0xAA, 0xFF, 0x00]; // d = 0.25, m = -2
        blk.extend_from_slice(&RAMP);
        let w = run(dequant_q5_1, &blk, 32);
        let want_lo = [-2.0, 2.25, -1.5, 2.75, -1.0, 3.25, -0.5, 3.75, 0.0, 4.25, 0.5, 4.75, 1.0, 5.25, 1.5, 5.75];
        let want_hi = [5.75, 5.5, 5.25, 5.0, 4.75, 4.5, 4.25, 4.0, -0.25, -0.5, -0.75, -1.0, -1.25, -1.5, -1.75, -2.0];
        assert_eq!(&w[..16], &want_lo);
        assert_eq!(&w[16..], &want_hi);
    }

    #[test]
    fn iq4_nl_worked_example() {
        let mut blk = vec![0x1F, 0x21]; // d = the f16 nearest 0.01 = 0.01000214
        blk.extend_from_slice(&RAMP);
        let w = run(dequant_iq4_nl, &blk, 32);
        let d = f16_to_f32(0x211F);
        assert!((d - 0.01000214).abs() < 1e-8);
        for j in 0..16 {
            assert_eq!(w[j], d * KVALUES_IQ4NL[j] as f32);
            assert_eq!(w[j + 16], d * KVALUES_IQ4NL[15 - j] as f32);
        }
        assert!((w[0] - -1.2703).abs() < 1e-4 && (w[15] - 1.1302).abs() < 1e-4);
    }

    #[test]
    fn mxfp4_worked_example() {
        let mut blk = vec![126u8]; // 2^(126 - 128) = 0.25
        blk.extend_from_slice(&RAMP);
        let w = run(dequant_mxfp4, &blk, 32);
        let want_lo = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 0.0, -0.25, -0.5, -0.75, -1.0, -1.5, -2.0, -3.0];
        let want_hi = [-3.0, -2.0, -1.5, -1.0, -0.75, -0.5, -0.25, 0.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.25, 0.0];
        assert_eq!(&w[..16], &want_lo);
        assert_eq!(&w[16..], &want_hi);
        // the scale: e = 127 is 2^-1 (the table is doubled), e = 0 and 1 are subnormals
        assert_eq!(e8m0_half(127), 0.5);
        assert_eq!(e8m0_half(128), 1.0);
        assert_eq!(e8m0_half(2), 2f32.powi(-126));
        assert_eq!(e8m0_half(1), f32::from_bits(0x0040_0000)); // 2^-127
        assert_eq!(e8m0_half(0), f32::from_bits(0x0020_0000)); // 2^-128
        assert_eq!(e8m0_half(255), 2f32.powi(127));
    }

    #[test]
    fn q3_k_worked_example() {
        let mut blk = vec![0u8; Q3_K_BYTES];
        blk[..32].fill(0xA5); // hmask
        blk[32..96].fill(0xE4); // qs: codes 0 1 2 3
        blk[96..108].copy_from_slice(&[0x08, 0x19, 0x2A, 0x3B, 0x4C, 0x5D, 0x6E, 0x7F, 0xA5, 0xA5, 0xA5, 0xA5]);
        blk[108..110].copy_from_slice(&[0x00, 0x24]); // d = 1/64
        let w = run(dequant_q3_k, &blk, 256);
        assert_eq!(w[32], 0.28125);
        assert_eq!(w[48], 0.234375);
        assert_eq!(w[64], -0.125);
        assert_eq!(w[255], 0.328125);
        assert!(w[..32].iter().all(|&v| v == 0.0)); // unit 0: code 0, bit set: 0
    }

    #[test]
    fn iq4_xs_worked_example() {
        let mut blk = vec![0u8; IQ4_XS_BYTES];
        blk[..2].copy_from_slice(&[0x00, 0x24]); // d = 1/64
        blk[2..4].copy_from_slice(&[0x6A, 0x67]); // scales_h = 0x676A
        blk[4..8].copy_from_slice(&[0x80, 0xC4, 0x00, 0xF1]); // scales_l
        for k in 0..128 {
            blk[8 + k] = ((7 * k + 3) % 256) as u8;
        }
        let w = run(dequant_iq4_xs, &blk, 256);
        assert_eq!(w[32], -8.125);
        assert_eq!(w[48], -1.25);
        assert_eq!(w[33], 3.125);
        assert!(w[..32].iter().all(|&v| v == 0.0)); // ls_0 = 32: a scale of exactly 0
        // the per-sub-block scales d_l of the docs
        let dl = [0.0, 0.125, 0.0625, -0.0625, 0.25, -0.25, 0.015625, -0.015625];
        for ib in 0..8 {
            for j in 0..16 {
                let v = blk[8 + 16 * ib + j] as usize;
                assert_eq!(w[32 * ib + j], dl[ib] * KVALUES_IQ4NL[v & 0xF] as f32);
                assert_eq!(w[32 * ib + j + 16], dl[ib] * KVALUES_IQ4NL[v >> 4] as f32);
            }
        }
    }

    #[test]
    fn f16_and_bf16_of_0_1() {
        let w = run(dequant_f16, &[0x66, 0x2E, 0x00, 0x00], 2);
        assert_eq!(w, [0.099_975_586, 0.0]);
        let w = run(dequant_bf16, &[0xCC, 0x3D, 0x00, 0x80], 2);
        assert_eq!(w[0], 0.099609375);
        assert!(w[1] == 0.0 && w[1].is_sign_negative());
    }

    #[test]
    fn q4_0_and_q8_0_hand_blocks() {
        // d = 2: nibbles j (low) and 15-j (high) give (j-8)*2 and (7-j)*2
        let mut blk = vec![0x00, 0x40];
        blk.extend_from_slice(&RAMP);
        let w = run(dequant_q4_0, &blk, 32);
        assert_eq!(w[0], -16.0);
        assert_eq!(w[15], 14.0);
        assert_eq!(w[16], 14.0);
        assert_eq!(w[31], -16.0);
        let mut blk = vec![0x00, 0x3C]; // d = 1
        blk.extend((0..32).map(|i| (i as i8 - 16) as u8));
        let w = run(dequant_q8_0, &blk, 32);
        assert_eq!(w[0], -16.0);
        assert_eq!(w[31], 15.0);
    }

    #[test]
    fn q4_k_hand_block() {
        // d = 1, dmin = 0.5; scales all 1, mins all 2 (j < 4 in the low 6 bits of sc[j] and sc[j+4])
        let mut blk = vec![0u8; Q4_K_BYTES];
        blk[..4].copy_from_slice(&[0x00, 0x3C, 0x00, 0x38]);
        blk[4..8].fill(1);
        blk[8..12].fill(2);
        // j >= 4: scale = low nibble of sc[j+4] | (sc[j-4] >> 6) << 4, min = high nibble of sc[j+4]: use scale 3, min 4
        blk[12..16].fill(0x43);
        blk[16..].fill(0x21); // every low nibble 1, every high nibble 2
        let w = run(dequant_q4_k, &blk, 256);
        assert_eq!(w[0], 1.0 * 1.0 * 1.0 - 0.5 * 2.0); // sub-block 0: d*1*1 - dmin*2
        assert_eq!(w[32], 1.0 * 1.0 * 2.0 - 0.5 * 2.0); // sub-block 1: hi nibble 2
        assert_eq!(w[128], 3.0 * 1.0 - 0.5 * 4.0); // sub-block 4: scale 3, min 4, low nibble 1
        assert_eq!(w[160], 3.0 * 2.0 - 0.5 * 4.0);
    }

    #[test]
    fn q5_k_fifth_bit() {
        let mut blk = vec![0u8; Q5_K_BYTES];
        blk[..4].copy_from_slice(&[0x00, 0x3C, 0x00, 0x00]); // d = 1, dmin = 0
        blk[4..8].fill(1);
        blk[8..12].fill(0);
        blk[12..16].fill(0x01); // sub-blocks 4..7: scale 1
        blk[16] = 0b0000_0101; // qh[0]: sub-blocks 0 and 2 have their fifth bit set for weight 0
        blk[48] = 0x35; // qs[0]: low nibble 5 (sub-block 0), high nibble 3 (sub-block 1)
        let w = run(dequant_q5_k, &blk, 256);
        assert_eq!(w[0], 5.0 + 16.0);
        assert_eq!(w[32], 3.0); // sub-block 1: bit 1 of qh[0] is clear
    }

    #[test]
    fn q6_k_hand_block() {
        let mut blk = vec![0u8; Q6_K_BYTES];
        blk[208..210].copy_from_slice(&[0x00, 0x3C]); // d = 1
        for (i, s) in blk[192..208].iter_mut().enumerate() {
            *s = (i as i8 - 8) as u8; // scales -8 ..= 7
        }
        blk[0] = 0x2B; // ql[0]: low nibble 0xB (weight 0), high nibble 2 (weight 64)
        blk[128] = 0b01_00_11_10; // qh[0]: weight 0 gets 2, weight 32 gets 3, weight 64 gets 0, weight 96 gets 1
        let w = run(dequant_q6_k, &blk, 256);
        // weight 0: (0xB | 2 << 4) - 32 = 43 - 32 = 11, scale index 0 = -8
        assert_eq!(w[0], -8.0 * 11.0);
        // weight 64: (2 | 0 << 4) - 32 = -30, scale index 4 = -4
        assert_eq!(w[64], -4.0 * -30.0);
    }
}
