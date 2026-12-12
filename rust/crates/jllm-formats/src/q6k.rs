//! Port of model/Q6K.java: the Q6_K block format (byte-compatible with llama.cpp's `block_q6_K`), its quantizer
//! and its scalar helpers.
//!
//! A **super-block** covers [`BLOCK`] = 256 weights in [`BLOCK_BYTES`] = 210 bytes (6.5625 bits per weight):
//!
//! ```text
//!   offset   0: u8  ql[128]    low 4 bits of the 6-bit quants, two per byte
//!   offset 128: u8  qh[64]     high 2 bits of the quants, four per byte
//!   offset 192: i8  scales[16] one signed scale per 16-weight sub-block
//!   offset 208: f16 d          super-block scale multiplying the sub-block scales
//! ```
//!
//! A weight of sub-block `j` is `w = d*scales_j*(q - 32)` with `q` in 0..63. The 256 weights are two 128-weight
//! halves; per half, with `l = 0..31`: `ql[l]` holds the low nibbles of weights `l` (low nibble) and `l+64` (high
//! nibble), `ql[l+32]` those of `l+32` and `l+96`, and `qh[l]` the high 2 bits of weights `l, l+32, l+64, l+96` at
//! shifts 0, 2, 4, 6. A half advances `ql` by 64, `qh` by 32 and the scales by 8.
//!
//! Rows whose length is not a multiple of 256 end with a partial super-block (only the first `n/16` sub-blocks are
//! meaningful, the rest is zero).
//!
//! Quantization is llama.cpp's `quantize_row_q6_K_ref`: each 16-weight sub-block gets a scale from
//! [`make_qx_quants`] (codes in -32..31, x^2-weighted least-squares search over 18 candidate scales), then the 16
//! scales are quantized to int8 with `d = max_scale / -128` and the codes are recomputed from the stored scales.
#![forbid(unsafe_code)]

use crate::halves::{f16_to_f32, f32_to_f16};
use crate::javamath::rint_i;

/// Weights per super-block.
pub const BLOCK: usize = 256;
/// Weights per sub-block (one int8 scale each).
pub const SUB: usize = 16;
/// Bytes per super-block.
pub const BLOCK_BYTES: usize = 210;
pub const QL_OFFSET: usize = 0;
pub const QH_OFFSET: usize = 128;
pub const SCALES_OFFSET: usize = 192;
pub const D_OFFSET: usize = 208;

const NMAX: i32 = 32;
const GROUP_MAX_EPS: f32 = 1e-15;

#[inline]
fn clamp_code(l: i32) -> i32 {
    l.clamp(-NMAX, NMAX - 1)
}

/// Quantizes `x[..n]` (`16 <= n <= 256`, a multiple of 16) into the 210-byte super-block `out`. Unused sub-blocks of a
/// partial super-block are written as zero bytes. Panics on an invalid `n` or a short slice.
pub fn quantize_block(x: &[f32], n: usize, out: &mut [u8]) {
    assert!((SUB..=BLOCK).contains(&n) && n.is_multiple_of(SUB), "Q6_K super-block of {n} weights");
    assert!(x.len() >= n && out.len() >= BLOCK_BYTES);
    let mut big_l = [0u8; BLOCK];
    out[..BLOCK_BYTES].fill(0);
    let nsub = n / SUB;
    let mut scales = [0f32; BLOCK / SUB];
    let mut max_scale = 0f32;
    let mut max_abs_scale = 0f32;
    for ib in 0..nsub {
        let scale = make_qx_quants(&x[ib * SUB..ib * SUB + SUB], &mut big_l[ib * SUB..ib * SUB + SUB]);
        scales[ib] = scale;
        let abs = scale.abs();
        if abs > max_abs_scale {
            max_abs_scale = abs;
            max_scale = scale;
        }
    }
    if max_abs_scale < GROUP_MAX_EPS {
        return; // all zero: d = 0, every byte 0
    }
    let iscale = -128f32 / max_scale;
    let d_bits = f32_to_f16(1f32 / iscale);
    out[D_OFFSET..D_OFFSET + 2].copy_from_slice(&d_bits.to_le_bytes());
    let mut sc = [0i32; BLOCK / SUB];
    for ib in 0..nsub {
        sc[ib] = 127.min(rint_i(iscale * scales[ib]));
        out[SCALES_OFFSET + ib] = sc[ib] as u8;
    }
    // codes from the stored (dequantized) scales; a sub-block whose scale is 0 keeps the codes of make_qx_quants,
    // as llama.cpp's `if (!d) continue;` does
    let d = f16_to_f32(d_bits);
    for j in 0..nsub {
        let dl = d * sc[j] as f32;
        if dl == 0.0 {
            continue;
        }
        for i in 0..SUB {
            let l = clamp_code(rint_i(x[SUB * j + i] / dl));
            big_l[SUB * j + i] = (l + NMAX) as u8;
        }
    }
    let mut ql = QL_OFFSET;
    let mut qh = QH_OFFSET;
    for j in (0..BLOCK).step_by(128) {
        for l in 0..32 {
            let q1 = big_l[j + l] & 0xF;
            let q2 = big_l[j + l + 32] & 0xF;
            let q3 = big_l[j + l + 64] & 0xF;
            let q4 = big_l[j + l + 96] & 0xF;
            out[ql + l] = q1 | (q3 << 4);
            out[ql + l + 32] = q2 | (q4 << 4);
            out[qh + l] = (big_l[j + l] >> 4)
                | ((big_l[j + l + 32] >> 4) << 2)
                | ((big_l[j + l + 64] >> 4) << 4)
                | ((big_l[j + l + 96] >> 4) << 6);
        }
        ql += 64;
        qh += 32;
    }
}

/// llama.cpp's `make_qx_quants(16, 32, x, L, rmse_type = 1, qw = NULL)`: finds `scale` with `x ~ scale*(L - 32)`,
/// `L` in 0..63, by an x^2-weighted least-squares search. Writes the codes to `big_l` (16 bytes) and returns the
/// (possibly negative) scale.
fn make_qx_quants(x: &[f32], big_l: &mut [u8]) -> f32 {
    let mut max = 0f32;
    let mut amax = 0f32;
    for i in 0..SUB {
        let ax = x[i].abs();
        if ax > amax {
            amax = ax;
            max = x[i];
        }
    }
    if amax < GROUP_MAX_EPS {
        big_l[..SUB].fill(0);
        return 0.0;
    }
    let mut iscale = -(NMAX as f32) / max;
    let mut sumlx = 0f32;
    let mut suml2 = 0f32;
    for i in 0..SUB {
        let l = clamp_code(rint_i(iscale * x[i]));
        big_l[i] = (l + NMAX) as u8;
        let w = x[i] * x[i];
        let lf = l as f32;
        sumlx += w * x[i] * lf;
        suml2 += w * lf * lf;
    }
    let mut scale = if suml2 != 0.0 { sumlx / suml2 } else { 0.0 };
    let mut best = scale * sumlx;
    for is in -9..=9 {
        if is == 0 {
            continue;
        }
        iscale = -(NMAX as f32 + 0.1f32 * is as f32) / max;
        sumlx = 0.0;
        suml2 = 0.0;
        for i in 0..SUB {
            let l = clamp_code(rint_i(iscale * x[i]));
            let w = x[i] * x[i];
            let lf = l as f32;
            sumlx += w * x[i] * lf;
            suml2 += w * lf * lf;
        }
        if suml2 > 0.0 && sumlx * sumlx > best * suml2 {
            for i in 0..SUB {
                let l = clamp_code(rint_i(iscale * x[i]));
                big_l[i] = (NMAX + l) as u8;
            }
            scale = sumlx / suml2;
            best = scale * sumlx;
        }
    }
    scale
}

// ---------------------------------------------------------------------- dequantization / scalar dot

/// The 6-bit code minus 32 of weight `i` (0..255) of the super-block `blk`.
#[inline]
fn code(blk: &[u8], i: usize) -> i32 {
    let h = i >> 7;
    let r = i & 127;
    let group = r >> 5;
    let l = r & 31;
    let lo = blk[QL_OFFSET + h * 64 + (group & 1) * 32 + l] as i32;
    let hi = blk[QH_OFFSET + h * 32 + l] as i32;
    (((lo >> (4 * (group >> 1))) & 0xF) | (((hi >> (2 * group)) & 3) << 4)) - 32
}

/// Dequantizes the first `n` weights of the super-block `blk` into `dst[..n]`.
pub fn dequantize_block(blk: &[u8], n: usize, dst: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[D_OFFSET], blk[D_OFFSET + 1]]));
    for j in 0..n / SUB {
        let dl = d * (blk[SCALES_OFFSET + j] as i8) as f32;
        for k in 0..SUB {
            dst[j * SUB + k] = dl * code(blk, j * SUB + k) as f32;
        }
    }
}

/// Dequantizes a row of `cols` weights whose first super-block starts at `row[0]`; `dst` must hold `cols` floats.
pub fn dequantize_row(row: &[u8], cols: usize, dst: &mut [f32]) {
    let mut c = 0;
    while c < cols {
        let n = BLOCK.min(cols - c);
        let base = (c / BLOCK) * BLOCK_BYTES;
        dequantize_block(&row[base..base + BLOCK_BYTES], n, &mut dst[c..c + n]);
        c += BLOCK;
    }
}

/// Dot product of the first `n` weights of the super-block `blk` with `x[..n]`.
pub fn dot_block(blk: &[u8], n: usize, x: &[f32]) -> f32 {
    let d = f16_to_f32(u16::from_le_bytes([blk[D_OFFSET], blk[D_OFFSET + 1]]));
    let mut sum = 0f32;
    for j in 0..n / SUB {
        let mut qx = 0f32;
        for k in 0..SUB {
            qx += code(blk, j * SUB + k) as f32 * x[j * SUB + k];
        }
        sum += (blk[SCALES_OFFSET + j] as i8) as f32 * qx;
    }
    d * sum
}

/// Scalar reference dot product of a `cols`-wide row starting at `row[0]` with `x[..cols]`.
pub fn dot_row(row: &[u8], cols: usize, x: &[f32]) -> f32 {
    let mut sum = 0f32;
    let mut c = 0;
    while c < cols {
        let n = BLOCK.min(cols - c);
        let base = (c / BLOCK) * BLOCK_BYTES;
        sum += dot_block(&row[base..base + BLOCK_BYTES], n, &x[c..c + n]);
        c += BLOCK;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_block_is_all_zero_bytes() {
        let mut out = [9u8; BLOCK_BYTES];
        quantize_block(&[0.0; 256], 256, &mut out);
        assert!(out.iter().all(|&b| b == 0));
        let mut back = [1f32; 256];
        dequantize_block(&out, 256, &mut back);
        assert!(back.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn code_layout_matches_the_ggml_dequantizer() {
        // a pseudo-random block (valid d) decoded by code() and by ggml::dequant_q6_k must agree bit for bit
        let mut blk = [0u8; BLOCK_BYTES];
        let mut s = 12345u32;
        for b in blk.iter_mut() {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (s >> 24) as u8;
        }
        blk[D_OFFSET..D_OFFSET + 2].copy_from_slice(&0x2C00u16.to_le_bytes()); // 0.0625
        let mut a = [0f32; 256];
        let mut b = [0f32; 256];
        dequantize_block(&blk, 256, &mut a);
        crate::ggml::dequant_q6_k(&blk, 256, &mut b);
        assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits));
    }
}
