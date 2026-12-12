//! Port of model/Q2K.java: the Q2_K block format (byte-compatible with llama.cpp's `block_q2_K`), its quantizer
//! and its scalar helpers. Background: docs/13-q2k-quantization.md.
//!
//! A **super-block** covers [`BLOCK`] = 256 weights in [`BLOCK_BYTES`] = 84 bytes (2.625 bits per weight):
//!
//! ```text
//!   offset  0: u8  scales[16]   one byte per 16-weight sub-block: low nibble = 4-bit scale sc, high nibble = 4-bit min m
//!   offset 16: u8  qs[64]       2-bit quants q in {0,1,2,3}, four per byte
//!   offset 80: f16 d            super-block scale multiplying the sub-block scales
//!   offset 82: f16 dmin         super-block scale multiplying the sub-block mins
//! ```
//!
//! A weight of sub-block `j` is `w = d*sc_j*q - dmin*m_j` (the min is subtracted). The 64 quant bytes hold two
//! 128-weight halves of 32 bytes; within a half, byte `l` holds weights `l, l+32, l+64, l+96` at shifts 0, 2, 4, 6.
//!
//! Rows whose length is not a multiple of 256 end with a partial super-block: only the first `n/16` sub-blocks are
//! meaningful, the other scale and quant bytes are zero.
//!
//! Quantization follows llama.cpp's `quantize_row_q2_K_ref` with `make_qkx2_quants`; every float operation is done in
//! the order of the Java code so the bytes are the same.
#![forbid(unsafe_code)]

use crate::halves::{f16_to_f32, f32_to_f16};
use crate::javamath::{abs as fabs, max as fmax, min as fmin, rint_i};

/// Weights per super-block.
pub const BLOCK: usize = 256;
/// Weights per sub-block (one 4-bit scale and one 4-bit min each).
pub const SUB: usize = 16;
/// Bytes per super-block.
pub const BLOCK_BYTES: usize = 84;
pub const SCALES_OFFSET: usize = 0;
pub const QS_OFFSET: usize = 16;
pub const D_OFFSET: usize = 80;
pub const DMIN_OFFSET: usize = 82;

// make_qkx2_quants parameters used by llama.cpp for Q2_K
const NMAX: i32 = 3;
const RMIN: f32 = -0.5;
const RDELTA: f32 = 0.1;
const NSTEP: i32 = 15;

#[inline]
fn clamp(v: i32, lo: i32, hi: i32) -> i32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// Quantizes `x[..n]` (`16 <= n <= 256`, a multiple of 16) into the 84-byte super-block `out`. Unused sub-blocks of a
/// partial super-block are written as zero bytes. Panics on an invalid `n` or a short slice.
pub fn quantize_block(x: &[f32], n: usize, out: &mut [u8]) {
    assert!((SUB..=BLOCK).contains(&n) && n.is_multiple_of(SUB), "Q2_K super-block of {n} weights");
    assert!(x.len() >= n && out.len() >= BLOCK_BYTES);
    let nsub = n / SUB;
    let mut big_l = [0u8; BLOCK];
    let mut laux = [0u8; SUB];
    let mut weights = [0f32; SUB];
    let mut scales = [0f32; BLOCK / SUB];
    let mut mins = [0f32; BLOCK / SUB];
    let mut max_scale = 0f32;
    let mut max_min = 0f32;
    for j in 0..nsub {
        for l in 0..SUB {
            weights[l] = fabs(x[j * SUB + l]);
        }
        let (scale, min) = make_qkx2_quants(&x[j * SUB..j * SUB + SUB], &weights, &mut big_l[j * SUB..j * SUB + SUB], &mut laux);
        scales[j] = scale;
        mins[j] = min;
        max_scale = fmax(max_scale, scale);
        max_min = fmax(max_min, min);
    }

    // 16 sub-block scales / mins -> 4 bits each, relative to the super-block's largest
    let mut sc = [0i32; BLOCK / SUB];
    let mut mn = [0i32; BLOCK / SUB];
    let mut d_bits = 0u16;
    let mut dmin_bits = 0u16;
    if max_scale > 0.0 {
        let iscale = 15f32 / max_scale;
        for j in 0..nsub {
            sc[j] = clamp(rint_i(iscale * scales[j]), 0, 15);
        }
        d_bits = f32_to_f16(max_scale / 15f32);
    }
    if max_min > 0.0 {
        let iscale = 15f32 / max_min;
        for j in 0..nsub {
            mn[j] = clamp(rint_i(iscale * mins[j]), 0, 15);
        }
        dmin_bits = f32_to_f16(max_min / 15f32);
    }
    for j in 0..BLOCK / SUB {
        out[SCALES_OFFSET + j] = (sc[j] | (mn[j] << 4)) as u8;
    }
    out[D_OFFSET..D_OFFSET + 2].copy_from_slice(&d_bits.to_le_bytes());
    out[DMIN_OFFSET..DMIN_OFFSET + 2].copy_from_slice(&dmin_bits.to_le_bytes());

    // Final codes from the dequantized (4-bit) sub-block scale and min, so storage is self-consistent. A sub-block
    // whose 4-bit scale rounds to 0 keeps the codes of the make_qkx2_quants fit, exactly as llama.cpp's
    // `if (!d) continue;` does. Sub-blocks beyond a partial super-block are zero.
    let d = f16_to_f32(d_bits);
    let dmin = f16_to_f32(dmin_bits);
    big_l[n..].fill(0);
    for j in 0..nsub {
        let dl = d * sc[j] as f32;
        if dl == 0.0 {
            continue;
        }
        let ml = dmin * mn[j] as f32;
        for l in 0..SUB {
            let q = rint_i((x[j * SUB + l] + ml) / dl);
            big_l[j * SUB + l] = clamp(q, 0, NMAX) as u8;
        }
    }

    // pack: per 128-weight half, byte l = L[l] | L[l+32] << 2 | L[l+64] << 4 | L[l+96] << 6
    for h in (0..BLOCK).step_by(128) {
        for l in 0..32 {
            out[QS_OFFSET + h / 4 + l] =
                big_l[h + l] | (big_l[h + l + 32] << 2) | (big_l[h + l + 64] << 4) | (big_l[h + l + 96] << 6);
        }
    }
}

/// llama.cpp's `make_qkx2_quants` for `nmax = 3`: finds (scale, min) with `x ~ scale*L - min`, `L` in 0..3, minimizing
/// `sum weights*|error|`. Writes the codes to `big_l` (16 bytes) and returns `(scale, min)` where `min >= 0`.
fn make_qkx2_quants(x: &[f32], weights: &[f32; SUB], big_l: &mut [u8], laux: &mut [u8; SUB]) -> (f32, f32) {
    let mut min = x[0];
    let mut max = x[0];
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];
    for i in 1..SUB {
        let v = x[i];
        min = fmin(min, v);
        max = fmax(max, v);
        let w = weights[i];
        sum_w += w;
        sum_x += w * v;
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        big_l[..SUB].fill(0);
        return (0.0, -min);
    }
    // closed-form start: the span maps onto the 4 levels
    let mut iscale = NMAX as f32 / (max - min);
    let mut scale = 1f32 / iscale;
    let mut best_mad = 0f32;
    for i in 0..SUB {
        let l = clamp(rint_i(iscale * (x[i] - min)), 0, NMAX);
        big_l[i] = l as u8;
        best_mad += weights[i] * fabs(scale * l as f32 + min - x[i]);
    }
    // candidate steps: try 16 slightly different rounding grids and re-fit (scale, min) to each by least squares
    for is in 0..=NSTEP {
        iscale = (RMIN + RDELTA * is as f32 + NMAX as f32) / (max - min);
        let mut sum_l = 0f32;
        let mut sum_l2 = 0f32;
        let mut sum_xl = 0f32;
        for i in 0..SUB {
            let l = clamp(rint_i(iscale * (x[i] - min)), 0, NMAX);
            laux[i] = l as u8;
            let w = weights[i];
            let lf = l as f32;
            sum_l += w * lf;
            sum_l2 += w * lf * lf;
            sum_xl += w * lf * x[i];
        }
        let det = sum_w * sum_l2 - sum_l * sum_l;
        if det > 0.0 {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / det;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut mad = 0f32;
            for i in 0..SUB {
                mad += weights[i] * fabs(this_scale * laux[i] as f32 + this_min - x[i]);
            }
            if mad < best_mad {
                big_l[..SUB].copy_from_slice(&laux[..]);
                best_mad = mad;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    (scale, -min)
}

// ---------------------------------------------------------------------- dequantization / scalar dot

/// Dequantizes the first `n` weights of the super-block `blk` into `dst[..n]`.
pub fn dequantize_block(blk: &[u8], n: usize, dst: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[D_OFFSET], blk[D_OFFSET + 1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([blk[DMIN_OFFSET], blk[DMIN_OFFSET + 1]]));
    for j in 0..n / SUB {
        let s = blk[SCALES_OFFSET + j] as u32;
        let dl = d * (s & 0xF) as f32;
        let ml = dmin * (s >> 4) as f32;
        let q = QS_OFFSET + (j >> 3) * 32 + (j & 1) * 16;
        let shift = ((j & 7) >> 1) << 1;
        for l in 0..SUB {
            let code = (blk[q + l] >> shift) & 3;
            dst[j * SUB + l] = dl * code as f32 - ml;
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
    let dmin = f16_to_f32(u16::from_le_bytes([blk[DMIN_OFFSET], blk[DMIN_OFFSET + 1]]));
    let mut sum_q = 0f32; // sum_j sc_j * sum q*x
    let mut sum_m = 0f32; // sum_j m_j * sum x
    for j in 0..n / SUB {
        let s = blk[SCALES_OFFSET + j] as u32;
        let q = QS_OFFSET + (j >> 3) * 32 + (j & 1) * 16;
        let shift = ((j & 7) >> 1) << 1;
        let mut qx = 0f32;
        let mut xs = 0f32;
        for l in 0..SUB {
            let xv = x[j * SUB + l];
            qx += ((blk[q + l] >> shift) & 3) as f32 * xv;
            xs += xv;
        }
        sum_q += (s & 0xF) as f32 * qx;
        sum_m += (s >> 4) as f32 * xs;
    }
    d * sum_q - dmin * sum_m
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
    fn a_constant_block_quantizes_to_its_minimum() {
        // every weight 0.5: max == min after min is clamped to 0? no: min = 0.5 > 0 -> min = 0, max = 0.5
        let x = [0.5f32; 16];
        let mut out = [0u8; BLOCK_BYTES];
        quantize_block(&x, 16, &mut out);
        let mut back = [0f32; 16];
        dequantize_block(&out, 16, &mut back);
        for v in back {
            assert!((v - 0.5).abs() < 1e-3, "{v}");
        }
        // the zero block stays zero
        let mut out = [1u8; BLOCK_BYTES];
        quantize_block(&[0.0; 256], 256, &mut out);
        assert!(out.iter().all(|&b| b == 0));
    }

    #[test]
    #[should_panic(expected = "Q2_K super-block of 17 weights")]
    fn rejects_bad_sizes() {
        quantize_block(&[0.0; 32], 17, &mut [0u8; BLOCK_BYTES]);
    }
}
