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
///
/// The hot engine layouts (Q4_0 / Q8_0 with a separate f32 scale region) and their in-place GGUF views (Q4_0G /
/// Q8_0G) have a fast path here: the generic `QTensor::dequantize_row` reads one scale per block through a bounds
/// checked accessor and converts one weight at a time, which showed up as ~20 % of the prefill profile. The fast
/// paths compute the **same float values** (an integer widened to f32 times the block scale, in the same order of
/// operations), only in SIMD lanes and without a helper call per block. Every other format uses the semantic decoder
/// of `jllm-formats`.
pub fn dequant_row(w: &QTensor, r: usize, dst: &mut [f32]) {
    if w.is_split() {
        dequant_row(w.part_of(r), w.part_row(r), dst);
        return;
    }
    let cols = w.cols();
    assert!(dst.len() >= cols, "dst of {} floats for a row of {cols}", dst.len());
    let dst = &mut dst[..cols];
    match w.qtype() {
        QType::Q4_0 if cols.is_multiple_of(32) => dequant_q4_0_engine(w, r, dst),
        QType::Q8_0 if cols.is_multiple_of(32) => dequant_q8_0_engine(w, r, dst),
        QType::Q4_0G if cols.is_multiple_of(32) => dequant_q4_0_gguf(w.row_bytes(r), dst, cols),
        QType::Q8_0G if cols.is_multiple_of(32) => dequant_q8_0_gguf(w.row_bytes(r), dst, cols),
        _ => w.dequantize_row(r, dst),
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn scale_f32(w: &QTensor, r: usize, b: usize) -> f32 {
    let data: &[u8] = w.data();
    let o = w.scale_offset(r) + 4 * b;
    f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]])
}

#[cfg(target_arch = "aarch64")]
fn dequant_q4_0_engine(w: &QTensor, r: usize, dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let cols = w.cols();
    let nb = cols / 32;
    let data: &[u8] = w.data();
    let rb = nb * 16;
    let ro = r * rb;
    let so = w.scale_offset(r);
    let row = &data[ro..ro + rb];
    // SAFETY: the row slice holds nb 16-byte blocks (`b < nb`, `b * 16 + 16 <= rb`) and `dst` has `cols` floats;
    // all loads/stores are unaligned and every intrinsic is baseline NEON (always available on AArch64).
    unsafe {
        let m4 = vdupq_n_u8(0x0F);
        let c8 = vdupq_n_s8(8);
        for b in 0..nb {
            let sc = f32::from_le_bytes([
                data[so + 4 * b],
                data[so + 4 * b + 1],
                data[so + 4 * b + 2],
                data[so + 4 * b + 3],
            ]);
            let dv = vdupq_n_f32(sc);
            let raw = vld1q_u8(row.as_ptr().add(b * 16));
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m4)), c8);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), c8);
            let lo16 = vmovl_s8(vget_low_s8(lo));
            let lo32a = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
            let lo32b = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
            let hi16 = vmovl_s8(vget_high_s8(lo));
            let lo32c = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
            let lo32d = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
            let p = dst.as_mut_ptr().add(b * 32);
            vst1q_f32(p, vmulq_f32(lo32a, dv));
            vst1q_f32(p.add(4), vmulq_f32(lo32b, dv));
            vst1q_f32(p.add(8), vmulq_f32(lo32c, dv));
            vst1q_f32(p.add(12), vmulq_f32(lo32d, dv));
            let hi16a = vmovl_s8(vget_low_s8(hi));
            let hi32a = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16a)));
            let hi32b = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16a)));
            let hi16b = vmovl_s8(vget_high_s8(hi));
            let hi32c = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16b)));
            let hi32d = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16b)));
            vst1q_f32(p.add(16), vmulq_f32(hi32a, dv));
            vst1q_f32(p.add(20), vmulq_f32(hi32b, dv));
            vst1q_f32(p.add(24), vmulq_f32(hi32c, dv));
            vst1q_f32(p.add(28), vmulq_f32(hi32d, dv));
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn dequant_q4_0_engine(w: &QTensor, r: usize, dst: &mut [f32]) {
    let nb = w.cols() / 32;
    let data: &[u8] = w.data();
    let rb = nb * 16;
    let row = &data[r * rb..r * rb + rb];
    for b in 0..nb {
        let d = scale_f32(w, r, b);
        let blk = &row[b * 16..b * 16 + 16];
        let out = &mut dst[b * 32..b * 32 + 32];
        for j in 0..16 {
            let v = blk[j] as i32;
            out[j] = ((v & 0xF) - 8) as f32 * d;
            out[j + 16] = ((v >> 4) - 8) as f32 * d;
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn dequant_q8_0_engine(w: &QTensor, r: usize, dst: &mut [f32]) {
    use std::arch::aarch64::*;
    let cols = w.cols();
    let nb = cols / 32;
    let data: &[u8] = w.data();
    let rb = nb * 32;
    let ro = r * rb;
    let so = w.scale_offset(r);
    let row = &data[ro..ro + rb];
    // SAFETY: as in `dequant_q4_0_engine`: blocks and outputs are in bounds, unaligned loads/stores, baseline NEON.
    unsafe {
        for b in 0..nb {
            let sc = f32::from_le_bytes([
                data[so + 4 * b],
                data[so + 4 * b + 1],
                data[so + 4 * b + 2],
                data[so + 4 * b + 3],
            ]);
            let dv = vdupq_n_f32(sc);
            let raw = vld1q_s8(row.as_ptr().add(b * 32) as *const i8);
            let lo16 = vmovl_s8(vget_low_s8(raw));
            let hi16 = vmovl_s8(vget_high_s8(raw));
            let p = dst.as_mut_ptr().add(b * 32);
            vst1q_f32(p, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), dv));
            vst1q_f32(p.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), dv));
            vst1q_f32(p.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), dv));
            vst1q_f32(p.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), dv));
            let raw2 = vld1q_s8(row.as_ptr().add(b * 32 + 16) as *const i8);
            let lo16 = vmovl_s8(vget_low_s8(raw2));
            let hi16 = vmovl_s8(vget_high_s8(raw2));
            vst1q_f32(p.add(16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), dv));
            vst1q_f32(p.add(20), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), dv));
            vst1q_f32(p.add(24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), dv));
            vst1q_f32(p.add(28), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), dv));
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn dequant_q8_0_engine(w: &QTensor, r: usize, dst: &mut [f32]) {
    let nb = w.cols() / 32;
    let data: &[u8] = w.data();
    let rb = nb * 32;
    let row = &data[r * rb..r * rb + rb];
    for b in 0..nb {
        let d = scale_f32(w, r, b);
        let blk = &row[b * 32..b * 32 + 32];
        let out = &mut dst[b * 32..b * 32 + 32];
        for j in 0..32 {
            out[j] = (blk[j] as i8) as f32 * d;
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn dequant_q4_0_gguf(row: &[u8], dst: &mut [f32], cols: usize) {
    use std::arch::aarch64::*;
    let nb = cols / 32;
    // SAFETY: `row` came from `QTensor::row_bytes` (18 bytes per block), `dst` holds `cols` floats; unaligned
    // loads/stores and baseline NEON.
    unsafe {
        let m4 = vdupq_n_u8(0x0F);
        let c8 = vdupq_n_s8(8);
        for b in 0..nb {
            let k = row.as_ptr().add(b * 18);
            let sc = f16_to_f32(u16::from_le_bytes([*k, *k.add(1)]));
            let dv = vdupq_n_f32(sc);
            let raw = vld1q_u8(k.add(2));
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m4)), c8);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), c8);
            let lo16 = vmovl_s8(vget_low_s8(lo));
            let lo_hi16 = vmovl_s8(vget_high_s8(lo));
            let hi16 = vmovl_s8(vget_low_s8(hi));
            let hi_hi16 = vmovl_s8(vget_high_s8(hi));
            let p = dst.as_mut_ptr().add(b * 32);
            vst1q_f32(p, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), dv));
            vst1q_f32(p.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), dv));
            vst1q_f32(p.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_hi16))), dv));
            vst1q_f32(p.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_hi16))), dv));
            vst1q_f32(p.add(16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), dv));
            vst1q_f32(p.add(20), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), dv));
            vst1q_f32(p.add(24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_hi16))), dv));
            vst1q_f32(p.add(28), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_hi16))), dv));
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn dequant_q4_0_gguf(row: &[u8], dst: &mut [f32], cols: usize) {
    let nb = cols / 32;
    for b in 0..nb {
        let blk = &row[b * 18..b * 18 + 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let out = &mut dst[b * 32..b * 32 + 32];
        for j in 0..16 {
            let v = blk[2 + j] as i32;
            out[j] = ((v & 0xF) - 8) as f32 * d;
            out[j + 16] = ((v >> 4) - 8) as f32 * d;
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn dequant_q8_0_gguf(row: &[u8], dst: &mut [f32], cols: usize) {
    use std::arch::aarch64::*;
    let nb = cols / 32;
    // SAFETY: as in `dequant_q4_0_gguf`; a block is 34 bytes: f16 scale then 32 signed bytes.
    unsafe {
        for b in 0..nb {
            let k = row.as_ptr().add(b * 34);
            let sc = f16_to_f32(u16::from_le_bytes([*k, *k.add(1)]));
            let dv = vdupq_n_f32(sc);
            let raw = vld1q_s8(k.add(2) as *const i8);
            let raw2 = vld1q_s8(k.add(18) as *const i8);
            let lo16 = vmovl_s8(vget_low_s8(raw));
            let hi16 = vmovl_s8(vget_high_s8(raw));
            let lo16b = vmovl_s8(vget_low_s8(raw2));
            let hi16b = vmovl_s8(vget_high_s8(raw2));
            let p = dst.as_mut_ptr().add(b * 32);
            vst1q_f32(p, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), dv));
            vst1q_f32(p.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), dv));
            vst1q_f32(p.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), dv));
            vst1q_f32(p.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), dv));
            vst1q_f32(p.add(16), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16b))), dv));
            vst1q_f32(p.add(20), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16b))), dv));
            vst1q_f32(p.add(24), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16b))), dv));
            vst1q_f32(p.add(28), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16b))), dv));
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn dequant_q8_0_gguf(row: &[u8], dst: &mut [f32], cols: usize) {
    let nb = cols / 32;
    for b in 0..nb {
        let blk = &row[b * 34..b * 34 + 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let out = &mut dst[b * 32..b * 32 + 32];
        for j in 0..32 {
            out[j] = (blk[2 + j] as i8) as f32 * d;
        }
    }
}

#[inline(always)]
fn step16(a0: &mut [f32; 8], a1: &mut [f32; 8], w: &[f32], x: &[f32]) {
    for l in 0..8 {
        a0[l] = w[l].mul_add(x[l], a0[l]);
        a1[l] = w[8 + l].mul_add(x[8 + l], a1[l]);
    }
}

/// Fused `Q4_0` / `Q8_0` row × float-activation dot. First dequantizes each 32-weight block into the same accumulator
/// order as [`vector::dot`] (`a0` lanes take 0..8 of every 16-element step, `a1` lanes 8..16) and computes each
/// weight as `integer * scale` before the FMA, so the result is **bit-identical** to [`dequant_row`] followed by
/// [`vector::dot`] (tested). This is the float-activation decode path: avoiding the scratch row write/read and the
/// per-block scale accessor call brings it to Java's `dotQ4` / `dotQ8` shape.
#[cfg(not(target_arch = "aarch64"))]
fn dot_fused_engine(w: &QTensor, r: usize, x: &[f32], kind: u8) -> f32 {
    let cols = w.cols();
    let nb = cols / 32;
    let data: &[u8] = w.data();
    let mut a0 = [0f32; 8];
    let mut a1 = [0f32; 8];
    let mut wb = [0f32; 32];
    if kind == 0 {
        let rb = nb * 16;
        let row = &data[r * rb..r * rb + rb];
        for b in 0..nb {
            let d = scale_f32(w, r, b);
            let blk = &row[b * 16..b * 16 + 16];
            for j in 0..16 {
                let v = blk[j] as i32;
                wb[j] = ((v & 0xF) - 8) as f32 * d;
                wb[j + 16] = ((v >> 4) - 8) as f32 * d;
            }
            let xb = &x[b * 32..b * 32 + 32];
            step16(&mut a0, &mut a1, &wb[..16], &xb[..16]);
            step16(&mut a0, &mut a1, &wb[16..], &xb[16..]);
        }
    } else {
        let rb = nb * 32;
        let row = &data[r * rb..r * rb + rb];
        for b in 0..nb {
            let d = scale_f32(w, r, b);
            let blk = &row[b * 32..b * 32 + 32];
            for j in 0..32 {
                wb[j] = (blk[j] as i8) as f32 * d;
            }
            let xb = &x[b * 32..b * 32 + 32];
            step16(&mut a0, &mut a1, &wb[..16], &xb[..16]);
            step16(&mut a0, &mut a1, &wb[16..], &xb[16..]);
        }
    }
    let v = [0, 1, 2, 3, 4, 5, 6, 7].map(|l| a0[l] + a1[l]);
    lane_sum8(v)
}

fn dot_fused_gguf(row: &[u8], cols: usize, x: &[f32], kind: u8) -> f32 {
    let nb = cols / 32;
    let mut a0 = [0f32; 8];
    let mut a1 = [0f32; 8];
    let mut wb = [0f32; 32];
    if kind == 0 {
        for b in 0..nb {
            let blk = &row[b * 18..b * 18 + 18];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for j in 0..16 {
                let v = blk[2 + j] as i32;
                wb[j] = ((v & 0xF) - 8) as f32 * d;
                wb[j + 16] = ((v >> 4) - 8) as f32 * d;
            }
            let xb = &x[b * 32..b * 32 + 32];
            step16(&mut a0, &mut a1, &wb[..16], &xb[..16]);
            step16(&mut a0, &mut a1, &wb[16..], &xb[16..]);
        }
    } else {
        for b in 0..nb {
            let blk = &row[b * 34..b * 34 + 34];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            for j in 0..32 {
                wb[j] = (blk[2 + j] as i8) as f32 * d;
            }
            let xb = &x[b * 32..b * 32 + 32];
            step16(&mut a0, &mut a1, &wb[..16], &xb[..16]);
            step16(&mut a0, &mut a1, &wb[16..], &xb[16..]);
        }
    }
    let v = [0, 1, 2, 3, 4, 5, 6, 7].map(|l| a0[l] + a1[l]);
    lane_sum8(v)
}

#[cfg(target_arch = "aarch64")]
fn dot_fused_q4_0_aarch64(w: &QTensor, r: usize, row: &[u8], cols: usize, x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let nb = cols / 32;
    let data: &[u8] = w.data();
    let so = w.scale_offset(r);
    // SAFETY: `row` holds `nb` 16-byte blocks, `x` has `cols >= nb*32` floats, `data` holds the scales asserted by
    // QTensor; unaligned loads, baseline NEON. The accumulation is exactly `vector::dot`'s two 8-lane accumulators.
    unsafe {
        let m4 = vdupq_n_u8(0x0F);
        let c8 = vdupq_n_s8(8);
        let mut a0l = vdupq_n_f32(0.0);
        let mut a0h = vdupq_n_f32(0.0);
        let mut a1l = vdupq_n_f32(0.0);
        let mut a1h = vdupq_n_f32(0.0);
        for b in 0..nb {
            let d = f32::from_le_bytes([data[so + 4 * b], data[so + 4 * b + 1], data[so + 4 * b + 2], data[so + 4 * b + 3]]);
            let dv = vdupq_n_f32(d);
            let raw = vld1q_u8(row.as_ptr().add(b * 16));
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(raw, m4)), c8);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(raw, 4)), c8);
            let lo16 = vmovl_s8(vget_low_s8(lo));
            let lo_hi16 = vmovl_s8(vget_high_s8(lo));
            let hi16 = vmovl_s8(vget_low_s8(hi));
            let hi_hi16 = vmovl_s8(vget_high_s8(hi));
            let xp = x.as_ptr().add(b * 32);
            a0l = vfmaq_f32(a0l, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), dv), vld1q_f32(xp));
            a0h = vfmaq_f32(a0h, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), dv), vld1q_f32(xp.add(4)));
            a1l = vfmaq_f32(a1l, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo_hi16))), dv), vld1q_f32(xp.add(8)));
            a1h = vfmaq_f32(a1h, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo_hi16))), dv), vld1q_f32(xp.add(12)));
            a0l = vfmaq_f32(a0l, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), dv), vld1q_f32(xp.add(16)));
            a0h = vfmaq_f32(a0h, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), dv), vld1q_f32(xp.add(20)));
            a1l = vfmaq_f32(a1l, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi_hi16))), dv), vld1q_f32(xp.add(24)));
            a1h = vfmaq_f32(a1h, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi_hi16))), dv), vld1q_f32(xp.add(28)));
        }
        let vl = vaddq_f32(a0l, a1l);
        let vh = vaddq_f32(a0h, a1h);
        let t = vaddq_f32(vl, vh);
        let mut s = [0f32; 4];
        vst1q_f32(s.as_mut_ptr(), t);
        (s[0] + s[2]) + (s[1] + s[3])
    }
}

#[cfg(target_arch = "aarch64")]
fn dot_fused_q8_0_aarch64(w: &QTensor, r: usize, row: &[u8], cols: usize, x: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let nb = cols / 32;
    let data: &[u8] = w.data();
    let so = w.scale_offset(r);
    // SAFETY: as in `dot_fused_q4_0_aarch64`; a block is 32 signed bytes.
    unsafe {
        let mut a0l = vdupq_n_f32(0.0);
        let mut a0h = vdupq_n_f32(0.0);
        let mut a1l = vdupq_n_f32(0.0);
        let mut a1h = vdupq_n_f32(0.0);
        for b in 0..nb {
            let d = f32::from_le_bytes([data[so + 4 * b], data[so + 4 * b + 1], data[so + 4 * b + 2], data[so + 4 * b + 3]]);
            let dv = vdupq_n_f32(d);
            let raw0 = vld1q_s8(row.as_ptr().add(b * 32) as *const i8);
            let raw1 = vld1q_s8(row.as_ptr().add(b * 32 + 16) as *const i8);
            let l16 = vmovl_s8(vget_low_s8(raw0));
            let h16 = vmovl_s8(vget_high_s8(raw0));
            let l16b = vmovl_s8(vget_low_s8(raw1));
            let h16b = vmovl_s8(vget_high_s8(raw1));
            let xp = x.as_ptr().add(b * 32);
            a0l = vfmaq_f32(a0l, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l16))), dv), vld1q_f32(xp));
            a0h = vfmaq_f32(a0h, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l16))), dv), vld1q_f32(xp.add(4)));
            a1l = vfmaq_f32(a1l, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h16))), dv), vld1q_f32(xp.add(8)));
            a1h = vfmaq_f32(a1h, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h16))), dv), vld1q_f32(xp.add(12)));
            a0l = vfmaq_f32(a0l, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l16b))), dv), vld1q_f32(xp.add(16)));
            a0h = vfmaq_f32(a0h, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l16b))), dv), vld1q_f32(xp.add(20)));
            a1l = vfmaq_f32(a1l, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h16b))), dv), vld1q_f32(xp.add(24)));
            a1h = vfmaq_f32(a1h, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h16b))), dv), vld1q_f32(xp.add(28)));
        }
        let vl = vaddq_f32(a0l, a1l);
        let vh = vaddq_f32(a0h, a1h);
        let t = vaddq_f32(vl, vh);
        let mut s = [0f32; 4];
        vst1q_f32(s.as_mut_ptr(), t);
        (s[0] + s[2]) + (s[1] + s[3])
    }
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
        QType::Q4_0 if cols.is_multiple_of(32) => {
            #[cfg(target_arch = "aarch64")]
            {
                let _ = scratch;
                let nb = cols / 32;
                let data: &[u8] = w.data();
                let rb = nb * 16;
                let row = &data[r * rb..r * rb + rb];
                dot_fused_q4_0_aarch64(w, r, row, cols, &x[..cols])
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let _ = scratch;
                dot_fused_engine(w, r, &x[..cols], 0)
            }
        }
        QType::Q8_0 if cols.is_multiple_of(32) => {
            #[cfg(target_arch = "aarch64")]
            {
                let _ = scratch;
                let nb = cols / 32;
                let data: &[u8] = w.data();
                let rb = nb * 32;
                let row = &data[r * rb..r * rb + rb];
                dot_fused_q8_0_aarch64(w, r, row, cols, &x[..cols])
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let _ = scratch;
                dot_fused_engine(w, r, &x[..cols], 1)
            }
        }
        QType::Q4_0G if cols.is_multiple_of(32) => dot_fused_gguf(w.row_bytes(r), cols, &x[..cols], 0),
        QType::Q8_0G if cols.is_multiple_of(32) => dot_fused_gguf(w.row_bytes(r), cols, &x[..cols], 1),
        _ => {
            if scratch.len() < cols {
                scratch.resize(cols, 0.0);
            }
            dequant_row(w, r, &mut scratch[..cols]);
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

    #[test]
    fn fast_dequant_and_fused_dots_match_the_generic_ones_bit_for_bit() {
        use jllm_formats::halves::f32_to_f16;
        use jllm_formats::{Bytes, QTensor};
        let mut r = 0x1234_5678_9abc_def1u64;
        let mut rnd = || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        // engine layout Q4_0 / Q8_0
        for t in [QType::Q4_0, QType::Q8_0] {
            for cols in [64usize, 1024, 3072] {
                let rows = 3;
                let w = QTensor::quantize(t, rows, cols, &|row, dst| {
                    for (j, v) in dst.iter_mut().enumerate() {
                        *v = ((((row * 131 + j * 17) % 2001) as f32) - 1000.0) * 1e-3
                            + row as f32 * 0.01
                            + j as f32 * 1e-5;
                    }
                })
                .unwrap();
                for row in 0..rows {
                    let mut fast = vec![0f32; cols];
                    let mut slow = vec![0f32; cols];
                    dequant_row(&w, row, &mut fast);
                    w.dequantize_row(row, &mut slow);
                    assert_eq!(
                        fast.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        slow.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "dequant {t} row {row}"
                    );
                    let x: Vec<f32> = (0..cols).map(|_| ((rnd() % 2000) as f32 * 1e-3 - 1.0) * 0.5).collect();
                    let mut scratch = Vec::new();
                    let got = dot_row(&w, row, &x, &mut scratch);
                    let want = vector::dot(&slow, &x);
                    assert_eq!(got.to_bits(), want.to_bits(), "fused dot {t} cols {cols} row {row}: {got} vs {want}");
                }
            }
        }
        // GGUF views Q4_0G / Q8_0G (contiguous blocks, f16 scale inside each block)
        for (t, block, qoff, sbits, qbytes) in [
            (QType::Q4_0G, 18usize, 2usize, 0.01f32, 16usize),
            (QType::Q8_0G, 34usize, 2usize, 0.01f32, 32usize),
        ] {
            for cols in [64usize, 1024] {
                let rows = 2;
                let nb = cols / 32;
                let mut data = vec![0u8; rows * nb * block];
                for rr in 0..rows {
                    for b in 0..nb {
                        let blk = &mut data[(rr * nb + b) * block..(rr * nb + b + 1) * block];
                        let sc = f32_to_f16(sbits * (0.5 + (rnd() % 100) as f32 / 100.0));
                        blk[..2].copy_from_slice(&sc.to_le_bytes());
                        for byte in &mut blk[qoff..qoff + qbytes] {
                            *byte = rnd() as u8;
                        }
                    }
                }
                let w = QTensor::mapped(t, rows, cols, Bytes::from_vec(data)).unwrap();
                for row in 0..rows {
                    let mut fast = vec![0f32; cols];
                    let mut slow = vec![0f32; cols];
                    dequant_row(&w, row, &mut fast);
                    w.dequantize_row(row, &mut slow);
                    assert_eq!(
                        fast.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        slow.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "dequant {t} row {row}"
                    );
                    let x: Vec<f32> = (0..cols).map(|_| ((rnd() % 2000) as f32 * 1e-3 - 1.0) * 0.5).collect();
                    let mut scratch = Vec::new();
                    let got = dot_row(&w, row, &x, &mut scratch);
                    let want = vector::dot(&slow, &x);
                    assert_eq!(got.to_bits(), want.to_bits(), "fused dot {t} cols {cols} row {row}");
                }
            }
        }
    }
}
