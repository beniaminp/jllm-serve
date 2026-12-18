//! AArch64 dot products: `jllm_cpu_arm.inc`. Two levels from one body (macro `level_mod!`): plain NEON (`smull` +
//! `sadalp`) and dotprod (`sdot`, ARMv8.2 FEAT_DotProd: Apple M1 and later, Cortex-A76+, Neoverse N1+, Graviton 2+).
//!
//! `dot16(acc, a, b)` adds the products of 16 signed bytes into 4 int32 lanes (which products land in which lane differs
//! between the two forms; only the lanes' total is used, per 16 or 32 weights).
//!
//! `vdotq_s32` is still unstable in Rust 1.97 (stable in 1.98, docs/30 §30.3), so the dotprod form is an `sdot`
//! instruction in inline assembly. Q2_K has no AArch64 kernel yet: `super::kernel` falls back to the scalar one.
//!
//! This module compiles on aarch64 only and **has not been run** (the development machine is x86-64): it is checked
//! with `cargo check --target aarch64-unknown-linux-gnu`.

#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
#![allow(unsafe_op_in_unsafe_fn)]

use super::common::*;
use std::arch::aarch64::*;
use std::slice::from_raw_parts as sl;

#[target_feature(enable = "neon")]
#[inline]
unsafe fn dot16_neon(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    let hi = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    vpadalq_s16(vpadalq_s16(acc, lo), hi)
}

#[target_feature(enable = "neon,dotprod")]
#[inline]
unsafe fn dot16_dotprod(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut r = acc;
    // SAFETY: `sdot` needs FEAT_DotProd, which this function's target feature guarantees
    std::arch::asm!("sdot {r:v}.4s, {a:v}.16b, {b:v}.16b", r = inout(vreg) r, a = in(vreg) a, b = in(vreg) b,
        options(pure, nomem, nostack));
    r
}

macro_rules! level_mod {
    ($m:ident, $feat:literal, $dot:path) => {
        pub mod $m {
            use super::*;
            use jllm_formats::QType;

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn dot16(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
                $dot(acc, a, b)
            }
            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn zero() -> int32x4_t {
                vdupq_n_s32(0)
            }
            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn ld(p: *const u8) -> uint8x16_t {
                vld1q_u8(p)
            }
            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn ldx(p: *const i8) -> int8x16_t {
                vld1q_s8(p)
            }
            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn s8(v: uint8x16_t) -> int8x16_t {
                vreinterpretq_s8_u8(v)
            }
            /// The f16 at `p` widened with the bit arithmetic of `jllm_formats::halves::f16_to_f32`, inlined here:
            /// the hot loops call it once per 32-weight block, and a cross-crate call there costs more than the
            /// conversion itself (the SWAR form matches the scalar and all other levels bit for bit).
            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn h16(p: *const u8) -> f32 {
                let h = u16::from_le(std::ptr::read_unaligned(p as *const u16)) as u32;
                let sign = (h & 0x8000) << 16;
                let exp = (h >> 10) & 0x1f;
                let man = h & 0x3ff;
                let bits = if exp == 0 {
                    if man == 0 {
                        sign
                    } else {
                        // exact: mant * 2^-24, as the C library computes it
                        ((man as f32) * 5.960_464_5e-8f32).to_bits() | sign
                    }
                } else if exp == 31 {
                    sign | 0x7f80_0000 | (man << 13)
                } else {
                    sign | ((exp + 112) << 23) | (man << 13)
                };
                f32::from_bits(bits)
            }

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn f32_at(p: *const u8) -> f32 {
                f32::from_bits(u32::from_le(std::ptr::read_unaligned(p as *const u32)))
            }
            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn fma(acc: float32x4_t, p: int32x4_t, s: f32) -> float32x4_t {
                vfmaq_n_f32(acc, vcvtq_f32_s32(p), s)
            }
            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn hsum(a: float32x4_t, b: float32x4_t) -> f32 {
                vaddvq_f32(vaddq_f32(a, b))
            }
            /// Where bit j of `qh` (16 bits per call: `hi` selects bits 16..32) is set, 16, else 0 (vqtbl1q + vtstq).
            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn qh_bits(qhv: uint8x16_t, hi: bool) -> uint8x16_t {
                const IDX_LO: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
                const IDX_HI: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
                const BITS: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
                let sel = vqtbl1q_u8(qhv, vld1q_u8(if hi { IDX_HI.as_ptr() } else { IDX_LO.as_ptr() }));
                vandq_u8(vtstq_u8(sel, vld1q_u8(BITS.as_ptr())), vdupq_n_u8(16))
            }

            /// Q4_0 / Q4_0G: `STRIDE` bytes per 32-weight block, nibble bytes at offset `QOFF`; `ENGINE` selects the
            /// engine layout (scales in a separate f32 region at `sc`, addressed by block) versus the GGUF block
            /// layout (f16 scale at the block start). The layout choices are const generics so every monomorphized
            /// kernel has no per-block branches or stride multiplies, as the inlined C functions of `rows_*` in
            /// `jllm_cpu.c`. Two blocks per iteration go into the two accumulators, even blocks to `a0` and odd ones
            /// to `a1` in ascending order, bit-identical to the single-block loop.
            #[target_feature(enable = $feat)]
            unsafe fn q4_0_core<const STRIDE: usize, const QOFF: usize, const ENGINE: bool>(
                blk0: *const u8, sc: *const u8, nb: usize, x: &X,
            ) -> f32 {
                let m4 = vdupq_n_u8(0x0F);
                let c8 = vdupq_n_s8(8);
                let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                let q4_block = |b: usize| -> (int32x4_t, f32) {
                    let k = blk0.add(b * STRIDE);
                    let r = ld(k.add(QOFF));
                    let xb = x.q.add(b * QK);
                    let mut p = dot16(zero(), vsubq_s8(s8(vandq_u8(r, m4)), c8), ldx(xb));
                    p = dot16(p, vsubq_s8(s8(vshrq_n_u8(r, 4)), c8), ldx(xb.add(16)));
                    let w = if ENGINE { f32_at(sc.add(4 * b)) } else { h16(k) };
                    (p, w * *x.d.add(b))
                };
                let mut b = 0;
                // four blocks per iteration: a0 takes b then b+2, a1 takes b+1 then b+3 (same ascending order as
                // the single-block loop, so the bits do not change); loads of the group are independent
                while b + 4 <= nb {
                    let (p0, f0) = q4_block(b);
                    let (p1, f1) = q4_block(b + 1);
                    let (p2, f2) = q4_block(b + 2);
                    let (p3, f3) = q4_block(b + 3);
                    a0 = fma(a0, p0, f0);
                    a1 = fma(a1, p1, f1);
                    a0 = fma(a0, p2, f2);
                    a1 = fma(a1, p3, f3);
                    b += 4;
                }
                if b + 2 <= nb {
                    let (p0, f0) = q4_block(b);
                    let (p1, f1) = q4_block(b + 1);
                    a0 = fma(a0, p0, f0);
                    a1 = fma(a1, p1, f1);
                    b += 2;
                }
                if b < nb {
                    let (p0, f0) = q4_block(b);
                    a0 = fma(a0, p0, f0);
                }
                hsum(a0, a1)
            }

            #[target_feature(enable = $feat)]
            unsafe fn q8_0_core<const STRIDE: usize, const QOFF: usize, const ENGINE: bool>(
                blk0: *const u8, sc: *const u8, nb: usize, x: &X,
            ) -> f32 {
                let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                let q8_block = |b: usize| -> (int32x4_t, f32) {
                    let k = blk0.add(b * STRIDE);
                    let wp = k.add(QOFF) as *const i8;
                    let xb = x.q.add(b * QK);
                    let p = dot16(dot16(zero(), ldx(wp), ldx(xb)), ldx(wp.add(16)), ldx(xb.add(16)));
                    let w = if ENGINE { f32_at(sc.add(4 * b)) } else { h16(k) };
                    (p, w * *x.d.add(b))
                };
                let mut b = 0;
                while b + 4 <= nb {
                    let (p0, f0) = q8_block(b);
                    let (p1, f1) = q8_block(b + 1);
                    let (p2, f2) = q8_block(b + 2);
                    let (p3, f3) = q8_block(b + 3);
                    a0 = fma(a0, p0, f0);
                    a1 = fma(a1, p1, f1);
                    a0 = fma(a0, p2, f2);
                    a1 = fma(a1, p3, f3);
                    b += 4;
                }
                if b + 2 <= nb {
                    let (p0, f0) = q8_block(b);
                    let (p1, f1) = q8_block(b + 1);
                    a0 = fma(a0, p0, f0);
                    a1 = fma(a1, p1, f1);
                    b += 2;
                }
                if b < nb {
                    let (p0, f0) = q8_block(b);
                    a0 = fma(a0, p0, f0);
                }
                hsum(a0, a1)
            }

            #[target_feature(enable = $feat)]
            unsafe fn q4_0(blk: *const u8, sc: *const u8, nb: usize, x: &X) -> f32 { q4_0_core::<16, 0, true>(blk, sc, nb, x) }
            #[target_feature(enable = $feat)]
            unsafe fn q8_0(blk: *const u8, sc: *const u8, nb: usize, x: &X) -> f32 { q8_0_core::<32, 0, true>(blk, sc, nb, x) }
            #[target_feature(enable = $feat)]
            unsafe fn q4_0g(blk: *const u8, _s: *const u8, nb: usize, x: &X) -> f32 {
                q4_0_core::<18, 2, false>(blk, std::ptr::null(), nb, x)
            }
            #[target_feature(enable = $feat)]
            unsafe fn q8_0g(blk: *const u8, _s: *const u8, nb: usize, x: &X) -> f32 {
                q8_0_core::<34, 2, false>(blk, std::ptr::null(), nb, x)
            }

            // Whole-row-range kernels: the row loop stays inside the target-feature function instead of an
            // indirect `DotFn` call per row (the C library's `rows_*` functions).
            #[target_feature(enable = $feat)]
            unsafe fn rows_q4_engine<const STRIDE: usize, const QOFF: usize>(
                w: *const u8, soff: usize, r0: usize, r1: usize, cols: usize, x: &X, out: *mut f32, acc: bool,
            ) {
                let nb = cols / QK;
                let (rb, sb) = (nb * STRIDE, nb * 4);
                for r in r0..r1 {
                    let v = q4_0_core::<STRIDE, QOFF, true>(w.add(r * rb), w.add(soff + r * sb), nb, x);
                    let o = out.add(r - r0);
                    *o = if acc { *o + v } else { v };
                }
            }
            #[target_feature(enable = $feat)]
            unsafe fn rows_q8_engine<const STRIDE: usize, const QOFF: usize>(
                w: *const u8, soff: usize, r0: usize, r1: usize, cols: usize, x: &X, out: *mut f32, acc: bool,
            ) {
                let nb = cols / QK;
                let (rb, sb) = (nb * STRIDE, nb * 4);
                for r in r0..r1 {
                    let v = q8_0_core::<STRIDE, QOFF, true>(w.add(r * rb), w.add(soff + r * sb), nb, x);
                    let o = out.add(r - r0);
                    *o = if acc { *o + v } else { v };
                }
            }
            #[target_feature(enable = $feat)]
            unsafe fn rows_q4_gguf<const STRIDE: usize, const QOFF: usize>(
                w: *const u8, _soff: usize, r0: usize, r1: usize, cols: usize, x: &X, out: *mut f32, acc: bool,
            ) {
                let nb = cols / QK;
                let rb = nb * STRIDE;
                for r in r0..r1 {
                    let v = q4_0_core::<STRIDE, QOFF, false>(w.add(r * rb), std::ptr::null(), nb, x);
                    let o = out.add(r - r0);
                    *o = if acc { *o + v } else { v };
                }
            }
            #[target_feature(enable = $feat)]
            unsafe fn rows_q8_gguf<const STRIDE: usize, const QOFF: usize>(
                w: *const u8, _soff: usize, r0: usize, r1: usize, cols: usize, x: &X, out: *mut f32, acc: bool,
            ) {
                let nb = cols / QK;
                let rb = nb * STRIDE;
                for r in r0..r1 {
                    let v = q8_0_core::<STRIDE, QOFF, false>(w.add(r * rb), std::ptr::null(), nb, x);
                    let o = out.add(r - r0);
                    *o = if acc { *o + v } else { v };
                }
            }
            #[target_feature(enable = $feat)]
            unsafe fn rows_q4_0(w: *const u8, soff: usize, r0: usize, r1: usize, cols: usize, x: &X, out: *mut f32, acc: bool) {
                rows_q4_engine::<16, 0>(w, soff, r0, r1, cols, x, out, acc)
            }
            #[target_feature(enable = $feat)]
            unsafe fn rows_q8_0(w: *const u8, soff: usize, r0: usize, r1: usize, cols: usize, x: &X, out: *mut f32, acc: bool) {
                rows_q8_engine::<32, 0>(w, soff, r0, r1, cols, x, out, acc)
            }
            #[target_feature(enable = $feat)]
            unsafe fn rows_q4_0g(w: *const u8, soff: usize, r0: usize, r1: usize, cols: usize, x: &X, out: *mut f32, acc: bool) {
                rows_q4_gguf::<18, 2>(w, soff, r0, r1, cols, x, out, acc)
            }
            #[target_feature(enable = $feat)]
            unsafe fn rows_q8_0g(w: *const u8, soff: usize, r0: usize, r1: usize, cols: usize, x: &X, out: *mut f32, acc: bool) {
                rows_q8_gguf::<34, 2>(w, soff, r0, r1, cols, x, out, acc)
            }
            #[target_feature(enable = $feat)]
            unsafe fn rows_q41<const Q5: bool>(w: *const u8, _soff: usize, r0: usize, r1: usize, cols: usize, x: &X, out: *mut f32, acc: bool) {
                let nb = cols / QK;
                let rb = nb * if Q5 { 24 } else { 20 };
                for r in r0..r1 {
                    let v = q41_core::<Q5>(w.add(r * rb), nb, x);
                    let o = out.add(r - r0);
                    *o = if acc { *o + v } else { v };
                }
            }
            #[target_feature(enable = $feat)]
            unsafe fn rows_q4_1(w: *const u8, soff: usize, r0: usize, r1: usize, cols: usize, x: &X, out: *mut f32, acc: bool) {
                rows_q41::<false>(w, soff, r0, r1, cols, x, out, acc)
            }
            #[target_feature(enable = $feat)]
            unsafe fn rows_q5_1(w: *const u8, soff: usize, r0: usize, r1: usize, cols: usize, x: &X, out: *mut f32, acc: bool) {
                rows_q41::<true>(w, soff, r0, r1, cols, x, out, acc)
            }
            #[target_feature(enable = $feat)]
            unsafe fn rows_q6_k(w: *const u8, _soff: usize, r0: usize, r1: usize, cols: usize, x: &X, out: *mut f32, acc: bool) {
                let nsb = cols / QK_K;
                let rb = nsb * 210;
                for r in r0..r1 {
                    let v = q6_k(w.add(r * rb), std::ptr::null(), nsb, x);
                    let o = out.add(r - r0);
                    *o = if acc { *o + v } else { v };
                }
            }
            /// Whole-row-range entry point for Q4_K (Java `rows_q4_k`): one NEON kernel call per row, all rows
            /// in one contiguous output slice (Q4_K_M Gemma 4 matrices).
            #[target_feature(enable = $feat)]
            unsafe fn rows_q4_k(w: *const u8, _soff: usize, r0: usize, r1: usize, cols: usize, x: &X, out: *mut f32, acc: bool) {
                let nsb = cols / QK_K;
                let rb = nsb * 144;
                for r in r0..r1 {
                    let v = q4_k(w.add(r * rb), std::ptr::null(), nsb, x);
                    let o = out.add(r - r0);
                    *o = if acc { *o + v } else { v };
                }
            }
            /// Whole-row-range entry point for Q5_K (Java `rows_q5_k`).
            #[target_feature(enable = $feat)]
            unsafe fn rows_q5_k(w: *const u8, _soff: usize, r0: usize, r1: usize, cols: usize, x: &X, out: *mut f32, acc: bool) {
                let nsb = cols / QK_K;
                let rb = nsb * 176;
                for r in r0..r1 {
                    let v = q5_k(w.add(r * rb), std::ptr::null(), nsb, x);
                    let o = out.add(r - r0);
                    *o = if acc { *o + v } else { v };
                }
            }

            #[target_feature(enable = $feat)]
            unsafe fn q4_k(blk: *const u8, _s: *const u8, nsb: usize, x: &X) -> f32 {
                let m4 = vdupq_n_u8(0x0F);
                let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                let (mut minus, mut ws) = (0f32, [0f32; 8]);
                for sb in 0..nsb {
                    let q = blk.add(sb * 144);
                    let b0 = sb * 8;
                    minus = k4_prologue(sl(q, 144), sl(x.d.add(b0), 8), sl(x.s.add(b0), 8), &mut ws, minus);
                    let xb = x.q.add(b0 * QK);
                    for g in 0..4 {
                        let (ra, rb) = (ld(q.add(16 + 32 * g)), ld(q.add(32 + 32 * g)));
                        let (xa, xh) = (xb.add(64 * g), xb.add(64 * g + 32));
                        let mut p0 = dot16(zero(), s8(vandq_u8(ra, m4)), ldx(xa));
                        p0 = dot16(p0, s8(vandq_u8(rb, m4)), ldx(xa.add(16)));
                        let mut p1 = dot16(zero(), s8(vshrq_n_u8(ra, 4)), ldx(xh));
                        p1 = dot16(p1, s8(vshrq_n_u8(rb, 4)), ldx(xh.add(16)));
                        a0 = fma(a0, p0, ws[2 * g]);
                        a1 = fma(a1, p1, ws[2 * g + 1]);
                    }
                }
                hsum(a0, a1) - minus
            }

            #[target_feature(enable = $feat)]
            unsafe fn q5_k(blk: *const u8, _s: *const u8, nsb: usize, x: &X) -> f32 {
                let m4 = vdupq_n_u8(0x0F);
                let b16 = vdupq_n_u8(0x10);
                let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                let (mut minus, mut ws) = (0f32, [0f32; 8]);
                for sb in 0..nsb {
                    let q = blk.add(sb * 176);
                    let b0 = sb * 8;
                    minus = k4_prologue(sl(q, 176), sl(x.d.add(b0), 8), sl(x.s.add(b0), 8), &mut ws, minus);
                    let xb = x.q.add(b0 * QK);
                    let (mut ha, mut hb) = (ld(q.add(16)), ld(q.add(32)));
                    for g in 0..4 {
                        let (ra, rb) = (ld(q.add(48 + 32 * g)), ld(q.add(64 + 32 * g)));
                        let la = vorrq_u8(vandq_u8(ra, m4), vandq_u8(vshlq_n_u8(ha, 4), b16));
                        let lb = vorrq_u8(vandq_u8(rb, m4), vandq_u8(vshlq_n_u8(hb, 4), b16));
                        let ua = vorrq_u8(vshrq_n_u8(ra, 4), vandq_u8(vshlq_n_u8(ha, 3), b16));
                        let ub = vorrq_u8(vshrq_n_u8(rb, 4), vandq_u8(vshlq_n_u8(hb, 3), b16));
                        ha = vshrq_n_u8(ha, 2);
                        hb = vshrq_n_u8(hb, 2);
                        let (xa, xh) = (xb.add(64 * g), xb.add(64 * g + 32));
                        let p0 = dot16(dot16(zero(), s8(la), ldx(xa)), s8(lb), ldx(xa.add(16)));
                        let p1 = dot16(dot16(zero(), s8(ua), ldx(xh)), s8(ub), ldx(xh.add(16)));
                        a0 = fma(a0, p0, ws[2 * g]);
                        a1 = fma(a1, p1, ws[2 * g + 1]);
                    }
                }
                hsum(a0, a1) - minus
            }

            #[target_feature(enable = $feat)]
            unsafe fn q6_k(blk: *const u8, _s: *const u8, nsb: usize, x: &X) -> f32 {
                let m4 = vdupq_n_u8(0x0F);
                let m3 = vdupq_n_u8(0x30);
                let c32 = vdupq_n_s8(32);
                let (mut a0, mut a1) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
                let mut ws = [0f32; 16];
                for sb in 0..nsb {
                    let q = blk.add(sb * 210);
                    let b0 = sb * 8;
                    q6k_prologue(sl(q, 210), sl(x.d.add(b0), 8), &mut ws);
                    for half in 0..2 {
                        let ql = q.add(64 * half);
                        let qh = q.add(128 + 32 * half);
                        let xb = x.q.add((b0 + 4 * half) * QK);
                        let wh = &ws[8 * half..];
                        for hh in 0..2 {
                            let (l0, l1) = (ld(ql.add(16 * hh)), ld(ql.add(32 + 16 * hh)));
                            let h = ld(qh.add(16 * hh));
                            let w0 = vsubq_s8(s8(vorrq_u8(vandq_u8(l0, m4), vandq_u8(vshlq_n_u8(h, 4), m3))), c32);
                            let w1 = vsubq_s8(s8(vorrq_u8(vandq_u8(l1, m4), vandq_u8(vshlq_n_u8(h, 2), m3))), c32);
                            let w2 = vsubq_s8(s8(vorrq_u8(vshrq_n_u8(l0, 4), vandq_u8(h, m3))), c32);
                            let w3 = vsubq_s8(s8(vorrq_u8(vshrq_n_u8(l1, 4), vandq_u8(vshrq_n_u8(h, 2), m3))), c32);
                            let p0 = dot16(zero(), w0, ldx(xb.add(16 * hh)));
                            let p1 = dot16(zero(), w1, ldx(xb.add(32 + 16 * hh)));
                            let p2 = dot16(zero(), w2, ldx(xb.add(64 + 16 * hh)));
                            let p3 = dot16(zero(), w3, ldx(xb.add(96 + 16 * hh)));
                            a0 = fma(a0, p0, wh[hh]);
                            a1 = fma(a1, p1, wh[2 + hh]);
                            a0 = fma(a0, p2, wh[4 + hh]);
                            a1 = fma(a1, p3, wh[6 + hh]);
                        }
                    }
                }
                hsum(a0, a1)
            }

            #[target_feature(enable = $feat)]
            unsafe fn q41_core<const Q5: bool>(q: *const u8, nb: usize, x: &X) -> f32 {
                let m4 = vdupq_n_u8(0x0F);
                let mut acc = vdupq_n_f32(0.0);
                let mut minus = 0f32;
                let bytes = if Q5 { 24usize } else { 20usize };
                for b in 0..nb {
                    let k = q.add(b * bytes);
                    let r = ld(k.add(if Q5 { 8 } else { 4 }));
                    let (mut lo, mut hi) = (vandq_u8(r, m4), vshrq_n_u8(r, 4));
                    if Q5 {
                        let qhv = ld(k.add(4));
                        lo = vorrq_u8(lo, qh_bits(qhv, false));
                        hi = vorrq_u8(hi, qh_bits(qhv, true));
                    }
                    let xb = x.q.add(b * QK);
                    let p = dot16(dot16(zero(), s8(lo), ldx(xb)), s8(hi), ldx(xb.add(16)));
                    let xd = *x.d.add(b);
                    acc = fma(acc, p, h16(k) * xd);
                    minus += h16(k.add(2)) * xd * *x.s.add(b) as f32;
                }
                vaddvq_f32(acc) + minus
            }
            #[target_feature(enable = $feat)]
            unsafe fn q4_1(blk: *const u8, _s: *const u8, nb: usize, x: &X) -> f32 { q41_core::<false>(blk, nb, x) }
            #[target_feature(enable = $feat)]
            unsafe fn q5_1(blk: *const u8, _s: *const u8, nb: usize, x: &X) -> f32 { q41_core::<true>(blk, nb, x) }

            #[target_feature(enable = $feat)]
            unsafe fn q5_0(blk: *const u8, _s: *const u8, nb: usize, x: &X) -> f32 {
                let m4 = vdupq_n_u8(0x0F);
                let c16 = vdupq_n_s8(16);
                let mut acc = vdupq_n_f32(0.0);
                for b in 0..nb {
                    let k = blk.add(b * 22);
                    let r = ld(k.add(6));
                    let qhv = ld(k.add(2));
                    let lo = vsubq_s8(s8(vorrq_u8(vandq_u8(r, m4), qh_bits(qhv, false))), c16);
                    let hi = vsubq_s8(s8(vorrq_u8(vshrq_n_u8(r, 4), qh_bits(qhv, true))), c16);
                    let xb = x.q.add(b * QK);
                    let p = dot16(dot16(zero(), lo, ldx(xb)), hi, ldx(xb.add(16)));
                    acc = fma(acc, p, h16(k) * *x.d.add(b));
                }
                vaddvq_f32(acc)
            }

            #[target_feature(enable = $feat)]
            unsafe fn tab_core(q: *const u8, nb: usize, x: &X, fp4: bool) -> f32 {
                let m4 = vdupq_n_u8(0x0F);
                let t = if fp4 { &KV_MXFP4 } else { &KV_IQ4NL };
                let tab = vld1q_s8(t.as_ptr());
                let mut acc = vdupq_n_f32(0.0);
                let bytes = if fp4 { 17 } else { 18 };
                for b in 0..nb {
                    let k = q.add(b * bytes);
                    let r = ld(k.add(if fp4 { 1 } else { 2 }));
                    let lo = vqtbl1q_s8(tab, vandq_u8(r, m4));
                    let hi = vqtbl1q_s8(tab, vshrq_n_u8(r, 4));
                    let xb = x.q.add(b * QK);
                    let p = dot16(dot16(zero(), lo, ldx(xb)), hi, ldx(xb.add(16)));
                    let d = if fp4 { e8m0_half(*k as u32) } else { h16(k) };
                    acc = fma(acc, p, d * *x.d.add(b));
                }
                vaddvq_f32(acc)
            }
            #[target_feature(enable = $feat)]
            unsafe fn iq4_nl(blk: *const u8, _s: *const u8, nb: usize, x: &X) -> f32 { tab_core(blk, nb, x, false) }
            #[target_feature(enable = $feat)]
            unsafe fn mxfp4(blk: *const u8, _s: *const u8, nb: usize, x: &X) -> f32 { tab_core(blk, nb, x, true) }

            #[target_feature(enable = $feat)]
            unsafe fn iq4_xs(blk: *const u8, _s: *const u8, nsb: usize, x: &X) -> f32 {
                let m4 = vdupq_n_u8(0x0F);
                let tab = vld1q_s8(KV_IQ4NL.as_ptr());
                let mut acc = vdupq_n_f32(0.0);
                for sb in 0..nsb {
                    let q = blk.add(sb * 136);
                    let d = h16(q);
                    let sh = *q.add(2) as u32 | ((*q.add(3) as u32) << 8);
                    for ib in 0..8 {
                        let r = ld(q.add(8 + 16 * ib));
                        let lo = vqtbl1q_s8(tab, vandq_u8(r, m4));
                        let hi = vqtbl1q_s8(tab, vshrq_n_u8(r, 4));
                        let xb = x.q.add((sb * 8 + ib) * QK);
                        let p = dot16(dot16(zero(), lo, ldx(xb)), hi, ldx(xb.add(16)));
                        let ls = (((*q.add(4 + (ib >> 1)) >> (4 * (ib & 1))) & 0xF) as i32) | ((((sh >> (2 * ib)) & 3) << 4) as i32);
                        acc = fma(acc, p, d * (ls - 32) as f32 * *x.d.add(sb * 8 + ib));
                    }
                }
                vaddvq_f32(acc)
            }

            /// Q3_K: unit u = 4n + j is the 32 bytes `qs[32 n ..]` shifted by 2j, minus 4 where hmask bit u is clear.
            #[target_feature(enable = $feat)]
            unsafe fn q3_k(blk: *const u8, _s: *const u8, nsb: usize, x: &X) -> f32 {
                let (m3, one, c4) = (vdupq_n_u8(3), vdupq_n_u8(1), vdupq_n_u8(4));
                let mut acc = vdupq_n_f32(0.0);
                for sb in 0..nsb {
                    let q = blk.add(sb * 110);
                    let d = h16(q.add(108));
                    let sc = q3k_scales(sl(q, 110));
                    let (h0, h1) = (ld(q), ld(q.add(16)));
                    for u in 0..8usize {
                        let (n, j, b) = (u >> 2, u & 3, sb * 8 + u);
                        let qs = q.add(32 + 32 * n);
                        let cnt = vdupq_n_s8(-2 * j as i8);
                        let hcnt = vdupq_n_s8(-(u as i8));
                        let c0 = vandq_u8(vshlq_u8(ld(qs), cnt), m3);
                        let c1 = vandq_u8(vshlq_u8(ld(qs.add(16)), cnt), m3);
                        let b0 = vshlq_n_u8(vandq_u8(vshlq_u8(h0, hcnt), one), 2);
                        let b1 = vshlq_n_u8(vandq_u8(vshlq_u8(h1, hcnt), one), 2);
                        let w0 = s8(vaddq_u8(vsubq_u8(c0, c4), b0));
                        let w1 = s8(vaddq_u8(vsubq_u8(c1, c4), b1));
                        let xb = x.q.add(b * QK);
                        let p0 = dot16(zero(), w0, ldx(xb));
                        let p1 = dot16(zero(), w1, ldx(xb.add(16)));
                        let xd = *x.d.add(b);
                        acc = fma(acc, p0, d * sc[2 * u] as f32 * xd);
                        acc = fma(acc, p1, d * sc[2 * u + 1] as f32 * xd);
                    }
                }
                vaddvq_f32(acc)
            }

            pub fn rows(t: QType) -> Option<RowsFn> {
                Some(match t {
                    QType::Q4_0 => rows_q4_0 as RowsFn,
                    QType::Q8_0 => rows_q8_0 as RowsFn,
                    QType::Q4_0G => rows_q4_0g as RowsFn,
                    QType::Q8_0G => rows_q8_0g as RowsFn,
                    QType::Q4_1 => rows_q4_1 as RowsFn,
                    QType::Q5_1 => rows_q5_1 as RowsFn,
                    QType::Q4_K => rows_q4_k as RowsFn,
                    QType::Q5_K => rows_q5_k as RowsFn,
                    QType::Q6_K => rows_q6_k as RowsFn,
                    _ => return None,
                })
            }

            pub fn kernel(t: QType) -> Option<DotFn> {
                Some(match t {
                    QType::Q4_0 => q4_0,
                    QType::Q8_0 => q8_0,
                    QType::Q4_0G => q4_0g,
                    QType::Q8_0G => q8_0g,
                    QType::Q4_K => q4_k,
                    QType::Q5_K => q5_k,
                    QType::Q6_K => q6_k,
                    QType::Q4_1 => q4_1,
                    QType::Q5_0 => q5_0,
                    QType::Q5_1 => q5_1,
                    QType::IQ4_NL => iq4_nl,
                    QType::MXFP4 => mxfp4,
                    QType::IQ4_XS => iq4_xs,
                    QType::Q3_K => q3_k,
                    _ => return None,
                })
            }
        }
    };
}

level_mod!(neon, "neon", dot16_neon);
level_mod!(dotprod, "neon,dotprod", dot16_dotprod);
