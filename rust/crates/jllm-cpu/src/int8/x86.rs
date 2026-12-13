//! x86-64 dot products on 256-bit registers: `jllm_cpu_x86.inc`, extended with AVX2 / VNNI kernels for the seven types
//! the C library only had on ARM (Q4_1, Q5_0, Q5_1, IQ4_NL, MXFP4, IQ4_XS, Q3_K) and for Q2_K.
//!
//! One body, three levels: the macro `level_mod!` instantiates every kernel once per level with that level's
//! `#[target_feature]` set and its dot-product primitive `dp`:
//!
//! * `avx2`: `vpmaddubsw` + `vpmaddwd`,
//! * `avxvnni`: the VEX `vpdpbusd`,
//! * `avx512vnni`: the EVEX `vpdpbusd` on ymm registers.
//!
//! `dp(acc, u, s)` adds the sums of four adjacent products `u_i * s_i` (u unsigned bytes, s signed bytes) to each of the
//! 8 int32 lanes. Signed x signed products go through it as `|a| * (b with a's sign)` (`vpsignb`), exact for a = -128
//! too. All products here stay within the exact range of the AVX2 form (`vpmaddubsw` saturates int16 pair sums: at most
//! 2 * 128 * 127 = 32512 here).
//!
//! Every function is `unsafe`: the caller (`super::dot_rows`) guarantees that the CPU has the level's features and that
//! the blocks, scales and activation blocks being read exist. All loads are unaligned and stay inside the block.

#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
#![allow(unsafe_op_in_unsafe_fn)]

use super::common::*;
use std::arch::x86_64::*;
use std::slice::from_raw_parts as sl;

#[target_feature(enable = "avx2")]
#[inline]
unsafe fn dp_avx2(acc: __m256i, u: __m256i, s: __m256i) -> __m256i {
    _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1)))
}

#[target_feature(enable = "avx2,avxvnni")]
#[inline]
unsafe fn dp_avxvnni(acc: __m256i, u: __m256i, s: __m256i) -> __m256i {
    _mm256_dpbusd_avx_epi32(acc, u, s)
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vl,avx512vnni")]
#[inline]
unsafe fn dp_avx512(acc: __m256i, u: __m256i, s: __m256i) -> __m256i {
    _mm256_dpbusd_epi32(acc, u, s)
}

macro_rules! level_mod {
    ($m:ident, $feat:literal, $dp:path) => {
        pub mod $m {
            use super::*;
            use jllm_formats::QType;

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn dp(acc: __m256i, u: __m256i, s: __m256i) -> __m256i {
                $dp(acc, u, s)
            }

            /// signed a x signed b, four products per int32 lane
            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn dp_ss(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
                dp(acc, _mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a))
            }

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn hsum(v: __m256) -> f32 {
                let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                let s = _mm_add_ss(s, _mm_movehdup_ps(s));
                _mm_cvtss_f32(s)
            }

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn h16(p: *const u8) -> f32 {
                let h = u16::from_le_bytes([*p, *p.add(1)]);
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32)))
            }

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn f32at(p: *const u8) -> f32 {
                f32::from_le_bytes([*p, *p.add(1), *p.add(2), *p.add(3)])
            }

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn ld(p: *const u8) -> __m256i {
                _mm256_loadu_si256(p as *const __m256i)
            }

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn ldx(p: *const i8) -> __m256i {
                _mm256_loadu_si256(p as *const __m256i)
            }

            /// acc += float(p) * s
            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn fma(acc: __m256, p: __m256i, s: f32) -> __m256 {
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(s), acc)
            }

            /// 16 packed bytes -> 32 nibbles in natural order (low nibbles in the lower 128 bits, high in the upper).
            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn nib(p: *const u8) -> __m256i {
                let m4 = _mm_set1_epi8(0x0F);
                let r = _mm_loadu_si128(p as *const __m128i);
                _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(r, 4), m4), _mm_and_si128(r, m4))
            }

            /// Byte j is 0x10 where bit j of `qh` is set (the fifth bit of a Q5_* weight, already at bit 4).
            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn qh16(qh: u32) -> __m256i {
                let v = _mm256_set1_epi32(qh as i32);
                let sel = _mm256_shuffle_epi8(
                    v,
                    _mm256_setr_epi8(
                        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
                    ),
                );
                let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
                _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(sel, bit), bit), _mm256_set1_epi8(0x10))
            }

            #[target_feature(enable = $feat)]
            #[inline]
            unsafe fn lane0(v: i32) -> __m256i {
                _mm256_set_epi32(0, 0, 0, 0, 0, 0, 0, v)
            }

            // ---------------------------------------------------------------------------------- Q4_0 / Q8_0

            /// Q4_0 (engine layout: `sc` the f32 scales) and Q4_0G (f16 scale at the block start). The nibbles enter
            /// `dp` unsigned (0..15) and the -8 offset is folded into the start value of the accumulator: -8 * (the
            /// block's activation sum) in lane 0, exact.
            #[target_feature(enable = $feat)]
            unsafe fn q4_0_core(blk0: *const u8, stride: usize, qoff: usize, sc: *const u8, nb: usize, x: &X) -> f32 {
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut b = 0;
                while b < nb {
                    let k = blk0.add(b * stride);
                    let p = dp(lane0(-8 * *x.s.add(b)), nib(k.add(qoff)), ldx(x.q.add(b * QK)));
                    let w = if sc.is_null() { h16(k) } else { f32at(sc.add(4 * b)) };
                    let s = w * *x.d.add(b);
                    if b & 1 == 0 {
                        acc0 = fma(acc0, p, s);
                    } else {
                        acc1 = fma(acc1, p, s);
                    }
                    b += 1;
                }
                hsum(_mm256_add_ps(acc0, acc1))
            }

            /// Q8_0 / Q8_0G: 32 signed weights per block against 32 signed activations.
            #[target_feature(enable = $feat)]
            unsafe fn q8_0_core(blk0: *const u8, stride: usize, qoff: usize, sc: *const u8, nb: usize, x: &X) -> f32 {
                let z = _mm256_setzero_si256();
                let mut acc0 = _mm256_setzero_ps();
                let mut acc1 = _mm256_setzero_ps();
                let mut b = 0;
                while b < nb {
                    let k = blk0.add(b * stride);
                    let p = dp_ss(z, ld(k.add(qoff)), ldx(x.q.add(b * QK)));
                    let w = if sc.is_null() { h16(k) } else { f32at(sc.add(4 * b)) };
                    let s = w * *x.d.add(b);
                    if b & 1 == 0 {
                        acc0 = fma(acc0, p, s);
                    } else {
                        acc1 = fma(acc1, p, s);
                    }
                    b += 1;
                }
                hsum(_mm256_add_ps(acc0, acc1))
            }

            #[target_feature(enable = $feat)]
            unsafe fn q4_0(blk: *const u8, sc: *const u8, nb: usize, x: &X) -> f32 {
                q4_0_core(blk, 16, 0, sc, nb, x)
            }
            #[target_feature(enable = $feat)]
            unsafe fn q8_0(blk: *const u8, sc: *const u8, nb: usize, x: &X) -> f32 {
                q8_0_core(blk, 32, 0, sc, nb, x)
            }
            #[target_feature(enable = $feat)]
            unsafe fn q4_0g(blk: *const u8, _sc: *const u8, nb: usize, x: &X) -> f32 {
                q4_0_core(blk, 18, 2, std::ptr::null(), nb, x)
            }
            #[target_feature(enable = $feat)]
            unsafe fn q8_0g(blk: *const u8, _sc: *const u8, nb: usize, x: &X) -> f32 {
                q8_0_core(blk, 34, 2, std::ptr::null(), nb, x)
            }

            // ---------------------------------------------------------------------------------- K-quants

            /// Q4_K: per super-block a scalar prologue (`k4_prologue`: the 8 combined sub-block scales and the min
            /// term), then 4 groups of 32 bytes; the low nibbles are sub-block 2g, the high nibbles 2g + 1.
            #[target_feature(enable = $feat)]
            unsafe fn q4_k(blk: *const u8, _sc: *const u8, nsb: usize, x: &X) -> f32 {
                let m4 = _mm256_set1_epi8(0x0F);
                let z = _mm256_setzero_si256();
                let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                let (mut minus, mut ws) = (0f32, [0f32; 8]);
                for sb in 0..nsb {
                    let q = blk.add(sb * 144);
                    let b0 = sb * 8;
                    minus = k4_prologue(sl(q, 144), sl(x.d.add(b0), 8), sl(x.s.add(b0), 8), &mut ws, minus);
                    let xb = x.q.add(b0 * QK);
                    for g in 0..4 {
                        let raw = ld(q.add(16 + 32 * g));
                        let lo = _mm256_and_si256(raw, m4);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4);
                        acc0 = fma(acc0, dp(z, lo, ldx(xb.add(64 * g))), ws[2 * g]);
                        acc1 = fma(acc1, dp(z, hi, ldx(xb.add(64 * g + 32))), ws[2 * g + 1]);
                    }
                }
                hsum(_mm256_add_ps(acc0, acc1)) - minus
            }

            /// Q5_K: Q4_K plus a fifth bit per weight, bit 2g (low) / 2g + 1 (high) of `qh[l]`, moved to bit 4.
            #[target_feature(enable = $feat)]
            unsafe fn q5_k(blk: *const u8, _sc: *const u8, nsb: usize, x: &X) -> f32 {
                let m4 = _mm256_set1_epi8(0x0F);
                let one = _mm256_set1_epi8(1);
                let z = _mm256_setzero_si256();
                let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                let (mut minus, mut ws) = (0f32, [0f32; 8]);
                for sb in 0..nsb {
                    let q = blk.add(sb * 176);
                    let b0 = sb * 8;
                    minus = k4_prologue(sl(q, 176), sl(x.d.add(b0), 8), sl(x.s.add(b0), 8), &mut ws, minus);
                    let xb = x.q.add(b0 * QK);
                    // 16-bit shifts move bits across the two bytes of a lane, but only into bits the mask with 1 drops
                    let mut hb = ld(q.add(16));
                    for g in 0..4 {
                        let raw = ld(q.add(48 + 32 * g));
                        let lo = _mm256_or_si256(
                            _mm256_and_si256(raw, m4),
                            _mm256_slli_epi16(_mm256_and_si256(hb, one), 4),
                        );
                        let hi = _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4),
                            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hb, 1), one), 4),
                        );
                        hb = _mm256_srli_epi16(hb, 2);
                        acc0 = fma(acc0, dp(z, lo, ldx(xb.add(64 * g))), ws[2 * g]);
                        acc1 = fma(acc1, dp(z, hi, ldx(xb.add(64 * g + 32))), ws[2 * g + 1]);
                    }
                }
                hsum(_mm256_add_ps(acc0, acc1)) - minus
            }

            /// Q6_K: per 128-weight half, group g (32 weights, activation block 4 * half + g) is the low (g < 2) or
            /// high nibbles of `ql[32 (g & 1) ..]` with bits 2g, 2g + 1 of `qh` on top, minus 32: signed codes -32..31.
            /// Each 16-weight half of a group has its own scale (int32 lanes 0..3 and 4..7).
            #[target_feature(enable = $feat)]
            unsafe fn q6_k(blk: *const u8, _sc: *const u8, nsb: usize, x: &X) -> f32 {
                let m4 = _mm256_set1_epi8(0x0F);
                let m3 = _mm256_set1_epi8(3);
                let c32 = _mm256_set1_epi8(32);
                let z = _mm256_setzero_si256();
                let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                let mut ws = [0f32; 16];
                for sb in 0..nsb {
                    let q = blk.add(sb * 210);
                    let b0 = sb * 8;
                    q6k_prologue(sl(q, 210), sl(x.d.add(b0), 8), &mut ws);
                    for half in 0..2 {
                        let ql = q.add(64 * half);
                        let l0 = ld(ql);
                        let l1 = ld(ql.add(32));
                        let hb = ld(q.add(128 + 32 * half));
                        let xb = x.q.add((b0 + 4 * half) * QK);
                        let wh = &ws[8 * half..8 * half + 8];
                        let code = |l: __m256i, hshift: __m256i, hi: bool| {
                            let low = if hi { _mm256_and_si256(_mm256_srli_epi16(l, 4), m4) } else { _mm256_and_si256(l, m4) };
                            _mm256_sub_epi8(
                                _mm256_or_si256(low, _mm256_slli_epi16(_mm256_and_si256(hshift, m3), 4)),
                                c32,
                            )
                        };
                        let w0 = code(l0, hb, false);
                        let w1 = code(l1, _mm256_srli_epi16(hb, 2), false);
                        let w2 = code(l0, _mm256_srli_epi16(hb, 4), true);
                        let w3 = code(l1, _mm256_srli_epi16(hb, 6), true);
                        let p0 = dp_ss(z, w0, ldx(xb));
                        let p1 = dp_ss(z, w1, ldx(xb.add(32)));
                        let p2 = dp_ss(z, w2, ldx(xb.add(64)));
                        let p3 = dp_ss(z, w3, ldx(xb.add(96)));
                        let sv = |a: f32, b: f32| _mm256_set_m128(_mm_set1_ps(b), _mm_set1_ps(a));
                        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), sv(wh[0], wh[1]), acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), sv(wh[2], wh[3]), acc1);
                        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p2), sv(wh[4], wh[5]), acc0);
                        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p3), sv(wh[6], wh[7]), acc1);
                    }
                }
                hsum(_mm256_add_ps(acc0, acc1))
            }

            // ---------------------------------------------------------------------------------- the other ggml types

            /// Q4_1 / Q5_1: `w = d q + m`; the m term uses the activation block sums. Q5_1's fifth bit comes from `qh16`.
            #[target_feature(enable = $feat)]
            unsafe fn q41_core(q: *const u8, nb: usize, x: &X, q5: bool) -> f32 {
                let z = _mm256_setzero_si256();
                let mut acc = _mm256_setzero_ps();
                let mut minus = 0f32;
                let bytes = if q5 { 24 } else { 20 };
                for b in 0..nb {
                    let k = q.add(b * bytes);
                    let mut w = nib(k.add(if q5 { 8 } else { 4 }));
                    if q5 {
                        let qh = u32::from_le_bytes([*k.add(4), *k.add(5), *k.add(6), *k.add(7)]);
                        w = _mm256_or_si256(w, qh16(qh));
                    }
                    let xd = *x.d.add(b);
                    acc = fma(acc, dp(z, w, ldx(x.q.add(b * QK))), h16(k) * xd);
                    minus += h16(k.add(2)) * xd * *x.s.add(b) as f32;
                }
                hsum(acc) + minus
            }
            #[target_feature(enable = $feat)]
            unsafe fn q4_1(blk: *const u8, _sc: *const u8, nb: usize, x: &X) -> f32 {
                q41_core(blk, nb, x, false)
            }
            #[target_feature(enable = $feat)]
            unsafe fn q5_1(blk: *const u8, _sc: *const u8, nb: usize, x: &X) -> f32 {
                q41_core(blk, nb, x, true)
            }

            /// Q5_0: `w = (q5 - 16) d`; the -16 offset is folded into the accumulator start like Q4_0's -8.
            #[target_feature(enable = $feat)]
            unsafe fn q5_0(blk: *const u8, _sc: *const u8, nb: usize, x: &X) -> f32 {
                let mut acc = _mm256_setzero_ps();
                for b in 0..nb {
                    let k = blk.add(b * 22);
                    let qh = u32::from_le_bytes([*k.add(2), *k.add(3), *k.add(4), *k.add(5)]);
                    let w = _mm256_or_si256(nib(k.add(6)), qh16(qh));
                    let p = dp(lane0(-16 * *x.s.add(b)), w, ldx(x.q.add(b * QK)));
                    acc = fma(acc, p, h16(k) * *x.d.add(b));
                }
                hsum(acc)
            }

            /// IQ4_NL (f16 scale, nibbles at byte 2) / MXFP4 (e8m0 byte, nibbles at byte 1): the 16-entry table is
            /// applied to the nibbles with `vpshufb`; the values are signed.
            #[target_feature(enable = $feat)]
            unsafe fn tab_core(q: *const u8, nb: usize, x: &X, fp4: bool) -> f32 {
                let t = if fp4 { &KV_MXFP4 } else { &KV_IQ4NL };
                let tab = _mm256_broadcastsi128_si256(_mm_loadu_si128(t.as_ptr() as *const __m128i));
                let z = _mm256_setzero_si256();
                let mut acc = _mm256_setzero_ps();
                let bytes = if fp4 { 17 } else { 18 };
                for b in 0..nb {
                    let k = q.add(b * bytes);
                    let v = _mm256_shuffle_epi8(tab, nib(k.add(if fp4 { 1 } else { 2 })));
                    let d = if fp4 { e8m0_half(*k as u32) } else { h16(k) };
                    acc = fma(acc, dp_ss(z, v, ldx(x.q.add(b * QK))), d * *x.d.add(b));
                }
                hsum(acc)
            }
            #[target_feature(enable = $feat)]
            unsafe fn iq4_nl(blk: *const u8, _sc: *const u8, nb: usize, x: &X) -> f32 {
                tab_core(blk, nb, x, false)
            }
            #[target_feature(enable = $feat)]
            unsafe fn mxfp4(blk: *const u8, _sc: *const u8, nb: usize, x: &X) -> f32 {
                tab_core(blk, nb, x, true)
            }

            /// IQ4_XS: eight IQ4_NL-style sub-blocks per super-block with their own 6-bit scales.
            #[target_feature(enable = $feat)]
            unsafe fn iq4_xs(blk: *const u8, _sc: *const u8, nsb: usize, x: &X) -> f32 {
                let tab = _mm256_broadcastsi128_si256(_mm_loadu_si128(KV_IQ4NL.as_ptr() as *const __m128i));
                let z = _mm256_setzero_si256();
                let mut acc = _mm256_setzero_ps();
                for sb in 0..nsb {
                    let q = blk.add(sb * 136);
                    let d = h16(q);
                    let sh = *q.add(2) as u32 | ((*q.add(3) as u32) << 8);
                    for ib in 0..8 {
                        let v = _mm256_shuffle_epi8(tab, nib(q.add(8 + 16 * ib)));
                        let p = dp_ss(z, v, ldx(x.q.add((sb * 8 + ib) * QK)));
                        let ls = (((*q.add(4 + (ib >> 1)) >> (4 * (ib & 1))) & 0xF) as i32) | ((((sh >> (2 * ib)) & 3) << 4) as i32);
                        acc = fma(acc, p, d * (ls - 32) as f32 * *x.d.add(sb * 8 + ib));
                    }
                }
                hsum(acc)
            }

            /// Q3_K: unit u = 4n + j is the 32 bytes `qs[32 n ..]` shifted by 2j, minus 4 where `hmask` bit u is clear;
            /// signed codes -4..3, the two 16-weight runs of a unit have their own scale (lanes 0..3 / 4..7).
            #[target_feature(enable = $feat)]
            unsafe fn q3_k(blk: *const u8, _sc: *const u8, nsb: usize, x: &X) -> f32 {
                let m3 = _mm256_set1_epi8(3);
                let one = _mm256_set1_epi8(1);
                let c4 = _mm256_set1_epi8(4);
                let z = _mm256_setzero_si256();
                let mut acc = _mm256_setzero_ps();
                for sb in 0..nsb {
                    let q = blk.add(sb * 110);
                    let d = h16(q.add(108));
                    let sc = q3k_scales(sl(q, 110));
                    let hm = ld(q);
                    for u in 0..8usize {
                        let (n, j) = (u >> 2, u & 3);
                        let b = sb * 8 + u;
                        let raw = ld(q.add(32 + 32 * n));
                        let c = _mm256_and_si256(_mm256_srl_epi16(raw, _mm_cvtsi32_si128(2 * j as i32)), m3);
                        let h = _mm256_and_si256(_mm256_srl_epi16(hm, _mm_cvtsi32_si128(u as i32)), one);
                        let w = _mm256_add_epi8(_mm256_sub_epi8(c, c4), _mm256_slli_epi16(h, 2));
                        let p = dp_ss(z, w, ldx(x.q.add(b * QK)));
                        let xd = *x.d.add(b);
                        let s0 = d * sc[2 * u] as f32 * xd;
                        let s1 = d * sc[2 * u + 1] as f32 * xd;
                        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set_m128(_mm_set1_ps(s1), _mm_set1_ps(s0)), acc);
                    }
                }
                hsum(acc)
            }

            /// Q2_K: codes 0..3 are unsigned, so `dp` multiplies them directly; the per-16 activation sums for the min
            /// term come from `dp` with a vector of ones.
            #[target_feature(enable = $feat)]
            unsafe fn q2_k(blk: *const u8, _sc: *const u8, nsb: usize, x: &X) -> f32 {
                let m3 = _mm256_set1_epi8(3);
                let ones = _mm256_set1_epi8(1);
                let z = _mm256_setzero_si256();
                let (mut acc, mut macc) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                for sb in 0..nsb {
                    let q = blk.add(sb * 84);
                    let d = h16(q.add(80));
                    let dmin = h16(q.add(82));
                    for h in 0..2usize {
                        let raw = ld(q.add(16 + 32 * h));
                        for k in 0..4usize {
                            let b = sb * 8 + h * 4 + k;
                            let codes = _mm256_and_si256(_mm256_srl_epi16(raw, _mm_cvtsi32_si128(2 * k as i32)), m3);
                            let xv = ldx(x.q.add(b * QK));
                            let p = dp(z, codes, xv);
                            let sums = dp(z, ones, xv);
                            let (s0, s1) = (*q.add(8 * h + 2 * k) as u32, *q.add(8 * h + 2 * k + 1) as u32);
                            let xd = *x.d.add(b);
                            let two = |a: f32, b: f32| _mm256_set_m128(_mm_set1_ps(b), _mm_set1_ps(a));
                            let fs = two(d * (s0 & 15) as f32 * xd, d * (s1 & 15) as f32 * xd);
                            let fm = two(dmin * (s0 >> 4) as f32 * xd, dmin * (s1 >> 4) as f32 * xd);
                            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), fs, acc);
                            macc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums), fm, macc);
                        }
                    }
                }
                hsum(acc) - hsum(macc)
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
                    QType::Q2_K => q2_k,
                    _ => return None,
                })
            }
        }
    };
}

level_mod!(avx2, "avx2,fma,f16c", dp_avx2);
level_mod!(avxvnni, "avx2,fma,f16c,avxvnni", dp_avxvnni);
level_mod!(avx512vnni, "avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512vnni", dp_avx512);
