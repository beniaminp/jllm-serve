//! The scalar level: portable Rust ports of the `dot_*_scalar` functions of `jllm_cpu.c`, plus a Q2_K kernel.
//!
//! These are the references of every SIMD level. Every sub-block's integer dot product is computed exactly, then
//! multiplied by the combined scale (weight scale * activation scale, rounded to f32 as the Java code does) and
//! summed in float, in block order.
//!
//! All functions are `unsafe fn` only because they share the [`DotFn`](super::common::DotFn) pointer type with the SIMD
//! kernels: they read `nb` blocks at `blk` (and `nb` scales at `sc` when it is not null) and the activation blocks
//! behind `x`, which [`super::dot_rows`] checks before it calls them.

use super::common::*;
use std::slice::from_raw_parts as sl;

/// Builds the activation slices of `nb32` 32-blocks.
#[inline(always)]
unsafe fn xs<'a>(x: &X, nb32: usize) -> (&'a [i8], &'a [f32], &'a [i32]) {
    // SAFETY: the driver checked that the activation has `nb32` blocks behind each pointer
    unsafe { (sl(x.q, nb32 * QK), sl(x.d, nb32), sl(x.s, nb32)) }
}

/// Q4_0 (engine layout: `sc` the f32 scales, block 16 bytes at `stride` 16) and Q4_0G (ggml: f16 scale at the start of an
/// 18-byte block, nibbles at byte 2).
#[inline(always)]
pub unsafe fn q4_0_core(blk0: *const u8, stride: usize, qoff: usize, sc: *const u8, nb: usize, x: &X) -> f32 {
    let (xq, xd, _) = unsafe { xs(x, nb) };
    let mut sum = 0f32;
    for b in 0..nb {
        // SAFETY: nb blocks of `stride` bytes at blk0
        let blk = unsafe { sl(blk0.add(b * stride), stride) };
        let qs = &blk[qoff..qoff + 16];
        let xb = &xq[b * QK..b * QK + QK];
        let mut isum = 0i32;
        for j in 0..16 {
            isum += ((qs[j] & 0xF) as i32 - 8) * xb[j] as i32 + ((qs[j] >> 4) as i32 - 8) * xb[j + 16] as i32;
        }
        let w = if sc.is_null() { f16(blk) } else { ld_f32(unsafe { sl(sc.add(4 * b), 4) }) };
        sum += isum as f32 * (w * xd[b]);
    }
    sum
}

/// Q8_0 (engine layout) and Q8_0G (f16 scale, 32 bytes at byte 2 of a 34-byte block).
#[inline(always)]
pub unsafe fn q8_0_core(blk0: *const u8, stride: usize, qoff: usize, sc: *const u8, nb: usize, x: &X) -> f32 {
    let (xq, xd, _) = unsafe { xs(x, nb) };
    let mut sum = 0f32;
    for b in 0..nb {
        let blk = unsafe { sl(blk0.add(b * stride), stride) };
        let qs = &blk[qoff..qoff + 32];
        let xb = &xq[b * QK..b * QK + QK];
        let mut isum = 0i32;
        for j in 0..QK {
            isum += (qs[j] as i8) as i32 * xb[j] as i32;
        }
        let w = if sc.is_null() { f16(blk) } else { ld_f32(unsafe { sl(sc.add(4 * b), 4) }) };
        sum += isum as f32 * (w * xd[b]);
    }
    sum
}

pub unsafe fn q4_0(blk: *const u8, sc: *const u8, nb: usize, x: &X) -> f32 {
    unsafe { q4_0_core(blk, 16, 0, sc, nb, x) }
}
pub unsafe fn q8_0(blk: *const u8, sc: *const u8, nb: usize, x: &X) -> f32 {
    unsafe { q8_0_core(blk, 32, 0, sc, nb, x) }
}
pub unsafe fn q4_0g(blk: *const u8, _sc: *const u8, nb: usize, x: &X) -> f32 {
    unsafe { q4_0_core(blk, 18, 2, std::ptr::null(), nb, x) }
}
pub unsafe fn q8_0g(blk: *const u8, _sc: *const u8, nb: usize, x: &X) -> f32 {
    unsafe { q8_0_core(blk, 34, 2, std::ptr::null(), nb, x) }
}

/// Q4_K: 144-byte super-blocks; nibbles at byte 16, low nibbles of group g are sub-block 2g, high ones 2g + 1.
pub unsafe fn q4_k(blk: *const u8, _sc: *const u8, nsb: usize, x: &X) -> f32 {
    let (xq, xd, xsum) = unsafe { xs(x, nsb * 8) };
    let mut sum = 0f32;
    let mut minus = 0f32;
    let mut ws = [0f32; 8];
    for sb in 0..nsb {
        let q = unsafe { sl(blk.add(sb * 144), 144) };
        let b0 = sb * 8;
        minus = k4_prologue(q, &xd[b0..], &xsum[b0..], &mut ws, minus);
        let qs = &q[16..];
        for g in 0..4 {
            let xa = &xq[(b0 + 2 * g) * QK..];
            let (mut lo, mut hi) = (0i32, 0i32);
            for l in 0..32 {
                lo += (qs[32 * g + l] & 0xF) as i32 * xa[l] as i32;
                hi += (qs[32 * g + l] >> 4) as i32 * xa[l + QK] as i32;
            }
            sum += lo as f32 * ws[2 * g];
            sum += hi as f32 * ws[2 * g + 1];
        }
    }
    sum - minus
}

/// Q5_K: Q4_K plus a fifth bit per weight, bit 2g (low sub-block) / 2g + 1 (high) of `qh[l]` (bytes 16..48).
pub unsafe fn q5_k(blk: *const u8, _sc: *const u8, nsb: usize, x: &X) -> f32 {
    let (xq, xd, xsum) = unsafe { xs(x, nsb * 8) };
    let mut sum = 0f32;
    let mut minus = 0f32;
    let mut ws = [0f32; 8];
    for sb in 0..nsb {
        let q = unsafe { sl(blk.add(sb * 176), 176) };
        let b0 = sb * 8;
        minus = k4_prologue(q, &xd[b0..], &xsum[b0..], &mut ws, minus);
        let qh = &q[16..48];
        let qs = &q[48..];
        for g in 0..4 {
            let xa = &xq[(b0 + 2 * g) * QK..];
            let (mut lo, mut hi) = (0i32, 0i32);
            for l in 0..32 {
                let a = (qs[32 * g + l] & 0xF) as i32 | ((((qh[l] >> (2 * g)) & 1) as i32) << 4);
                let b = (qs[32 * g + l] >> 4) as i32 | ((((qh[l] >> (2 * g + 1)) & 1) as i32) << 4);
                lo += a * xa[l] as i32;
                hi += b * xa[l + QK] as i32;
            }
            sum += lo as f32 * ws[2 * g];
            sum += hi as f32 * ws[2 * g + 1];
        }
    }
    sum - minus
}

/// Q6_K: 210-byte super-blocks, 16 sub-blocks of 16 weights with int8 scales.
pub unsafe fn q6_k(blk: *const u8, _sc: *const u8, nsb: usize, x: &X) -> f32 {
    let (xq, xd, _) = unsafe { xs(x, nsb * 8) };
    let mut sum = 0f32;
    let mut ws = [0f32; 16];
    for sb in 0..nsb {
        let q = unsafe { sl(blk.add(sb * 210), 210) };
        let blk0 = sb * 8;
        q6k_prologue(q, &xd[blk0..], &mut ws);
        for half in 0..2 {
            let ql = &q[64 * half..];
            let qh = &q[128 + 32 * half..];
            for g in 0..4 {
                let xa = &xq[(blk0 + 4 * half + g) * QK..];
                for hh in 0..2 {
                    let mut isum = 0i32;
                    for l in 16 * hh..16 * hh + 16 {
                        let nib = ((ql[32 * (g & 1) + l] >> (4 * (g >> 1))) & 0xF) as i32;
                        let v = (nib | ((((qh[l] >> (2 * g)) & 3) as i32) << 4)) - 32;
                        isum += v * xa[l] as i32;
                    }
                    sum += isum as f32 * ws[8 * half + 2 * g + hh];
                }
            }
        }
    }
    sum
}

/// Q4_1 / Q5_1: `w = d q + m`, so a block's product is `d xd (sum q x) + m xd (sum x)`, the latter from the block sums.
#[inline(always)]
unsafe fn q41_core(q: *const u8, nb: usize, x: &X, q5: bool) -> f32 {
    let (xq, xd, xsum) = unsafe { xs(x, nb) };
    let bytes = if q5 { 24 } else { 20 };
    let mut sum = 0f32;
    let mut minus = 0f32;
    for b in 0..nb {
        let k = unsafe { sl(q.add(b * bytes), bytes) };
        let qs = &k[if q5 { 8 } else { 4 }..];
        let qh = if q5 { ld_u32(&k[4..]) } else { 0 };
        let xb = &xq[b * QK..];
        let mut isum = 0i32;
        for j in 0..16 {
            let lo = (qs[j] & 0xF) as i32 | if q5 { (((qh >> j) & 1) << 4) as i32 } else { 0 };
            let hi = (qs[j] >> 4) as i32 | if q5 { (((qh >> (j + 16)) & 1) << 4) as i32 } else { 0 };
            isum += lo * xb[j] as i32 + hi * xb[j + 16] as i32;
        }
        let f = f16(k) * xd[b];
        sum += isum as f32 * f;
        minus += f16(&k[2..]) * xd[b] * xsum[b] as f32;
    }
    sum + minus
}
pub unsafe fn q4_1(blk: *const u8, _sc: *const u8, nb: usize, x: &X) -> f32 {
    unsafe { q41_core(blk, nb, x, false) }
}
pub unsafe fn q5_1(blk: *const u8, _sc: *const u8, nb: usize, x: &X) -> f32 {
    unsafe { q41_core(blk, nb, x, true) }
}

/// Q5_0: `w = (q5 - 16) d`.
pub unsafe fn q5_0(blk: *const u8, _sc: *const u8, nb: usize, x: &X) -> f32 {
    let (xq, xd, _) = unsafe { xs(x, nb) };
    let mut sum = 0f32;
    for b in 0..nb {
        let k = unsafe { sl(blk.add(b * 22), 22) };
        let qs = &k[6..];
        let qh = ld_u32(&k[2..]);
        let xb = &xq[b * QK..];
        let mut isum = 0i32;
        for j in 0..16 {
            let lo = ((qs[j] & 0xF) as i32 | ((((qh >> j) & 1) << 4) as i32)) - 16;
            let hi = ((qs[j] >> 4) as i32 | ((((qh >> (j + 16)) & 1) << 4) as i32)) - 16;
            isum += lo * xb[j] as i32 + hi * xb[j + 16] as i32;
        }
        sum += isum as f32 * (f16(k) * xd[b]);
    }
    sum
}

/// IQ4_NL (f16 scale, nibbles at byte 2) and MXFP4 (e8m0 byte, nibbles at byte 1): `w = d table[nibble]`.
#[inline(always)]
unsafe fn tab_core(q: *const u8, nb: usize, x: &X, fp4: bool) -> f32 {
    let (xq, xd, _) = unsafe { xs(x, nb) };
    let tab: &[i8; 16] = if fp4 { &KV_MXFP4 } else { &KV_IQ4NL };
    let bytes = if fp4 { 17 } else { 18 };
    let mut sum = 0f32;
    for b in 0..nb {
        let k = unsafe { sl(q.add(b * bytes), bytes) };
        let qs = &k[if fp4 { 1 } else { 2 }..];
        let xb = &xq[b * QK..];
        let mut isum = 0i32;
        for j in 0..16 {
            isum += tab[(qs[j] & 0xF) as usize] as i32 * xb[j] as i32 + tab[(qs[j] >> 4) as usize] as i32 * xb[j + 16] as i32;
        }
        let d = if fp4 { e8m0_half(k[0] as u32) } else { f16(k) };
        sum += isum as f32 * (d * xd[b]);
    }
    sum
}
pub unsafe fn iq4_nl(blk: *const u8, _sc: *const u8, nb: usize, x: &X) -> f32 {
    unsafe { tab_core(blk, nb, x, false) }
}
pub unsafe fn mxfp4(blk: *const u8, _sc: *const u8, nb: usize, x: &X) -> f32 {
    unsafe { tab_core(blk, nb, x, true) }
}

/// Q3_K: `w = d (sc - 32) (((qs[32 n + l] >> 2j) & 3) - 4 + 4 hmask[l] bit u)`, unit `u = 4 n + j`, two 16-weight runs
/// with their own scale.
pub unsafe fn q3_k(blk: *const u8, _sc: *const u8, nsb: usize, x: &X) -> f32 {
    let (xq, xd, _) = unsafe { xs(x, nsb * 8) };
    let mut sum = 0f32;
    for sb in 0..nsb {
        let q = unsafe { sl(blk.add(sb * 110), 110) };
        let d = f16(&q[108..]);
        let sc = q3k_scales(q);
        for u in 0..8 {
            let (n, j, b) = (u >> 2, u & 3, sb * 8 + u);
            let qs = &q[32 + 32 * n..];
            let xb = &xq[b * QK..];
            let (mut i0, mut i1) = (0i32, 0i32);
            for l in 0..16 {
                i0 += ((((qs[l] >> (2 * j)) & 3) as i32) - 4 + 4 * ((q[l] >> u) & 1) as i32) * xb[l] as i32;
                i1 += ((((qs[16 + l] >> (2 * j)) & 3) as i32) - 4 + 4 * ((q[16 + l] >> u) & 1) as i32) * xb[16 + l] as i32;
            }
            sum += i0 as f32 * (d * sc[2 * u] as f32 * xd[b]);
            sum += i1 as f32 * (d * sc[2 * u + 1] as f32 * xd[b]);
        }
    }
    sum
}

/// IQ4_XS: eight IQ4_NL-style 32-weight sub-blocks per 256 with their own 6-bit scales.
pub unsafe fn iq4_xs(blk: *const u8, _sc: *const u8, nsb: usize, x: &X) -> f32 {
    let (xq, xd, _) = unsafe { xs(x, nsb * 8) };
    let mut sum = 0f32;
    for sb in 0..nsb {
        let q = unsafe { sl(blk.add(sb * 136), 136) };
        let d = f16(q);
        let sh = q[2] as u32 | ((q[3] as u32) << 8);
        for ib in 0..8 {
            let qs = &q[8 + 16 * ib..];
            let xb = &xq[(sb * 8 + ib) * QK..];
            let mut isum = 0i32;
            for j in 0..16 {
                isum += KV_IQ4NL[(qs[j] & 0xF) as usize] as i32 * xb[j] as i32
                    + KV_IQ4NL[(qs[j] >> 4) as usize] as i32 * xb[j + 16] as i32;
            }
            let ls = (((q[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) as i32) | ((((sh >> (2 * ib)) & 3) << 4) as i32);
            sum += isum as f32 * (d * (ls - 32) as f32 * xd[sb * 8 + ib]);
        }
    }
    sum
}

/// Q2_K (new in Rust: the C library has no Q2_K kernel). Sixteen 16-weight sub-blocks with a 4-bit scale and a 4-bit
/// min per 256: `w = d sc q - dmin m`, so a sub-block's product is `d sc xd (sum q x) - dmin m xd (sum x)` with the
/// sums over its 16 activations (the block sums of the activation are per 32, so the 16-sums are taken here).
/// Sub-block `8 h + 2 k + c` (half h, shift k, 16-byte run c) uses `qs[32 h + 16 c + l] >> 2k` against activation
/// elements `128 h + 32 k + 16 c + l`.
pub unsafe fn q2_k(blk: *const u8, _sc: *const u8, nsb: usize, x: &X) -> f32 {
    let (xq, xd, _) = unsafe { xs(x, nsb * 8) };
    let mut sum = 0f32;
    let mut minus = 0f32;
    for sb in 0..nsb {
        let q = unsafe { sl(blk.add(sb * 84), 84) };
        let d = f16(&q[80..]);
        let dmin = f16(&q[82..]);
        for h in 0..2 {
            for k in 0..4 {
                let b = sb * 8 + h * 4 + k;
                for c in 0..2 {
                    let sbyte = q[8 * h + 2 * k + c];
                    let qs = &q[16 + 32 * h + 16 * c..];
                    let xb = &xq[b * QK + 16 * c..];
                    let (mut isum, mut xsum) = (0i32, 0i32);
                    for l in 0..16 {
                        isum += ((qs[l] >> (2 * k)) & 3) as i32 * xb[l] as i32;
                        xsum += xb[l] as i32;
                    }
                    sum += isum as f32 * (d * (sbyte & 0xF) as f32 * xd[b]);
                    minus += dmin * (sbyte >> 4) as f32 * xd[b] * xsum as f32;
                }
            }
        }
    }
    sum - minus
}
