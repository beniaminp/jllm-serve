//! Helpers shared by the scalar and SIMD int8 kernels: `jllm_cpu.c`'s "helpers" section.
//!
//! Every function here is exact or evaluates floats in the order of the C code (and of `KQuantKernels`), so all
//! levels get the same per-sub-block factors; only the final float summation order differs between levels.

use jllm_formats::halves::f16_to_f32;

/// Weights per 32-block.
pub const QK: usize = 32;
/// Weights per super-block.
pub const QK_K: usize = 256;

pub use jllm_formats::ggml::{KVALUES_IQ4NL as KV_IQ4NL, KVALUES_MXFP4 as KV_MXFP4};

/// The activation of a matmul as the kernels see it: pointers to the first block the rows multiply. The driver
/// checks that `cols / 32` blocks (q: 32 bytes each, d, s: one value each) exist behind them.
#[derive(Clone, Copy)]
pub struct X {
    pub q: *const i8,
    pub d: *const f32,
    pub s: *const i32,
}

/// One row dot product: `blk` the row's first block, `sc` its f32 scales (Q4_0 / Q8_0 of the engine layout, else
/// null), `nb` the number of 32-blocks (super-blocks for the K types).
pub type DotFn = unsafe fn(blk: *const u8, sc: *const u8, nb: usize, x: &X) -> f32;

/// A whole row range in one call, matching the C library's `rows_*` functions: writes `out[r - r0] (+)= dot(row r, x)`
/// for `r0 <= r < r1`. The AArch64 kernels use this to keep the kernel loop instead of an indirect call per row.
pub type RowsFn =
    unsafe fn(w: *const u8, scales_off: usize, r0: usize, r1: usize, cols: usize, x: &X, out: *mut f32, acc: bool);

#[inline(always)]
pub fn f16(p: &[u8]) -> f32 {
    f16_to_f32(u16::from_le_bytes([p[0], p[1]]))
}

#[inline(always)]
pub fn ld_f32(p: &[u8]) -> f32 {
    f32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

#[inline(always)]
pub fn ld_u32(p: &[u8]) -> u32 {
    u32::from_le_bytes([p[0], p[1], p[2], p[3]])
}

/// `ggml_e8m0_to_fp32_half`: 2^(e - 128), a subnormal for e < 2.
#[inline(always)]
pub fn e8m0_half(e: u32) -> f32 {
    f32::from_bits(if e < 2 { 0x0020_0000u32 << e } else { (e - 1) << 23 })
}

/// The 6-bit scales and mins of the 8 sub-blocks of a Q4_K / Q5_K super-block (ggml's `get_scale_min_k4`).
#[inline(always)]
pub fn scale_min_k4(q: &[u8]) -> ([u8; 8], [u8; 8]) {
    let mut sc = [0u8; 8];
    let mut mn = [0u8; 8];
    for j in 0..4 {
        sc[j] = q[j] & 63;
        mn[j] = q[j + 4] & 63;
    }
    for j in 4..8 {
        sc[j] = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        mn[j] = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
    (sc, mn)
}

/// The per-sub-block float factors of a K-quant super-block, computed exactly as `KQuantKernels` does (same
/// operations, same order, so the same roundings): `ws[j] = d * sc_j * xd_j` and the min term
/// `minus += dmin * m_j * xd_j * xs_j` accumulated in sub-block order. `q` starts at the block, `xd` / `xs` at its
/// first activation block. Returns the new `minus`.
#[inline(always)]
pub fn k4_prologue(q: &[u8], xd: &[f32], xs: &[i32], ws: &mut [f32; 8], mut minus: f32) -> f32 {
    let d = f16(q);
    let dmin = f16(&q[2..]);
    let (sc, mn) = scale_min_k4(&q[4..]);
    for j in 0..8 {
        let x = xd[j];
        minus += dmin * mn[j] as f32 * x * xs[j] as f32;
        ws[j] = d * sc[j] as f32 * x;
    }
    minus
}

#[inline(always)]
pub fn q6k_prologue(q: &[u8], xd: &[f32], ws: &mut [f32; 16]) {
    let d = f16(&q[208..]);
    for k in 0..16 {
        ws[k] = d * (q[192 + k] as i8) as f32 * xd[k >> 1];
    }
}

/// The sixteen 6-bit scales (minus 32) of a Q3_K block: scale `s` takes its low 4 bits from byte `4 (g & 1) + i` of
/// the 12 scale bytes (low nibble for g < 2, high for g >= 2) and its top 2 bits from bits `2g..` of byte `8 + i`,
/// with `g = s >> 2`, `i = s & 3`.
#[inline(always)]
pub fn q3k_scales(q: &[u8]) -> [i32; 16] {
    let s = &q[96..108];
    let mut sc = [0i32; 16];
    for k in 0..16 {
        let g = k >> 2;
        let i = k & 3;
        let lowb = s[4 * (g & 1) + i] as i32;
        let lo = if g < 2 { lowb & 15 } else { lowb >> 4 };
        sc[k] = (lo | (((s[8 + i] as i32 >> (2 * g)) & 3) << 4)) - 32;
    }
    sc
}
