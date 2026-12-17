//! Port of cpu/VectorKernels.java: the float kernels (dots, tiles, fast-math polynomials, softmax, norms, RoPE).
//!
//! **One lane model, every CPU.** The Java kernels use `FloatVector.SPECIES_PREFERRED`, so their lane count (and the
//! order in which `laneSum` adds the lanes) depends on the machine, which is what `JitStableKernelsTest` fights. Here the
//! lane count is fixed at 8: each kernel is written once as plain Rust over `[f32; 8]` accumulators with
//! `f32::mul_add` (a fused multiply-add like `Math.fma`), and compiled twice, with AVX2 + FMA enabled (picked at run
//! time with `is_x86_feature_detected!`) and for the baseline target (on AArch64 the compiler vectorizes it onto two
//! NEON registers). Same source, same operations, same order: **the bits do not depend on the CPU** (and not on the
//! JIT tier, so the "JIT-stable" workarounds disappear). The sum of the 8 lanes is Java's 8-lane butterfly
//! (`v += v.rearrange(i ^ 4); i ^ 2; i ^ 1`, lane 0), i.e. `((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))`, so on a
//! Java machine with 8 float lanes (AVX2, or the JDK default on many AVX-512 parts) the dots agree bit for bit; with 16
//! lanes they agree within float rounding (about 1e-6 of the sum of the absolute products).
//!
//! I looked at `macerator` and `fearless_simd` (docs/30 §30.5): with this lane model they buy nothing (the float kernels
//! are memory bound, the compiler vectorizes the lane arrays) and cost a dependency, so they are not used.

use jllm_formats::javamath;
use std::sync::OnceLock;

pub const LANES: usize = 8;

/// `a + b` lane by lane etc. are left to the optimizer; this is the lane sum of the module comment.
#[inline(always)]
pub fn lane_sum8(v: [f32; 8]) -> f32 {
    let t = [v[0] + v[4], v[1] + v[5], v[2] + v[6], v[3] + v[7]];
    (t[0] + t[2]) + (t[1] + t[3])
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn fast_cpu() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// Defines `pub fn $name` that calls `$imp` compiled with AVX2 + FMA when the CPU has them, else for the baseline.
macro_rules! dispatch {
    ($(#[$m:meta])* pub fn $name:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)? => $imp:ident) => {
        $(#[$m])*
        pub fn $name($($a: $t),*) $(-> $r)? {
            #[cfg(target_arch = "x86_64")]
            {
                if fast_cpu() {
                    #[target_feature(enable = "avx2,fma")]
                    unsafe fn avx($($a: $t),*) $(-> $r)? {
                        $imp($($a),*)
                    }
                    // SAFETY: AVX2 and FMA were detected on this CPU
                    return unsafe { avx($($a),*) };
                }
            }
            $imp($($a),*)
        }
    };
}

// ------------------------------------------------------------------------------------------------ dots

#[inline(always)]
fn dot_imp(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut a0 = [0f32; 8];
    let mut a1 = [0f32; 8];
    let mut i = 0;
    while i + 16 <= n {
        for l in 0..8 {
            a0[l] = a[i + l].mul_add(b[i + l], a0[l]);
            a1[l] = a[i + 8 + l].mul_add(b[i + 8 + l], a1[l]);
        }
        i += 16;
    }
    let mut s = lane_sum8([0, 1, 2, 3, 4, 5, 6, 7].map(|l| a0[l] + a1[l]));
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}
dispatch! {
    /// `VectorKernels.dot`: two 8-lane FMA accumulators over 16-element steps, the lanes summed by the butterfly, then
    /// a scalar tail (separate multiply and add).
    pub fn dot(a: &[f32], b: &[f32]) -> f32 => dot_imp
}

#[inline(always)]
fn axpy_imp(a: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    let m = n / 8 * 8;
    for i in 0..m {
        y[i] = x[i].mul_add(a, y[i]);
    }
    for i in m..n {
        y[i] += a * x[i];
    }
}
dispatch! {
    /// `y += a * x` (`VectorKernels.axpy`: FMA in the lanes, a plain multiply-add in the tail).
    pub fn axpy(a: f32, x: &[f32], y: &mut [f32]) => axpy_imp
}

#[inline(always)]
fn store_out(out: &mut [f32], k: usize, r: f32, acc: bool) {
    out[k] = if acc { out[k] + r } else { r };
}

#[inline(always)]
fn dot4_imp(w: &[f32], n: usize, x: &[f32], out: &mut [f32; 4], acc: bool) {
    let mut s = [[0f32; 8]; 4];
    let mut i = 0;
    while i < n {
        for k in 0..4 {
            for l in 0..8 {
                s[k][l] = w[k * n + i + l].mul_add(x[i + l], s[k][l]);
            }
        }
        i += 8;
    }
    for k in 0..4 {
        store_out(out, k, lane_sum8(s[k]), acc);
    }
}
dispatch! {
    /// Four dot products of the rows `w[k * n ..]` with `x` (`n` a multiple of 8), written (or added) to `out`. Sharing the
    /// loads of `x` quarters the activation traffic.
    pub fn dot4(w: &[f32], n: usize, x: &[f32], out: &mut [f32; 4], acc: bool) => dot4_imp
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn dot4x4_imp(w: &[f32], n: usize, xs: [&[f32]; 4], out: &mut [[f32; 4]; 4], acc: bool) {
    let mut s = [[[0f32; 8]; 4]; 4]; // [vector][row][lane]
    let mut i = 0;
    while i < n {
        for k in 0..4 {
            let mut wv = [0f32; 8];
            wv.copy_from_slice(&w[k * n + i..k * n + i + 8]);
            for v in 0..4 {
                for l in 0..8 {
                    s[v][k][l] = wv[l].mul_add(xs[v][i + l], s[v][k][l]);
                }
            }
        }
        i += 8;
    }
    for v in 0..4 {
        for k in 0..4 {
            store_out(&mut out[v], k, lane_sum8(s[v][k]), acc);
        }
    }
}

/// NEON form of the 4 x 2 half of the tile: two 4-lane vectors hold the 8 lanes of each accumulator (lanes 0..4
/// in the low vector, 4..8 in the high one). Eight accumulators (4 rows x 2 tokens) take 16 NEON registers, so the
/// tile stays in registers (the portable 4 x 4 source has 16 accumulators of 8 lanes = 32 registers and spills on
/// AArch64). Each lane accumulates in the same order as [`dot4_imp`], and the final sum is the same butterfly, so
/// the result is bit-identical.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot4x2_neon(
    w: &[f32],
    n: usize,
    xa: &[f32],
    xb: &[f32],
    out_a: &mut [f32; 4],
    out_b: &mut [f32; 4],
    acc: bool,
) {
    use std::arch::aarch64::*;
    // SAFETY (whole function): `n` is a multiple of 8, the slices have `n` (rows) / `4 * n` (w) elements; the
    // pointer loads below stay inside those slices, and every NEON intrinsic here is baseline AArch64.
    unsafe {
        let z = vdupq_n_f32(0.0);
        let mut al = [z; 4];
        let mut ah = [z; 4];
        let mut bl = [z; 4];
        let mut bh = [z; 4];
        let mut i = 0;
        while i < n {
            let xa_l = vld1q_f32(xa.as_ptr().add(i));
            let xa_h = vld1q_f32(xa.as_ptr().add(i + 4));
            let xb_l = vld1q_f32(xb.as_ptr().add(i));
            let xb_h = vld1q_f32(xb.as_ptr().add(i + 4));
            for k in 0..4 {
                let base = k * n + i;
                let wl = vld1q_f32(w.as_ptr().add(base));
                let wh = vld1q_f32(w.as_ptr().add(base + 4));
                al[k] = vfmaq_f32(al[k], wl, xa_l);
                ah[k] = vfmaq_f32(ah[k], wh, xa_h);
                bl[k] = vfmaq_f32(bl[k], wl, xb_l);
                bh[k] = vfmaq_f32(bh[k], wh, xb_h);
            }
            i += 8;
        }
        for k in 0..4 {
            let sl = vaddq_f32(al[k], ah[k]);
            let mut s = [0f32; 4];
            vst1q_f32(s.as_mut_ptr(), sl);
            store_out(out_a, k, (s[0] + s[2]) + (s[1] + s[3]), acc);
            let sl = vaddq_f32(bl[k], bh[k]);
            vst1q_f32(s.as_mut_ptr(), sl);
            store_out(out_b, k, (s[0] + s[2]) + (s[1] + s[3]), acc);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn dot4x4_aarch64(w: &[f32], n: usize, xs: [&[f32]; 4], out: &mut [[f32; 4]; 4], acc: bool) {
    // SAFETY: n is a multiple of 8 and xs/w cover the n elements; the NEON kernel checks the same contract.
    unsafe {
        let (a01, a23) = out.split_at_mut(2);
        let (a0, a1) = a01.split_at_mut(1);
        let (a2, a3) = a23.split_at_mut(1);
        dot4x2_neon(w, n, xs[0], xs[1], &mut a0[0], &mut a1[0], acc);
        dot4x2_neon(w, n, xs[2], xs[3], &mut a2[0], &mut a3[0], acc);
    }
}

/// A 4 x 4 tile: the four rows `w[k * n ..]` against four activation vectors; `out[v][k]` is row k times vector v.
/// Every accumulator follows the order of [`dot4`], so each output is bit-identical to the untiled kernel.
#[cfg(target_arch = "aarch64")]
pub fn dot4x4(w: &[f32], n: usize, xs: [&[f32]; 4], out: &mut [[f32; 4]; 4], acc: bool) {
    dot4x4_aarch64(w, n, xs, out, acc);
}

#[cfg(not(target_arch = "aarch64"))]
dispatch! {
    /// A 4 x 4 tile: the four rows `w[k * n ..]` against four activation vectors; `out[v][k]` is row k times vector v.
    /// Every accumulator follows the order of [`dot4`], so each output is bit-identical to the untiled kernel.
    pub fn dot4x4(w: &[f32], n: usize, xs: [&[f32]; 4], out: &mut [[f32; 4]; 4], acc: bool) => dot4x4_imp
}

/// `VectorKernels.sumSquares`.
pub fn sum_squares(x: &[f32]) -> f32 {
    dot(x, x)
}

// ------------------------------------------------------------------------------------------------ fast math

const LOG2E: f32 = std::f32::consts::LOG2_E; // Java: 1.4426950408889634f, the same float
#[allow(clippy::excessive_precision)]
const LN2_HI: f32 = 0.693_145_751_953_125; // ln 2 split so that n * LN2_HI is exact for |n| < 2^10
#[allow(clippy::excessive_precision)]
const LN2_LO: f32 = 1.428_606_765_330_187e-6;
const EXP_MIN: f32 = -87.0; // e^-87 = 1.6e-38, the smallest normal magnitude
const EXP_MAX: f32 = 88.0;
const ROUND_MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23: v + MAGIC - MAGIC rounds v to the nearest integer
const ROUND_MAGIC_BITS: i32 = 0x4B40_0000;

/// Whether the polynomial exp / tanh are used (the default). `JLLM_CPU_FASTMATH=false` selects the libm functions
/// (Java: `-Djllm.cpu.fastmath=false`, needed for bit-exact comparisons with the Metal backend).
pub fn fastmath() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("JLLM_CPU_FASTMATH").map(|v| v != "false").unwrap_or(true))
}

/// `e^x`: `x = n ln 2 + r` with `|r| <= ln 2 / 2`, a degree-6 Taylor polynomial for `e^r` (Horner, FMAs) and `2^n` built
/// from the exponent bits. `x` is clamped to `[-87, 88]`, so underflow stops at 1.6e-38 instead of 0. The integer `n` comes
/// out of the 1.5 * 2^23 rounding trick. Verbatim `VectorKernels.expFast(float)`; the vector version does the same
/// operations per lane, so a lane and this function give the same bits.
#[inline(always)]
pub fn exp_fast(x: f32) -> f32 {
    let x = javamath::min(javamath::max(x, EXP_MIN), EXP_MAX);
    let t = x * LOG2E + ROUND_MAGIC;
    let n = t - ROUND_MAGIC;
    let mut r = n.mul_add(-LN2_HI, x);
    r = n.mul_add(-LN2_LO, r);
    let mut p = 1.0f32 / 720.0;
    p = p.mul_add(r, 1.0 / 120.0);
    p = p.mul_add(r, 1.0 / 24.0);
    p = p.mul_add(r, 1.0 / 6.0);
    p = p.mul_add(r, 0.5);
    p = p.mul_add(r, 1.0);
    p = p.mul_add(r, 1.0);
    p * f32::from_bits((t.to_bits() as i32).wrapping_sub(ROUND_MAGIC_BITS).wrapping_add(127).wrapping_shl(23) as u32)
}

/// `tanh(x) = 1 - 2 / (e^{2x} + 1)` with [`exp_fast`]; saturates correctly at both ends.
#[inline(always)]
pub fn tanh_fast(x: f32) -> f32 {
    1.0 - 2.0 / (exp_fast(x + x) + 1.0)
}

#[inline(always)]
fn softmax_exp_fast_imp(x: &mut [f32], max: f32) -> f32 {
    let n = x.len();
    let m = n / 8 * 8;
    let mut acc = [0f32; 8];
    for c in x[..m].chunks_exact_mut(8) {
        for l in 0..8 {
            let e = exp_fast(c[l] - max);
            c[l] = e;
            acc[l] += e;
        }
    }
    let mut sum = lane_sum8(acc);
    for v in &mut x[m..] {
        let e = exp_fast(*v - max);
        *v = e;
        sum += e;
    }
    sum
}
dispatch! { pub fn softmax_exp_fast(x: &mut [f32], max: f32) -> f32 => softmax_exp_fast_imp }

/// `VectorKernels.softmaxExp`: `x[i] = exp(x[i] - max)` in place, returning the sum. With [`fastmath`]: the polynomial on
/// 8 lanes, the sum accumulated lane-wise and reduced once; otherwise libm `exp` summed in order.
pub fn softmax_exp(x: &mut [f32], max: f32) -> f32 {
    softmax_exp_with(x, max, fastmath())
}

pub fn softmax_exp_with(x: &mut [f32], max: f32, fast: bool) -> f32 {
    if !fast {
        let mut sum = 0f32;
        for v in x.iter_mut() {
            let e = ((*v - max) as f64).exp() as f32;
            *v = e;
            sum += e;
        }
        return sum;
    }
    softmax_exp_fast(x, max)
}

#[inline(always)]
fn softcap_imp(x: &mut [f32], cap: f32) {
    let inv = 1.0 / cap; // lanes and the tail both multiply by the reciprocal, so they agree bit for bit
    for v in x.iter_mut() {
        *v = tanh_fast(*v * inv) * cap;
    }
}
dispatch! {
    /// `x = tanh(x / cap) * cap` with [`tanh_fast`] (callers check [`fastmath`]).
    pub fn softcap_fast(x: &mut [f32], cap: f32) => softcap_imp
}

/// `x / (1 + e^-x)`: the scalar SiLU every CPU path uses (so they all round the same way).
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-(x as f64)).exp() as f32)
}

#[inline(always)]
fn silu_mul_fast_imp(g: &[f32], u: &[f32], out: &mut [f32]) {
    for i in 0..out.len() {
        let x = g[i];
        out[i] = x / (1.0 + exp_fast(-x)) * u[i];
    }
}
dispatch! { pub fn silu_mul_fast(g: &[f32], u: &[f32], out: &mut [f32]) => silu_mul_fast_imp }

/// `out[i] = silu(g[i]) * u[i]`: the SwiGLU of a gated MLP. With [`fastmath`] the lanes use [`exp_fast`] (relative error
/// about 2e-7 per exp) and the tail (`n % 8`) the libm SiLU, as Java's tail does; otherwise the libm SiLU everywhere.
pub fn silu_mul(g: &[f32], u: &[f32], out: &mut [f32]) {
    silu_mul_with(g, u, out, fastmath())
}

pub fn silu_mul_with(g: &[f32], u: &[f32], out: &mut [f32], fast: bool) {
    let n = out.len();
    let m = if fast { n / 8 * 8 } else { 0 };
    if fast {
        silu_mul_fast(&g[..m], &u[..m], &mut out[..m]);
    }
    for i in m..n {
        out[i] = silu(g[i]) * u[i];
    }
}

// ------------------------------------------------------------------------------------------------ elementwise

/// `x *= s`.
pub fn scale(x: &mut [f32], s: f32) {
    for v in x {
        *v *= s;
    }
}

/// `out[i] = (inp[i] * s) * w[i]`, the RMSNorm scaling step.
pub fn scale_mul(inp: &[f32], s: f32, w: &[f32], out: &mut [f32]) {
    for i in 0..out.len() {
        out[i] = inp[i] * s * w[i];
    }
}

/// RMSNorm of one row: `out[i] = (inp[i] * rsqrt(mean(inp^2) + eps)) * w[i]`; the root and the division in f64 as Java.
pub fn rmsnorm_row(inp: &[f32], out: &mut [f32], w: &[f32], eps: f32) {
    let n = inp.len();
    let ss = sum_squares(inp);
    let scale = (1.0 / ((ss / n as f32 + eps) as f64).sqrt()) as f32;
    scale_mul(inp, scale, w, out);
}

/// In-place RMSNorm of one row (`VectorKernels.rmsnormRow(v, off, v, off, w, n, eps)`): same sum-of-squares order
/// and the same separate `(in * scale) * w` multiplies as [`rmsnorm_row`], used by Qwen3-Next's per-head q/k norms
/// and the gated DeltaNet norm.
pub fn rmsnorm_row_in_place(buf: &mut [f32], w: &[f32], eps: f32) {
    let n = buf.len();
    let ss = sum_squares(buf);
    let scale = (1.0 / ((ss / n as f32 + eps) as f64).sqrt()) as f32;
    for i in 0..n {
        buf[i] = (buf[i] * scale) * w[i];
    }
}

/// Rotary embedding of one head in place: for `i < half`, `(a, b) = (v[i], v[i + half])` becomes
/// `(a cos - b sin, b cos + a sin)`. Separate multiplies and add / subtract (no FMA).
pub fn rope(v: &mut [f32], half: usize, cos: &[f32], sin: &[f32]) {
    for i in 0..half {
        let (a, b) = (v[i], v[i + half]);
        let (cs, sn) = (cos[i], sin[i]);
        v[i] = a * cs - b * sn;
        v[i + half] = b * cs + a * sn;
    }
}

/// MoE combine of one token: `x[i] += sum_k w[k] * d[k * stride + i]`. Every element follows the scalar evaluation: the
/// products are summed in `k` order starting from `w_0 d_0`, with separate multiply and add (no FMA), and the total is
/// added to `x` last.
pub fn combine(w: &[f32], d: &[f32], stride: usize, x: &mut [f32]) {
    for i in 0..x.len() {
        let mut sum = 0f32;
        for k in 0..w.len() {
            sum += w[k] * d[k * stride + i];
        }
        x[i] += sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_sum_is_the_butterfly() {
        let v = [1e8f32, 1.0, 2.0, 3.0, -1e8, 4.0, 5.0, 6.0];
        assert_eq!(lane_sum8(v), ((1e8 + -1e8) + (2.0 + 5.0)) + ((1.0 + 4.0) + (3.0 + 6.0)));
    }

    #[test]
    fn dot_matches_a_plain_loop_in_the_tail_and_the_lanes() {
        let a: Vec<f32> = (0..37).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..37).map(|i| (i as f32 * 0.11).cos()).collect();
        let want: f64 = a.iter().zip(&b).map(|(x, y)| *x as f64 * *y as f64).sum();
        assert!((dot(&a, &b) as f64 - want).abs() < 1e-5);
        assert_eq!(dot(&a[..0], &b[..0]), 0.0);
    }

    #[test]
    fn dot4x4_matches_dot4_bit_for_bit() {
        let n = 128usize;
        let w: Vec<f32> = (0..4 * n).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect();
        let xs: Vec<Vec<f32>> = (0..4)
            .map(|v| (0..n).map(|i| (((i * 13 + v * 29) % 97) as f32 / 48.0) - 1.0).collect())
            .collect();
        for acc in [false, true] {
            let mut tile = if acc { [[3.5f32; 4]; 4] } else { [[0.0; 4]; 4] };
            dot4x4(&w, n, [&xs[0], &xs[1], &xs[2], &xs[3]], &mut tile, acc);
            for v in 0..4 {
                let mut want = if acc { [3.5f32; 4] } else { [0.0; 4] };
                dot4(&w, n, &xs[v], &mut want, acc);
                assert_eq!(
                    tile[v].map(f32::to_bits),
                    want.map(f32::to_bits),
                    "vector {v}, acc {acc}: tile {:?} vs dot4 {:?}",
                    tile[v],
                    want
                );
            }
        }
    }

    #[test]
    fn exp_fast_is_close_to_exp_and_clamps() {
        for i in -1000..=1000 {
            let x = i as f32 * 0.08;
            let want = (x.clamp(-87.0, 88.0) as f64).exp();
            let got = exp_fast(x) as f64;
            assert!(((got - want) / want).abs() < 5e-7, "x={x}: {got} vs {want}");
        }
        assert_eq!(exp_fast(-1000.0), exp_fast(-87.0));
        assert!(exp_fast(f32::NAN).is_nan());
        assert!((tanh_fast(0.5) - 0.5f32.tanh()).abs() < 2e-6);
        assert_eq!(tanh_fast(50.0), 1.0);
    }
}
