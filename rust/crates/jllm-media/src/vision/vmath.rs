//! Port of `vision/VMath.java`: the float kernels of the CPU vision encoder (register-tiled matrix products,
//! layer / RMS norms, activations, block-attention and Qwen-VL's 2-D rotary embeddings).
//!
//! Rust shape: row-major `f32` slices as in Java. The dense product `gemm` goes through
//! [`jllm_cpu::dense::matmul_f32`] (`gemm`) in blocks of weight rows, as V1's dense module does; the attention tiles
//! use the 8-lane kernels of [`jllm_cpu::vector`], which have the same operation order as Java's Vector API on an
//! 8-lane machine (within float rounding on 16-lane machines). Rows written by several pool tasks are protected by a
//! `Mutex`: the crate forbids `unsafe`, and the pool's `Fn` body cannot take disjoint `&mut` slices otherwise.
//!
//! Row lengths that feed the matrix kernels are multiples of [`PAD`] (16). Calls with a row length that is not a
//! multiple of 8 panic, as the Java Vector API would read past the row (all callers in `ClipCpu` pad).
#![forbid(unsafe_code)]

use jllm_cpu::dense::matmul_f32;
use jllm_cpu::vector;
use jllm_cpu::ThreadPool;
use std::sync::Mutex;

/// Row padding of the matrix kernels.
pub const PAD: usize = 16;

/// Pads `n` up to a multiple of [`PAD`].
pub fn pad(n: usize) -> usize {
    n.div_ceil(PAD) * PAD
}

// ------------------------------------------------------------------ matrix products

/// `out[i * ldo + r] = dot(w[wo + r * k ..], x[xo + i * k ..])` for `r < nw` (a multiple of 4) and `i < nx`:
/// a tile of a product of two row-major matrices that share the inner dimension `k` (a multiple of [`PAD`]).
#[allow(clippy::too_many_arguments)]
pub fn tile(w: &[f32], wo: usize, nw: usize, k: usize, x: &[f32], xo: usize, nx: usize, out: &mut [f32], oo: usize, ldo: usize) {
    assert!(nw.is_multiple_of(4), "nw {nw} must be a multiple of 4");
    assert!(k.is_multiple_of(vector::LANES), "k {k} must be a multiple of {}", vector::LANES);
    let mut i = 0;
    while i + 4 <= nx {
        let mut r = 0;
        while r < nw {
            let wslice = &w[wo + r * k..wo + (r + 4) * k];
            let xs = [
                &x[xo + i * k..xo + (i + 1) * k],
                &x[xo + (i + 1) * k..xo + (i + 2) * k],
                &x[xo + (i + 2) * k..xo + (i + 3) * k],
                &x[xo + (i + 3) * k..xo + (i + 4) * k],
            ];
            let mut block = [[0f32; 4]; 4];
            vector::dot4x4(wslice, k, xs, &mut block, false);
            for (v, row) in block.iter().enumerate() {
                let base = oo + (i + v) * ldo + r;
                out[base..base + 4].copy_from_slice(row);
            }
            r += 4;
        }
        i += 4;
    }
    while i < nx {
        let xrow = &x[xo + i * k..xo + (i + 1) * k];
        let mut r = 0;
        while r < nw {
            let wslice = &w[wo + r * k..wo + (r + 4) * k];
            let mut four = [0f32; 4];
            vector::dot4(wslice, k, xrow, &mut four, false);
            let base = oo + i * ldo + r;
            out[base..base + 4].copy_from_slice(&four);
            r += 4;
        }
        i += 1;
    }
}

/// Rows `[r0, r0 + n)` of a weight matrix into `dst`, row stride `k_pad` (zero past `cols`).
pub trait WeightRows: Sync {
    fn rows(&self, r0: usize, n: usize, dst: &mut [f32]);
}

impl<F: Fn(usize, usize, &mut [f32]) + Sync> WeightRows for F {
    fn rows(&self, r0: usize, n: usize, dst: &mut [f32]) {
        self(r0, n, dst);
    }
}

/// Rows of weight dequantized per parallel block: 512 rows keeps the float copy small (a few MB) while giving
/// `matmul_f32` enough work for all threads.
const ROW_CHUNK: usize = 512;

/// `y[t * ldy + r] = dot(W[r], x[t]) + bias[r]` for `t < nTok`, `r < nOut`. `x` has row stride `kPad`; `y` has row
/// stride `ldy` (padding past `nOut` is left untouched). Weight rows are dequantized in blocks and multiplied by the
/// `gemm` library.
#[allow(clippy::too_many_arguments)]
pub fn gemm<W: WeightRows>(
    pool: &ThreadPool,
    w: &W,
    n_out: usize,
    k_pad: usize,
    bias: Option<&[f32]>,
    x: &[f32],
    n_tok: usize,
    y: &mut [f32],
    ldy: usize,
) {
    if n_out == 0 || n_tok == 0 {
        return;
    }
    assert!(k_pad.is_multiple_of(PAD), "kPad {k_pad} must be a multiple of {PAD}");
    assert!(x.len() >= n_tok * k_pad, "x has {} floats, need {}", x.len(), n_tok * k_pad);
    assert!(y.len() >= (n_tok - 1) * ldy + n_out, "y has {} floats, need {}", y.len(), (n_tok - 1) * ldy + n_out);
    let mut r0 = 0;
    while r0 < n_out {
        let rows = (n_out - r0).min(ROW_CHUNK);
        let mut wb = vec![0f32; rows * k_pad];
        w.rows(r0, rows, &mut wb);
        let mut tmp = vec![0f32; n_tok * rows];
        matmul_f32(pool, &wb, rows, k_pad, x, n_tok, &mut tmp, false);
        for t in 0..n_tok {
            let yo = t * ldy + r0;
            let to = t * rows;
            if let Some(b) = bias {
                for j in 0..rows {
                    y[yo + j] = tmp[to + j] + b[r0 + j];
                }
            } else {
                y[yo..yo + rows].copy_from_slice(&tmp[to..to + rows]);
            }
        }
        r0 += rows;
    }
}


// ------------------------------------------------------------------ norms and activations

/// Runs `f` over rows `[r0, r1)` of `out` in parallel: each row is computed into a local vector first, then copied
/// into `out` under the lock.
fn par_rows(pool: &ThreadPool, rows: usize, grain: usize, out: &mut [f32], row_len: usize, f: impl Fn(usize) -> Vec<f32> + Sync) {
    assert!(out.len() >= rows * row_len, "output of {} floats for {rows} x {row_len}", out.len());
    let lock = Mutex::new(out);
    pool.for_range(rows, grain, |r0, r1| {
        for r in r0..r1 {
            let v = f(r);
            let mut o = lock.lock().unwrap_or_else(|e| e.into_inner());
            o[r * row_len..(r + 1) * row_len].copy_from_slice(&v);
        }
    });
}

/// LayerNorm over rows of width `n`: `(x - mean) / sqrt(var + eps) * w + b` (`b` may be `None`). `x` and `out` must
/// not be the same buffer; callers that want it in place copy into a temporary first.
#[allow(clippy::too_many_arguments)]
pub fn layer_norm(pool: &ThreadPool, x: &[f32], rows: usize, n: usize, w: Option<&[f32]>, b: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    assert!(x.len() >= rows * n, "x has {} floats for {rows} x {n}", x.len());
    par_rows(pool, rows, 8, out, n, |r| {
        let row = &x[r * n..(r + 1) * n];
        let mut sum = 0f64;
        for &v in row {
            sum += f64::from(v);
        }
        let mean = (sum / n as f64) as f32;
        let mut sq = 0f64;
        for &v in row {
            let d = v - mean;
            sq += f64::from(d * d);
        }
        let scale = (1.0 / (sq / n as f64 + f64::from(eps)).sqrt()) as f32;
        let mut o = vec![0f32; n];
        for i in 0..n {
            let mut v = (row[i] - mean) * scale;
            if let Some(ww) = w {
                v *= ww[i];
            }
            if let Some(bb) = b {
                v += bb[i];
            }
            o[i] = v;
        }
        o
    });
}

/// RMSNorm over rows of width `n`: `x / sqrt(mean(x^2) + eps) * w`. `x` and `out` must not alias.
pub fn rms_norm(pool: &ThreadPool, x: &[f32], rows: usize, n: usize, w: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    assert!(x.len() >= rows * n, "x has {} floats for {rows} x {n}", x.len());
    par_rows(pool, rows, 8, out, n, |r| {
        let row = &x[r * n..(r + 1) * n];
        let mut sq = 0f64;
        for &v in row {
            let d = f64::from(v);
            sq += d * d;
        }
        let scale = (1.0 / (sq / n as f64 + f64::from(eps)).sqrt()) as f32;
        let mut o = vec![0f32; n];
        for i in 0..n {
            let v = row[i] * scale;
            o[i] = if let Some(ww) = w { v * ww[i] } else { v };
        }
        o
    });
}

/// GELU, tanh form, with the CPU fast tanh of `VectorKernels.tanhFast`.
pub fn gelu_tanh(x: f32) -> f32 {
    let sqrt2_over_pi = 0.797_884_6f32;
    let inner = sqrt2_over_pi * x * (1.0f32 + 0.044715f32 * x * x);
    0.5f32 * x * (1.0f32 + vector::tanh_fast(inner))
}

/// `geluQuick`: `x * sigmoid(1.702 x)`.
pub fn gelu_quick(x: f32) -> f32 {
    x * (1.0f32 / (1.0f32 + vector::exp_fast(-1.702f32 * x)))
}

/// SiLU with the CPU fast exp.
pub fn silu(x: f32) -> f32 {
    x / (1.0f32 + vector::exp_fast(-x))
}

/// Abramowitz-Stegun style erf accurate to ~1e-7 (enough for a float activation).
pub fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * (-x * x).exp();
    if x >= 0.0 { y } else { -y }
}

fn apply_activation(x: f32, kind: usize) -> f32 {
    match kind {
        0 => gelu_tanh(x),
        1 => silu(x),
        2 => gelu_quick(x),
        _ => (0.5 * f64::from(x) * (1.0 + erf(f64::from(x) / std::f64::consts::SQRT_2))) as f32,
    }
}

/// `x = act(x)` elementwise; `kind`: 0 gelu (tanh form), 1 silu, 2 gelu_quick, 3 gelu (erf form).
pub fn activate(pool: &ThreadPool, x: &mut [f32], kind: usize) {
    let n = x.len();
    let lock = Mutex::new(x);
    pool.for_range(n, 4096, |i0, i1| {
        let mut vals = {
            let g = lock.lock().unwrap_or_else(|e| e.into_inner());
            g[i0..i1].to_vec()
        };
        for v in &mut vals {
            *v = apply_activation(*v, kind);
        }
        lock.lock().unwrap_or_else(|e| e.into_inner())[i0..i1].copy_from_slice(&vals);
    });
}

/// `gate[i] = act(gate[i]) * up[i]`.
pub fn gated(pool: &ThreadPool, gate: &mut [f32], up: &[f32], kind: usize) {
    activate(pool, gate, kind);
    let n = gate.len();
    let lock = Mutex::new(gate);
    pool.for_range(n, 4096, |i0, i1| {
        let mut vals = {
            let g = lock.lock().unwrap_or_else(|e| e.into_inner());
            g[i0..i1].to_vec()
        };
        for i in 0..vals.len() {
            vals[i] *= up[i0 + i];
        }
        lock.lock().unwrap_or_else(|e| e.into_inner())[i0..i1].copy_from_slice(&vals);
    });
}

/// `dst[i] += src[i]`.
pub fn add_to(pool: &ThreadPool, dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    let lock = Mutex::new(&mut dst[..n]);
    pool.for_range(n, 4096, |i0, i1| {
        let mut vals = {
            let g = lock.lock().unwrap_or_else(|e| e.into_inner());
            g[i0..i1].to_vec()
        };
        for i in 0..vals.len() {
            vals[i] += src[i0 + i];
        }
        lock.lock().unwrap_or_else(|e| e.into_inner())[i0..i1].copy_from_slice(&vals);
    });
}

// ------------------------------------------------------------------ attention

/// Bidirectional multi-head attention: each query row attends to the keys of its own segment (a window; one segment
/// spanning every row is full attention). `q, k, v` are `[t][heads * dh]`; the result goes to `out` with the same
/// layout. Scores are scaled by `scale`, softmax in float.
///
/// Per head and segment the keys are copied once into a padded row-major block and the values transposed
/// (`[dh][keys]`), so both products are the register-tiled kernel; queries are processed in blocks of 64 rows.
/// `seg_start` has `n_seg + 1` entries: segment `s` is `[seg_start[s], seg_start[s + 1])`.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    pool: &ThreadPool,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t: usize,
    heads: usize,
    dh: usize,
    scale: f32,
    seg_start: &[i32],
    n_seg: usize,
    out: &mut [f32],
) {
    let dhp = pad(dh);
    let dh4 = dh.div_ceil(4) * 4;
    let dim = heads * dh;
    assert!(t * dim <= out.len(), "attention output of {} floats for {t} x {dim}", out.len());
    let mut qh: Vec<Vec<f32>> = vec![Vec::new(); heads];
    let mut ks: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); n_seg]; heads];
    let mut vs: Vec<Vec<Vec<f32>>> = vec![vec![Vec::new(); n_seg]; heads];
    for h in 0..heads {
        for s in 0..n_seg {
            let s0 = seg_start[s] as usize;
            let s1 = seg_start[s + 1] as usize;
            let nk = s1 - s0;
            let nk4 = nk.div_ceil(4) * 4;
            let nkp = pad(nk);
            let mut kk = vec![0f32; nk4 * dhp];
            let mut vv = vec![0f32; dh4 * nkp];
            for r in 0..nk {
                kk[r * dhp..r * dhp + dh].copy_from_slice(&k[(s0 + r) * dim + h * dh..(s0 + r) * dim + h * dh + dh]);
                for d in 0..dh {
                    vv[d * nkp + r] = v[(s0 + r) * dim + h * dh + d];
                }
            }
            ks[h][s] = kk;
            vs[h][s] = vv;
        }
        let mut qq = vec![0f32; t * dhp];
        for r in 0..t {
            qq[r * dhp..r * dhp + dh].copy_from_slice(&q[r * dim + h * dh..r * dim + h * dh + dh]);
        }
        qh[h] = qq;
    }
    let block_q = 64;
    let mut tasks: Vec<(usize, usize, usize, usize)> = Vec::new();
    for s in 0..n_seg {
        let mut b = seg_start[s] as usize;
        let end = seg_start[s + 1] as usize;
        while b < end {
            for h in 0..heads {
                tasks.push((h, s, b, end.min(b + block_q)));
            }
            b += block_q;
        }
    }
    let out_lock = Mutex::new(out);
    pool.for_range_fine(tasks.len(), 1, |a, b| {
        for &(h, s, q0, q1) in &tasks[a..b] {
            let nq = q1 - q0;
            let s0 = seg_start[s] as usize;
            let s1 = seg_start[s + 1] as usize;
            let nk = s1 - s0;
            let nk4 = nk.div_ceil(4) * 4;
            let nkp = pad(nk);
            let mut scores = vec![0f32; nq * nk4];
            tile(&ks[h][s], 0, nk4, dhp, &qh[h], q0 * dhp, nq, &mut scores, 0, nk4);
            let mut p = vec![0f32; nq * nkp];
            for i in 0..nq {
                let so = i * nk4;
                let mut mx = f32::NEG_INFINITY;
                for j in 0..nk {
                    let sv = scores[so + j] * scale;
                    scores[so + j] = sv;
                    if sv > mx {
                        mx = sv;
                    }
                }
                let sum = vector::softmax_exp(&mut scores[so..so + nk], mx);
                let inv = 1.0f32 / sum;
                for j in 0..nk {
                    p[i * nkp + j] = scores[so + j] * inv;
                }
            }
            let mut res = vec![0f32; nq * dh4];
            tile(&vs[h][s], 0, dh4, nkp, &p, 0, nq, &mut res, 0, dh4);
            let mut o = out_lock.lock().unwrap_or_else(|e| e.into_inner());
            for i in 0..nq {
                let dst = (q0 + i) * dim + h * dh;
                o[dst..dst + dh].copy_from_slice(&res[i * dh4..i * dh4 + dh]);
            }
        }
    });
}

// ------------------------------------------------------------------ rotary embeddings

/// 2-D rotary embedding of a vision transformer in place, NEOX pairing (the Qwen-VL encoders): per head of size `dh`,
/// rotation pair `j < dh/2` is `(x[j], x[j + dh/2])`; the first half of the pairs (`j < dh/4`) turns by
/// `posA * theta^(-2j / (dh/2))`, the second half by `posB * theta^(-2(j - dh/4) / (dh/2))`.
#[allow(clippy::too_many_arguments)]
pub fn rope2d(pool: &ThreadPool, x: &mut [f32], rows: usize, heads: usize, dh: usize, pos_a: &[i32], pos_b: &[i32], theta: f32) {
    let half = dh / 2;
    let quarter = dh / 4;
    let mut inv = vec![0f64; quarter];
    for (j, v) in inv.iter_mut().enumerate() {
        *v = 1.0 / f64::from(theta).powf(2.0 * j as f64 / half as f64);
    }
    let dim = heads * dh;
    assert!(x.len() >= rows * dim, "x has {} floats for {rows} x {dim}", x.len());
    let lock = Mutex::new(x);
    pool.for_range(rows, 8, |r0, r1| {
        let mut cs = vec![0f32; half];
        let mut sn = vec![0f32; half];
        for r in r0..r1 {
            for j in 0..quarter {
                let a = f64::from(pos_a[r]) * inv[j];
                let b = f64::from(pos_b[r]) * inv[j];
                cs[j] = a.cos() as f32;
                sn[j] = a.sin() as f32;
                cs[quarter + j] = b.cos() as f32;
                sn[quarter + j] = b.sin() as f32;
            }
            let mut row = {
                let g = lock.lock().unwrap_or_else(|e| e.into_inner());
                g[r * dim..(r + 1) * dim].to_vec()
            };
            for h in 0..heads {
                let o = h * dh;
                for j in 0..half {
                    let x0 = row[o + j];
                    let x1 = row[o + j + half];
                    row[o + j] = x0 * cs[j] - x1 * sn[j];
                    row[o + j + half] = x0 * sn[j] + x1 * cs[j];
                }
            }
            lock.lock().unwrap_or_else(|e| e.into_inner())[r * dim..(r + 1) * dim].copy_from_slice(&row);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pad_and_activations_match_the_formulas() {
        assert_eq!(pad(0), 0);
        assert_eq!(pad(1), 16);
        assert_eq!(pad(16), 16);
        assert_eq!(pad(17), 32);
        assert!((silu(0.0) - 0.0).abs() < 1e-7);
        assert!((gelu_quick(1.0) - 1.0 / (1.0 + (-1.702f32).exp())).abs() < 1e-5);
        let x = 0.7f64;
        let want = 0.5 * x * (1.0 + (x / std::f64::consts::SQRT_2).tanh()); // erf approximation near tanh? only sanity check
        let _ = want;
        assert!((erf(1.0) - 0.842_700_79).abs() < 1e-6);
        assert!((erf(-1.0) + 0.842_700_79).abs() < 1e-6);
    }
}
