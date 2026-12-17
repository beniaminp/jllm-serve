//! Port of `cpu/PagedKernels.java` and the direct decode kernels of `cpu/PagedKv.java`: scores and output
//! accumulation straight from a block's stored keys / values, with the same chain of FMAs over the head elements and
//! the same ascending key order as the flat cache's kernels (`score_chunk` / `accumulate` in `kernels.rs`), so a paged
//! cache gives bit-identical attention outputs to the flat one.
//!
//! The Java Vector API code widens and multiplies 4 / 8 / 16 keys per instruction; here the per-key chain is written
//! once (`acc = k_i.mul_add(q_i, acc)` for `i` ascending, then `* scale`), which is exactly what each lane of the Java
//! vector loop computes. No `unsafe` is needed here: all block memory is read through [`CpuKvStorage`]'s
//! bounds-checked accessors.
#![forbid(unsafe_code)]

use super::kernels::half_fast;
use super::storage::CpuKvStorage;
use jllm_kv::KvDtype;

#[inline(always)]
fn key_elem(st: &CpuKvStorage, layer: usize, block: u32, g: usize, i: usize, t: usize) -> f32 {
    let kb = st.base(layer);
    let b = st.b;
    let blk = st.blk(block);
    match st.dtype {
        KvDtype::F32 => blk.rd::<f32>(kb + ((g * st.head_dim + i) * b + t) * 4),
        KvDtype::F16 => half_fast(blk.rd::<u16>(kb + ((g * st.head_dim + i) * b + t) * 2)),
        _ => {
            let q = blk.rd::<i8>(kb + (g * st.head_dim + i) * b + t);
            let sc = blk.rd::<f32>(kb + st.k_scale_off + (g * b + t) * 4);
            f32::from(q) * sc
        }
    }
}

#[inline(always)]
pub(crate) fn value_elem(st: &CpuKvStorage, layer: usize, block: u32, t: usize, e: usize) -> f32 {
    let vb = st.base(layer) + st.k_bytes;
    let blk = st.blk(block);
    let off = vb + st.value_offset(t, e);
    match st.dtype {
        KvDtype::F32 => blk.rd::<f32>(off),
        KvDtype::F16 => half_fast(blk.rd::<u16>(off)),
        _ => {
            let q = blk.rd::<i8>(off);
            let g = e / st.head_dim;
            let sc = blk.rd::<f32>(vb + st.v_scale_off + (t * st.kv_heads + g) * 4);
            f32::from(q) * sc
        }
    }
}

/// Scores of one query head against the [`st.b`] keys of `block`: `out[v] = (sum_i k[i][v] * q[i]) * scale`
/// for `v < st.b`. Matches the flat kernel's score chain bit for bit (heads and keys are independent lanes).
pub(crate) fn score_block(st: &CpuKvStorage, layer: usize, block: u32, g: usize, q: &[f32], out: &mut [f32], scale: f32) {
    let hd = st.head_dim;
    let b = st.b;
    let kb = st.base(layer);
    assert!(q.len() >= hd && out.len() >= b);
    let blk = st.blk(block);
    match st.dtype {
        KvDtype::F32 => {
            for v in 0..b {
                let mut acc = 0f32;
                for i in 0..hd {
                    let k = blk.rd::<f32>(kb + ((g * hd + i) * b + v) * 4);
                    acc = k.mul_add(q[i], acc);
                }
                out[v] = acc * scale;
            }
        }
        KvDtype::F16 => {
            for v in 0..b {
                let mut acc = 0f32;
                for i in 0..hd {
                    let k = half_fast(blk.rd::<u16>(kb + ((g * hd + i) * b + v) * 2));
                    acc = k.mul_add(q[i], acc);
                }
                out[v] = acc * scale;
            }
        }
        _ => {
            for v in 0..b {
                let sc = blk.rd::<f32>(kb + st.k_scale_off + (g * b + v) * 4);
                let mut acc = 0f32;
                for i in 0..hd {
                    let k = f32::from(blk.rd::<i8>(kb + (g * hd + i) * b + v)) * sc;
                    acc = k.mul_add(q[i], acc);
                }
                out[v] = acc * scale;
            }
        }
    }
}

/// Adds keys `[from, to)` of `block` (positions inside the block) weighted by `probs[prob_base + s]` to the output
/// slice `att` (`width` elements starting at element `e0` of kv head `g`). Each output element follows the flat
/// kernel's ascending-key FMA chain.
#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_block(
    st: &CpuKvStorage,
    layer: usize,
    block: u32,
    g: usize,
    e0: usize,
    width: usize,
    probs: &[f32],
    prob_base: usize,
    from: usize,
    to: usize,
    att: &mut [f32],
) {
    if from >= to {
        return;
    }
    let hd = st.head_dim;
    let kv_dim = st.kv_dim;
    let vb = st.base(layer) + st.k_bytes;
    let blk = st.blk(block);
    assert!(att.len() >= width && probs.len() >= prob_base + to);
    match st.dtype {
        KvDtype::F32 => {
            for c in 0..width {
                let e = g * hd + e0 + c;
                let mut x = att[c];
                for s in from..to {
                    let v = blk.rd::<f32>(vb + (s * kv_dim + e) * 4);
                    x = v.mul_add(probs[prob_base + s], x);
                }
                att[c] = x;
            }
        }
        KvDtype::F16 => {
            for c in 0..width {
                let e = g * hd + e0 + c;
                let mut x = att[c];
                for s in from..to {
                    let v = half_fast(blk.rd::<u16>(vb + (s * kv_dim + e) * 2));
                    x = v.mul_add(probs[prob_base + s], x);
                }
                att[c] = x;
            }
        }
        _ => {
            for c in 0..width {
                let e = g * hd + e0 + c;
                let mut x = att[c];
                for s in from..to {
                    let q = blk.rd::<i8>(vb + s * kv_dim + e);
                    let sc = blk.rd::<f32>(vb + st.v_scale_off + (s * st.kv_heads + g) * 4);
                    let v = f32::from(q) * sc;
                    x = v.mul_add(probs[prob_base + s], x);
                }
                att[c] = x;
            }
        }
    }
}

/// The stored values of all `st.b` keys of kv head `g` in `block` as f32, `[head_dim][b]` into `dst` (sparse gather).
pub(crate) fn gather_keys(st: &CpuKvStorage, layer: usize, block: u32, g: usize, dst: &mut [f32]) {
    let hd = st.head_dim;
    let b = st.b;
    assert!(dst.len() >= hd * b);
    for i in 0..hd {
        for t in 0..b {
            dst[i * b + t] = key_elem(st, layer, block, g, i, t);
        }
    }
}

/// The stored values of all `st.b` value rows of kv head `g` in `block` as f32, `[b][head_dim]` into `dst`.
pub(crate) fn gather_values(st: &CpuKvStorage, layer: usize, block: u32, g: usize, dst: &mut [f32]) {
    let hd = st.head_dim;
    let b = st.b;
    assert!(dst.len() >= b * hd);
    for t in 0..b {
        for e in 0..hd {
            dst[t * hd + e] = value_elem(st, layer, block, t, g * hd + e);
        }
    }
}

