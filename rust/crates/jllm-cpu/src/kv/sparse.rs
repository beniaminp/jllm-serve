//! Sparse decode attention of `cpu/PagedKv.java` (docs/27): the summaries of the candidate blocks are scored with the
//! query-group's upper bound, the best blocks plus the sinks and the recent window are selected, and attention runs
//! exactly over those keys. The selection is total-ordered (higher bound first, lower block on a tie) and each row is
//! bit-identical to a dense decode step over the same selected blocks.
#![forbid(unsafe_code)]

use jllm_formats::javamath;
use jllm_kv::summary;
use jllm_kv::{KvSparse, PagedSequence};

use super::attention::AttnOpts;
use super::kernels::half_fast;
use super::paged::PagedKv;
use super::paged_kernels::{gather_keys, gather_values};
use super::storage::CpuKvStorage;
use crate::pool::ThreadPool;
use crate::vector;

#[derive(Default)]
struct SparseScratch {
    bound: Vec<f32>,
    qe: Vec<f32>,
    sc: Vec<f32>,
    kt: Vec<f32>,
    vt: Vec<f32>,
}

/// Rows `pos .. pos + n - 1` one at a time, each attending the blocks its own position selects (or densely while the
/// context fits the budget).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attention_sparse_rows(kv: &mut PagedKv, pool: &ThreadPool, layer: usize, n: usize, pos: usize, q: &[f32], att: &mut [f32], opts: &AttnOpts<'_>) {
    let b = kv.b;
    let q_dim = kv.g.q_dim;
    let budget = kv.sparse.budget(b as i32) as usize;
    let mut scratches: Vec<SparseScratch> = (0..kv.g.kv_heads).map(|_| SparseScratch::default()).collect();
    for t in 0..n {
        let p = pos + t;
        if p / b + 1 > budget {
            sparse_row(kv, layer, p, q, t * q_dim, att, t * q_dim, opts, &mut scratches);
        } else {
            let q1 = q[t * q_dim..(t + 1) * q_dim].to_vec();
            let mut a1 = vec![0f32; q_dim];
            kv.attention_dense(pool, layer, 1, p, &q1, &mut a1, opts);
            att[t * q_dim..(t + 1) * q_dim].copy_from_slice(&a1);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sparse_row(
    kv: &mut PagedKv,
    layer: usize,
    p: usize,
    q: &[f32],
    qo: usize,
    att: &mut [f32],
    ao: usize,
    opts: &AttnOpts<'_>,
    scratches: &mut [SparseScratch],
) {
    kv.sparse_rows += 1;
    let b = kv.b;
    let pairs = kv.pairs;
    let hd = kv.g.head_dim;
    let group = kv.g.group;
    let kv_heads = kv.g.kv_heads;
    let sparse = kv.sparse;
    let record = kv.record_selection;
    let mut recorded: Vec<Vec<u32>> = if record { vec![Vec::new(); kv_heads] } else { Vec::new() };
    {
        let st = kv.cpu();
        let seq: &PagedSequence = &kv.seq;
        for g in 0..kv_heads {
            let sel = sparse_head(st, seq, &mut scratches[g], layer, g, p, hd, b, pairs, group, sparse, q, qo, att, ao, opts.scale, opts.softcap);
            if record {
                recorded[g] = sel;
            }
        }
    }
    if record {
        kv.last_selection = Some(recorded);
    }
}

/// One kv head `g` of the sparse row at `p`: select blocks, gather and attend exactly over them. Returns the selected
/// logical block numbers when `record` is requested (the caller passes the selection out through `recorded`).
#[allow(clippy::too_many_arguments)]
fn sparse_head(
    st: &CpuKvStorage,
    seq: &PagedSequence,
    s: &mut SparseScratch,
    layer: usize,
    g: usize,
    p: usize,
    hd: usize,
    b: usize,
    pairs: usize,
    group: usize,
    sparse: KvSparse,
    q: &[f32],
    qo: usize,
    att: &mut [f32],
    ao: usize,
    scale: f32,
    softcap: f32,
) -> Vec<u32> {
    let n_blocks = p / b + 1;
    let sink = sparse.sink_blocks(b as i32) as usize;
    let win = sparse.window_blocks(b as i32) as usize;
    let cand1 = n_blocks - win;
    let m = cand1 - sink;
    let k_sel = sparse.blocks as usize;
    let n_sel = sink + k_sel + win;
    let keys = (n_sel - 1) * b + (p % b + 1);
    let kpad = n_sel * b;
    if s.bound.len() < m {
        s.bound.resize(m, 0.0);
    }
    if s.qe.len() < group * 2 * pairs {
        s.qe.resize(group * 2 * pairs, 0.0);
    }
    if s.sc.len() < group * kpad {
        s.sc.resize(group * kpad, 0.0);
    }
    if s.kt.len() < hd * b {
        s.kt.resize(hd * b, 0.0);
        s.vt.resize(hd * b, 0.0);
    }
    // 1. the group's queries split into even and odd channels, the summary's packing order
    for r in 0..group {
        let qb = qo + (g * group + r) * hd;
        for pp in 0..pairs {
            s.qe[(r * 2) * pairs + pp] = q[qb + 2 * pp];
            s.qe[(r * 2 + 1) * pairs + pp] = if 2 * pp + 1 < hd { q[qb + 2 * pp + 1] } else { 0.0 };
        }
    }
    // 2. the upper bound of each candidate block (largest over the group's heads)
    let sum_base = st.sum_base(layer);
    for j in 0..m {
        let id = seq.block(sink + j);
        let blk = st.blk(id);
        let sb = sum_base + g * 2 * pairs * 4;
        let mut best = f32::NEG_INFINITY;
        for r in 0..group {
            let qb = r * 2 * pairs;
            // eight-lane accumulators and the butterfly sum of the Java 8-lane kernel; a scalar tail of two sums per pair
            let mut acc = [0f32; 8];
            let mut pp = 0usize;
            while pp + 8 <= pairs {
                for l in 0..8 {
                    let at = pp + l;
                    let lo = blk.rd::<u32>(sb + at * 4);
                    let hi = blk.rd::<u32>(sb + (pairs + at) * 4);
                    let e = s.qe[qb + at];
                    let o = s.qe[qb + pairs + at];
                    let lo_e = half_fast((lo & 0xFFFF) as u16);
                    let hi_e = half_fast((hi & 0xFFFF) as u16);
                    let lo_o = half_fast((lo >> 16) as u16);
                    let hi_o = half_fast((hi >> 16) as u16);
                    acc[l] = (acc[l] + javamath::max(e * lo_e, e * hi_e)) + javamath::max(o * lo_o, o * hi_o);
                }
                pp += 8;
            }
            let mut sum = vector::lane_sum8(acc);
            for pp in pp..pairs {
                let lo = blk.rd::<u32>(sb + pp * 4);
                let hi = blk.rd::<u32>(sb + (pairs + pp) * 4);
                let e = s.qe[qb + pp];
                let o = s.qe[qb + pairs + pp];
                let lo_e = half_fast((lo & 0xFFFF) as u16);
                let hi_e = half_fast((hi & 0xFFFF) as u16);
                let lo_o = half_fast((lo >> 16) as u16);
                let hi_o = half_fast((hi >> 16) as u16);
                sum += javamath::max(e * lo_e, e * hi_e);
                sum += javamath::max(o * lo_o, o * hi_o);
            }
            best = javamath::max(best, sum);
        }
        s.bound[j] = best;
    }
    let top = summary::top(&s.bound[..m], sink as u32, m, k_sel);
    let mut sel: Vec<u32> = Vec::with_capacity(n_sel);
    for j in 0..sink {
        sel.push(j as u32);
    }
    sel.extend_from_slice(&top);
    for j in cand1..n_blocks {
        sel.push(j as u32);
    }
    debug_assert_eq!(sel.len(), n_sel);
    // 3. exact attention over the selected keys: scores, softmax, values
    for mi in 0..n_sel {
        let block = seq.block(sel[mi] as usize);
        gather_keys(st, layer, block, g, &mut s.kt[..hd * b]);
        let kt = &s.kt[..hd * b];
        for r in 0..group {
            let qb = qo + (g * group + r) * hd;
            let qr = &q[qb..qb + hd];
            let out = &mut s.sc[r * kpad + mi * b..r * kpad + (mi + 1) * b];
            for v in 0..b {
                let mut acc = 0f32;
                for i in 0..hd {
                    acc = kt[i * b + v].mul_add(qr[i], acc);
                }
                out[v] = acc * scale;
            }
        }
    }
    let fast = vector::fastmath();
    for r in 0..group {
        let o = r * kpad;
        let row = &mut s.sc[o..o + keys];
        if softcap > 0.0 {
            if fast {
                vector::softcap_fast(row, softcap);
            } else {
                for x in row.iter_mut() {
                    *x = (((*x / softcap) as f64).tanh() as f32) * softcap;
                }
            }
        }
        let mut max = f32::NEG_INFINITY;
        for &x in row.iter() {
            max = javamath::max(max, x);
        }
        let sum = vector::softmax_exp_with(row, max, fast);
        vector::scale(row, 1.0 / sum);
        let a = ao + (g * group + r) * hd;
        att[a..a + hd].fill(0.0);
    }
    for mi in 0..n_sel {
        let block = seq.block(sel[mi] as usize);
        gather_values(st, layer, block, g, &mut s.vt[..b * hd]);
        let rows = if mi == n_sel - 1 { p % b + 1 } else { b };
        let vt = &s.vt[..b * hd];
        for r in 0..group {
            let a = ao + (g * group + r) * hd;
            let out = &mut att[a..a + hd];
            let so = r * kpad + mi * b;
            for t in 0..rows {
                let w = s.sc[so + t];
                let vrow = &vt[t * hd..(t + 1) * hd];
                for e in 0..hd {
                    out[e] = vrow[e].mul_add(w, out[e]);
                }
            }
        }
    }
    sel
}

