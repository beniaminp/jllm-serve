//! Port of `cpu/PagedKv.java`: the CPU attention over a block table (`backend.kv-paged`, docs/24).
//!
//! The paged cache has the same `format()` and the same saved bytes as the flat [`KvCache`](super::KvCache). Its dense
//! kernels either use the shared tiled / decode kernels of [`attention`](super::attention) through [`KvRows`] (whose
//! expand functions gather from blocks by `seq.block(p / B), p % B`) or, for a plain decode step, read the f32 / f16 / q8
//! block memory in place with [`paged_kernels`](super::paged_kernels). Both compute the same FMA chains in the same order
//! as the flat cache, so a paged cache is bit for bit the flat one.
//!
//! Sparse block attention (docs/27) lives in [`super::sparse`].
#![forbid(unsafe_code)]

use std::io::{Read, Write};
use std::sync::Arc;

use jllm_base::{Error, Result};
use jllm_formats::javamath;
use jllm_kv::{KvDtype, KvStorage, q4};

use super::attention::{AttnOpts, KvRows, attention_decode};
use super::kernels::widen_halves;
use super::paged_kernels::{accumulate_block, score_block};
use super::storage::CpuKvStorage;
use super::{CHUNK, Geom, HeadShape, round_up};
use crate::pool::ThreadPool;
use crate::vector;

const IO_ROWS: usize = 256;

pub(crate) fn cpu_of(st: &Arc<dyn KvStorage>) -> &CpuKvStorage {
    st.as_any()
        .and_then(|a| a.downcast_ref::<CpuKvStorage>())
        .expect("PagedKv was built over a CpuKvStorage")
}

fn truncated(e: std::io::Error) -> Error {
    if e.kind() == std::io::ErrorKind::UnexpectedEof {
        Error::Io(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "the saved cache file is truncated"))
    } else {
        Error::Io(e)
    }
}

/// The paged cache of one sequence: a block table in a [`jllm_kv::KvPool`] over a [`CpuKvStorage`].
pub struct PagedKv {
    pub(crate) g: Geom,
    pub(crate) st: Arc<dyn KvStorage>,
    pub(crate) seq: jllm_kv::PagedSequence,
    pub(crate) dtype: KvDtype,
    /// Positions per block (Java `B`).
    pub(crate) b: usize,
    /// Packed channel pairs of a key summary.
    pub(crate) pairs: usize,
    /// Sparse decode attention configuration (`KvSparse.OFF` unless the pool keeps summaries).
    pub(crate) sparse: jllm_kv::KvSparse,
    /// Decode f32/f16/q8 straight from the blocks (off with `JLLM_CPU_PAGED_GATHER=true`).
    direct: bool,
    decode_scores: Vec<f32>,
    block_scores: Vec<f32>,
    /// Set for tests and studies: record the selected logical blocks of each kv head.
    pub(crate) record_selection: bool,
    pub(crate) last_selection: Option<Vec<Vec<u32>>>,
    pub(crate) sparse_rows: u64,
}

impl PagedKv {
    /// Builds the paged view over `st` and the sequence `seq` (which must have been created from the same pool).
    pub fn new(layers: usize, shape: HeadShape, ctx: usize, st: Arc<dyn KvStorage>, seq: jllm_kv::PagedSequence) -> Result<PagedKv> {
        let g = Geom::new(layers, shape, ctx);
        let cpu = st
            .as_any()
            .and_then(|a| a.downcast_ref::<CpuKvStorage>())
            .ok_or_else(|| Error::invalid("the paged CPU cache needs a CpuKvStorage"))?;
        let dtype = cpu.dtype;
        let b = cpu.b;
        let pairs = cpu.pairs;
        let sparse = if cpu.summaries { jllm_kv::KvSparse::get() } else { jllm_kv::KvSparse::OFF };
        let gather = std::env::var("JLLM_CPU_PAGED_GATHER").is_ok_and(|v| v.eq_ignore_ascii_case("true"));
        let direct = b % (2 * vector::LANES) == 0 && !gather;
        if b < 16 || !b.is_power_of_two() || b % vector::LANES != 0 {
            eprintln!("warning: block size {b} is small for the paged vector kernels");
        }
        let kv = PagedKv {
            g,
            st,
            seq,
            dtype,
            b,
            pairs,
            sparse,
            direct,
            decode_scores: Vec::new(),
            block_scores: Vec::new(),
            record_selection: false,
            last_selection: None,
            sparse_rows: 0,
        };
        // the fields above come from the storage; keep the compile-time link to CpuKvStorage
        let _ = kv.cpu();
        Ok(kv)
    }

    /// The CPU storage behind the pool.
    pub fn cpu(&self) -> &CpuKvStorage {
        cpu_of(&self.st)
    }

    pub fn geom(&self) -> &Geom {
        &self.g
    }

    pub fn seq(&self) -> &jllm_kv::PagedSequence {
        &self.seq
    }

    pub fn seq_mut(&mut self) -> &mut jllm_kv::PagedSequence {
        &mut self.seq
    }

    pub fn storage(&self) -> &Arc<dyn KvStorage> {
        &self.st
    }

    pub fn stored_type(&self) -> KvDtype {
        self.dtype
    }

    /// For tests and studies (docs/27): record the logical blocks each kv head selected in the last sparse row.
    pub fn record_sparse_selection(&mut self) {
        self.record_selection = true;
    }

    /// The blocks the last sparse row attended per kv head, if [`PagedKv::record_sparse_selection`] was called.
    pub fn last_sparse_selection(&self) -> Option<&[Vec<u32>]> {
        self.last_selection.as_deref()
    }

    /// Rows attended sparsely so far (a counter for tests and studies).
    pub fn sparse_rows(&self) -> u64 {
        self.sparse_rows
    }

    pub fn rotated_keys(&self) -> bool {
        self.cpu().rotate
    }

    /// The saved-cache layout string, identical to the flat cache's (`"q8 rot layers=2 kvDim=..."`).
    pub fn format(&self) -> String {
        let mut s = self.dtype.to_string();
        if self.cpu().rotate {
            s.push_str(" rot");
        }
        format!("{s} layers={} kvDim={} headDim={}", self.g.layers, self.g.kv_dim, self.g.head_dim)
    }

    /// Stores rows `[pos, pos + n)` of `layer` and refreshes the summaries of the touched sparse blocks.
    pub fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32], n: usize) {
        let kvd = self.g.kv_dim;
        let b = self.b;
        assert!(k.len() >= n * kvd && v.len() >= n * kvd);
        let st = self.cpu();
        for t in 0..n {
            let s = pos + t;
            let block = self.seq.block(s / b);
            st.store_row(layer, block, s % b, k, v, t * kvd);
        }
        if self.sparse.layer(layer as i32) {
            let end = pos + n;
            let mut j = pos / b;
            while j * b < end {
                let block = self.seq.block(j);
                let rows = b.min(end - j * b);
                st.update_summary(layer, block, rows);
                j += 1;
            }
        }
    }

    /// Writes positions `[0, n)` of every layer in the canonical saved layout (same bytes as `KvCache::write`).
    pub fn write(&self, n: usize, out: &mut dyn Write) -> Result<()> {
        assert!(n <= self.g.ctx);
        let b = self.b;
        let mut buf = Vec::with_capacity(IO_ROWS * 2 * self.dtype.row_bytes(self.g.kv_dim, self.g.kv_heads));
        let rb = self.dtype.row_bytes(self.g.kv_dim, self.g.kv_heads);
        for layer in 0..self.g.layers {
            let mut s0 = 0;
            while s0 < n {
                buf.clear();
                let s1 = n.min(s0 + IO_ROWS);
                for s in s0..s1 {
                    let block = self.seq.block(s / b);
                    self.cpu().put_row_bytes(layer, block, s % b, false, &mut buf);
                    self.cpu().put_row_bytes(layer, block, s % b, true, &mut buf);
                }
                debug_assert_eq!(buf.len(), (s1 - s0) * 2 * rb);
                out.write_all(&buf)?;
                s0 = s1;
            }
        }
        Ok(())
    }

    /// Reads positions `[0, n)` of what [`PagedKv::write`] wrote for `stored >= n` positions, skipping the rest of
    /// each layer.
    pub fn read_prefix(&mut self, n: usize, stored: usize, input: &mut dyn Read) -> Result<()> {
        if n > self.g.ctx {
            return Err(Error::Io(std::io::Error::other(format!(
                "the saved cache holds {n} positions, the context is {}",
                self.g.ctx
            ))));
        }
        if n > stored {
            return Err(Error::invalid(format!("{n} positions requested, {stored} saved")));
        }
        let b = self.b;
        let rb = self.dtype.row_bytes(self.g.kv_dim, self.g.kv_heads);
        let mut buf = vec![0u8; IO_ROWS * 2 * rb];
        for layer in 0..self.g.layers {
            let mut s0 = 0;
            while s0 < n {
                let m = (n - s0).min(IO_ROWS);
                input.read_exact(&mut buf[..m * 2 * rb]).map_err(truncated)?;
                for r in 0..m {
                    let s = s0 + r;
                    let block = self.seq.block(s / b);
                    let t = s % b;
                    let ko = r * 2 * rb;
                    self.cpu().set_row_bytes(layer, block, t, false, &buf[ko..ko + rb]);
                    self.cpu().set_row_bytes(layer, block, t, true, &buf[ko + rb..ko + 2 * rb]);
                    if self.sparse.layer(layer as i32) {
                        self.cpu().merge_summary_row(layer, block, t);
                    }
                }
                s0 += IO_ROWS;
            }
            jllm_model::backend::skip_state(input, (stored - n) as u64 * 2 * rb as u64)?;
        }
        Ok(())
    }

    pub fn read(&mut self, n: usize, input: &mut dyn Read) -> Result<()> {
        self.read_prefix(n, n, input)
    }

    /// Causal / windowed / chunked / sink-aware attention for rows `[pos, pos + n)`. `q` and `att` are `[n][q_dim]`.
    pub fn attention(&mut self, pool: &ThreadPool, layer: usize, n: usize, pos: usize, q: &[f32], att: &mut [f32], opts: &AttnOpts<'_>) {
        let hd = self.g.head_dim;
        let q_dim = self.g.q_dim;
        let rotated: Vec<f32>;
        let (q, opts) = if self.cpu().rotate {
            let len = n * q_dim;
            let mut rot = q[..len].to_vec();
            for c in rot.chunks_exact_mut(hd) {
                q4::rotate(c, 0, hd);
            }
            rotated = rot;
            let mut o = *opts;
            o.scale /= q4::block(hd) as f32;
            (&rotated[..], o)
        } else {
            (q, *opts)
        };
        if self.sparse.layer(layer as i32)
            && opts.window <= 0
            && opts.chunk <= 0
            && opts.sinks.is_none()
            && n < jllm_kv::sparse::MAX_ROWS
            && self.g.vectorized()
            && ((pos + n - 1) / self.b + 1) as i32 > self.sparse.budget(self.b as i32)
        {
            super::sparse::attention_sparse_rows(self, pool, layer, n, pos, q, att, &opts);
            return;
        }
        self.attention_dense(pool, layer, n, pos, q, att, &opts);
    }

    pub(crate) fn attention_dense(&mut self, pool: &ThreadPool, layer: usize, n: usize, pos: usize, q: &[f32], att: &mut [f32], opts: &AttnOpts<'_>) {
        if n == 1 && self.direct && self.g.vectorized() && !opts.special_call() {
            self.attention_decode_direct(pool, layer, pos, q, att, opts);
            return;
        }
        let mut ds = std::mem::take(&mut self.decode_scores);
        if n == 1 && self.g.vectorized() && self.g.kv_heads < pool.threads() {
            attention_decode(self, pool, &mut ds, layer, pos, q, att, opts);
        } else {
            super::attention::attention_tiled(self, pool, layer, n, pos, q, att, opts);
        }
        self.decode_scores = ds;
    }

    /// Decode (`n == 1`) straight from the blocks without gathering: the scores of a block's `B` keys are the same
    /// per-key FMA chains as [`score_block`], the outputs the ascending-key chains of [`accumulate_block`].
    fn attention_decode_direct(&mut self, pool: &ThreadPool, layer: usize, pos: usize, q: &[f32], att: &mut [f32], opts: &AttnOpts<'_>) {
        let _ = pool;
        let g = &self.g;
        let (hd, group, kv_heads, b) = (g.head_dim, g.group, g.kv_heads, self.b);
        let heads = kv_heads * group;
        let len = pos + 1;
        let first = opts.first_key(len);
        let span = round_up(len, b);
        let mut block_scores = std::mem::take(&mut self.block_scores);
        if block_scores.len() < heads * span {
            block_scores = vec![0f32; (heads * span).max(block_scores.len() * 2)];
        }
        block_scores[..heads * span].fill(0f32);
        let blk0 = first / b;
        let blk1 = len.div_ceil(b);
        let mapped = self.seq.blocks();
        assert!(blk1 <= mapped, "position {pos} is past the sequence's blocks ({} < {blk1})", mapped);
        for gi in 0..kv_heads {
            let head0 = gi * group;
            for blk in blk0..blk1 {
                let block = self.seq.block(blk);
                for r in 0..group {
                    let h = head0 + r;
                    let qo = h * hd;
                    score_block(
                        self.cpu(),
                        layer,
                        block,
                        gi,
                        &q[qo..qo + hd],
                        &mut block_scores[h * span + blk * b..h * span + blk * b + b],
                        opts.scale,
                    );
                }
            }
        }
        let fast = vector::fastmath();
        for h in 0..heads {
            let o = h * span;
            let row = &mut block_scores[o + first..o + len];
            if opts.softcap > 0.0 {
                if fast {
                    vector::softcap_fast(row, opts.softcap);
                } else {
                    for x in row.iter_mut() {
                        *x = (((*x / opts.softcap) as f64).tanh() as f32) * opts.softcap;
                    }
                }
            }
            let sink = opts.sinks.map(|s| s[h]);
            let mut max = sink.unwrap_or(f32::NEG_INFINITY);
            for &x in row.iter() {
                max = javamath::max(max, x);
            }
            let sum = vector::softmax_exp_with(row, max, fast);
            let inv = match sink {
                None => 1.0 / sum,
                Some(s) => 1.0 / (sum + ((s - max) as f64).exp() as f32),
            };
            vector::scale(row, inv);
            att[h * hd..(h + 1) * hd].fill(0.0);
        }
        // Outputs: each (kv head, query head of its group) adds its blocks' value rows in ascending key order.
        let sc = &block_scores[..heads * span];
        for gi in 0..kv_heads {
            for r in 0..group {
                let h = gi * group + r;
                let out = &mut att[h * hd..(h + 1) * hd];
                for blk in blk0..blk1 {
                    let lo = first.max(blk * b);
                    let hi = len.min((blk + 1) * b);
                    let block = self.seq.block(blk);
                    accumulate_block(
                        self.cpu(),
                        layer,
                        block,
                        gi,
                        0,
                        hd,
                        sc,
                        h * span + blk * b,
                        lo - blk * b,
                        hi - blk * b,
                        out,
                    );
                }
            }
        }
        self.block_scores = block_scores;
    }

    pub fn vectorized(&self) -> bool {
        self.g.vectorized()
    }
}

impl AttnOpts<'_> {
    /// True when the plain direct decode kernel cannot express the call (sinks / chunked attention).
    fn special_call(&self) -> bool {
        self.sinks.is_some() || self.chunk > 0
    }
}

impl KvRows for PagedKv {
    fn geom(&self) -> &Geom {
        &self.g
    }

    fn expand_keys(&self, layer: usize, g: usize, c0: usize, c1: usize, dst: &mut [f32]) {
        let hd = self.g.head_dim;
        let b = self.b;
        let kb = self.cpu().base(layer);
        let mapped = self.seq.blocks();
        let n = (c1 - c0) * hd * CHUNK;
        dst[..n].fill(0.0);
        for c in c0..c1 {
            let o = (c - c0) * hd * CHUNK;
            let s_base = c * CHUNK;
            let end = s_base + CHUNK;
            let mut s = s_base;
            while s < end {
                let j = s / b;
                if j >= mapped {
                    break; // keys past the sequence: their scores are never read
                }
                let r = s % b;
                let run = (b - r).min(end - s);
                let block = self.seq.block(j);
                let blk = self.cpu().blk(block);
                let col = s - s_base;
                match self.dtype {
                    KvDtype::F32 => {
                        for i in 0..hd {
                            let off = kb + ((g * hd + i) * b + r) * 4;
                            dst[o + i * CHUNK + col..o + i * CHUNK + col + run].copy_from_slice(blk.slice::<f32>(off, run));
                        }
                    }
                    KvDtype::F16 => {
                        for i in 0..hd {
                            let off = kb + ((g * hd + i) * b + r) * 2;
                            widen_halves(blk.slice::<u16>(off, run), &mut dst[o + i * CHUNK + col..o + i * CHUNK + col + run]);
                        }
                    }
                    _ => {
                        let sc = blk.slice::<f32>(kb + self.cpu().k_scale_off + (g * b + r) * 4, run);
                        for i in 0..hd {
                            let off = kb + (g * hd + i) * b + r;
                            let d = &mut dst[o + i * CHUNK + col..o + i * CHUNK + col + run];
                            for ((x, &q), &s) in d.iter_mut().zip(blk.slice::<i8>(off, run)).zip(sc) {
                                *x = f32::from(q) * s;
                            }
                        }
                    }
                }
                s += run;
            }
        }
    }

    fn expand_values(&self, layer: usize, g: usize, s0: usize, s1: usize, i0: usize, i1: usize, dst: &mut [f32]) {
        let hd = self.g.head_dim;
        let kv_dim = self.g.kv_dim;
        let kv_heads = self.g.kv_heads;
        let b = self.b;
        let vb = self.cpu().base(layer) + self.cpu().k_bytes;
        let w = i1 - i0;
        let mapped = self.seq.blocks();
        for s in s0..s1 {
            let d = &mut dst[(s - s0) * w..(s - s0 + 1) * w];
            let j = s / b;
            if j >= mapped {
                d.fill(0.0);
                continue;
            }
            let t = s % b;
            let block = self.seq.block(j);
            let blk = self.cpu().blk(block);
            match self.dtype {
                KvDtype::F32 => {
                    let off = vb + (t * kv_dim + g * hd + i0) * 4;
                    d.copy_from_slice(blk.slice::<f32>(off, w));
                }
                KvDtype::F16 => {
                    let off = vb + (t * kv_dim + g * hd + i0) * 2;
                    widen_halves(blk.slice::<u16>(off, w), d);
                }
                _ => {
                    let sc = blk.rd::<f32>(vb + self.cpu().v_scale_off + (t * kv_heads + g) * 4);
                    let off = vb + (t * kv_dim + g * hd + i0);
                    for (x, &q) in d.iter_mut().zip(blk.slice::<i8>(off, w)) {
                        *x = f32::from(q) * sc;
                    }
                }
            }
        }
    }

    fn expand(&self, layer: usize, values: bool, s: usize, ko: usize, dst: &mut [f32]) {
        let hd = self.g.head_dim;
        let g = ko / hd;
        let block = self.seq.block(s / self.b);
        let t = s % self.b;
        for i in 0..hd {
            dst[i] = if values {
                self.cpu().value_value(layer, block, g, i, t)
            } else {
                self.cpu().key_value(layer, block, g, i, t)
            };
        }
    }
}
