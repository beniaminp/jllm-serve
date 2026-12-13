//! The tiled prefill / decode attention of `KvCache.java`, generic over the storage layout ([`KvRows`]).
//!
//! The work is split into tiles of one kv head and up to [`MAX_TILE`] consecutive tokens (fewer when their score rows over
//! the `pos + n` keys would exceed [`SCORE_BUDGET`]), which serve `tile * group` query heads. Each block of K chunks is read
//! (or expanded to f32) once per tile and scored against four query rows at a time; the softmax runs per row and
//! normalizes the probabilities in place; each block of V rows is read once per tile and added to four rows' outputs at a
//! time. Decode ([`attention_decode`]) is the same arithmetic in three parallel phases for models with fewer kv heads
//! than threads. A head size that is not whole vectors takes `attention_tiled_simple`, one key at a time.
//!
//! Every score is the same chain of FMAs over the head elements and every output element adds the keys in ascending
//! order, whichever kernel computes it, so prefill and decode are bit-identical (tested), and equal to Java's with the
//! same 8-lane softmax sum (`vector.rs`).
//!
//! The tile tasks are compiled twice, for AVX2 + FMA (picked at run time) and for the baseline, like the kernels of
//! `vector.rs`: same source, same bits.

use jllm_formats::javamath;

use super::kernels::{Scratch, SharedOut, accumulate, add_row, score_chunk};
use super::{CHUNK, Geom, KEY_BLOCK, MAX_TILE, SCORE_BUDGET, round_up};
use crate::pool::ThreadPool;
use crate::vector;

/// What the kernels need from a cache layout: Java's abstract methods of `KvCache`. Implemented by the flat caches of this
/// module; the paged cache (package C5) implements it over its blocks.
///
/// Key layout of the "in place" f32 arrays: `[kv_heads][chunks][head_dim][CHUNK]` (a vector load holds one head element
/// of consecutive keys); value layout `[ctx][kv_dim]`.
pub trait KvRows: Sync {
    fn geom(&self) -> &Geom;

    /// Whether some keys of a query come from exact rows besides the stored ones (q4's recent window, see
    /// [`KvRows::exact_from`]).
    fn exact_rows(&self) -> bool {
        false
    }

    /// The f32 transposed K chunks of `layer` when they can be read in place, else `None`.
    fn keys_in_place(&self, _layer: usize) -> Option<&[f32]> {
        None
    }

    /// The f32 V rows (`[ctx][kv_dim]`) of `layer` when they can be read in place, else `None`.
    fn values_in_place(&self, _layer: usize) -> Option<&[f32]> {
        None
    }

    /// Expands the K chunks `[c0, c1)` of kv head `g` to f32, `[head_dim][CHUNK]` each, into `dst` (at least
    /// `(c1 - c0) * head_dim * CHUNK` floats).
    fn expand_keys(&self, layer: usize, g: usize, c0: usize, c1: usize, dst: &mut [f32]);

    /// Expands elements `[i0, i1)` (whole vectors) of the V rows `[s0, s1)` of kv head `g` to f32, `i1 - i0` per row, into
    /// `dst`.
    fn expand_values(&self, layer: usize, g: usize, s0: usize, s1: usize, i0: usize, i1: usize, dst: &mut [f32]);

    /// Expands the `head_dim` values of kv head slice `ko` (`g * head_dim`) of row `s` into `dst`.
    fn expand(&self, layer: usize, values: bool, s: usize, ko: usize, dst: &mut [f32]);

    /// With [`KvRows::exact_rows`]: the first key that a query at position `p` reads from [`KvRows::exact_row`] rather than
    /// from the stored rows (the keys `[exact_from(p), p]` are exact); `p + 1` when there is none.
    fn exact_from(&self, _layer: usize, p: usize) -> usize {
        p + 1
    }

    /// With [`KvRows::exact_rows`]: the exact (q4: rotated K, f16) row of key `s`, kv head `g`.
    fn exact_row(&self, _layer: usize, _values: bool, _s: usize, _g: usize, _dst: &mut [f32]) {
        unreachable!("this cache has no exact rows")
    }
}

/// The per-call options of an attention call.
///
/// * `window`: sliding-window length in tokens, `<= 0` = full causal attention;
/// * `chunk`: chunked attention (Llama 4): a query at position `p` sees only the keys `[p / chunk * chunk, p]`, `<= 0` = off;
/// * `sinks`: one learned logit per query head joins the softmax with a zero value (gpt-oss), `None` = off;
/// * `scale`: multiplier of `q.k`; `softcap`: `tanh(s / cap) * cap` on the scaled score, 0 = off.
#[derive(Clone, Copy, Debug)]
pub struct AttnOpts<'a> {
    pub window: i32,
    pub chunk: i32,
    pub sinks: Option<&'a [f32]>,
    pub scale: f32,
    pub softcap: f32,
}

impl<'a> AttnOpts<'a> {
    pub fn new(window: i32, scale: f32, softcap: f32) -> Self {
        AttnOpts { window, chunk: 0, sinks: None, scale, softcap }
    }

    pub fn with_chunk(mut self, chunk: i32) -> Self {
        self.chunk = chunk;
        self
    }

    pub fn with_sinks(mut self, sinks: Option<&'a [f32]>) -> Self {
        self.sinks = sinks;
        self
    }

    /// First key a query with `len` keys in its past (position `len - 1`) sees: window and chunk (`firstKey`).
    #[inline(always)]
    pub fn first_key(&self, len: usize) -> usize {
        let first = if self.window > 0 { len.saturating_sub(self.window as usize) } else { 0 };
        if self.chunk > 0 { first.max((len - 1) / self.chunk as usize * self.chunk as usize) } else { first }
    }
}

/// `1 / sum` of the softmax over the scaled scores `sc` (numerators left in place), with the sink logit of query head
/// `head` in the denominator when the call has sinks (`softmaxInv`). Without sinks that is `1 / softmax(...)`.
#[inline(always)]
fn softmax_inv(sc: &mut [f32], softcap: f32, head: usize, sinks: Option<&[f32]>, fast: bool) -> f32 {
    if softcap > 0.0 && fast {
        vector::softcap_fast(sc, softcap);
    }
    let sink = sinks.map(|s| s[head]);
    let mut max = sink.unwrap_or(f32::NEG_INFINITY);
    for &x in sc.iter() {
        max = javamath::max(max, x);
    }
    let sum = vector::softmax_exp_with(sc, max, fast);
    match sink {
        None => 1.0 / sum,
        Some(s) => 1.0 / (sum + ((s - max) as f64).exp() as f32),
    }
}

/// Java's `(float) Math.tanh(x / cap) * cap` (the scalar soft cap of the non-fast-math path).
#[inline(always)]
fn cap_slow(x: f32, cap: f32) -> f32 {
    (((x / cap) as f64).tanh() as f32) * cap
}

#[cfg(target_arch = "x86_64")]
fn fast_cpu() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

/// `fn $name(c, i0, i1)` that runs `$imp` compiled with AVX2 + FMA when the CPU has them, else for the baseline target.
macro_rules! task {
    ($name:ident, $imp:ident, $ctx:ty) => {
        fn $name(c: &$ctx, i0: usize, i1: usize) {
            #[cfg(target_arch = "x86_64")]
            if fast_cpu() {
                #[target_feature(enable = "avx2,fma")]
                unsafe fn avx(c: &$ctx, i0: usize, i1: usize) {
                    $imp(c, i0, i1)
                }
                // SAFETY: AVX2 and FMA were detected on this CPU.
                return unsafe { avx(c, i0, i1) };
            }
            $imp(c, i0, i1)
        }
    };
}

/// Picks the kernel: a one-token call with fewer kv heads than threads takes the three-phase decode kernel (with as many
/// kv heads as threads the tiled kernel is already balanced and keeps a head's work on one core), everything else the
/// tiled one. `decode_scores` is the decode score matrix kept between calls.
#[allow(clippy::too_many_arguments)]
pub fn attend(rows: &dyn KvRows, pool: &ThreadPool, decode_scores: &mut Vec<f32>, layer: usize, n: usize, pos: usize, q: &[f32], att: &mut [f32], o: &AttnOpts) {
    let g = rows.geom();
    if n == 1 && g.vectorized() && g.kv_heads < pool.threads() {
        attention_decode(rows, pool, decode_scores, layer, pos, q, att, o);
    } else {
        attention_tiled(rows, pool, layer, n, pos, q, att, o);
    }
}

// ------------------------------------------------------------------------------------------------ tiled

struct TiledCtx<'a> {
    rows: &'a dyn KvRows,
    g: &'a Geom,
    layer: usize,
    n: usize,
    pos: usize,
    q: &'a [f32],
    att: SharedOut,
    o: &'a AttnOpts<'a>,
    tile: usize,
    tiles: usize,
    span: usize,
    blk_off: usize,
    scratch_len: usize,
    k_in: Option<&'a [f32]>,
    v_in: Option<&'a [f32]>,
    exact_rows: bool,
    capped: bool,
    fast: bool,
}

/// The tiled kernel for every (kv head, token tile) pair of the chunk (`attentionTiled`). `q` and `att` are
/// `[n][q_dim]`, positions `[pos, pos + n)`.
#[allow(clippy::too_many_arguments)]
pub fn attention_tiled(rows: &dyn KvRows, pool: &ThreadPool, layer: usize, n: usize, pos: usize, q: &[f32], att: &mut [f32], o: &AttnOpts) {
    let g = rows.geom();
    assert!(q.len() >= n * g.q_dim && att.len() >= n * g.q_dim, "q / att shorter than n * q_dim");
    assert!(pos + n <= g.ctx, "positions up to {} exceed the context {}", pos + n, g.ctx);
    if n == 0 {
        return;
    }
    if !g.vectorized() {
        return attention_tiled_simple(rows, pool, layer, n, pos, q, att, o);
    }
    let hd = g.head_dim;
    // tiles are sized by the keys this chunk sees, not by the context: at a 32 K context a fixed budget left one token per
    // tile, so every K / V row was expanded and read once per token instead of once per tile
    let span = round_up(pos + n, CHUNK); // score row stride: whole chunks
    // ... but at least two tasks per thread, so that wide machines with few kv heads stay busy
    let min_tiles = (2 * pool.threads()).div_ceil(g.kv_heads);
    let tile = 1.max(MAX_TILE.min(n.div_ceil(min_tiles)).min(n.min(SCORE_BUDGET / (g.group * span))));
    let tiles = n.div_ceil(tile);
    let blk_off = tile * g.group * span; // one block of K chunks or V rows, f32
    let row_off = blk_off + KEY_BLOCK * hd; // one exact K or V row (exact rows)
    let exact_rows = rows.exact_rows();
    let scratch_len = row_off + if exact_rows { hd } else { 0 };
    let fast = vector::fastmath();
    let ctx = TiledCtx {
        rows,
        g,
        layer,
        n,
        pos,
        q,
        att: SharedOut::new(att),
        o,
        tile,
        tiles,
        span,
        blk_off,
        scratch_len,
        k_in: rows.keys_in_place(layer),
        v_in: rows.values_in_place(layer),
        exact_rows,
        capped: o.softcap > 0.0 && !fast,
        fast,
    };
    // later tiles see more keys: hand them out first so the tail of the job is made of the light ones
    pool.for_range_fine(g.kv_heads * tiles, 1, |i0, i1| run_tiles(&ctx, i0, i1));
}

task!(run_tiles, tiles_imp, TiledCtx<'_>);

#[inline(always)]
fn tiles_imp(c: &TiledCtx, i0: usize, i1: usize) {
    let g = c.g;
    let (hd, group, kv_heads, kvd) = (g.head_dim, g.group, g.kv_heads, g.kv_dim);
    let (layer, span, scale) = (c.layer, c.span, c.o.scale);
    let mut guard = Scratch::take(c.scratch_len);
    let (scores, rest) = guard[..c.scratch_len].split_at_mut(c.blk_off);
    let (blk, rowbuf) = rest.split_at_mut(KEY_BLOCK * hd);
    let tg = c.tile * group;
    let mut rq = vec![0usize; tg]; // query offset of each row (token t, head h) of the tile
    let mut lo = vec![0usize; tg]; // its first visible key
    let mut hi = vec![0usize; tg]; // one past its last visible key
    let mut ex = vec![0usize; tg]; // its first exact key (exact rows), else hi
    for i in i0..i1 {
        let gi = i % kv_heads;
        let t0 = (c.tiles - 1 - i / kv_heads) * c.tile;
        let t1 = c.n.min(t0 + c.tile);
        let ko = gi * hd;
        let nrows = (t1 - t0) * group;
        for t in t0..t1 {
            let len = c.pos + t + 1;
            let first = c.o.first_key(len);
            let exact = if c.exact_rows { first.max(c.rows.exact_from(layer, len - 1)) } else { len };
            for h in 0..group {
                let r = (t - t0) * group + h;
                rq[r] = t * g.q_dim + (gi * group + h) * hd;
                lo[r] = first;
                hi[r] = len;
                ex[r] = exact;
            }
        }
        let s_min = lo[0] / CHUNK * CHUNK;
        let s_max = hi[nrows - 1];
        let mut e_min = s_max; // the first key that some row reads exactly
        let mut q_max = s_max; // one past the last key that some row reads from the stored rows
        if c.exact_rows {
            q_max = 0;
            for r in 0..nrows {
                e_min = e_min.min(ex[r]);
                q_max = q_max.max(ex[r]);
            }
        }

        // scores: scores[r * span + s] for the chunks holding visible keys of every row (others are ignored)
        let mut b0 = s_min;
        while b0 < s_max {
            let b1 = s_max.min(b0 + KEY_BLOCK);
            let (k_arr, k_base): (&[f32], usize) = match c.k_in {
                Some(k) => (k, g.key_chunk(gi, b0 / CHUNK)),
                None => {
                    c.rows.expand_keys(layer, gi, b0 / CHUNK, b1.div_ceil(CHUNK), blk);
                    (&*blk, 0)
                }
            };
            let mut c0 = b0;
            while c0 < b1 {
                let cb = k_base + (c0 - b0) * hd;
                let kc = &k_arr[cb..cb + hd * CHUNK];
                let c1 = c0 + CHUNK;
                let vis = |r: usize| lo[r] < c1 && hi[r] > c0;
                let mut r = 0;
                while r < nrows {
                    if !vis(r) {
                        r += 1;
                    } else if r + 3 < nrows && vis(r + 1) && vis(r + 2) && vis(r + 3) {
                        let out = score_chunk::<4>(kc, hd, c.q, [rq[r], rq[r + 1], rq[r + 2], rq[r + 3]], scale);
                        for (k, row) in out.iter().enumerate() {
                            scores[(r + k) * span + c0..(r + k) * span + c0 + CHUNK].copy_from_slice(row);
                        }
                        r += 4;
                    } else if r + 1 < nrows && vis(r + 1) {
                        let out = score_chunk::<2>(kc, hd, c.q, [rq[r], rq[r + 1]], scale);
                        for (k, row) in out.iter().enumerate() {
                            scores[(r + k) * span + c0..(r + k) * span + c0 + CHUNK].copy_from_slice(row);
                        }
                        r += 2;
                    } else {
                        let out = score_chunk::<1>(kc, hd, c.q, [rq[r]], scale);
                        scores[r * span + c0..r * span + c0 + CHUNK].copy_from_slice(&out[0]);
                        r += 1;
                    }
                }
                c0 += CHUNK;
            }
            b0 += KEY_BLOCK;
        }
        // exact keys: their scores replace the ones just computed from the stored rows
        for s in e_min..s_max {
            c.rows.exact_row(layer, false, s, gi, &mut rowbuf[..hd]);
            for r in 0..nrows {
                if s >= ex[r] && s < hi[r] {
                    scores[r * span + s] = vector::dot(&c.q[rq[r]..rq[r] + hd], &rowbuf[..hd]) * scale;
                }
            }
        }
        for r in 0..nrows {
            let o = r * span;
            if c.capped {
                for s in lo[r]..hi[r] {
                    scores[o + s] = cap_slow(scores[o + s], c.o.softcap);
                }
            }
            let row = &mut scores[o + lo[r]..o + hi[r]];
            let inv = softmax_inv(row, c.o.softcap, gi * group + r % group, c.o.sinks, c.fast);
            vector::scale(row, inv); // probabilities, used by every output vector
            // SAFETY: row `r` of this tile is this task's own (tile x head pairs partition the output).
            unsafe { c.att.slice_mut(rq[r], hd) }.fill(0.0);
        }

        // outputs: att[row] += p(row, s) * v[s], ascending s, accumulated in registers within a block; the stored rows up
        // to ex[row], then the exact ones
        let mut b0 = s_min;
        while b0 < q_max {
            let b1 = q_max.min(b0 + KEY_BLOCK);
            let (v_arr, v_base, v_stride): (&[f32], usize, usize) = match c.v_in {
                Some(v) => (v, b0 * kvd + ko, kvd),
                None => {
                    c.rows.expand_values(layer, gi, b0, b1, 0, hd, blk);
                    (&*blk, 0, hd)
                }
            };
            let mut r = 0;
            while r + 3 < nrows {
                accumulate4(scores, span, r, &lo, &ex, b0, b1, v_arr, v_base, v_stride, &c.att, &rq, hd);
                r += 4;
            }
            while r < nrows {
                accumulate::<1>(scores, [r * span], lo[r].max(b0), ex[r].min(b1), b0, v_arr, v_base, v_stride, &c.att, [rq[r]], hd);
                r += 1;
            }
            b0 += KEY_BLOCK;
        }
        for s in e_min..s_max {
            c.rows.exact_row(layer, true, s, gi, &mut rowbuf[..hd]);
            for r in 0..nrows {
                if s >= ex[r] && s < hi[r] {
                    // SAFETY: this task's own output row.
                    add_row(scores[r * span + s], &rowbuf[..hd], unsafe { c.att.slice_mut(rq[r], hd) });
                }
            }
        }
    }
}

/// Rows `r .. r+3`: their keys of block `[b0, b1)` added to their outputs (`sc` holds the normalized probabilities). The
/// keys all four see run together (four rows share each V load); the others row by row. Each output element sees the same
/// FMAs in ascending key order either way.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn accumulate4(sc: &[f32], span: usize, r: usize, lo: &[usize], hi: &[usize], b0: usize, b1: usize, v: &[f32], v_base: usize, v_stride: usize, att: &SharedOut, rq: &[usize], hd: usize) {
    let a = b0.max(lo[r].max(lo[r + 1]).max(lo[r + 2].max(lo[r + 3])));
    let b = b1.min(hi[r].min(hi[r + 1]).min(hi[r + 2].min(hi[r + 3])));
    if a >= b {
        // nothing in common in this block (rare: near the diagonal or a window edge)
        for k in 0..4 {
            accumulate::<1>(sc, [(r + k) * span], lo[r + k].max(b0), hi[r + k].min(b1), b0, v, v_base, v_stride, att, [rq[r + k]], hd);
        }
        return;
    }
    for k in 0..4 {
        // keys before the common range
        accumulate::<1>(sc, [(r + k) * span], lo[r + k].max(b0), a, b0, v, v_base, v_stride, att, [rq[r + k]], hd);
    }
    accumulate::<4>(
        sc,
        [r * span, (r + 1) * span, (r + 2) * span, (r + 3) * span],
        a,
        b,
        b0,
        v,
        v_base,
        v_stride,
        att,
        [rq[r], rq[r + 1], rq[r + 2], rq[r + 3]],
        hd,
    );
    for k in 0..4 {
        // keys after it
        accumulate::<1>(sc, [(r + k) * span], b, hi[r + k].min(b1), b0, v, v_base, v_stride, att, [rq[r + k]], hd);
    }
}

// ------------------------------------------------------------------------------------------------ tiled, simple

struct SimpleCtx<'a> {
    rows: &'a dyn KvRows,
    g: &'a Geom,
    layer: usize,
    n: usize,
    pos: usize,
    q: &'a [f32],
    att: SharedOut,
    o: &'a AttnOpts<'a>,
    tile: usize,
    tiles: usize,
    span: usize,
    scratch_len: usize,
    exact_rows: bool,
    fast: bool,
}

/// The tile loop one key at a time over expanded rows: used when `head_dim` is not a multiple of the vector length.
#[allow(clippy::too_many_arguments)]
fn attention_tiled_simple(rows: &dyn KvRows, pool: &ThreadPool, layer: usize, n: usize, pos: usize, q: &[f32], att: &mut [f32], o: &AttnOpts) {
    let g = rows.geom();
    let hd = g.head_dim;
    let span = pos + n;
    let tile = 1.max(MAX_TILE.min(n.min(SCORE_BUDGET / (g.group * span))));
    let tiles = n.div_ceil(tile);
    let exact_rows = rows.exact_rows();
    let scratch_len = tile * g.group * span + 3 * hd + tile * g.group;
    let ctx = SimpleCtx { rows, g, layer, n, pos, q, att: SharedOut::new(att), o, tile, tiles, span, scratch_len, exact_rows, fast: vector::fastmath() };
    pool.for_range_fine(g.kv_heads * tiles, 1, |i0, i1| run_simple(&ctx, i0, i1));
}

task!(run_simple, simple_imp, SimpleCtx<'_>);

#[inline(always)]
fn simple_imp(c: &SimpleCtx, i0: usize, i1: usize) {
    let g = c.g;
    let (hd, group, kv_heads) = (g.head_dim, g.group, g.kv_heads);
    let (layer, span, scale) = (c.layer, c.span, c.o.scale);
    let mut guard = Scratch::take(c.scratch_len);
    let (scores, rest) = guard[..c.scratch_len].split_at_mut(c.tile * group * span);
    let (k_row, rest) = rest.split_at_mut(hd);
    let (v_row, rest) = rest.split_at_mut(hd);
    let (inv, x_row) = rest.split_at_mut(c.tile * group);
    let x_row = &mut x_row[..hd]; // an exact row (exact rows)
    let capped = c.o.softcap > 0.0 && !c.fast;
    for i in i0..i1 {
        let gi = i % kv_heads;
        let t0 = (c.tiles - 1 - i / kv_heads) * c.tile;
        let t1 = c.n.min(t0 + c.tile);
        let ko = gi * hd;
        let s_min = c.o.first_key(c.pos + t0 + 1);
        let s_max = c.pos + t1;
        // scores: row (t - t0) * group + h holds the keys of query head gi * group + h of token t
        for s in s_min..s_max {
            c.rows.expand(layer, false, s, ko, k_row);
            if c.exact_rows {
                c.rows.exact_row(layer, false, s, gi, x_row);
            }
            for t in t0..t1 {
                let len = c.pos + t + 1;
                let first = c.o.first_key(len);
                if s < first || s >= len {
                    continue;
                }
                let qo = t * g.q_dim + gi * group * hd;
                let row = (t - t0) * group;
                let use_exact = c.exact_rows && s >= c.rows.exact_from(layer, len - 1);
                let kr: &[f32] = if use_exact { x_row } else { k_row };
                for h in 0..group {
                    let d = vector::dot(&c.q[qo + h * hd..qo + (h + 1) * hd], kr) * scale;
                    scores[(row + h) * span + s] = if capped { cap_slow(d, c.o.softcap) } else { d };
                }
            }
        }
        for t in t0..t1 {
            let len = c.pos + t + 1;
            let first = c.o.first_key(len);
            let qo = t * g.q_dim + gi * group * hd;
            for h in 0..group {
                let row = (t - t0) * group + h;
                let so = row * span;
                inv[row] = softmax_inv(&mut scores[so + first..so + len], c.o.softcap, gi * group + h, c.o.sinks, c.fast);
                // SAFETY: this (token, head) output row belongs to this task alone.
                unsafe { c.att.slice_mut(qo + h * hd, hd) }.fill(0.0);
            }
        }
        for s in s_min..s_max {
            c.rows.expand(layer, true, s, ko, v_row);
            if c.exact_rows {
                c.rows.exact_row(layer, true, s, gi, x_row);
            }
            for t in t0..t1 {
                let len = c.pos + t + 1;
                let first = c.o.first_key(len);
                if s < first || s >= len {
                    continue;
                }
                let qo = t * g.q_dim + gi * group * hd;
                let row = (t - t0) * group;
                let use_exact = c.exact_rows && s >= c.rows.exact_from(layer, len - 1);
                let vr: &[f32] = if use_exact { x_row } else { v_row };
                for h in 0..group {
                    // SAFETY: as above.
                    vector::axpy(scores[(row + h) * span + s] * inv[row + h], vr, unsafe { c.att.slice_mut(qo + h * hd, hd) });
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ decode

struct DecodeCtx<'a> {
    rows: &'a dyn KvRows,
    g: &'a Geom,
    layer: usize,
    q: &'a [f32],
    att: SharedOut,
    sc: SharedOut,
    o: &'a AttnOpts<'a>,
    first: usize,
    len: usize,
    span: usize,
    exact: usize,
    c0: usize,
    c1: usize,
    key_parts: usize,
    slice: usize,
    slices: usize,
    k_in: Option<&'a [f32]>,
    v_in: Option<&'a [f32]>,
    capped: bool,
    fast: bool,
}

/// Decode (`n == 1`) in three parallel phases, so that a model with few kv heads still keeps every thread busy: the scores
/// by (kv head, range of key chunks), the softmax by query head, the outputs by (kv head, slice of the head's elements).
/// Each score and each output element sees the same operations in the same order as in [`attention_tiled`], so decode and
/// prefill agree bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn attention_decode(rows: &dyn KvRows, pool: &ThreadPool, decode_scores: &mut Vec<f32>, layer: usize, pos: usize, q: &[f32], att: &mut [f32], o: &AttnOpts) {
    let g = rows.geom();
    let hd = g.head_dim;
    let fl = crate::vector::LANES;
    assert!(g.vectorized() && pos < g.ctx);
    let len = pos + 1;
    let first = o.first_key(len);
    let span = round_up(len, CHUNK);
    let heads = g.kv_heads * g.group;
    if decode_scores.len() < heads * span {
        let grow = (heads * round_up(g.ctx, CHUNK)).min(2 * heads * span);
        *decode_scores = vec![0f32; (heads * span).max(grow)];
    }
    let c0 = first / CHUNK;
    let c1 = span / CHUNK;
    let exact = if rows.exact_rows() { first.max(rows.exact_from(layer, pos)) } else { len }; // keys [exact, len) are read exactly
    let want = 2 * pool.threads();
    let key_parts = 1.max(want.div_ceil(g.kv_heads).min((c1 - c0) / 4)); // >= 4 chunks per task
    // output slices of whole vectors, at least two per task so the accumulation keeps several chains
    let slice = if hd.is_multiple_of(4 * fl) {
        4 * fl
    } else if hd.is_multiple_of(2 * fl) {
        2 * fl
    } else {
        fl
    };
    let fast = vector::fastmath();
    let c = DecodeCtx {
        rows,
        g,
        layer,
        q,
        att: SharedOut::new(att),
        sc: SharedOut::new(decode_scores),
        o,
        first,
        len,
        span,
        exact,
        c0,
        c1,
        key_parts,
        slice,
        slices: hd / slice,
        k_in: rows.keys_in_place(layer),
        v_in: rows.values_in_place(layer),
        capped: o.softcap > 0.0 && !fast,
        fast,
    };
    pool.for_range_fine(g.kv_heads * key_parts, 1, |i0, i1| decode_scores_task(&c, i0, i1));
    if exact < len {
        // their scores replace the ones computed from the stored rows (as in attention_tiled)
        pool.for_range_fine(g.kv_heads, 1, |g0, g1| decode_exact_task(&c, g0, g1));
    }
    pool.for_range_fine(heads, 1, |h0, h1| decode_softmax_task(&c, h0, h1));
    pool.for_range_fine(g.kv_heads * c.slices, 1, |i0, i1| decode_output_task(&c, i0, i1));
}

task!(decode_scores_task, decode_scores_imp, DecodeCtx<'_>);
task!(decode_exact_task, decode_exact_imp, DecodeCtx<'_>);
task!(decode_softmax_task, decode_softmax_imp, DecodeCtx<'_>);
task!(decode_output_task, decode_output_imp, DecodeCtx<'_>);

#[inline(always)]
fn decode_scores_imp(c: &DecodeCtx, i0: usize, i1: usize) {
    let g = c.g;
    let (hd, group, span) = (g.head_dim, g.group, c.span);
    let mut guard = Scratch::take(KEY_BLOCK * hd);
    let buf = &mut guard[..KEY_BLOCK * hd];
    for i in i0..i1 {
        let gi = i / c.key_parts;
        let part = i % c.key_parts;
        let pa = c.c0 + (c.c1 - c.c0) * part / c.key_parts;
        let pb = c.c0 + (c.c1 - c.c0) * (part + 1) / c.key_parts;
        let mut b0 = pa;
        while b0 < pb {
            let b1 = pb.min(b0 + KEY_BLOCK / CHUNK);
            let (k_arr, k_base): (&[f32], usize) = match c.k_in {
                Some(k) => (k, g.key_chunk(gi, b0)),
                None => {
                    c.rows.expand_keys(c.layer, gi, b0, b1, buf);
                    (&*buf, 0)
                }
            };
            for ch in b0..b1 {
                let cb = k_base + (ch - b0) * hd * CHUNK;
                let kc = &k_arr[cb..cb + hd * CHUNK];
                let row = gi * group;
                let mut r = 0;
                let put = |first_row: usize, out: &[[f32; CHUNK]]| {
                    for (k, s) in out.iter().enumerate() {
                        // SAFETY: tasks own disjoint (head, key range) parts of the score matrix.
                        unsafe { c.sc.slice_mut((first_row + k) * span + ch * CHUNK, CHUNK) }.copy_from_slice(s);
                    }
                };
                while r + 3 < group {
                    let qo = [(row + r) * hd, (row + r + 1) * hd, (row + r + 2) * hd, (row + r + 3) * hd];
                    put(row + r, &score_chunk::<4>(kc, hd, c.q, qo, c.o.scale));
                    r += 4;
                }
                while r + 1 < group {
                    put(row + r, &score_chunk::<2>(kc, hd, c.q, [(row + r) * hd, (row + r + 1) * hd], c.o.scale));
                    r += 2;
                }
                while r < group {
                    put(row + r, &score_chunk::<1>(kc, hd, c.q, [(row + r) * hd], c.o.scale));
                    r += 1;
                }
            }
            b0 += KEY_BLOCK / CHUNK;
        }
    }
}

#[inline(always)]
fn decode_exact_imp(c: &DecodeCtx, g0: usize, g1: usize) {
    let g = c.g;
    let hd = g.head_dim;
    let mut buf = vec![0f32; hd];
    for gi in g0..g1 {
        for s in c.exact..c.len {
            c.rows.exact_row(c.layer, false, s, gi, &mut buf);
            for h in gi * g.group..(gi + 1) * g.group {
                let d = vector::dot(&c.q[h * hd..(h + 1) * hd], &buf) * c.o.scale;
                // SAFETY: one task per kv head: these heads' score rows are this task's own.
                let cell = unsafe { c.sc.slice_mut(h * c.span + s, 1) };
                cell[0] = d;
            }
        }
    }
}

#[inline(always)]
fn decode_softmax_imp(c: &DecodeCtx, h0: usize, h1: usize) {
    let hd = c.g.head_dim;
    for h in h0..h1 {
        let o = h * c.span;
        // SAFETY: one task per query head: its score row and output row are this task's own.
        let row = unsafe { c.sc.slice_mut(o + c.first, c.len - c.first) };
        if c.capped {
            for x in row.iter_mut() {
                *x = cap_slow(*x, c.o.softcap);
            }
        }
        let inv = softmax_inv(row, c.o.softcap, h, c.o.sinks, c.fast);
        vector::scale(row, inv);
        // SAFETY: as above.
        unsafe { c.att.slice_mut(h * hd, hd) }.fill(0.0);
    }
}

#[inline(always)]
fn decode_output_imp(c: &DecodeCtx, i0: usize, i1: usize) {
    let g = c.g;
    let (hd, group, kvd, slice, span) = (g.head_dim, g.group, g.kv_dim, c.slice, c.span);
    let s_min = c.first / CHUNK * CHUNK;
    let mut guard = Scratch::take(KEY_BLOCK * slice + hd);
    let (buf, rowbuf) = guard[..KEY_BLOCK * slice + hd].split_at_mut(KEY_BLOCK * slice);
    // SAFETY: the scores are final after the softmax phase; this phase only reads them.
    let sc = unsafe { c.sc.slice(0, c.sc.len()) };
    for i in i0..i1 {
        let gi = i / c.slices;
        let e0 = (i % c.slices) * slice;
        let mut b0 = s_min;
        while b0 < c.exact {
            let b1 = c.exact.min(b0 + KEY_BLOCK);
            let (v_arr, v_base, v_stride): (&[f32], usize, usize) = match c.v_in {
                Some(v) => (v, b0 * kvd + gi * hd + e0, kvd),
                None => {
                    c.rows.expand_values(c.layer, gi, b0, b1, e0, e0 + slice, buf);
                    (&*buf, 0, slice)
                }
            };
            for r in 0..group {
                let h = gi * group + r;
                accumulate::<1>(sc, [h * span], c.first.max(b0), b1, b0, v_arr, v_base, v_stride, &c.att, [h * hd + e0], slice);
            }
            b0 += KEY_BLOCK;
        }
        for s in c.exact..c.len {
            c.rows.exact_row(c.layer, true, s, gi, rowbuf);
            for h in gi * group..(gi + 1) * group {
                // SAFETY: this (kv head, slice) of the output is this task's own.
                add_row(sc[h * span + s], &rowbuf[e0..e0 + slice], unsafe { c.att.slice_mut(h * hd + e0, slice) });
            }
        }
    }
}
