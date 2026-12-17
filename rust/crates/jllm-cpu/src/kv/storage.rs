//! Port of `cpu/CpuKvStorage.java`: the CPU backend's block memory, off the heap, as an implementation of
//! [`jllm_kv::KvStorage`] (the data side of a `KvPool`, K1).
//!
//! Slabs are allocated as the pool grows, each holding `slab_blocks` blocks (at most 1024, about 16 MB). A block holds
//! `B` positions of every layer, so copying a block (copy on write) is one memory copy:
//!
//! ```text
//! slab:   [block][layer][K region | V region | key summary]      block = slab index (id >> shift), (id & mask) within it
//! f32  K: f32 [kv_head][head_dim][B]       V: f32 [B][kv_dim]
//! f16  K: u16 [kv_head][head_dim][B]       V: u16 [B][kv_dim]
//! q8   K: i8  [kv_head][head_dim][B]       V: i8  [B][kv_dim]
//!      then K scales f32 [kv_head][B]      V scales f32 [B][kv_head]
//! ```
//!
//! The f16 regions differ from Java's, which packs two halves per `int` for its vector widening; here a loop over plain
//! `u16`s widens with the same arithmetic ([`half_fast`](super::kernels::half_fast)). The block layout is private to the
//! storage: spills and saved conversations use the canonical rows of [`KvStorage::save`], the same bytes as
//! [`KvCache::write`](super::KvCache::write).
//!
//! With sparse decode attention (`backend.kv-sparse`, docs/27) every layer of a block ends with a third region, the block's
//! *key summary*: per kv head the minimum then the maximum of each key channel over the block's rows, as halves rounded
//! outwards (`jllm_kv::summary`), two channels to a `u32` word: `u32 [kv_head][2][pairs]`. It is computed from the values
//! *as stored* (dequantized, and for rotated q8 in the rotated basis the queries are scored in), so the bound is on the
//! scores the attention would compute. A block copy copies it with the rows.
//!
//! The keys keep the transposed layout of the flat cache (a vector load holds one head element of consecutive keys), with
//! the block's `B` keys as the "chunk": the gather of the paged cache (package C5) puts `CHUNK / B` blocks' worth side by
//! side into the tile kernels' scratch, so every score and output is computed by the same operations as with the flat cache.
//! [`LinearView`] is that gather for a sequence whose block `i` holds positions `[i * B, (i + 1) * B)`. All byte offsets
//! are `usize` (a 1M-token cache of a real model is far beyond 2^31 bytes).
#![allow(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::RwLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::attention::KvRows;
use super::kernels::widen_halves;
use super::slab::Slab;
use super::{CHUNK, Geom, HeadShape};
use jllm_base::{Error, Result};
use jllm_formats::halves::{f16_to_f32, f32_to_f16};
use jllm_formats::javamath;
use jllm_kv::codec::{Format, KvBlockCodec};
use jllm_kv::{KvDtype, KvStorage, q4, summary};

const fn round64(x: usize) -> usize {
    (x + 63) & !63
}

/// A block's bytes, with bounds-checked typed access. The caller holds the block under the pool's protocol (private to the
/// writer, or published-immutable for readers).
#[derive(Clone, Copy)]
pub(crate) struct Blk {
    p: *mut u8,
    len: usize,
}

impl Blk {
    #[inline(always)]
    pub(crate) fn rd<T: Copy>(&self, off: usize) -> T {
        assert!(off + size_of::<T>() <= self.len);
        // SAFETY: in range (asserted); offsets of the layout are aligned for their type (every region starts on 64 bytes and
        // elements are indexed by their size); the memory is initialized (zero-filled slabs).
        unsafe { (self.p.add(off) as *const T).read() }
    }

    /// `n` consecutive `T`s at byte offset `off`, as a slice.
    #[inline(always)]
    pub(crate) fn slice<T: Copy>(&self, off: usize, n: usize) -> &[T] {
        assert!(off + n * size_of::<T>() <= self.len && off.is_multiple_of(align_of::<T>()));
        // SAFETY: in range and aligned (asserted); initialized memory; nobody writes it while the reader holds the block
        // (the pool's protocol), and the slice is used inside one call.
        unsafe { std::slice::from_raw_parts(self.p.add(off) as *const T, n) }
    }

    #[inline(always)]
    pub(crate) fn wr<T: Copy>(&self, off: usize, v: T) {
        assert!(off + size_of::<T>() <= self.len);
        // SAFETY: as `rd`; exclusive by the pool's protocol (this block is private to the writer).
        unsafe { (self.p.add(off) as *mut T).write(v) }
    }
}

struct Out<'a> {
    buf: &'a mut [u8],
    at: usize,
}

impl Out<'_> {
    fn put(&mut self, b: &[u8]) {
        self.buf[self.at..self.at + b.len()].copy_from_slice(b);
        self.at += b.len();
    }
}

struct In<'a> {
    buf: &'a [u8],
    at: usize,
}

impl In<'_> {
    fn get<const N: usize>(&mut self) -> [u8; N] {
        let r = self.buf[self.at..self.at + N].try_into().unwrap();
        self.at += N;
        r
    }
}

struct Cold {
    hot_slabs: usize,
    dir: Option<PathBuf>,
}

/// The CPU backend's block memory. See the module comment for the layout.
pub struct CpuKvStorage {
    pub dtype: KvDtype,
    pub layers: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub kv_dim: usize,
    /// Positions per block.
    pub b: usize,
    /// Packed element pairs per head (the key summary).
    pub pairs: usize,
    pub k_bytes: usize,
    pub v_bytes: usize,
    /// Where the scales start inside the K / V region (q8).
    pub k_scale_off: usize,
    pub v_scale_off: usize,
    /// Sparse decode attention: every layer of a block carries its key summary after the V region.
    pub summaries: bool,
    /// Bytes of one layer's key summary (0 without `summaries`).
    pub sum_bytes: usize,
    pub layer_bytes: usize,
    pub block_bytes: usize,
    /// q8 with Hadamard-rotated keys (`backend.kv-q8-rotate`): `store_row` rotates a key head before it is quantized.
    pub rotate: bool,
    slab_shift: u32,
    slab_mask: u32,
    slab_bytes: usize,
    slabs: RwLock<Vec<Slab>>,
    cold: RwLock<Cold>,
    hot_count: AtomicUsize,
    cold_count: AtomicUsize,
}

impl CpuKvStorage {
    /// Plain storage (no summaries, unrotated q8).
    pub fn new(dtype: KvDtype, layers: usize, a: HeadShape, block_tokens: usize) -> Result<CpuKvStorage> {
        Self::with_options(dtype, layers, a, block_tokens, false, false)
    }

    pub fn with_options(dtype: KvDtype, layers: usize, a: HeadShape, block_tokens: usize, rotate_q8: bool, summaries: bool) -> Result<CpuKvStorage> {
        if dtype == KvDtype::Q4 {
            return Err(Error::invalid("the paged CPU cache has no q4 blocks yet"));
        }
        if block_tokens < 16 || !block_tokens.is_power_of_two() {
            return Err(Error::invalid(format!("backend.kv-block must be a power of two of at least 16, got {block_tokens}")));
        }
        let (kvh, hd, kvd, b) = (a.kv_heads, a.head_dim, a.kv_dim(), block_tokens);
        let pairs = hd.div_ceil(2);
        let (k_bytes, v_bytes, k_scale_off, v_scale_off) = match dtype {
            KvDtype::F32 => (round64(kvh * hd * b * 4), round64(b * kvd * 4), 0, 0),
            KvDtype::F16 => (round64(kvh * hd * b * 2), round64(b * kvd * 2), 0, 0),
            _ => {
                let (ks, vs) = (round64(kvh * hd * b), round64(b * kvd));
                (ks + round64(kvh * b * 4), vs + round64(b * kvh * 4), ks, vs)
            }
        };
        let sum_bytes = if summaries { round64(kvh * 2 * pairs * 4) } else { 0 };
        let layer_bytes = k_bytes + v_bytes + sum_bytes;
        let block_bytes = layer_bytes * layers;
        let per_slab = 1usize.max(1024usize.min((16 << 20) / block_bytes));
        let shift = per_slab.ilog2();
        Ok(CpuKvStorage {
            dtype,
            layers,
            kv_heads: kvh,
            head_dim: hd,
            kv_dim: kvd,
            b,
            pairs,
            k_bytes,
            v_bytes,
            k_scale_off,
            v_scale_off,
            summaries,
            sum_bytes,
            layer_bytes,
            block_bytes,
            rotate: rotate_q8 && dtype == KvDtype::Q8 && q4::supports(hd),
            slab_shift: shift,
            slab_mask: (1u32 << shift) - 1,
            slab_bytes: (1usize << shift) * block_bytes + 64, // padding: a 16-byte load at the last byte stays inside
            slabs: RwLock::new(Vec::new()),
            cold: RwLock::new(Cold { hot_slabs: usize::MAX, dir: None }),
            hot_count: AtomicUsize::new(0),
            cold_count: AtomicUsize::new(0),
        })
    }

    /// Keeps at most `hot_bytes` of slabs in the process's own memory: the slabs past that many are memory-mapped files in
    /// `dir` (unlinked at once: they live as long as the mapping), so the operating system pages them between RAM and the
    /// SSD. The blocks in them are read and written exactly like the others (same code, same bytes), so results do not
    /// change. Call before the first block is handed out.
    pub fn set_hot_budget(&self, hot_bytes: u64, dir: &Path) -> Result<()> {
        if !self.slabs.read().unwrap_or_else(|e| e.into_inner()).is_empty() {
            return Err(Error::invalid("the hot budget must be set before the pool grows"));
        }
        let mut c = self.cold.write().unwrap_or_else(|e| e.into_inner());
        c.hot_slabs = (hot_bytes / self.slab_bytes.max(1) as u64).min(i32::MAX as u64) as usize;
        c.dir = Some(dir.to_path_buf());
        Ok(())
    }

    /// Slabs in the process's memory and slabs that are mapped files (the SSD tier), for the console.
    pub fn slab_counts(&self) -> (usize, usize) {
        (self.hot_count.load(Ordering::Relaxed), self.cold_count.load(Ordering::Relaxed))
    }

    /// Bytes of one slab.
    pub fn slab_bytes(&self) -> usize {
        self.slab_bytes
    }

    /// Whether block `block` is addressable (a slab covers it).
    pub fn has_block(&self, block: u32) -> bool {
        ((block >> self.slab_shift) as usize) < self.slabs.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// The start of block `block` (`block_bytes` bytes). The pointer stays valid until [`KvStorage::close`] / drop: slabs do
    /// not move. It may only be dereferenced under the pool's protocol (the caller holds a reference to the block; writes
    /// only into a block private to the writer).
    pub fn block_ptr(&self, block: u32) -> *mut u8 {
        let slabs = self.slabs.read().unwrap_or_else(|e| e.into_inner());
        let s = slabs.get((block >> self.slab_shift) as usize).unwrap_or_else(|| panic!("block {block} is not addressable (grow first)"));
        // SAFETY: `(block & mask) * block_bytes + block_bytes <= slab_bytes`.
        unsafe { s.ptr().add((block & self.slab_mask) as usize * self.block_bytes) }
    }

    pub(crate) fn blk(&self, block: u32) -> Blk {
        Blk { p: self.block_ptr(block), len: self.block_bytes }
    }

    /// Offset of `layer`'s K region of a block; the V region follows at [`CpuKvStorage::k_bytes`].
    pub fn base(&self, layer: usize) -> usize {
        layer * self.layer_bytes
    }

    /// Offset of `layer`'s key summary of a block.
    pub fn sum_base(&self, layer: usize) -> usize {
        self.base(layer) + self.k_bytes + self.v_bytes
    }

    // ---------------------------------------------------------------------- key summaries (sparse decode attention)

    /// Recomputes the key summary of `layer` of `block` from its first `rows` rows: per kv head and channel the minimum and
    /// the maximum of the stored (dequantized) values, rounded outwards to halves. Exact whatever was in the block before
    /// (a rewind, a copy-on-write copy), so the bound is as tight as the rows that are valid.
    pub fn update_summary(&self, layer: usize, block: u32, rows: usize) {
        if !self.summaries || rows == 0 {
            return;
        }
        let blk = self.blk(block);
        let kb = self.base(layer);
        let sb = self.sum_base(layer);
        let mut sc = vec![0f32; if self.dtype == KvDtype::Q8 { rows } else { 0 }];
        for g in 0..self.kv_heads {
            for (t, s) in sc.iter_mut().enumerate() {
                *s = blk.rd::<f32>(kb + self.k_scale_off + (g * self.b + t) * 4);
            }
            for p in 0..self.pairs {
                let (mut lo_word, mut hi_word) = (0u32, 0u32);
                for h in 0..2 {
                    let i = 2 * p + h;
                    let (mut lo, mut hi) = (0f32, 0f32);
                    if i < self.head_dim {
                        lo = f32::INFINITY;
                        hi = f32::NEG_INFINITY;
                        for t in 0..rows {
                            let x = match self.dtype {
                                KvDtype::F32 => blk.rd::<f32>(kb + ((g * self.head_dim + i) * self.b + t) * 4),
                                KvDtype::F16 => f16_to_f32(blk.rd::<u16>(kb + ((g * self.head_dim + i) * self.b + t) * 2)),
                                _ => f32::from(blk.rd::<i8>(kb + (g * self.head_dim + i) * self.b + t)) * sc[t],
                            };
                            lo = javamath::min(lo, x);
                            hi = javamath::max(hi, x);
                        }
                    }
                    lo_word |= u32::from(summary::down(lo)) << (16 * h);
                    hi_word |= u32::from(summary::up(hi)) << (16 * h);
                }
                blk.wr(sb + ((g * 2) * self.pairs + p) * 4, lo_word);
                blk.wr(sb + ((g * 2 + 1) * self.pairs + p) * 4, hi_word);
            }
        }
    }

    /// The summary of `layer` of `block` grown by row `t` (a fresh summary for `t == 0`); used while rows are read in one by
    /// one.
    pub fn merge_summary_row(&self, layer: usize, block: u32, t: usize) {
        if !self.summaries {
            return;
        }
        if t == 0 {
            self.update_summary(layer, block, 1);
            return;
        }
        let blk = self.blk(block);
        let sb = self.sum_base(layer);
        for g in 0..self.kv_heads {
            for p in 0..self.pairs {
                let lat = sb + ((g * 2) * self.pairs + p) * 4;
                let hat = sb + ((g * 2 + 1) * self.pairs + p) * 4;
                let mut lo_word: u32 = blk.rd(lat);
                let mut hi_word: u32 = blk.rd(hat);
                for h in 0..2 {
                    let i = 2 * p + h;
                    if i >= self.head_dim {
                        continue;
                    }
                    let x = self.key_value(layer, block, g, i, t);
                    let lo = f16_to_f32((lo_word >> (16 * h)) as u16);
                    let hi = f16_to_f32((hi_word >> (16 * h)) as u16);
                    if x < lo {
                        lo_word = with_half(lo_word, h, summary::down(x));
                    }
                    if x > hi {
                        hi_word = with_half(hi_word, h, summary::up(x));
                    }
                }
                blk.wr(lat, lo_word);
                blk.wr(hat, hi_word);
            }
        }
    }

    // ---------------------------------------------------------------------- element access (scalar: stores, spills, saved caches)

    /// Byte offset (inside the layer's K region) of key element `i` of kv head `g` at row `t`.
    #[inline]
    pub fn key_offset(&self, g: usize, i: usize, t: usize) -> usize {
        let ix = (g * self.head_dim + i) * self.b + t;
        match self.dtype {
            KvDtype::F32 => ix * 4,
            KvDtype::F16 => ix * 2,
            _ => ix,
        }
    }

    /// Byte offset (inside the layer's V region) of element `e` of row `t`.
    #[inline]
    pub fn value_offset(&self, t: usize, e: usize) -> usize {
        let ix = t * self.kv_dim + e;
        match self.dtype {
            KvDtype::F32 => ix * 4,
            KvDtype::F16 => ix * 2,
            _ => ix,
        }
    }

    /// The stored key element (dequantized) of kv head `g`, channel `i`, row `t` of a block.
    pub fn key_value(&self, layer: usize, block: u32, g: usize, i: usize, t: usize) -> f32 {
        let blk = self.blk(block);
        let kb = self.base(layer);
        let off = kb + self.key_offset(g, i, t);
        match self.dtype {
            KvDtype::F32 => blk.rd::<f32>(off),
            KvDtype::F16 => f16_to_f32(blk.rd::<u16>(off)),
            _ => f32::from(blk.rd::<i8>(off)) * blk.rd::<f32>(kb + self.k_scale_off + (g * self.b + t) * 4),
        }
    }

    /// The stored value element (dequantized) of kv head `g`, channel `i`, row `t` of a block.
    pub fn value_value(&self, layer: usize, block: u32, g: usize, i: usize, t: usize) -> f32 {
        let blk = self.blk(block);
        let vb = self.base(layer) + self.k_bytes;
        let off = vb + self.value_offset(t, g * self.head_dim + i);
        match self.dtype {
            KvDtype::F32 => blk.rd::<f32>(off),
            KvDtype::F16 => f16_to_f32(blk.rd::<u16>(off)),
            _ => f32::from(blk.rd::<i8>(off)) * blk.rd::<f32>(vb + self.v_scale_off + (t * self.kv_heads + g) * 4),
        }
    }

    /// Stores row `t` of block `block`, layer `layer`: the `kv_dim` floats `k[src ..]` / `v[src ..]`.
    pub fn store_row(&self, layer: usize, block: u32, t: usize, k: &[f32], v: &[f32], src: usize) {
        let blk = self.blk(block);
        let kb = self.base(layer);
        let vb = kb + self.k_bytes;
        let (hd, kvd, kvh, bb) = (self.head_dim, self.kv_dim, self.kv_heads, self.b);
        match self.dtype {
            KvDtype::F32 => {
                for g in 0..kvh {
                    for i in 0..hd {
                        blk.wr(kb + self.key_offset(g, i, t), k[src + g * hd + i]);
                    }
                }
                for e in 0..kvd {
                    blk.wr(vb + self.value_offset(t, e), v[src + e]);
                }
            }
            KvDtype::F16 => {
                for g in 0..kvh {
                    for i in 0..hd {
                        blk.wr(kb + self.key_offset(g, i, t), f32_to_f16(k[src + g * hd + i]));
                    }
                }
                for e in 0..kvd {
                    blk.wr(vb + self.value_offset(t, e), f32_to_f16(v[src + e]));
                }
            }
            _ => {
                let mut row = vec![0f32; if self.rotate { hd } else { 0 }];
                for g in 0..kvh {
                    let o = src + g * hd;
                    let kx: &[f32] = if self.rotate {
                        // the key row as the attention reads it: rotated, then quantized (as KvCache's Q8.store)
                        row.copy_from_slice(&k[o..o + hd]);
                        q4::rotate(&mut row, 0, hd);
                        &row
                    } else {
                        &k[o..o + hd]
                    };
                    let ks = KvDtype::q8_scale(max_abs(kx));
                    blk.wr(kb + self.k_scale_off + (g * bb + t) * 4, ks);
                    for i in 0..hd {
                        blk.wr(kb + (g * hd + i) * bb + t, KvDtype::q8(kx[i], ks));
                    }
                    let vs = KvDtype::q8_scale(max_abs(&v[o..o + hd]));
                    blk.wr(vb + self.v_scale_off + (t * kvh + g) * 4, vs);
                    for i in 0..hd {
                        blk.wr(vb + t * kvd + g * hd + i, KvDtype::q8(v[o + i], vs));
                    }
                }
            }
        }
    }

    /// Puts one row (K or V) of block position `t` in the saved-cache layout: values as stored, then (q8) the scales.
    fn put_row(&self, layer: usize, blk: Blk, t: usize, values: bool, out: &mut Out) {
        let kb = self.base(layer);
        let rb = if values { kb + self.k_bytes } else { kb };
        let (hd, kvh) = (self.head_dim, self.kv_heads);
        for g in 0..kvh {
            for i in 0..hd {
                let off = rb + if values { self.value_offset(t, g * hd + i) } else { self.key_offset(g, i, t) };
                match self.dtype {
                    KvDtype::F32 => out.put(&blk.rd::<f32>(off).to_le_bytes()),
                    KvDtype::F16 => out.put(&blk.rd::<u16>(off).to_le_bytes()),
                    _ => out.put(&[blk.rd::<u8>(off)]),
                }
            }
        }
        if self.dtype == KvDtype::Q8 {
            for g in 0..kvh {
                let so = if values { rb + self.v_scale_off + (t * kvh + g) * 4 } else { rb + self.k_scale_off + (g * self.b + t) * 4 };
                out.put(&blk.rd::<f32>(so).to_le_bytes());
            }
        }
    }

    /// Reads what [`CpuKvStorage::put_row`] wrote.
    fn get_row(&self, layer: usize, blk: Blk, t: usize, values: bool, inp: &mut In) {
        let kb = self.base(layer);
        let rb = if values { kb + self.k_bytes } else { kb };
        let (hd, kvh) = (self.head_dim, self.kv_heads);
        for g in 0..kvh {
            for i in 0..hd {
                let off = rb + if values { self.value_offset(t, g * hd + i) } else { self.key_offset(g, i, t) };
                match self.dtype {
                    KvDtype::F32 => blk.wr(off, f32::from_le_bytes(inp.get())),
                    KvDtype::F16 => blk.wr(off, u16::from_le_bytes(inp.get())),
                    _ => blk.wr(off, inp.get::<1>()[0]),
                }
            }
        }
        if self.dtype == KvDtype::Q8 {
            for g in 0..kvh {
                let so = if values { rb + self.v_scale_off + (t * kvh + g) * 4 } else { rb + self.k_scale_off + (g * self.b + t) * 4 };
                blk.wr(so, f32::from_le_bytes(inp.get()));
            }
        }
    }

    /// The head shape's geometry of a flat view of `blocks` blocks (see [`LinearView`]).
    pub fn view(&self, blocks: usize) -> LinearView<'_> {
        LinearView::new(self, blocks)
    }

    /// Appends one stored row (K or V) of block `block`, position `t` inside it, in the canonical saved-cache layout
    /// (the same bytes as `KvCache.write`). Used by the paged cache's save.
    pub(crate) fn put_row_bytes(&self, layer: usize, block: u32, t: usize, values: bool, out: &mut Vec<u8>) {
        let blk = self.blk(block);
        let rb = self.dtype.row_bytes(self.kv_dim, self.kv_heads);
        let mut tmp = vec![0u8; rb];
        let at = {
            let mut o = Out { buf: &mut tmp, at: 0 };
            self.put_row(layer, blk, t, values, &mut o);
            o.at
        };
        out.extend_from_slice(&tmp[..at]);
    }

    /// Reads one row in the layout of [`CpuKvStorage::put_row_bytes`].
    pub(crate) fn set_row_bytes(&self, layer: usize, block: u32, t: usize, values: bool, src: &[u8]) {
        let blk = self.blk(block);
        let mut inp = In { buf: src, at: 0 };
        self.get_row(layer, blk, t, values, &mut inp);
    }

    /// The packed summary words of kv head `g` of `layer` in `block`: all minima, then all maxima
    /// (two channels per `u32`: channel `2p` in the low half, `2p + 1` in the high half).
    pub fn summary_words(&self, layer: usize, block: u32, g: usize) -> (Vec<u32>, Vec<u32>) {
        let blk = self.blk(block);
        let sb = self.sum_base(layer) + g * 2 * self.pairs * 4;
        let lo = (0..self.pairs).map(|p| blk.rd::<u32>(sb + p * 4)).collect();
        let hi = (0..self.pairs).map(|p| blk.rd::<u32>(sb + (self.pairs + p) * 4)).collect();
        (lo, hi)
    }
}

fn max_abs(x: &[f32]) -> f32 {
    let mut m = 0f32;
    for &v in x {
        m = javamath::max(m, v.abs());
    }
    m
}

/// `word` with its half `h` (0 = low) replaced.
fn with_half(word: u32, h: usize, bits: u16) -> u32 {
    (word & !(0xFFFF << (16 * h))) | (u32::from(bits) << (16 * h))
}

impl KvStorage for CpuKvStorage {
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn block_tokens(&self) -> usize {
        self.b
    }

    fn spill_bytes(&self) -> usize {
        self.layers * self.b * 2 * self.dtype.row_bytes(self.kv_dim, self.kv_heads)
    }

    fn resident_bytes(&self) -> u64 {
        self.block_bytes as u64
    }

    fn grow(&self, blocks: usize) {
        if blocks == 0 {
            return;
        }
        let need = ((blocks - 1) >> self.slab_shift) + 1;
        if self.slabs.read().unwrap_or_else(|e| e.into_inner()).len() >= need {
            return;
        }
        let mut slabs = self.slabs.write().unwrap_or_else(|e| e.into_inner());
        let cold = self.cold.read().unwrap_or_else(|e| e.into_inner());
        while slabs.len() < need {
            let slab = match (&cold.dir, slabs.len() >= cold.hot_slabs) {
                (Some(dir), true) => match Slab::mapped(self.slab_bytes, dir) {
                    Ok(s) => {
                        self.cold_count.fetch_add(1, Ordering::Relaxed);
                        s
                    }
                    Err(e) => {
                        eprintln!("warning: no memory-mapped KV slab in {} ({e}), using memory", dir.display());
                        self.hot_count.fetch_add(1, Ordering::Relaxed);
                        Slab::heap(self.slab_bytes).expect("cannot allocate a KV slab")
                    }
                },
                _ => {
                    self.hot_count.fetch_add(1, Ordering::Relaxed);
                    Slab::heap(self.slab_bytes).expect("cannot allocate a KV slab")
                }
            };
            slabs.push(slab);
        }
    }

    fn codec(&self, f: Format) -> Option<KvBlockCodec> {
        Some(KvBlockCodec::new(f, self.dtype, self.layers, self.b, self.kv_heads, self.head_dim))
    }

    fn copy(&self, src: u32, dst: u32, rows: usize) {
        assert!(src != dst, "copy of block {src} onto itself");
        // SAFETY: both blocks are in range and distinct (so non-overlapping); the pool's protocol: `src` is retained,
        // `dst` private to the copier.
        unsafe { std::ptr::copy_nonoverlapping(self.block_ptr(src), self.block_ptr(dst), self.block_bytes) };
        if self.summaries && rows < self.b {
            // the copy carries the source's summary, which also covers the rows past `rows`
            for l in 0..self.layers {
                self.update_summary(l, dst, rows);
            }
        }
    }

    fn save(&self, block: u32, dst: &mut [u8]) {
        assert_eq!(dst.len(), self.spill_bytes());
        let blk = self.blk(block);
        let mut out = Out { buf: dst, at: 0 };
        for layer in 0..self.layers {
            for t in 0..self.b {
                self.put_row(layer, blk, t, false, &mut out);
                self.put_row(layer, blk, t, true, &mut out);
            }
        }
    }

    fn load(&self, block: u32, src: &[u8]) {
        assert_eq!(src.len(), self.spill_bytes());
        let blk = self.blk(block);
        let mut inp = In { buf: src, at: 0 };
        for layer in 0..self.layers {
            for t in 0..self.b {
                self.get_row(layer, blk, t, false, &mut inp);
                self.get_row(layer, blk, t, true, &mut inp);
            }
            self.update_summary(layer, block, self.b);
        }
    }

    fn close(&self) {
        // dropping the slabs frees them (Java: the arena is collected, with one explicit GC when slabs were held)
        self.slabs.write().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

// ------------------------------------------------------------------------------------------------ a flat view of blocks

/// The gather of the paged cache for the simplest block table: block `i` holds positions `[i * B, (i + 1) * B)` of one
/// sequence. It implements [`KvRows`] over the storage, so the tile and decode kernels of [`attention`](super::attention) run
/// on slab memory with the offsets of a million-position cache (the `LongContextTest` check), and it is the reference for
/// the gather of package C5 (which looks the block up in the sequence's table instead of dividing).
pub struct LinearView<'a> {
    st: &'a CpuKvStorage,
    g: Geom,
}

impl<'a> LinearView<'a> {
    pub fn new(st: &'a CpuKvStorage, blocks: usize) -> LinearView<'a> {
        let shape = HeadShape::new(st.kv_heads, st.kv_heads, st.head_dim);
        let mut g = Geom::new(st.layers, shape, blocks * st.b);
        g.group = 1; // set by `with_group`
        LinearView { st, g }
    }

    /// The query heads per kv head of the model (the storage only knows the kv side).
    pub fn with_group(mut self, group: usize) -> Self {
        self.g.group = group;
        self.g.q_dim = group * self.g.kv_dim;
        self
    }
}

impl KvRows for LinearView<'_> {
    fn geom(&self) -> &Geom {
        &self.g
    }

    fn expand_keys(&self, layer: usize, g: usize, c0: usize, c1: usize, dst: &mut [f32]) {
        let st = self.st;
        let hd = st.head_dim;
        let kb = st.base(layer);
        for c in c0..c1 {
            let o = (c - c0) * hd * CHUNK;
            // the chunk's 32 keys are positions [c * 32, c * 32 + 32): runs inside one block
            let mut t0 = 0;
            while t0 < CHUNK {
                let s = c * CHUNK + t0;
                let (block, t) = ((s / st.b) as u32, s % st.b);
                let run = (CHUNK - t0).min(st.b - t);
                if !st.has_block(block) {
                    for i in 0..hd {
                        dst[o + i * CHUNK + t0..o + i * CHUNK + t0 + run].fill(0.0);
                    }
                    t0 += run;
                    continue;
                }
                let blk = st.blk(block);
                for i in 0..hd {
                    let d = &mut dst[o + i * CHUNK + t0..o + i * CHUNK + t0 + run];
                    let off = kb + st.key_offset(g, i, t);
                    match st.dtype {
                        KvDtype::F32 => d.copy_from_slice(blk.slice::<f32>(off, run)),
                        KvDtype::F16 => widen_halves(blk.slice::<u16>(off, run), d),
                        _ => {
                            let sc = blk.slice::<f32>(kb + st.k_scale_off + (g * st.b + t) * 4, run);
                            for ((x, &q), &s) in d.iter_mut().zip(blk.slice::<i8>(off, run)).zip(sc) {
                                *x = f32::from(q) * s;
                            }
                        }
                    }
                }
                t0 += run;
            }
        }
    }

    fn expand_values(&self, layer: usize, g: usize, s0: usize, s1: usize, i0: usize, i1: usize, dst: &mut [f32]) {
        let st = self.st;
        let w = i1 - i0;
        let vb = st.base(layer) + st.k_bytes;
        for s in s0..s1 {
            let (block, t) = ((s / st.b) as u32, s % st.b);
            let blk = st.blk(block);
            let d = &mut dst[(s - s0) * w..(s - s0 + 1) * w];
            let off = vb + st.value_offset(t, g * st.head_dim + i0);
            match st.dtype {
                KvDtype::F32 => d.copy_from_slice(blk.slice::<f32>(off, w)),
                KvDtype::F16 => widen_halves(blk.slice::<u16>(off, w), d),
                _ => {
                    let sc = blk.rd::<f32>(vb + st.v_scale_off + (t * st.kv_heads + g) * 4);
                    for (x, &q) in d.iter_mut().zip(blk.slice::<i8>(off, w)) {
                        *x = f32::from(q) * sc;
                    }
                }
            }
        }
    }

    fn expand(&self, layer: usize, values: bool, s: usize, ko: usize, dst: &mut [f32]) {
        let st = self.st;
        let g = ko / st.head_dim;
        let (block, t) = ((s / st.b) as u32, s % st.b);
        for i in 0..st.head_dim {
            dst[i] = if values { st.value_value(layer, block, g, i, t) } else { st.key_value(layer, block, g, i, t) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape() -> HeadShape {
        HeadShape::new(4, 2, 32)
    }

    fn rows(n: usize, kvd: usize, seed: f32) -> Vec<f32> {
        (0..n * kvd).map(|i| (i as f32 * 0.37 + seed).sin() * 3.0).collect()
    }

    #[test]
    fn layout_numbers() {
        let st = CpuKvStorage::new(KvDtype::F32, 3, shape(), 16).unwrap();
        // K: 2 heads * 32 * 16 * 4 = 4096, V: 16 * 64 * 4 = 4096
        assert_eq!((st.k_bytes, st.v_bytes, st.layer_bytes, st.block_bytes), (4096, 4096, 8192, 24576));
        assert_eq!(st.spill_bytes(), 3 * 16 * 2 * 64 * 4);
        let q = CpuKvStorage::new(KvDtype::Q8, 1, shape(), 16).unwrap();
        // K: 2*32*16 = 1024 bytes of values then 2*16*4 = 128 of scales (each part rounded to 64)
        assert_eq!((q.k_bytes, q.v_bytes), (1024 + 128, 1024 + 64 * 2));
        assert_eq!(q.spill_bytes(), 16 * 2 * (64 + 4 * 2));
        assert!(CpuKvStorage::new(KvDtype::Q4, 1, shape(), 16).is_err());
        assert!(CpuKvStorage::new(KvDtype::F32, 1, shape(), 24).is_err());
    }

    #[test]
    fn save_load_round_trips_every_dtype_and_copy_copies() {
        for dt in [KvDtype::F32, KvDtype::F16, KvDtype::Q8] {
            for rot in [false, true] {
                let st = CpuKvStorage::with_options(dt, 2, shape(), 16, rot, true).unwrap();
                st.grow(3);
                for l in 0..2 {
                    for t in 0..16 {
                        st.store_row(l, 1, t, &rows(1, 64, (t + l) as f32), &rows(1, 64, 100.0 + t as f32), 0);
                        st.merge_summary_row(l, 1, t);
                    }
                }
                let mut a = vec![0u8; st.spill_bytes()];
                st.save(1, &mut a);
                st.load(2, &a);
                let mut b = vec![0u8; st.spill_bytes()];
                st.save(2, &mut b);
                assert_eq!(a, b, "{dt} rotate={rot}");
                st.copy(1, 0, 16);
                st.save(0, &mut b);
                assert_eq!(a, b, "{dt} copy");
                // the summary bounds every stored key channel
                for g in 0..2 {
                    for i in 0..32 {
                        let (lo, hi) = (0..16).fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), t| {
                            let x = st.key_value(1, 1, g, i, t);
                            (lo.min(x), hi.max(x))
                        });
                        let sb = st.sum_base(1);
                        let blk = st.blk(1);
                        let (p, h) = (i / 2, i % 2);
                        let lw: u32 = blk.rd(sb + ((g * 2) * st.pairs + p) * 4);
                        let hw: u32 = blk.rd(sb + ((g * 2 + 1) * st.pairs + p) * 4);
                        assert!(f16_to_f32((lw >> (16 * h)) as u16) <= lo && f16_to_f32((hw >> (16 * h)) as u16) >= hi);
                    }
                }
            }
        }
    }

    #[test]
    fn cold_slabs_are_mapped_files_and_behave_alike() {
        let dir = tempfile::tempdir().unwrap();
        let hot = CpuKvStorage::new(KvDtype::F32, 1, shape(), 16).unwrap();
        let cold = CpuKvStorage::new(KvDtype::F32, 1, shape(), 16).unwrap();
        cold.set_hot_budget(0, dir.path()).unwrap();
        hot.grow(4);
        cold.grow(4);
        assert_eq!(cold.slab_counts(), (0, 1));
        assert!(cold.set_hot_budget(0, dir.path()).is_err(), "too late once the pool has grown");
        for t in 0..16 {
            let (k, v) = (rows(1, 64, t as f32), rows(1, 64, 9.0 + t as f32));
            hot.store_row(0, 3, t, &k, &v, 0);
            cold.store_row(0, 3, t, &k, &v, 0);
        }
        let (mut a, mut b) = (vec![0u8; hot.spill_bytes()], vec![0u8; hot.spill_bytes()]);
        hot.save(3, &mut a);
        cold.save(3, &mut b);
        assert_eq!(a, b);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }
}
