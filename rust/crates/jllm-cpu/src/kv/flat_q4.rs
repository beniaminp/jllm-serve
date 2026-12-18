//! `KvCache.Q4` (docs/07 §7.13): every K row Walsh-Hadamard rotated, then K and V in groups of 32 values with 4-bit codes
//! and a half scale per group ([`jllm_kv::q4`]). K chunks are transposed like q8's, as nibble bytes `[hd/2][CHUNK]` per
//! chunk (byte row `gi * 16 + j` holds elements `gi * 32 + j` (low nibble) and `+ 16` (high) of the chunk's 32 keys) with
//! the scales `[groups][CHUNK]` of a chunk side by side; V rows are `[ctx][kv_dim / 2]` bytes in the row layout of
//! `jllm_kv::q4` with scales `[ctx][kv_dim / 32]`.
//!
//! **Recent window** (`backend.kv-q4-recent = R`): a ring of `R + chunk` slots also keeps the rotated K and V rows of the
//! latest positions as halves (plain `u16`s in natural order here; Java packs two to an `int` for its vector widening), each
//! slot tagged with its position. A query at position `P` reads the keys `[P - R + 1, P]` from the ring (those whose slot
//! still holds them: after a rollback or a partial copy the oldest may be gone and come from the q4 rows instead), the
//! older ones from the q4 rows. Which representation a (query, key) pair uses depends only on `P` and the ring, so prefill
//! and decode still agree bit for bit. A chunk of up to `chunk` tokens stored at once cannot evict a slot a query of the
//! same chunk needs.

use std::any::Any;
use std::io::{Read, Write};

use super::attention::{AttnOpts, KvRows, attend};
use super::cache::Flat;
use super::{CHUNK, Geom};
use crate::pool::ThreadPool;
use jllm_base::{Error, Result};
use jllm_formats::halves::{f16_to_f32, f32_to_f16};
use jllm_kv::{KvDtype, q4};

#[derive(Clone)]
pub(crate) struct Q4 {
    g: Geom,
    groups: usize,
    /// R, 0 = no ring.
    recent: usize,
    ring_cap: usize,
    key: Vec<Vec<u8>>,
    key_scale: Vec<Vec<u16>>,
    val: Vec<Vec<u8>>,
    val_scale: Vec<Vec<u16>>,
    ring_k: Vec<Vec<u16>>,
    ring_v: Vec<Vec<u16>>,
    ring_pos: Vec<Vec<i64>>,
    q_rot: Vec<f32>,
    decode_scores: Vec<f32>,
}

impl Q4 {
    pub(crate) fn new(g: Geom, chunk: usize, recent: usize) -> Q4 {
        assert!(q4::supports(g.head_dim), "q4 KV cache needs a head size that is a multiple of {}", q4::GROUP);
        let groups = g.head_dim / q4::GROUP;
        let recent_c = recent.min(g.ctx);
        let ring_cap = if recent_c > 0 { g.ctx.min(recent_c + chunk.max(1)) } else { 0 };
        let chunks = g.kv_heads * g.chunks();
        let rings = if ring_cap > 0 { g.layers } else { 0 };
        Q4 {
            g,
            groups,
            recent: recent_c,
            ring_cap,
            key: (0..g.layers).map(|_| vec![0u8; chunks * g.head_dim / 2 * CHUNK]).collect(),
            key_scale: (0..g.layers).map(|_| vec![0u16; chunks * groups * CHUNK]).collect(),
            val: (0..g.layers).map(|_| vec![0u8; g.ctx * (g.kv_dim / 2)]).collect(),
            val_scale: (0..g.layers).map(|_| vec![0u16; g.ctx * g.kv_heads * groups]).collect(),
            ring_k: (0..rings).map(|_| vec![0u16; ring_cap * g.kv_dim]).collect(),
            ring_v: (0..rings).map(|_| vec![0u16; ring_cap * g.kv_dim]).collect(),
            ring_pos: (0..rings).map(|_| vec![-1i64; ring_cap]).collect(),
            q_rot: Vec::new(),
            decode_scores: Vec::new(),
        }
    }

    /// Offset of chunk `c` of kv head `g` in `key`.
    #[inline]
    fn key_byte_chunk(&self, g: usize, c: usize) -> usize {
        (g * self.g.chunks() + c) * self.g.head_dim / 2 * CHUNK
    }

    /// Offset of chunk `c` of kv head `g` in `key_scale`.
    #[inline]
    fn key_scale_chunk(&self, g: usize, c: usize) -> usize {
        (g * self.g.chunks() + c) * self.groups * CHUNK
    }
}

impl KvRows for Q4 {
    fn geom(&self) -> &Geom {
        &self.g
    }

    fn exact_rows(&self) -> bool {
        self.recent > 0
    }

    fn expand_keys(&self, layer: usize, g: usize, c0: usize, c1: usize, dst: &mut [f32]) {
        let hd = self.g.head_dim;
        let kc = &self.key[layer];
        let mut sf = [0f32; 4 * CHUNK]; // the scales of one K chunk as floats (head size up to 128; larger below)
        let mut sf_big = Vec::new();
        let sf: &mut [f32] = if self.groups * CHUNK <= sf.len() {
            &mut sf[..self.groups * CHUNK]
        } else {
            sf_big.resize(self.groups * CHUNK, 0f32);
            &mut sf_big
        };
        for c in c0..c1 {
            let src = self.key_byte_chunk(g, c);
            let so = self.key_scale_chunk(g, c);
            for (d, &h) in sf.iter_mut().zip(&self.key_scale[layer][so..so + self.groups * CHUNK]) {
                *d = f16_to_f32(h);
            }
            let o = (c - c0) * hd * CHUNK;
            for gi in 0..self.groups {
                let scs: &[f32; CHUNK] = sf[gi * CHUNK..(gi + 1) * CHUNK].try_into().unwrap();
                for j in 0..16 {
                    let b: &[u8; CHUNK] = kc[src + (gi * 16 + j) * CHUNK..src + (gi * 16 + j + 1) * CHUNK].try_into().unwrap();
                    let lo = o + (gi * 32 + j) * CHUNK;
                    let hi = o + (gi * 32 + j + 16) * CHUNK;
                    for v in 0..CHUNK {
                        dst[lo + v] = (f32::from(b[v] & 15) - 7.5) * scs[v];
                        dst[hi + v] = (f32::from(b[v] >> 4) - 7.5) * scs[v];
                    }
                }
            }
        }
    }

    fn expand_values(&self, layer: usize, g: usize, s0: usize, s1: usize, i0: usize, i1: usize, dst: &mut [f32]) {
        let (hd, kvd) = (self.g.head_dim, self.g.kv_dim);
        let w = i1 - i0;
        for s in s0..s1 {
            let src = s * (kvd / 2) + g * (hd / 2);
            let so = (s * self.g.kv_heads + g) * self.groups;
            let out = &mut dst[(s - s0) * w..(s - s0 + 1) * w];
            let mut e = i0;
            while e < i1 {
                let gi = e / q4::GROUP;
                let ge = i1.min((gi + 1) * q4::GROUP);
                let sc = f16_to_f32(self.val_scale[layer][so + gi]);
                let bytes = &self.val[layer][src + gi * 16..src + gi * 16 + 16];
                let mut j = e % q4::GROUP;
                while e < ge {
                    let b = bytes[j & 15];
                    let code = if j >= 16 { b >> 4 } else { b & 15 };
                    out[e - i0] = (f32::from(code) - 7.5) * sc;
                    e += 1;
                    j += 1;
                }
            }
        }
    }

    fn expand(&self, layer: usize, values: bool, s: usize, ko: usize, dst: &mut [f32]) {
        let (hd, kvd) = (self.g.head_dim, self.g.kv_dim);
        let g = ko / hd;
        if values {
            q4::dequantize(&self.val[layer], s * (kvd / 2) + ko / 2, &self.val_scale[layer], (s * self.g.kv_heads + g) * self.groups, hd, dst, 0);
            return;
        }
        let kb = self.key_byte_chunk(g, s / CHUNK) + s % CHUNK;
        let ks = self.key_scale_chunk(g, s / CHUNK) + s % CHUNK;
        for gi in 0..self.groups {
            let sc = f16_to_f32(self.key_scale[layer][ks + gi * CHUNK]);
            for j in 0..16 {
                let b = self.key[layer][kb + (gi * 16 + j) * CHUNK];
                dst[gi * 32 + j] = q4::value(b & 15, sc);
                dst[gi * 32 + j + 16] = q4::value(b >> 4, sc);
            }
        }
    }

    fn exact_from(&self, layer: usize, p: usize) -> usize {
        if self.ring_cap == 0 {
            return p + 1;
        }
        let tags = &self.ring_pos[layer];
        let lim = (p + 1).saturating_sub(self.recent);
        let mut s = p as i64 + 1; // one past the candidate
        while s > lim as i64 && tags[(s - 1) as usize % self.ring_cap] == s - 1 {
            s -= 1;
        }
        s as usize
    }

    fn exact_row(&self, layer: usize, values: bool, s: usize, g: usize, dst: &mut [f32]) {
        let hd = self.g.head_dim;
        let src = if values { &self.ring_v[layer] } else { &self.ring_k[layer] };
        let o = (s % self.ring_cap) * self.g.kv_dim + g * hd;
        // Same bits as the scalar `half_fast` loop, with the NEON / AVX2 widening kernel (this is the q4 recent
        // window's row read, once per key and kv head of a decode step).
        super::kernels::widen_halves(&src[o..o + hd], &mut dst[..hd]);
    }
}

impl Flat for Q4 {
    fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32], n: usize) {
        let (hd, kvd, kvh, groups) = (self.g.head_dim, self.g.kv_dim, self.g.kv_heads, self.groups);
        let mut row = vec![0f32; hd];
        let mut nib = vec![0u8; hd / 2];
        let mut sc = vec![0u16; groups];
        for t in 0..n {
            let s = pos + t;
            let slot = if self.ring_cap > 0 { Some(s % self.ring_cap) } else { None };
            for g in 0..kvh {
                let src = t * kvd + g * hd;
                row.copy_from_slice(&k[src..src + hd]);
                if q4::rotate_enabled() {
                    q4::rotate(&mut row, 0, hd);
                }
                q4::quantize(&row, 0, hd, &mut nib, 0, &mut sc, 0);
                let kb = self.key_byte_chunk(g, s / CHUNK) + s % CHUNK;
                for i in 0..hd / 2 {
                    self.key[layer][kb + i * CHUNK] = nib[i];
                }
                let ks = self.key_scale_chunk(g, s / CHUNK) + s % CHUNK;
                for gi in 0..groups {
                    self.key_scale[layer][ks + gi * CHUNK] = sc[gi];
                }
                if let Some(slot) = slot {
                    for p in 0..hd {
                        self.ring_k[layer][slot * kvd + g * hd + p] = f32_to_f16(row[p]);
                    }
                }
                q4::quantize(v, src, hd, &mut self.val[layer], s * (kvd / 2) + g * (hd / 2), &mut self.val_scale[layer], (s * kvh + g) * groups);
                if let Some(slot) = slot {
                    for p in 0..hd {
                        self.ring_v[layer][slot * kvd + g * hd + p] = f32_to_f16(v[src + p]);
                    }
                }
            }
            if let Some(slot) = slot {
                self.ring_pos[layer][slot] = s as i64;
            }
        }
    }

    fn attention(&mut self, pool: &ThreadPool, layer: usize, n: usize, pos: usize, q: &[f32], att: &mut [f32], o: &AttnOpts) {
        let hd = self.g.head_dim;
        let len = n * self.g.q_dim;
        let mut qr = std::mem::take(&mut self.q_rot);
        qr.clear();
        qr.extend_from_slice(&q[..len]);
        if q4::rotate_enabled() {
            for c in qr.chunks_exact_mut(hd) {
                q4::rotate(c, 0, hd);
            }
        }
        let mut oo = *o;
        oo.scale /= q4::scale_divisor(hd) as f32; // (Hq).(Hk) = B q.k, and B is a power of two
        let mut ds = std::mem::take(&mut self.decode_scores);
        attend(&*self, pool, &mut ds, layer, n, pos, &qr, att, &oo);
        self.decode_scores = ds;
        self.q_rot = qr;
    }

    fn stored_type(&self) -> KvDtype {
        KvDtype::Q4
    }

    fn window_size(&self) -> usize {
        self.recent
    }

    fn copy_layer(&mut self, src: &dyn Flat, layer: usize, n: usize, chunks_used: usize) -> Result<()> {
        let s = src.as_any().downcast_ref::<Q4>().expect("format checked by KvCache::copy_from");
        let (hd, kvd, kvh, groups) = (self.g.head_dim, self.g.kv_dim, self.g.kv_heads, self.groups);
        for g in 0..kvh {
            let o = self.key_byte_chunk(g, 0);
            let len = chunks_used * hd / 2 * CHUNK;
            self.key[layer][o..o + len].copy_from_slice(&s.key[layer][o..o + len]);
            let so = self.key_scale_chunk(g, 0);
            let sl = chunks_used * groups * CHUNK;
            self.key_scale[layer][so..so + sl].copy_from_slice(&s.key_scale[layer][so..so + sl]);
        }
        self.val[layer][..n * (kvd / 2)].copy_from_slice(&s.val[layer][..n * (kvd / 2)]);
        self.val_scale[layer][..n * kvh * groups].copy_from_slice(&s.val_scale[layer][..n * kvh * groups]);
        if self.ring_cap > 0 {
            self.ring_pos[layer].fill(-1);
            for p in n.saturating_sub(self.recent)..n {
                if s.ring_pos[layer][p % s.ring_cap] == p as i64 {
                    let a = (p % s.ring_cap) * kvd;
                    let b = (p % self.ring_cap) * kvd;
                    self.ring_k[layer][b..b + kvd].copy_from_slice(&s.ring_k[layer][a..a + kvd]);
                    self.ring_v[layer][b..b + kvd].copy_from_slice(&s.ring_v[layer][a..a + kvd]);
                    self.ring_pos[layer][p % self.ring_cap] = p as i64;
                }
            }
        }
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_box(&self) -> Box<dyn Flat> {
        Box::new(self.clone())
    }

    /// The row in the `jllm_kv::q4` layout: the nibbles of every head, then the half scales.
    fn write_row(&self, layer: usize, values: bool, s: usize, out: &mut Vec<u8>) {
        let (hd, kvd, kvh, groups) = (self.g.head_dim, self.g.kv_dim, self.g.kv_heads, self.groups);
        for g in 0..kvh {
            if values {
                out.extend_from_slice(&self.val[layer][s * (kvd / 2) + g * (hd / 2)..s * (kvd / 2) + (g + 1) * (hd / 2)]);
            } else {
                let kb = self.key_byte_chunk(g, s / CHUNK) + s % CHUNK;
                out.extend((0..hd / 2).map(|i| self.key[layer][kb + i * CHUNK]));
            }
        }
        for g in 0..kvh {
            for gi in 0..groups {
                let h = if values {
                    self.val_scale[layer][(s * kvh + g) * groups + gi]
                } else {
                    self.key_scale[layer][self.key_scale_chunk(g, s / CHUNK) + gi * CHUNK + s % CHUNK]
                };
                out.extend_from_slice(&h.to_le_bytes());
            }
        }
    }

    fn read_row(&mut self, layer: usize, values: bool, s: usize, inp: &mut &[u8]) {
        let (hd, kvd, kvh, groups) = (self.g.head_dim, self.g.kv_dim, self.g.kv_heads, self.groups);
        for g in 0..kvh {
            let (bytes, rest) = inp.split_at(hd / 2);
            *inp = rest;
            if values {
                self.val[layer][s * (kvd / 2) + g * (hd / 2)..s * (kvd / 2) + (g + 1) * (hd / 2)].copy_from_slice(bytes);
            } else {
                let kb = self.key_byte_chunk(g, s / CHUNK) + s % CHUNK;
                for (i, &b) in bytes.iter().enumerate() {
                    self.key[layer][kb + i * CHUNK] = b;
                }
            }
        }
        for g in 0..kvh {
            for gi in 0..groups {
                let h = u16::from_le_bytes(inp[..2].try_into().unwrap());
                *inp = &inp[2..];
                if values {
                    self.val_scale[layer][(s * kvh + g) * groups + gi] = h;
                } else {
                    let at = self.key_scale_chunk(g, s / CHUNK) + gi * CHUNK + s % CHUNK;
                    self.key_scale[layer][at] = h;
                }
            }
        }
    }

    /// The recent window of a saved cache: for each of the positions `[max(0, n - R), n)` of a layer an int (1: the ring holds
    /// it, 0: not), then its K and V rows as `kv_dim` halves each (zeros when absent).
    fn write_recent(&self, layer: usize, n: usize, out: &mut dyn Write) -> Result<()> {
        let kvd = self.g.kv_dim;
        let first = n.saturating_sub(self.recent);
        let mut buf = Vec::with_capacity((n - first).max(1) * (4 + 4 * kvd));
        for s in first..n {
            let held = self.ring_pos[layer][s % self.ring_cap] == s as i64;
            buf.extend_from_slice(&(held as i32).to_le_bytes());
            for ring in [&self.ring_k[layer], &self.ring_v[layer]] {
                for i in 0..kvd {
                    let h = if held { ring[(s % self.ring_cap) * kvd + i] } else { 0 };
                    buf.extend_from_slice(&h.to_le_bytes());
                }
            }
        }
        out.write_all(&buf)?;
        Ok(())
    }

    /// Reads what `write_recent` wrote for `stored` positions into the ring of the first `n` (`n <= stored`): the window of
    /// the saved cache is `[stored - R, stored)`, so the rows of a shorter prefix keep only the part of it below `n`; older
    /// positions of the prefix's own window are then read from the q4 rows (the ring forgets them, as after a rollback).
    fn read_recent(&mut self, layer: usize, n: usize, stored: usize, inp: &mut dyn Read) -> Result<()> {
        let kvd = self.g.kv_dim;
        let first = stored.saturating_sub(self.recent);
        let mut buf = vec![0u8; (stored - first) * (4 + 4 * kvd)];
        inp.read_exact(&mut buf).map_err(truncated)?;
        self.ring_pos[layer].fill(-1);
        let mut p = 0;
        for s in first..stored {
            let held = i32::from_le_bytes(buf[p..p + 4].try_into().unwrap()) != 0 && s < n;
            p += 4;
            let slot = s % self.ring_cap;
            for kind in 0..2 {
                for i in 0..kvd {
                    let h = u16::from_le_bytes(buf[p..p + 2].try_into().unwrap());
                    p += 2;
                    if held {
                        // Java widens the half to a float and packs it again: the same bits (NaN payloads aside)
                        let ring = if kind == 0 { &mut self.ring_k[layer] } else { &mut self.ring_v[layer] };
                        ring[slot * kvd + i] = h;
                    }
                }
            }
            if held {
                self.ring_pos[layer][slot] = s as i64;
            }
        }
        Ok(())
    }
}

fn truncated(e: std::io::Error) -> Error {
    if e.kind() == std::io::ErrorKind::UnexpectedEof {
        Error::Io(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "the saved cache file is truncated"))
    } else {
        Error::Io(e)
    }
}
