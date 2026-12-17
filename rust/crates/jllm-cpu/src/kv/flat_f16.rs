//! `KvCache.F16`: IEEE halves. Java packs two halves into an `int` so that a vector of int lanes converts `2 x FL` of them
//! with shifts and masks (the Vector API has no half conversion); in Rust the halves are plain `u16`s in the same shapes as
//! f32 (K chunks `[hd][CHUNK]`, V rows `[ctx][kv_dim]`) and a loop over them widens with the same shift-and-mask
//! arithmetic ([`half_fast`](super::kernels::half_fast)), which the compiler vectorizes. The layout is private to the cache;
//! the saved format is the natural element order either way.

use std::any::Any;

use super::attention::{AttnOpts, KvRows, attend};
use super::cache::Flat;
use super::kernels::widen_halves;
use super::{CHUNK, Geom};
use crate::pool::ThreadPool;
use jllm_formats::halves::{f16_to_f32, f32_to_f16};
use jllm_base::Result;
use jllm_kv::KvDtype;

#[derive(Clone)]
pub(crate) struct F16 {
    g: Geom,
    key: Vec<Vec<u16>>,
    val: Vec<Vec<u16>>,
    decode_scores: Vec<f32>,
}

impl F16 {
    pub(crate) fn new(g: Geom) -> F16 {
        F16 {
            g,
            key: (0..g.layers).map(|_| vec![0u16; g.kv_heads * g.chunks() * g.head_dim * CHUNK]).collect(),
            val: (0..g.layers).map(|_| vec![0u16; g.ctx * g.kv_dim]).collect(),
            decode_scores: Vec::new(),
        }
    }

    fn put_key_bits(&mut self, layer: usize, s: usize, g: usize, row: impl Iterator<Item = u16>) {
        let base = self.g.key_chunk(g, s / CHUNK) + s % CHUNK;
        let kc = &mut self.key[layer];
        for (i, h) in row.enumerate() {
            kc[base + i * CHUNK] = h;
        }
    }
}

impl KvRows for F16 {
    fn geom(&self) -> &Geom {
        &self.g
    }

    fn expand_keys(&self, layer: usize, g: usize, c0: usize, c1: usize, dst: &mut [f32]) {
        let n = (c1 - c0) * self.g.head_dim * CHUNK;
        let o = self.g.key_chunk(g, c0);
        widen_halves(&self.key[layer][o..o + n], &mut dst[..n]);
    }

    fn expand_values(&self, layer: usize, g: usize, s0: usize, s1: usize, i0: usize, i1: usize, dst: &mut [f32]) {
        let w = i1 - i0;
        for s in s0..s1 {
            let o = s * self.g.kv_dim + g * self.g.head_dim + i0;
            widen_halves(&self.val[layer][o..o + w], &mut dst[(s - s0) * w..(s - s0 + 1) * w]);
        }
    }

    fn expand(&self, layer: usize, values: bool, s: usize, ko: usize, dst: &mut [f32]) {
        let hd = self.g.head_dim;
        if values {
            for i in 0..hd {
                dst[i] = f16_to_f32(self.val[layer][s * self.g.kv_dim + ko + i]);
            }
            return;
        }
        let base = self.g.key_chunk(ko / hd, s / CHUNK) + s % CHUNK;
        for i in 0..hd {
            dst[i] = f16_to_f32(self.key[layer][base + i * CHUNK]);
        }
    }
}

impl Flat for F16 {
    fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32], n: usize) {
        let (hd, kvd) = (self.g.head_dim, self.g.kv_dim);
        for t in 0..n {
            let s = pos + t;
            for g in 0..self.g.kv_heads {
                let src = t * kvd + g * hd;
                self.put_key_bits(layer, s, g, k[src..src + hd].iter().map(|&x| f32_to_f16(x)));
            }
            for i in 0..kvd {
                self.val[layer][s * kvd + i] = f32_to_f16(v[t * kvd + i]);
            }
        }
    }

    fn attention(&mut self, pool: &ThreadPool, layer: usize, n: usize, pos: usize, q: &[f32], att: &mut [f32], o: &AttnOpts) {
        let mut ds = std::mem::take(&mut self.decode_scores);
        attend(&*self, pool, &mut ds, layer, n, pos, q, att, o);
        self.decode_scores = ds;
    }

    fn stored_type(&self) -> KvDtype {
        KvDtype::F16
    }

    fn copy_layer(&mut self, src: &dyn Flat, layer: usize, n: usize, chunks_used: usize) -> Result<()> {
        let s = src.as_any().downcast_ref::<F16>().expect("format checked by KvCache::copy_from");
        let (hd, kvd) = (self.g.head_dim, self.g.kv_dim);
        for g in 0..self.g.kv_heads {
            let o = self.g.key_chunk(g, 0);
            let len = chunks_used * hd * CHUNK;
            self.key[layer][o..o + len].copy_from_slice(&s.key[layer][o..o + len]);
        }
        self.val[layer][..n * kvd].copy_from_slice(&s.val[layer][..n * kvd]);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_box(&self) -> Box<dyn Flat> {
        Box::new(self.clone())
    }

    fn write_row(&self, layer: usize, values: bool, s: usize, out: &mut Vec<u8>) {
        let (hd, kvd) = (self.g.head_dim, self.g.kv_dim);
        if values {
            for h in &self.val[layer][s * kvd..(s + 1) * kvd] {
                out.extend_from_slice(&h.to_le_bytes());
            }
            return;
        }
        for g in 0..self.g.kv_heads {
            let base = self.g.key_chunk(g, s / CHUNK) + s % CHUNK;
            for i in 0..hd {
                out.extend_from_slice(&self.key[layer][base + i * CHUNK].to_le_bytes());
            }
        }
    }

    fn read_row(&mut self, layer: usize, values: bool, s: usize, inp: &mut &[u8]) {
        let (hd, kvd) = (self.g.head_dim, self.g.kv_dim);
        let mut row = vec![0u16; kvd];
        for h in row.iter_mut() {
            *h = u16::from_le_bytes(inp[..2].try_into().unwrap());
            *inp = &inp[2..];
        }
        if values {
            self.val[layer][s * kvd..(s + 1) * kvd].copy_from_slice(&row);
        } else {
            for g in 0..self.g.kv_heads {
                self.put_key_bits(layer, s, g, row[g * hd..(g + 1) * hd].iter().copied());
            }
        }
    }
}
