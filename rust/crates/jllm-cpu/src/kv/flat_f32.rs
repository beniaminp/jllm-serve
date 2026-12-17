//! `KvCache.F32`: K in transposed chunks read in place by the score kernel, V rows `[ctx][kv_dim]` read in place by the
//! output kernel.

use std::any::Any;

use super::attention::{AttnOpts, KvRows, attend};
use super::cache::Flat;
use super::{CHUNK, Geom};
use crate::pool::ThreadPool;
use jllm_base::Result;
use jllm_kv::KvDtype;

#[derive(Clone)]
pub(crate) struct F32 {
    g: Geom,
    /// Per layer `[kv_heads][chunks][hd][CHUNK]`.
    key: Vec<Vec<f32>>,
    /// Per layer `[ctx][kv_dim]`.
    val: Vec<Vec<f32>>,
    decode_scores: Vec<f32>,
}

impl F32 {
    pub(crate) fn new(g: Geom) -> F32 {
        F32 {
            g,
            key: (0..g.layers).map(|_| vec![0f32; g.kv_heads * g.chunks() * g.head_dim * CHUNK]).collect(),
            val: (0..g.layers).map(|_| vec![0f32; g.ctx * g.kv_dim]).collect(),
            decode_scores: Vec::new(),
        }
    }

    fn put_key(&mut self, layer: usize, s: usize, g: usize, row: &[f32]) {
        let base = self.g.key_chunk(g, s / CHUNK) + s % CHUNK;
        let kc = &mut self.key[layer];
        for (i, &x) in row.iter().enumerate() {
            kc[base + i * CHUNK] = x;
        }
    }
}

impl KvRows for F32 {
    fn geom(&self) -> &Geom {
        &self.g
    }

    fn keys_in_place(&self, layer: usize) -> Option<&[f32]> {
        Some(&self.key[layer])
    }

    fn values_in_place(&self, layer: usize) -> Option<&[f32]> {
        Some(&self.val[layer])
    }

    fn expand_keys(&self, layer: usize, g: usize, c0: usize, c1: usize, dst: &mut [f32]) {
        let n = (c1 - c0) * self.g.head_dim * CHUNK;
        let o = self.g.key_chunk(g, c0);
        dst[..n].copy_from_slice(&self.key[layer][o..o + n]);
    }

    fn expand_values(&self, layer: usize, g: usize, s0: usize, s1: usize, i0: usize, i1: usize, dst: &mut [f32]) {
        let w = i1 - i0;
        for s in s0..s1 {
            let o = s * self.g.kv_dim + g * self.g.head_dim + i0;
            dst[(s - s0) * w..(s - s0 + 1) * w].copy_from_slice(&self.val[layer][o..o + w]);
        }
    }

    fn expand(&self, layer: usize, values: bool, s: usize, ko: usize, dst: &mut [f32]) {
        let hd = self.g.head_dim;
        if values {
            dst[..hd].copy_from_slice(&self.val[layer][s * self.g.kv_dim + ko..s * self.g.kv_dim + ko + hd]);
            return;
        }
        let base = self.g.key_chunk(ko / hd, s / CHUNK) + s % CHUNK;
        for i in 0..hd {
            dst[i] = self.key[layer][base + i * CHUNK];
        }
    }
}

impl Flat for F32 {
    fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32], n: usize) {
        let (hd, kvd) = (self.g.head_dim, self.g.kv_dim);
        for t in 0..n {
            let s = pos + t;
            for g in 0..self.g.kv_heads {
                let src = t * kvd + g * hd;
                self.put_key(layer, s, g, &k[src..src + hd]);
            }
        }
        self.val[layer][pos * kvd..(pos + n) * kvd].copy_from_slice(&v[..n * kvd]);
    }

    fn attention(&mut self, pool: &ThreadPool, layer: usize, n: usize, pos: usize, q: &[f32], att: &mut [f32], o: &AttnOpts) {
        let mut ds = std::mem::take(&mut self.decode_scores);
        attend(&*self, pool, &mut ds, layer, n, pos, q, att, o);
        self.decode_scores = ds;
    }

    fn stored_type(&self) -> KvDtype {
        KvDtype::F32
    }

    fn copy_layer(&mut self, src: &dyn Flat, layer: usize, n: usize, chunks_used: usize) -> Result<()> {
        let s = src.as_any().downcast_ref::<F32>().expect("format checked by KvCache::copy_from");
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
            for x in &self.val[layer][s * kvd..(s + 1) * kvd] {
                out.extend_from_slice(&x.to_le_bytes());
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
        let mut row = vec![0f32; kvd];
        for x in row.iter_mut() {
            *x = f32::from_le_bytes(inp[..4].try_into().unwrap());
            *inp = &inp[4..];
        }
        if values {
            self.val[layer][s * kvd..(s + 1) * kvd].copy_from_slice(&row);
        } else {
            for g in 0..self.g.kv_heads {
                self.put_key(layer, s, g, &row[g * hd..(g + 1) * hd]);
            }
        }
    }
}
