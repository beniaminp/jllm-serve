//! `KvCache.Q8`: int8 values, symmetric, with one f32 scale per (position, kv head) row of `head_dim` values
//! (`scale = max|x| / 127`, `q = rint(x / scale)`, see [`KvDtype::q8`]), so a stored value is off by at most `scale / 2`.
//! K chunks are transposed like f32's (`[kv_heads][chunks][hd][CHUNK]` bytes) with the scales of a chunk's keys next to each
//! other (`[kv_heads][chunks][CHUNK]`), so a vector of keys is widened and multiplied by a vector of their scales; V rows
//! are `[ctx][kv_dim]` bytes with scales `[ctx][kv_heads]`.
//!
//! With `rotate` the keys are Walsh-Hadamard rotated before they are quantized (`backend.kv-q8-rotate`): the queries get the
//! same rotation inside `attention` and the score scale is divided by the block, as for q4.

use std::any::Any;

use super::attention::{AttnOpts, KvRows, attend};
use super::cache::Flat;
use super::{CHUNK, Geom};
use crate::pool::ThreadPool;
use jllm_base::Result;
use jllm_formats::javamath;
use jllm_kv::{KvDtype, q4};

#[derive(Clone)]
pub(crate) struct Q8 {
    g: Geom,
    key: Vec<Vec<i8>>,
    key_scale: Vec<Vec<f32>>,
    val: Vec<Vec<i8>>,
    val_scale: Vec<Vec<f32>>,
    rotate: bool,
    /// The rotated queries of the current `attention` call.
    q_rot: Vec<f32>,
    decode_scores: Vec<f32>,
}

/// `d[v] = kb[v] as f32 * sc[v]` with NEON, bit-identical to the scalar loop (`i8 -> i16 -> i32 -> f32`, then one
/// multiply by the scale). Used for the q8 key expansion of the tiled and decode attention kernels.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn expand_key_chunk_neon(kb: &[i8], sc: &[f32], d: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = d.len().min(kb.len()).min(sc.len());
    let mut v = 0;
    // SAFETY: every load/store is inside the three slices (`v + 8 <= n` in the loop and `v..n` in the tail), with
    // unaligned vector accesses and baseline NEON.
    unsafe {
        while v + 8 <= n {
            let x = vmovl_s8(vld1_s8(kb.as_ptr().add(v)));
            let lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(x)));
            let hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(x)));
            vst1q_f32(d.as_mut_ptr().add(v), vmulq_f32(lo, vld1q_f32(sc.as_ptr().add(v))));
            vst1q_f32(d.as_mut_ptr().add(v + 4), vmulq_f32(hi, vld1q_f32(sc.as_ptr().add(v + 4))));
            v += 8;
        }
    }
    for j in v..n {
        d[j] = f32::from(kb[j]) * sc[j];
    }
}

/// `d[v] = b[v] as f32 * sc` with NEON, bit-identical to the scalar loop.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn expand_row_neon(b: &[i8], sc: f32, d: &mut [f32]) {
    use std::arch::aarch64::*;
    let n = d.len().min(b.len());
    let scv = vdupq_n_f32(sc);
    let mut v = 0;
    // SAFETY: as in `expand_key_chunk_neon`; `scv` is a register broadcast of the scalar scale.
    unsafe {
        while v + 8 <= n {
            let x = vmovl_s8(vld1_s8(b.as_ptr().add(v)));
            let lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(x)));
            let hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(x)));
            vst1q_f32(d.as_mut_ptr().add(v), vmulq_f32(lo, scv));
            vst1q_f32(d.as_mut_ptr().add(v + 4), vmulq_f32(hi, scv));
            v += 8;
        }
    }
    for j in v..n {
        d[j] = f32::from(b[j]) * sc;
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod tests {
    use super::*;

    #[test]
    fn neon_q8_expansion_matches_the_scalar_loop_bit_for_bit() {
        let mut r = 0x1234_5678_9abc_def1u64;
        let mut rnd = || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r
        };
        for len in [1usize, 3, 7, 8, 9, 15, 16, 32, 65] {
            let kb: Vec<i8> = (0..len).map(|_| (rnd() % 256) as u8 as i8).collect();
            let sc: Vec<f32> = (0..len).map(|_| ((rnd() % 2000) as f32 - 1000.0) * 1e-3).collect();
            let mut got = vec![0f32; len];
            let mut want = vec![0f32; len];
            // SAFETY: the test slices cover `len` elements and the kernel checks its bounds.
            unsafe { expand_key_chunk_neon(&kb, &sc, &mut got) };
            for j in 0..len {
                want[j] = f32::from(kb[j]) * sc[j];
            }
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "keys len {len}"
            );
            let one = sc[0];
            got.fill(0.0);
            unsafe { expand_row_neon(&kb, one, &mut got) };
            for j in 0..len {
                want[j] = f32::from(kb[j]) * one;
            }
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "values len {len}"
            );
        }
    }
}

fn max_abs(x: &[f32]) -> f32 {
    let mut m = 0f32;
    for &v in x {
        m = javamath::max(m, v.abs());
    }
    m
}

impl Q8 {
    pub(crate) fn new(g: Geom, rotate: bool) -> Q8 {
        let chunks = g.kv_heads * g.chunks();
        Q8 {
            g,
            key: (0..g.layers).map(|_| vec![0i8; chunks * g.head_dim * CHUNK]).collect(),
            key_scale: (0..g.layers).map(|_| vec![0f32; chunks * CHUNK]).collect(),
            val: (0..g.layers).map(|_| vec![0i8; g.ctx * g.kv_dim]).collect(),
            val_scale: (0..g.layers).map(|_| vec![0f32; g.ctx * g.kv_heads]).collect(),
            rotate,
            q_rot: Vec::new(),
            decode_scores: Vec::new(),
        }
    }

    /// Index of key `s`'s scale for kv head `g`.
    #[inline]
    fn key_scale_at(&self, g: usize, s: usize) -> usize {
        (g * self.g.chunks() + s / CHUNK) * CHUNK + s % CHUNK
    }

    // The int8 -> f32 widening runs behind `dyn KvRows`, outside the AVX2 copies of the tile tasks: dispatch here (the
    // SSE2 baseline widens bytes with unpack chains; the f32 products are exact either way, so the bits are the same).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn expand_keys_avx(&self, layer: usize, g: usize, c0: usize, c1: usize, dst: &mut [f32]) {
        self.expand_keys_imp(layer, g, c0, c1, dst)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn expand_values_avx(&self, layer: usize, g: usize, s0: usize, s1: usize, i0: usize, i1: usize, dst: &mut [f32]) {
        self.expand_values_imp(layer, g, s0, s1, i0, i1, dst)
    }

    #[inline(always)]
    fn expand_keys_imp(&self, layer: usize, g: usize, c0: usize, c1: usize, dst: &mut [f32]) {
        let hd = self.g.head_dim;
        let kc = &self.key[layer];
        let ks = &self.key_scale[layer];
        for c in c0..c1 {
            let src = self.g.key_chunk(g, c);
            let o = (c - c0) * hd * CHUNK;
            let so = (g * self.g.chunks() + c) * CHUNK;
            let sc: &[f32; CHUNK] = ks[so..so + CHUNK].try_into().unwrap();
            for i in 0..hd {
                let kb: &[i8; CHUNK] = kc[src + i * CHUNK..src + (i + 1) * CHUNK].try_into().unwrap();
                let d: &mut [f32; CHUNK] = (&mut dst[o + i * CHUNK..o + (i + 1) * CHUNK]).try_into().unwrap();
                #[cfg(target_arch = "aarch64")]
                {
                    // SAFETY: `kb` and `sc` / `d` are CHUNK elements long; the NEON loop handles the first
                    // CHUNK / 8 * 8 elements with the same per-element multiply as the scalar loop.
                    unsafe { expand_key_chunk_neon(kb, sc, d) };
                    continue;
                }
                #[cfg(not(target_arch = "aarch64"))]
                for v in 0..CHUNK {
                    d[v] = f32::from(kb[v]) * sc[v];
                }
            }
        }
    }

    #[inline(always)]
    fn expand_values_imp(&self, layer: usize, g: usize, s0: usize, s1: usize, i0: usize, i1: usize, dst: &mut [f32]) {
        let w = i1 - i0;
        for s in s0..s1 {
            let src = s * self.g.kv_dim + g * self.g.head_dim + i0;
            let sc = self.val_scale[layer][s * self.g.kv_heads + g];
            let out = &mut dst[(s - s0) * w..(s - s0 + 1) * w];
            let src_bytes = &self.val[layer][src..src + w];
            #[cfg(target_arch = "aarch64")]
            {
                // SAFETY: both slices have length `w`; the NEON loop covers the multiple of 8, the tail is scalar.
                unsafe { expand_row_neon(src_bytes, sc, out) };
                continue;
            }
            #[cfg(not(target_arch = "aarch64"))]
            for (d, &b) in out.iter_mut().zip(src_bytes) {
                *d = f32::from(b) * sc;
            }
        }
    }

}

impl KvRows for Q8 {
    fn geom(&self) -> &Geom {
        &self.g
    }

    fn expand_keys(&self, layer: usize, g: usize, c0: usize, c1: usize, dst: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected on this CPU.
            return unsafe { self.expand_keys_avx(layer, g, c0, c1, dst) };
        }
        self.expand_keys_imp(layer, g, c0, c1, dst)
    }

    fn expand_values(&self, layer: usize, g: usize, s0: usize, s1: usize, i0: usize, i1: usize, dst: &mut [f32]) {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected on this CPU.
            return unsafe { self.expand_values_avx(layer, g, s0, s1, i0, i1, dst) };
        }
        self.expand_values_imp(layer, g, s0, s1, i0, i1, dst)
    }

    fn expand(&self, layer: usize, values: bool, s: usize, ko: usize, dst: &mut [f32]) {
        let hd = self.g.head_dim;
        let g = ko / hd;
        if values {
            let sc = self.val_scale[layer][s * self.g.kv_heads + g];
            for i in 0..hd {
                dst[i] = f32::from(self.val[layer][s * self.g.kv_dim + ko + i]) * sc;
            }
            return;
        }
        let sc = self.key_scale[layer][self.key_scale_at(g, s)];
        let base = self.g.key_chunk(g, s / CHUNK) + s % CHUNK;
        for i in 0..hd {
            dst[i] = f32::from(self.key[layer][base + i * CHUNK]) * sc;
        }
    }
}

impl Flat for Q8 {
    fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32], n: usize) {
        let (hd, kvd, kvh) = (self.g.head_dim, self.g.kv_dim, self.g.kv_heads);
        let mut row = vec![0f32; if self.rotate { hd } else { 0 }];
        for t in 0..n {
            let s = pos + t;
            for g in 0..kvh {
                let src = t * kvd + g * hd;
                let kx: &[f32] = if self.rotate {
                    // the key row as the attention reads it: rotated, then quantized
                    row.copy_from_slice(&k[src..src + hd]);
                    q4::rotate(&mut row, 0, hd);
                    &row
                } else {
                    &k[src..src + hd]
                };
                let ks = KvDtype::q8_scale(max_abs(kx));
                let at = self.key_scale_at(g, s);
                self.key_scale[layer][at] = ks;
                let base = self.g.key_chunk(g, s / CHUNK) + s % CHUNK;
                for i in 0..hd {
                    self.key[layer][base + i * CHUNK] = KvDtype::q8(kx[i], ks);
                }
                let vs = KvDtype::q8_scale(max_abs(&v[src..src + hd]));
                self.val_scale[layer][s * kvh + g] = vs;
                let vb = s * kvd + g * hd;
                for i in 0..hd {
                    self.val[layer][vb + i] = KvDtype::q8(v[src + i], vs);
                }
            }
        }
    }

    fn attention(&mut self, pool: &ThreadPool, layer: usize, n: usize, pos: usize, q: &[f32], att: &mut [f32], o: &AttnOpts) {
        let mut ds = std::mem::take(&mut self.decode_scores);
        if self.rotate {
            // (Hq).(Hk) = B q.k, and B is a power of two
            let len = n * self.g.q_dim;
            let mut qr = std::mem::take(&mut self.q_rot);
            qr.clear();
            qr.extend_from_slice(&q[..len]);
            for c in qr.chunks_exact_mut(self.g.head_dim) {
                q4::rotate(c, 0, self.g.head_dim);
            }
            let mut oo = *o;
            oo.scale /= q4::block(self.g.head_dim) as f32;
            attend(&*self, pool, &mut ds, layer, n, pos, &qr, att, &oo);
            self.q_rot = qr;
        } else {
            attend(&*self, pool, &mut ds, layer, n, pos, q, att, o);
        }
        self.decode_scores = ds;
    }

    fn stored_type(&self) -> KvDtype {
        KvDtype::Q8
    }

    fn rotated_keys(&self) -> bool {
        self.rotate
    }

    fn copy_layer(&mut self, src: &dyn Flat, layer: usize, n: usize, chunks_used: usize) -> Result<()> {
        let s = src.as_any().downcast_ref::<Q8>().expect("format checked by KvCache::copy_from");
        let (hd, kvd, kvh) = (self.g.head_dim, self.g.kv_dim, self.g.kv_heads);
        for g in 0..kvh {
            let o = self.g.key_chunk(g, 0);
            let len = chunks_used * hd * CHUNK;
            self.key[layer][o..o + len].copy_from_slice(&s.key[layer][o..o + len]);
            let so = self.key_scale_at(g, 0);
            let sl = chunks_used * CHUNK;
            self.key_scale[layer][so..so + sl].copy_from_slice(&s.key_scale[layer][so..so + sl]);
        }
        self.val[layer][..n * kvd].copy_from_slice(&s.val[layer][..n * kvd]);
        self.val_scale[layer][..n * kvh].copy_from_slice(&s.val_scale[layer][..n * kvh]);
        Ok(())
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn clone_box(&self) -> Box<dyn Flat> {
        Box::new(self.clone())
    }

    /// `kv_dim` int8 values, then the `kv_heads` f32 scales.
    fn write_row(&self, layer: usize, values: bool, s: usize, out: &mut Vec<u8>) {
        let (hd, kvd, kvh) = (self.g.head_dim, self.g.kv_dim, self.g.kv_heads);
        for g in 0..kvh {
            if values {
                out.extend(self.val[layer][s * kvd + g * hd..s * kvd + (g + 1) * hd].iter().map(|&b| b as u8));
            } else {
                let base = self.g.key_chunk(g, s / CHUNK) + s % CHUNK;
                out.extend((0..hd).map(|i| self.key[layer][base + i * CHUNK] as u8));
            }
        }
        for g in 0..kvh {
            let sc = if values { self.val_scale[layer][s * kvh + g] } else { self.key_scale[layer][self.key_scale_at(g, s)] };
            out.extend_from_slice(&sc.to_le_bytes());
        }
    }

    fn read_row(&mut self, layer: usize, values: bool, s: usize, inp: &mut &[u8]) {
        let (hd, kvd, kvh) = (self.g.head_dim, self.g.kv_dim, self.g.kv_heads);
        for g in 0..kvh {
            let (bytes, rest) = inp.split_at(hd);
            *inp = rest;
            if values {
                for (d, &b) in self.val[layer][s * kvd + g * hd..s * kvd + (g + 1) * hd].iter_mut().zip(bytes) {
                    *d = b as i8;
                }
            } else {
                let base = self.g.key_chunk(g, s / CHUNK) + s % CHUNK;
                for (i, &b) in bytes.iter().enumerate() {
                    self.key[layer][base + i * CHUNK] = b as i8;
                }
            }
        }
        for g in 0..kvh {
            let sc = f32::from_le_bytes(inp[..4].try_into().unwrap());
            *inp = &inp[4..];
            if values {
                self.val_scale[layer][s * kvh + g] = sc;
            } else {
                let at = self.key_scale_at(g, s);
                self.key_scale[layer][at] = sc;
            }
        }
    }
}
