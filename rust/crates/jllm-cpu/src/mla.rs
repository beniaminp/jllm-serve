//! Port of `cpu/MlaCpu.java` (C6b): DeepSeek's Multi-head Latent Attention on the CPU.
//!
//! Per token: the query is `q_proj(x)` or `q_b(norm(q_a(x)))`, per head `[q_nope | q_pe]`; the key/value latent is
//! `c = norm(kv_a(x))` (`kv_lora` wide); one rotary key `k_pe = kPe(x)` is shared by all heads. The absorbed form keeps
//! `q_abs_h = [W_kb_k[h]^T q_nope_h | rope(q_pe_h)]`, the key is the latent row `[c | rope(k_pe)]`, and `W_kb_v[h]`
//! is applied after the softmax. The cache holds one row of `kv_lora + rope` values per token and layer (f32, f16, or
//! q8 with one scale per row); q8 is not saved (its `format()` is `None`).
#![forbid(unsafe_code)]

use std::io::{Read, Write};

use jllm_base::{Error, Result};
use jllm_formats::halves::f32_to_f16;
use jllm_formats::javamath;
use jllm_kv::KvDtype;
use jllm_model::attention::Mla;
use jllm_model::decoder::Decoder;
use jllm_model::model_weights::ModelWeights;
use jllm_model::rope::{Rope, rotate_interleaved};
use jllm_model::weights::{AttnWeights, MlaQuery, MlaWeights};

use crate::kv::kernels::half_fast;
use crate::matmul::CpuMatmul;
use crate::vector;

const IO_ROWS: usize = 256;

/// The absorbed projections of every MLA layer, computed once per model (`MlaWeights::kv_b_keys(true)` as
/// `[heads][kv_lora][nope]` and `kv_b_values(false)` as `[heads][v][kv_lora]`, per layer).
#[derive(Clone, Debug)]
pub struct MlaTables {
    pub wk_t: Vec<Vec<f32>>,
    pub wv: Vec<Vec<f32>>,
}

impl MlaTables {
    pub fn new(weights: &ModelWeights, dec: &Decoder) -> Result<MlaTables> {
        let layers = dec.core.layers;
        let mut wk_t = Vec::with_capacity(layers);
        let mut wv = Vec::with_capacity(layers);
        for l in 0..layers {
            let spec = dec.layers[l].attn.as_mla().ok_or_else(|| Error::invalid(format!("layer {l} is not latent attention")))?;
            let lw = weights.decoder_layer(l);
            let AttnWeights::Mla(mw) = &lw.attn else {
                return Err(Error::invalid(format!("layer {l} has no MLA weights")));
            };
            wk_t.push(mw.kv_b_keys(spec, true));
            wv.push(mw.kv_b_values(spec, false));
        }
        Ok(MlaTables { wk_t, wv })
    }
}

/// One slot's latent cache and staging rows for a latent-attention model.
#[derive(Clone)]
pub struct MlaCache {
    pub spec: Mla,
    pub layers: usize,
    pub ctx: usize,
    pub dtype: KvDtype,
    /// Absorbed query / cached row width: `kv_lora + rope`.
    pub aw: usize,
    cache32: Option<Vec<Vec<f32>>>,
    cache16: Option<Vec<Vec<u16>>>,
    cache8: Option<Vec<Vec<i8>>>,
    scale8: Option<Vec<Vec<f32>>>,
    q_lora: Vec<f32>,
    lat: Vec<f32>,
    kpe: Vec<f32>,
    q_abs: Vec<f32>,
}

impl MlaCache {
    pub fn new(spec: &Mla, layers: usize, ctx: usize, max_batch: usize, dtype: KvDtype) -> Result<MlaCache> {
        if !matches!(dtype, KvDtype::F32 | KvDtype::F16 | KvDtype::Q8) {
            return Err(Error::invalid(format!("the CPU latent cache supports f32, f16 and q8, not {dtype}")));
        }
        let aw = spec.latent_dim();
        if ctx.saturating_mul(aw) > (i32::MAX as usize).saturating_sub(16) {
            return Err(Error::invalid(format!("context {ctx} is too large for the CPU MLA cache")));
        }
        let n = ctx * aw;
        let cache32 = if dtype == KvDtype::F32 { Some(vec![vec![0f32; n]; layers]) } else { None };
        let cache16 = if dtype == KvDtype::F16 { Some(vec![vec![0u16; n]; layers]) } else { None };
        let cache8 = if dtype == KvDtype::Q8 { Some(vec![vec![0i8; n]; layers]) } else { None };
        let scale8 = if dtype == KvDtype::Q8 { Some(vec![vec![0f32; ctx]; layers]) } else { None };
        let qa_stride = spec.heads * aw;
        Ok(MlaCache {
            spec: spec.clone(),
            layers,
            ctx,
            dtype,
            aw,
            cache32,
            cache16,
            cache8,
            scale8,
            q_lora: vec![0f32; max_batch * spec.q_lora_rank.max(1)],
            lat: vec![0f32; max_batch * spec.kv_lora_rank],
            kpe: vec![0f32; max_batch * spec.rope],
            q_abs: vec![0f32; max_batch * qa_stride],
        })
    }

    /// `"f16 layers=2 width=576"` or `"f32 ..."`; `None` for a q8 latent cache (not saved).
    pub fn format(&self) -> Option<String> {
        if self.cache8.is_some() {
            return None;
        }
        let ty = if self.cache16.is_some() { "f16" } else { "f32" };
        Some(format!("{ty} layers={} width={}", self.layers, self.aw))
    }

    fn row_bytes(&self) -> usize {
        self.aw * if self.cache16.is_some() { 2 } else { 4 }
    }

    /// Writes positions `[0, n)` of every layer (only reads the cache arrays).
    pub fn write(&self, n: usize, out: &mut dyn Write) -> Result<()> {
        if self.cache8.is_some() {
            return Err(Error::Unsupported("a q8 latent cache is not saved".into()));
        }
        let mut buf = Vec::with_capacity(IO_ROWS * self.row_bytes());
        for l in 0..self.layers {
            let mut s0 = 0;
            while s0 < n {
                let m = (n - s0).min(IO_ROWS);
                buf.clear();
                if let Some(c) = &self.cache32 {
                    for &x in &c[l][s0 * self.aw..(s0 + m) * self.aw] {
                        buf.extend_from_slice(&x.to_le_bytes());
                    }
                } else if let Some(c) = &self.cache16 {
                    for &h in &c[l][s0 * self.aw..(s0 + m) * self.aw] {
                        buf.extend_from_slice(&h.to_le_bytes());
                    }
                }
                out.write_all(&buf)?;
                s0 += IO_ROWS;
            }
        }
        Ok(())
    }

    /// Reads positions `[0, n)` of what [`MlaCache::write`] wrote for `stored >= n` positions.
    pub fn read(&mut self, n: usize, stored: usize, input: &mut dyn Read) -> Result<()> {
        if self.cache8.is_some() {
            return Err(Error::Unsupported("a q8 latent cache is not saved".into()));
        }
        if n > self.ctx {
            return Err(Error::Io(std::io::Error::other(format!("the saved cache holds {n} positions, the context is {}", self.ctx))));
        }
        if n > stored {
            return Err(Error::invalid(format!("{n} positions requested, {stored} saved")));
        }
        let rb = self.row_bytes();
        let mut buf = vec![0u8; IO_ROWS * rb];
        for l in 0..self.layers {
            let mut s0 = 0;
            while s0 < n {
                let m = (n - s0).min(IO_ROWS);
                input.read_exact(&mut buf[..m * rb]).map_err(|e| {
                    if e.kind() == std::io::ErrorKind::UnexpectedEof {
                        Error::Io(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "the saved cache file is truncated"))
                    } else {
                        Error::Io(e)
                    }
                })?;
                if let Some(c) = &mut self.cache32 {
                    for (k, chunk) in buf[..m * rb].chunks_exact(4).enumerate() {
                        c[l][s0 * self.aw + k] = f32::from_le_bytes(chunk.try_into().unwrap());
                    }
                } else if let Some(c) = &mut self.cache16 {
                    for (k, chunk) in buf[..m * rb].chunks_exact(2).enumerate() {
                        c[l][s0 * self.aw + k] = u16::from_le_bytes(chunk.try_into().unwrap());
                    }
                }
                s0 += IO_ROWS;
            }
            jllm_model::backend::skip_state(input, (stored - n) as u64 * rb as u64)?;
        }
        Ok(())
    }

    pub fn copy_from(&mut self, o: &MlaCache, n: usize) -> Result<()> {
        if n > self.ctx || n > o.ctx {
            return Err(Error::invalid(format!("cannot copy {n} positions between contexts of {} and {}", self.ctx, o.ctx)));
        }
        if self.format().is_none() || self.format() != o.format() {
            return Err(Error::invalid(format!(
                "cannot copy a {} cache into a {} one",
                o.format().unwrap_or_else(|| "q8".into()),
                self.format().unwrap_or_else(|| "q8".into())
            )));
        }
        for l in 0..self.layers {
            if let (Some(dst), Some(src)) = (&mut self.cache32, &o.cache32) {
                dst[l][..n * self.aw].copy_from_slice(&src[l][..n * self.aw]);
            } else if let (Some(dst), Some(src)) = (&mut self.cache16, &o.cache16) {
                dst[l][..n * self.aw].copy_from_slice(&src[l][..n * self.aw]);
            }
        }
        Ok(())
    }

    fn expand_row(&self, l: usize, s: usize, len: usize, dst: &mut [f32]) {
        if let Some(c) = &self.cache16 {
            for x in 0..len {
                dst[x] = half_fast(c[l][s * self.aw + x]);
            }
        } else if let Some(c) = &self.cache8 {
            let sc = self.scale8.as_ref().unwrap()[l][s];
            for x in 0..len {
                dst[x] = f32::from(c[l][s * self.aw + x]) * sc;
            }
        }
    }
}

/// Runs one MLA layer for layer index `l` using `tables`'s per-layer projections.
#[allow(clippy::too_many_arguments)]
pub fn run_layer(
    tables: &MlaTables,
    spec: &Mla,
    mw: &MlaWeights,
    rope: &Rope,
    cache: &mut MlaCache,
    mm: &mut CpuMatmul,
    l: usize,
    n: usize,
    pos: usize,
    xb: &[f32],
    q: &mut [f32],
    att: &mut [f32],
    tmp: &mut [f32],
    norm_eps: f32,
    threads: usize,
) {
    let heads = spec.heads;
    let qk = spec.qk_dim();
    let nope = spec.nope;
    let rd = spec.rope;
    let kvl = spec.kv_lora_rank;
    let vd = spec.v_dim;
    let aw = spec.latent_dim();
    let q_stride = heads * qk;
    let o_stride = heads * vd;

    match &mw.query {
        MlaQuery::Proj(w) => mm.mul(w, xb, &mut q[..n * q_stride], n, false),
        MlaQuery::Lora { a, norm, b } => {
            let qr = spec.q_lora_rank;
            mm.mul(a, xb, &mut cache.q_lora[..n * qr], n, false);
            for t in 0..n {
                let row = &mut cache.q_lora[t * qr..(t + 1) * qr];
                tmp[..qr].copy_from_slice(row);
                vector::rmsnorm_row(&tmp[..qr], row, norm, norm_eps);
            }
            mm.mul(b, &cache.q_lora[..n * qr], &mut q[..n * q_stride], n, false);
        }
    }
    mm.mul(&mw.kv_a, xb, &mut cache.lat[..n * kvl], n, false);
    mm.mul(&mw.k_pe, xb, &mut cache.kpe[..n * rd], n, false);
    for t in 0..n {
        let row = &mut cache.lat[t * kvl..(t + 1) * kvl];
        tmp[..kvl].copy_from_slice(row);
        vector::rmsnorm_row(&tmp[..kvl], row, &mw.kv_a_layernorm, norm_eps);
    }

    let half = rd / 2;
    let cos = &rope.cos;
    let sin = &rope.sin;
    let wk = &tables.wk_t[l];
    let wv = &tables.wv[l];
    {
        let MlaCache { cache32, cache16, cache8, scale8, lat, kpe, q_abs, .. } = cache;
        for i in 0..n * heads {
            let t = i / heads;
            let h = i % heads;
            let ro = (pos + t) * half;
            let qo = t * q_stride + h * qk;
            rotate_interleaved(q, qo + nope, rd, cos, sin, ro);
            let ao = t * heads * aw + h * aw;
            let wo = h * kvl * nope;
            for j in 0..kvl {
                q_abs[ao + j] = vector::dot(&q[qo..qo + nope], &wk[wo + j * nope..wo + (j + 1) * nope]);
            }
            q_abs[ao + kvl..ao + kvl + rd].copy_from_slice(&q[qo + nope..qo + nope + rd]);
            if h == 0 {
                rotate_interleaved(kpe, t * rd, rd, cos, sin, ro);
                let s = pos + t;
                let lr = &lat[t * kvl..(t + 1) * kvl];
                let kr = &kpe[t * rd..(t + 1) * rd];
                if let Some(c) = cache32.as_mut() {
                    c[l][s * aw..s * aw + kvl].copy_from_slice(lr);
                    c[l][s * aw + kvl..s * aw + aw].copy_from_slice(kr);
                } else if let Some(c) = cache16.as_mut() {
                    for x in 0..kvl {
                        c[l][s * aw + x] = f32_to_f16(lr[x]);
                    }
                    for x in 0..rd {
                        c[l][s * aw + kvl + x] = f32_to_f16(kr[x]);
                    }
                } else if let (Some(c), Some(sc8)) = (cache8.as_mut(), scale8.as_mut()) {
                    let mut max = 0f32;
                    for &v in lr {
                        max = javamath::max(max, v.abs());
                    }
                    for &v in kr {
                        max = javamath::max(max, v.abs());
                    }
                    let sc = KvDtype::q8_scale(max);
                    sc8[l][s] = sc;
                    for x in 0..kvl {
                        c[l][s * aw + x] = KvDtype::q8(lr[x], sc);
                    }
                    for x in 0..rd {
                        c[l][s * aw + kvl + x] = KvDtype::q8(kr[x], sc);
                    }
                }
            }
        }
    }

    // attention over the cache: tiles of tokens x head ranges
    let ctx = cache.ctx;
    let tile = 1.max(8.min(32768 / (heads * ctx.max(1))));
    let tiles = n.div_ceil(tile);
    let mut chunks = heads.min(1.max((2 * threads).div_ceil(tiles)));
    let hpc = heads.div_ceil(chunks);
    chunks = heads.div_ceil(hpc);
    let scale = spec.scale;
    let max_rows = tile * heads;
    let mut scores = vec![0f32; max_rows * ctx];
    let mut inv = vec![0f32; max_rows];
    let mut lat_sums = vec![0f32; max_rows * kvl];
    let mut rowbuf = vec![0f32; aw];
    let q_abs = &cache.q_abs[..n * heads * aw];
    let fast = vector::fastmath();
    for i in 0..tiles * chunks {
        let h0 = (i % chunks) * hpc;
        let h1 = heads.min(h0 + hpc);
        let t0 = (tiles - 1 - i / chunks) * tile;
        let t1 = n.min(t0 + tile);
        let s_max = pos + t1;
        // scores
        for s in 0..s_max {
            let so = s * aw;
            let row: &[f32] = if let Some(c) = &cache.cache32 {
                &c[l][so..so + aw]
            } else {
                cache.expand_row(l, s, aw, &mut rowbuf);
                &rowbuf[..aw]
            };
            let t_start = t0.max((s as i64 - pos as i64).max(0) as usize);
            for t in t_start..t1 {
                let rbase = (t - t0) * hpc;
                for h in h0..h1 {
                    let r = rbase + h - h0;
                    let qo = t * heads * aw + h * aw;
                    scores[r * ctx + s] = vector::dot(&q_abs[qo..qo + aw], &row[..aw]) * scale;
                }
            }
        }
        // softmax and zero accumulators
        for t in t0..t1 {
            let len = pos + t + 1;
            for h in h0..h1 {
                let r = (t - t0) * hpc + h - h0;
                let sc = &mut scores[r * ctx..r * ctx + len];
                let mut max = f32::NEG_INFINITY;
                for &x in sc.iter() {
                    max = javamath::max(max, x);
                }
                let sum = vector::softmax_exp_with(sc, max, fast);
                inv[r] = 1.0 / sum;
                lat_sums[r * kvl..(r + 1) * kvl].fill(0.0);
            }
        }
        // weighted latent sum
        for s in 0..s_max {
            let so = s * aw;
            let row: &[f32] = if let Some(c) = &cache.cache32 {
                &c[l][so..so + aw]
            } else {
                cache.expand_row(l, s, kvl, &mut rowbuf);
                &rowbuf[..kvl]
            };
            let t_start = t0.max((s as i64 - pos as i64).max(0) as usize);
            for t in t_start..t1 {
                let rbase = (t - t0) * hpc;
                for h in h0..h1 {
                    let r = rbase + h - h0;
                    let w = scores[r * ctx + s] * inv[r];
                    vector::axpy(w, &row[..kvl], &mut lat_sums[r * kvl..(r + 1) * kvl]);
                }
            }
        }
        // W_kb_v[h] on the latent sum
        for t in t0..t1 {
            for h in h0..h1 {
                let r = (t - t0) * hpc + h - h0;
                let lo = r * kvl;
                let ao = t * o_stride + h * vd;
                let wo = h * vd * kvl;
                for j in 0..vd {
                    att[ao + j] = vector::dot(&wv[wo + j * kvl..wo + (j + 1) * kvl], &lat_sums[lo..lo + kvl]);
                }
            }
        }
    }
}
