//! Port of `metal/MlaMetal.java`: DeepSeek multi-head latent attention on the GPU.
//!
//! The absorbed projections of `kv_b_proj` are dequantized once per model and uploaded (`W_kb_k` as
//! `[heads][nope][kv_lora]`, `W_kb_v` as `[heads][kv_lora][v_dim]`); every slot owns the latent cache rows
//! `[c | k_pe]` of every layer (`ctx` rows of `kv_lora + rope` values: f32, half, or int8 with one f32 scale per row).
//! Projections, norms and the interleaved rotary slices reuse the generic kernels; `mla_lat_store`, `mla_absorb_q`
//! and `mla_apply_v` come from [`crate::kernels::MetalKernels`], and attention is the generic attention kernel's
//! `attention_mla[_h|_q8]` instantiation over one shared key/value row.
#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use crate::constants::MLA_MAX_PER;
use crate::device::MetalError;
use crate::kernels::{KvDtype as MetalKvDtype, MetalKernels, MlaDims};
use crate::metal::Buffer;
use jllm_base::{Error, Result};
use jllm_kv::KvDtype;
use jllm_model::attention::Mla;
use jllm_model::model_weights::ModelWeights;
use jllm_model::weights::{AttnWeights, MlaQuery, MlaWeights};

fn merr(e: MetalError) -> Error {
    Error::other(e)
}

fn local_kv(d: KvDtype) -> MetalKvDtype {
    match d {
        KvDtype::F32 => MetalKvDtype::F32,
        KvDtype::F16 => MetalKvDtype::F16,
        KvDtype::Q8 => MetalKvDtype::Q8,
        KvDtype::Q4 => MetalKvDtype::Q4,
    }
}

pub(crate) fn kv_suffix(d: KvDtype) -> &'static str {
    local_kv(d).suffix()
}

fn dims(m: &Mla) -> MlaDims {
    MlaDims {
        heads: m.heads as i32,
        kv_lora_rank: m.kv_lora_rank as i32,
        nope: m.nope as i32,
        rope: m.rope as i32,
        v_dim: m.v_dim as i32,
    }
}

struct LayerBufs {
    w: MlaWeights,
    q_proj: Option<Buffer>,
    q_a: Option<Buffer>,
    q_a_ln: Option<Buffer>,
    q_b: Option<Buffer>,
    kv_a: Buffer,
    k_pe: Buffer,
    kv_a_ln: Buffer,
    wk: Buffer,
    wv: Buffer,
}

/// Shared buffers of attention and the projections (per model, behind the backend's kernel lock for scratch).
pub struct MlaShared {
    pub q: Buffer,
    pub att: Buffer,
    pub scores: Buffer,
    pub xb: Buffer,
}

/// Per-model absorbed MLA projections and scratch buffers. Slots own the latent cache rows.
pub struct MlaMetal {
    spec: Mla,
    ctx: usize,
    kv: KvDtype,
    aw: usize,
    bufs: Vec<LayerBufs>,
    qa: Buffer,
    qa_norm: Buffer,
    lat: Buffer,
    lat_norm: Buffer,
    kpe: Buffer,
    q_abs: Buffer,
    o_lat: Buffer,
}

impl MlaMetal {
    pub fn new(
        weights: &ModelWeights,
        m: &Mla,
        ctx: usize,
        max_batch: usize,
        kv: KvDtype,
        k: &mut MetalKernels,
    ) -> Result<MlaMetal> {
        if !matches!(kv, KvDtype::F32 | KvDtype::F16 | KvDtype::Q8) {
            return Err(Error::invalid(format!("the Metal latent cache supports f32, f16 and q8, not {kv}")));
        }
        let kvl = m.kv_lora_rank;
        let aw = m.latent_dim();
        if !kvl.is_multiple_of(32) || !aw.is_multiple_of(32) || aw > (MLA_MAX_PER * 32) as usize || m.rope / 2 > 256 {
            return Err(Error::invalid(format!(
                "Metal MLA needs kv_lora_rank ({kvl}) and kv_lora_rank + rope ({aw}) that are multiples of 32 and <= {}",
                MLA_MAX_PER * 32
            )));
        }
        let c = &weights.arch.core();
        let layers = c.layers;
        let mut bufs = Vec::with_capacity(layers);
        for l in 0..layers {
            let lw = weights.decoder_layer(l);
            let AttnWeights::Mla(mw) = &lw.attn else {
                return Err(Error::invalid(format!("layer {l} has no MLA weights")));
            };
            let (q_proj, q_a, q_a_ln, q_b) = match &mw.query {
                MlaQuery::Proj(w) => (Some(k.wrap(w.data()).map_err(merr)?), None, None, None),
                MlaQuery::Lora { a, norm, b } => (
                    None,
                    Some(k.wrap(a.data()).map_err(merr)?),
                    Some(k.upload(norm).map_err(merr)?),
                    Some(k.wrap(b.data()).map_err(merr)?),
                ),
            };
            let wk = mw.kv_b_keys(m, false);
            let wv = mw.kv_b_values(m, true);
            bufs.push(LayerBufs {
                w: mw.clone(),
                q_proj,
                q_a,
                q_a_ln,
                q_b,
                kv_a: k.wrap(mw.kv_a.data()).map_err(merr)?,
                k_pe: k.wrap(mw.k_pe.data()).map_err(merr)?,
                kv_a_ln: k.upload(&mw.kv_a_layernorm).map_err(merr)?,
                wk: k.upload(&wk).map_err(merr)?,
                wv: k.upload(&wv).map_err(merr)?,
            });
        }
        let qa = k.scratch((max_batch * m.q_lora_rank.max(1) * 4) as u64).map_err(merr)?;
        let qa_norm = k.scratch((max_batch * m.q_lora_rank.max(1) * 4) as u64).map_err(merr)?;
        let lat = k.scratch((max_batch * kvl * 4) as u64).map_err(merr)?;
        let lat_norm = k.scratch((max_batch * kvl * 4) as u64).map_err(merr)?;
        let kpe = k.scratch((max_batch * m.rope * 4) as u64).map_err(merr)?;
        let q_abs = k.scratch((max_batch * m.heads * aw * 4) as u64).map_err(merr)?;
        let o_lat = k.scratch((max_batch * m.heads * kvl * 4) as u64).map_err(merr)?;
        Ok(MlaMetal {
            spec: m.clone(),
            ctx,
            kv,
            aw,
            bufs,
            qa,
            qa_norm,
            lat,
            lat_norm,
            kpe,
            q_abs,
            o_lat,
        })
    }

    /// Allocates one slot's latent caches, one per layer, `ctx` rows of `cache_row_bytes()`.
    pub fn new_slot_caches(&self, ctx: usize, k: &mut MetalKernels) -> Result<Vec<Buffer>> {
        let row = self.cache_row_bytes();
        let mut cache = Vec::with_capacity(self.bufs.len());
        for _ in 0..self.bufs.len() {
            let bytes = (ctx * row) as u64;
            let b = k.scratch(bytes).map_err(merr)?;
            k.row_indexed(&b, row as u64);
            cache.push(b);
        }
        Ok(cache)
    }

    /// Bytes of one latent cache row of the cache dtype (f32: 4*aw, f16: 2*aw, q8: aw + 4).
    pub fn cache_row_bytes(&self) -> usize {
        self.kv.row_bytes(self.aw, 1)
    }

    /// The saved row layout, as `MlaCache::format`: `f16` / `f32`, layers and width (q8 is not saved).
    pub fn format(&self) -> String {
        format!("{} layers={} width={}", if self.kv == KvDtype::F16 { "f16" } else { "f32" }, self.bufs.len(), self.aw)
    }

    /// Saved row size for f32 / f16 (`aw` values, no q8 scales).
    pub fn row_bytes(&self) -> usize {
        self.aw * if self.kv == KvDtype::F16 { 2 } else { 4 }
    }

    pub fn layers(&self) -> usize {
        self.bufs.len()
    }

    pub fn ctx(&self) -> usize {
        self.ctx
    }

    pub fn spec(&self) -> &Mla {
        &self.spec
    }

    /// Reads `input` (normalized with `norm` on the fly when `Some`, else already normalized), runs layer `l` for `n`
    /// tokens at `pos`, writes the attention output `[n, heads * v_dim]` to `shared.att` (rounding through `o_lat` and
    /// `mla_apply_v`).
    pub fn run(
        &self,
        k: &mut MetalKernels,
        l: usize,
        n: usize,
        pos: usize,
        cache: &[Buffer],
        shared: &MlaShared,
        input: Buffer,
        norm: Option<&Buffer>,
        cos: &Buffer,
        sin: &Buffer,
    ) -> Result<()> {
        let b = &self.bufs[l];
        let mw = &b.w;
        let m = &self.spec;
        let heads = m.heads;
        let qk = m.qk_dim();
        let nope = m.nope;
        let rd = m.rope;
        let kvl = m.kv_lora_rank;
        let aw = self.aw;
        let ccache = cache[l];
        let xb = shared.xb;
        let q = shared.q;
        let att = shared.att;
        let scores = shared.scores;
        let qa = self.qa;
        let qa_norm = self.qa_norm;
        let lat = self.lat;
        let lat_norm = self.lat_norm;
        let kpe = self.kpe;
        let q_abs = self.q_abs;
        let o_lat = self.o_lat;
        let row_bytes = self.cache_row_bytes() as u64;
        k.begin_independent();
        match &mw.query {
            MlaQuery::Proj(w) => k.matmul(w, b.q_proj.as_ref().expect("q_proj"), &input, 0, &q, 0, n as i32, false, norm, 0.0, None).map_err(merr)?,
            MlaQuery::Lora { a, .. } => k.matmul(a, b.q_a.as_ref().expect("q_a"), &input, 0, &qa, 0, n as i32, false, norm, 0.0, None).map_err(merr)?,
        }
        k.matmul(&mw.kv_a, &b.kv_a, &input, 0, &lat, 0, n as i32, false, norm, 0.0, None).map_err(merr)?;
        k.matmul(&mw.k_pe, &b.k_pe, &input, 0, &kpe, 0, n as i32, false, norm, 0.0, None).map_err(merr)?;
        k.end_independent();
        if let MlaQuery::Lora { b: qb, .. } = &mw.query {
            k.begin_independent();
            k.rmsnorm(&qa, 0, b.q_a_ln.as_ref().expect("q_a_ln"), &qa_norm, n as i32, m.q_lora_rank as i32).map_err(merr)?;
            k.rmsnorm(&lat, 0, &b.kv_a_ln, &lat_norm, n as i32, kvl as i32).map_err(merr)?;
            k.end_independent();
            k.begin_independent();
            k.matmul(qb, b.q_b.as_ref().expect("q_b"), &qa_norm, 0, &q, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
        } else {
            k.begin_independent();
            k.rmsnorm(&lat, 0, &b.kv_a_ln, &lat_norm, n as i32, kvl as i32).map_err(merr)?;
        }
        k.rope(true, false, &kpe, &kpe, 0, &kpe, 0, None, None, cos, sin, rd as i32, rd as i32, rd as i32, 1, 0, pos as i32, 0, (rd / 2) as i32, n as i32).map_err(merr)?;
        k.end_independent();
        k.begin_independent();
        k.rope(true, false, &q, &q, 0, &q, 0, None, None, cos, sin, qk as i32, (heads * qk) as i32, (heads * qk) as i32, heads as i32, 0, pos as i32, nope as i32, (rd / 2) as i32, n as i32).map_err(merr)?;
        k.mla_lat_store(self.kv_of(), &lat_norm, &kpe, &ccache, pos as u64 * row_bytes, &dims(m), n as i32).map_err(merr)?;
        k.end_independent();
        k.mla_absorb_q(&q, &b.wk, &q_abs, &dims(m), n as i32).map_err(merr)?;
        let stride = (row_bytes / self.kv.bytes() as u64) as i32;
        let kernel = format!("attention_mla{}", kv_suffix(self.kv));
        k.attention(&kernel, 1, &q_abs, &ccache, &ccache, &o_lat, &scores, heads as i32, 1, aw as i32, kvl as i32, pos as i32, self.ctx as i32, m.scale, (heads * aw) as i32, stride, stride, (heads * kvl) as i32, 0, 0.0, n as i32, crate::kernels::AttnExtra::NONE).map_err(merr)?;
        k.mla_apply_v(&o_lat, &b.wv, &att, &dims(m), n as i32).map_err(merr)?;
        let _ = xb;
        Ok(())
    }

    /// [`run`](Self::run) for a batched decode step: row `t` of `xb` is one token of the conversation whose latent cache
    /// is `caches[t]`, at `positions[t]` (Java `MlaMetal.runRows`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_rows(
        &self,
        k: &mut MetalKernels,
        l: usize,
        n: usize,
        caches: &[Buffer],
        positions: &[usize],
        shared: &MlaShared,
        cos: &Buffer,
        sin: &Buffer,
    ) -> Result<()> {
        let b = &self.bufs[l];
        let mw = &b.w;
        let m = &self.spec;
        let heads = m.heads;
        let qk = m.qk_dim();
        let nope = m.nope;
        let rd = m.rope;
        let kvl = m.kv_lora_rank;
        let aw = self.aw;
        let xb = shared.xb;
        let q = shared.q;
        let att = shared.att;
        let scores = shared.scores;
        let qa = self.qa;
        let qa_norm = self.qa_norm;
        let lat = self.lat;
        let lat_norm = self.lat_norm;
        let kpe = self.kpe;
        let q_abs = self.q_abs;
        let o_lat = self.o_lat;
        let row_bytes = self.cache_row_bytes() as u64;
        k.begin_independent();
        match &mw.query {
            MlaQuery::Proj(w) => k.matmul(w, b.q_proj.as_ref().expect("q_proj"), &xb, 0, &q, 0, n as i32, false, None, 0.0, None).map_err(merr)?,
            MlaQuery::Lora { a, .. } => k.matmul(a, b.q_a.as_ref().expect("q_a"), &xb, 0, &qa, 0, n as i32, false, None, 0.0, None).map_err(merr)?,
        }
        k.matmul(&mw.kv_a, &b.kv_a, &xb, 0, &lat, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
        k.matmul(&mw.k_pe, &b.k_pe, &xb, 0, &kpe, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
        k.end_independent();
        k.begin_independent();
        if matches!(&mw.query, MlaQuery::Lora { .. }) {
            k.rmsnorm(&qa, 0, b.q_a_ln.as_ref().expect("q_a_ln"), &qa_norm, n as i32, m.q_lora_rank as i32).map_err(merr)?;
        }
        k.rmsnorm(&lat, 0, &b.kv_a_ln, &lat_norm, n as i32, kvl as i32).map_err(merr)?;
        k.end_independent();
        if let MlaQuery::Lora { b: qb, .. } = &mw.query {
            k.matmul(qb, b.q_b.as_ref().expect("q_b"), &qa_norm, 0, &q, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
        }
        k.begin_independent();
        for (t, &position) in positions.iter().enumerate().take(n) {
            let q_off = (t * heads * qk * 4) as u64;
            let kpe_off = (t * rd * 4) as u64;
            k.rope_row(true, false, &q, q_off, &q, q_off, &q, q_off, None, None, cos, sin, qk as i32, (heads * qk) as i32, (heads * qk) as i32, heads as i32, 0, position as i32, nope as i32, (rd / 2) as i32).map_err(merr)?;
            k.rope_row(true, false, &kpe, kpe_off, &kpe, kpe_off, &kpe, kpe_off, None, None, cos, sin, rd as i32, rd as i32, rd as i32, 1, 0, position as i32, 0, (rd / 2) as i32).map_err(merr)?;
        }
        k.end_independent();
        k.begin_independent();
        for t in 0..n {
            k.mla_lat_store_row(self.kv_of(), &lat_norm, (t * kvl * 4) as u64, &kpe, (t * rd * 4) as u64, &caches[t], positions[t] as u64 * row_bytes, &dims(m)).map_err(merr)?;
        }
        k.end_independent();
        k.mla_absorb_q(&q, &b.wk, &q_abs, &dims(m), n as i32).map_err(merr)?;
        let stride = (row_bytes / self.kv.bytes() as u64) as i32;
        let kernel = format!("attention_mla{}", kv_suffix(self.kv));
        let score_bytes = shared.scores.size() as usize;
        let slice_rows = (score_bytes / (heads * self.ctx * 4)).max(1);
        k.begin_independent();
        for t in 0..n {
            if t % slice_rows == 0 {
                k.end_independent();
                k.begin_independent();
            }
            k.row_scores((t % slice_rows) as u64 * heads as u64 * self.ctx as u64 * 4);
            k.attention_row(&kernel, 1, &q_abs, (t * heads * aw * 4) as u64, &caches[t], &caches[t], &o_lat, (t * heads * kvl * 4) as u64, &scores, heads as i32, 1, aw as i32, kvl as i32, positions[t] as i32, self.ctx as i32, m.scale, (heads * aw) as i32, stride, stride, (heads * kvl) as i32, 0, 0.0, crate::kernels::AttnExtra::NONE).map_err(merr)?;
        }
        k.end_independent();
        k.row_scores(0);
        k.mla_apply_v(&o_lat, &b.wv, &att, &dims(m), n as i32).map_err(merr)?;
        Ok(())
    }

    fn kv_of(&self) -> MetalKvDtype {
        local_kv(self.kv)
    }
}
