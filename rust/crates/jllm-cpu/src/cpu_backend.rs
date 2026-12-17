//! Port of cpu/CpuBackend.java (C6a dense path and C6b): decoder forward passes on the CPU for grouped-query attention
//! (with attention sinks, chunked attention, temperature, L2 / value norms, K = V, per-layer head shapes, the cache
//! formats of chapter 10, and the paged / sparse cache of C5) and DeepSeek's latent attention, mixture-of-experts layers
//! (with the three routers), images (embeddings, bidirectional spans, deepstack, M-RoPE), batched and mixed passes,
//! rollback, the greedy pipe, and saved / copied state. The model / slot split is that of docs/30 §30.4: [`DenseModel`]
//! (shared, immutable, `Model`) holds the weights, the thread pool, the base rope tables, the absorbed MLA projections
//! and the batched-pass scratch; [`CpuSlot`] (`SlotState`) holds one conversation's cache, its rope tables and buffers.
//!
//! See `rust/docs/16-cpu-backend.md` (C6a) and `rust/docs/21-cpu-moe-mla-paged.md` (C6b / C5).
#![forbid(unsafe_code)]

use std::io::{Read, Write};
use std::sync::{Arc, Mutex};

use jllm_base::{Error, Result};
use jllm_formats::QTensor;
use jllm_kv::{KvDtype, KvPool, KvSparse, KvStorage, dtype, q4};
use jllm_model::attention::{Attention, Gqa};
use jllm_model::backend::{BatchRow, GreedyPipe, Model, Segment, SegmentLogits, SlotState, StateReader, StateSnapshot};
use jllm_model::decoder::Decoder;
use jllm_model::gemma_math;
use jllm_model::mlp::{Activation as MlpActivation, Mlp};
use jllm_model::model_weights::ModelWeights;
use jllm_model::rope::{Pairing, Rope, RopePositions, RopeTable, rotate_interleaved};
use jllm_model::weights::{AttnWeights, MlpWeights};

use crate::kv::paged::cpu_of;
use crate::kv::{AttnOpts, HeadShape, KvCache, PagedKv};
use crate::level::Level;
use crate::matmul::CpuMatmul;
use crate::mla::{MlaCache, MlaTables};
use crate::moe::{self, MoeScratch};
use crate::pool::ThreadPool;
use crate::vector;

/// How a [`DenseModel`] is built (Java: the arguments of `new CpuBackend(w, ctx, maxBatch, threads, kvDtype, int8)`).
#[derive(Clone, Debug, PartialEq)]
pub struct CpuOptions {
    /// Context length: the KV capacity and the length of the rope tables.
    pub ctx: usize,
    /// Most tokens per [`Model::forward`] call (the prefill chunk) and the rows of the activation buffers.
    pub max_batch: usize,
    /// Threads of the pool (Java `threads`; the pool is owned by the model).
    pub threads: usize,
    /// The element type of the flat KV cache (f32, f16, q8, q4).
    pub kv_dtype: KvDtype,
    /// Quantize single-token activations to int8 for the integer dot products (`backend.cpu.int8-activations`).
    pub int8: bool,
    /// `jllm.cpu.deterministic`: multi-token matmuls go token by token through the single-token kernels (docs/07 §7.14).
    pub deterministic: bool,
}

/// The activation rows of one slot (or of the shared batched-pass scratch): row-major `[max_batch][width]`.
struct Scratch {
    x: Vec<f32>,
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    gate_up: Vec<f32>,
    hidden: Vec<f32>,
    tmp: Vec<f32>,
    head_tmp: Vec<f32>,
    ones: Vec<f32>,
}

impl Scratch {
    fn new(max_batch: usize, dim: usize, q_width: usize, kv_width: usize, out_width: usize, max_mlp: usize, tmp_len: usize, head_dim: usize) -> Scratch {
        Scratch {
            x: vec![0.0; max_batch * dim],
            xb: vec![0.0; max_batch * dim],
            q: vec![0.0; max_batch * q_width],
            k: vec![0.0; max_batch * kv_width],
            v: vec![0.0; max_batch * kv_width],
            att: vec![0.0; max_batch * out_width.max(q_width)],
            gate_up: vec![0.0; max_batch * 2 * max_mlp.max(1)],
            hidden: vec![0.0; max_batch * max_mlp.max(1)],
            tmp: vec![0.0; tmp_len.max(1)],
            head_tmp: Vec::new(),
            ones: vec![1.0; head_dim.max(1)],
        }
    }
}

/// The shared scratch of the batched and mixed passes (`forwardBatch` / `forwardMixed`): Java lends one member's
/// fields; here the model owns them under a mutex (the device lock of docs/30 §30.4).
struct BatchState {
    buf: Scratch,
    mix_q: Vec<f32>,
    mix_k: Vec<f32>,
    mix_v: Vec<f32>,
    mix_att: Vec<f32>,
    mix_out: Vec<f32>,
    mm: CpuMatmul,
    moe: Option<MoeScratch>,
}

/// One conversation's cache: the flat cache of all layers, the paged cache (C5), one flat cache per layer (Gemma 4's
/// per-layer shapes), or the latent cache (DeepSeek MLA).
enum KvSlot {
    Flat(KvCache),
    Paged(PagedKv),
    PerLayer(Vec<KvCache>),
    Mla(MlaCache),
}

impl KvSlot {
    fn store(&mut self, layer: usize, pos: usize, k: &[f32], v: &[f32], n: usize) {
        match self {
            KvSlot::Flat(c) => c.store(layer, pos, k, v, n),
            KvSlot::Paged(c) => c.store(layer, pos, k, v, n),
            KvSlot::PerLayer(caches) => caches[layer].store(0, pos, k, v, n),
            KvSlot::Mla(_) => unreachable!("MLA stores inside its own cache"),
        }
    }

    fn attention(&mut self, pool: &ThreadPool, layer: usize, n: usize, pos: usize, q: &[f32], att: &mut [f32], opts: &AttnOpts<'_>) {
        match self {
            KvSlot::Flat(c) => c.attention(pool, layer, n, pos, q, att, opts),
            KvSlot::Paged(c) => c.attention(pool, layer, n, pos, q, att, opts),
            KvSlot::PerLayer(v) => v[layer].attention(pool, 0, n, pos, q, att, opts),
            KvSlot::Mla(_) => unreachable!("MLA attends inside its own cache"),
        }
    }

    fn paged_mut(&mut self) -> Option<&mut PagedKv> {
        match self {
            KvSlot::Paged(c) => Some(c),
            _ => None,
        }
    }

}

/// The shared half of the CPU backend (see the module comment).
pub struct DenseModel {
    weights: Arc<ModelWeights>,
    opts: CpuOptions,
    pool: Arc<ThreadPool>,
    /// One base table per [`Decoder::rope_tables`] entry, over `ctx` positions (slots clone them for custom positions).
    ropes: Vec<Rope>,
    /// [`Model::state_format`]: `"kv "` + cache format, `"mla "` + latent format, or `None` (per-layer shapes, q8 MLA).
    state_format: Option<String>,
    name: String,
    /// The effective KV dtype after the q4 fallbacks (special attention / latent cache / unsupported head size).
    kv_dtype: KvDtype,
    per_layer: bool,
    mla: bool,
    kv_pool: Option<Arc<KvPool>>,
    mla_tables: Option<MlaTables>,
    // Buffer geometry (the widest layer).
    q_width: usize,
    kv_width: usize,
    out_width: usize,
    tmp_len: usize,
    max_mlp: usize,
    max_experts: usize,
    max_top_k: usize,
    max_moe_dim: usize,
    head_dim: usize,
    batch: Mutex<BatchState>,
}

/// One conversation's mutable state of a [`DenseModel`] (Java's per-backend fields).
pub struct CpuSlot {
    kv: KvSlot,
    /// The quantized matmul of this slot: its own activation quantizer and int8 scratch, the shared pool.
    mm: CpuMatmul,
    buf: Scratch,
    moe: Option<MoeScratch>,
    /// This slot's rope tables (`set_rope_positions` changes only the slot).
    ropes: Vec<Rope>,
    /// First cache slot whose rotary rows are not the plain ones (Java `ropeCustomFrom`), `None` = all plain.
    rope_custom_from: Option<usize>,
    /// The model weights this slot belongs to (`Arc::as_ptr`), checked by the batched passes.
    owner_id: usize,
    /// Rollback bookkeeping: armed by `checkpoint_state`, then the next pass's start position (Java KV caches need
    /// nothing restored: later positions are overwritten; only a paged table is truncated).
    armed: bool,
    armed_pos: Option<usize>,
}

/// Whether a grouped-query layer needs sinks / chunked attention / attention temperature at this context
/// (Java `CpuBackend.anySpecial`).
pub fn any_special(d: &Decoder, ctx: usize) -> bool {
    d.layers.iter().any(|s| match &s.attn {
        Attention::Gqa(g) => g.for_context(ctx).special(),
        Attention::Mla(_) => false,
    })
}

fn recent() -> usize {
    dtype::q4_recent().max(0) as usize
}

/// `KvCache.format` for a cache that is about to be built, computed without allocating its arrays.
fn flat_format_ctx(dtype: KvDtype, layers: usize, shape: HeadShape, ctx: usize, recent: usize, rotate_q8: bool) -> String {
    let mut dt = dtype;
    if dt == KvDtype::Q4 && !q4::supports(shape.head_dim) {
        dt = KvDtype::Q8;
    }
    let mut s = dt.to_string();
    if dt == KvDtype::Q8 && rotate_q8 && q4::supports(shape.head_dim) {
        s.push_str(" rot");
    }
    if dt == KvDtype::Q4 {
        let r = recent.min(ctx);
        if r > 0 {
            s.push_str(&format!(" recent={r}"));
        }
    }
    s.push_str(&format!(" layers={} kvDim={} headDim={}", layers, shape.kv_dim(), shape.head_dim));
    s
}

/// The head shape of layer `l` (GQA only).
fn layer_shape(dec: &Decoder, l: usize) -> Result<HeadShape> {
    match &dec.layers[l].attn {
        Attention::Gqa(g) => Ok(HeadShape::new(g.heads, g.kv_heads, g.head_dim)),
        Attention::Mla(_) => Err(Error::Unsupported("the per-layer shapes are only implemented for grouped-query attention".into())),
    }
}

/// Checks that every layer is something this backend runs (WP C6b): GQA with all the optional pieces or MLA, and a
/// dense GLU / MoE feed-forward. Returns whether the layers have per-layer attention shapes.
fn check_supported(dec: &Decoder) -> Result<()> {
    let uniform = dec.uniform_shape();
    let first = &dec.layers[0].attn;
    if !uniform && !matches!(first, Attention::Gqa(_)) {
        return Err(Error::Unsupported("per-layer attention shapes are only implemented for grouped-query attention".into()));
    }
    if uniform && matches!(first, Attention::Mla(_)) && dec.layers.iter().any(|s| !matches!(s.attn, Attention::Mla(_))) {
        return Err(Error::Unsupported("a decoder cannot mix latent and grouped-query attention".into()));
    }
    for (l, spec) in dec.layers.iter().enumerate() {
        match &spec.attn {
            Attention::Gqa(_) => {}
            Attention::Mla(_) => {}
        }
        match &spec.mlp {
            Mlp::Dense(d) if d.act == MlpActivation::Relu2 => {
                return Err(Error::Unsupported(format!("DenseModel cannot run the relu-squared MLP (layer {l})")));
            }
            Mlp::Dense(_) | Mlp::Moe(_) => {}
        }
    }
    Ok(())
}

fn mla_spec(dec: &Decoder) -> Result<&jllm_model::attention::Mla> {
    match &dec.layers[0].attn {
        Attention::Mla(m) => Ok(m),
        _ => Err(Error::invalid("not a latent-attention decoder")),
    }
}

impl DenseModel {
    /// Builds the shared half for `weights` with a flat cache per slot.
    pub fn new(weights: Arc<ModelWeights>, opts: CpuOptions) -> Result<DenseModel> {
        DenseModel::new_with_pool(weights, opts, None)
    }

    /// Builds the shared half for `weights`; `kv_pool` makes grouped-query slots use the paged cache (C5).
    pub fn new_with_pool(weights: Arc<ModelWeights>, opts: CpuOptions, kv_pool: Option<Arc<KvPool>>) -> Result<DenseModel> {
        if opts.ctx == 0 || opts.max_batch == 0 || opts.threads == 0 {
            return Err(Error::invalid(format!(
                "ctx, max_batch and threads must be positive (got {}, {}, {})",
                opts.ctx, opts.max_batch, opts.threads
            )));
        }
        let dec = weights
            .decoder()
            .map_err(|e| Error::invalid(format!("DenseModel runs decoder models, and this model is not one ({e})")))?;
        check_supported(dec)?;
        let c = &dec.core;
        if c.max_positions > 0 && opts.ctx > c.max_positions as usize {
            eprintln!(
                "warning: context {} exceeds the model's max_position_embeddings ({}); RoPE positions beyond the training length are extrapolated",
                opts.ctx, c.max_positions
            );
        }
        let per_layer = !dec.uniform_shape();
        let mla = matches!(dec.layers[0].attn, Attention::Mla(_));
        let mut kv_dtype = opts.kv_dtype;
        let mut state_format = None;
        let mut mla_tables = None;
        if per_layer {
            if kv_dtype == KvDtype::Q4 && any_special(dec, opts.ctx) {
                kv_dtype = KvDtype::Q8;
            }
        } else if let Attention::Gqa(g) = &dec.layers[0].attn {
            if kv_dtype == KvDtype::Q4 && any_special(dec, opts.ctx) {
                eprintln!(
                    "note: backend.kv-dtype=q4 is not implemented for attention sinks, chunked attention or attention temperature (gpt-oss, Llama 4), using q8"
                );
                kv_dtype = KvDtype::Q8;
            }
            let shape = HeadShape::new(g.heads, g.kv_heads, g.head_dim);
            let f = flat_format_ctx(kv_dtype, c.layers, shape, opts.ctx, recent(), dtype::q8_rotate());
            state_format = Some(format!("kv {f}"));
        } else if let Attention::Mla(m) = &dec.layers[0].attn {
            if kv_dtype == KvDtype::Q4 {
                eprintln!("note: backend.kv-dtype=q4 is not implemented for DeepSeek's latent cache, using q8");
                kv_dtype = KvDtype::Q8;
            }
            let format = if kv_dtype == KvDtype::Q8 { None } else { Some(format!("{} layers={} width={}", kv_dtype, c.layers, m.latent_dim())) };
            if let Some(f) = format {
                state_format = Some(format!("mla {f}"));
            }
            mla_tables = Some(MlaTables::new(&weights, dec)?);
        }
        // q4 on a head size without whole groups becomes q8 inside the cache; record the effective type
        let effective = if kv_dtype == KvDtype::Q4 {
            let hd = match &dec.layers[0].attn {
                Attention::Gqa(g) => g.head_dim,
                Attention::Mla(m) => m.nope + m.rope,
            };
            if !q4::supports(hd) { KvDtype::Q8 } else { kv_dtype }
        } else {
            kv_dtype
        };

        let ropes: Vec<Rope> = dec.rope_tables.iter().map(|t| Rope::new(t, opts.ctx)).collect();
        let mut q_width = 0usize;
        let mut kv_width = 0usize;
        let mut out_width = 0usize;
        let mut head_dim = 0usize;
        let mut tmp_len = c.dim;
        for l in 0..c.layers {
            match &dec.layers[l].attn {
                Attention::Gqa(g) => {
                    q_width = q_width.max(g.q_dim());
                    kv_width = kv_width.max(g.kv_dim());
                    out_width = out_width.max(g.out_dim());
                    head_dim = head_dim.max(g.head_dim);
                }
                Attention::Mla(m) => {
                    q_width = q_width.max(m.heads * m.qk_dim());
                    out_width = out_width.max(m.heads * m.v_dim);
                    head_dim = head_dim.max(m.nope + m.rope);
                    tmp_len = tmp_len.max(m.q_lora_rank.max(1)).max(m.kv_lora_rank);
                }
            }
        }
        tmp_len = tmp_len.max(head_dim);
        let max_mlp = dec.max_mlp_dim();
        let max_experts = dec.max_experts();
        let max_top_k = dec.max_top_k();
        let max_moe_dim = dec.max_moe_dim();
        let batch_mm = CpuMatmul::new(pool_from_threads(opts.threads), opts.int8, opts.deterministic);
        // Reuse a single pool Arc for both the batch matmul and the model: build the pool before the matmul.
        let pool = batch_mm.pool().clone();
        let batch = BatchState {
            buf: Scratch::new(opts.max_batch, c.dim, q_width, kv_width, out_width, max_mlp, tmp_len, head_dim),
            mix_q: vec![0.0; opts.max_batch * q_width],
            mix_k: vec![0.0; opts.max_batch * kv_width],
            mix_v: vec![0.0; opts.max_batch * kv_width],
            mix_att: vec![0.0; opts.max_batch * out_width.max(q_width)],
            mix_out: Vec::new(),
            mm: batch_mm,
            moe: if max_experts > 0 { Some(MoeScratch::new(opts.max_batch, max_top_k, max_experts, max_moe_dim, c.dim)) } else { None },
        };
        let mut name = format!("cpu ({}", Level::active().name());
        if opts.int8 {
            name.push_str(", int8 activations");
        }
        if opts.deterministic {
            name.push_str(", deterministic");
        }
        if vector::fastmath() {
            name.push_str(", fastmath");
        }
        name.push_str(&format!(", {} threads)", opts.threads));
        // If a pool was supplied for an unsupported model kind, ignore it like Java does for per-layer / MLA.
        let kv_pool = if per_layer || mla { None } else { kv_pool };
        if let Some(pool) = &kv_pool
            && let Some(cpu) = pool.storage().as_any().and_then(|a| a.downcast_ref::<crate::kv::CpuKvStorage>())
        {
            // the paged cache's format is the storage's layout (its rotated q8 / dtype may come from the pool)
            let ty = cpu.dtype;
            let mut f = ty.to_string();
            if cpu.rotate {
                f.push_str(" rot");
            }
            f.push_str(&format!(" layers={} kvDim={} headDim={}", cpu.layers, cpu.kv_dim, cpu.head_dim));
            state_format = Some(format!("kv {f}"));
        }
        Ok(DenseModel {
            weights,
            opts,
            pool,
            ropes,
            state_format,
            name,
            kv_dtype: effective,
            per_layer,
            mla,
            kv_pool,
            mla_tables,
            q_width,
            kv_width,
            out_width,
            tmp_len,
            max_mlp,
            max_experts,
            max_top_k,
            max_moe_dim,
            head_dim,
            batch: Mutex::new(batch),
        })
    }

    /// A model over a paged KV pool (`new CpuBackend(w, ctx, maxBatch, threads, kvDtype, int8, kvPool)`).
    pub fn new_paged(weights: Arc<ModelWeights>, opts: CpuOptions, pool: Arc<KvPool>) -> Result<DenseModel> {
        DenseModel::new_with_pool(weights, opts, Some(pool))
    }

    /// `CpuBackend.newKvPool`: a shared pool of KV blocks for `w`, or `None` for models whose cache cannot be paged
    /// (per-layer head shapes, latent attention, q4).
    pub fn new_kv_pool(
        weights: &ModelWeights,
        ctx: usize,
        slots: usize,
        kv_dtype: KvDtype,
        block_tokens: usize,
        pool_tokens: i64,
        rotate_q8: bool,
    ) -> Result<Option<Arc<KvPool>>> {
        DenseModel::new_kv_pool_with_tier(weights, ctx, slots, kv_dtype, block_tokens, pool_tokens, rotate_q8, None, None)
    }

    /// [`DenseModel::new_kv_pool`] with the SSD tier (`tier.hotBytes()` / `tier.dir()` of docs/26).
    #[allow(clippy::too_many_arguments)]
    pub fn new_kv_pool_with_tier(
        weights: &ModelWeights,
        ctx: usize,
        slots: usize,
        kv_dtype: KvDtype,
        block_tokens: usize,
        pool_tokens: i64,
        rotate_q8: bool,
        hot_bytes: Option<u64>,
        tier_dir: Option<&std::path::Path>,
    ) -> Result<Option<Arc<KvPool>>> {
        let arch = weights.decoder()?;
        let Attention::Gqa(g) = &arch.layers[0].attn else {
            return Ok(None);
        };
        if !arch.uniform_shape() || kv_dtype == KvDtype::Q4 {
            return Ok(None);
        }
        let shape = HeadShape::new(g.heads, g.kv_heads, g.head_dim);
        let st = Arc::new(crate::kv::CpuKvStorage::with_options(
            kv_dtype,
            arch.core.layers,
            shape,
            block_tokens,
            rotate_q8,
            KvSparse::get().enabled,
        )?);
        if let (Some(h), Some(dir)) = (hot_bytes, tier_dir)
            && h > 0
        {
            st.set_hot_budget(h, &dir.join("slabs"))?;
        }
        let per_seq = ctx.div_ceil(block_tokens) + 2;
        let blocks_i64 = if pool_tokens > 0 { (pool_tokens + block_tokens as i64 - 1) / block_tokens as i64 } else { slots.max(1) as i64 * per_seq as i64 };
        if blocks_i64 > (i32::MAX as i64 - 16) {
            return Err(Error::invalid(format!("backend.kv-pool-tokens {pool_tokens} needs more than 2^31 blocks")));
        }
        let blocks = blocks_i64.max(1) as usize;
        let format = format!(
            "paged {}{} layers={} kvDim={} headDim={} block={}",
            kv_dtype,
            if st.rotate { " rot" } else { "" },
            arch.core.layers,
            g.kv_dim(),
            g.head_dim,
            block_tokens
        );
        let storage: Arc<dyn KvStorage> = st;
        let pool = KvPool::new(storage, blocks, format)?;
        Ok(Some(pool))
    }

    /// The weights this model runs.
    pub fn weights(&self) -> &Arc<ModelWeights> {
        &self.weights
    }

    /// The options the model was built with.
    pub fn options(&self) -> &CpuOptions {
        &self.opts
    }

    /// The pool used by paged slots, if any.
    pub fn kv_pool(&self) -> Option<&Arc<KvPool>> {
        self.kv_pool.as_ref()
    }

    /// Java `CpuBackend.configureBatchInt8Rows`: applies `backend.cpu.batch-int8-rows` process-wide.
    pub fn configure_batch_int8_rows(rows: usize) {
        crate::matmul::configure_few_rows(rows);
    }

    /// Java `CpuBackend.slabCounts`: the slabs of a CPU pool's blocks in memory and in memory-mapped files, or `None`
    /// for another pool.
    pub fn slab_counts(pool: &KvPool) -> Option<(usize, usize)> {
        pool.storage().as_any().and_then(|a| a.downcast_ref::<crate::kv::CpuKvStorage>()).map(|st| st.slab_counts())
    }

    /// For tests and studies (docs/27): record the blocks the last sparse row selected per kv head
    /// (Java `CpuBackend.recordSparseSelection`). Does nothing on a non-paged slot.
    pub fn record_sparse_selection(&self, slot: &mut dyn SlotState) -> Result<()> {
        let s = slot_mut(slot)?;
        if let KvSlot::Paged(p) = &mut s.kv {
            p.record_sparse_selection();
        }
        Ok(())
    }

    /// The blocks the last sparse row selected per kv head (Java `CpuBackend.lastSparseSelection`), if the slot is
    /// paged and selection was recorded.
    pub fn last_sparse_selection<'a>(&self, slot: &'a dyn SlotState) -> Option<&'a [Vec<u32>]> {
        let s = slot_ref(slot).ok()?;
        match &s.kv {
            KvSlot::Paged(p) => p.last_sparse_selection(),
            _ => None,
        }
    }

    fn dec(&self) -> Result<&Decoder> {
        self.weights.decoder()
    }

    fn weights_id(&self) -> usize {
        Arc::as_ptr(&self.weights) as usize
    }

    fn new_scratch(&self) -> Scratch {
        Scratch::new(
            self.opts.max_batch,
            self.weights.arch.core().dim,
            self.q_width,
            self.kv_width,
            self.out_width,
            self.max_mlp,
            self.tmp_len,
            self.head_dim,
        )
    }

    fn new_moe(&self) -> Option<MoeScratch> {
        if self.max_experts > 0 {
            Some(MoeScratch::new(
                self.opts.max_batch,
                self.max_top_k.max(1),
                self.max_experts,
                self.max_moe_dim,
                self.weights.arch.core().dim,
            ))
        } else {
            None
        }
    }

    /// One conversation's state (Java constructor's per-backend cache).
    fn new_cpu_slot(&self) -> Result<CpuSlot> {
        let dec = self.dec()?;
        let c = &dec.core;
        let mb = self.opts.max_batch;
        let kv = if self.mla {
            let m = mla_spec(dec)?;
            KvSlot::Mla(MlaCache::new(m, c.layers, self.opts.ctx, mb, self.kv_dtype)?)
        } else if self.per_layer {
            let mut kvs = Vec::with_capacity(c.layers);
            for l in 0..c.layers {
                let shape = layer_shape(dec, l)?;
                kvs.push(KvCache::create_with(self.kv_dtype, 1, shape, self.opts.ctx, mb, recent(), dtype::q8_rotate()));
            }
            KvSlot::PerLayer(kvs)
        } else if let Some(pool) = &self.kv_pool {
            let g = match &dec.layers[0].attn {
                Attention::Gqa(g) => g,
                _ => return Err(Error::invalid("a paged CPU cache needs grouped-query attention")),
            };
            let shape = HeadShape::new(g.heads, g.kv_heads, g.head_dim);
            let storage = pool.storage().clone();
            {
                let cpu = cpu_of(&storage);
                if cpu.layers != c.layers || cpu.kv_heads != g.kv_heads || cpu.head_dim != g.head_dim {
                    return Err(Error::invalid(format!(
                        "the KV pool was built for {} layers, {} kv heads of {}, not this model",
                        cpu.layers, cpu.kv_heads, cpu.head_dim
                    )));
                }
            }
            let seq = pool.new_sequence(self.opts.ctx);
            KvSlot::Paged(PagedKv::new(c.layers, shape, self.opts.ctx, storage, seq)?)
        } else {
            let g = match &dec.layers[0].attn {
                Attention::Gqa(g) => g,
                _ => return Err(Error::invalid("the CPU cache needs grouped-query attention")),
            };
            let shape = HeadShape::new(g.heads, g.kv_heads, g.head_dim);
            KvSlot::Flat(KvCache::create_with(self.kv_dtype, c.layers, shape, self.opts.ctx, mb, recent(), dtype::q8_rotate()))
        };
        let mm = CpuMatmul::new(self.pool.clone(), self.opts.int8, self.opts.deterministic);
        Ok(CpuSlot {
            kv,
            mm,
            buf: self.new_scratch(),
            moe: self.new_moe(),
            ropes: self.ropes.clone(),
            rope_custom_from: None,
            owner_id: 0,
            armed: false,
            armed_pos: None,
        })
    }

    /// Java `run`: `n` tokens (or embedding rows) at positions `[pos, pos + n)` through every layer, then the logits
    /// asked for. `tokens` and `embeds` are mutually exclusive (Java's `embeds == null` test).
    #[allow(clippy::too_many_arguments)]
    fn run_slot(
        &self,
        s: &mut CpuSlot,
        tokens: Option<&[u32]>,
        embeds: Option<&[f32]>,
        n: usize,
        pos: usize,
        deepstack: Option<&[&[f32]]>,
        bidirectional: bool,
        out: SegmentLogits<'_>,
    ) -> Result<()> {
        if n < 1 || n > self.opts.max_batch || pos + n > self.opts.ctx {
            return Err(Error::invalid(format!(
                "bad forward(n={n}, pos={pos}): at most {} tokens, positions below {}",
                self.opts.max_batch, self.opts.ctx
            )));
        }
        if s.owner_id != self.weights_id() {
            return Err(Error::invalid("the slot belongs to another model"));
        }
        let kind_ok = match (&s.kv, self.mla, self.per_layer) {
            (KvSlot::Mla(_), true, _) => true,
            (KvSlot::PerLayer(_), _, true) => true,
            (KvSlot::Paged(_), false, false) if self.kv_pool.is_some() => true,
            (KvSlot::Flat(_), false, false) if self.kv_pool.is_none() => true,
            _ => false,
        };
        if !kind_ok {
            return Err(Error::invalid("the slot's cache kind does not match this CPU model"));
        }
        let dec = self.dec()?;
        let c = &dec.core;
        let dim = c.dim;
        if let Some(toks) = tokens {
            if toks.len() < n {
                return Err(Error::invalid(format!("forward of {n} tokens needs at least that many ids, got {}", toks.len())));
            }
            for &tok in &toks[..n] {
                if tok as usize >= c.vocab_size {
                    return Err(Error::invalid(format!("token {tok} is outside the vocabulary of {}", c.vocab_size)));
                }
            }
        }
        if let Some(em) = embeds
            && em.len() < n * dim
        {
            return Err(Error::invalid(format!("forward of {n} embeddings needs {} values, got {}", n * dim, em.len())));
        }
        if let Some(ds) = deepstack {
            for d in ds {
                if d.len() < n * dim {
                    return Err(Error::invalid(format!("deepstack row has {} values, expected {}", d.len(), n * dim)));
                }
            }
        }
        if s.armed {
            s.armed = false;
            s.armed_pos = Some(pos);
        }
        if let Some(paged) = s.kv.paged_mut() {
            paged.seq_mut().begin_write(pos, n)?;
        }
        if let Some(em) = embeds {
            s.buf.x[..n * dim].copy_from_slice(&em[..n * dim]);
        } else {
            for (t, &tok) in tokens.unwrap()[..n].iter().enumerate() {
                self.weights.embed.dequantize_row(tok as usize, &mut s.buf.x[t * dim..(t + 1) * dim]);
            }
            if c.embed_scale != 1.0 {
                let es = c.embed_scale;
                for v in &mut s.buf.x[..n * dim] {
                    *v *= es;
                }
            }
        }
        let CpuSlot { kv, mm, buf, moe, ropes, .. } = s;
        for l in 0..c.layers {
            let spec = &dec.layers[l];
            let lw = self.weights.decoder_layer(l);
            rmsnorm(&buf.x[..n * dim], &mut buf.xb[..n * dim], &lw.attn_norm, n, dim, c.norm_eps);
            match &spec.attn {
                Attention::Gqa(g) => {
                    let AttnWeights::Gqa(gw) = &lw.attn else {
                        return Err(Error::invalid(format!("layer {l}: attention spec and weights disagree")));
                    };
                    let table = &dec.rope_tables[g.rope_table];
                    let rope = &ropes[g.rope_table];
                    gqa_step(kv, mm, buf, l, g, gw, table, rope, n, pos, dim, c.norm_eps, self.opts.threads, bidirectional, &self.pool)?;
                }
                Attention::Mla(m) => {
                    let AttnWeights::Mla(mw) = &lw.attn else {
                        return Err(Error::invalid(format!("layer {l}: attention spec and weights disagree")));
                    };
                    let Some(tables) = &self.mla_tables else {
                        return Err(Error::invalid("latent-attention layer without absorbed projections"));
                    };
                    let KvSlot::Mla(cache) = kv else {
                        return Err(Error::invalid("a latent-attention layer needs the latent cache"));
                    };
                    let rope = &ropes[spec.attn.rope_table()];
                    let q_width = m.heads * m.qk_dim();
                    let out_width = m.heads * m.v_dim;
                    crate::mla::run_layer(
                        tables,
                        m,
                        mw,
                        rope,
                        cache,
                        mm,
                        l,
                        n,
                        pos,
                        &buf.xb[..n * dim],
                        &mut buf.q[..n * q_width],
                        &mut buf.att[..n * out_width],
                        &mut buf.tmp,
                        c.norm_eps,
                        self.opts.threads,
                    );
                }
            }
            let out_dim = spec.attn.out_dim();
            add_proj(
                mm,
                &lw.wo,
                lw.bo.as_deref(),
                &buf.att[..n * out_dim],
                &mut buf.x[..n * dim],
                &mut buf.xb[..n * dim],
                &mut buf.tmp,
                lw.post_attn_norm.as_deref(),
                n,
                dim,
                c.norm_eps,
            );
            rmsnorm(&buf.x[..n * dim], &mut buf.xb[..n * dim], &lw.ffn_norm, n, dim, c.norm_eps);
            match &spec.mlp {
                Mlp::Dense(d) => {
                    let MlpWeights::Dense(dw) = &lw.mlp else {
                        return Err(Error::invalid(format!("layer {l}: MLP spec and weights disagree")));
                    };
                    let hdim = d.hidden;
                    mm.mul(&dw.gate_up, &buf.xb[..n * dim], &mut buf.gate_up[..n * 2 * hdim], n, false);
                    let gelu = d.act == MlpActivation::GeluTanh;
                    for t in 0..n {
                        let row = &buf.gate_up[t * 2 * hdim..(t + 1) * 2 * hdim];
                        let (gate, up) = row.split_at(hdim);
                        let hidden = &mut buf.hidden[t * hdim..(t + 1) * hdim];
                        if gelu {
                            for i in 0..hdim {
                                hidden[i] = gemma_math::gelu_tanh(gate[i]) * up[i];
                            }
                        } else {
                            vector::silu_mul(gate, up, hidden);
                        }
                    }
                    add_proj(
                        mm,
                        &dw.down,
                        None,
                        &buf.hidden[..n * hdim],
                        &mut buf.x[..n * dim],
                        &mut buf.xb[..n * dim],
                        &mut buf.tmp,
                        lw.post_mlp_norm.as_deref(),
                        n,
                        dim,
                        c.norm_eps,
                    );
                }
                Mlp::Moe(m) => {
                    let MlpWeights::Moe(mw) = &lw.mlp else {
                        return Err(Error::invalid(format!("layer {l}: MLP spec and weights disagree")));
                    };
                    let Some(ms) = moe.as_mut() else {
                        return Err(Error::invalid("mixture-of-experts layer without its scratch"));
                    };
                    moe::moe_layer(
                        mm,
                        ms,
                        m,
                        mw,
                        self.opts.deterministic,
                        n,
                        dim,
                        &buf.xb[..n * dim],
                        &mut buf.x[..n * dim],
                        &mut buf.gate_up,
                        &mut buf.hidden,
                    );
                }
            }
            if lw.layer_scalar != 1.0 {
                let sc = lw.layer_scalar;
                for v in &mut buf.x[..n * dim] {
                    *v *= sc;
                }
            }
            if let Some(ds) = deepstack
                && l < ds.len()
            {
                let d = ds[l];
                for i in 0..n * dim {
                    buf.x[i] += d[i];
                }
            }
        }
        self.write_logits(s, dec, n, out)
    }

    /// The final norm and the LM head of the last row (`Last`), every row (`Rows`), or nothing (`None`), then soft-cap.
    fn write_logits(&self, s: &mut CpuSlot, dec: &Decoder, n: usize, out: SegmentLogits<'_>) -> Result<()> {
        let c = &dec.core;
        let (dim, eps, cap) = (c.dim, c.norm_eps, c.final_softcap);
        let head = &self.weights.lm_head;
        let head_rows = head.rows();
        let CpuSlot { mm, buf, .. } = s;
        match out {
            SegmentLogits::None => {}
            SegmentLogits::Last(logits) => {
                let last = (n - 1) * dim;
                rmsnorm_row(&buf.x[last..last + dim], &mut buf.xb[..dim], &self.weights.final_norm, eps);
                let rows = head_rows.min(logits.len());
                if rows > 0 {
                    mm.mul_rows(head, rows, &buf.xb[..dim], logits, 1, false);
                    softcap(&mut logits[..rows], cap);
                }
            }
            SegmentLogits::Rows { out, stride } => {
                if stride == 0 || out.len() < n * stride {
                    return Err(Error::invalid(format!("logits of {n} rows with stride {stride} need {} values", n * stride)));
                }
                rmsnorm(&buf.x[..n * dim], &mut buf.xb[..n * dim], &self.weights.final_norm, n, dim, eps);
                let rows = head_rows.min(stride);
                if head_rows == stride {
                    mm.mul(head, &buf.xb[..n * dim], &mut out[..n * stride], n, false);
                } else {
                    buf.head_tmp.resize(n * head_rows, 0.0);
                    mm.mul(head, &buf.xb[..n * dim], &mut buf.head_tmp[..n * head_rows], n, false);
                    for t in 0..n {
                        out[t * stride..t * stride + rows].copy_from_slice(&buf.head_tmp[t * head_rows..t * head_rows + rows]);
                    }
                }
                for t in 0..n {
                    softcap(&mut out[t * stride..t * stride + rows], cap);
                }
            }
        }
        Ok(())
    }

    /// Java `forwardBatch`: one decode step for several slots; projections, MLP and LM head over all rows at once.
    fn forward_batch_impl(&self, rows: &mut [BatchRow<'_>]) -> Result<bool> {
        let n = rows.len();
        if n < 1 || n > self.opts.max_batch || self.mla || self.per_layer {
            return Ok(false);
        }
        for r in rows.iter() {
            let Some(s) = r.slot.as_any().downcast_ref::<CpuSlot>() else { return Ok(false) };
            if s.owner_id != self.weights_id()
                || !matches!(s.kv, KvSlot::Flat(_) | KvSlot::Paged(_))
                || r.pos >= self.opts.ctx
                || s.rope_custom_from.is_some()
            {
                return Ok(false);
            }
        }
        // beginWrite of every paged row before any kernel
        for r in rows.iter_mut() {
            let s = r.slot.as_any_mut().downcast_mut::<CpuSlot>().expect("validated");
            if let Some(p) = s.kv.paged_mut() {
                p.seq_mut().begin_write(r.pos, 1)?;
            }
        }
        let dec = self.dec()?;
        let c = &dec.core;
        let dim = c.dim;
        let mut batch = self.batch.lock().unwrap_or_else(|e| e.into_inner());
        let BatchState { buf, mm, moe, .. } = &mut *batch;
        for (t, r) in rows.iter().enumerate() {
            if r.token as usize >= c.vocab_size {
                return Err(Error::invalid(format!("token {} is outside the vocabulary of {}", r.token, c.vocab_size)));
            }
            self.weights.embed.dequantize_row(r.token as usize, &mut buf.x[t * dim..(t + 1) * dim]);
        }
        if c.embed_scale != 1.0 {
            let es = c.embed_scale;
            for v in &mut buf.x[..n * dim] {
                *v *= es;
            }
        }
        for l in 0..c.layers {
            let spec = &dec.layers[l];
            let lw = self.weights.decoder_layer(l);
            let Attention::Gqa(g) = &spec.attn else { return Ok(false) };
            let AttnWeights::Gqa(gw) = &lw.attn else { return Ok(false) };
            rmsnorm(&buf.x[..n * dim], &mut buf.xb[..n * dim], &lw.attn_norm, n, dim, c.norm_eps);
            let (qd, kd) = (g.q_dim(), g.kv_dim());
            mm.mul(&gw.wq, &buf.xb[..n * dim], &mut buf.q[..n * qd], n, false);
            mm.mul(&gw.wk, &buf.xb[..n * dim], &mut buf.k[..n * kd], n, false);
            match &gw.wv {
                Some(wv) => mm.mul(wv, &buf.xb[..n * dim], &mut buf.v[..n * kd], n, false),
                None => buf.v[..n * kd].copy_from_slice(&buf.k[..n * kd]),
            }
            if let Some(bq) = &gw.bq {
                add_bias(&mut buf.q[..n * qd], bq, n);
                if let Some(bk) = &gw.bk {
                    add_bias(&mut buf.k[..n * kd], bk, n);
                }
                if let (Some(bv), Some(_)) = (&gw.bv, &gw.wv) {
                    add_bias(&mut buf.v[..n * kd], bv, n);
                }
            }
            let table = &dec.rope_tables[g.rope_table];
            let rope = &self.ropes[g.rope_table];
            // rows: rotate and attend in each owner's own cache
            for t in 0..n {
                let slot = rows[t].slot.as_any_mut().downcast_mut::<CpuSlot>().expect("validated");
                let pos = rows[t].pos;
                let qrow = &mut buf.q[t * qd..(t + 1) * qd];
                let mut ktmp = buf.k[t * kd..(t + 1) * kd].to_vec();
                let vrow = &mut buf.v[t * kd..(t + 1) * kd];
                norm_rope(qrow, 1, g.heads, g.head_dim, gw.q_norm.as_deref(), table, rope, pos, c.norm_eps, &mut buf.tmp);
                if g.temp_floor > 0 {
                    let f = g.temp_factor(pos as i64);
                    for x in qrow.iter_mut() {
                        *x *= f;
                    }
                }
                norm_rope(&mut ktmp, 1, g.kv_heads, g.head_dim, gw.k_norm.as_deref(), table, rope, pos, c.norm_eps, &mut buf.tmp);
                if g.v_norm {
                    norm_v(vrow, 1, g.head_dim, &buf.ones[..g.head_dim], c.norm_eps);
                }
                let opts = AttnOpts::new(g.window, g.scale, g.softcap).with_chunk(g.chunk).with_sinks(gw.sinks.as_deref());
                slot.kv.store(l, pos, &ktmp, vrow, 1);
                // attention writes into a temporary row to avoid aliasing buf.q/buf.att
                let mut arow = vec![0f32; qd];
                slot.kv.attention(&self.pool, l, 1, pos, qrow, &mut arow, &opts);
                buf.att[t * qd..(t + 1) * qd].copy_from_slice(&arow);
            }
            let out_dim = spec.attn.out_dim();
            add_proj(
                mm,
                &lw.wo,
                lw.bo.as_deref(),
                &buf.att[..n * out_dim],
                &mut buf.x[..n * dim],
                &mut buf.xb[..n * dim],
                &mut buf.tmp,
                lw.post_attn_norm.as_deref(),
                n,
                dim,
                c.norm_eps,
            );
            rmsnorm(&buf.x[..n * dim], &mut buf.xb[..n * dim], &lw.ffn_norm, n, dim, c.norm_eps);
            match &spec.mlp {
                Mlp::Dense(d) => {
                    let MlpWeights::Dense(dw) = &lw.mlp else { return Ok(false) };
                    let hdim = d.hidden;
                    mm.mul(&dw.gate_up, &buf.xb[..n * dim], &mut buf.gate_up[..n * 2 * hdim], n, false);
                    let gelu = d.act == MlpActivation::GeluTanh;
                    for t in 0..n {
                        let row = &buf.gate_up[t * 2 * hdim..(t + 1) * 2 * hdim];
                        let (gate, up) = row.split_at(hdim);
                        let hidden = &mut buf.hidden[t * hdim..(t + 1) * hdim];
                        if gelu {
                            for i in 0..hdim {
                                hidden[i] = gemma_math::gelu_tanh(gate[i]) * up[i];
                            }
                        } else {
                            vector::silu_mul(gate, up, hidden);
                        }
                    }
                    add_proj(
                        mm,
                        &dw.down,
                        None,
                        &buf.hidden[..n * hdim],
                        &mut buf.x[..n * dim],
                        &mut buf.xb[..n * dim],
                        &mut buf.tmp,
                        lw.post_mlp_norm.as_deref(),
                        n,
                        dim,
                        c.norm_eps,
                    );
                }
                Mlp::Moe(m) => {
                    let MlpWeights::Moe(mw) = &lw.mlp else { return Ok(false) };
                    let Some(ms) = moe.as_mut() else { return Ok(false) };
                    moe::moe_layer(
                        mm,
                        ms,
                        m,
                        mw,
                        self.opts.deterministic,
                        n,
                        dim,
                        &buf.xb[..n * dim],
                        &mut buf.x[..n * dim],
                        &mut buf.gate_up,
                        &mut buf.hidden,
                    );
                }
            }
            if lw.layer_scalar != 1.0 {
                let sc = lw.layer_scalar;
                for v in &mut buf.x[..n * dim] {
                    *v *= sc;
                }
            }
        }
        let head = &self.weights.lm_head;
        let head_rows = head.rows();
        rmsnorm(&buf.x[..n * dim], &mut buf.xb[..n * dim], &self.weights.final_norm, n, dim, c.norm_eps);
        buf.head_tmp.resize(n * head_rows, 0.0);
        if head_rows > 0 {
            mm.mul(head, &buf.xb[..n * dim], &mut buf.head_tmp[..n * head_rows], n, false);
        }
        for t in 0..n {
            let cols = head_rows.min(rows[t].logits.len());
            rows[t].logits[..cols].copy_from_slice(&buf.head_tmp[t * head_rows..t * head_rows + cols]);
            softcap(&mut rows[t].logits[..cols], c.final_softcap);
        }
        Ok(true)
    }

    /// Java `forwardMixed`: several conversations' segments in one pass; projections, MLP and LM head over all rows at
    /// once, while rotary embedding, cache store and attention run per segment in its own slot's cache.
    fn forward_mixed_impl(&self, segments: &mut [Segment<'_>]) -> Result<bool> {
        let m = segments.len();
        if m < 1 || self.mla || self.per_layer {
            return Ok(false);
        }
        let mut row_starts = Vec::with_capacity(m);
        let mut counts = Vec::with_capacity(m);
        let mut positions = Vec::with_capacity(m);
        let mut rows = 0usize;
        let mut selected = 0usize;
        let mut ptrs: Vec<usize> = Vec::with_capacity(m);
        let mut first_paged: Option<bool> = None;
        for (i, sg) in segments.iter().enumerate() {
            let n = sg.tokens.len();
            let Some(s) = sg.slot.as_any().downcast_ref::<CpuSlot>() else { return Ok(false) };
            let is_paged = matches!(s.kv, KvSlot::Paged(_));
            if !matches!(s.kv, KvSlot::Flat(_) | KvSlot::Paged(_))
                || s.rope_custom_from.is_some()
                || n < 1
                || sg.pos + n > self.opts.ctx
                || n > self.opts.max_batch
                || s.weights_slot_id() != self.weights_id()
            {
                return Ok(false);
            }
            if let Some(fp) = first_paged {
                if fp != is_paged {
                    return Ok(false);
                }
            } else {
                first_paged = Some(is_paged);
            }
            let ptr = s as *const CpuSlot as usize;
            if ptrs.contains(&ptr) {
                return Ok(false);
            }
            ptrs.push(ptr);
            let _ = i;
            row_starts.push(rows);
            counts.push(n);
            positions.push(sg.pos);
            rows += n;
            selected += match &sg.logits {
                SegmentLogits::Rows { stride, .. } => {
                    if *stride > 0 {
                        n
                    } else {
                        1
                    }
                }
                SegmentLogits::Last(_) => 1,
                SegmentLogits::None => 0,
            };
        }
        if rows > self.opts.max_batch {
            return Ok(false);
        }
        for sg in segments.iter_mut() {
            let s = sg.slot.as_any_mut().downcast_mut::<CpuSlot>().expect("validated");
            if let Some(p) = s.kv.paged_mut() {
                p.seq_mut().begin_write(sg.pos, sg.tokens.len())?;
            }
        }
        let dec = self.dec()?;
        let c = &dec.core;
        let dim = c.dim;
        let mut batch = self.batch.lock().unwrap_or_else(|e| e.into_inner());
        let BatchState { buf, mix_q, mix_k, mix_v, mix_att, mix_out, mm, moe } = &mut *batch;
        for (i, sg) in segments.iter().enumerate() {
            for (t, &tok) in sg.tokens.iter().enumerate() {
                if tok as usize >= c.vocab_size {
                    return Err(Error::invalid(format!("token {tok} is outside the vocabulary of {}", c.vocab_size)));
                }
                self.weights.embed.dequantize_row(tok as usize, &mut buf.x[(row_starts[i] + t) * dim..(row_starts[i] + t + 1) * dim]);
            }
        }
        if c.embed_scale != 1.0 {
            let es = c.embed_scale;
            for v in &mut buf.x[..rows * dim] {
                *v *= es;
            }
        }
        for l in 0..c.layers {
            let spec = &dec.layers[l];
            let lw = self.weights.decoder_layer(l);
            let Attention::Gqa(g) = &spec.attn else { return Ok(false) };
            let AttnWeights::Gqa(gw) = &lw.attn else { return Ok(false) };
            rmsnorm(&buf.x[..rows * dim], &mut buf.xb[..rows * dim], &lw.attn_norm, rows, dim, c.norm_eps);
            let (qd, kd) = (g.q_dim(), g.kv_dim());
            mm.mul(&gw.wq, &buf.xb[..rows * dim], &mut buf.q[..rows * qd], rows, false);
            mm.mul(&gw.wk, &buf.xb[..rows * dim], &mut buf.k[..rows * kd], rows, false);
            match &gw.wv {
                Some(wv) => mm.mul(wv, &buf.xb[..rows * dim], &mut buf.v[..rows * kd], rows, false),
                None => buf.v[..rows * kd].copy_from_slice(&buf.k[..rows * kd]),
            }
            if let Some(bq) = &gw.bq {
                add_bias(&mut buf.q[..rows * qd], bq, rows);
                if let Some(bk) = &gw.bk {
                    add_bias(&mut buf.k[..rows * kd], bk, rows);
                }
                if let (Some(bv), Some(_)) = (&gw.bv, &gw.wv) {
                    add_bias(&mut buf.v[..rows * kd], bv, rows);
                }
            }
            let table = &dec.rope_tables[g.rope_table];
            let rope = &self.ropes[g.rope_table];
            for i in 0..m {
                let r0 = row_starts[i];
                let cnt = counts[i];
                let pos = positions[i];
                let slot = segments[i].slot.as_any_mut().downcast_mut::<CpuSlot>().expect("validated");
                let mut segq = buf.q[r0 * qd..(r0 + cnt) * qd].to_vec();
                let mut segk = buf.k[r0 * kd..(r0 + cnt) * kd].to_vec();
                let mut segv = buf.v[r0 * kd..(r0 + cnt) * kd].to_vec();
                norm_rope(&mut segq, cnt, g.heads, g.head_dim, gw.q_norm.as_deref(), table, rope, pos, c.norm_eps, &mut buf.tmp);
                norm_rope(&mut segk, cnt, g.kv_heads, g.head_dim, gw.k_norm.as_deref(), table, rope, pos, c.norm_eps, &mut buf.tmp);
                if g.v_norm {
                    norm_v(&mut segv, cnt, g.head_dim, &buf.ones[..g.head_dim], c.norm_eps);
                }
                if mix_k.len() < cnt * kd {
                    mix_k.resize(cnt * kd, 0.0);
                    mix_v.resize(cnt * kd, 0.0);
                }
                if mix_q.len() < cnt * qd {
                    mix_q.resize(cnt * qd, 0.0);
                    mix_att.resize(cnt * qd, 0.0);
                }
                mix_k[..cnt * kd].copy_from_slice(&segk);
                mix_v[..cnt * kd].copy_from_slice(&segv);
                mix_q[..cnt * qd].copy_from_slice(&segq);
                slot.kv.store(l, pos, &mix_k[..cnt * kd], &mix_v[..cnt * kd], cnt);
                // Java's runSegments passes window, scale and softcap (the plain attention overload)
                let opts = AttnOpts::new(g.window, g.scale, g.softcap);
                slot.kv.attention(&self.pool, l, cnt, pos, &mix_q[..cnt * qd], &mut mix_att[..cnt * qd], &opts);
                buf.att[r0 * qd..(r0 + cnt) * qd].copy_from_slice(&mix_att[..cnt * qd]);
            }
            let out_dim = spec.attn.out_dim();
            add_proj(
                mm,
                &lw.wo,
                lw.bo.as_deref(),
                &buf.att[..rows * out_dim],
                &mut buf.x[..rows * dim],
                &mut buf.xb[..rows * dim],
                &mut buf.tmp,
                lw.post_attn_norm.as_deref(),
                rows,
                dim,
                c.norm_eps,
            );
            rmsnorm(&buf.x[..rows * dim], &mut buf.xb[..rows * dim], &lw.ffn_norm, rows, dim, c.norm_eps);
            match &spec.mlp {
                Mlp::Dense(d) => {
                    let MlpWeights::Dense(dw) = &lw.mlp else { return Ok(false) };
                    let hdim = d.hidden;
                    mm.mul(&dw.gate_up, &buf.xb[..rows * dim], &mut buf.gate_up[..rows * 2 * hdim], rows, false);
                    let gelu = d.act == MlpActivation::GeluTanh;
                    for t in 0..rows {
                        let row = &buf.gate_up[t * 2 * hdim..(t + 1) * 2 * hdim];
                        let (gate, up) = row.split_at(hdim);
                        let hidden = &mut buf.hidden[t * hdim..(t + 1) * hdim];
                        if gelu {
                            for i in 0..hdim {
                                hidden[i] = gemma_math::gelu_tanh(gate[i]) * up[i];
                            }
                        } else {
                            vector::silu_mul(gate, up, hidden);
                        }
                    }
                    add_proj(
                        mm,
                        &dw.down,
                        None,
                        &buf.hidden[..rows * hdim],
                        &mut buf.x[..rows * dim],
                        &mut buf.xb[..rows * dim],
                        &mut buf.tmp,
                        lw.post_mlp_norm.as_deref(),
                        rows,
                        dim,
                        c.norm_eps,
                    );
                }
                Mlp::Moe(mm_spec) => {
                    let MlpWeights::Moe(mw) = &lw.mlp else { return Ok(false) };
                    let Some(ms) = moe.as_mut() else { return Ok(false) };
                    moe::moe_layer(
                        mm,
                        ms,
                        mm_spec,
                        mw,
                        self.opts.deterministic,
                        rows,
                        dim,
                        &buf.xb[..rows * dim],
                        &mut buf.x[..rows * dim],
                        &mut buf.gate_up,
                        &mut buf.hidden,
                    );
                }
            }
            if lw.layer_scalar != 1.0 {
                let sc = lw.layer_scalar;
                for v in &mut buf.x[..rows * dim] {
                    *v *= sc;
                }
            }
        }
        if selected > 0 {
            // final norm and LM head over the rows whose logits are wanted only
            let head = &self.weights.lm_head;
            let head_rows = head.rows();
            let mut j = 0usize;
            for (i, sg) in segments.iter().enumerate() {
                match &sg.logits {
                    SegmentLogits::Rows { stride, .. } if *stride > 0 => {
                        for t in 0..counts[i] {
                            let src = &buf.x[(row_starts[i] + t) * dim..(row_starts[i] + t + 1) * dim];
                            rmsnorm_row(src, &mut buf.xb[j * dim..(j + 1) * dim], &self.weights.final_norm, c.norm_eps);
                            j += 1;
                        }
                    }
                    SegmentLogits::Last(_) | SegmentLogits::Rows { .. } => {
                        let t = counts[i] - 1;
                        let src = &buf.x[(row_starts[i] + t) * dim..(row_starts[i] + t + 1) * dim];
                        rmsnorm_row(src, &mut buf.xb[j * dim..(j + 1) * dim], &self.weights.final_norm, c.norm_eps);
                        j += 1;
                    }
                    SegmentLogits::None => {}
                }
            }
            if mix_out.len() < selected * head_rows {
                mix_out.resize(selected.max(16) * head_rows, 0.0);
            }
            mm.mul(head, &buf.xb[..selected * dim], &mut mix_out[..selected * head_rows], selected, false);
            let mut j = 0usize;
            for (i, sg) in segments.iter_mut().enumerate() {
                match &mut sg.logits {
                    SegmentLogits::Rows { out, stride } if *stride > 0 => {
                        let cols = head_rows.min(*stride);
                        for t in 0..counts[i] {
                            out[t * *stride..t * *stride + cols].copy_from_slice(&mix_out[j * head_rows..j * head_rows + cols]);
                            softcap(&mut out[t * *stride..t * *stride + cols], c.final_softcap);
                            j += 1;
                        }
                    }
                    SegmentLogits::Last(logits) => {
                        let cols = head_rows.min(logits.len());
                        logits[..cols].copy_from_slice(&mix_out[j * head_rows..j * head_rows + cols]);
                        softcap(&mut logits[..cols], c.final_softcap);
                        j += 1;
                    }
                    SegmentLogits::Rows { out, .. } => {
                        let cols = head_rows.min(out.len());
                        out[..cols].copy_from_slice(&mix_out[j * head_rows..j * head_rows + cols]);
                        softcap(&mut out[..cols], c.final_softcap);
                        j += 1;
                    }
                    SegmentLogits::None => {}
                }
            }
        }
        Ok(true)
    }
}


/// The saved-cache layout of a slot as `state_format` reports it for its model's slot kind.
fn slot_state_format(kv: &KvSlot) -> Option<String> {
    match kv {
        KvSlot::Flat(c) => Some(format!("kv {}", c.format())),
        KvSlot::Paged(c) => Some(format!("kv {}", c.format())),
        KvSlot::Mla(c) => c.format().map(|f| format!("mla {f}")),
        KvSlot::PerLayer(_) => None,
    }
}

/// A tiny helper pool for the batch matmul before the model's pool field takes it over. (Kept separate so the matmul
/// and the model share one `Arc<ThreadPool>`.)
fn pool_from_threads(threads: usize) -> Arc<ThreadPool> {
    Arc::new(ThreadPool::new(threads))
}

impl CpuSlot {
    fn weights_slot_id(&self) -> usize {
        // Slots validate the model through the Model impl's own `Arc<ModelWeights>` identity where needed; the field is
        // set by `new_slot` below. (0 = not set would clash with an address; addresses are never 0.)
        self.owner_id
    }
}

// The weights identity check for mixed passes needs a field on the slot; the struct is declared above with it.
// (Included in the struct through this impl block's sibling declaration below — see `CpuSlot` definition.)

impl Model for DenseModel {
    fn name(&self) -> &str {
        &self.name
    }

    fn context_length(&self) -> usize {
        self.opts.ctx
    }

    fn max_batch(&self) -> usize {
        self.opts.max_batch
    }

    fn new_slot(&self) -> Result<Box<dyn SlotState>> {
        let mut s = self.new_cpu_slot()?;
        s.owner_id = self.weights_id();
        Ok(Box::new(s))
    }

    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        let s = slot_mut(slot)?;
        let out = match logits {
            Some(l) => SegmentLogits::Last(l),
            None => SegmentLogits::None,
        };
        self.run_slot(s, Some(tokens), None, tokens.len(), pos, None, false, out)
    }

    fn forward_all(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits_out: &mut [f32], stride: usize) -> Result<()> {
        if stride == 0 {
            return Err(Error::invalid("forward_all needs a stride of at least one value"));
        }
        let s = slot_mut(slot)?;
        self.run_slot(s, Some(tokens), None, tokens.len(), pos, None, false, SegmentLogits::Rows { out: logits_out, stride })
    }

    fn supports_embeds(&self) -> bool {
        true
    }

    fn forward_embeds(
        &self,
        slot: &mut dyn SlotState,
        embeds: &[f32],
        n: usize,
        pos: usize,
        deepstack: Option<&[&[f32]]>,
        logits: Option<&mut [f32]>,
    ) -> Result<()> {
        let s = slot_mut(slot)?;
        let out = match logits {
            Some(l) => SegmentLogits::Last(l),
            None => SegmentLogits::None,
        };
        self.run_slot(s, None, Some(embeds), n, pos, deepstack, false, out)
    }

    fn supports_bidirectional_span(&self) -> bool {
        true
    }

    fn forward_embeds_bidirectional(&self, slot: &mut dyn SlotState, embeds: &[f32], n: usize, pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        let s = slot_mut(slot)?;
        let out = match logits {
            Some(l) => SegmentLogits::Last(l),
            None => SegmentLogits::None,
        };
        self.run_slot(s, None, Some(embeds), n, pos, None, true, out)
    }

    fn set_rope_positions(&self, slot: &mut dyn SlotState, from: usize, p: Option<&RopePositions>) -> Result<bool> {
        let s = slot_mut(slot)?;
        if from > self.opts.ctx {
            return Err(Error::invalid(format!("rope positions from {from} beyond the context {}", self.opts.ctx)));
        }
        let dec = self.dec()?;
        for (i, t) in dec.rope_tables.iter().enumerate() {
            s.ropes[i].refill(t, self.opts.ctx, from, p);
        }
        s.rope_custom_from = if p.is_some() {
            Some(s.rope_custom_from.map_or(from, |c| c.min(from)))
        } else if from <= s.rope_custom_from.unwrap_or(usize::MAX) {
            None
        } else {
            s.rope_custom_from
        };
        if let Some(paged) = s.kv.paged_mut() {
            paged.seq_mut().set_shareable(s.rope_custom_from.is_none());
        }
        Ok(true)
    }

    fn forward_batch(&self, rows: &mut [BatchRow<'_>]) -> Result<bool> {
        self.forward_batch_impl(rows)
    }

    fn forward_mixed(&self, segments: &mut [Segment<'_>]) -> Result<bool> {
        self.forward_mixed_impl(segments)
    }

    fn state_format(&self) -> Option<String> {
        self.state_format.clone()
    }

    fn save_state(&self, slot: &dyn SlotState, n: usize, out: &mut dyn Write) -> Result<()> {
        let s = slot_ref(slot)?;
        match &s.kv {
            KvSlot::Flat(c) => c.write(n, out),
            KvSlot::Paged(c) => c.write(n, out),
            KvSlot::Mla(c) => c.write(n, out),
            KvSlot::PerLayer(_) => Err(Error::Unsupported(format!("{} cannot save its cache", self.name()))),
        }
    }

    fn load_state(&self, slot: &mut dyn SlotState, n: usize, input: &mut dyn Read) -> Result<()> {
        self.load_state_prefix(slot, n, n, input)
    }

    fn load_state_prefix(&self, slot: &mut dyn SlotState, n: usize, stored: usize, input: &mut dyn Read) -> Result<()> {
        let s = slot_mut(slot)?;
        match &mut s.kv {
            KvSlot::Flat(c) => c.read_prefix(n, stored, input),
            KvSlot::Paged(c) => {
                c.seq_mut().begin_write(0, n)?;
                c.read_prefix(n, stored, input)
            }
            KvSlot::Mla(c) => c.read(n, stored, input),
            KvSlot::PerLayer(_) => Err(Error::Unsupported(format!("{} cannot load a saved cache", self.name()))),
        }
    }

    fn can_save_while_serving(&self) -> bool {
        self.state_format.is_some()
    }

    fn snapshot_state(&self, slot: &mut dyn SlotState, n: usize) -> Result<Option<Box<dyn StateSnapshot>>> {
        let s = slot_mut(slot)?;
        let Some(paged) = s.kv.paged_mut() else { return Ok(None) };
        let seq = paged.seq().snapshot(n)?;
        let storage = seq.pool().storage().clone();
        let g = match &self.dec()?.layers[0].attn {
            Attention::Gqa(g) => g,
            _ => return Ok(None),
        };
        let shape = HeadShape::new(g.heads, g.kv_heads, g.head_dim);
        let view = PagedKv::new(self.weights.arch.core().layers, shape, self.opts.ctx, storage, seq)?;
        Ok(Some(Box::new(PagedSnapshot { view, n })))
    }

    fn copy_state_from(&self, dst: &mut dyn SlotState, src: &dyn SlotState, n: usize) -> Result<()> {
        if self.state_format.is_none() {
            return Err(Error::Unsupported(format!("{} cannot copy a cache", self.name())));
        }
        let d = slot_mut(dst)?;
        let o = slot_ref(src)?;
        if d.owner_id != self.weights_id() || o.owner_id != self.weights_id() {
            return Err(Error::invalid("copy_state_from: the slots belong to different models"));
        }
        if slot_state_format(&d.kv).is_none() || slot_state_format(&d.kv) != slot_state_format(&o.kv) {
            return Err(Error::Unsupported(format!("{} cannot copy a cache from a slot of another format", self.name())));
        }
        match (&mut d.kv, &o.kv) {
            (KvSlot::Paged(a), KvSlot::Paged(b)) => {
                a.seq_mut().share_from(b.seq(), n)?;
                Ok(())
            }
            (KvSlot::Flat(a), KvSlot::Flat(b)) => a.copy_from(b, n),
            (KvSlot::Mla(a), KvSlot::Mla(b)) => a.copy_from(b, n),
            _ => Err(Error::Unsupported(format!("{} cannot copy a cache of this kind", self.name()))),
        }
    }

    fn supports_rollback(&self) -> bool {
        true
    }

    fn checkpoint_state(&self, slot: &mut dyn SlotState) -> Result<()> {
        let s = slot_mut(slot)?;
        if s.owner_id != self.weights_id() {
            return Err(Error::invalid("checkpoint_state: the slot belongs to another model"));
        }
        s.armed = true;
        s.armed_pos = None;
        Ok(())
    }

    fn rollback_state(&self, slot: &mut dyn SlotState, keep: usize) -> Result<()> {
        let s = slot_mut(slot)?;
        let Some(pos) = s.armed_pos.take() else {
            return Err(Error::invalid("rollback_state without a checkpoint pass"));
        };
        s.armed = false;
        if let Some(paged) = s.kv.paged_mut() {
            // the KV cache needs no restore of the rows (later positions are overwritten on the next pass); the block
            // table drops positions past the kept prefix
            let n = pos + keep;
            if n > paged.seq().length() {
                return Err(Error::invalid(format!("rollback({keep}) past the rows of the verification pass")));
            }
            paged.seq_mut().truncate(n);
        }
        Ok(())
    }

    fn greedy_pipe<'a>(&'a self, slot: &'a mut dyn SlotState, vocab: usize) -> Option<Box<dyn GreedyPipe + 'a>> {
        let s = slot_mut(slot).ok()?;
        if s.owner_id != self.weights_id() || vocab == 0 {
            return None;
        }
        Some(Box::new(CpuGreedyPipe {
            model: self,
            slot: s,
            vocab: vocab.min(self.weights.lm_head.rows()),
            full_vocab: vocab,
            queue: std::collections::VecDeque::new(),
            last: None,
        }))
    }
}


impl SlotState for CpuSlot {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn kv_sequence(&self) -> Option<&dyn jllm_kv::KvSequence> {
        match &self.kv {
            KvSlot::Paged(c) => Some(c.seq()),
            _ => None,
        }
    }

    fn kv_sequence_mut(&mut self) -> Option<&mut dyn jllm_kv::KvSequence> {
        match &mut self.kv {
            KvSlot::Paged(c) => Some(c.seq_mut()),
            _ => None,
        }
    }

    fn rope_positions_custom(&self) -> bool {
        self.rope_custom_from.is_some()
    }

    fn state_reader(&self) -> Option<Arc<dyn StateReader>> {
        let store = match &self.kv {
            KvSlot::Flat(c) => ReaderStore::Flat(c.clone_cache()),
            KvSlot::Paged(c) => {
                let g = c.geom();
                let len = c.seq().length();
                if len == 0 {
                    return None;
                }
                let shape = HeadShape::new(g.kv_heads * g.group, g.kv_heads, g.head_dim);
                let seq = c.seq().snapshot(len).ok()?;
                let storage = seq.pool().storage().clone();
                let view = PagedKv::new(g.layers, shape, g.ctx, storage, seq).ok()?;
                ReaderStore::Paged(view)
            }
            KvSlot::Mla(c) if c.format().is_some() => ReaderStore::Mla(c.clone()),
            KvSlot::Mla(_) => return None,
            KvSlot::PerLayer(_) => return None,
        };
        Some(Arc::new(CpuStateReader { store }))
    }
}

/// A snapshot of a paged cache: a retained block table viewed through a `PagedKv` (Java `snapshotState`).
struct PagedSnapshot {
    view: PagedKv,
    n: usize,
}

impl StateSnapshot for PagedSnapshot {
    fn write(&self, out: &mut dyn Write) -> Result<()> {
        self.view.write(self.n, out)
    }
}

/// The detached reader of a flat or latent cache (Java `saveStateWhileServing`): an independent copy of the cache
/// arrays, so another thread can write it while the slot continues to write later positions.
enum ReaderStore {
    Flat(KvCache),
    Paged(PagedKv),
    Mla(MlaCache),
}

struct CpuStateReader {
    store: ReaderStore,
}

impl StateReader for CpuStateReader {
    fn write(&self, n: usize, out: &mut dyn Write) -> Result<()> {
        match &self.store {
            ReaderStore::Flat(c) => c.write(n, out),
            ReaderStore::Paged(c) => c.write(n, out),
            ReaderStore::Mla(c) => c.write(n, out),
        }
    }
}

/// The CPU greedy pipe: synchronous, so it queues the computed argmax per step and feeds the previous step's choice
/// before it is read (Java's pipelined device path made portable; see `Model::greedy_pipe`).
struct CpuGreedyPipe<'a> {
    model: &'a DenseModel,
    slot: &'a mut CpuSlot,
    vocab: usize,
    full_vocab: usize,
    queue: std::collections::VecDeque<u32>,
    last: Option<u32>,
}

impl GreedyPipe for CpuGreedyPipe<'_> {
    fn submit(&mut self, token: Option<u32>, pos: usize) -> Result<()> {
        if pos >= self.model.opts.ctx {
            return Err(Error::invalid(format!("position {pos} is past the context")));
        }
        let tok = match token {
            Some(t) => {
                if !self.queue.is_empty() {
                    return Err(Error::invalid("an explicit token while steps are in flight"));
                }
                t
            }
            None => self.last.ok_or_else(|| Error::invalid("no step before"))?,
        };
        let mut logits = vec![0f32; self.full_vocab];
        self.model.run_slot(
            self.slot,
            Some(&[tok]),
            None,
            1,
            pos,
            None,
            false,
            SegmentLogits::Last(&mut logits),
        )?;
        let mut best = 0usize;
        let lim = self.vocab.min(logits.len());
        for i in 1..lim {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        let a = best as u32;
        self.last = Some(a);
        self.queue.push_back(a);
        Ok(())
    }

    fn next(&mut self) -> Result<u32> {
        self.queue.pop_front().ok_or_else(|| Error::invalid("nothing in flight"))
    }

    fn pending(&self) -> usize {
        self.queue.len()
    }

    fn drain(&mut self) -> Result<()> {
        self.queue.clear();
        Ok(())
    }
}

fn slot_mut(slot: &mut dyn SlotState) -> Result<&mut CpuSlot> {
    slot.as_any_mut().downcast_mut::<CpuSlot>().ok_or_else(|| Error::invalid("the slot is not a CPU slot"))
}

fn slot_ref(slot: &dyn SlotState) -> Result<&CpuSlot> {
    slot.as_any().downcast_ref::<CpuSlot>().ok_or_else(|| Error::invalid("the slot is not a CPU slot"))
}

/// Java `GqaStep.run`: projections, QK-norm / RoPE, value norm, temperature, store, attend (and the bidirectional version).
#[allow(clippy::too_many_arguments)]
fn gqa_step(
    kv: &mut KvSlot,
    mm: &mut CpuMatmul,
    buf: &mut Scratch,
    layer: usize,
    g: &Gqa,
    gw: &jllm_model::weights::GqaWeights,
    table: &RopeTable,
    rope: &Rope,
    n: usize,
    pos: usize,
    dim: usize,
    eps: f32,
    _threads: usize,
    bidirectional: bool,
    pool: &Arc<ThreadPool>,
) -> Result<()> {
    let (qd, kd, hd) = (g.q_dim(), g.kv_dim(), g.head_dim);
    let xb = &buf.xb[..n * dim];
    mm.mul(&gw.wq, xb, &mut buf.q[..n * qd], n, false);
    mm.mul(&gw.wk, xb, &mut buf.k[..n * kd], n, false);
    match &gw.wv {
        Some(wv) => mm.mul(wv, xb, &mut buf.v[..n * kd], n, false),
        None => buf.v[..n * kd].copy_from_slice(&buf.k[..n * kd]),
    }
    if let Some(bq) = &gw.bq {
        add_bias(&mut buf.q[..n * qd], bq, n);
        if let Some(bk) = &gw.bk {
            add_bias(&mut buf.k[..n * kd], bk, n);
        }
        if let (Some(bv), Some(_)) = (&gw.bv, &gw.wv) {
            add_bias(&mut buf.v[..n * kd], bv, n);
        }
    }
    norm_rope(&mut buf.q[..n * qd], n, g.heads, hd, gw.q_norm.as_deref(), table, rope, pos, eps, &mut buf.tmp);
    norm_rope(&mut buf.k[..n * kd], n, g.kv_heads, hd, gw.k_norm.as_deref(), table, rope, pos, eps, &mut buf.tmp);
    if g.v_norm {
        norm_v(&mut buf.v[..n * kd], n, hd, &buf.ones[..hd], eps);
    }
    if g.temp_floor > 0 {
        for t in 0..n {
            let f = g.temp_factor((pos + t) as i64);
            for x in &mut buf.q[t * qd..(t + 1) * qd] {
                *x *= f;
            }
        }
    }
    kv.store(layer, pos, &buf.k[..n * kd], &buf.v[..n * kd], n);
    let opts = AttnOpts::new(g.window, g.scale, g.softcap).with_chunk(g.chunk).with_sinks(gw.sinks.as_deref());
    if bidirectional && n > 1 {
        let mut qrow = vec![0f32; qd];
        let mut arow = vec![0f32; g.out_dim()];
        for t in 0..n {
            qrow.copy_from_slice(&buf.q[t * qd..(t + 1) * qd]);
            let one = AttnOpts { chunk: opts.chunk, sinks: opts.sinks, ..opts };
            kv.attention(pool, layer, 1, pos + n - 1, &qrow, &mut arow, &one);
            buf.att[t * g.out_dim()..(t + 1) * g.out_dim()].copy_from_slice(&arow);
        }
    } else {
        kv.attention(pool, layer, n, pos, &buf.q[..n * qd], &mut buf.att[..n * g.out_dim()], &opts);
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ layer helpers

/// Java `VectorKernels.rmsnormRow` of `n` rows of width `dim` (Java `rmsnorm`).
fn rmsnorm(inp: &[f32], out: &mut [f32], w: &[f32], n: usize, dim: usize, eps: f32) {
    for t in 0..n {
        vector::rmsnorm_row(&inp[t * dim..(t + 1) * dim], &mut out[t * dim..(t + 1) * dim], w, eps);
    }
}

fn rmsnorm_row(inp: &[f32], out: &mut [f32], w: &[f32], eps: f32) {
    vector::rmsnorm_row(inp, out, w, eps);
}

/// `buf[t * len + i] += bias[i]` for `n` rows (Java `addBias`).
fn add_bias(buf: &mut [f32], bias: &[f32], n: usize) {
    let w = bias.len();
    for t in 0..n {
        for (v, b) in buf[t * w..(t + 1) * w].iter_mut().zip(bias) {
            *v += b;
        }
    }
}

/// Per-head RMSNorm (when the layer has QK-norm) and rotary embedding of the `n` rows of `buf` (`heads * hd` wide),
/// row `t` at position `pos + t` (Java `GqaStep.normRope` / `normRopeHeads`). `tmp` holds the head before it is
/// normalized in place.
#[allow(clippy::too_many_arguments)]
fn norm_rope(
    buf: &mut [f32],
    n: usize,
    heads: usize,
    hd: usize,
    norm: Option<&[f32]>,
    table: &RopeTable,
    rope: &Rope,
    pos: usize,
    eps: f32,
    tmp: &mut [f32],
) {
    let half = table.rotary_dim / 2;
    let interleaved = table.pairing == Pairing::Interleaved;
    for t in 0..n {
        let ro = (pos + t) * half;
        for h in 0..heads {
            let o = (t * heads + h) * hd;
            let head = &mut buf[o..o + hd];
            if let Some(w) = norm {
                tmp[..hd].copy_from_slice(head);
                vector::rmsnorm_row(&tmp[..hd], head, w, eps);
            }
            if interleaved {
                rotate_interleaved(head, 0, table.rotary_dim, &rope.cos, &rope.sin, ro);
            } else {
                vector::rope(&mut head[..table.rotary_dim], half, &rope.cos[ro..ro + half], &rope.sin[ro..ro + half]);
            }
        }
    }
}

/// Parameterless RMS norm of every value head of `n` rows (`Java GqaStep.normV`): `v` is `[n][heads * hd]`.
fn norm_v(v: &mut [f32], n: usize, hd: usize, ones: &[f32], eps: f32) {
    let heads = v.len() / (n * hd);
    let stride = heads * hd;
    let mut tmp = vec![0f32; hd];
    for t in 0..n {
        for h in 0..heads {
            let o = t * stride + h * hd;
            tmp.copy_from_slice(&v[o..o + hd]);
            vector::rmsnorm_row(&tmp[..hd], &mut v[o..o + hd], ones, eps);
        }
    }
}

/// Java's `Residual`: `x += proj(inp)` (`addPlain`, with its bias as `x += (proj + bias)`), or for a family that
/// normalizes its sub-layer outputs (`norm` present) `x += rmsnorm(proj(inp) + bias) * norm` (`addPostNormed`).
/// `staging` is the `[n][dim]` temporary of the projection.
#[allow(clippy::too_many_arguments)]
fn add_proj(
    mm: &mut CpuMatmul,
    wt: &QTensor,
    bias: Option<&[f32]>,
    inp: &[f32],
    x: &mut [f32],
    staging: &mut [f32],
    tmp: &mut [f32],
    norm: Option<&[f32]>,
    n: usize,
    dim: usize,
    eps: f32,
) {
    match norm {
        None => match bias {
            None => mm.mul(wt, inp, x, n, true),
            Some(b) => {
                mm.mul(wt, inp, staging, n, false);
                for t in 0..n {
                    for i in 0..dim {
                        x[t * dim + i] += staging[t * dim + i] + b[i];
                    }
                }
            }
        },
        Some(w) => {
            mm.mul(wt, inp, staging, n, false);
            if let Some(b) = bias {
                add_bias(&mut staging[..n * dim], b, n);
            }
            for t in 0..n {
                let row = &mut staging[t * dim..(t + 1) * dim];
                tmp[..dim].copy_from_slice(row);
                vector::rmsnorm_row(&tmp[..dim], row, w, eps);
                for i in 0..dim {
                    x[t * dim + i] += row[i];
                }
            }
        }
    }
}

/// Final logit soft-cap `tanh(x / cap) * cap` (`cap > 0`), with the fast tanh under the same switch as Java's `FASTMATH`.
fn softcap(x: &mut [f32], cap: f32) {
    if cap <= 0.0 {
        return;
    }
    if vector::fastmath() {
        vector::softcap_fast(x, cap);
    } else {
        for v in x.iter_mut() {
            *v = gemma_math::softcap(*v, cap);
        }
    }
}

// ------------------------------------------------------------------------------------------------ model selection
//
// Java's `ModelLoader.newBackend` picks `CpuBackend`, `MambaCpuBackend`, `HybridCpuBackend` or `Qwen3NextCpuBackend` from
// the architecture. The model / slot split is the same for all four; [`CpuModel`] is the enum facade the loader and the
// engine construct (`CpuModel::new`) and downcasts each slot to the backend's own concrete type.

use jllm_model::Architecture;

use crate::hybrid::HybridModel;
use crate::mamba::MambaModel;
use crate::qwen3next::Qwen3NextModel;

enum CpuModelInner {
    Dense(Box<DenseModel>),
    Mamba(MambaModel),
    Hybrid(HybridModel),
    Qwen3Next(Qwen3NextModel),
}

/// The CPU backend of any architecture the port can run: the dense decoder path of [`DenseModel`], or the Mamba,
/// hybrid or Qwen3-Next backend selected from `weights.arch`.
pub struct CpuModel {
    inner: CpuModelInner,
}

impl CpuModel {
    /// Chooses the CPU backend for `weights`' architecture (`ModelLoader.newBackend`'s CPU branch).
    pub fn new(weights: Arc<ModelWeights>, opts: CpuOptions) -> Result<CpuModel> {
        let inner = match &weights.arch {
            Architecture::Decoder(_) => CpuModelInner::Dense(Box::new(DenseModel::new(weights, opts)?)),
            Architecture::Mamba(_) => CpuModelInner::Mamba(MambaModel::new(weights, opts)?),
            Architecture::Hybrid(_) => CpuModelInner::Hybrid(HybridModel::new(weights, opts)?),
            Architecture::Qwen3Next(_) => CpuModelInner::Qwen3Next(Qwen3NextModel::new(weights, opts)?),
        };
        Ok(CpuModel { inner })
    }

    /// Like [`CpuModel::new`] with a paged KV pool; only the dense decoder path has a paged cache (WP C5).
    pub fn new_with_pool(weights: Arc<ModelWeights>, opts: CpuOptions, kv_pool: Option<Arc<KvPool>>) -> Result<CpuModel> {
        match &weights.arch {
            Architecture::Decoder(_) => Ok(CpuModel { inner: CpuModelInner::Dense(Box::new(DenseModel::new_with_pool(weights, opts, kv_pool)?)) }),
            _ if kv_pool.is_none() => CpuModel::new(weights, opts),
            _ => Err(Error::Unsupported(
                "the paged KV cache does not apply to Mamba / hybrid / Qwen3-Next models: a recurrent state cannot be shared per block".into(),
            )),
        }
    }

    /// A dense decoder model over a paged KV pool.
    pub fn new_paged(weights: Arc<ModelWeights>, opts: CpuOptions, pool: Arc<KvPool>) -> Result<CpuModel> {
        Ok(CpuModel { inner: CpuModelInner::Dense(Box::new(DenseModel::new_paged(weights, opts, pool)?)) })
    }

    pub fn new_kv_pool(
        weights: &ModelWeights,
        ctx: usize,
        slots: usize,
        kv_dtype: KvDtype,
        block_tokens: usize,
        pool_tokens: i64,
        rotate_q8: bool,
    ) -> Result<Option<Arc<KvPool>>> {
        DenseModel::new_kv_pool(weights, ctx, slots, kv_dtype, block_tokens, pool_tokens, rotate_q8)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_kv_pool_with_tier(
        weights: &ModelWeights,
        ctx: usize,
        slots: usize,
        kv_dtype: KvDtype,
        block_tokens: usize,
        pool_tokens: i64,
        rotate_q8: bool,
        hot_bytes: Option<u64>,
        tier_dir: Option<&std::path::Path>,
    ) -> Result<Option<Arc<KvPool>>> {
        DenseModel::new_kv_pool_with_tier(weights, ctx, slots, kv_dtype, block_tokens, pool_tokens, rotate_q8, hot_bytes, tier_dir)
    }

    pub fn weights(&self) -> &Arc<ModelWeights> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.weights(),
            CpuModelInner::Mamba(m) => m.weights(),
            CpuModelInner::Hybrid(m) => m.weights(),
            CpuModelInner::Qwen3Next(m) => m.weights(),
        }
    }

    pub fn options(&self) -> &CpuOptions {
        match &self.inner {
            CpuModelInner::Dense(m) => m.options(),
            CpuModelInner::Mamba(m) => m.options(),
            CpuModelInner::Hybrid(m) => m.options(),
            CpuModelInner::Qwen3Next(m) => m.options(),
        }
    }

    pub fn kv_pool(&self) -> Option<&Arc<KvPool>> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.kv_pool(),
            _ => None,
        }
    }

    pub fn configure_batch_int8_rows(rows: usize) {
        DenseModel::configure_batch_int8_rows(rows)
    }

    pub fn slab_counts(pool: &KvPool) -> Option<(usize, usize)> {
        DenseModel::slab_counts(pool)
    }

    pub fn record_sparse_selection(&self, slot: &mut dyn SlotState) -> Result<()> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.record_sparse_selection(slot),
            _ => Err(Error::Unsupported("sparse attention is only implemented for the dense CPU backend".into())),
        }
    }

    pub fn last_sparse_selection<'a>(&self, slot: &'a dyn SlotState) -> Option<&'a [Vec<u32>]> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.last_sparse_selection(slot),
            _ => None,
        }
    }

    /// Qwen3-Next's `setRecurrence(chunked, chunk)` switch (Java `Qwen3NextCpuBackend.setRecurrence`); no-op on other
    /// architectures so tests and benchmarks can call it on any CPU model.
    pub fn set_recurrence(&self, chunked: bool, chunk: usize) {
        if let CpuModelInner::Qwen3Next(m) = &self.inner {
            m.set_recurrence(chunked, chunk);
        }
    }
}

impl Model for CpuModel {
    fn name(&self) -> &str {
        match &self.inner {
            CpuModelInner::Dense(m) => m.name(),
            CpuModelInner::Mamba(m) => m.name(),
            CpuModelInner::Hybrid(m) => m.name(),
            CpuModelInner::Qwen3Next(m) => m.name(),
        }
    }
    fn context_length(&self) -> usize {
        match &self.inner {
            CpuModelInner::Dense(m) => m.context_length(),
            CpuModelInner::Mamba(m) => m.context_length(),
            CpuModelInner::Hybrid(m) => m.context_length(),
            CpuModelInner::Qwen3Next(m) => m.context_length(),
        }
    }
    fn max_batch(&self) -> usize {
        match &self.inner {
            CpuModelInner::Dense(m) => m.max_batch(),
            CpuModelInner::Mamba(m) => m.max_batch(),
            CpuModelInner::Hybrid(m) => m.max_batch(),
            CpuModelInner::Qwen3Next(m) => m.max_batch(),
        }
    }
    fn new_slot(&self) -> Result<Box<dyn SlotState>> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.new_slot(),
            CpuModelInner::Mamba(m) => m.new_slot(),
            CpuModelInner::Hybrid(m) => m.new_slot(),
            CpuModelInner::Qwen3Next(m) => m.new_slot(),
        }
    }
    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.forward(slot, tokens, pos, logits),
            CpuModelInner::Mamba(m) => m.forward(slot, tokens, pos, logits),
            CpuModelInner::Hybrid(m) => m.forward(slot, tokens, pos, logits),
            CpuModelInner::Qwen3Next(m) => m.forward(slot, tokens, pos, logits),
        }
    }
    fn forward_all(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits_out: &mut [f32], stride: usize) -> Result<()> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.forward_all(slot, tokens, pos, logits_out, stride),
            CpuModelInner::Mamba(m) => m.forward_all(slot, tokens, pos, logits_out, stride),
            CpuModelInner::Hybrid(m) => m.forward_all(slot, tokens, pos, logits_out, stride),
            CpuModelInner::Qwen3Next(m) => m.forward_all(slot, tokens, pos, logits_out, stride),
        }
    }
    fn supports_embeds(&self) -> bool {
        match &self.inner {
            CpuModelInner::Dense(m) => m.supports_embeds(),
            CpuModelInner::Mamba(m) => m.supports_embeds(),
            CpuModelInner::Hybrid(m) => m.supports_embeds(),
            CpuModelInner::Qwen3Next(m) => m.supports_embeds(),
        }
    }
    fn forward_embeds(
        &self,
        slot: &mut dyn SlotState,
        embeds: &[f32],
        n: usize,
        pos: usize,
        deepstack: Option<&[&[f32]]>,
        logits: Option<&mut [f32]>,
    ) -> Result<()> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.forward_embeds(slot, embeds, n, pos, deepstack, logits),
            CpuModelInner::Mamba(m) => m.forward_embeds(slot, embeds, n, pos, deepstack, logits),
            CpuModelInner::Hybrid(m) => m.forward_embeds(slot, embeds, n, pos, deepstack, logits),
            CpuModelInner::Qwen3Next(m) => m.forward_embeds(slot, embeds, n, pos, deepstack, logits),
        }
    }
    fn supports_bidirectional_span(&self) -> bool {
        match &self.inner {
            CpuModelInner::Dense(m) => m.supports_bidirectional_span(),
            CpuModelInner::Mamba(m) => m.supports_bidirectional_span(),
            CpuModelInner::Hybrid(m) => m.supports_bidirectional_span(),
            CpuModelInner::Qwen3Next(m) => m.supports_bidirectional_span(),
        }
    }
    fn forward_embeds_bidirectional(&self, slot: &mut dyn SlotState, embeds: &[f32], n: usize, pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.forward_embeds_bidirectional(slot, embeds, n, pos, logits),
            CpuModelInner::Mamba(m) => m.forward_embeds_bidirectional(slot, embeds, n, pos, logits),
            CpuModelInner::Hybrid(m) => m.forward_embeds_bidirectional(slot, embeds, n, pos, logits),
            CpuModelInner::Qwen3Next(m) => m.forward_embeds_bidirectional(slot, embeds, n, pos, logits),
        }
    }
    fn set_rope_positions(&self, slot: &mut dyn SlotState, from: usize, p: Option<&jllm_model::rope::RopePositions>) -> Result<bool> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.set_rope_positions(slot, from, p),
            CpuModelInner::Mamba(m) => m.set_rope_positions(slot, from, p),
            CpuModelInner::Hybrid(m) => m.set_rope_positions(slot, from, p),
            CpuModelInner::Qwen3Next(m) => m.set_rope_positions(slot, from, p),
        }
    }
    fn forward_batch(&self, rows: &mut [jllm_model::backend::BatchRow<'_>]) -> Result<bool> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.forward_batch(rows),
            CpuModelInner::Mamba(m) => m.forward_batch(rows),
            CpuModelInner::Hybrid(m) => m.forward_batch(rows),
            CpuModelInner::Qwen3Next(m) => m.forward_batch(rows),
        }
    }
    fn forward_mixed(&self, segments: &mut [jllm_model::backend::Segment<'_>]) -> Result<bool> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.forward_mixed(segments),
            CpuModelInner::Mamba(m) => m.forward_mixed(segments),
            CpuModelInner::Hybrid(m) => m.forward_mixed(segments),
            CpuModelInner::Qwen3Next(m) => m.forward_mixed(segments),
        }
    }
    fn supports_prefix_reuse(&self) -> bool {
        match &self.inner {
            CpuModelInner::Dense(m) => m.supports_prefix_reuse(),
            CpuModelInner::Mamba(m) => m.supports_prefix_reuse(),
            CpuModelInner::Hybrid(m) => m.supports_prefix_reuse(),
            CpuModelInner::Qwen3Next(m) => m.supports_prefix_reuse(),
        }
    }
    fn has_mtp(&self) -> bool {
        match &self.inner {
            CpuModelInner::Dense(m) => m.has_mtp(),
            CpuModelInner::Mamba(m) => m.has_mtp(),
            CpuModelInner::Hybrid(m) => m.has_mtp(),
            CpuModelInner::Qwen3Next(m) => m.has_mtp(),
        }
    }
    fn enable_mtp(&self, slot: &mut dyn SlotState, on: bool) -> Result<()> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.enable_mtp(slot, on),
            CpuModelInner::Mamba(m) => m.enable_mtp(slot, on),
            CpuModelInner::Hybrid(m) => m.enable_mtp(slot, on),
            CpuModelInner::Qwen3Next(m) => m.enable_mtp(slot, on),
        }
    }
    fn mtp_draft(&self, slot: &mut dyn SlotState, token: u32, logits: &mut [f32]) -> Result<()> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.mtp_draft(slot, token, logits),
            CpuModelInner::Mamba(m) => m.mtp_draft(slot, token, logits),
            CpuModelInner::Hybrid(m) => m.mtp_draft(slot, token, logits),
            CpuModelInner::Qwen3Next(m) => m.mtp_draft(slot, token, logits),
        }
    }
    fn supports_rollback(&self) -> bool {
        match &self.inner {
            CpuModelInner::Dense(m) => m.supports_rollback(),
            CpuModelInner::Mamba(m) => m.supports_rollback(),
            CpuModelInner::Hybrid(m) => m.supports_rollback(),
            CpuModelInner::Qwen3Next(m) => m.supports_rollback(),
        }
    }
    fn checkpoint_state(&self, slot: &mut dyn SlotState) -> Result<()> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.checkpoint_state(slot),
            CpuModelInner::Mamba(m) => m.checkpoint_state(slot),
            CpuModelInner::Hybrid(m) => m.checkpoint_state(slot),
            CpuModelInner::Qwen3Next(m) => m.checkpoint_state(slot),
        }
    }
    fn rollback_state(&self, slot: &mut dyn SlotState, keep: usize) -> Result<()> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.rollback_state(slot, keep),
            CpuModelInner::Mamba(m) => m.rollback_state(slot, keep),
            CpuModelInner::Hybrid(m) => m.rollback_state(slot, keep),
            CpuModelInner::Qwen3Next(m) => m.rollback_state(slot, keep),
        }
    }
    fn state_format(&self) -> Option<String> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.state_format(),
            CpuModelInner::Mamba(m) => m.state_format(),
            CpuModelInner::Hybrid(m) => m.state_format(),
            CpuModelInner::Qwen3Next(m) => m.state_format(),
        }
    }
    fn save_state(&self, slot: &dyn SlotState, n: usize, out: &mut dyn Write) -> Result<()> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.save_state(slot, n, out),
            CpuModelInner::Mamba(m) => m.save_state(slot, n, out),
            CpuModelInner::Hybrid(m) => m.save_state(slot, n, out),
            CpuModelInner::Qwen3Next(m) => m.save_state(slot, n, out),
        }
    }
    fn load_state(&self, slot: &mut dyn SlotState, n: usize, input: &mut dyn Read) -> Result<()> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.load_state(slot, n, input),
            CpuModelInner::Mamba(m) => m.load_state(slot, n, input),
            CpuModelInner::Hybrid(m) => m.load_state(slot, n, input),
            CpuModelInner::Qwen3Next(m) => m.load_state(slot, n, input),
        }
    }
    fn load_state_prefix(&self, slot: &mut dyn SlotState, n: usize, stored: usize, input: &mut dyn Read) -> Result<()> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.load_state_prefix(slot, n, stored, input),
            CpuModelInner::Mamba(m) => m.load_state_prefix(slot, n, stored, input),
            CpuModelInner::Hybrid(m) => m.load_state_prefix(slot, n, stored, input),
            CpuModelInner::Qwen3Next(m) => m.load_state_prefix(slot, n, stored, input),
        }
    }
    fn can_save_while_serving(&self) -> bool {
        match &self.inner {
            CpuModelInner::Dense(m) => m.can_save_while_serving(),
            CpuModelInner::Mamba(m) => m.can_save_while_serving(),
            CpuModelInner::Hybrid(m) => m.can_save_while_serving(),
            CpuModelInner::Qwen3Next(m) => m.can_save_while_serving(),
        }
    }
    fn snapshot_state(&self, slot: &mut dyn SlotState, n: usize) -> Result<Option<Box<dyn jllm_model::backend::StateSnapshot>>> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.snapshot_state(slot, n),
            CpuModelInner::Mamba(m) => m.snapshot_state(slot, n),
            CpuModelInner::Hybrid(m) => m.snapshot_state(slot, n),
            CpuModelInner::Qwen3Next(m) => m.snapshot_state(slot, n),
        }
    }
    fn copy_state_from(&self, dst: &mut dyn SlotState, src: &dyn SlotState, n: usize) -> Result<()> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.copy_state_from(dst, src, n),
            CpuModelInner::Mamba(m) => m.copy_state_from(dst, src, n),
            CpuModelInner::Hybrid(m) => m.copy_state_from(dst, src, n),
            CpuModelInner::Qwen3Next(m) => m.copy_state_from(dst, src, n),
        }
    }
    fn greedy_pipe<'a>(&'a self, slot: &'a mut dyn SlotState, vocab: usize) -> Option<Box<dyn jllm_model::backend::GreedyPipe + 'a>> {
        match &self.inner {
            CpuModelInner::Dense(m) => m.greedy_pipe(slot, vocab),
            CpuModelInner::Mamba(m) => m.greedy_pipe(slot, vocab),
            CpuModelInner::Hybrid(m) => m.greedy_pipe(slot, vocab),
            CpuModelInner::Qwen3Next(m) => m.greedy_pipe(slot, vocab),
        }
    }
}
