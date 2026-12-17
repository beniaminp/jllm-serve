//! Port of `metal/MetalBackend.java` (work package X3), restructured after docs/30 §30.4:
//!
//! * [`MetalBackend`] is the shared, immutable half (`Model`): the weights, the one device context ([`MetalKernels`] in
//!   a `Mutex`), the wrapped weight buffers, the per-layer plans, the activation buffers and all pass logic.
//! * [`MetalSlot`] is one conversation's mutable state (`SlotState`): its KV cache (flat per-layer buffers, a paged
//!   sequence over [`MetalKvStorage`], or a streamed cache with two windows over host memory), its q4 recent rings and
//!   its custom rotary position flag.
//!
//! The batched passes (`forward_batch`, `forward_mixed`) work on the same device context and activation buffers of the
//! model and the slots' own caches. A single-slot pass, batched pass and mixed pass all hold the model's `k` mutex for
//! the duration of the pass, so slots of a model never share the device concurrently (the Java `BatchGroup` device lock
//! also serialises them).
//!
//! What is ported here: dense grouped-query attention decoders (Llama, Mistral, Qwen2, Qwen3, Gemma, GLM, Phi; QK-norm,
//! biases, post-norms, layer scalar, partial / interleaved / scaled rotary tables, attention sinks / chunk / temperature
//! via the extra buffer, flash prefill, flash decode, decode attention, decode replay, pipelined greedy decoding, flat /
//! paged / streamed caches, saved / loaded / copied / snapshotted states, prefix copy, rope positions and embeddings input,
//! and the paged mixed and batched passes). Not ported: DeepSeek MLA, mixture-of-experts layers, the CPU-expert split,
//! the memory planner's runtime expert re-placement and sparse decode attention (the latter falls back to dense
//! attention); these are WP X4 / X6 follow-ups and report an [`Error::Unsupported`] at construction.

#![allow(clippy::too_many_arguments)]
#![forbid(unsafe_code)]

use crate::kernels::{
    AttnExtra, KernelConfig, KvDtype as MetalKvDtype, MetalKernels, MoeMath, Q4Ring, Q4_GROUP, decode_attention_fits,
};
use crate::kv_storage::MetalKvStorage;
use crate::metal::{Buffer, Metal, OpenOptions};
use crate::expert_placement as ep;
use crate::mla::{MlaMetal, MlaShared};
use crate::moe_split::MoeSplit;
use jllm_cpu::matmul::CpuMatmul;
use jllm_cpu::moe::{MoeScratch, batched as cpu_moe_batched, token as cpu_moe_token};
use jllm_cpu::pool::ThreadPool;
use jllm_model::mlp::{Moe, Router, TopK};
use jllm_model::weights::MoeWeights;
use crate::streamed_kv::StreamedKv;
use crate::tuner::{GqaDims, Tuner, TunerConfig};
use jllm_base::{Error, Result, Value};
use jllm_formats::QTensor;
use jllm_kv::dtype as kv_dtype;
use jllm_kv::q4 as kv_q4;
use jllm_kv::{
    KvDtype, KvPool, KvSequence, KvSparse, KvStorage, KvTierConfig, PagedSequence, Stream as KvStream,
};
use jllm_model::arch::Core;
use jllm_model::attention::{Attention, Gqa};
use jllm_model::backend::{
    BatchRow, GreedyPipe, Model, Segment, SegmentLogits, SlotState, StateReader, StateSnapshot, skip_state,
};
use jllm_model::decoder::Decoder;
use jllm_model::mlp::{Activation as MlpActivation, Mlp};
use jllm_model::model_weights::ModelWeights;
use jllm_model::rope::{Pairing, Rope};
use jllm_model::weights::{AttnWeights, MlpWeights};
use std::collections::{BTreeSet, HashMap};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// How a [`MetalBackend`] is built (the constructor arguments of `MetalBackend.java` plus the tuner and settings).
#[derive(Clone)]
pub struct MetalOptions {
    /// Context length: the KV capacity and the length of the rope tables.
    pub ctx: usize,
    /// Most tokens per forward call (prefill chunk) and the rows of the activation buffers.
    pub max_batch: usize,
    /// The KV cache type (`backend.kv-dtype`).
    pub kv_dtype: KvDtype,
    /// The kernel tunables (`-Djllm.metal.*`).
    pub kernel: KernelConfig,
    /// Which device / emulator library `Metal::create` uses.
    pub open: OpenOptions,
    /// Forced tuner choices (`jllm.metal.*` properties).
    pub tuner: TunerConfig,
    /// Tuner cache file; `None` = `~/.cache/jllm/metal-tuning.properties`.
    pub tuner_cache: Option<PathBuf>,
    /// Tier settings (`backend.kv-tier*`), including the streamed-KV mode of X6.
    pub tier: Option<KvTierConfig>,
    /// Paged KV pool shared by the slots (from [`MetalBackend::new_kv_pool`]); `None` = flat cache.
    pub pool: Option<Arc<KvPool>>,
    /// Query heads per attention threadgroup (`-Djllm.metal.attnGroup`), 0 = automatic (1).
    pub attn_group: i32,
    /// Which MoE layers run their routed experts on the CPU (`backend.metal.cpu-moe`).
    pub split: MoeSplit,
}

impl MetalOptions {
    pub fn new(ctx: usize, max_batch: usize, kv_dtype: KvDtype) -> MetalOptions {
        MetalOptions {
            ctx,
            max_batch,
            kv_dtype,
            kernel: KernelConfig::default(),
            open: OpenOptions::default(),
            tuner: TunerConfig::default(),
            tuner_cache: None,
            tier: None,
            pool: None,
            attn_group: 0,
            split: MoeSplit::OFF,
        }
    }
}

fn local_kv(d: KvDtype) -> MetalKvDtype {
    match d {
        KvDtype::F32 => MetalKvDtype::F32,
        KvDtype::F16 => MetalKvDtype::F16,
        KvDtype::Q8 => MetalKvDtype::Q8,
        KvDtype::Q4 => MetalKvDtype::Q4,
    }
}

fn kv_suffix(d: KvDtype) -> &'static str {
    local_kv(d).suffix()
}

fn row_bytes(d: KvDtype, width: usize, heads: usize) -> usize {
    d.row_bytes(width, heads)
}

fn row_stride(d: KvDtype, width: usize, heads: usize) -> i32 {
    (row_bytes(d, width, heads) / d.bytes()) as i32
}

fn merr(e: crate::device::MetalError) -> Error {
    Error::other(e)
}

fn kverr(e: jllm_kv::KvError) -> Error {
    Error::other(e)
}

fn unsup(msg: &str) -> Error {
    Error::Unsupported(msg.to_string())
}

/// The attention choices of one layer head shape (`MetalBackend.AttnChoice`).
#[derive(Clone, Debug)]
struct AttnChoice {
    kernel: String,
    group: i32,
    flash_prefill: bool,
    flash_decode: bool,
    decode_attn: bool,
    prefill_kernel: String,
}

fn shape_key(g: &Gqa) -> String {
    format!("{}x{}/{}", g.head_dim, g.heads, g.kv_heads)
}

fn attn_group_for(opts_group: i32, g: &Gqa) -> i32 {
    let group = g.heads / g.kv_heads;
    let hd = g.head_dim;
    let specialised = matches!(hd, 64 | 128 | 256);
    if specialised
        && opts_group > 0
        && opts_group <= 8
        && (opts_group as u32).is_power_of_two()
        && group.is_multiple_of(opts_group as usize)
    {
        opts_group
    } else {
        1
    }
}

// ------------------------------------------------------------------ layer plans

#[derive(Clone)]
struct GqaPlan {
    g: Gqa,
    wq: QTensor,
    wk: QTensor,
    wv: Option<QTensor>,
    bwq: Buffer,
    bwk: Buffer,
    bwv: Option<Buffer>,
    bq: Option<Buffer>,
    bk: Option<Buffer>,
    bv: Option<Buffer>,
    q_norm: Option<Buffer>,
    k_norm: Option<Buffer>,
    cos: Buffer,
    sin: Buffer,
    partial: bool,
    full_rotation: bool,
    rotary_dim: i32,
    adjacent: bool,
    special: bool,
    extra: Option<Buffer>,
    attn_kernel: String,
    attn_group: i32,
    flash_prefill: bool,
    flash_decode: bool,
    decode_attn: bool,
    prefill_kernel: String,
}

#[derive(Clone)]
struct DensePlan {
    gate_up: QTensor,
    down: QTensor,
    b_gate_up: Buffer,
    b_down: Buffer,
    ffn_norm: Buffer,
    post_mlp_norm: Option<Buffer>,
    gelu: bool,
}

#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
enum AttnPlan {
    Gqa(GqaPlan),
    Mla { rope_table: usize },
}

#[derive(Clone)]
struct MoePlan {
    spec: Moe,
    weights: MoeWeights,
    ffn_norm: Buffer,
    router: Buffer,
    router_bias: Option<Buffer>,
    map: Option<Buffer>,
    gassign: Option<Buffer>,
    counts: Option<Buffer>,
    gate_up: QTensor,
    down: QTensor,
    b_gate_up: Option<Buffer>,
    b_down: Option<Buffer>,
    gpu_experts: usize,
    cold: Option<Vec<bool>>,
    all_cold: bool,
    math: MoeMath,
    shared_gate_up: Option<Buffer>,
    shared_down: Option<Buffer>,
}

#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
enum FfnPlan {
    Dense(DensePlan),
    Moe(MoePlan),
}

#[derive(Clone)]
struct LayerPlan {
    attn_norm: Buffer,
    post_attn_norm: Option<Buffer>,
    wo: QTensor,
    wo_buf: Buffer,
    wo_bias: Option<Buffer>,
    attention: AttnPlan,
    ffn: FfnPlan,
    layer_scalar: f32,
}

struct CpuState {
    mm: CpuMatmul,
    scratch: MoeScratch,
    xb: Vec<f32>,
    y: Vec<f32>,
    assign: Vec<i32>,
    weight: Vec<f32>,
}

struct MoeState {
    cpu: Option<CpuState>,
    host_counts: Vec<Option<Vec<i64>>>,
}

/// The MoE CPU-expert placement and the mutable state of one model's MoE passes (Java `MetalBackend`'s CPU-expert
/// fields, shared by every slot of this model).
struct MoeRuntime {
    cold: Vec<Option<Vec<bool>>>,
    cpu_layers: usize,
    stats_on: bool,
    model_key: String,
    stats_file: Option<PathBuf>,
    steps: AtomicU64,
    count_step: AtomicBool,
    state: Mutex<MoeState>,
}

const COUNT_EVERY: u64 = 8;

/// Everything the passes read that never changes after construction (the wrapped weights, the plans, the activation
/// buffers, the table of the model's shape). `MetalKernels` lives apart, behind the backend's mutex.
struct ModelBuffers {
    dim: i32,
    layers: usize,
    ctx: usize,
    max_batch: usize,
    kv_dtype: KvDtype,
    q8_rot: bool,
    kv_half: bool,
    embed: QTensor,
    lm_head: QTensor,
    embed_q: Buffer,
    lm_head_q: Buffer,
    final_norm: Buffer,
    embed_scale: f32,
    final_softcap: f32,
    plans: Vec<LayerPlan>,
    x: Buffer,
    xb: Buffer,
    q: Buffer,
    att: Buffer,
    hidden: Buffer,
    scores: Buffer,
    logits_buf: Buffer,
    logits_all: Buffer,
    row_k: Buffer,
    row_v: Buffer,
    flash_part: Buffer,
    k_stage: Option<Buffer>,
    v_stage: Option<Buffer>,
    v_norm_ones: HashMap<usize, Buffer>,
    q4_recent: i32,
    q4_cap: i32,
    /// Distinct attention windows (0 = none), sorted, for the decode replay step key.
    windows: Vec<i32>,
    flash_decode: bool,
    decode_attn: bool,
    rope_tables: Vec<(jllm_model::rope::RopeTable, Buffer, Buffer)>,
    mla: Option<MlaMetal>,
    moe: MoeRuntime,
    assign: Option<Buffer>,
    route_weight: Option<Buffer>,
    moe_hidden: Option<Buffer>,
    moe_order: Option<Buffer>,
    moe_tiles: Option<Buffer>,
    moe_out: Option<Buffer>,
}

// ------------------------------------------------------------------ KV slot state

#[allow(clippy::large_enum_variant)]
enum SlotKv {
    Flat {
        keys: Vec<Buffer>,
        vals: Vec<Buffer>,
        rings: Option<Vec<Q4Ring>>,
    },
    Paged {
        seq: PagedSequence,
        page_tbl: Buffer,
        page_shift: i32,
    },
    Streamed {
        streamed: StreamedKv,
        win_k: [Buffer; 2],
        win_v: [Buffer; 2],
    },
}

static NEXT_SLOT: AtomicU64 = AtomicU64::new(1);

pub struct MetalSlot {
    kv: SlotKv,
    mla_cache: Vec<Buffer>,
    rope_custom_from: usize,
    state_row_bytes: usize,
    id: u64,
}

impl MetalSlot {
    fn is_paged(&self) -> bool {
        matches!(self.kv, SlotKv::Paged { .. })
    }

    fn is_streamed(&self) -> bool {
        matches!(self.kv, SlotKv::Streamed { .. })
    }

    fn page_of(&self) -> (Option<Buffer>, i32) {
        match &self.kv {
            SlotKv::Paged { page_tbl, page_shift, .. } => (Some(*page_tbl), *page_shift),
            _ => (None, 0),
        }
    }

    fn row_of(&self, s: usize) -> usize {
        match &self.kv {
            SlotKv::Paged { seq, page_shift, .. } => {
                let b = seq.block_tokens();
                let shift = *page_shift as usize;
                ((seq.block(s >> shift) as usize) << shift) | (s & (b - 1))
            }
            _ => s,
        }
    }

    fn begin_write(&mut self, pos: usize, n: usize) -> Result<()> {
        if let SlotKv::Paged { seq, .. } = &mut self.kv {
            seq.begin_write(pos, n).map_err(kverr)?;
        }
        Ok(())
    }

    fn keys_vals(&self, l: usize) -> (Buffer, Buffer, u64, bool) {
        match &self.kv {
            SlotKv::Flat { keys, vals, .. } => (keys[l], vals[l], 0, false),
            SlotKv::Paged { seq, .. } => {
                let st = seq.pool().storage();
                let st = st.as_any().and_then(|a| a.downcast_ref::<MetalKvStorage>()).expect("paged Metal storage");
                (st.keys[l], st.vals[l], 0, true)
            }
            SlotKv::Streamed { win_k, win_v, .. } => (win_k[l & 1], win_v[l & 1], 0, false),
        }
    }

    fn q4_ring(&self, l: usize) -> Option<Q4Ring> {
        match &self.kv {
            SlotKv::Flat { rings: Some(r), .. } => r.get(l).copied(),
            _ => None,
        }
    }
}

impl SlotState for MetalSlot {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    fn kv_sequence(&self) -> Option<&dyn KvSequence> {
        match &self.kv {
            SlotKv::Paged { seq, .. } => Some(seq),
            _ => None,
        }
    }

    fn kv_sequence_mut(&mut self) -> Option<&mut dyn KvSequence> {
        match &mut self.kv {
            SlotKv::Paged { seq, .. } => Some(seq),
            _ => None,
        }
    }

    fn rope_positions_custom(&self) -> bool {
        self.rope_custom_from != usize::MAX
    }

    fn state_reader(&self) -> Option<Arc<dyn StateReader>> {
        match &self.kv {
            _ if !self.mla_cache.is_empty() => Some(Arc::new(MlaReader {
                cache: self.mla_cache.clone(),
                row_bytes: self.state_row_bytes,
            })),
            SlotKv::Flat { keys, vals, .. } => Some(Arc::new(FlatReader {
                keys: keys.clone(),
                vals: vals.clone(),
                row_bytes: self.state_row_bytes,
                layers: keys.len(),
            })),
            SlotKv::Streamed { streamed, .. } => {
                let row = self.state_row_bytes;
                let ctx = streamed.keys(0).len() / row.max(1);
                let mut data = Vec::new();
                for l in 0..streamed.layers() {
                    data.extend_from_slice(streamed.keys(l));
                    data.extend_from_slice(streamed.values(l));
                }
                Some(Arc::new(MemReader { data, layers: streamed.layers(), ctx, row }))
            }
            SlotKv::Paged { .. } => None,
        }
    }
}

/// A flat cache's rows read from another thread (filled by the backend so it knows the row size).
struct FlatReader {
    keys: Vec<Buffer>,
    vals: Vec<Buffer>,
    row_bytes: usize,
    layers: usize,
}

/// A latent cache's rows read from another thread (MLA `state_reader`), layer after layer like `saveRows`.
struct MlaReader {
    cache: Vec<Buffer>,
    row_bytes: usize,
}

impl StateReader for MlaReader {
    fn write(&self, n: usize, out: &mut dyn Write) -> Result<()> {
        let mut buf = vec![0u8; self.row_bytes];
        for layer in &self.cache {
            for s in 0..n {
                layer.read_bytes(s * self.row_bytes, &mut buf);
                out.write_all(&buf)?;
            }
        }
        Ok(())
    }
}

impl StateReader for FlatReader {
    fn write(&self, n: usize, out: &mut dyn Write) -> Result<()> {
        let mut buf = vec![0u8; self.row_bytes];
        for l in 0..self.layers {
            for s in 0..n {
                self.keys[l].read_bytes(s * self.row_bytes, &mut buf);
                out.write_all(&buf)?;
                self.vals[l].read_bytes(s * self.row_bytes, &mut buf);
                out.write_all(&buf)?;
            }
        }
        Ok(())
    }
}

/// A saved state already assembled in memory (the streamed cache's host rows, for a background save).
struct MemReader {
    data: Vec<u8>,
    layers: usize,
    ctx: usize,
    row: usize,
}

impl StateReader for MemReader {
    fn write(&self, n: usize, out: &mut dyn Write) -> Result<()> {
        let per = self.ctx * self.row;
        for l in 0..self.layers {
            let kb = l * 2 * per;
            let vb = kb + per;
            for p in 0..n {
                out.write_all(&self.data[kb + p * self.row..kb + (p + 1) * self.row])?;
                out.write_all(&self.data[vb + p * self.row..vb + (p + 1) * self.row])?;
            }
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ backend

pub struct MetalBackend {
    weights: Arc<ModelWeights>,
    b: ModelBuffers,
    k: Mutex<MetalKernels>,
    opts: MetalOptions,
    name: String,
    pool: Option<Arc<KvPool>>,
    streaming_enabled: bool,
    paged_enabled: bool,
    state_format: Option<String>,
    decode_attn: bool,
    replay_flag: AtomicBool,
    replayable_vocab: Mutex<Option<usize>>,
}

impl MetalBackend {
    /// Builds the shared model for `weights` (`MetalBackend.java`'s constructor). Errors if the model is not a dense
    /// grouped-query attention decoder this module runs (MLA, MoE, per-layer head shapes and other families name WP X4).
    pub fn new(weights: Arc<ModelWeights>, mut opts: MetalOptions) -> Result<MetalBackend> {
        let dec: Decoder = weights.decoder()?.clone();
        check_supported(&dec)?;
        let c: &Core = &dec.core;
        if opts.ctx == 0 || opts.max_batch == 0 {
            return Err(Error::invalid("ctx and max_batch must be positive"));
        }
        let mut kv_dtype = opts.kv_dtype;
        let g0 = match &dec.attention() {
            Attention::Gqa(g) => Some(g.clone()),
            Attention::Mla(_) => None,
        };
        if kv_dtype == KvDtype::Q4 && (!dec.uniform_shape() || g0.as_ref().is_none_or(|g| !kv_q4::supports(g.head_dim))) {
            eprintln!("note: backend.kv-dtype=q4 needs grouped-query attention with one head shape whose size is a multiple of {Q4_GROUP} (not DeepSeek's latent cache or Gemma 4's per-layer heads), using q8");
            kv_dtype = KvDtype::Q8;
        }
        if kv_dtype == KvDtype::Q4 && special_attention(&dec, opts.ctx) {
            eprintln!("note: backend.kv-dtype=q4 is not implemented on the GPU for attention sinks, chunked attention or attention temperature (gpt-oss, Llama 4), using q8");
            kv_dtype = KvDtype::Q8;
        }
        opts.kv_dtype = kv_dtype;
        let q8_rot = kv_dtype == KvDtype::Q8
            && kv_dtype::q8_rotate()
            && dec.uniform_shape()
            && g0.as_ref().is_some_and(|g| kv_q4::supports(g.head_dim));
        let kv_half = kv_dtype == KvDtype::F16;
        if opts.kernel.q4_rotate != kv_q4::rotate_enabled() {
            opts.kernel.q4_rotate = kv_q4::rotate_enabled();
        }
        // open the device and kernels; the grouped attention instantiations (G = 2, 4, 8) are compiled only when
        // an option asks for them (Java MetalBackend.open's `#define JLLM_ATTN_GROUPS 1`)
        let grouped = dec
            .layers
            .iter()
            .any(|s| matches!(&s.attn, Attention::Gqa(g) if attn_group_for(opts.attn_group, g) > 1));
        let defines = if grouped { "#define JLLM_ATTN_GROUPS 1\n" } else { "" };
        let metal = Metal::create(&opts.open, defines, crate::shader::Shader::Kernels).map_err(merr)?;
        let mut k = MetalKernels::new(metal, c.norm_eps, opts.kernel.clone()).map_err(merr)?;
        if c.max_positions > 0 && opts.ctx > c.max_positions as usize {
            eprintln!(
                "warning: ctx {} exceeds the model's max_position_embeddings ({}); RoPE positions beyond that are extrapolated and quality degrades",
                opts.ctx, c.max_positions
            );
        }

        // max shape for scratch buffers
        let mut max_head_dim = 1i32;
        let mut max_heads = 1i32;
        let mut max_q_dim = 1i32;
        let mut max_kv_dim = 1i32;
        let mut max_att_dim = 1i32;
        for s in &dec.layers {
            match &s.attn {
                Attention::Gqa(g) => {
                    max_head_dim = max_head_dim.max(g.head_dim as i32);
                    max_heads = max_heads.max(g.heads as i32);
                    max_q_dim = max_q_dim.max(g.q_dim() as i32);
                    max_kv_dim = max_kv_dim.max(g.kv_dim() as i32);
                    max_att_dim = max_att_dim.max(g.out_dim() as i32).max(g.q_dim() as i32);
                }
                Attention::Mla(m) => {
                    max_heads = max_heads.max(m.heads as i32);
                    max_q_dim = max_q_dim.max((m.heads * m.qk_dim()) as i32);
                    max_att_dim = max_att_dim.max((m.heads * m.v_dim) as i32);
                    max_head_dim = max_head_dim.max((m.nope + m.rope) as i32);
                    max_kv_dim = max_kv_dim.max(m.latent_dim() as i32);
                }
            }
        }

        // tuner
        let cache_path = opts.tuner_cache.clone().unwrap_or_else(Tuner::default_cache_path);
        let tuner = Tuner::new(cache_path, opts.tuner);

        // rope tables
        let mut rope_tables = Vec::with_capacity(dec.rope_tables.len());
        for t in &dec.rope_tables {
            let rope = Rope::new(t, opts.ctx);
            let cos = k.upload(&rope.cos).map_err(merr)?;
            let sin = k.upload(&rope.sin).map_err(merr)?;
            rope_tables.push((t.clone(), cos, sin));
        }

        // attention choices per distinct shape
        let mut choices: HashMap<String, AttnChoice> = HashMap::new();
        let mut flash_decode = false;
        let mut decode_attn = false;
        let recent = if kv_dtype == KvDtype::Q4 { kv_dtype::q4_recent().min(opts.ctx as i32) } else { 0 };
        for s in &dec.layers {
            let Attention::Gqa(g) = &s.attn else { continue };
            let key = shape_key(g);
            if choices.contains_key(&key) {
                continue;
            }
            let group = if kv_dtype == KvDtype::Q4 { 1 } else { attn_group_for(opts.attn_group, g) };
            let hd = g.head_dim as i32;
            let vh = kv_suffix(kv_dtype);
            let kernel = if matches!(hd, 64 | 128 | 256 | 512) {
                format!("attention_g{group}_d{hd}{vh}")
            } else {
                format!("attention{vh}")
            };
            let dims = GqaDims { heads: g.heads as i32, kv_heads: g.kv_heads as i32, head_dim: hd };
            let d = tuner.decide(&mut k, dims, local_kv(kv_dtype), &kernel, group, recent).map_err(merr)?;
            let prefill_kernel = k.flash_prefill_kernel.clone();
            let decode = kv_dtype != KvDtype::Q4
                && decode_attention_fits(hd)
                && tuner.decode_attention(&mut k, dims, local_kv(kv_dtype), &kernel, group).map_err(merr)?;
            choices.insert(
                key,
                AttnChoice {
                    kernel: kernel.clone(),
                    group,
                    flash_prefill: d.flash_prefill,
                    flash_decode: d.flash_decode,
                    decode_attn: decode,
                    prefill_kernel,
                },
            );
            flash_decode |= d.flash_decode;
            decode_attn |= decode;
            eprintln!(
                "Metal kernels: head {hd}/{} ({kernel}), flash prefill {}, flash decode {}, decode attention {} ({})",
                g.kv_heads,
                if d.flash_prefill { format!("on [{}]", d.note) } else { "off".into() },
                if d.flash_decode { "on" } else { "off" },
                if decode { "on" } else { "off" },
                d.note
            );
        }

        // wrapped weights and activation buffers
        let embed_q = k.wrap(weights.embed.data()).map_err(merr)?;
        let lm_head_q = if weights.lm_head.data().as_slice().as_ptr() == weights.embed.data().as_slice().as_ptr()
            && weights.lm_head.rows() == weights.embed.rows()
            && weights.lm_head.cols() == weights.embed.cols()
        {
            embed_q
        } else {
            k.wrap(weights.lm_head.data()).map_err(merr)?
        };
        let final_norm = k.upload(&weights.final_norm).map_err(merr)?;
        let x = k.scratch((opts.max_batch * c.dim * 4) as u64).map_err(merr)?;
        let xb = k.scratch((opts.max_batch * c.dim * 4) as u64).map_err(merr)?;
        let q = k.scratch((opts.max_batch * max_q_dim as usize * 4) as u64).map_err(merr)?;
        let att = k.scratch((opts.max_batch * max_att_dim as usize * 4) as u64).map_err(merr)?;
        let hidden = k.scratch((opts.max_batch * dec.max_mlp_dim() * 4) as u64).map_err(merr)?;
        let scores = k
            .scratch((crate::constants::ATT_TILE.min(opts.max_batch as i32) as usize * max_heads as usize * opts.ctx * 4) as u64)
            .map_err(merr)?;
        let logits_all_rows = opts.max_batch;
        let logits_buf = k.scratch((weights.lm_head.rows() * 4) as u64).map_err(merr)?;
        let logits_all = k
            .scratch((logits_all_rows * weights.lm_head.rows() * 4) as u64)
            .map_err(merr)?;
        let row_k = k.scratch((opts.max_batch * max_kv_dim as usize * 4) as u64).map_err(merr)?;
        let row_v = k.scratch((opts.max_batch * max_kv_dim as usize * 4) as u64).map_err(merr)?;
        let flash_part = k
            .scratch((max_heads as usize * crate::constants::FLASH_MAX_SPLITS as usize * (max_head_dim as usize + 2) * 4) as u64)
            .map_err(merr)?;

        // staging rows
        let is_mla = matches!(dec.attention(), Attention::Mla(_));
        let paged_enabled = opts.pool.is_some() && dec.uniform_shape() && kv_dtype != KvDtype::Q4 && !is_mla;
        let streaming_enabled = opts
            .tier
            .as_ref()
            .is_some_and(|t| t.stream == KvStream::Force)
            && !paged_enabled
            && dec.uniform_shape()
            && kv_dtype != KvDtype::Q4
            && !is_mla;
        let any_v_norm = dec.layers.iter().any(|s| matches!(&s.attn, Attention::Gqa(g) if g.v_norm));
        let mla = match &dec.attention() {
            Attention::Mla(m) => Some(MlaMetal::new(&weights, m, opts.ctx, opts.max_batch, kv_dtype, &mut k)?),
            Attention::Gqa(_) => None,
        };
        let mut assign = None;
        let mut route_weight = None;
        let mut moe_hidden = None;
        let mut moe_order = None;
        let mut moe_tiles = None;
        let mut moe_out = None;
        if dec.any_moe() {
            let slots = opts.max_batch * dec.max_top_k();
            assign = Some(k.scratch((slots * 4) as u64).map_err(merr)?);
            route_weight = Some(k.scratch((slots * 4) as u64).map_err(merr)?);
            moe_hidden = Some(k.scratch((slots * dec.max_moe_dim() * 4) as u64).map_err(merr)?);
            moe_order = Some(k.scratch((slots * 4) as u64).map_err(merr)?);
            moe_tiles = Some(
                k.scratch(((1 + 3 * crate::kernels::moe_max_tiles(slots as i32, dec.max_experts() as i32)) * 4) as u64)
                    .map_err(merr)?,
            );
            moe_out = Some(k.scratch((slots * c.dim * 4) as u64).map_err(merr)?);
        }
        let split = opts.split.clone();
        let moe = build_moe_runtime(&weights, &dec, &split, &mut k, opts.max_batch, opts.tier.as_ref())?;
        let cold = moe.cold.clone();
        let stats_on = moe.stats_on;
        let k_stage = if kv_dtype != KvDtype::F32 || paged_enabled {
            Some(k.scratch((opts.max_batch * max_kv_dim as usize * 4) as u64).map_err(merr)?)
        } else {
            None
        };
        let v_stage = if matches!(kv_dtype, KvDtype::Q8 | KvDtype::Q4)
            || paged_enabled
            || (kv_half && any_v_norm)
        {
            Some(k.scratch((opts.max_batch * max_kv_dim as usize * 4) as u64).map_err(merr)?)
        } else {
            None
        };

        // per-layer plans
        let mut plans = Vec::with_capacity(dec.layers.len());
        let mut v_norm_ones: HashMap<usize, Buffer> = HashMap::new();
        for (l, spec) in dec.layers.iter().enumerate() {
            let lw = weights.decoder_layer(l);
            let attn_norm = k.upload(&lw.attn_norm).map_err(merr)?;
            let ffn_norm = k.upload(&lw.ffn_norm).map_err(merr)?;
            let post_attn_norm = match &lw.post_attn_norm {
                Some(v) => Some(k.upload(v).map_err(merr)?),
                None => None,
            };
            let post_mlp_norm = match &lw.post_mlp_norm {
                Some(v) => Some(k.upload(v).map_err(merr)?),
                None => None,
            };
            let attn = match &spec.attn {
                Attention::Mla(_) => AttnPlan::Mla { rope_table: spec.attn.rope_table() },
                Attention::Gqa(g) => {
                    let AttnWeights::Gqa(gw) = &lw.attn else { unreachable!() };
                    let choice = choices.get(&shape_key(g)).expect("attention choice").clone();
                    let eg = g.for_context(opts.ctx);
                    let special = eg.special();
                    let extra = if special {
                        Some(k.upload(&AttnExtra::words(eg.chunk, gw.sinks.as_deref(), eg.temp_floor, eg.temp_scale)).map_err(merr)?)
                    } else {
                        None
                    };
                    let (table, cos, sin) = &rope_tables[g.rope_table];
                    let partial = table.pairing == Pairing::Interleaved || table.rotary_dim != g.head_dim;
                    let full_rotation = table.rotary_dim == g.head_dim;
                    if !full_rotation && (g.qk_norm || g.l2_norm) {
                        return Err(Error::invalid("partial rotary embedding combined with q/k norm is not implemented"));
                    }
                    let bwq = k.wrap(gw.wq.data()).map_err(merr)?;
                    let bwk = k.wrap(gw.wk.data()).map_err(merr)?;
                    let bwv = match &gw.wv {
                        Some(wv) => Some(k.wrap(wv.data()).map_err(merr)?),
                        None => None,
                    };
                    let bq = match &gw.bq {
                        Some(v) => Some(k.upload(v).map_err(merr)?),
                        None => None,
                    };
                    let bk = match &gw.bk {
                        Some(v) => Some(k.upload(v).map_err(merr)?),
                        None => None,
                    };
                    let bv = match &gw.bv {
                        Some(v) => Some(k.upload(v).map_err(merr)?),
                        None => None,
                    };
                    let q_norm = match &gw.q_norm {
                        Some(v) => Some(k.upload(v).map_err(merr)?),
                        None => None,
                    };
                    let k_norm = match &gw.k_norm {
                        Some(v) => Some(k.upload(v).map_err(merr)?),
                        None => None,
                    };
                    if g.v_norm && !v_norm_ones.contains_key(&g.head_dim) {
                        let n = g.head_dim;
                        let ones = k.upload(&vec![1f32; n]).map_err(merr)?;
                        v_norm_ones.insert(n, ones);
                    }
                    AttnPlan::Gqa(GqaPlan {
                        g: g.clone(),
                        wq: gw.wq.clone(),
                        wk: gw.wk.clone(),
                        wv: gw.wv.clone(),
                        bwq,
                        bwk,
                        bwv,
                        bq,
                        bk,
                        bv,
                        q_norm,
                        k_norm,
                        cos: *cos,
                        sin: *sin,
                        partial,
                        full_rotation,
                        rotary_dim: table.rotary_dim as i32,
                        adjacent: table.pairing == Pairing::Interleaved,
                        special,
                        extra,
                        attn_kernel: choice.kernel,
                        attn_group: choice.group,
                        flash_prefill: choice.flash_prefill,
                        flash_decode: choice.flash_decode,
                        decode_attn: choice.decode_attn,
                        prefill_kernel: choice.prefill_kernel,
                    })
                }
            };
            let ffn = match (&spec.mlp, &lw.mlp) {
                (Mlp::Dense(d), MlpWeights::Dense(dw)) => FfnPlan::Dense(DensePlan {
                    b_gate_up: k.wrap(dw.gate_up.data()).map_err(merr)?,
                    b_down: k.wrap(dw.down.data()).map_err(merr)?,
                    gate_up: dw.gate_up.clone(),
                    down: dw.down.clone(),
                    ffn_norm,
                    post_mlp_norm,
                    gelu: d.act == MlpActivation::GeluTanh,
                }),
                (Mlp::Moe(ms), MlpWeights::Moe(mw)) => {
                    let e = ms.experts;
                    let row = cold.get(l).and_then(|r| r.as_ref()).cloned();
                    let n_cold = row.as_ref().map_or(0, |r| r.iter().filter(|&&b| b).count());
                    let all_cold = n_cold == e;
                    let normalized_cold = if n_cold > 0 { row } else { None };
                    let hot: Vec<usize> = (0..e)
                        .filter(|&i| !normalized_cold.as_ref().is_some_and(|r| r[i]))
                        .collect();
                    let map_vec: Vec<i32> = (0..e)
                        .map(|i| {
                            if normalized_cold.as_ref().is_some_and(|r| r[i]) {
                                -1
                            } else {
                                hot.iter().position(|&h| h == i).unwrap() as i32
                            }
                        })
                        .collect();
                    let gpu_experts = hot.len();
                    let (gate_up, down) = if normalized_cold.is_some() && !all_cold {
                        (
                            mw.exp_gate_up.gather_experts(&hot, 2 * ms.moe_dim)?,
                            mw.exp_down.gather_experts(&hot, c.dim)?,
                        )
                    } else {
                        (mw.exp_gate_up.clone(), mw.exp_down.clone())
                    };
                    let (b_gate_up, b_down) = if all_cold {
                        (None, None)
                    } else {
                        (Some(k.wrap(gate_up.data()).map_err(merr)?), Some(k.wrap(down.data()).map_err(merr)?))
                    };
                    let router = k.upload(&mw.router).map_err(merr)?;
                    let router_bias = match &mw.router_bias {
                        Some(v) => Some(k.upload(v).map_err(merr)?),
                        None => None,
                    };
                    let stats_layer = stats_on && cold.get(l).is_some_and(|r| r.is_some());
                    let map = if stats_layer {
                        let b = k.scratch((e * 4) as u64).map_err(merr)?;
                        b.write_i32(0, &map_vec);
                        Some(b)
                    } else {
                        None
                    };
                    let slots = opts.max_batch * ms.top_k;
                    let gassign = if stats_layer {
                        Some(k.scratch((slots * 4) as u64).map_err(merr)?)
                    } else {
                        None
                    };
                    let counts = if stats_layer {
                        Some(k.metal.new_buffer((e * 4) as u64).map_err(merr)?)
                    } else {
                        None
                    };
                    let math = if ms.spec.special() {
                        let mut gub = None;
                        let mut dnb = None;
                        if ms.spec.bias && !all_cold {
                            let gv = mw.gate_up_bias.as_ref().expect("gate_up_bias");
                            let dv = mw.down_bias.as_ref().expect("down_bias");
                            let (gv, dv) = if let Some(cr) = &normalized_cold {
                                (
                                    hot_rows(gv, 2 * ms.moe_dim, cr),
                                    hot_rows(dv, c.dim, cr),
                                )
                            } else {
                                (gv.clone(), dv.clone())
                            };
                            gub = Some(k.upload(&gv).map_err(merr)?);
                            dnb = Some(k.upload(&dv).map_err(merr)?);
                        }
                        MoeMath::of(ms.spec.clamped(), ms.spec.bias, ms.spec.weight_input, ms.spec.clamp_limit, ms.spec.alpha, gub, dnb)
                    } else {
                        MoeMath::NONE
                    };
                    let (shared_gate_up, shared_down) = match &mw.shared {
                        Some(sh) => (
                            Some(k.wrap(sh.gate_up.data()).map_err(merr)?),
                            Some(k.wrap(sh.down.data()).map_err(merr)?),
                        ),
                        None => (None, None),
                    };
                    FfnPlan::Moe(MoePlan {
                        spec: ms.clone(),
                        weights: mw.clone(),
                        ffn_norm,
                        router,
                        router_bias,
                        map,
                        gassign,
                        counts,
                        gate_up,
                        down,
                        b_gate_up,
                        b_down,
                        gpu_experts,
                        cold: normalized_cold,
                        all_cold,
                        math,
                        shared_gate_up,
                        shared_down,
                    })
                }
                _ => return Err(Error::invalid("MLP weights do not match config")),
            };
            let wo_buf = k.wrap(lw.wo.data()).map_err(merr)?;
            let wo_bias = match &lw.bo {
                Some(v) => Some(k.upload(v).map_err(merr)?),
                None => None,
            };
            plans.push(LayerPlan {
                attn_norm,
                post_attn_norm,
                wo: lw.wo.clone(),
                wo_buf,
                wo_bias,
                attention: attn,
                ffn,
                layer_scalar: lw.layer_scalar,
            });
        }

        // decode threadgroup size for the single-token matmul
        if k.mv_rows <= 1 {
            let l0 = weights.decoder_layer(0);
            let buf = plans[0].wo_buf;
            let ideal = tuner.decode_threads(&mut k, &l0.wo, &buf).map_err(merr)?;
            k.decode_threads = ideal;
        }
        tuner.prefill_matmuls(&mut k, &weights).map_err(merr)?;

        // windows and replay setup
        let mut win_set = BTreeSet::new();
        for s in &dec.layers {
            if let Attention::Gqa(g) = &s.attn {
                win_set.insert(g.window);
            }
        }
        let windows: Vec<i32> = win_set.into_iter().collect();
        let replay = k.cfg.replay && k.metal.can_run() && windows.len() <= 8;

        let state_format = if let Some(mla) = &mla {
            if kv_dtype != KvDtype::Q8 { Some(format!("mla {}", mla.format())) } else { None }
        } else if !dec.uniform_shape() {
            None
        } else {
            let g0 = g0.as_ref().expect("grouped-query attention");
            let mut s = format!("kv {}", kv_dtype);
            if q8_rot {
                s.push_str(" rot");
            }
            if kv_dtype == KvDtype::Q4 && recent > 0 {
                s.push_str(&format!(" recent={recent}"));
            }
            s.push_str(&format!(" layers={} kvDim={} headDim={}", c.layers, g0.kv_dim(), g0.head_dim));
            Some(s)
        };
        let name = format!("metal ({})", k.metal.device_name());
        let q4_cap = if kv_dtype == KvDtype::Q4 && recent > 0 {
            opts.ctx.min((recent as usize + opts.max_batch).max(1)) as i32
        } else {
            0
        };
        let b = ModelBuffers {
            dim: c.dim as i32,
            layers: c.layers,
            ctx: opts.ctx,
            max_batch: opts.max_batch,
            kv_dtype,
            q8_rot,
            kv_half,
            embed: weights.embed.clone(),
            lm_head: weights.lm_head.clone(),
            embed_q,
            lm_head_q,
            final_norm,
            embed_scale: c.embed_scale,
            final_softcap: c.final_softcap,
            plans,
            x,
            xb,
            q,
            att,
            hidden,
            scores,
            logits_buf,
            logits_all,
            row_k,
            row_v,
            flash_part,
            k_stage,
            v_stage,
            v_norm_ones,
            q4_recent: recent,
            q4_cap,
            windows,
            flash_decode,
            decode_attn,
            rope_tables,
            mla,
            moe,
            assign,
            route_weight,
            moe_hidden,
            moe_order,
            moe_tiles,
            moe_out,
        };
        let pool = opts.pool.clone();
        Ok(MetalBackend {
            weights,
            b,
            k: Mutex::new(k),
            opts,
            name,
            pool,
            streaming_enabled,
            paged_enabled,
            state_format,
            decode_attn,
            replay_flag: AtomicBool::new(replay),
            replayable_vocab: Mutex::new(None),
        })
    }

    pub fn weights(&self) -> &Arc<ModelWeights> {
        &self.weights
    }

    /// The options the model was built with.
    pub fn options(&self) -> &MetalOptions {
        &self.opts
    }

    /// Decode replay on/off (only where it can work).
    pub fn replay(&self, on: bool) {
        let mut k = self.k.lock().unwrap_or_else(|e| e.into_inner());
        k.invalidate_programs();
        let eligible = on && k.metal.can_run() && self.b.windows.len() <= 8;
        drop(k);
        // interior mutable flag; replay is read in run; use atomic via pointer? keep simple through Mutex? We stored bool.
        // The field is only changed by tests; replace via unsafe? Instead make replay an AtomicBool.
        self.set_replay(eligible);
    }

    fn set_replay(&self, on: bool) {
        // `replay` is used through `replaying`/run; interior mutability is needed for `&self` API. We use an atomic
        // mirroring the Java field.
        self.replay_flag.store(on, Ordering::Relaxed);
    }

    fn replay_flag_get(&self) -> bool {
        self.replay_flag.load(Ordering::Relaxed)
    }

    /// Forces flash decoding thresholds (tests): like Java `flashDecodeThresholds`.
    pub fn flash_decode_thresholds(&self, min_len: i32, chunk: i32) {
        let mut k = self.k.lock().unwrap_or_else(|e| e.into_inner());
        if self.decode_attn {
            k.dec_chunk = chunk;
            k.invalidate_programs();
            return;
        }
        k.flash_min_len = min_len;
        k.flash_chunk = chunk;
        k.invalidate_programs();
    }

    pub fn concurrent(&self, on: bool) {
        let mode = if on {
            crate::kernels::concurrent_mode("true").unwrap_or(0)
        } else {
            0
        };
        let mut k = self.k.lock().unwrap_or_else(|e| e.into_inner());
        let _ = k.concurrent(mode);
    }

    pub fn barriers(&self) -> i64 {
        self.k.lock().unwrap_or_else(|e| e.into_inner()).metal.barriers()
    }

    pub fn downcalls(&self) -> u64 {
        self.k.lock().unwrap_or_else(|e| e.into_inner()).metal.downcalls()
    }

    pub fn dispatches(&self) -> u64 {
        self.k.lock().unwrap_or_else(|e| e.into_inner()).metal.dispatches()
    }

    pub fn replayed_steps(&self) -> u64 {
        self.k.lock().unwrap_or_else(|e| e.into_inner()).replayed_steps()
    }

    pub fn recorded_steps(&self) -> u64 {
        self.k.lock().unwrap_or_else(|e| e.into_inner()).recorded_steps()
    }

    pub fn replaying(&self) -> bool {
        self.replay_flag_get() && self.is_replayable()
    }

    fn is_replayable(&self) -> bool {
        // flat caches only; paged / streamed steps change the block table or windows between layers; a CPU expert waits
        self.pool.is_none() && !self.streaming_enabled && self.b.moe.cpu_layers == 0
    }

    fn step_key(&self, k: &MetalKernels, slot_id: u64, pipelined: bool, pos: i32) -> u64 {
        let mut key = (pipelined as u64) | ((self.b.decode_attn as u64) << 1);
        if self.b.decode_attn {
            for (i, &w) in self.b.windows.iter().enumerate() {
                key |= (k.dec_splits(pos, w) as u64) << (3 + 7 * i);
            }
        } else if self.b.flash_decode && pos + 1 >= k.flash_min_len {
            key |= 4;
            for (i, &w) in self.b.windows.iter().enumerate() {
                key |= (k.flash_splits(pos, w) as u64) << (3 + 7 * i);
            }
        }
        // the recorded programs bind the slot's cache buffers: two slots never share a key
        key ^ (slot_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (slot_id << 29))
    }

    fn new_slot_impl(&self) -> Result<MetalSlot> {
        let mut k = self.k.lock().unwrap_or_else(|e| e.into_inner());
        let g0 = match dec_attention(&self.weights)? {
            Attention::Gqa(g) => Some(g.clone()),
            Attention::Mla(_) => None,
        };
        let kv_dtype = self.b.kv_dtype;
        if let Some(mla) = &self.b.mla {
            let mla_cache = mla.new_slot_caches(self.b.ctx, &mut k)?;
            let row_bytes = mla.row_bytes();
            return Ok(MetalSlot {
                kv: SlotKv::Flat { keys: Vec::new(), vals: Vec::new(), rings: None },
                mla_cache,
                rope_custom_from: usize::MAX,
                state_row_bytes: row_bytes,
                id: NEXT_SLOT.fetch_add(1, Ordering::Relaxed),
            });
        }
        let g0 = g0.expect("grouped-query attention");
        let row_bytes = row_bytes(kv_dtype, g0.kv_dim(), g0.kv_heads);
        if self.paged_enabled {
            let pool = self.pool.as_ref().expect("paged model has a pool");
            let mut seq = pool.new_sequence(self.b.ctx);
            let blocks = self.b.ctx.div_ceil(pool.block_tokens());
            let page_tbl = k.scratch(4 * blocks.max(1) as u64).map_err(merr)?;
            {
                let tbl = page_tbl;
                seq.set_sink(Some(Box::new(move |i, b| {
                    tbl.write_i32(i, &[b as i32]);
                })));
            }
            let page_shift = pool.block_tokens().trailing_zeros() as i32;
            // initialise the table entries already there through the sink (set_sink replays them)
            return Ok(MetalSlot {
                kv: SlotKv::Paged { seq, page_tbl, page_shift },
                mla_cache: Vec::new(),
                rope_custom_from: usize::MAX,
                state_row_bytes: row_bytes,
                id: NEXT_SLOT.fetch_add(1, Ordering::Relaxed),
            });
        }
        if self.streaming_enabled {
            let tier = self.opts.tier.as_ref().expect("streaming needs a tier config");
            let row_bytes = row_bytes as u64;
            let bytes = self.b.ctx as u64 * row_bytes;
            let wk = [k.scratch(bytes).map_err(merr)?, k.scratch(bytes).map_err(merr)?];
            let wv = [k.scratch(bytes).map_err(merr)?, k.scratch(bytes).map_err(merr)?];
            let dir = tier.dir.as_ref().map(|d| d.join("stream"));
            let streamed = StreamedKv::new(self.b.layers, self.b.ctx, row_bytes as usize, wk, wv, tier.host_bytes, dir)
                .map_err(Error::from)?;
            return Ok(MetalSlot {
                kv: SlotKv::Streamed { streamed, win_k: wk, win_v: wv },
                mla_cache: Vec::new(),
                rope_custom_from: usize::MAX,
                state_row_bytes: row_bytes as usize,
                id: NEXT_SLOT.fetch_add(1, Ordering::Relaxed),
            });
        }
        let mut keys = Vec::with_capacity(self.b.layers);
        let mut vals = Vec::with_capacity(self.b.layers);
        for _ in 0..self.b.layers {
            let bytes = self.b.ctx as u64 * row_bytes as u64;
            let kb = k.scratch(bytes).map_err(merr)?;
            let vb = k.scratch(bytes).map_err(merr)?;
            k.row_indexed(&kb, row_bytes as u64);
            k.row_indexed(&vb, row_bytes as u64);
            keys.push(kb);
            vals.push(vb);
        }
        let rings = if kv_dtype == KvDtype::Q4 && self.b.q4_recent > 0 {
            let cap = self.b.q4_cap;
            let mut rs = Vec::with_capacity(self.b.layers);
            for _ in 0..self.b.layers {
                let kv_dim = g0.kv_dim() as i32;
                let tags = k.scratch(cap as u64 * 4).map_err(merr)?;
                tags.write_i32(0, &vec![-1; cap as usize]);
                let rk = k.scratch(cap as u64 * kv_dim as u64 * 2).map_err(merr)?;
                let rv = k.scratch(cap as u64 * kv_dim as u64 * 2).map_err(merr)?;
                rs.push(Q4Ring { k: rk, v: rv, tags, recent: self.b.q4_recent, cap });
            }
            Some(rs)
        } else {
            None
        };
        Ok(MetalSlot { kv: SlotKv::Flat { keys, vals, rings }, mla_cache: Vec::new(), rope_custom_from: usize::MAX, state_row_bytes: row_bytes, id: NEXT_SLOT.fetch_add(1, Ordering::Relaxed) })
    }


    /// Java `newKvPool`: a pool of Metal KV blocks shared by the slots of `weights`; `None` when the cache cannot be paged.
    pub fn new_kv_pool(
        w: &ModelWeights,
        ctx: usize,
        slots: usize,
        kv_dtype: KvDtype,
        block_tokens: usize,
        pool_tokens: u64,
        opts: &OpenOptions,
        tier: Option<&KvTierConfig>,
    ) -> Result<Option<Arc<KvPool>>> {
        let dec = w.decoder()?;
        let g = match dec.attention() {
            Attention::Gqa(g) if dec.uniform_shape() => g,
            _ => return Ok(None),
        };
        if kv_dtype == KvDtype::Q4 || block_tokens < 16 || !block_tokens.is_power_of_two() {
            return Ok(None);
        }
        let per_seq = ctx.div_ceil(block_tokens) as u64 + 2;
        let blocks = if pool_tokens > 0 {
            pool_tokens.div_ceil(block_tokens as u64)
        } else {
            slots.max(1) as u64 * per_seq
        };
        if blocks > (i32::MAX as u64 - 16) {
            return Err(Error::invalid(format!("backend.kv-pool-tokens {pool_tokens} needs more than 2^31 blocks")));
        }
        let summaries = KvSparse::get().enabled;
        let st = MetalKvStorage::new(opts, kv_dtype, dec.core.layers, g.kv_heads, g.head_dim, block_tokens, blocks as usize, summaries)
            .map_err(merr)?;
        let format = format!(
            "paged {}{} layers={} kvDim={} headDim={} block={}",
            kv_dtype,
            if kv_dtype == KvDtype::Q8 && kv_dtype::q8_rotate() && kv_q4::supports(g.head_dim) { " rot" } else { "" },
            dec.core.layers,
            g.kv_dim(),
            g.head_dim,
            block_tokens
        );
        let pool = KvPool::new(st.clone() as Arc<dyn KvStorage>, blocks as usize, format).map_err(kverr)?;
        if let Some(tier) = tier
            && tier.hot_bytes > 0
        {
            let cap = (tier.hot_bytes / st.resident_bytes().max(1)).max(1).min(blocks) as usize;
            pool.set_hot_cap(cap);
            pool.set_prefetch(tier.prefetch);
        }
        // the weights identity token: the ModelWeights pointer
        st.register(w as *const ModelWeights as usize, &pool);
        Ok(Some(pool))
    }

    /// KV bytes of one position (every layer, keys and values); 0 without grouped-query attention or for q4.
    pub fn kv_bytes_per_position(w: &ModelWeights, kv_dtype: KvDtype) -> u64 {
        let Ok(dec) = w.decoder() else { return 0 };
        if !dec.uniform_shape() || kv_dtype == KvDtype::Q4 {
            return 0;
        }
        let Attention::Gqa(g) = dec.attention() else { return 0 };
        dec.core.layers as u64 * 2 * kv_dtype.row_bytes(g.kv_dim(), g.kv_heads) as u64
    }

    /// Whether slots should stream their KV (`KvTierConfig::stream`).
    pub fn streams_kv(w: &ModelWeights, ctx: usize, kv_dtype: KvDtype, block_tokens: usize, tier: &KvTierConfig) -> bool {
        let per_pos = Self::kv_bytes_per_position(w, kv_dtype);
        if per_pos == 0 || tier.stream == KvStream::Off {
            return false;
        }
        if tier.stream == KvStream::Force {
            return true;
        }
        let slot_need = (ctx.div_ceil(block_tokens) as u64 + 2) * block_tokens as u64 * per_pos;
        tier.hot_bytes > 0 && tier.hot_bytes < slot_need
    }

    // ------------------------------------------------------------------ passes

    fn run_segment(&self, slot: &mut MetalSlot, tokens: &[u32], pos: usize, out: SegmentLogits<'_>, _bidirectional: bool) -> Result<()> {
        let b = &self.b;
        let n = tokens.len();
        if n == 0 || n > b.max_batch || pos + n > b.ctx {
            return Err(Error::invalid(format!("bad forward(n={n}, pos={pos})")));
        }
        if let SegmentLogits::Rows { out, stride } = &out
            && out.len() < n * stride
        {
            return Err(Error::invalid(format!(
                "logits of {n} rows with stride {stride} need {} values, got {}",
                n * stride,
                out.len()
            )));
        }
        for &tok in tokens {
            if tok as usize >= self.weights.embed.rows() {
                return Err(Error::invalid(format!("token {tok} is outside the vocabulary of {}", self.weights.embed.rows())));
            }
        }
        let mut k = self.k.lock().unwrap_or_else(|e| e.into_inner());
        slot.begin_write(pos, n)?;
        let steps = self.b.moe.steps.fetch_add(1, Ordering::Relaxed);
        self.b.moe.count_step.store(self.b.moe.stats_on && steps.is_multiple_of(COUNT_EVERY), Ordering::Relaxed);
        // embeddings are gathered on the CPU and copied into the shared x buffer
        let dim = b.dim as usize;
        let mut row = vec![0f32; dim];
        for (t, &tok) in tokens.iter().enumerate() {
            b.embed.dequantize_row(tok as usize, &mut row);
            if b.embed_scale != 1.0 {
                for v in &mut row {
                    *v *= b.embed_scale;
                }
            }
            b.x.write_f32(t * dim, &row);
        }
        let decode_replay = n == 1
            && matches!(out, SegmentLogits::Last(_))
            && self.is_replayable()
            && self.replay_flag_get();
        k.begin().map_err(merr)?;
        let mut committed = false;
        let result = (|| -> Result<()> {
            if decode_replay {
                let key = self.step_key(&k, slot.id, false, pos as i32);
                let pos_i = pos as i32;
                let mut body = |kk: &mut MetalKernels| -> crate::device::Result<()> {
                    encode_layers(kk, b, slot, n, pos, false)?;
                    kk.rmsnorm(&b.x, 0, &b.final_norm, &b.xb, 1, b.dim)?;
                    kk.matmul(&b.lm_head, &b.lm_head_q, &b.xb, 0, &b.logits_buf, 0, 1, false, None, b.final_softcap, None)?;
                    Ok(())
                };
                k.step(key, pos_i, 0, 0, &mut body).map_err(merr)?;
            } else if slot.is_streamed() {
                streamed_layers(&mut k, b, slot, n, pos).map_err(merr)?;
            } else {
                encode_layers(&mut k, b, slot, n, pos, true).map_err(merr)?;
            }
            match &out {
                SegmentLogits::None => {}
                SegmentLogits::Rows { .. } if !decode_replay => {
                    k.rmsnorm(&b.x, 0, &b.final_norm, &b.xb, n as i32, b.dim).map_err(merr)?;
                    k.matmul(&b.lm_head, &b.lm_head_q, &b.xb, 0, &b.logits_all, 0, n as i32, false, None, b.final_softcap, None)
                        .map_err(merr)?;
                }
                SegmentLogits::Last(_) if !decode_replay => {
                    k.rmsnorm(&b.x, ((n - 1) * dim * 4) as u64, &b.final_norm, &b.xb, 1, b.dim).map_err(merr)?;
                    k.matmul(&b.lm_head, &b.lm_head_q, &b.xb, 0, &b.logits_buf, 0, 1, false, None, b.final_softcap, None)
                        .map_err(merr)?;
                }
                _ => {}
            }
            k.commit_and_wait().map_err(merr)?;
            committed = true;
            Ok(())
        })();
        if !committed {
            k.abort();
        }
        result?;
        // copy logits out
        match out {
            SegmentLogits::None => {}
            SegmentLogits::Last(logits) => {
                let rows = b.lm_head.rows().min(logits.len());
                let got = b.logits_buf.read_f32(0, rows);
                logits[..rows].copy_from_slice(&got);
            }
            SegmentLogits::Rows { out, stride } => {
                let head_rows = b.lm_head.rows();
                let rows = head_rows.min(stride);
                let all = b.logits_all.read_f32(0, n * head_rows);
                for t in 0..n {
                    out[t * stride..t * stride + rows].copy_from_slice(&all[t * head_rows..t * head_rows + rows]);
                }
            }
        }
        Ok(())
    }

    fn forward_embeds_impl(
        &self,
        slot: &mut MetalSlot,
        embeds: &[f32],
        n: usize,
        pos: usize,
        logits: Option<&mut [f32]>,
        bidirectional: bool,
    ) -> Result<()> {
        let b = &self.b;
        if n == 0 || n > b.max_batch || pos + n > b.ctx {
            return Err(Error::invalid(format!("bad forward(n={n}, pos={pos})")));
        }
        let dim = b.dim as usize;
        if embeds.len() < n * dim {
            return Err(Error::invalid(format!("embeds hold {} values, need {}", embeds.len(), n * dim)));
        }
        let mut k = self.k.lock().unwrap_or_else(|e| e.into_inner());
        slot.begin_write(pos, n)?;
        b.x.write_f32(0, &embeds[..n * dim]);
        k.begin().map_err(merr)?;
        let mut committed = false;
        let result = (|| -> Result<()> {
            encode_layers_bi(&mut k, b, slot, n, pos, true, bidirectional).map_err(merr)?;
            if let Some(l) = logits {
                k.rmsnorm(&b.x, ((n - 1) * dim * 4) as u64, &b.final_norm, &b.xb, 1, b.dim).map_err(merr)?;
                k.matmul(&b.lm_head, &b.lm_head_q, &b.xb, 0, &b.logits_buf, 0, 1, false, None, b.final_softcap, None)
                    .map_err(merr)?;
                k.commit_and_wait().map_err(merr)?;
                committed = true;
                let rows = b.lm_head.rows().min(l.len());
                let got = b.logits_buf.read_f32(0, rows);
                l[..rows].copy_from_slice(&got);
            } else {
                k.commit_and_wait().map_err(merr)?;
                committed = true;
            }
            Ok(())
        })();
        if !committed {
            k.abort();
        }
        result
    }

    fn state_row_bytes(&self) -> usize {
        if let Some(mla) = &self.b.mla {
            return mla.row_bytes();
        }
        let Ok(dec) = self.weights.decoder() else { return 0 };
        let Attention::Gqa(g) = dec.attention() else { return 0 };
        row_bytes(self.b.kv_dtype, g.kv_dim(), g.kv_heads)
    }

    fn save_rows_into(&self, slot: &MetalSlot, n: usize, out: &mut dyn Write, snap: Option<&PagedSequence>) -> Result<()> {
        if self.state_format.is_none() {
            return Err(unsup("MetalBackend cannot save its cache"));
        }
        if n > self.b.ctx {
            return Err(Error::invalid(format!("cannot save {n} positions of a cache of {}", self.b.ctx)));
        }
        let row = self.state_row_bytes();
        let mut buf = vec![0u8; row];
        if self.b.mla.is_some() {
            for l in 0..self.b.layers {
                for s in 0..n {
                    slot.mla_cache[l].read_bytes(s * row, &mut buf);
                    out.write_all(&buf)?;
                }
            }
            return Ok(());
        }
        match &slot.kv {
            SlotKv::Flat { keys, vals, rings } => {
                for l in 0..self.b.layers {
                    for s in 0..n {
                        keys[l].read_bytes(s * row, &mut buf);
                        out.write_all(&buf)?;
                        vals[l].read_bytes(s * row, &mut buf);
                        out.write_all(&buf)?;
                    }
                }
                if let Some(rings) = rings {
                    self.save_recent(rings, n, out)?;
                }
            }
            SlotKv::Paged { seq, .. } => {
                let st = seq.pool().storage();
                let st = st.as_any().and_then(|a| a.downcast_ref::<MetalKvStorage>()).expect("Metal storage");
                let seq_ref: &PagedSequence = snap.unwrap_or(seq);
                let shift = seq.block_tokens().trailing_zeros() as usize;
                for l in 0..self.b.layers {
                    for s in 0..n {
                        let phys = if snap.is_some() {
                            ((seq_ref.block(s >> shift) as usize) << shift) | (s & (seq.block_tokens() - 1))
                        } else {
                            slot.row_of(s)
                        };
                        let off = phys * row;
                        st.keys[l].read_bytes(off, &mut buf);
                        out.write_all(&buf)?;
                        st.vals[l].read_bytes(off, &mut buf);
                        out.write_all(&buf)?;
                    }
                }
            }
            SlotKv::Streamed { streamed, .. } => {
                for l in 0..self.b.layers {
                    let ks = &streamed.keys(l)[..n * row];
                    let vs = &streamed.values(l)[..n * row];
                    for s in 0..n {
                        out.write_all(&ks[s * row..(s + 1) * row])?;
                        out.write_all(&vs[s * row..(s + 1) * row])?;
                    }
                }
            }
        }
        Ok(())
    }

    fn load_rows_into(&self, slot: &mut MetalSlot, n: usize, stored: usize, input: &mut dyn Read) -> Result<()> {
        if self.state_format.is_none() {
            return Err(unsup("MetalBackend cannot load a saved cache"));
        }
        if n > self.b.ctx {
            return Err(Error::Io(std::io::Error::other(format!(
                "the saved cache holds {n} positions, the context is {}",
                self.b.ctx
            ))));
        }
        if n > stored {
            return Err(Error::invalid(format!("{n} positions requested, {stored} saved")));
        }
        slot.begin_write(0, n)?;
        let row = self.state_row_bytes();
        let mut buf = vec![0u8; row];
        if self.b.mla.is_some() {
            for l in 0..self.b.layers {
                for s in 0..n {
                    read_exact(input, &mut buf)?;
                    slot.mla_cache[l].write_bytes(s * row, &buf);
                }
            }
            return Ok(());
        }
        match &mut slot.kv {
            SlotKv::Flat { keys, vals, rings } => {
                for l in 0..self.b.layers {
                    for s in 0..n {
                        read_exact(input, &mut buf)?;
                        keys[l].write_bytes(s * row, &buf);
                        read_exact(input, &mut buf)?;
                        vals[l].write_bytes(s * row, &buf);
                    }
                    skip_state(input, ((stored - n) * 2 * row) as u64)?;
                }
                if let Some(rings) = rings {
                    self.load_recent(rings, n, stored, input)?;
                }
            }
            SlotKv::Paged { seq, .. } => {
                let st = seq.pool().storage();
                let st = st.as_any().and_then(|a| a.downcast_ref::<MetalKvStorage>()).expect("Metal storage");
                let shift = seq.block_tokens().trailing_zeros() as usize;
                for l in 0..self.b.layers {
                    for s in 0..n {
                        let phys = ((seq.block(s >> shift) as usize) << shift) | (s & (seq.block_tokens() - 1));
                        read_exact(input, &mut buf)?;
                        st.keys[l].write_bytes(phys * row, &buf);
                        read_exact(input, &mut buf)?;
                        st.vals[l].write_bytes(phys * row, &buf);
                    }
                    skip_state(input, ((stored - n) * 2 * row) as u64)?;
                }
            }
            SlotKv::Streamed { streamed, .. } => {
                for l in 0..self.b.layers {
                    for p in 0..n {
                        read_exact(input, &mut streamed.keys_mut(l)[p * row..(p + 1) * row])?;
                        read_exact(input, &mut streamed.values_mut(l)[p * row..(p + 1) * row])?;
                    }
                    skip_state(input, ((stored - n) * 2 * row) as u64)?;
                }
            }
        }
        Ok(())
    }

    fn save_recent(&self, rings: &[Q4Ring], n: usize, out: &mut dyn Write) -> Result<()> {
        let kv_dim = match dec_attention(&self.weights)? {
            Attention::Gqa(g) => g.kv_dim(),
            _ => return Ok(()),
        };
        for r in rings {
            let first = n.saturating_sub(r.recent as usize);
            let rec = (n - first) * (4 + 4 * kv_dim);
            let mut buf = vec![0u8; rec.max(if n == first { 0 } else { 1 })];
            for s in first..n {
                let slot = s % r.cap as usize;
                let tag = r.tags.read_i32(slot, 1)[0];
                let held = tag == s as i32;
                let o = (s - first) * (4 + 4 * kv_dim);
                buf[o..o + 4].copy_from_slice(&(held as i32).to_le_bytes());
                if held {
                    let mut row = vec![0u8; kv_dim * 2];
                    r.k.read_bytes(slot * kv_dim * 2, &mut row);
                    buf[o + 4..o + 4 + kv_dim * 2].copy_from_slice(&row);
                    r.v.read_bytes(slot * kv_dim * 2, &mut row);
                    buf[o + 4 + kv_dim * 2..o + 4 + 4 * kv_dim].copy_from_slice(&row);
                }
            }
            out.write_all(&buf)?;
        }
        Ok(())
    }

    fn load_recent(&self, rings: &[Q4Ring], n: usize, stored: usize, input: &mut dyn Read) -> Result<()> {
        let kv_dim = match dec_attention(&self.weights)? {
            Attention::Gqa(g) => g.kv_dim(),
            _ => return Ok(()),
        };
        for r in rings {
            let first = stored.saturating_sub(r.recent as usize);
            let count = stored - first;
            let len = count * (4 + 4 * kv_dim);
            let mut buf = vec![0u8; len];
            read_exact(input, &mut buf)?;
            r.tags.write_i32(0, &vec![-1; r.cap as usize]);
            for s in first..stored.min(n) {
                let o = (s - first) * (4 + 4 * kv_dim);
                let held = i32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) != 0;
                if held {
                    let slot = s % r.cap as usize;
                    r.k.write_bytes(slot * kv_dim * 2, &buf[o + 4..o + 4 + kv_dim * 2]);
                    r.v.write_bytes(slot * kv_dim * 2, &buf[o + 4 + kv_dim * 2..o + 4 + 4 * kv_dim]);
                    r.tags.write_i32(slot, &[s as i32]);
                }
            }
        }
        Ok(())
    }
}

fn read_exact(input: &mut dyn Read, buf: &mut [u8]) -> Result<()> {
    input.read_exact(buf).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::Io(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "the saved cache file is truncated"))
        } else {
            Error::Io(e)
        }
    })
}

fn dec_attention(w: &ModelWeights) -> Result<&Attention> {
    Ok(w.decoder()?.attention())
}

fn special_attention(d: &Decoder, ctx: usize) -> bool {
    d.layers.iter().any(|s| matches!(&s.attn, Attention::Gqa(g) if g.for_context(ctx).special()))
}

fn check_supported(dec: &Decoder) -> Result<()> {
    if !dec.uniform_shape() {
        return Err(unsup("MetalBackend: per-layer head shapes (Gemma 4) are not ported yet — WP X3/X4"));
    }
    Ok(())
}

// ------------------------------------------------------------------ the pass (free functions over the split fields)

fn v_norm_gains(k: &mut MetalKernels, b: &ModelBuffers, head_dim: usize) -> crate::device::Result<Buffer> {
    if let Some(buf) = b.v_norm_ones.get(&head_dim) {
        return Ok(*buf);
    }
    k.upload(&vec![1f32; head_dim])
}

fn encode_layers(
    k: &mut MetalKernels,
    b: &ModelBuffers,
    slot: &mut MetalSlot,
    n: usize,
    pos: usize,
    split: bool,
) -> crate::device::Result<()> {
    encode_layers_bi(k, b, slot, n, pos, split, false)
}

fn encode_layers_bi(
    k: &mut MetalKernels,
    b: &ModelBuffers,
    slot: &mut MetalSlot,
    n: usize,
    pos: usize,
    split: bool,
    bidirectional: bool,
) -> crate::device::Result<()> {
    let fuse_norm = n == 1 && k.fused_norm_fits(b.dim);
    for l in 0..b.layers {
        encode_layer(k, b, slot, l, n, pos, fuse_norm, bidirectional)?;
        if split && k.cfg.commit_layers > 0 && (l + 1) % k.cfg.commit_layers as usize == 0 && l + 1 < b.layers {
            k.commit()?;
        }
    }
    Ok(())
}

fn encode_layer(
    k: &mut MetalKernels,
    b: &ModelBuffers,
    slot: &mut MetalSlot,
    l: usize,
    n: usize,
    pos: usize,
    fuse_norm: bool,
    bidirectional: bool,
) -> crate::device::Result<()> {
    let plan = b.plans[l].clone();
    let dim = b.dim;
    let (page_tbl, page_shift) = slot.page_of();
    k.page(page_tbl, page_shift);
    match &plan.attention {
        AttnPlan::Gqa(gp) => gqa_run(k, b, slot, &plan, gp, l, n, pos, fuse_norm, bidirectional)?,
        AttnPlan::Mla { rope_table } => {
            let mla = b.mla.as_ref().expect("MLA model");
            let shared = MlaShared { q: b.q, att: b.att, scores: b.scores, xb: b.xb };
            let (_, cos, sin) = &b.rope_tables[*rope_table];
            let cache = &slot.mla_cache;
            if fuse_norm && n == 1 {
                mla.run(k, l, n, pos, cache, &shared, b.x, Some(&plan.attn_norm), cos, sin).map_err(|e| crate::device::MetalError::Usage(e.to_string()))?;
            } else {
                k.rmsnorm(&b.x, 0, &plan.attn_norm, &b.xb, n as i32, dim)?;
                mla.run(k, l, n, pos, cache, &shared, b.xb, None, cos, sin).map_err(|e| crate::device::MetalError::Usage(e.to_string()))?;
            }
        }
    }
    if let Some(post) = plan.post_attn_norm {
        k.matmul(&plan.wo, &plan.wo_buf, &b.att, 0, &b.xb, 0, n as i32, false, None, 0.0, plan.wo_bias.as_ref())?;
        k.rmsnorm_add(&b.xb, &post, &b.x, n as i32, dim)?;
    } else {
        k.matmul(&plan.wo, &plan.wo_buf, &b.att, 0, &b.x, 0, n as i32, true, None, 0.0, plan.wo_bias.as_ref())?;
    }
    match &plan.ffn {
        FfnPlan::Dense(dp) => {
            if fuse_norm {
                k.swiglu(&dp.gate_up, &dp.b_gate_up, &b.x, Some(&dp.ffn_norm), &b.hidden, dp.gelu, n as i32)?;
            } else {
                k.rmsnorm(&b.x, 0, &dp.ffn_norm, &b.xb, n as i32, dim)?;
                k.swiglu(&dp.gate_up, &dp.b_gate_up, &b.xb, None, &b.hidden, dp.gelu, n as i32)?;
            }
            if let Some(post) = dp.post_mlp_norm {
                k.matmul(&dp.down, &dp.b_down, &b.hidden, 0, &b.xb, 0, n as i32, false, None, 0.0, None)?;
                k.rmsnorm_add(&b.xb, &post, &b.x, n as i32, dim)?;
            } else {
                k.matmul(&dp.down, &dp.b_down, &b.hidden, 0, &b.x, 0, n as i32, true, None, 0.0, None)?;
            }
        }
        FfnPlan::Moe(mp) => {
            moe_step(k, b, mp, l, n)?;
        }
    }
    if plan.layer_scalar != 1.0 {
        k.vec_scale(&b.x, n as i32 * dim, plan.layer_scalar)?;
    }
    Ok(())
}

fn gqa_run(
    k: &mut MetalKernels,
    b: &ModelBuffers,
    slot: &mut MetalSlot,
    _plan: &LayerPlan,
    gp: &GqaPlan,
    layer: usize,
    n: usize,
    pos: usize,
    fuse_norm: bool,
    bidirectional: bool,
) -> crate::device::Result<()> {
    let g = &gp.g;
    let dim = b.dim;
    let kv_dim = g.kv_dim() as i32;
    let q_dim = g.q_dim() as i32;
    let hd = g.head_dim as i32;
    let heads = g.heads as i32;
    let kv_heads = g.kv_heads as i32;
    let kv_dtype = b.kv_dtype;
    let q4 = kv_dtype == KvDtype::Q4;
    let paged = slot.is_paged();
    let q8 = matches!(kv_dtype, KvDtype::Q8 | KvDtype::Q4);
    let staged = q8 || paged;
    let stride = row_stride(kv_dtype, kv_dim as usize, kv_heads as usize);
    let rb = row_bytes(kv_dtype, kv_dim as usize, kv_heads as usize) as u64;
    let cache_off = if paged { 0 } else { pos as u64 * rb };
    let (key_cache, val_cache, _, _) = slot.keys_vals(layer);
    let k_stage = b.k_stage.unwrap_or(key_cache);
    let v_stage = b.v_stage.unwrap_or(val_cache);
    let k_dst = if kv_dtype != KvDtype::F32 || paged { k_stage } else { key_cache };
    let k_off = if kv_dtype != KvDtype::F32 || paged { 0 } else { cache_off };
    let v_dst = if staged { v_stage } else { val_cache };
    let v_off = if staged { 0 } else { cache_off };
    let v_norm = g.v_norm;
    let float_v = v_norm || g.k_eq_v;
    let stage_v = float_v && b.kv_half && !staged;
    let v_proj = if stage_v { v_stage } else { v_dst };
    let v_proj_off = if stage_v { 0 } else { v_off };
    let v_proj_half = !float_v && b.kv_half && !paged;
    let (inp, norm_opt) = if fuse_norm {
        (b.x, Some(b.plans[layer].attn_norm))
    } else {
        k.rmsnorm(&b.x, 0, &b.plans[layer].attn_norm, &b.xb, n as i32, dim)?;
        (b.xb, None)
    };
    if g.k_eq_v {
        k.matmul_qk_eq_v(
            &gp.wq, &gp.bwq, &gp.wk, &gp.bwk, &inp, norm_opt.as_ref(), &b.q, &k_dst, k_off, &v_proj, v_proj_off,
            gp.bq.as_ref(), gp.bk.as_ref(), n as i32,
        )?;
    } else {
        let wv = gp.wv.as_ref().expect("v projection unless k_eq_v");
        let bwv = gp.bwv.as_ref().expect("v projection buffer");
        k.matmul3(
            &gp.wq, &gp.bwq, &gp.wk, &gp.bwk, wv, bwv, &inp, norm_opt.as_ref(), &b.q, &k_dst, k_off, &v_proj, v_proj_off,
            v_proj_half, gp.bq.as_ref(), gp.bk.as_ref(), gp.bv.as_ref(), n as i32,
        )?;
    }
    if v_norm {
        let gains = v_norm_gains(k, b, hd as usize)?;
        k.rmsnorm_to(&v_proj, v_proj_off, &gains, &v_proj, v_proj_off, n as i32 * kv_heads, hd)?;
    }
    if stage_v {
        k.kv_put_rows(true, &v_stage, 0, &val_cache, cache_off, kv_dim, kv_dim, n as i32)?;
    }
    let use_norm = gp.full_rotation && gp.q_norm.is_some() && gp.k_norm.is_some();
    let rot_half = if gp.partial { gp.rotary_dim / 2 } else { hd / 2 };
    let adjacent = gp.adjacent;
    if q4 {
        k.rope(
            adjacent, b.kv_half, &b.q, &k_dst, k_off, &k_stage, 0, gp.q_norm.as_ref().filter(|_| use_norm),
            gp.k_norm.as_ref().filter(|_| use_norm), &gp.cos, &gp.sin, hd, q_dim, kv_dim, heads, kv_heads, pos as i32, 0,
            rot_half, n as i32,
        )?;
        let ring = slot.q4_ring(layer);
        k.kv_store_q4(&k_stage, &v_stage, &key_cache, &val_cache, cache_off, &b.q, ring.as_ref(), hd, kv_heads, heads, pos as i32, n as i32)?;
        let scale = g.scale / kv_q4::scale_divisor(hd as usize) as f32;
        if gp.flash_decode && n == 1 && pos as i32 + 1 >= k.flash_min_len {
            k.flash_attention_q4(&b.q, &key_cache, &val_cache, &b.flash_part, &b.scores, &b.att, ring.as_ref(), heads, kv_heads, hd, pos as i32, b.ctx as i32, scale, q_dim, stride, g.window, g.softcap)?;
        } else if gp.flash_prefill && n as i32 >= k.cfg.flash_prefill_min {
            k.flash_prefill_q4(hd, &b.q, &key_cache, &val_cache, &b.att, ring.as_ref(), heads, kv_heads, pos as i32, n as i32, scale, q_dim, stride, q_dim, g.window, g.softcap)?;
        } else {
            k.attention_q4(&gp.attn_kernel, &b.q, &key_cache, &val_cache, &b.att, &b.scores, ring.as_ref(), heads, kv_heads, hd, pos as i32, b.ctx as i32, scale, q_dim, stride, q_dim, g.window, g.softcap, n as i32)?;
        }
        return Ok(());
    }
    if paged {
        k.rope(adjacent, false, &b.q, &k_stage, 0, &k_stage, 0, gp.q_norm.as_ref().filter(|_| use_norm), gp.k_norm.as_ref().filter(|_| use_norm), &gp.cos, &gp.sin, hd, q_dim, kv_dim, heads, kv_heads, pos as i32, 0, rot_half, n as i32)?;
        if b.q8_rot {
            k.kv_store_q8_rot(&k_stage, &v_stage, &key_cache, &val_cache, 0, &b.q, hd, kv_heads, heads, pos as i32, n as i32)?;
        } else if q8 {
            k.kv_store_q8(&k_stage, &v_stage, &key_cache, &val_cache, 0, hd, kv_heads, pos as i32, n as i32)?;
        } else {
            k.kv_store_paged(b.kv_half, &k_stage, 0, &v_stage, 0, &key_cache, &val_cache, kv_dim, pos as i32, n as i32)?;
        }
    } else if q8 && k.cfg.fuse {
        k.rope_store_q8(adjacent, b.q8_rot, &b.q, &k_stage, &v_stage, &key_cache, &val_cache, cache_off, gp.q_norm.as_ref().filter(|_| use_norm), gp.k_norm.as_ref().filter(|_| use_norm), &gp.cos, &gp.sin, hd, q_dim, heads, kv_heads, pos as i32, 0, rot_half, n as i32)?;
    } else {
        let kout = if q8 { k_stage } else { key_cache };
        let kout_off = if q8 { 0 } else { cache_off };
        k.rope(adjacent, b.kv_half, &b.q, &k_dst, k_off, &kout, kout_off, gp.q_norm.as_ref().filter(|_| use_norm), gp.k_norm.as_ref().filter(|_| use_norm), &gp.cos, &gp.sin, hd, q_dim, kv_dim, heads, kv_heads, pos as i32, 0, rot_half, n as i32)?;
        if b.q8_rot {
            k.kv_store_q8_rot(&k_stage, &v_stage, &key_cache, &val_cache, cache_off, &b.q, hd, kv_heads, heads, pos as i32, n as i32)?;
        } else if q8 {
            k.kv_store_q8(&k_stage, &v_stage, &key_cache, &val_cache, cache_off, hd, kv_heads, pos as i32, n as i32)?;
        }
    }
    let scale = if b.q8_rot { g.scale / kv_q4::block(hd as usize) as f32 } else { g.scale };
    if gp.decode_attn && !gp.special && !bidirectional && (n as i32) < k.cfg.flash_prefill_min {
        for t in 0..n {
            let q_row = (t * g.q_dim() * 4) as u64;
            decode_row(k, b, slot, layer, g, &gp.attn_kernel, gp.attn_group, &b.q, q_row, &b.att, q_row, (pos + t) as i32, scale, stride, key_cache, val_cache, &b.scores)?;
        }
        return Ok(());
    }
    if bidirectional && n > 1 {
        let slice_rows = ((b.scores.size() as usize) / (g.heads * b.ctx * 4)).max(1);
        for t in 0..n {
            let q_off = (t * g.q_dim() * 4) as u64;
            if t % slice_rows == 0 {
                k.end_independent();
                k.begin_independent();
            }
            k.row_scores((t % slice_rows) as u64 * g.heads as u64 * b.ctx as u64 * 4);
            let extra = AttnExtra { ext: gp.extra };
            k.attention_row(&gp.attn_kernel, gp.attn_group, &b.q, q_off, &key_cache, &val_cache, &b.att, q_off, &b.scores, heads, kv_heads, hd, hd, (pos + n - 1) as i32, b.ctx as i32, scale, q_dim, stride, stride, q_dim, g.window, g.softcap, extra)?;
        }
        k.end_independent();
        k.row_scores(0);
        return Ok(());
    }
    if gp.special {
        let extra = AttnExtra { ext: gp.extra };
        k.attention(&gp.attn_kernel, gp.attn_group, &b.q, &key_cache, &val_cache, &b.att, &b.scores, heads, kv_heads, hd, hd, pos as i32, b.ctx as i32, scale, q_dim, stride, stride, q_dim, g.window, g.softcap, n as i32, extra)?;
        return Ok(());
    }
    if gp.flash_decode && n == 1 && pos as i32 + 1 >= k.flash_min_len {
        k.flash_attention(local_kv(kv_dtype), &b.q, &key_cache, &val_cache, &b.flash_part, &b.scores, &b.att, heads, kv_heads, hd, pos as i32, b.ctx as i32, scale, q_dim, stride, g.window, g.softcap)?;
        return Ok(());
    }
    if gp.flash_prefill && (n as i32) >= k.cfg.flash_prefill_min {
        let keep = k.flash_prefill_kernel.clone();
        k.flash_prefill_kernel = gp.prefill_kernel.clone();
        let r = k.flash_prefill(local_kv(kv_dtype), hd, &b.q, &key_cache, &val_cache, &b.att, heads, kv_heads, pos as i32, n as i32, scale, q_dim, stride, q_dim, g.window, g.softcap);
        k.flash_prefill_kernel = keep;
        r?;
        return Ok(());
    }
    k.attention(&gp.attn_kernel, gp.attn_group, &b.q, &key_cache, &val_cache, &b.att, &b.scores, heads, kv_heads, hd, hd, pos as i32, b.ctx as i32, scale, q_dim, stride, stride, q_dim, g.window, g.softcap, n as i32, AttnExtra::NONE)?;
    Ok(())
}

fn decode_row(
    k: &mut MetalKernels,
    b: &ModelBuffers,
    _slot: &MetalSlot,
    _layer: usize,
    g: &Gqa,
    _attn_kernel: &str,
    _attn_group: i32,
    q: &Buffer,
    q_off: u64,
    out: &Buffer,
    out_off: u64,
    pos: i32,
    scale: f32,
    stride: i32,
    kc: Buffer,
    vc: Buffer,
    _scores: &Buffer,
) -> crate::device::Result<()> {
    k.decode_attention(
        local_kv(b.kv_dtype),
        q,
        q_off,
        &kc,
        &vc,
        &b.flash_part,
        out,
        out_off,
        g.heads as i32,
        g.kv_heads as i32,
        g.head_dim as i32,
        pos,
        b.ctx as i32,
        scale,
        stride,
        g.window,
        g.softcap,
    )
}

fn streamed_layers(k: &mut MetalKernels, b: &ModelBuffers, slot: &mut MetalSlot, n: usize, pos: usize) -> crate::device::Result<()> {
    let layers = b.layers;
    let fuse_norm = n == 1 && k.fused_norm_fits(b.dim);
    let async_ok = k.metal.can_wait_pending();
    if let SlotKv::Streamed { streamed, .. } = &mut slot.kv {
        streamed.stage(0, pos);
        streamed.prefetch(1, pos);
    }
    for l in 0..layers {
        encode_layer(k, b, slot, l, n, pos, fuse_norm, false)?;
        if !async_ok {
            k.commit_and_wait()?;
            if let SlotKv::Streamed { streamed, .. } = &mut slot.kv {
                streamed.write_back(l, pos, n);
                if l + 1 < layers {
                    streamed.stage(l + 1, pos);
                }
            }
            k.begin()?;
            continue;
        }
        k.commit()?;
        if l + 1 < layers {
            k.metal.wait_pending(1)?;
            if let SlotKv::Streamed { streamed, .. } = &mut slot.kv {
                if l > 0 {
                    streamed.write_back(l - 1, pos, n);
                }
                streamed.stage(l + 1, pos);
                streamed.prefetch(l + 2, pos);
            }
        }
    }
    if async_ok {
        k.metal.wait_pending(0)?;
        if let SlotKv::Streamed { streamed, .. } = &mut slot.kv {
            if layers > 1 {
                streamed.write_back(layers - 2, pos, n);
            }
            streamed.write_back(layers - 1, pos, n);
            streamed.end_pass();
        }
    } else if let SlotKv::Streamed { streamed, .. } = &mut slot.kv {
        streamed.end_pass();
    }
    Ok(())
}

// ------------------------------------------------------------------ Model / SlotState

impl Model for MetalBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn context_length(&self) -> usize {
        self.b.ctx
    }

    fn max_batch(&self) -> usize {
        self.b.max_batch
    }

    fn new_slot(&self) -> Result<Box<dyn SlotState>> {
        Ok(Box::new(self.new_slot_impl()?))
    }

    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        let s = slot_mut(slot)?;
        match logits {
            Some(l) => self.run_segment(s, tokens, pos, SegmentLogits::Last(l), false),
            None => self.run_segment(s, tokens, pos, SegmentLogits::None, false),
        }
    }

    fn forward_all(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits_out: &mut [f32], stride: usize) -> Result<()> {
        if stride == 0 {
            return Err(Error::invalid("forward_all needs a stride of at least one value"));
        }
        let s = slot_mut(slot)?;
        self.run_segment(s, tokens, pos, SegmentLogits::Rows { out: logits_out, stride }, false)
    }

    fn supports_embeds(&self) -> bool {
        true
    }

    fn forward_embeds(&self, slot: &mut dyn SlotState, embeds: &[f32], n: usize, pos: usize, deepstack: Option<&[&[f32]]>, logits: Option<&mut [f32]>) -> Result<()> {
        if deepstack.is_some() {
            return Err(unsup("MetalBackend: deepstack image features (Qwen3-VL) are not ported yet — WP X3/X4"));
        }
        let s = slot_mut(slot)?;
        self.forward_embeds_impl(s, embeds, n, pos, logits, false)
    }

    fn supports_bidirectional_span(&self) -> bool {
        self.b.kv_dtype != KvDtype::Q4
    }

    fn forward_embeds_bidirectional(&self, slot: &mut dyn SlotState, embeds: &[f32], n: usize, pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        let s = slot_mut(slot)?;
        self.forward_embeds_impl(s, embeds, n, pos, logits, true)
    }

    fn set_rope_positions(&self, slot: &mut dyn SlotState, from: usize, p: Option<&jllm_model::rope::RopePositions>) -> Result<bool> {
        let s = slot_mut(slot)?;
        let k = self.k.lock().unwrap_or_else(|e| e.into_inner());
        for (t, cos, sin) in &self.b.rope_tables {
            let half = t.rotary_dim / 2;
            let count = (self.b.ctx - from) * half;
            let mut c = vec![0f32; count];
            let mut ss = vec![0f32; count];
            Rope::rows(t, self.b.ctx, from, p, &mut c, &mut ss);
            let off = from * half * 4;
            let mut cb = vec![0u8; count * 4];
            let mut sb = vec![0u8; count * 4];
            for (i, v) in c.iter().enumerate() {
                cb[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
            }
            for (i, v) in ss.iter().enumerate() {
                sb[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
            }
            cos.write_bytes(off, &cb);
            sin.write_bytes(off, &sb);
        }
        drop(k);
        let custom = match p {
            Some(_) => {
                s.rope_custom_from = s.rope_custom_from.min(from);
                true
            }
            None => {
                if from <= s.rope_custom_from {
                    s.rope_custom_from = usize::MAX;
                }
                s.rope_custom_from != usize::MAX
            }
        };
        if let SlotKv::Paged { seq, .. } = &mut s.kv {
            seq.set_shareable(!custom);
        }
        Ok(true)
    }

    fn state_format(&self) -> Option<String> {
        self.state_format.clone()
    }

    fn save_state(&self, slot: &dyn SlotState, n: usize, out: &mut dyn Write) -> Result<()> {
        let s = slot_ref(slot)?;
        self.save_rows_into(s, n, out, None)
    }

    fn load_state(&self, slot: &mut dyn SlotState, n: usize, input: &mut dyn Read) -> Result<()> {
        let s = slot_mut(slot)?;
        self.load_rows_into(s, n, n, input)
    }

    fn load_state_prefix(&self, slot: &mut dyn SlotState, n: usize, stored: usize, input: &mut dyn Read) -> Result<()> {
        let s = slot_mut(slot)?;
        self.load_rows_into(s, n, stored, input)
    }

    fn can_save_while_serving(&self) -> bool {
        self.state_format.is_some() && self.pool.is_none()
    }

    fn snapshot_state(&self, slot: &mut dyn SlotState, n: usize) -> Result<Option<Box<dyn StateSnapshot>>> {
        let s = slot_mut(slot)?;
        if self.state_format.is_none() {
            return Ok(None);
        }
        let SlotKv::Paged { seq, .. } = &s.kv else {
            return Ok(None);
        };
        let snap = seq.snapshot(n).map_err(kverr)?;
        Ok(Some(Box::new(PagedSnapshot {
            storage: snap.pool().storage().clone(),
            layers: self.b.layers,
            row_bytes: self.state_row_bytes(),
            snap,
            n,
        })))
    }

    fn copy_state_from(&self, dst: &mut dyn SlotState, src: &dyn SlotState, n: usize) -> Result<()> {
        if self.state_format.is_none() {
            return Err(unsup("MetalBackend cannot copy its cache"));
        }
        let d = slot_mut(dst)?;
        let s = slot_ref(src)?;
        if let (SlotKv::Paged { seq: dseq, .. }, SlotKv::Paged { seq: sseq, .. }) = (&mut d.kv, &s.kv) {
            dseq.share_from(sseq, n).map_err(kverr)?;
            return Ok(());
        }
        let row = self.state_row_bytes();
        let mut buf = vec![0u8; row];
        if self.b.mla.is_some() {
            if s.mla_cache.len() != d.mla_cache.len() {
                return Err(unsup("Metal MLA cannot copy its cache"));
            }
            for l in 0..self.b.layers {
                for pos in 0..n {
                    s.mla_cache[l].read_bytes(pos * row, &mut buf);
                    d.mla_cache[l].write_bytes(pos * row, &buf);
                }
            }
            return Ok(());
        }
        match (&s.kv, &mut d.kv) {
            (SlotKv::Flat { keys: sk, vals: sv, rings: sr }, SlotKv::Flat { keys: dk, vals: dv, rings: dr }) => {
                for l in 0..self.b.layers {
                    for pos in 0..n {
                        sk[l].read_bytes(pos * row, &mut buf);
                        dk[l].write_bytes(pos * row, &buf);
                        sv[l].read_bytes(pos * row, &mut buf);
                        dv[l].write_bytes(pos * row, &buf);
                    }
                }
                if let (Some(sr), Some(dr)) = (sr, dr) {
                    let kv_dim = match dec_attention(&self.weights)? {
                        Attention::Gqa(g) => g.kv_dim(),
                        _ => 0,
                    };
                    let rrow = kv_dim * 2;
                    for l in 0..self.b.layers {
                        let a = &sr[l];
                        let r = &dr[l];
                        r.tags.write_i32(0, &vec![-1; r.cap as usize]);
                        let first = n.saturating_sub(r.recent as usize);
                        for p in first..n {
                            let sslot = p % a.cap as usize;
                            if a.tags.read_i32(sslot, 1)[0] == p as i32 {
                                let rslot = p % r.cap as usize;
                                let mut kb = vec![0u8; rrow];
                                a.k.read_bytes(sslot * rrow, &mut kb);
                                r.k.write_bytes(rslot * rrow, &kb);
                                a.v.read_bytes(sslot * rrow, &mut kb);
                                r.v.write_bytes(rslot * rrow, &kb);
                                r.tags.write_i32(rslot, &[p as i32]);
                            }
                        }
                    }
                }
            }
            (SlotKv::Streamed { streamed: ss, .. }, SlotKv::Streamed { streamed: ds, .. }) => {
                for l in 0..self.b.layers {
                    let len = n * row;
                    let ks = ss.keys(l)[..len].to_vec();
                    let vs = ss.values(l)[..len].to_vec();
                    ds.keys_mut(l)[..len].copy_from_slice(&ks);
                    ds.values_mut(l)[..len].copy_from_slice(&vs);
                }
            }
            (SlotKv::Flat { keys: sk, vals: sv, .. }, SlotKv::Streamed { streamed: ds, .. }) => {
                for l in 0..self.b.layers {
                    let len = n * row;
                    sk[l].read_bytes(0, &mut buf[..len]);
                    ds.keys_mut(l)[..len].copy_from_slice(&buf[..len]);
                    sv[l].read_bytes(0, &mut buf[..len]);
                    ds.values_mut(l)[..len].copy_from_slice(&buf[..len]);
                }
            }
            (SlotKv::Streamed { streamed: ss, .. }, SlotKv::Flat { keys: dk, vals: dv, .. }) => {
                for l in 0..self.b.layers {
                    let len = n * row;
                    let ks = ss.keys(l)[..len].to_vec();
                    let vs = ss.values(l)[..len].to_vec();
                    dk[l].write_bytes(0, &ks);
                    dv[l].write_bytes(0, &vs);
                }
            }
            _ => return Err(Error::invalid("cannot copy caches of different kinds")),
        }
        Ok(())
    }

    fn memory_report(&self, slot: &dyn SlotState) -> Option<Value> {
        let s = slot_ref(slot).ok()?;
        let mut out: Vec<(String, Value)> = vec![
            ("backend".into(), Value::from("metal")),
            ("deviceName".into(), Value::from(self.name.strip_prefix("metal (").unwrap_or(&self.name).trim_end_matches(')'))),
        ];
        let detail = match &s.kv {
            SlotKv::Paged { seq, .. } => seq.pool_report(),
            SlotKv::Streamed { streamed, .. } => Value::obj([
                ("mode", Value::from("streamed")),
                ("hostBytes", Value::Long(streamed.host_bytes() as i64)),
                ("mappedLayers", Value::from(streamed.mapped_layers() as i64)),
                ("passes", Value::Long(streamed.passes() as i64)),
                ("stagedBytes", Value::Long(streamed.staged_bytes() as i64)),
                ("writtenBytes", Value::Long(streamed.written_bytes() as i64)),
            ]),
            SlotKv::Flat { .. } => Value::obj([("mode", Value::from("flat"))]),
        };
        out.push(("kv".into(), detail));
        Some(Value::obj(out))
    }

    fn greedy_pipe<'a>(&'a self, slot: &'a mut dyn SlotState, vocab: usize) -> Option<Box<dyn GreedyPipe + 'a>> {
        let k = self.k.lock().unwrap_or_else(|e| e.into_inner());
        let can = k.metal.can_wait_pending() && self.is_replayable();
        drop(k);
        if !can {
            return None;
        }
        let s = slot.as_any_mut().downcast_mut::<MetalSlot>()?;
        let vocab = vocab.min(self.weights.lm_head.rows());
        Some(Box::new(MetalPipe::new(self, s, vocab)))
    }

    fn forward_batch(&self, rows: &mut [BatchRow<'_>]) -> Result<bool> {
        if self.b.kv_dtype == KvDtype::Q4 || rows.is_empty() || rows.len() > self.b.max_batch {
            return Ok(false);
        }
        let n = rows.len();
        // all rows distinct slots of this model with flat or paged caches; the paged path is what Java's replay/test uses
        let mut seen: Vec<*const MetalSlot> = Vec::new();
        for r in rows.iter() {
            let Some(s) = r.slot.as_any().downcast_ref::<MetalSlot>() else { return Ok(false) };
            if s.rope_positions_custom() || s.is_streamed() || r.pos >= self.b.ctx || seen.contains(&(s as *const MetalSlot)) {
                return Ok(false);
            }
            if s.is_paged() != rows[0].slot.as_any().downcast_ref::<MetalSlot>().is_some_and(MetalSlot::is_paged) {
                return Ok(false);
            }
            seen.push(s as *const MetalSlot);
        }
        for r in rows.iter_mut() {
            if let Some(s) = r.slot.as_any_mut().downcast_mut::<MetalSlot>() {
                s.begin_write(r.pos, 1)?;
            }
        }
        let b = &self.b;
        let mut k = self.k.lock().unwrap_or_else(|e| e.into_inner());
        let steps = b.moe.steps.fetch_add(1, Ordering::Relaxed);
        b.moe.count_step.store(b.moe.stats_on && steps.is_multiple_of(COUNT_EVERY), Ordering::Relaxed);
        // gather tokens into x
        let dim = b.dim as usize;
        let mut row = vec![0f32; dim];
        for (t, r) in rows.iter().enumerate() {
            if r.token as usize >= self.weights.embed.rows() {
                return Err(Error::invalid(format!("token {} outside the vocabulary", r.token)));
            }
            b.embed.dequantize_row(r.token as usize, &mut row);
            if b.embed_scale != 1.0 {
                for v in &mut row {
                    *v *= b.embed_scale;
                }
            }
            b.x.write_f32(t * dim, &row);
        }
        let encoder_mode = k.concurrent_mode();
        let use_concurrent = k.cfg.concurrent == "batch" && n > 1 && k.metal.can_run_concurrent();
        if use_concurrent {
            k.encoder(1).map_err(merr)?;
        }
        k.single_rows(true);
        k.begin().map_err(merr)?;
        let mut committed = false;
        let result = (|| -> Result<()> {
            for l in 0..b.layers {
                // per-row attention pieces and shared projections: one row at a time for the per-row RoPE/store/attention,
                // then the projections over all n rows, as Java's GqaStep.runRows does.
                run_rows_attn(&mut k, b, rows, l)?;
                let plan = b.plans[l].clone();
                if let Some(post) = plan.post_attn_norm {
                    k.matmul(&plan.wo, &plan.wo_buf, &b.att, 0, &b.xb, 0, n as i32, false, None, 0.0, plan.wo_bias.as_ref()).map_err(merr)?;
                    k.rmsnorm_add(&b.xb, &post, &b.x, n as i32, b.dim).map_err(merr)?;
                } else {
                    k.matmul(&plan.wo, &plan.wo_buf, &b.att, 0, &b.x, 0, n as i32, true, None, 0.0, plan.wo_bias.as_ref()).map_err(merr)?;
                }
                match &plan.ffn {
                    FfnPlan::Dense(dp) => {
                        k.rmsnorm(&b.x, 0, &dp.ffn_norm, &b.xb, n as i32, b.dim).map_err(merr)?;
                        k.swiglu(&dp.gate_up, &dp.b_gate_up, &b.xb, None, &b.hidden, dp.gelu, n as i32).map_err(merr)?;
                        if let Some(post) = dp.post_mlp_norm {
                            k.matmul(&dp.down, &dp.b_down, &b.hidden, 0, &b.xb, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
                            k.rmsnorm_add(&b.xb, &post, &b.x, n as i32, b.dim).map_err(merr)?;
                        } else {
                            k.matmul(&dp.down, &dp.b_down, &b.hidden, 0, &b.x, 0, n as i32, true, None, 0.0, None).map_err(merr)?;
                        }
                    }
                    FfnPlan::Moe(mp) => moe_step(&mut k, b, mp, l, n).map_err(merr)?,
                }
                if plan.layer_scalar != 1.0 {
                    k.vec_scale(&b.x, n as i32 * b.dim, plan.layer_scalar).map_err(merr)?;
                }
            }
            k.rmsnorm(&b.x, 0, &b.final_norm, &b.xb, n as i32, b.dim).map_err(merr)?;
            k.matmul(&b.lm_head, &b.lm_head_q, &b.xb, 0, &b.logits_all, 0, n as i32, false, None, b.final_softcap, None).map_err(merr)?;
            k.commit_and_wait().map_err(merr)?;
            committed = true;
            Ok(())
        })();
        if !committed {
            k.abort();
        }
        k.encoder(encoder_mode).map_err(merr)?;
        k.single_rows(false);
        result?;
        let head_rows = self.weights.lm_head.rows();
        let all = b.logits_all.read_f32(0, n * head_rows);
        for (t, r) in rows.iter_mut().enumerate() {
            let len = head_rows.min(r.logits.len());
            r.logits[..len].copy_from_slice(&all[t * head_rows..t * head_rows + len]);
        }
        Ok(true)
    }

    fn forward_mixed(&self, segments: &mut [Segment<'_>]) -> Result<bool> {
        if self.pool.is_none() || self.b.kv_dtype == KvDtype::Q4 || segments.is_empty() {
            return Ok(false);
        }
        let mut rows = 0;
        let mut seen: Vec<*const MetalSlot> = Vec::new();
        for sg in segments.iter() {
            let Some(s) = sg.slot.as_any().downcast_ref::<MetalSlot>() else { return Ok(false) };
            if !s.is_paged() || s.rope_positions_custom() || sg.tokens.is_empty() || sg.pos + sg.tokens.len() > self.b.ctx {
                return Ok(false);
            }
            if seen.contains(&(s as *const MetalSlot)) {
                return Ok(false);
            }
            seen.push(s as *const MetalSlot);
            rows += sg.tokens.len();
        }
        if rows > self.b.max_batch {
            return Ok(false);
        }
        for sg in segments.iter_mut() {
            let s = sg.slot.as_any_mut().downcast_mut::<MetalSlot>().unwrap();
            s.begin_write(sg.pos, sg.tokens.len())?;
        }
        let b = &self.b;
        let mut k = self.k.lock().unwrap_or_else(|e| e.into_inner());
        let steps = b.moe.steps.fetch_add(1, Ordering::Relaxed);
        b.moe.count_step.store(b.moe.stats_on && steps.is_multiple_of(COUNT_EVERY), Ordering::Relaxed);
        let dim = b.dim as usize;
        let mut row = vec![0f32; dim];
        let mut row_start = Vec::with_capacity(segments.len());
        let mut at = 0;
        for sg in segments.iter() {
            row_start.push(at);
            for &tok in sg.tokens {
                if tok as usize >= self.weights.embed.rows() {
                    return Err(Error::invalid(format!("token {tok} outside the vocabulary")));
                }
                b.embed.dequantize_row(tok as usize, &mut row);
                if b.embed_scale != 1.0 {
                    for v in &mut row {
                        *v *= b.embed_scale;
                    }
                }
                b.x.write_f32(at * dim, &row);
                at += 1;
            }
        }
        k.begin().map_err(merr)?;
        let mut committed = false;
        let result = (|| -> Result<()> {
            for l in 0..b.layers {
                // projections over all rows, then per segment rope/store/attention
                run_mixed_attn(&mut k, b, segments, &row_start, l)?;
                let plan = b.plans[l].clone();
                if let Some(post) = plan.post_attn_norm {
                    k.matmul(&plan.wo, &plan.wo_buf, &b.att, 0, &b.xb, 0, rows as i32, false, None, 0.0, plan.wo_bias.as_ref()).map_err(merr)?;
                    k.rmsnorm_add(&b.xb, &post, &b.x, rows as i32, b.dim).map_err(merr)?;
                } else {
                    k.matmul(&plan.wo, &plan.wo_buf, &b.att, 0, &b.x, 0, rows as i32, true, None, 0.0, plan.wo_bias.as_ref()).map_err(merr)?;
                }
                match &plan.ffn {
                    FfnPlan::Dense(dp) => {
                        k.rmsnorm(&b.x, 0, &dp.ffn_norm, &b.xb, rows as i32, b.dim).map_err(merr)?;
                        k.swiglu(&dp.gate_up, &dp.b_gate_up, &b.xb, None, &b.hidden, dp.gelu, rows as i32).map_err(merr)?;
                        if let Some(post) = dp.post_mlp_norm {
                            k.matmul(&dp.down, &dp.b_down, &b.hidden, 0, &b.xb, 0, rows as i32, false, None, 0.0, None).map_err(merr)?;
                            k.rmsnorm_add(&b.xb, &post, &b.x, rows as i32, b.dim).map_err(merr)?;
                        } else {
                            k.matmul(&dp.down, &dp.b_down, &b.hidden, 0, &b.x, 0, rows as i32, true, None, 0.0, None).map_err(merr)?;
                        }
                    }
                    FfnPlan::Moe(mp) => moe_step(&mut k, b, mp, l, rows).map_err(merr)?,
                }
                if plan.layer_scalar != 1.0 {
                    k.vec_scale(&b.x, rows as i32 * b.dim, plan.layer_scalar).map_err(merr)?;
                }
            }
            // final norm of the selected rows, packed into xb[0..selected], then LM head
            let mut selected = 0usize;
            for (i, sg) in segments.iter().enumerate() {
                match &sg.logits {
                    SegmentLogits::Rows { out, stride } => {
                        let n = sg.tokens.len();
                        let _ = out;
                        let _ = stride;
                        k.rmsnorm_to(&b.x, (row_start[i] * dim * 4) as u64, &b.final_norm, &b.xb, (selected * dim * 4) as u64, n as i32, b.dim).map_err(merr)?;
                        selected += n;
                    }
                    SegmentLogits::Last(_) => {
                        let n = sg.tokens.len();
                        k.rmsnorm_to(&b.x, ((row_start[i] + n - 1) * dim * 4) as u64, &b.final_norm, &b.xb, (selected * dim * 4) as u64, 1, b.dim).map_err(merr)?;
                        selected += 1;
                    }
                    SegmentLogits::None => {}
                }
            }
            if selected > 0 {
                k.matmul(&b.lm_head, &b.lm_head_q, &b.xb, 0, &b.logits_all, 0, selected as i32, false, None, b.final_softcap, None).map_err(merr)?;
            }
            k.commit_and_wait().map_err(merr)?;
            committed = true;
            Ok(())
        })();
        if !committed {
            k.abort();
        }
        result?;
        let head_rows = self.weights.lm_head.rows();
        let all = b.logits_all.read_f32(0, rows * head_rows);
        let mut j = 0usize;
        for sg in segments.iter_mut() {
            match &mut sg.logits {
                SegmentLogits::Rows { out, stride } => {
                    let cols = head_rows.min(*stride);
                    let n = sg.tokens.len();
                    if out.len() < n * *stride {
                        return Err(Error::invalid("mixed logits buffer too small"));
                    }
                    for t in 0..n {
                        out[t * *stride..t * *stride + cols].copy_from_slice(&all[j * head_rows..j * head_rows + cols]);
                        j += 1;
                    }
                }
                SegmentLogits::Last(out) => {
                    let cols = head_rows.min(out.len());
                    out[..cols].copy_from_slice(&all[j * head_rows..j * head_rows + cols]);
                    j += 1;
                }
                SegmentLogits::None => {}
            }
        }
        Ok(true)
    }
}

// helper to verify slots for batched/mixed
fn slot_mut(slot: &mut dyn SlotState) -> Result<&mut MetalSlot> {
    slot.as_any_mut().downcast_mut::<MetalSlot>().ok_or_else(|| Error::invalid("the slot is not a Metal slot"))
}

fn slot_ref(slot: &dyn SlotState) -> Result<&MetalSlot> {
    slot.as_any().downcast_ref::<MetalSlot>().ok_or_else(|| Error::invalid("the slot is not a Metal slot"))
}

// ------------------------------------------------------------------ batched/mixed attention pieces

fn run_rows_attn(k: &mut MetalKernels, b: &ModelBuffers, rows: &mut [BatchRow<'_>], layer: usize) -> Result<()> {
    let n = rows.len();
    let plan = b.plans[layer].clone();
    let AttnPlan::Gqa(gp) = &plan.attention else {
        let AttnPlan::Mla { rope_table } = &plan.attention else { unreachable!() };
        let mla = b.mla.as_ref().expect("MLA model");
        k.rmsnorm(&b.x, 0, &plan.attn_norm, &b.xb, n as i32, b.dim).map_err(merr)?;
        let mut caches = Vec::with_capacity(n);
        let mut positions = Vec::with_capacity(n);
        for r in rows.iter() {
            let s = r.slot.as_any().downcast_ref::<MetalSlot>().ok_or_else(|| Error::invalid("not a Metal slot"))?;
            caches.push(s.mla_cache[layer]);
            positions.push(r.pos);
        }
        let shared = MlaShared { q: b.q, att: b.att, scores: b.scores, xb: b.xb };
        let (_, cos, sin) = &b.rope_tables[*rope_table];
        mla.run_rows(k, layer, n, &caches, &positions, &shared, cos, sin)?;
        return Ok(());
    };
    let g = &gp.g;
    let dim = b.dim;
    let kv_dim = g.kv_dim() as i32;
    let q_dim = g.q_dim() as i32;
    let hd = g.head_dim as i32;
    let heads = g.heads as i32;
    let kv_heads = g.kv_heads as i32;
    let kv_dtype = b.kv_dtype;
    let q8 = kv_dtype == KvDtype::Q8;
    let stride = row_stride(kv_dtype, kv_dim as usize, kv_heads as usize);
    let rb = row_bytes(kv_dtype, kv_dim as usize, kv_heads as usize) as u64;
    k.rmsnorm(&b.x, 0, &plan.attn_norm, &b.xb, n as i32, dim).map_err(merr)?;
    if g.k_eq_v {
        k.matmul_qk_eq_v(&gp.wq, &gp.bwq, &gp.wk, &gp.bwk, &b.xb, None, &b.q, &b.row_k, 0, &b.row_v, 0, gp.bq.as_ref(), gp.bk.as_ref(), n as i32).map_err(merr)?;
    } else {
        let wv = gp.wv.as_ref().expect("v");
        let bwv = gp.bwv.as_ref().expect("bwv");
        k.matmul3(&gp.wq, &gp.bwq, &gp.wk, &gp.bwk, wv, bwv, &b.xb, None, &b.q, &b.row_k, 0, &b.row_v, 0, false, gp.bq.as_ref(), gp.bk.as_ref(), gp.bv.as_ref(), n as i32).map_err(merr)?;
    }
    let use_norm = gp.full_rotation && gp.q_norm.is_some() && gp.k_norm.is_some();
    let rot_half = if gp.partial { gp.rotary_dim / 2 } else { hd / 2 };
    k.begin_independent();
    for (t, row) in rows.iter().enumerate() {
        let s = row.slot.as_any().downcast_ref::<MetalSlot>().ok_or_else(|| Error::invalid("not a Metal slot"))?;
        let (kc, vc, _, _) = s.keys_vals(layer);
        let cache_off = row.pos as u64 * rb;
        let kv_off = (t * g.kv_dim() * 4) as u64;
        let (page_tbl, page_shift) = s.page_of();
        k.page(page_tbl, page_shift);
        k.rope_row(gp.adjacent, b.kv_half && !s.is_paged(), &b.q, (t * g.q_dim() * 4) as u64, &b.row_k, kv_off, if q8 || s.is_paged() { &b.row_k } else { &kc }, if q8 || s.is_paged() { kv_off } else { cache_off }, gp.q_norm.as_ref().filter(|_| use_norm), gp.k_norm.as_ref().filter(|_| use_norm), &gp.cos, &gp.sin, hd, q_dim, kv_dim, heads, kv_heads, row.pos as i32, 0, rot_half).map_err(merr)?;
        if !q8 && !s.is_paged() {
            k.kv_put(b.kv_half, &b.row_v, kv_off, &vc, cache_off, kv_dim).map_err(merr)?;
        }
    }
    k.end_independent();
    if q8 || rows[0].slot.as_any().downcast_ref::<MetalSlot>().is_some_and(MetalSlot::is_paged) {
        k.begin_independent();
        for (t, row) in rows.iter().enumerate() {
            let s = row.slot.as_any().downcast_ref::<MetalSlot>().ok_or_else(|| Error::invalid("not a Metal slot"))?;
            let (kc, vc, _, _) = s.keys_vals(layer);
            let off = if s.is_paged() { 0 } else { row.pos as u64 * rb };
            let kv_off = (t * g.kv_dim() * 4) as u64;
            let (page_tbl, page_shift) = s.page_of();
            k.page(page_tbl, page_shift);
            if b.q8_rot {
                k.kv_store_q8_rot_row(&b.row_k, kv_off, &b.row_v, kv_off, &kc, &vc, off, &b.q, (t * g.q_dim() * 4) as u64, hd, kv_heads, heads, row.pos as i32).map_err(merr)?;
            } else if q8 {
                k.kv_store_q8_row(&b.row_k, kv_off, &b.row_v, kv_off, &kc, &vc, off, hd, kv_heads, row.pos as i32).map_err(merr)?;
            } else {
                k.kv_store_paged(b.kv_half, &b.row_k, kv_off, &b.row_v, kv_off, &kc, &vc, kv_dim, row.pos as i32, 1).map_err(merr)?;
            }
        }
        k.end_independent();
    }
    let scale = if b.q8_rot { g.scale / kv_q4::block(hd as usize) as f32 } else { g.scale };
    // attention per row, one slice of scores each or decode attention one after the other
    for (t, row) in rows.iter().enumerate() {
        let s = row.slot.as_any().downcast_ref::<MetalSlot>().ok_or_else(|| Error::invalid("not a Metal slot"))?;
        let (kc, vc, _, _) = s.keys_vals(layer);
        let (page_tbl, page_shift) = s.page_of();
        k.page(page_tbl, page_shift);
        if gp.decode_attn && !gp.special {
            decode_row(k, b, s, layer, g, &gp.attn_kernel, gp.attn_group, &b.q, (t * g.q_dim() * 4) as u64, &b.att, (t * g.q_dim() * 4) as u64, row.pos as i32, scale, stride, kc, vc, &b.scores).map_err(merr)?;
        } else {
            k.row_scores((t as u64) * g.heads as u64 * b.ctx as u64 * 4);
            let extra = AttnExtra { ext: gp.extra };
            k.attention_row(&gp.attn_kernel, gp.attn_group, &b.q, (t * g.q_dim() * 4) as u64, &kc, &vc, &b.att, (t * g.q_dim() * 4) as u64, &b.scores, heads, kv_heads, hd, hd, row.pos as i32, b.ctx as i32, scale, q_dim, stride, stride, q_dim, g.window, g.softcap, extra).map_err(merr)?;
        }
    }
    k.row_scores(0);
    Ok(())
}

fn run_mixed_attn(k: &mut MetalKernels, b: &ModelBuffers, segments: &mut [Segment<'_>], row_start: &[usize], layer: usize) -> Result<()> {
    let m = segments.len();
    let rows: usize = segments.iter().map(|s| s.tokens.len()).sum();
    let plan = b.plans[layer].clone();
    let AttnPlan::Gqa(gp) = &plan.attention else {
        return Err(Error::invalid("batched decode is not implemented for latent attention"));
    };
    let g = &gp.g;
    let dim = b.dim;
    let kv_dim = g.kv_dim() as i32;
    let q_dim = g.q_dim() as i32;
    let hd = g.head_dim as i32;
    let heads = g.heads as i32;
    let kv_heads = g.kv_heads as i32;
    let kv_dtype = b.kv_dtype;
    let q8 = kv_dtype == KvDtype::Q8;
    let stride = row_stride(kv_dtype, kv_dim as usize, kv_heads as usize);
    let _rb = row_bytes(kv_dtype, kv_dim as usize, kv_heads as usize) as u64;
    k.rmsnorm(&b.x, 0, &plan.attn_norm, &b.xb, rows as i32, dim).map_err(merr)?;
    if g.k_eq_v {
        k.matmul_qk_eq_v(&gp.wq, &gp.bwq, &gp.wk, &gp.bwk, &b.xb, None, &b.q, &b.row_k, 0, &b.row_v, 0, gp.bq.as_ref(), gp.bk.as_ref(), rows as i32).map_err(merr)?;
    } else {
        let wv = gp.wv.as_ref().expect("v");
        let bwv = gp.bwv.as_ref().expect("bwv");
        k.matmul3(&gp.wq, &gp.bwq, &gp.wk, &gp.bwk, wv, bwv, &b.xb, None, &b.q, &b.row_k, 0, &b.row_v, 0, false, gp.bq.as_ref(), gp.bk.as_ref(), gp.bv.as_ref(), rows as i32).map_err(merr)?;
    }
    let use_norm = !gp.partial && gp.q_norm.is_some() && gp.k_norm.is_some();
    let rot_half = if gp.partial { gp.rotary_dim / 2 } else { hd / 2 };
    k.begin_independent();
    for (s, sg) in segments.iter().enumerate() {
        let q_off = (row_start[s] * g.q_dim() * 4) as u64;
        let kv_off = (row_start[s] * g.kv_dim() * 4) as u64;
        let n = sg.tokens.len() as i32;
        if n == 1 {
            k.rope_row(gp.adjacent, false, &b.q, q_off, &b.row_k, kv_off, &b.row_k, kv_off, gp.q_norm.as_ref().filter(|_| use_norm), gp.k_norm.as_ref().filter(|_| use_norm), &gp.cos, &gp.sin, hd, q_dim, kv_dim, heads, kv_heads, sg.pos as i32, 0, rot_half).map_err(merr)?;
        } else {
            k.rope_at(gp.adjacent, false, &b.q, q_off, &b.row_k, kv_off, &b.row_k, kv_off, gp.q_norm.as_ref().filter(|_| use_norm), gp.k_norm.as_ref().filter(|_| use_norm), &gp.cos, &gp.sin, hd, q_dim, kv_dim, heads, kv_heads, sg.pos as i32, 0, rot_half, n).map_err(merr)?;
        }
    }
    k.end_independent();
    k.begin_independent();
    for (s, sg) in segments.iter().enumerate() {
        let sl = sg.slot.as_any().downcast_ref::<MetalSlot>().ok_or_else(|| Error::invalid("not a Metal slot"))?;
        let (kc, vc, _, _) = sl.keys_vals(layer);
        let (page_tbl, page_shift) = sl.page_of();
        k.page(page_tbl, page_shift);
        let q_off = (row_start[s] * g.q_dim() * 4) as u64;
        let kv_off = (row_start[s] * g.kv_dim() * 4) as u64;
        let n = sg.tokens.len() as i32;
        if n == 1 {
            if b.q8_rot {
                k.kv_store_q8_rot_row(&b.row_k, kv_off, &b.row_v, kv_off, &kc, &vc, 0, &b.q, q_off, hd, kv_heads, heads, sg.pos as i32).map_err(merr)?;
            } else if q8 {
                k.kv_store_q8_row(&b.row_k, kv_off, &b.row_v, kv_off, &kc, &vc, 0, hd, kv_heads, sg.pos as i32).map_err(merr)?;
            } else {
                k.kv_store_paged(b.kv_half, &b.row_k, kv_off, &b.row_v, kv_off, &kc, &vc, kv_dim, sg.pos as i32, 1).map_err(merr)?;
            }
        } else if b.q8_rot {
            k.kv_store_q8_rot_at(&b.row_k, kv_off, &b.row_v, kv_off, &kc, &vc, &b.q, q_off, hd, kv_heads, heads, sg.pos as i32, n).map_err(merr)?;
        } else if q8 {
            k.kv_store_q8_at(&b.row_k, kv_off, &b.row_v, kv_off, &kc, &vc, hd, kv_heads, sg.pos as i32, n).map_err(merr)?;
        } else {
            k.kv_store_paged(b.kv_half, &b.row_k, kv_off, &b.row_v, kv_off, &kc, &vc, kv_dim, sg.pos as i32, n).map_err(merr)?;
        }
    }
    k.end_independent();
    let scale = if b.q8_rot { g.scale / kv_q4::block(hd as usize) as f32 } else { g.scale };
    // longer segments first, one after the other
    for (s, sg) in segments.iter().enumerate() {
        let n = sg.tokens.len();
        if n == 1 {
            continue;
        }
        let sl = sg.slot.as_any().downcast_ref::<MetalSlot>().ok_or_else(|| Error::invalid("not a Metal slot"))?;
        let (kc, vc, _, _) = sl.keys_vals(layer);
        let (page_tbl, page_shift) = sl.page_of();
        k.page(page_tbl, page_shift);
        let q_off = (row_start[s] * g.q_dim() * 4) as u64;
        if gp.decode_attn && (n as i32) < k.cfg.flash_prefill_min {
            for t in 0..n {
                let qr = q_off + (t * g.q_dim() * 4) as u64;
                k.decode_attention(local_kv(kv_dtype), &b.q, qr, &kc, &vc, &b.flash_part, &b.att, qr, heads, kv_heads, hd, (sg.pos + t) as i32, b.ctx as i32, scale, stride, g.window, g.softcap).map_err(merr)?;
            }
        } else if gp.flash_prefill && (n as i32) >= k.cfg.flash_prefill_min {
            let keep = k.flash_prefill_kernel.clone();
            k.flash_prefill_kernel = gp.prefill_kernel.clone();
            let r = k.flash_prefill_at(local_kv(kv_dtype), hd, &b.q, q_off, &kc, &vc, &b.att, q_off, heads, kv_heads, sg.pos as i32, n as i32, scale, q_dim, stride, q_dim, g.window, g.softcap);
            k.flash_prefill_kernel = keep;
            r.map_err(merr)?;
        } else {
            let extra = AttnExtra { ext: gp.extra };
            k.attention_at(&gp.attn_kernel, gp.attn_group, &b.q, q_off, &kc, &vc, &b.att, q_off, &b.scores, heads, kv_heads, hd, hd, sg.pos as i32, b.ctx as i32, scale, q_dim, stride, stride, q_dim, g.window, g.softcap, n as i32, extra).map_err(merr)?;
        }
    }
    // single-token segments
    let mut singles: Vec<usize> = (0..m).filter(|&s| segments[s].tokens.len() == 1).collect();
    if !singles.is_empty() {
        if gp.decode_attn && !gp.special {
            for s in singles.drain(..) {
                let sg = &mut segments[s];
                let sl = sg.slot.as_any().downcast_ref::<MetalSlot>().unwrap();
                let (kc, vc, _, _) = sl.keys_vals(layer);
                let (page_tbl, page_shift) = sl.page_of();
                k.page(page_tbl, page_shift);
                let q_off = (row_start[s] * g.q_dim() * 4) as u64;
                k.decode_attention(local_kv(kv_dtype), &b.q, q_off, &kc, &vc, &b.flash_part, &b.att, q_off, heads, kv_heads, hd, sg.pos as i32, b.ctx as i32, scale, stride, g.window, g.softcap).map_err(merr)?;
            }
        } else {
            for (i, s) in singles.into_iter().enumerate() {
                let sg = &mut segments[s];
                let sl = sg.slot.as_any().downcast_ref::<MetalSlot>().unwrap();
                let (kc, vc, _, _) = sl.keys_vals(layer);
                let (page_tbl, page_shift) = sl.page_of();
                k.page(page_tbl, page_shift);
                k.row_scores((i as u64) * g.heads as u64 * b.ctx as u64 * 4);
                let q_off = (row_start[s] * g.q_dim() * 4) as u64;
                let extra = AttnExtra { ext: gp.extra };
                k.attention_row(&gp.attn_kernel, gp.attn_group, &b.q, q_off, &kc, &vc, &b.att, q_off, &b.scores, heads, kv_heads, hd, hd, sg.pos as i32, b.ctx as i32, scale, q_dim, stride, stride, q_dim, g.window, g.softcap, extra).map_err(merr)?;
            }
            k.row_scores(0);
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ pipelined greedy decoding

struct MetalPipe<'a> {
    backend: &'a MetalBackend,
    slot: &'a mut MetalSlot,
    ring: Buffer,
    submitted: u64,
    read: u64,
    open: bool,
    vocab: usize,
}

impl<'a> MetalPipe<'a> {
    fn new(backend: &'a MetalBackend, slot: &'a mut MetalSlot, vocab: usize) -> MetalPipe<'a> {
        // ring allocation needs the device lock; create ring in first submit instead? allocate now with lock.
        let ring = {
            let mut k = backend.k.lock().unwrap_or_else(|e| e.into_inner());
            k.scratch(4 * 4).expect("pipe ring")
        };
        MetalPipe { backend, slot, ring, submitted: 0, read: 0, open: false, vocab }
    }
}

impl GreedyPipe for MetalPipe<'_> {
    fn submit(&mut self, token: Option<u32>, pos: usize) -> Result<()> {
        let b = &self.backend.b;
        if pos >= b.ctx {
            return Err(Error::invalid(format!("position {pos} is past the context")));
        }
        let slot_n = (self.submitted % 4) as i32;
        if let Some(tok) = token {
            if self.submitted != self.read {
                return Err(Error::invalid("an explicit token while steps are in flight"));
            }
            self.ring.write_i32(slot_n as usize, &[tok as i32]);
        }
        self.slot.begin_write(pos, 1)?;
        let mut k = self.backend.k.lock().unwrap_or_else(|e| e.into_inner());
        if !self.open {
            k.begin().map_err(merr)?;
            self.open = true;
        }
        let out = (slot_n + 1) % 4;
        let mut ok = false;
        let result = (|| -> Result<()> {
            let key = {
                let kk = &*k;
                self.backend.step_key(kk, self.slot.id, true, pos as i32)
            };
            let replayable = self.backend.is_replayable() && self.backend.replay_flag_get();
            let body = |kk: &mut MetalKernels| -> crate::device::Result<()> {
                kk.embed_token(&b.embed, &b.embed_q, &self.ring, slot_n, &b.x, b.dim, b.embed_scale)?;
                encode_layers(kk, b, self.slot, 1, pos, false)?;
                kk.rmsnorm(&b.x, 0, &b.final_norm, &b.xb, 1, b.dim)?;
                kk.matmul(&b.lm_head, &b.lm_head_q, &b.xb, 0, &b.logits_buf, 0, 1, false, None, b.final_softcap, None)?;
                kk.argmax(&b.logits_buf, self.vocab as i32, &self.ring, out)
            };
            if replayable {
                let mut v = self.backend.replayable_vocab.lock().unwrap_or_else(|e| e.into_inner());
                if *v != Some(self.vocab) {
                    k.invalidate_programs();
                    *v = Some(self.vocab);
                }
                drop(v);
                let mut body = body;
                k.step(key, pos as i32, slot_n, out, &mut body).map_err(merr)?;
            } else {
                let mut body = body;
                body(&mut k).map_err(merr)?;
            }
            k.commit().map_err(merr)?;
            ok = true;
            Ok(())
        })();
        if !ok {
            k.abort();
            self.open = false;
            self.read = self.submitted;
        }
        result?;
        let _ = ok;
        self.submitted += 1;
        Ok(())
    }

    fn next(&mut self) -> Result<u32> {
        if self.read >= self.submitted {
            return Err(Error::invalid("no step in flight"));
        }
        let mut k = self.backend.k.lock().unwrap_or_else(|e| e.into_inner());
        k.metal.wait_pending((self.submitted - self.read - 1) as i32).map_err(merr)?;
        let t = self.ring.read_i32(((self.read + 1) % 4) as usize, 1)[0] as u32;
        self.read += 1;
        Ok(t)
    }

    fn pending(&self) -> usize {
        (self.submitted - self.read) as usize
    }

    fn drain(&mut self) -> Result<()> {
        if self.open {
            let mut k = self.backend.k.lock().unwrap_or_else(|e| e.into_inner());
            k.commit_and_wait().map_err(merr)?;
            self.open = false;
        }
        self.read = self.submitted;
        Ok(())
    }
}

// ------------------------------------------------------------------ snapshots

struct PagedSnapshot {
    snap: PagedSequence,
    storage: Arc<dyn KvStorage>,
    layers: usize,
    row_bytes: usize,
    n: usize,
}

impl StateSnapshot for PagedSnapshot {
    fn write(&self, out: &mut dyn Write) -> Result<()> {
        let row = self.row_bytes;
        let mut buf = vec![0u8; row];
        let st = self.storage.as_any().and_then(|a| a.downcast_ref::<MetalKvStorage>()).expect("Metal storage");
        let shift = self.snap.block_tokens().trailing_zeros() as usize;
        for l in 0..self.layers {
            for s in 0..self.n {
                let phys = ((self.snap.block(s >> shift) as usize) << shift) | (s & (self.snap.block_tokens() - 1));
                st.keys[l].read_bytes(phys * row, &mut buf);
                out.write_all(&buf)?;
                st.vals[l].read_bytes(phys * row, &mut buf);
                out.write_all(&buf)?;
            }
        }
        Ok(())
    }
}


// ------------------------------------------------------------------ MoE placement and CPU experts

fn qbytes(t: &QTensor) -> i64 {
    let mut n = t.data().len() as i64;
    if let Some(second) = t.second() {
        n += second.data().len() as i64;
    }
    n
}

fn java_float_array_hash(v: &[f32]) -> i32 {
    let mut h = 1i32;
    for x in v {
        h = h.wrapping_mul(31).wrapping_add(x.to_bits() as i32);
    }
    h
}

fn moe_model_key(weights: &ModelWeights, dec: &Decoder) -> String {
    let mut router: i32 = 0;
    for l in 0..dec.core.layers {
        if let Mlp::Moe(_) = &dec.layers[l].mlp {
            let lw = weights.decoder_layer(l);
            if let MlpWeights::Moe(mw) = &lw.mlp {
                router = java_float_array_hash(&mw.router);
            }
            break;
        }
    }
    format!("{} | {} bytes | router {:x}", weights.arch, weights.byte_size(), router as u32)
}

fn later_uploads(dec: &Decoder) -> i64 {
    let c = &dec.core;
    let mut b: i64 = 0;
    for l in 0..c.layers {
        b += 7 * c.dim as i64 * 4;
        if let Mlp::Moe(m) = &dec.layers[l].mlp {
            b += m.experts as i64 * (c.dim as i64 + 1) * 4;
        }
    }
    b
}

fn working_set(k: &MetalKernels) -> i64 {
    if let Ok(s) = std::env::var("JLLM_METAL_WORKING_SET_GB")
        && let Ok(gb) = s.trim().parse::<f64>()
        && gb > 0.0
    {
        return (gb * 1e9) as i64;
    }
    k.metal.recommended_working_set() as i64
}

fn build_moe_runtime(
    weights: &ModelWeights,
    dec: &Decoder,
    split: &MoeSplit,
    k: &mut MetalKernels,
    max_batch: usize,
    tier: Option<&KvTierConfig>,
) -> Result<MoeRuntime> {
    if split.layers < crate::moe_split::AUTO || split.threads < 1 || split.backends < 1 {
        return Err(Error::invalid(format!(
            "bad MoE split {} layers, {} threads, {} backends",
            split.layers, split.threads, split.backends
        )));
    }
    let layers = dec.core.layers;
    let dim = dec.core.dim;
    let mut per_expert = vec![0i64; layers];
    let mut experts = vec![0i32; layers];
    let mut top_k = vec![0i32; layers];
    for l in 0..layers {
        if let Mlp::Moe(m) = &dec.layers[l].mlp {
            let mw = match &weights.decoder_layer(l).mlp {
                MlpWeights::Moe(mw) => mw,
                _ => continue,
            };
            let total = qbytes(&mw.exp_gate_up) + qbytes(&mw.exp_down);
            per_expert[l] = total / m.experts.max(1) as i64;
            experts[l] = m.experts as i32;
            top_k[l] = m.top_k as i32;
        }
    }
    let model_key = moe_model_key(weights, dec);
    let dir = std::env::var_os("JLLM_METAL_EXPERT_STATS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(ep::default_stats_dir);
    let stats_file = ep::stats_file(&dir, &model_key);
    let hot_experts = std::env::var("JLLM_METAL_HOT_EXPERTS").map_or(true, |v| v != "false");
    let costs = ep::Costs::default();
    let planner_experts = tier.is_some_and(|t| t.plan)
        && dec.any_moe()
        && split.layers == crate::moe_split::AUTO
        && split.cold.is_none();
    let cold = if let Some(explicit) = &split.cold {
        let mut cold = vec![None; layers];
        for l in 0..layers {
            if per_expert[l] > 0 {
                let row = match explicit.get(l).and_then(|r| r.as_ref()) {
                    Some(r) => r.clone(),
                    None => vec![false; experts[l] as usize],
                };
                cold[l] = Some(row);
            }
        }
        cold
    } else if split.layers == crate::moe_split::AUTO {
        let need = weights.byte_size() as i64
            + split.backends as i64 * (k.metal.allocated_bytes() as i64 + later_uploads(dec))
            - working_set(k);
        let usage = if need > 0 && hot_experts {
            ep::load(&stats_file, layers, &model_key)
        } else {
            None
        };
        ep::plan(&costs, need, &per_expert, &experts, &top_k, usage.as_deref())
    } else {
        ep::last_layers(split.layers, &per_expert, &experts)
    };
    let mut cpu_layers = 0usize;
    let mut any_cold = false;
    for l in 0..layers {
        let mut n = 0usize;
        if let Some(row) = &cold[l] {
            for e in 0..experts[l] as usize {
                if row.get(e).copied().unwrap_or(false) {
                    n += 1;
                }
            }
        }
        cpu_layers += usize::from(n > 0);
        any_cold |= n > 0;
    }
    let stats_on = any_cold || planner_experts;
    let mut host_counts: Vec<Option<Vec<i64>>> = vec![None; layers];
    if stats_on {
        for l in 0..layers {
            if cold[l].is_some() && per_expert[l] > 0 {
                host_counts[l] = Some(vec![0; experts[l] as usize]);
            }
        }
    }
    let cpu = if stats_on {
        let pool = Arc::new(ThreadPool::new(split.threads));
        let mm = CpuMatmul::new(pool, split.int8_activations, false);
        let scratch = MoeScratch::new(
            max_batch,
            dec.max_top_k().max(1),
            dec.max_experts().max(1),
            dec.max_moe_dim().max(1),
            dim,
        );
        Some(CpuState {
            mm,
            scratch,
            xb: vec![0.0; max_batch * dim],
            y: vec![0.0; max_batch * dim],
            assign: vec![-1; max_batch * dec.max_top_k().max(1)],
            weight: vec![0.0; max_batch * dec.max_top_k().max(1)],
        })
    } else {
        None
    };
    Ok(MoeRuntime {
        cold,
        cpu_layers,
        stats_on,
        model_key,
        stats_file: Some(stats_file),
        steps: AtomicU64::new(0),
        count_step: AtomicBool::new(false),
        state: Mutex::new(MoeState { cpu, host_counts }),
    })
}

fn hot_rows(all: &[f32], per: usize, cold: &[bool]) -> Vec<f32> {
    let hot = cold.iter().filter(|&&b| !b).count();
    let mut out = Vec::with_capacity(hot * per);
    for (e, &is_cold) in cold.iter().enumerate() {
        if !is_cold {
            out.extend_from_slice(&all[e * per..(e + 1) * per]);
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn moe_route(
    k: &mut MetalKernels,
    b: &ModelBuffers,
    mp: &MoePlan,
    l: usize,
    n: usize,
    counted: bool,
) -> crate::device::Result<()> {
    let dim = b.dim;
    let e = mp.spec.experts as i32;
    let top_k = mp.spec.top_k as i32;
    let assign = b.assign.expect("assign");
    let rw = b.route_weight.expect("route_weight");
    let (map, gassign, counts) = if counted {
        (mp.map.as_ref(), mp.gassign.as_ref(), mp.counts.as_ref())
    } else {
        (None, None, None)
    };
    let x = b.x;
    let xb = b.xb;
    if k.cfg.fuse {
        match &mp.spec.router {
            Router::Softmax => {
                k.router_norm(&x, &mp.ffn_norm, &xb, &mp.router, &assign, &rw, e, dim, top_k, mp.spec.norm_top_k, map, gassign, counts, n as i32)?;
            }
            Router::TopLogits { sigmoid, .. } => {
                let method = if mp.router_bias.is_some() { 3 } else { 0 };
                k.router_ds_norm(&x, &mp.ffn_norm, &xb, &mp.router, &assign, &rw, mp.router_bias.as_ref(), e, dim, top_k, !sigmoid, 1, 1, *sigmoid, method, false, 1.0, map, gassign, counts, n as i32)?;
            }
            Router::DeepSeek(r) => {
                let method = match r.top_k {
                    TopK::Greedy => 0,
                    TopK::GroupLimitedGreedy => 1,
                    TopK::NoauxTc => 2,
                };
                k.router_ds_norm(&x, &mp.ffn_norm, &xb, &mp.router, &assign, &rw, mp.router_bias.as_ref(), e, dim, top_k, mp.spec.norm_top_k, r.n_group, r.topk_group, r.sigmoid, method, r.scale_always, r.routed_scale as f32, map, gassign, counts, n as i32)?;
            }
        }
    } else {
        k.rmsnorm(&x, 0, &mp.ffn_norm, &xb, n as i32, dim)?;
        match &mp.spec.router {
            Router::Softmax => {
                k.router(&xb, &mp.router, &assign, &rw, e, dim, top_k, mp.spec.norm_top_k, map, gassign, counts, n as i32)?;
            }
            Router::TopLogits { sigmoid, .. } => {
                let method = if mp.router_bias.is_some() { 3 } else { 0 };
                k.router_ds(&xb, &mp.router, &assign, &rw, mp.router_bias.as_ref(), e, dim, top_k, !sigmoid, 1, 1, *sigmoid, method, false, 1.0, map, gassign, counts, n as i32)?;
            }
            Router::DeepSeek(r) => {
                let method = match r.top_k {
                    TopK::Greedy => 0,
                    TopK::GroupLimitedGreedy => 1,
                    TopK::NoauxTc => 2,
                };
                k.router_ds(&xb, &mp.router, &assign, &rw, mp.router_bias.as_ref(), e, dim, top_k, mp.spec.norm_top_k, r.n_group, r.topk_group, r.sigmoid, method, r.scale_always, r.routed_scale as f32, map, gassign, counts, n as i32)?;
            }
        }
    }
    let _ = l;
    Ok(())
}

fn moe_gpu_routed(k: &mut MetalKernels, b: &ModelBuffers, mp: &MoePlan, slot_experts: Buffer, n: usize) -> crate::device::Result<()> {
    let dim = b.dim;
    let top_k = mp.spec.top_k;
    let moe_dim = mp.spec.moe_dim;
    let xb = b.xb;
    let x = b.x;
    let rw = b.route_weight.expect("route_weight");
    let hidden = b.moe_hidden.expect("moe_hidden");
    if k.moe_grouped_fits(n as i32) {
        let order = b.moe_order.expect("moe_order");
        let tiles = b.moe_tiles.expect("moe_tiles");
        let out = b.moe_out.expect("moe_out");
        k.moe_grouped(
            &mp.gate_up,
            mp.b_gate_up.as_ref().expect("gpu experts"),
            &mp.down,
            mp.b_down.as_ref().expect("gpu experts"),
            &xb,
            &slot_experts,
            &rw,
            &order,
            &tiles,
            &hidden,
            &out,
            &x,
            mp.gpu_experts as i32,
            moe_dim as i32,
            dim,
            top_k as i32,
            n as i32,
            &mp.math,
        )
    } else {
        k.moe_up(
            &mp.gate_up,
            mp.b_gate_up.as_ref().expect("gpu experts"),
            &xb,
            &slot_experts,
            &hidden,
            moe_dim as i32,
            top_k as i32,
            n as i32,
            &mp.math,
            Some(&rw),
        )?;
        k.moe_down(
            &mp.down,
            mp.b_down.as_ref().expect("gpu experts"),
            &hidden,
            &slot_experts,
            &rw,
            &x,
            dim,
            top_k as i32,
            n as i32,
            &mp.math,
        )
    }
}

fn moe_shared(k: &mut MetalKernels, b: &ModelBuffers, mp: &MoePlan, n: usize) -> crate::device::Result<()> {
    if let Some(sh) = &mp.weights.shared {
        let hidden = b.hidden;
        let xb = b.xb;
        let x = b.x;
        k.swiglu(&sh.gate_up, mp.shared_gate_up.as_ref().expect("shared gate_up"), &xb, None, &hidden, false, n as i32)?;
        k.matmul(&sh.down, mp.shared_down.as_ref().expect("shared down"), &hidden, 0, &x, 0, n as i32, true, None, 0.0, None)?;
    }
    Ok(())
}

fn moe_cpu_routed(
    b: &ModelBuffers,
    mp: &MoePlan,
    l: usize,
    n: usize,
    cold: Option<&[bool]>,
    host_count: bool,
) -> Result<Option<Vec<f32>>> {
    let dim = b.dim as usize;
    let top_k = mp.spec.top_k;
    let slots = n * top_k;
    let assign_buf = b.assign.expect("assign");
    let rw_buf = b.route_weight.expect("route_weight");
    let mut a = assign_buf.read_i32(0, slots);
    let w = rw_buf.read_f32(0, slots);
    let xb = b.xb.read_f32(0, n * dim);
    let rt = &b.moe;
    let mut state = rt.state.lock().unwrap_or_else(|e| e.into_inner());
    if host_count && let Some(Some(hc)) = state.host_counts.get_mut(l) {
        for &e in &a {
            if e >= 0 {
                hc[e as usize] += 1;
            }
        }
    }
    let mut any = cold.is_none();
    if let Some(cold) = cold {
        for v in &mut a {
            let e = *v;
            if e >= 0 && cold.get(e as usize).copied().unwrap_or(false) {
                any = true;
            } else {
                *v = -1;
            }
        }
    }
    if !any {
        return Ok(None);
    }
    let cpu = state.cpu.as_mut().expect("CPU expert state");
    cpu.assign[..slots].copy_from_slice(&a);
    cpu.weight[..slots].copy_from_slice(&w);
    cpu.xb[..n * dim].copy_from_slice(&xb);
    cpu.y[..n * dim].fill(0.0);
    let CpuState { mm, scratch, xb: sxb, y, assign, weight, .. } = cpu;
    scratch.assign[..slots].copy_from_slice(assign);
    scratch.route_weight[..slots].copy_from_slice(weight);
    if n > 1 {
        cpu_moe_batched(mm, scratch, &mp.weights, &mp.spec.spec, mp.spec.experts, top_k, mp.spec.moe_dim, n, dim, &sxb[..n * dim], &mut y[..n * dim]);
    } else {
        cpu_moe_token(mm, scratch, &mp.weights, &mp.spec.spec, top_k, mp.spec.moe_dim, 0, dim, &sxb[..dim], &mut y[..dim]);
    }
    Ok(Some(y[..n * dim].to_vec()))
}

fn moe_add_to_x(b: &ModelBuffers, n: usize, y: &[f32]) {
    let dim = b.dim as usize;
    let mut x = b.x.read_f32(0, n * dim);
    for i in 0..n * dim {
        x[i] += y[i];
    }
    b.x.write_f32(0, &x);
}

fn moe_step(k: &mut MetalKernels, b: &ModelBuffers, mp: &MoePlan, l: usize, n: usize) -> crate::device::Result<()> {
    let rt = &b.moe;
    let counted = mp.counts.is_some()
        && if mp.cold.is_some() {
            !mp.all_cold
        } else {
            rt.count_step.load(Ordering::Relaxed)
        };
    moe_route(k, b, mp, l, n, counted)?;
    if mp.all_cold {
        let has_shared = mp.weights.shared.is_some();
        if has_shared && k.metal.can_wait_pending() {
            k.commit()?;
            moe_shared(k, b, mp, n)?;
            k.commit()?;
            k.metal.wait_pending(1)?;
            let y = moe_cpu_routed(b, mp, l, n, None, true).map_err(metal_usage)?;
            k.commit_and_wait()?;
            if let Some(y) = y {
                moe_add_to_x(b, n, &y);
            }
            k.begin()?;
        } else {
            k.commit_and_wait()?;
            let y = moe_cpu_routed(b, mp, l, n, None, true).map_err(metal_usage)?;
            if let Some(y) = y {
                moe_add_to_x(b, n, &y);
            }
            k.begin()?;
            moe_shared(k, b, mp, n)?;
        }
        return Ok(());
    }
    if let Some(cold) = mp.cold.clone() {
        let gassign = mp.gassign.expect("gassign for a split layer");
        if k.metal.can_wait_pending() {
            k.commit()?;
            moe_gpu_routed(k, b, mp, gassign, n)?;
            moe_shared(k, b, mp, n)?;
            k.commit()?;
            k.metal.wait_pending(1)?;
            let y = moe_cpu_routed(b, mp, l, n, Some(&cold), false).map_err(metal_usage)?;
            if let Some(y) = y {
                k.commit_and_wait()?;
                moe_add_to_x(b, n, &y);
                k.begin()?;
            }
        } else {
            k.commit_and_wait()?;
            let y = moe_cpu_routed(b, mp, l, n, Some(&cold), false).map_err(metal_usage)?;
            if let Some(y) = y {
                moe_add_to_x(b, n, &y);
            }
            k.begin()?;
            moe_gpu_routed(k, b, mp, gassign, n)?;
            moe_shared(k, b, mp, n)?;
        }
        return Ok(());
    }
    let assign = b.assign.expect("assign");
    moe_gpu_routed(k, b, mp, assign, n)?;
    moe_shared(k, b, mp, n)?;
    Ok(())
}

fn metal_usage(e: Error) -> crate::device::MetalError {
    crate::device::MetalError::Usage(e.to_string())
}

impl MetalBackend {
    /// Adds the expert picks counted since the last save to the statistics file and resets the counters (Java
    /// `saveExpertStats`). Called at close (Drop).
    pub fn save_expert_stats(&self, background: bool) {
        let rt = &self.b.moe;
        if !rt.stats_on {
            return;
        }
        let mut delta: Vec<Option<Vec<i64>>> = vec![None; self.b.layers];
        let mut any = false;
        {
            let mut state = rt.state.lock().unwrap_or_else(|e| e.into_inner());
            for (l, (plan, host_slot)) in self.b.plans.iter().zip(state.host_counts.iter_mut()).enumerate() {
                if let FfnPlan::Moe(mp) = &plan.ffn
                    && let Some(c) = mp.counts
                {
                    let e = mp.spec.experts;
                    let cs = c.read_i32(0, e);
                    let mut d = match host_slot.as_mut() {
                        Some(hc) => {
                            let d = hc.clone();
                            hc.fill(0);
                            d
                        }
                        None => vec![0; e],
                    };
                    for i in 0..e {
                        d[i] += cs[i] as u32 as i64;
                    }
                    c.write_i32(0, &vec![0; e]);
                    for v in &d {
                        any |= *v != 0;
                    }
                    delta[l] = Some(d);
                }
            }
        }
        if any && let Some(file) = &rt.stats_file {
            if background {
                ep::add_later(file.clone(), rt.model_key.clone(), delta);
            } else {
                ep::add(file, &rt.model_key, &delta);
            }
        }
    }
}

impl Drop for MetalBackend {
    fn drop(&mut self) {
        self.save_expert_stats(false);
    }
}
