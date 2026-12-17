//! The kernel-side half of the Metal backends: owns the [`Metal`] context, the dispatch argument scratch and a writer
//! per kernel of `kernels.metal` (buffers, parameter struct, grid).
//!
//! Port of `metal/MetalKernels.java`. `MetalBackend` and friends (work package X3) own the model's buffers and
//! orchestrate the forward pass by calling these writers; nothing else touches parameter layouts, so each kernel's
//! struct has exactly one writer here. Kernels are looked up by name at dispatch time (`Metal::pipeline` memoizes and
//! compiles on first use), so only the variants a model runs are built.
//!
//! This file is the infrastructure (config, binding, dispatch, decode replay, concurrent groups, kernel-name and grid
//! helpers); the per-kernel writers are in [`writers`].
//!
//! What differs from Java: the tunables that were `-Djllm.metal.*` system properties live in [`KernelConfig`] (the
//! settings layer fills it later); `QTensor` is the one of `jllm-formats`; `KvDtype`, `KvSparse`, [`MlaDims`] and
//! [`MoeMath`] are small local types because `jllm-kv` / `jllm-model` are not dependencies of this crate yet (X3 swaps
//! them for the shared ones); the writers return `Result` because a kernel name can be missing from the library; and
//! the decode-replay body is a closure that receives `&mut MetalKernels`.

#![allow(clippy::too_many_arguments)]

mod writers;

use crate::constants::*;
use crate::device::{BufHandle, MetalError, Result};
use crate::metal::{Buffer, Metal};
use crate::params::DispatchParam;
use crate::program::{DecodeProgram, PatchKind, VARS, Var};
use jllm_formats::{Bytes, QTensor, QType};
use std::collections::{HashMap, HashSet};

/// Simdgroups (= rows) per matmul threadgroup.
pub const SG_PER_TG: i32 = MM_THREADS / 32;
/// Static threadgroup memory of the `*_norm` matmul kernels (their `threadgroup float buf[8]`).
pub const NORM_STATIC_TG_BYTES: i32 = 32;
/// Length bound to the matmul kernels' `[[threadgroup(0)]]` argument when the instantiation does not use it: the plain
/// (non-NORM) variants still declare the argument, and Metal requires every declared threadgroup argument to have a
/// length set before the dispatch.
pub const UNUSED_TG_BYTES: i32 = 16;
const MAX_BUFS: usize = 16; // matmul3 binds 14 buffers
/// Blocks one `sparse_score` threadgroup scores (four simdgroups, two blocks each).
pub const SPARSE_PER_GROUP: i32 = 8;
/// Gated DeltaNet conv state width per `gdn_rule` threadgroup and the widest key head.
pub const GDN_COLS: i32 = 4;
pub const GDN_MAX_KEY_DIM: i32 = 32 * 8;
pub const GDN_MAX_CONV: i32 = 8;
const MAX_PROGRAMS: usize = 8;
/// Positions per group of the q4 cache's scales (`KvQ4.GROUP`).
/// Values per scale of the q4 KV cache (`KvQ4.GROUP`).
pub const Q4_GROUP: i32 = 32;

/// Element type of the KV cache (the same variants as `jllm_kv::KvDtype`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvDtype {
    F32,
    F16,
    Q8,
    Q4,
}

impl KvDtype {
    fn bytes(self) -> i64 {
        match self {
            KvDtype::F32 => 4,
            KvDtype::F16 => 2,
            KvDtype::Q8 | KvDtype::Q4 => 1,
        }
    }

    /// Bytes of one position's row of `heads` heads, `width` values in all: the values, then for q8 one f32 scale per
    /// head; q4: nibbles, then one half scale per group of 32. Also the row stride of the Metal caches.
    pub fn row_bytes(self, width: i32, heads: i32) -> i64 {
        if self == KvDtype::Q4 {
            return (width / 2 + 2 * (width / Q4_GROUP)) as i64;
        }
        width as i64 * self.bytes() + if self == KvDtype::Q8 { 4 * heads as i64 } else { 0 }
    }

    /// Suffix of the attention / cache-store instantiations: none (f32), `_h`, `_q8`, `_q4`.
    pub fn suffix(self) -> &'static str {
        match self {
            KvDtype::F32 => "",
            KvDtype::F16 => "_h",
            KvDtype::Q8 => "_q8",
            KvDtype::Q4 => "_q4",
        }
    }
}

/// Sparse decode attention settings (`model/KvSparse.java`, docs/27).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvSparse {
    pub enabled: bool,
    pub blocks: i32,
    pub sink_tokens: i32,
    pub window_tokens: i32,
    pub dense_layers: i32,
}

impl KvSparse {
    pub fn sink_blocks(&self, block_tokens: i32) -> i32 {
        (self.sink_tokens + block_tokens - 1) / block_tokens
    }
    pub fn window_blocks(&self, block_tokens: i32) -> i32 {
        ((self.window_tokens + block_tokens - 1) / block_tokens).max(1)
    }
    /// Blocks one decode step attends when the context is longer than this: sinks + window + `blocks`.
    pub fn budget(&self, block_tokens: i32) -> i32 {
        self.sink_blocks(block_tokens) + self.window_blocks(block_tokens) + self.blocks
    }
}

/// The widths of a DeepSeek MLA layer the latent-cache kernels need (`Attention.Mla`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlaDims {
    pub heads: i32,
    pub kv_lora_rank: i32,
    pub nope: i32,
    pub rope: i32,
    pub v_dim: i32,
}

/// What gpt-oss and Llama 4 add to `attention_t`, as the constant buffer(5) of a layer (`ext` in kernels.metal).
#[derive(Clone, Copy, Debug, Default)]
pub struct AttnExtra {
    pub ext: Option<Buffer>,
}

impl AttnExtra {
    pub const NONE: AttnExtra = AttnExtra { ext: None };

    /// The words of the constant buffer: the chunk length of chunked attention (0 = none), whether the layer has sinks,
    /// the temperature tuning of the queries (0 = off) and the per-head sink logits. Ints are stored as their bits.
    pub fn words(chunk: i32, sinks: Option<&[f32]>, temp_floor: i32, temp_scale: f32) -> Vec<f32> {
        let mut w = vec![0f32; 4 + sinks.map_or(0, |s| s.len())];
        w[0] = f32::from_bits(chunk as u32);
        w[1] = f32::from_bits(sinks.is_some() as u32);
        w[2] = f32::from_bits(temp_floor as u32);
        w[3] = temp_scale;
        if let Some(s) = sinks {
            w[4..].copy_from_slice(s);
        }
        w
    }
}

/// The arithmetic of the experts beyond the plain SwiGLU weighted at the output (`MoeXParams`): the flags, the clamp,
/// the gate/up and down bias buffers (gpt-oss) and the routing weight on the input (Llama 4).
#[derive(Clone, Copy, Debug, Default)]
pub struct MoeMath {
    pub flags: i32,
    pub limit: f32,
    pub alpha: f32,
    pub gub: Option<Buffer>,
    pub dnb: Option<Buffer>,
}

impl MoeMath {
    pub const NONE: MoeMath = MoeMath { flags: 0, limit: 0.0, alpha: 0.0, gub: None, dnb: None };

    /// `MoeMath.of(ExpertSpec, gub, dnb)`: flags bit 0 = clamped, 1 = bias, 2 = weight on the input.
    pub fn of(clamped: bool, bias: bool, weight_input: bool, limit: f32, alpha: f32, gub: Option<Buffer>, dnb: Option<Buffer>) -> MoeMath {
        MoeMath { flags: clamped as i32 | (bias as i32) << 1 | (weight_input as i32) << 2, limit, alpha, gub, dnb }
    }
}

/// The recent window of one layer of a q4 cache (`backend.kv-q4-recent`): `cap` half rows of rotated K and of V
/// (`[cap][kvDim]`) and the position each slot holds (`int[cap]`, -1 none).
#[derive(Clone, Copy, Debug)]
pub struct Q4Ring {
    pub k: Buffer,
    pub v: Buffer,
    pub tags: Buffer,
    pub recent: i32,
    pub cap: i32,
}

/// Which form of the simdgroup-matrix prefill matmuls runs (`jllm.metal.hmma`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HmmaMode {
    /// Per matrix shape, as the tuner decided on this device (the f32 `*_mma` kernels for a shape it did not check).
    Auto,
    /// The half-weight `*_hmma` kernels everywhere (exact formats only unless `hmma_kquants`).
    On,
    /// Never.
    Off,
}

/// The MMA prefill families whose two forms (`<family>_mma`, `<family>_hmma`) are chosen per shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmaFamily {
    Matmul,
    Matmul3,
    Swiglu,
    MoeUp,
    MoeDown,
}

impl MmaFamily {
    fn key_name(self) -> &'static str {
        match self {
            MmaFamily::Matmul => "MATMUL",
            MmaFamily::Matmul3 => "MATMUL3",
            MmaFamily::Swiglu => "SWIGLU",
            MmaFamily::MoeUp => "MOE_UP",
            MmaFamily::MoeDown => "MOE_DOWN",
        }
    }
}

/// The tunables of the Java class (system properties `jllm.metal.*`), with the Java defaults. The settings layer
/// (`jllm-base`) will fill them from the `backend.metal.*` keys when the Metal backend is wired up (X3 / L1).
#[derive(Clone, Debug)]
pub struct KernelConfig {
    /// `prefillMinTokens`: chunks of at least this many tokens use the tiled prefill matmuls.
    pub prefill_min_tokens: i32,
    /// `mmaPrefill`: the simdgroup-matrix (8x8 MMA) prefill matmuls.
    pub mma_prefill: bool,
    /// `mmaMinTokens`.
    pub mma_min_tokens: i32,
    /// `hmma`.
    pub hmma: HmmaMode,
    /// `hmmaKQuants`: also run the lossy half-rounded `*_hmma` kernels (the K-quants and the newer GGUF types).
    pub hmma_kquants: bool,
    /// `flashPrefillMin`.
    pub flash_prefill_min: i32,
    /// `flashMinLen`: a decode step over at least this many cached positions may use flash decoding.
    pub flash_min_len: i32,
    /// `flashChunk`: keys per flash-decoding split.
    pub flash_chunk: i32,
    /// `flashSplits` (at most `FLASH_MAX_SPLITS`).
    pub flash_splits: i32,
    /// `decChunk`: keys per attention_dec simdgroup (a split).
    pub dec_chunk: i32,
    /// `decMaxSplits` (at most `FLASH_MAX_SPLITS`).
    pub dec_max_splits: i32,
    /// `decWide` (false: the `_h4` 8-byte-load form for half caches).
    pub dec_wide: bool,
    /// `decGroup`: query heads per attention_dec threadgroup; 0 = automatic.
    pub dec_group: i32,
    /// `replay`: record a decode step once per shape and replay it with `jm_run`.
    pub replay: bool,
    /// `replayVerify=all`: compare every replayed step with a fresh recording (tests; slow).
    pub replay_verify_all: bool,
    /// `fuse`: decode-path fusions (read by the backends, not here).
    pub fuse: bool,
    /// `concurrent`: `false`, `true`, `auto`, `batch`, `barriers`, `resources`, `unsafe`.
    pub concurrent: String,
    /// `mvRows`: output rows per simdgroup of the decode matmul kernels (0, 1, 2 or 4).
    pub mv_rows: i32,
    /// `mvThreads`.
    pub mv_threads: i32,
    /// `moeMma`: expert-grouped MoE for chunks of at least `moe_mma_min` tokens.
    pub moe_mma: bool,
    pub moe_mma_min: i32,
    /// `KvQ4.ROTATE`: Hadamard rotation of the q4 cache.
    pub q4_rotate: bool,
    /// `commitLayers`: layers per command buffer (read by the backends).
    pub commit_layers: i32,
}

impl Default for KernelConfig {
    fn default() -> KernelConfig {
        KernelConfig {
            prefill_min_tokens: 8,
            mma_prefill: true,
            mma_min_tokens: 32,
            hmma: HmmaMode::Auto,
            hmma_kquants: false,
            flash_prefill_min: 16,
            flash_min_len: 512,
            flash_chunk: 128,
            flash_splits: 32,
            dec_chunk: 32,
            dec_max_splits: 24,
            dec_wide: true,
            dec_group: 0,
            replay: true,
            replay_verify_all: false,
            fuse: true,
            concurrent: "false".into(),
            mv_rows: 4,
            mv_threads: MM_THREADS,
            moe_mma: true,
            moe_mma_min: 16,
            q4_rotate: true,
            commit_layers: 8,
        }
    }
}

impl KernelConfig {
    fn validate(&self) -> Result<()> {
        if !matches!(self.mv_rows, 0 | 1 | 2 | 4) {
            return Err(MetalError::Usage(format!("jllm.metal.mvRows must be 0, 1, 2 or 4, got {}", self.mv_rows)));
        }
        concurrent_mode(&self.concurrent).map(|_| ())
    }
}

/// `jllm.metal.concurrent` -> the native mode (see `Metal::concurrent`).
pub fn concurrent_mode(v: &str) -> Result<i32> {
    Ok(match v {
        "true" => 1,
        "barriers" => 2,
        "unsafe" => 3, // no barriers at all: wrong results, for timing the upper bound only
        "resources" => 1 | 4,
        "false" | "auto" | "batch" => 0, // (batch: serial, except in the passes of batched decoding)
        _ => {
            return Err(MetalError::Usage(format!(
                "jllm.metal.concurrent={v}: expected false, true, auto, batch, barriers, resources or unsafe"
            )));
        }
    })
}

/// Formats whose `*_hmma` kernels are exact: an integer times one f32 scale per 32-weight block.
pub fn hmma_exact(t: QType) -> bool {
    matches!(t, QType::Q4_0 | QType::Q8_0 | QType::Q4_0G | QType::Q8_0G)
}

/// Formats whose tiled prefill kernels (`matmul_pf` and its fused forms, chunks of `prefill_min_tokens` to
/// `mma_min_tokens` tokens) are 3 - 4x slower than the matrix-unit ones even for those short chunks (measured with
/// `GgufMetalBench`: Q4_K, Q5_K, Q5_0 and Q3_K): they use the matrix units from 8 tokens on.
pub fn tiled_is_slow(t: QType) -> bool {
    matches!(t, QType::Q4_K | QType::Q5_K | QType::Q5_0 | QType::Q3_K)
}

/// Kernel name `base_<qt><suffix>` for a tensor's quantization type (q4 / q8 / q2k / q6k, and q4g / q8g / q4k / q5k /
/// q41 / q50 / q51 / q3k / iq4nl / iq4xs / mxfp4 / f16w / bf16w for GGUF tensors).
pub fn kernel_name(base: &str, t: QType, suffix: &str) -> String {
    let qt = match t {
        QType::Q4_0 => "q4",
        QType::Q8_0 => "q8",
        QType::Q2_K => "q2k",
        QType::Q4_0G => "q4g",
        QType::Q8_0G => "q8g",
        QType::Q4_K => "q4k",
        QType::Q5_K => "q5k",
        QType::Q6_K => "q6k",
        QType::Q4_1 => "q41",
        QType::Q5_0 => "q50",
        QType::Q5_1 => "q51",
        QType::Q3_K => "q3k",
        QType::IQ4_NL => "iq4nl",
        QType::IQ4_XS => "iq4xs",
        QType::MXFP4 => "mxfp4",
        QType::F16 => "f16w",
        QType::BF16 => "bf16w",
    };
    format!("{base}_{qt}{suffix}")
}

/// `attention_split` keeps its per-thread arrays and threadgroup buffers 256 wide; the 512-wide heads have their own
/// instantiations.
pub fn split_suffix(head_dim: i32) -> &'static str {
    if head_dim > 256 { "_d512" } else { "" }
}

/// Whether `attention_fa` exists for this head width.
pub fn flash_prefill_fits(head_dim: i32) -> bool {
    matches!(head_dim, 64 | 128 | 256 | 512)
}

/// Whether `attention_dec` exists for this head width.
pub fn decode_attention_fits(head_dim: i32) -> bool {
    matches!(head_dim, 64 | 128 | 256 | 512)
}

/// Query heads per attention_dec threadgroup: they share each K/V row; bounded by the registers (o and q per head).
/// `cfg_dec_group` is `KernelConfig::dec_group` (0 = automatic).
pub fn dec_group_for(cfg_dec_group: i32, n_heads: i32, n_kv_heads: i32, head_dim: i32) -> i32 {
    if head_dim == 512 {
        return 1; // only the G = 1 d512 decode instantiations exist
    }
    let ratio = n_heads / n_kv_heads;
    let max = if cfg_dec_group > 0 { cfg_dec_group } else if head_dim <= 64 { 4 } else { 2 };
    let mut g = 1;
    while g * 2 <= max && ratio % (g * 2) == 0 {
        g *= 2;
    }
    g
}

/// Tiles of up to `MMA_BT` slots of one expert that a chunk can need: whole tiles plus one partial per expert.
pub fn moe_max_tiles(slots: i32, experts: i32) -> i32 {
    slots / MMA_BT + experts.min(slots) + 1
}

fn mma_grid(rows: i32, per_tg: i32) -> i32 {
    (rows + per_tg - 1) / per_tg
}
fn mma_tiles(n: i32) -> i32 {
    (n + MMA_BT - 1) / MMA_BT
}
fn pf_tiles(n: i32) -> i32 {
    (n + PF_TOKS - 1) / PF_TOKS
}
fn row_grid(rows: i32) -> i32 {
    (rows + SG_PER_TG - 1) / SG_PER_TG
}
fn tok_tiles(n: i32) -> i32 {
    (n + TOK_TILE - 1) / TOK_TILE
}
/// Threadgroups along the row axis for the tiled prefill matmuls (`PF_ROWS` rows per simdgroup).
fn pf_grid(rows: i32) -> i32 {
    (rows + SG_PER_TG * PF_ROWS - 1) / (SG_PER_TG * PF_ROWS)
}
/// Threadgroups of `CHANNEL_THREADS` covering one thread per channel.
fn channel_grid(channels: i32) -> i32 {
    (channels + CHANNEL_THREADS - 1) / CHANNEL_THREADS
}
/// Dynamic threadgroup memory for the normalised input row of the `*_norm` kernels (a dummy length otherwise).
fn norm_tg_mem(norm: Option<&Buffer>, cols: i32) -> i32 {
    if norm.is_some() { cols * 4 } else { UNUSED_TG_BYTES }
}
/// Offset of the f32 scale region to bind as buffer(1); Q2_K / Q6_K keep their scales inside the blocks (unused binding).
fn scale_off(t: &QTensor) -> u64 {
    if t.qtype().scale_bytes() == 0 { 0 } else { t.scales_offset() as u64 }
}

fn flag(b: bool) -> i32 {
    b as i32
}

/// The program being recorded and the step variables it is recorded for.
struct Recording {
    prog: DecodeProgram,
    vars: [i32; VARS],
}

/// Key of a MMA family / format / shape in [`MetalKernels::hmma_choice`] (Java `hmmaKey`).
pub fn hmma_key(f: MmaFamily, t: QType, rows: i32, cols: i32) -> String {
    format!("{}|{}|{}x{}", f.key_name(), t.name(), rows, cols)
}

/// See the module docs.
pub struct MetalKernels {
    pub metal: Metal,
    pub cfg: KernelConfig,
    eps: f32,
    /// Bound wherever a kernel declares a buffer the dispatch does not use (norm weights, biases, ...).
    dummy: Buffer,
    // dispatch argument scratch: the native side copies params and records the bindings at dispatch time
    bufs: [BufHandle; MAX_BUFS],
    offs: [u64; MAX_BUFS],
    // -- tunables, per instance so a test or the tuner can change them
    /// Flash decoding thresholds (see `cfg.flash_min_len`, `cfg.flash_chunk`); per instance so a test can cross them early.
    pub flash_min_len: i32,
    pub flash_chunk: i32,
    /// Keys per attention_dec threadgroup; per instance so a test can cross the split counts early.
    pub dec_chunk: i32,
    /// Threads per threadgroup of the plain single-token matmul (one simdgroup per output row, so 64, 128 or 256 is
    /// 2, 4 or 8 rows per threadgroup; every row's arithmetic is the same, the results are bit-identical).
    pub decode_threads: i32,
    /// Output rows per simdgroup of the single-token matmul / matmul3 / swiglu kernels (0 or 1 = the one-row kernels).
    pub mv_rows: i32,
    /// Threads per threadgroup of the multi-row kernels without a fused norm (the fused ones need 128).
    pub mv_threads: i32,
    /// Per-shape choice of the half-weight MMA kernels (key: [`hmma_key`]), filled by `MetalTuner::prefill_matmuls`.
    pub hmma_choice: HashMap<String, bool>,
    /// While the tuner times one form against the other: overrides every choice.
    pub hmma_force: Option<bool>,
    /// The flash prefill kernel `flash_prefill` dispatches: `attention_fa`, or `attention_fb`.
    pub flash_prefill_kernel: String,
    single_rows: bool,
    // -- concurrent encoder groups
    concurrent_mode: i32,
    group_id: i32,
    group_seq: i32,
    // -- decode replay
    rec: Option<Recording>,
    bind_var: [i32; MAX_BUFS], // per binding slot: the step variable its offset follows (-1: none)
    bind_base: [i64; MAX_BUFS],
    bind_coeff: [i64; MAX_BUFS],
    /// Buffers with one row per position (KV caches): a binding at the step position's row follows the position.
    row_bytes: HashMap<BufHandle, u64>,
    programs: Vec<(u64, DecodeProgram)>, // least recently used first
    unreplayable: HashSet<u64>,
    replayed: u64,
    recorded: u64,
    /// The block table of the paged KV cache the attention and cache-store launches read through (docs/24).
    page_tbl: Option<Buffer>,
    page_shift: i32,
    row_scores_off: u64,
    up_buffers: HashMap<usize, Buffer>,
    /// The weight mappings the wrapped buffers point into: they must outlive every buffer.
    keep_alive: Vec<Bytes>,
}

impl MetalKernels {
    /// Owns `metal` from here on.
    pub fn new(metal: Metal, norm_eps: f32, cfg: KernelConfig) -> Result<MetalKernels> {
        cfg.validate()?;
        let mut metal = metal;
        let dummy = metal.new_buffer_zeroed(64, true)?;
        let mut k = MetalKernels {
            metal,
            eps: norm_eps,
            dummy,
            bufs: [BufHandle(std::ptr::null_mut()); MAX_BUFS],
            offs: [0; MAX_BUFS],
            flash_min_len: cfg.flash_min_len,
            flash_chunk: cfg.flash_chunk,
            dec_chunk: cfg.dec_chunk,
            decode_threads: MM_THREADS,
            mv_rows: cfg.mv_rows,
            mv_threads: cfg.mv_threads,
            hmma_choice: HashMap::new(),
            hmma_force: None,
            flash_prefill_kernel: "attention_fa".into(),
            single_rows: false,
            concurrent_mode: 0,
            group_id: 0,
            group_seq: 0,
            rec: None,
            bind_var: [-1; MAX_BUFS],
            bind_base: [0; MAX_BUFS],
            bind_coeff: [0; MAX_BUFS],
            row_bytes: HashMap::new(),
            programs: Vec::new(),
            unreplayable: HashSet::new(),
            replayed: 0,
            recorded: 0,
            page_tbl: None,
            page_shift: 0,
            row_scores_off: 0,
            up_buffers: HashMap::new(),
            keep_alive: Vec::new(),
            cfg,
        };
        let mode = concurrent_mode(&k.cfg.concurrent)?;
        k.concurrent(mode)?;
        Ok(k)
    }

    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Threadgroups per head of flash decoding for the token at `pos`: one per `flash_chunk` keys it sees, at most
    /// `cfg.flash_splits`.
    pub fn flash_splits(&self, pos: i32, window: i32) -> i32 {
        let len = pos + 1;
        let first = if window > 0 { (len - window).max(0) } else { 0 };
        let keys = len - first;
        self.cfg.flash_splits.min(FLASH_MAX_SPLITS).min((keys + self.flash_chunk - 1) / self.flash_chunk)
    }

    /// Threadgroups per query-head group of attention_dec for the token at `pos`: one per `dec_chunk` keys it sees, at
    /// most `dec_max_splits`.
    pub fn dec_splits(&self, pos: i32, window: i32) -> i32 {
        let len = pos + 1;
        let first = if window > 0 { (len - window).max(0) } else { 0 };
        1.max(self.cfg.dec_max_splits.min(FLASH_MAX_SPLITS).min((len - first + self.dec_chunk - 1) / self.dec_chunk))
    }

    /// Splits of `attention_dec_sp`: the selection always has the same number of blocks, so the grid is fixed.
    pub fn sparse_splits(&self, sel_blocks: i32, block_tokens: i32) -> i32 {
        1.max(self.cfg.dec_max_splits.min(FLASH_MAX_SPLITS).min((sel_blocks * block_tokens + self.dec_chunk - 1) / self.dec_chunk))
    }

    // ---------------------------------------------------------------- concurrent encoder groups

    /// Selects the serial (0) or a concurrent encoder (see `KernelConfig::concurrent`) for the command buffers opened
    /// from now on.
    pub fn concurrent(&mut self, mode: i32) -> Result<()> {
        let mut mode = mode;
        if mode != 0 && !self.metal.can_run_concurrent() {
            eprintln!("warning: the Metal library has no concurrent encoder; using the serial one");
            mode = 0;
        }
        self.invalidate_programs(); // their group ids only matter in a concurrent mode
        self.concurrent_mode = mode;
        self.metal.concurrent(mode)
    }

    pub fn is_concurrent(&self) -> bool {
        self.concurrent_mode != 0
    }

    pub fn concurrent_mode(&self) -> i32 {
        self.concurrent_mode
    }

    /// Switches the encoder for the command buffers opened from now on without dropping the recorded decode steps (a
    /// program recorded in one mode runs correctly in the other; only its groups matter in the concurrent one): for a
    /// pass that wants the other encoder once, such as a batched decode step.
    pub fn encoder(&mut self, mode: i32) -> Result<()> {
        if mode != self.concurrent_mode {
            self.concurrent_mode = mode;
            self.metal.concurrent(mode)?;
        }
        Ok(())
    }

    /// The dispatches until [`end_independent`](Self::end_independent) are mutually independent: none reads what another
    /// writes and their writes do not overlap (the per-row dispatches of a batched pass, for one kernel). With the
    /// concurrent encoder they may overlap; with the serial one this does nothing. They are still ordered after what
    /// came before the group and before what follows it, by the hazard tracking.
    pub fn begin_independent(&mut self) {
        if self.concurrent_mode == 0 {
            return;
        }
        self.group_seq += 1;
        self.group_id = self.group_seq & 0x3fff_ffff;
        if self.group_id == 0 {
            self.group_seq += 1;
            self.group_id = self.group_seq;
        }
        if self.rec.is_none() {
            self.metal.group(self.group_id);
        }
    }

    pub fn end_independent(&mut self) {
        if self.group_id == 0 {
            return;
        }
        self.group_id = 0;
        if self.rec.is_none() {
            self.metal.group(0);
        }
    }

    // ---------------------------------------------------------------- buffers and command buffers

    /// Uploads `data` into a new buffer (every element is written, so the buffer is created un-zeroed).
    pub fn upload(&mut self, data: &[f32]) -> Result<Buffer> {
        let b = self.metal.new_buffer_zeroed(data.len() as u64 * 4, false)?;
        b.write_f32(0, data);
        Ok(b)
    }

    /// Un-zeroed scratch: the caller guarantees every element is written before it is read.
    pub fn scratch(&mut self, bytes: u64) -> Result<Buffer> {
        self.metal.new_buffer_zeroed(bytes, false)
    }

    /// Zero-copy buffer over a weight tensor's bytes (page aligned, or a slice of a mapped GGUF file). The mapping is
    /// kept alive by this object until it is dropped.
    pub fn wrap(&mut self, data: &Bytes) -> Result<Buffer> {
        self.keep_alive.push(data.clone());
        let s = data.as_slice();
        // SAFETY: `data` is a view of a live mapping / page-aligned allocation kept in `keep_alive` for as long as the
        // buffer can be used; the pages around a slice of a mapped file are part of the same mapping.
        unsafe { self.metal.wrap_range(s.as_ptr(), s.len()) }
    }

    /// Whether the `*_norm` matmul variants may be used for rows of `cols` floats: they keep the normalised input row
    /// in dynamic threadgroup memory next to their static reduction scratch, which must fit the device's threadgroup
    /// memory limit (32 KB: cols <= 8184). Otherwise a decode step runs rmsnorm + plain matmul.
    pub fn fused_norm_fits(&self, cols: i32) -> bool {
        cols as u64 * 4 + NORM_STATIC_TG_BYTES as u64 <= self.metal.max_threadgroup_memory()
    }

    fn not_recording(&self) -> Result<()> {
        if self.rec.is_some() {
            // a step that synchronizes with the CPU midway (experts on the CPU) is not one program
            return Err(MetalError::NotReplayable { why: "the step submits or waits for command buffers".into(), retry: false });
        }
        Ok(())
    }

    pub fn begin(&mut self) -> Result<()> {
        self.not_recording()?;
        self.group_id = 0;
        self.metal.begin();
        Ok(())
    }

    pub fn commit(&mut self) -> Result<()> {
        self.not_recording()?;
        self.metal.commit();
        Ok(())
    }

    pub fn commit_and_wait(&mut self) -> Result<()> {
        self.not_recording()?;
        self.metal.commit_and_wait()
    }

    pub fn abort(&mut self) {
        self.group_id = 0;
        self.metal.abort();
    }

    // ---------------------------------------------------------------- decode replay

    /// The paged KV cache's block table the following launches read through: the kernels bind `page_tbl` (an int per
    /// logical block) and address position `s` at row `(tbl[s >> shift] << shift) | (s & (2^shift - 1))` of the pool
    /// buffers they are given; `None` / 0 is the flat cache. Set by the backend before the launches of a layer and
    /// reset after.
    pub fn page(&mut self, tbl: Option<Buffer>, shift: i32) {
        self.page_tbl = tbl;
        self.page_shift = shift;
    }

    /// Declares `b` a per-position cache: position p's row starts at byte `p * bytes_per_row`.
    pub fn row_indexed(&mut self, b: &Buffer, bytes_per_row: u64) {
        self.row_bytes.insert(b.handle(), bytes_per_row);
    }

    /// Drops every recorded step (a buffer they bind was released or replaced, a kernel choice changed).
    pub fn invalidate_programs(&mut self) {
        self.programs.clear();
        self.unreplayable.clear();
    }

    /// Decode steps run from a recording made at an earlier step.
    pub fn replayed_steps(&self) -> u64 {
        self.replayed
    }

    /// Decode steps recorded (each then ran from its fresh recording).
    pub fn recorded_steps(&self) -> u64 {
        self.recorded
    }

    /// Encodes one single-token decode step: `body` issues its dispatches through the writers of this class. A step
    /// with the same `key` (everything that changes which dispatches run, their grids or their buffers, except the
    /// variables) recorded before is replayed instead: its position and ring-slot fields are patched to `pos`,
    /// `slot_in`, `slot_out` and the whole step goes to the native side in one `Metal::run` call. A new key is recorded
    /// (the body runs in recording mode, nothing crosses to the native side) and run the same way. The first replay of
    /// every recording is checked against a fresh recording of that step, field by field; a mismatch (a per-step value
    /// the writers did not declare) disables replay for the key with a warning, and the fresh recording runs instead.
    ///
    /// With `cfg.replay == false` (or a library without `jm_run`) the body simply runs, dispatch by dispatch.
    pub fn step(
        &mut self,
        key: u64,
        pos: i32,
        slot_in: i32,
        slot_out: i32,
        body: &mut dyn FnMut(&mut MetalKernels) -> Result<()>,
    ) -> Result<()> {
        if !self.cfg.replay || !self.metal.can_run() {
            return body(self);
        }
        let vars = [pos, slot_in, slot_out];
        if self.unreplayable.contains(&key) {
            return body(self);
        }
        let Some(at) = self.programs.iter().position(|(k, _)| *k == key) else {
            let Some(fresh) = self.record(key, vars, body)? else {
                return body(self);
            };
            if self.programs.len() >= MAX_PROGRAMS {
                self.programs.remove(0); // least recently used: positions only grow within a conversation
            }
            self.run_program(&fresh);
            self.programs.push((key, fresh));
            self.recorded += 1;
            return Ok(());
        };
        let (_, mut prog) = self.programs.remove(at);
        prog.apply(&vars);
        if !prog.verified || self.cfg.replay_verify_all {
            let fresh = self.record(key, vars, body)?;
            let bad = match &fresh {
                None => Some(0),
                Some(f) => prog.first_difference(f),
            };
            if fresh.is_none() || bad.is_some() {
                self.unreplayable.insert(key);
                let b = bad.unwrap_or(0);
                eprintln!(
                    "warning: Metal decode replay disabled for a step shape: {}; those steps are encoded dispatch by dispatch",
                    if fresh.is_none() {
                        "it could not be recorded again".to_string()
                    } else {
                        format!(
                            "command {b} ({}) differs from a fresh recording",
                            if b < prog.size() { prog.kernel(b) } else { "end" }
                        )
                    }
                );
                return match fresh {
                    Some(f) => {
                        self.run_program(&f);
                        Ok(())
                    }
                    None => body(self),
                };
            }
            prog.verified = true;
        }
        self.replayed += 1;
        self.run_program(&prog);
        self.programs.push((key, prog));
        Ok(())
    }

    fn run_program(&mut self, prog: &DecodeProgram) {
        // SAFETY: every handle in a program came from a Buffer of this context; releasing a buffer goes through
        // `release`, which drops the programs, and the weights' mappings are kept alive by `keep_alive`.
        unsafe { self.metal.run(prog.commands()) }
    }

    /// Runs `body` in recording mode; `None` if the step cannot be replayed (nothing was encoded then).
    fn record(
        &mut self,
        key: u64,
        vars: [i32; VARS],
        body: &mut dyn FnMut(&mut MetalKernels) -> Result<()>,
    ) -> Result<Option<DecodeProgram>> {
        self.bind_var = [-1; MAX_BUFS];
        self.group_seq = 0; // group ids are numbered from 1 in every recording, so equal steps record equal programs
        self.rec = Some(Recording { prog: DecodeProgram::new(), vars });
        let r = body(self);
        let rec = self.rec.take();
        match r {
            Ok(()) => Ok(rec.map(|r| r.prog)),
            Err(MetalError::NotReplayable { why, retry }) => {
                if !retry {
                    self.unreplayable.insert(key);
                    eprintln!("note: Metal decode replay off for a step shape: {why}");
                }
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    // ---------------------------------------------------------------- generic dispatch (diffusion.metal)

    /// Dispatches a kernel from another shader library (`diffusion.metal`'s `Df*Params` structs) with raw
    /// parameter bytes. The buffers are bound at `0..bufs.len()`, each at `offsets[i] + buf.offset()`, and the
    /// parameter bytes at index `bufs.len()`; the caller writes the fields in the shader struct's order.
    ///
    /// Unlike [`dispatch`](Self::dispatch), this does not participate in decode replay (the diffusion stack never
    /// records steps) and accepts parameter structs larger than 64 bytes (`DfGemmParams` is 72 bytes; Metal's
    /// `setBytes:length:atIndex:` accepts up to 4 KB).
    pub fn dispatch_raw(
        &mut self,
        kernel: &str,
        bufs: &[Buffer],
        offsets: &[u64],
        params: &[u8],
        grid: [i32; 3],
        threads: [i32; 3],
    ) -> Result<()> {
        if bufs.len() > MAX_BUFS || bufs.len() != offsets.len() {
            return Err(MetalError::Usage(format!(
                "{kernel}: {} buffers / {} offsets (at most {MAX_BUFS} buffers)",
                bufs.len(),
                offsets.len()
            )));
        }
        if params.len() > 4096 {
            return Err(MetalError::Usage(format!("{kernel}: {} parameter bytes exceed 4096", params.len())));
        }
        let pipe = self.metal.pipeline(kernel)?;
        for (i, (b, &off)) in bufs.iter().zip(offsets).enumerate() {
            self.bind(i, b, off)?;
        }
        let grid_u = grid.map(|v| v.max(0) as u32);
        let threads_u = threads.map(|v| v.max(0) as u32);
        let nbuf = bufs.len();
        // SAFETY: every buffer was passed by the caller as a live `Buffer` of this context (diffusion kernels and
        // scratch buffers are created with `self.metal.new_buffer_zeroed` and only released after a sync / when no
        // command reads them); `offsets` and the grid / thread counts are computed by the ported writers from the
        // same shapes the kernel reads, and `params` is the byte image of that shader's parameter struct.
        unsafe { self.metal.dispatch(pipe, &self.bufs[..nbuf], &self.offs[..nbuf], params, 0, grid_u, threads_u) };
        Ok(())
    }

    // ---------------------------------------------------------------- dispatch plumbing

    fn bind(&mut self, i: usize, b: &Buffer, offset: u64) -> Result<()> {
        self.bufs[i] = b.handle();
        self.offs[i] = offset + b.offset();
        if let Some(rec) = &self.rec {
            self.bind_var[i] = -1;
            let pos = rec.vars[Var::Pos as usize] as i64;
            if let Some(&row) = self.row_bytes.get(&b.handle())
                && (offset != 0 || pos == 0) {
                    // offset 0 at pos > 0: the whole cache (attention)
                    if pos == 0 {
                        return Err(MetalError::NotReplayable {
                            why: "position 0: a cache row and the whole cache look the same".into(),
                            retry: true,
                        });
                    }
                    if offset as i64 != pos * row as i64 {
                        return Err(MetalError::NotReplayable {
                            why: format!("a cache bound at {offset}, not at the step's row {pos}"),
                            retry: false,
                        });
                    }
                    self.bind_var[i] = Var::Pos as i32;
                    self.bind_base[i] = b.offset() as i64;
                    self.bind_coeff[i] = row as i64;
                }
        }
        Ok(())
    }

    fn bind_or_dummy(&mut self, i: usize, b: Option<&Buffer>) -> Result<()> {
        let b = match b {
            Some(b) => *b,
            None => self.dummy,
        };
        self.bind(i, &b, 0)
    }

    /// Records `kernel` with the buffers bound so far. `vars` names the fields of `p` that hold a per-step variable
    /// (Java `Params.iv`): a recorded step patches them for the next step.
    fn dispatch<P: DispatchParam>(
        &mut self,
        kernel: &str,
        nbuf: usize,
        p: &P,
        vars: &[(&str, Var)],
        tgmem: i32,
        grid: [i32; 3],
        threads: [i32; 3],
    ) -> Result<()> {
        let pipe = self.metal.pipeline(kernel)?;
        let params = p.as_bytes();
        debug_assert_eq!(params.len(), std::mem::size_of::<P>());
        let grid_u = grid.map(|v| v.max(0) as u32);
        let threads_u = threads.map(|v| v.max(0) as u32);
        if let Some(rec) = &mut self.rec {
            let cmd = rec.prog.add(
                kernel,
                pipe,
                &self.bufs[..nbuf],
                &self.offs[..nbuf],
                params,
                tgmem as u32,
                grid_u,
                threads_u,
                self.group_id,
            )?;
            for i in 0..nbuf {
                if self.bind_var[i] >= 0 {
                    let var = match self.bind_var[i] {
                        0 => Var::Pos,
                        1 => Var::SlotIn,
                        _ => Var::SlotOut,
                    };
                    rec.prog.patch(cmd, PatchKind::Offset, i, var, self.bind_base[i], self.bind_coeff[i]);
                }
            }
            for (name, var) in vars {
                let f = P::field(name);
                let v = i32::from_le_bytes(params[4 * f..4 * f + 4].try_into().expect("4 bytes")) as i64;
                rec.prog.patch(cmd, PatchKind::Param, f, *var, v - rec.vars[*var as usize] as i64, 1);
            }
            return Ok(());
        }
        // SAFETY: the bindings are Buffers of this context (callers pass buffers made by `self.metal`; releasing one
        // goes through `release`), offsets lie inside them (the callers compute them from the same shapes the kernel
        // reads), and the grid / thread counts are the ones the shader's parameter struct documents.
        unsafe { self.metal.dispatch(pipe, &self.bufs[..nbuf], &self.offs[..nbuf], params, tgmem as u32, grid_u, threads_u) };
        Ok(())
    }

    /// Frees a buffer made by [`upload`](Self::upload) (recorded steps may bind it, so they are dropped).
    pub fn release(&mut self, buf: Buffer) {
        self.invalidate_programs();
        self.metal.release(buf);
    }

    /// Releases `buf` (a wrap of `t`) and the wrap of t's second view, if any: `t` is no longer used.
    pub fn release_tensor(&mut self, t: &QTensor, buf: Buffer) {
        self.invalidate_programs(); // recorded steps may bind it
        self.metal.release(buf);
        if let Some(up) = self.up_buffers.remove(&Self::tensor_key(t)) {
            self.metal.release(up);
        }
    }

    fn tensor_key(t: &QTensor) -> usize {
        t.data().as_slice().as_ptr() as usize
    }

    /// Zero-copy buffer of the second view of a split (GGUF gate | up) tensor, created on first use.
    fn up_buffer(&mut self, t: &QTensor) -> Result<Buffer> {
        let key = Self::tensor_key(t);
        if let Some(b) = self.up_buffers.get(&key) {
            return Ok(*b);
        }
        let second = t.second().ok_or_else(|| MetalError::Usage("a split tensor has a second view".into()))?;
        let b = self.wrap(second.data())?;
        self.up_buffers.insert(key, b);
        Ok(b)
    }

    // ---------------------------------------------------------------- strategy

    /// Set while the rows of a batched decode step are encoded (docs/10): a few rows (fewer than `prefill_min_tokens`)
    /// then take the matrix-vector kernels, as a lone decode step does, instead of the simdgroup-matrix ones that
    /// `mma_min_tokens` / `moe_mma_min` may allow for short chunks, so that a row computes exactly what its own step would.
    pub fn single_rows(&mut self, on: bool) {
        self.single_rows = on;
    }

    /// Whether the expert-grouped matrix kernels serve a pass of n rows (not the few rows of a batched decode step).
    pub fn moe_grouped_fits(&self, n: i32) -> bool {
        self.cfg.moe_mma && n >= self.cfg.moe_mma_min && !(self.single_rows && n < self.cfg.prefill_min_tokens)
    }

    /// True if a chunk of n tokens of weights of type `t` runs on the simdgroup-matrix prefill kernels: every format has
    /// an MMA instantiation (`matmul_mma_q4/q8/q2k/q6k` and the GGUF ones).
    fn use_mma(&self, n: i32, t: QType) -> bool {
        let c = &self.cfg;
        c.mma_prefill
            && !(self.single_rows && n < c.prefill_min_tokens)
            && n >= if tiled_is_slow(t) { c.mma_min_tokens.min(c.prefill_min_tokens) } else { c.mma_min_tokens }
            && (matches!(t, QType::Q4_0 | QType::Q8_0 | QType::Q2_K | QType::Q6_K) || t.is_gguf())
    }

    /// Whether a prefill MMA dispatch of this family and shape uses the half-weight kernels.
    pub fn hmma(&self, f: MmaFamily, t: QType, rows: i32, cols: i32) -> bool {
        if !hmma_exact(t) && !self.cfg.hmma_kquants {
            return false;
        }
        if let Some(force) = self.hmma_force {
            return force;
        }
        match self.cfg.hmma {
            HmmaMode::On => true,
            HmmaMode::Off => false,
            HmmaMode::Auto => self.hmma_choice.get(&hmma_key(f, t, rows, cols)).copied().unwrap_or(false),
        }
    }

    fn mma_kernel(&self, base: &str, f: MmaFamily, t: QType, rows: i32, cols: i32, suffix: &str) -> String {
        kernel_name(&format!("{base}{}", if self.hmma(f, t, rows, cols) { "_hmma" } else { "_mma" }), t, suffix)
    }

    /// True if a matmul / matmul3 / swiglu of fewer tokens than the prefill tiles takes the multi-row kernels.
    fn mv(&self) -> bool {
        self.mv_rows > 1
    }

    /// Threadgroups along the row axis of a multi-row kernel with `threads` threads per threadgroup.
    fn mv_grid(&self, rows: i32, threads: i32) -> i32 {
        let per = threads / 32 * self.mv_rows;
        (rows + per - 1) / per
    }

    fn mv_name(&self, base: &str) -> String {
        format!("mv{}_{}", self.mv_rows, base)
    }
}
