//! Port of cpu/CpuBackend.java, its dense path: decoder layers of grouped-query attention with a dense gated MLP. Qwen3
//! is the family checked against a reference (QK-norm, no biases). The other dense families (Llama, Qwen2 with biases,
//! GLM and Gemma's post-norms, Phi-3's LongRoPE) run through the same statements but have no reference in this repository.
//! Package C6a of docs/30 §30.9.4; see `rust/docs/16-cpu-backend.md`.
//!
//! The Java class is a model and one conversation at once. Here it is split (docs/30 §30.4):
//!
//! * [`CpuModel`] (`Arc<dyn Model>`): the weights, the thread pool and the rope tables. Its [`Model::forward`] and
//!   [`Model::forward_all`] take the conversation's [`CpuSlot`] as an argument.
//! * [`CpuSlot`] (`Box<dyn SlotState>`): the flat KV cache of all layers, the quantized matmul with its int8 activation
//!   buffers, and the activation rows of one pass.
//!
//! Not here (WP C6b, refused by [`check_supported`] or by an `Ok(false)` from the trait): mixture-of-experts layers,
//! DeepSeek's latent attention, attention sinks / chunks / temperature (gpt-oss, Llama 4), per-layer head shapes (Gemma 4),
//! the paged cache, the batched passes (`forward_batch`, `forward_mixed`), embeddings and images, Mamba and the hybrids.
#![forbid(unsafe_code)]

use std::io::{Read, Write};
use std::sync::Arc;

use jllm_base::{Error, Result};
use jllm_formats::QTensor;
use jllm_kv::{KvDtype, dtype};
use jllm_model::attention::Attention;
use jllm_model::backend::{BatchRow, Model, Segment, SegmentLogits, SlotState};
use jllm_model::decoder::Decoder;
use jllm_model::gemma_math;
use jllm_model::mlp::{Activation as MlpActivation, Mlp};
use jllm_model::model_weights::ModelWeights;
use jllm_model::rope::{Pairing, Rope, RopeTable, rotate_interleaved};
use jllm_model::weights::{AttnWeights, MlpWeights};

use crate::kv::{AttnOpts, HeadShape, KvCache};
use crate::level::Level;
use crate::matmul::CpuMatmul;
use crate::pool::ThreadPool;
use crate::vector;

/// How a [`CpuModel`] is built (Java: the arguments of `new CpuBackend(w, ctx, maxBatch, threads, kvDtype, int8)`).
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

/// The shared half of the dense CPU backend (see the module comment).
pub struct CpuModel {
    weights: Arc<ModelWeights>,
    opts: CpuOptions,
    pool: Arc<ThreadPool>,
    /// One table per [`Decoder::rope_tables`] entry, over `ctx` positions (Java `ropes`).
    ropes: Vec<Rope>,
    /// [`Model::state_format`]: the KV cache's layout, `"kv "` + [`KvCache::format`] (Java `stateFormat`).
    state_format: String,
    name: String,
}

/// One conversation's mutable state of a [`CpuModel`] (Java's per-backend fields of the dense path).
pub struct CpuSlot {
    /// The flat cache of every layer (layer `l` at index `l`).
    kv: KvCache,
    /// The quantized matmul of this slot: its own activation quantizer and int8 scratch, the shared pool.
    mm: CpuMatmul,
    // Activation rows, row-major `[max_batch][width]`, as in Java's `CpuBackend`.
    x: Vec<f32>,
    xb: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    gate_up: Vec<f32>,
    hidden: Vec<f32>,
    /// One normalized row (QK-norm, post-norm residuals); Java normalizes into the same row in place.
    tmp: Vec<f32>,
    /// Logits of every row when the LM head is not as wide as the caller's stride (Java `lmHeadAll`'s `tmp`).
    head_tmp: Vec<f32>,
}

impl CpuModel {
    /// Builds the shared half for `weights`. Errors if the decoder has something this module does not run (WP C6b, see
    /// [`check_supported`]), or if a size is zero.
    pub fn new(weights: Arc<ModelWeights>, opts: CpuOptions) -> Result<CpuModel> {
        if opts.ctx == 0 || opts.max_batch == 0 || opts.threads == 0 {
            return Err(Error::invalid(format!("ctx, max_batch and threads must be positive (got {}, {}, {})", opts.ctx, opts.max_batch, opts.threads)));
        }
        let dec = weights.decoder().map_err(|e| Error::Unsupported(format!("CpuModel runs dense decoders, and this model is not one ({e}) — WP C6b")))?;
        check_supported(dec)?;
        let c = &dec.core;
        if c.max_positions > 0 && opts.ctx > c.max_positions as usize {
            eprintln!(
                "warning: context {} exceeds the model's max_position_embeddings ({}); RoPE positions beyond the training length are extrapolated",
                opts.ctx, c.max_positions
            );
        }
        let ropes = dec.rope_tables.iter().map(|t| Rope::new(t, opts.ctx)).collect();
        let shape = head_shape(dec)?;
        let probe = KvCache::create_with(opts.kv_dtype, c.layers, shape, opts.ctx, opts.max_batch, recent(), dtype::q8_rotate());
        let state_format = format!("kv {}", probe.format());
        drop(probe);
        let mut name = format!("cpu ({}", Level::active().name());
        if opts.int8 {
            name.push_str(", int8 activations");
        }
        if opts.deterministic {
            name.push_str(", deterministic");
        }
        name.push_str(&format!(", {} threads)", opts.threads));
        Ok(CpuModel { weights, pool: Arc::new(ThreadPool::new(opts.threads)), opts, ropes, state_format, name })
    }

    /// The weights this model runs.
    pub fn weights(&self) -> &Arc<ModelWeights> {
        &self.weights
    }

    /// The options the model was built with.
    pub fn options(&self) -> &CpuOptions {
        &self.opts
    }

    fn dec(&self) -> Result<&Decoder> {
        self.weights.decoder()
    }

    /// One conversation's state: the flat cache and the buffers of `max_batch` rows.
    fn new_cpu_slot(&self) -> Result<CpuSlot> {
        let dec = self.dec()?;
        let c = &dec.core;
        let shape = head_shape(dec)?;
        let (dim, q_dim, kv_dim, mb) = (c.dim, shape.q_dim(), shape.kv_dim(), self.opts.max_batch);
        let max_mlp = dec.max_mlp_dim();
        let kv = KvCache::create_with(self.opts.kv_dtype, c.layers, shape, self.opts.ctx, mb, recent(), dtype::q8_rotate());
        Ok(CpuSlot {
            kv,
            mm: CpuMatmul::new(self.pool.clone(), self.opts.int8, self.opts.deterministic),
            x: vec![0.0; mb * dim],
            xb: vec![0.0; mb * dim],
            q: vec![0.0; mb * q_dim],
            k: vec![0.0; mb * kv_dim],
            v: vec![0.0; mb * kv_dim],
            att: vec![0.0; mb * q_dim],
            gate_up: vec![0.0; mb * 2 * max_mlp],
            hidden: vec![0.0; mb * max_mlp],
            tmp: vec![0.0; dim.max(shape.head_dim)],
            head_tmp: Vec::new(),
        })
    }

    /// Java `run`: `n` tokens at positions `[pos, pos + n)` through every layer, then the logits asked for.
    fn run(&self, s: &mut CpuSlot, tokens: &[u32], pos: usize, out: SegmentLogits<'_>) -> Result<()> {
        let n = tokens.len();
        if n < 1 || n > self.opts.max_batch || pos + n > self.opts.ctx {
            return Err(Error::invalid(format!("bad forward(n={n}, pos={pos}): at most {} tokens, positions below {}", self.opts.max_batch, self.opts.ctx)));
        }
        let dec = self.dec()?;
        let c = &dec.core;
        let dim = c.dim;
        for (t, &tok) in tokens.iter().enumerate() {
            if tok as usize >= c.vocab_size {
                return Err(Error::invalid(format!("token {tok} is outside the vocabulary of {}", c.vocab_size)));
            }
            self.weights.embed.dequantize_row(tok as usize, &mut s.x[t * dim..(t + 1) * dim]);
        }
        if c.embed_scale != 1.0 {
            for v in &mut s.x[..n * dim] {
                *v *= c.embed_scale;
            }
        }
        for l in 0..c.layers {
            self.layer(s, dec, l, n, pos)?;
        }
        self.logits(s, dec, n, out)
    }

    /// One decoder layer: `x += attn(norm(x))`, then `x += mlp(norm(x))` (Java `LayerPlan`: attention step, residual,
    /// feed-forward step, layer scalar).
    fn layer(&self, s: &mut CpuSlot, dec: &Decoder, l: usize, n: usize, pos: usize) -> Result<()> {
        let c = &dec.core;
        let (dim, eps) = (c.dim, c.norm_eps);
        let spec = &dec.layers[l];
        let lw = self.weights.decoder_layer(l);
        let (Attention::Gqa(g), AttnWeights::Gqa(gw)) = (&spec.attn, &lw.attn) else {
            return Err(Error::Unsupported(format!("CpuModel: layer {l} is not grouped-query attention — WP C6b")));
        };
        let (qd, kd, hd) = (g.q_dim(), g.kv_dim(), g.head_dim);

        // ---- attention: projections, biases, QK-norm and RoPE, store, attend (Java GqaStep.run)
        rmsnorm(&s.x[..n * dim], &mut s.xb[..n * dim], &lw.attn_norm, n, dim, eps);
        s.mm.mul(&gw.wq, &s.xb[..n * dim], &mut s.q[..n * qd], n, false);
        s.mm.mul(&gw.wk, &s.xb[..n * dim], &mut s.k[..n * kd], n, false);
        match &gw.wv {
            Some(wv) => s.mm.mul(wv, &s.xb[..n * dim], &mut s.v[..n * kd], n, false),
            None => s.v[..n * kd].copy_from_slice(&s.k[..n * kd]), // the value is the key projection
        }
        if let Some(bq) = &gw.bq {
            add_bias(&mut s.q[..n * qd], bq, n);
            if let Some(bk) = &gw.bk {
                add_bias(&mut s.k[..n * kd], bk, n);
            }
            if let (Some(bv), Some(_)) = (&gw.bv, &gw.wv) {
                add_bias(&mut s.v[..n * kd], bv, n);
            }
        }
        let table = &dec.rope_tables[g.rope_table];
        let rope = &self.ropes[g.rope_table];
        norm_rope(&mut s.q[..n * qd], n, g.heads, hd, gw.q_norm.as_deref(), table, rope, pos, eps, &mut s.tmp);
        norm_rope(&mut s.k[..n * kd], n, g.kv_heads, hd, gw.k_norm.as_deref(), table, rope, pos, eps, &mut s.tmp);
        s.kv.store(l, pos, &s.k[..n * kd], &s.v[..n * kd], n);
        let opts = AttnOpts::new(g.window, g.scale, g.softcap);
        s.kv.attention(&self.pool, l, n, pos, &s.q[..n * qd], &mut s.att[..n * qd], &opts);
        add_proj(&mut s.mm, &lw.wo, lw.bo.as_deref(), &s.att[..n * qd], &mut s.x[..n * dim], &mut s.xb[..n * dim], &mut s.tmp, lw.post_attn_norm.as_deref(), n, dim, eps);

        // ---- feed-forward: dense gated MLP (Java DenseGlu)
        rmsnorm(&s.x[..n * dim], &mut s.xb[..n * dim], &lw.ffn_norm, n, dim, eps);
        let (MlpWeights::Dense(dw), Mlp::Dense(d)) = (&lw.mlp, &spec.mlp) else {
            return Err(Error::Unsupported(format!("CpuModel: layer {l} is not a dense MLP — WP C6b")));
        };
        let hdim = d.hidden;
        s.mm.mul(&dw.gate_up, &s.xb[..n * dim], &mut s.gate_up[..n * 2 * hdim], n, false);
        let gelu = d.act == MlpActivation::GeluTanh;
        for t in 0..n {
            let row = &s.gate_up[t * 2 * hdim..(t + 1) * 2 * hdim];
            let (gate, up) = row.split_at(hdim);
            let hidden = &mut s.hidden[t * hdim..(t + 1) * hdim];
            if gelu {
                for i in 0..hdim {
                    hidden[i] = gemma_math::gelu_tanh(gate[i]) * up[i];
                }
            } else {
                vector::silu_mul(gate, up, hidden);
            }
        }
        add_proj(&mut s.mm, &dw.down, None, &s.hidden[..n * hdim], &mut s.x[..n * dim], &mut s.xb[..n * dim], &mut s.tmp, lw.post_mlp_norm.as_deref(), n, dim, eps);

        if lw.layer_scalar != 1.0 {
            for v in &mut s.x[..n * dim] {
                *v *= lw.layer_scalar;
            }
        }
        Ok(())
    }

    /// Java `run`'s tail: the final norm and the LM head of the last row (`Last`), or of every row (`Rows`), then the
    /// soft-cap of the final logits.
    fn logits(&self, s: &mut CpuSlot, dec: &Decoder, n: usize, out: SegmentLogits<'_>) -> Result<()> {
        let c = &dec.core;
        let (dim, eps, cap) = (c.dim, c.norm_eps, c.final_softcap);
        let head = &self.weights.lm_head;
        let head_rows = head.rows();
        match out {
            SegmentLogits::None => {}
            SegmentLogits::Last(logits) => {
                let last = (n - 1) * dim;
                rmsnorm_row(&s.x[last..last + dim], &mut s.xb[..dim], &self.weights.final_norm, eps);
                // the caller sizes logits by vocab_size; the head may have fewer (or padded, more) rows
                let rows = head_rows.min(logits.len());
                s.mm.mul_rows(head, rows, &s.xb[..dim], logits, 1, false);
                softcap(&mut logits[..rows], cap);
            }
            SegmentLogits::Rows { out, stride } => {
                if out.len() < n * stride {
                    return Err(Error::invalid(format!("logits of {n} rows with stride {stride} need {} values, got {}", n * stride, out.len())));
                }
                rmsnorm(&s.x[..n * dim], &mut s.xb[..n * dim], &self.weights.final_norm, n, dim, eps);
                let rows = head_rows.min(stride);
                if head_rows == stride {
                    // the usual case: the matmul writes the final layout directly
                    s.mm.mul(head, &s.xb[..n * dim], &mut out[..n * stride], n, false);
                } else {
                    s.head_tmp.resize(n * head_rows, 0.0);
                    s.mm.mul(head, &s.xb[..n * dim], &mut s.head_tmp[..n * head_rows], n, false);
                    for t in 0..n {
                        out[t * stride..t * stride + rows].copy_from_slice(&s.head_tmp[t * head_rows..t * head_rows + rows]);
                    }
                }
                for t in 0..n {
                    softcap(&mut out[t * stride..t * stride + rows], cap);
                }
            }
        }
        Ok(())
    }
}

impl Model for CpuModel {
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
        Ok(Box::new(self.new_cpu_slot()?))
    }

    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        let s = slot_mut(slot)?;
        let out = match logits {
            Some(l) => SegmentLogits::Last(l),
            None => SegmentLogits::None,
        };
        self.run(s, tokens, pos, out)
    }

    fn forward_all(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits_out: &mut [f32], stride: usize) -> Result<()> {
        if stride == 0 {
            return Err(Error::invalid("forward_all needs a stride of at least one value"));
        }
        let s = slot_mut(slot)?;
        self.run(s, tokens, pos, SegmentLogits::Rows { out: logits_out, stride })
    }

    // WP C6b: the batched passes (several slots, or segments of several slots in one pass) are not written for this
    // backend yet; `Ok(false)` tells the caller to run the slots one by one, as the trait's default does.
    fn forward_batch(&self, rows: &mut [BatchRow<'_>]) -> Result<bool> {
        let _ = rows;
        Ok(false)
    }

    fn forward_mixed(&self, segments: &mut [Segment<'_>]) -> Result<bool> {
        let _ = segments;
        Ok(false)
    }

    fn state_format(&self) -> Option<String> {
        Some(self.state_format.clone())
    }

    fn save_state(&self, slot: &dyn SlotState, n: usize, out: &mut dyn Write) -> Result<()> {
        slot_ref(slot)?.kv.write(n, out)
    }

    fn load_state(&self, slot: &mut dyn SlotState, n: usize, input: &mut dyn Read) -> Result<()> {
        slot_mut(slot)?.kv.read(n, input)
    }

    fn load_state_prefix(&self, slot: &mut dyn SlotState, n: usize, stored: usize, input: &mut dyn Read) -> Result<()> {
        slot_mut(slot)?.kv.read_prefix(n, stored, input)
    }

    fn copy_state_from(&self, dst: &mut dyn SlotState, src: &dyn SlotState, n: usize) -> Result<()> {
        let src = slot_ref(src)?;
        slot_mut(dst)?.kv.copy_from(&src.kv, n)
    }
}

impl SlotState for CpuSlot {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn slot_mut(slot: &mut dyn SlotState) -> Result<&mut CpuSlot> {
    slot.as_any_mut().downcast_mut::<CpuSlot>().ok_or_else(|| Error::invalid("the slot is not a CPU slot"))
}

fn slot_ref(slot: &dyn SlotState) -> Result<&CpuSlot> {
    slot.as_any().downcast_ref::<CpuSlot>().ok_or_else(|| Error::invalid("the slot is not a CPU slot"))
}

/// `backend.kv-q4-recent`: the exact positions of a q4 cache (the same default as the Java `KvDtype.q4Recent()`).
fn recent() -> usize {
    dtype::q4_recent().max(0) as usize
}

/// The head shape of the (uniform) grouped-query attention of `dec`.
fn head_shape(dec: &Decoder) -> Result<HeadShape> {
    match dec.layers.first().map(|l| &l.attn) {
        Some(Attention::Gqa(g)) => Ok(HeadShape::new(g.heads, g.kv_heads, g.head_dim)),
        _ => Err(Error::Unsupported("CpuModel runs grouped-query attention only — WP C6b".into())),
    }
}

/// Refuses what this module does not run, with the Java feature named (WP C6b). Everything else of a dense decoder
/// runs: any rope table (neox or interleaved pairs, scaling, partial rotary dims), QK-norm, biases, a soft-cap on
/// the attention scores, a window, the sandwich (post-)norms, the layer scalar, SiLU or GELU gates, tied or separate
/// output heads.
fn check_supported(dec: &Decoder) -> Result<()> {
    let todo = |what: &str| Err(Error::Unsupported(format!("CpuModel cannot run {what} — WP C6b")));
    if !dec.uniform_shape() {
        return todo("per-layer head shapes (Gemma 4)");
    }
    for spec in &dec.layers {
        let Attention::Gqa(g) = &spec.attn else {
            return todo("DeepSeek's latent attention (MLA)");
        };
        if g.sinks || g.chunk > 0 || g.temp_floor > 0 || g.l2_norm || g.k_eq_v || g.v_norm {
            return todo("attention sinks, chunked attention, attention temperature, L2 or value norms, shared keys and values (gpt-oss, Llama 4, Gemma 4)");
        }
        if g.out_dim() != g.q_dim() {
            return todo("an attention output width that differs from the query width");
        }
        match &spec.mlp {
            Mlp::Moe(_) => return todo("mixture-of-experts layers"),
            Mlp::Dense(d) if d.act == MlpActivation::Relu2 => return todo("the relu-squared MLP"),
            Mlp::Dense(_) => {}
        }
    }
    Ok(())
}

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
fn norm_rope(buf: &mut [f32], n: usize, heads: usize, hd: usize, norm: Option<&[f32]>, table: &RopeTable, rope: &Rope, pos: usize, eps: f32, tmp: &mut [f32]) {
    let half = table.rotary_dim / 2; // the table's width: head_dim / 2 unless partial_rotary_factor < 1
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

/// Java's `Residual`: `x += proj(inp)` (`addPlain`, with its bias as `x += (proj + bias)`), or for a family that normalizes
/// its sub-layer outputs (`norm` present) `x += rmsnorm(proj(inp) + bias) * norm` (`addPostNormed`). `staging` is the
/// `[n][dim]` temporary of the projection.
#[allow(clippy::too_many_arguments)]
fn add_proj(mm: &mut CpuMatmul, wt: &QTensor, bias: Option<&[f32]>, inp: &[f32], x: &mut [f32], staging: &mut [f32], tmp: &mut [f32], norm: Option<&[f32]>, n: usize, dim: usize, eps: f32) {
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
