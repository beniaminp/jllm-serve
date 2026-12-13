//! Port of `model/ModelConverter.java`: converts a Hugging Face checkpoint into a quantized cache
//! ([`crate::quant_file`]), one unit (embedding, layer, final norm + head) at a time.
//!
//! Every cache tensor is described by one [`Rule`]: the checkpoint tensors it is computed from and the transform that
//! computes it (quantize, split rows, stack, flatten a 3-D tensor, keep as f32, fold the Gemma `1 + w`, `-exp`). A unit
//! is an ordered list of rules; the checkpoint tensors it needs are derived from those rules, so the shard bookkeeping
//! can never disagree with what the conversion reads.
//!
//! Shards are opened only when a tensor in them is needed and closed (and [`ShardProvider::release`]d) as soon as every
//! tensor the converter will ever read from them has been consumed, so at most two shards are open at any time. Tensors
//! the converter never reads (`lm_head.weight` of a model with tied embeddings, `rotary_emb.inv_freq` buffers) do not keep
//! a shard alive. MoE experts are stacked into two tensors per layer (gate/up for all experts, down for all experts).
//!
//! [`ModelConverter`] is the [`Converter`] that [`crate::model_weights::ModelWeights::load`] calls when no cache exists.
#![forbid(unsafe_code)]

use crate::arch::Architecture;
use crate::attention::{Attention, Gqa, Mla};
use crate::decoder::Decoder;
use crate::fp8_quant::Fp8Quant;
use crate::gemma_math::fold_norm_gain;
use crate::hybrid::{HybridArch, Mixer};
use crate::mamba::MambaArch;
use crate::mlp::{Mlp, Moe, Router};
use crate::mlx_quant::{self, MlxQuant};
use crate::model_weights::Converter;
use crate::quant_file::{self, Identity, Writer};
use crate::qwen3next::Qwen3NextArch;
use crate::shard_provider::{ShardProvider, check_name};
use indexmap::IndexMap;
use jllm_base::{Error, Result};
use jllm_formats::safetensors::{self, DType, SafeTensors, Tensor};
use jllm_formats::{QTensor, QTensorBuilder, QType};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

const EMBED: &str = "model.embed_tokens.weight";
const FINAL_NORM: &str = "model.norm.weight";
const LM_HEAD: &str = "lm_head.weight";

fn io_err(msg: impl Into<String>) -> Error {
    Error::Io(std::io::Error::other(msg.into()))
}

/// A checkpoint tensor as a transform sees it. `computed` is set for a tensor whose floats are produced on read (an
/// FP8- or MLX-dequantized matrix), the Java `Tensor.reader() != null`.
pub struct Src {
    pub tensor: Tensor,
    pub computed: bool,
}

/// What a rule produces: a quantized tensor or a flat f32 vector.
enum Out {
    Q(QTensor),
    F(Vec<f32>),
}

type Transform = Box<dyn Fn(&[Src]) -> Result<Out> + Send + Sync>;

/// One cache tensor: `sources` are the checkpoint tensors it is computed from, in the order the transform expects them;
/// `transform` only ever sees those.
struct Rule {
    cache_name: String,
    sources: Vec<String>,
    transform: Transform,
}

/// One resumable step of the conversion: its rules, in cache order.
struct Unit {
    id: String,
    rules: Vec<Rule>,
}

impl Unit {
    /// Every checkpoint tensor the unit reads, derived from its rules (each once, in first-use order).
    fn inputs(&self) -> Vec<String> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for r in &self.rules {
            for s in &r.sources {
                if seen.insert(s.as_str()) {
                    out.push(s.clone());
                }
            }
        }
        out
    }
}

// ------------------------------------------------------------------------------------------------------ rules

fn rule(cache_name: &str, sources: Vec<String>, f: impl Fn(&[Src]) -> Result<Out> + Send + Sync + 'static) -> Rule {
    Rule { cache_name: cache_name.to_string(), sources, transform: Box::new(f) }
}

fn matrix(s: &Src) -> Result<&Tensor> {
    if s.tensor.shape.len() != 2 {
        return Err(io_err(format!("expected a 2-D tensor, got {}", s.tensor)));
    }
    Ok(&s.tensor)
}

/// Runs `src(r, dst)` over the rows of a [`QTensor::quantize`], keeping the first error of `fill` (the quantizer's row
/// callback cannot fail).
fn quantize_with(qtype: QType, rows: usize, cols: usize, fill: &(dyn Fn(usize, &mut [f32]) -> Result<()> + Sync)) -> Result<QTensor> {
    let first_error: Mutex<Option<Error>> = Mutex::new(None);
    let q = QTensor::quantize(qtype, rows, cols, &|r, dst| {
        if let Err(e) = fill(r, &mut dst[..cols]) {
            dst.fill(0.0);
            first_error.lock().expect("no panic while holding the lock").get_or_insert(e);
        }
    })?;
    match first_error.into_inner().expect("no panic while holding the lock") {
        Some(e) => Err(e),
        None => Ok(q),
    }
}

/// Quantizes rows `[start, start + rows)` of the 2-D tensor `t`. A row slice quantizes exactly like the whole matrix
/// because quantization blocks run along a row.
fn quantize_slice(qtype: QType, t: &Tensor, start: usize, rows: usize) -> Result<QTensor> {
    let cols = t.dim(1);
    quantize_with(qtype, rows, cols, &|r, dst| t.to_float((start + r) * cols, dst))
}

fn star(n: usize) -> String {
    if n > 0 { n.to_string() } else { "*".to_string() }
}

/// Quantizes a 2-D checkpoint tensor to `qtype` under the same name.
fn quantize(name: &str, qtype: QType) -> Rule {
    quantize_as(name, name, qtype, 0, 0)
}

/// Quantizes the 2-D tensor `source`; `rows` / `cols` are checked unless 0.
fn quantize_as(cache_name: &str, source: &str, qtype: QType, rows: usize, cols: usize) -> Rule {
    rule(cache_name, vec![source.to_string()], move |s| {
        let t = matrix(&s[0])?;
        if (rows > 0 && t.dim(0) != rows) || (cols > 0 && t.dim(1) != cols) {
            return Err(io_err(format!("{t} does not match [{}, {}]", star(rows), star(cols))));
        }
        Ok(Out::Q(quantize_slice(qtype, t, 0, t.dim(0))?))
    })
}

/// Quantizes rows `[start, start + rows)` of `source`, which must be `[total_rows, cols]`.
fn split_rows(cache_name: &str, source: &str, qtype: QType, start: usize, rows: usize, total_rows: usize, cols: usize) -> Rule {
    rule(cache_name, vec![source.to_string()], move |s| {
        let t = matrix(&s[0])?;
        if t.dim(0) != total_rows || t.dim(1) != cols {
            return Err(io_err(format!("{t} does not match [{total_rows}, {cols}]")));
        }
        Ok(Out::Q(quantize_slice(qtype, t, start, rows)?))
    })
}

/// Quantizes several 2-D `[rows_i, cols]` tensors as one `[sum rows_i, cols]` tensor, in order. Every part must have
/// `rows_each` rows and `cols` columns where those are not 0.
fn stack(cache_name: &str, sources: &[String], qtype: QType, rows_each: usize, cols: usize) -> Rule {
    rule(cache_name, sources.to_vec(), move |s| {
        let width = matrix(&s[0])?.dim(1);
        let mut starts = vec![0usize; s.len() + 1];
        for (i, src) in s.iter().enumerate() {
            let t = matrix(src)?;
            if t.dim(1) != width || (cols > 0 && t.dim(1) != cols) || (rows_each > 0 && t.dim(0) != rows_each) {
                return Err(io_err(format!(
                    "cannot stack {t}: expected [{}, {}]",
                    star(rows_each),
                    if cols > 0 { cols } else { width }
                )));
            }
            starts[i + 1] = starts[i] + t.dim(0);
        }
        let total = starts[s.len()];
        let q = quantize_with(qtype, total, width, &|r, dst| {
            let i = starts.partition_point(|&b| b <= r) - 1;
            s[i].tensor.to_float((r - starts[i]) * width, dst)
        })?;
        Ok(Out::Q(q))
    })
}

/// Quantizes a 3-D `[a, b, c]` tensor of exactly `shape` as `[a*b, c]` (row-major, no data moves).
fn flatten3d(cache_name: &str, source: &str, qtype: QType, shape: [usize; 3]) -> Rule {
    rule(cache_name, vec![source.to_string()], move |s| {
        let t = &s[0].tensor;
        if t.shape.len() != 3 || (0..3).any(|i| t.dim(i) != shape[i]) {
            return Err(io_err(format!("{t} does not match {:?}", shape.map(|d| d as i64))));
        }
        if s[0].computed {
            return Err(io_err(format!("stacked expert tensor {} is MLX- or FP8-quantized: not supported, use the bf16 checkpoint", t.name)));
        }
        let flat = Tensor::new(t.name.clone(), t.dtype, vec![(shape[0] * shape[1]) as i64, shape[2] as i64], t.data.clone());
        Ok(Out::Q(quantize_slice(qtype, &flat, 0, flat.dim(0))?))
    })
}

/// Stores a tensor of any rank as a flat f32 vector under `cache_name`.
fn f32_of(cache_name: &str, source: &str) -> Rule {
    rule(cache_name, vec![source.to_string()], |s| Ok(Out::F(s[0].tensor.to_float_vec()?)))
}

/// Gemma norm gains: the checkpoint stores `w`, the model applies `1 + w` (exact in f32, as in transformers).
fn f32_plus_one(cache_name: &str, source: &str) -> Rule {
    rule(cache_name, vec![source.to_string()], |s| Ok(Out::F(fold_norm_gain(&s[0].tensor.to_float_vec()?))))
}

/// Mamba's `A = -exp(A_log)`: the scan only ever uses that form.
fn neg_exp(cache_name: &str, source: &str) -> Rule {
    rule(cache_name, vec![source.to_string()], |s| {
        let mut v = s[0].tensor.to_float_vec()?;
        for x in &mut v {
            *x = (-f64::from(*x).exp()) as f32;
        }
        Ok(Out::F(v))
    })
}

/// A cache tensor of zeros (a conv bias the checkpoint does not have).
fn zeros(cache_name: &str, n: usize) -> Rule {
    rule(cache_name, Vec::new(), move |_| Ok(Out::F(vec![0.0; n])))
}

/// Quantizes rows gathered from several 2-D `[rows_of[i], cols]` sources as one tensor: output row `r` is row
/// `map[r].1` of source `map[r].0`. A pure row permutation, so it quantizes exactly like the rows in place.
fn gather(cache_name: &str, sources: &[String], qtype: QType, map: Vec<(usize, usize)>, rows_of: Vec<usize>, cols: usize) -> Rule {
    rule(cache_name, sources.to_vec(), move |s| {
        for (i, src) in s.iter().enumerate() {
            let t = matrix(src)?;
            if t.dim(0) != rows_of[i] || t.dim(1) != cols {
                return Err(io_err(format!("{t} does not match [{}, {cols}]", rows_of[i])));
            }
        }
        let q = quantize_with(qtype, map.len(), cols, &|r, dst| {
            let (src, row) = map[r];
            s[src].tensor.to_float(row * cols, dst)
        })?;
        Ok(Out::Q(q))
    })
}

/// `[E, 2m]` biases -> `[E * 2m]` in the order of the stacked rows (`col[j]` = source column of row j).
fn reorder_bias(cache_name: &str, source: &str, experts: usize, col: Vec<usize>) -> Rule {
    rule(cache_name, vec![source.to_string()], move |s| {
        let t = &s[0].tensor;
        let n = col.len();
        if t.shape != [experts as i64, n as i64] {
            return Err(io_err(format!("{t} does not match [{experts}, {n}]")));
        }
        let src = t.to_float_vec()?;
        let mut out = vec![0f32; experts * n];
        for x in 0..experts {
            for j in 0..n {
                out[x * n + j] = src[x * n + col[j]];
            }
        }
        Ok(Out::F(out))
    })
}

/// The experts of a transposed stacked tensor `[E, in, out]` (the matmul is `x @ W[e]`) as a quantized `[E * out, in]`
/// tensor whose row `j` of expert `e` is column `col[j]` of `W[e]`. Expert by expert, so only one expert's floats are in
/// memory next to the result.
fn transposed_experts(cache_name: &str, source: &str, qtype: QType, experts: usize, inn: usize, out: usize, col: Vec<usize>) -> Rule {
    rule(cache_name, vec![source.to_string()], move |s| {
        let t = &s[0].tensor;
        if t.shape != [experts as i64, inn as i64, out as i64] {
            return Err(io_err(format!("{t} does not match [{experts}, {inn}, {out}]")));
        }
        let mut all = QTensorBuilder::try_new(qtype, experts * out, inn)?;
        let mut slab = vec![0f32; inn * out];
        for x in 0..experts {
            t.to_float(x * inn * out, &mut slab)?;
            let part = quantize_with(qtype, out, inn, &|r, dst| {
                let c = col[r];
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = slab[i * out + c];
                }
                Ok(())
            })?;
            all.set_rows(x * out, &part)?;
        }
        Ok(Out::Q(all.finish()))
    })
}

/// Element `k` (0..31) of a checkpoint MXFP4 block: even elements in the low nibble of byte k/2, odd ones in the high.
fn nibble(packed: &[u8], k: usize) -> u8 {
    let v = packed[k >> 1];
    if k & 1 == 0 { v & 0xF } else { v >> 4 }
}

/// MXFP4 experts as ggml `MXFP4` blocks. `source` names the pair `source_blocks` / `source_scales` of shape
/// `[E, src_rows, cols/32, 16]` / `[E, src_rows, cols/32]`; the result has `E * row_map.len()` rows, row `r` of expert
/// `e` being source row `row_map[r]` of expert `e`. The checkpoint packs element `2i` in the low and `2i + 1` in the high
/// nibble of byte `i`; ggml puts element `j` in the low and `j + 16` in the high nibble of byte `j`. The e8m0 scale byte
/// and the e2m1 code are the same in both.
fn mxfp4(cache_name: &str, source: &str, experts: usize, src_rows: usize, cols: usize, row_map: Vec<usize>) -> Rule {
    rule(cache_name, vec![format!("{source}_blocks"), format!("{source}_scales")], move |s| {
        let (blocks, scales) = (&s[0].tensor, &s[1].tensor);
        let nb = cols / 32;
        let (e, sr, nbl) = (experts as i64, src_rows as i64, nb as i64);
        if !cols.is_multiple_of(32)
            || blocks.shape != [e, sr, nbl, 16]
            || scales.shape != [e, sr, nbl]
            || blocks.dtype != DType::U8
            || scales.dtype != DType::U8
        {
            return Err(io_err(format!(
                "{blocks} / {scales} do not match MXFP4 [{experts}, {src_rows}, {nb}, 16] / [{experts}, {src_rows}, {nb}]"
            )));
        }
        let out_rows = row_map.len();
        let rows = experts * out_rows;
        let mut out = QTensorBuilder::try_new(QType::MXFP4, rows, cols)?;
        let row_bytes = nb * 17;
        let fill = |first_row: usize, chunk: &mut [u8]| {
            for (i, row_buf) in chunk.chunks_exact_mut(row_bytes).enumerate() {
                let row = first_row + i;
                let x = row / out_rows;
                let src_row = row_map[row % out_rows];
                for b in 0..nb {
                    let idx = (x * src_rows + src_row) * nb + b;
                    let packed = &blocks.data[idx * 16..idx * 16 + 16];
                    let blk = &mut row_buf[b * 17..b * 17 + 17];
                    blk[0] = scales.data[idx];
                    for j in 0..16 {
                        blk[1 + j] = nibble(packed, j) | (nibble(packed, j + 16) << 4);
                    }
                }
            }
        };
        let buf = &mut out.data_mut()[..rows * row_bytes];
        let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).min(rows.max(1));
        let per = rows.div_ceil(workers).max(1);
        std::thread::scope(|scope| {
            for (k, chunk) in buf.chunks_mut(per * row_bytes).enumerate() {
                let fill = &fill;
                scope.spawn(move || fill(k * per, chunk));
            }
        });
        Ok(Out::Q(out.finish()))
    })
}

// ------------------------------------------------------------------------------------------------------ plan

/// Builds the ordered conversion units of an architecture. How a checkpoint spells a tensor (Phi-3's fused `qkv_proj`,
/// GLM's fused `gate_up_proj`, 3-D expert tensors, multimodal prefixes) is detected from the shard map, not from the
/// spec: it is a layout of the files, not of the model.
struct Planner<'a> {
    arch: &'a Architecture,
    quant: QType,
    /// Format of the embedding and the LM head (Q8_0 unless the head-quant setting says otherwise).
    head: QType,
    shard_of: &'a HashMap<String, String>,
}

impl Planner<'_> {
    fn has(&self, name: &str) -> bool {
        self.shard_of.contains_key(name)
    }

    fn plan(&self) -> Result<Vec<Unit>> {
        match self.arch {
            Architecture::Mamba(m) => Ok(self.plan_mamba(m)),
            Architecture::Decoder(d) => Ok(self.plan_decoder(d)),
            Architecture::Qwen3Next(q) => Ok(self.plan_qwen3next(q)),
            Architecture::Hybrid(h) => self.plan_hybrid(h),
        }
    }

    /// A norm weight under its own name, with the Gemma `1 + w` folded in where the family needs it.
    fn norm(&self, name: &str) -> Rule {
        if self.arch.core().norm_plus_one { f32_plus_one(name, name) } else { f32_of(name, name) }
    }

    /// Final norm, plus the LM head (in the head format) when the checkpoint has an untied one.
    fn final_rules(&self, final_norm: Rule) -> Vec<Rule> {
        let mut rules = vec![final_norm];
        if !self.arch.core().tied_embeddings && self.has(LM_HEAD) {
            rules.push(quantize(LM_HEAD, self.head));
        }
        rules
    }

    /// Embedding, one unit per layer, final norm + head. A layer's rules follow its `LayerSpec`: the norms the checkpoint
    /// has, the attention variant (grouped-query with optional biases, or MLA) and the MLP variant (dense, or the stacked
    /// experts).
    fn plan_decoder(&self, d: &Decoder) -> Vec<Unit> {
        let dim = d.core.dim;
        let quant = self.quant;
        let mut units = vec![Unit { id: "embed".into(), rules: vec![quantize(EMBED, self.head)] }];
        for l in 0..d.core.layers {
            let spec = &d.layers[l];
            let p = format!("model.layers.{l}.");
            let mut rules = Vec::new();
            for n in self.layer_norms(&p) {
                rules.push(self.norm(&n));
            }
            if self.has(&format!("{p}layer_scalar")) {
                rules.push(f32_of(&format!("{p}layer_scalar"), &format!("{p}layer_scalar")));
            }
            match &spec.attn {
                Attention::Gqa(g) => {
                    if g.bias {
                        // q/k/v projection biases (Qwen2, GLM), stored as f32 under their checkpoint names
                        for n in ["q_proj", "k_proj", "v_proj"] {
                            let name = format!("{p}self_attn.{n}.bias");
                            rules.push(f32_of(&name, &name));
                        }
                    }
                    if self.has(&format!("{p}self_attn.qkv_proj.weight")) {
                        // Phi-3: [q rows | k rows | v rows] -> the three cache tensors, so the backends see a plain Llama layer
                        let qkv = format!("{p}self_attn.qkv_proj.weight");
                        let (q, kv) = (g.q_dim(), g.kv_dim());
                        rules.push(split_rows(&format!("{p}self_attn.q_proj.weight"), &qkv, quant, 0, q, q + 2 * kv, dim));
                        rules.push(split_rows(&format!("{p}self_attn.k_proj.weight"), &qkv, quant, q, kv, q + 2 * kv, dim));
                        rules.push(split_rows(&format!("{p}self_attn.v_proj.weight"), &qkv, quant, q + kv, kv, q + 2 * kv, dim));
                        rules.push(quantize(&format!("{p}self_attn.o_proj.weight"), quant));
                    } else {
                        // Gemma 4's full-attention layers have no v_proj: the value is the key projection's output
                        let names: &[&str] = if g.k_eq_v { &["q_proj", "k_proj", "o_proj"] } else { &["q_proj", "k_proj", "v_proj", "o_proj"] };
                        for n in names {
                            rules.push(quantize(&format!("{p}self_attn.{n}.weight"), quant));
                        }
                    }
                    if g.out_bias {
                        let name = format!("{p}self_attn.o_proj.bias");
                        rules.push(f32_of(&name, &name));
                    }
                    if g.sinks {
                        let name = format!("{p}self_attn.sinks");
                        rules.push(f32_of(&name, &name));
                    }
                }
                Attention::Mla(m) => rules.extend(self.mla_rules(&p, m, dim)),
            }
            match &spec.mlp {
                Mlp::Moe(m) => rules.extend(self.moe_rules(&p, m, dim)),
                Mlp::Dense(_) => {
                    let f = self.ffn_name(&p); // Llama 4 calls its dense MLP feed_forward
                    if self.has(&format!("{p}mlp.gate_up_proj.weight")) {
                        // GLM: gate_up_proj is already [gate; up] stacked, the layout of mlp.gate_up
                        rules.push(quantize_as(&format!("{p}mlp.gate_up"), &format!("{p}mlp.gate_up_proj.weight"), quant, 0, 0));
                    } else {
                        rules.push(stack(&format!("{p}mlp.gate_up"), &[format!("{f}gate_proj.weight"), format!("{f}up_proj.weight")], quant, 0, 0));
                    }
                    rules.push(quantize_as(&format!("{p}mlp.down_proj.weight"), &format!("{f}down_proj.weight"), quant, 0, 0));
                }
            }
            units.push(Unit { id: format!("layer.{l}"), rules });
        }
        units.push(Unit { id: "final".into(), rules: self.final_rules(self.norm(FINAL_NORM)) });
        units
    }

    /// DeepSeek attention. `kv_a_proj_with_mqa [kvLora + rope, dim]` is stored as two tensors, `kv_a_latent.weight` (first
    /// kvLora rows) and `k_pe_proj.weight` (last rope rows).
    fn mla_rules(&self, p: &str, d: &Mla, dim: usize) -> Vec<Rule> {
        let at = format!("{p}self_attn.");
        let quant = self.quant;
        let mut rules = Vec::new();
        if d.q_lora_rank > 0 {
            rules.push(f32_of(&format!("{at}q_a_layernorm.weight"), &format!("{at}q_a_layernorm.weight")));
            rules.push(quantize(&format!("{at}q_a_proj.weight"), quant));
            rules.push(quantize(&format!("{at}q_b_proj.weight"), quant));
        } else {
            rules.push(quantize(&format!("{at}q_proj.weight"), quant));
        }
        rules.push(f32_of(&format!("{at}kv_a_layernorm.weight"), &format!("{at}kv_a_layernorm.weight")));
        let kva = format!("{at}kv_a_proj_with_mqa.weight");
        let total = d.latent_dim();
        rules.push(split_rows(&format!("{at}kv_a_latent.weight"), &kva, quant, 0, d.kv_lora_rank, total, dim));
        rules.push(split_rows(&format!("{at}k_pe_proj.weight"), &kva, quant, d.kv_lora_rank, d.rope, total, dim));
        rules.push(quantize(&format!("{at}kv_b_proj.weight"), quant));
        rules.push(quantize(&format!("{at}o_proj.weight"), quant));
        rules
    }

    /// A MoE layer: the f32 router, DeepSeek's shared experts (stacked gate/up, down) and V3 correction bias, then the
    /// experts. Two checkpoint layouts exist: per-expert 2-D tensors (`mlp.experts.N.gate_proj.weight`, router
    /// `mlp.gate.weight`; transformers <= 4.53) and fused 3-D tensors (`mlp.experts.gate_up_proj` `[E, 2m, dim]`,
    /// `mlp.experts.down_proj [E, dim, m]`, router `mlp.router.weight`). Both end up as the same stacked `[E*2m, dim]` and
    /// `[E*dim, m]` matrices.
    fn moe_rules(&self, p: &str, moe: &Moe, dim: usize) -> Vec<Rule> {
        let (e, m) = (moe.experts, moe.moe_dim);
        let quant = self.quant;
        if matches!(moe.router, Router::TopLogits { .. }) {
            return self.top_logits_rules(p, moe, dim);
        }
        let mut rules = vec![f32_of(&format!("{p}mlp.router"), &self.router_name(p))];
        if let Some(shared) = moe.shared {
            let sp = format!("{p}mlp.shared_experts.");
            rules.push(stack(&format!("{p}mlp.shared.gate_up"), &[format!("{sp}gate_proj.weight"), format!("{sp}up_proj.weight")], quant, shared.hidden, 0));
            rules.push(quantize_as(&format!("{p}mlp.shared.down"), &format!("{sp}down_proj.weight"), quant, 0, shared.hidden));
        }
        if matches!(&moe.router, Router::DeepSeek(r) if r.has_bias()) {
            rules.push(f32_of(&format!("{p}mlp.router_bias"), &format!("{p}mlp.gate.e_score_correction_bias")));
        }
        if self.has(&format!("{p}mlp.experts.gate_up_proj")) {
            rules.push(flatten3d(&format!("{p}mlp.experts.gate_up"), &format!("{p}mlp.experts.gate_up_proj"), quant, [e, 2 * m, dim]));
            rules.push(flatten3d(&format!("{p}mlp.experts.down"), &format!("{p}mlp.experts.down_proj"), quant, [e, dim, m]));
            return rules;
        }
        let mut gate_up = Vec::with_capacity(2 * e);
        let mut downs = Vec::with_capacity(e);
        for i in 0..e {
            let ep = format!("{p}mlp.experts.{i}.");
            gate_up.push(format!("{ep}gate_proj.weight")); // rows [i*2m, i*2m+m) = gate_i
            gate_up.push(format!("{ep}up_proj.weight")); // rows [i*2m+m, (i+1)*2m) = up_i
            downs.push(format!("{ep}down_proj.weight"));
        }
        rules.push(stack(&format!("{p}mlp.experts.gate_up"), &gate_up, quant, m, 0));
        rules.push(stack(&format!("{p}mlp.experts.down"), &downs, quant, 0, m));
        rules
    }

    /// The checkpoint's name for the feed-forward block of the layer with prefix `p`: Llama 4 says feed_forward, the
    /// others mlp.
    fn ffn_name(&self, p: &str) -> String {
        for n in ["router.weight", "gate_proj.weight", "experts.gate_up_proj"] {
            if self.has(&format!("{p}feed_forward.{n}")) {
                return format!("{p}feed_forward.");
            }
        }
        format!("{p}mlp.")
    }

    /// The MoE of gpt-oss and Llama 4 (`Router::TopLogits`): the f32 router (+ bias), Llama 4's shared expert and the
    /// experts. Their checkpoints store each stacked tensor transposed (`gate_up_proj [E, dim, 2m]`, `down_proj [E, m,
    /// dim]`, so the matmul is `x @ W`), either as bf16 / f32 (quantized to `quant` here, gate and up columns alternating
    /// for gpt-oss, as two blocks for Llama 4) or, gpt-oss as released, as MXFP4: `*_blocks [E, rows, cols/32, 16]` with
    /// `*_scales [E, rows, cols/32]`, which is repacked block for block into the ggml MXFP4 layout the kernels read in
    /// place (the nibbles of a block are reordered, the scale byte is the same e8m0) with gate and up as two tensors.
    /// Biases go to f32 with gate then up per expert.
    fn top_logits_rules(&self, p: &str, moe: &Moe, dim: usize) -> Vec<Rule> {
        let (e, m) = (moe.experts, moe.moe_dim);
        let quant = self.quant;
        let f = self.ffn_name(p);
        let mut rules = vec![f32_of(&format!("{p}mlp.router"), &format!("{f}router.weight"))];
        if matches!(moe.router, Router::TopLogits { bias: true, .. }) {
            rules.push(f32_of(&format!("{p}mlp.router_bias"), &format!("{f}router.bias")));
        }
        if let Some(shared) = moe.shared {
            let sp = format!("{f}shared_expert.");
            rules.push(stack(&format!("{p}mlp.shared.gate_up"), &[format!("{sp}gate_proj.weight"), format!("{sp}up_proj.weight")], quant, shared.hidden, 0));
            rules.push(quantize_as(&format!("{p}mlp.shared.down"), &format!("{sp}down_proj.weight"), quant, 0, shared.hidden));
        }
        let es = &moe.spec;
        // output row j of an expert's [gate; up] block -> the column of the checkpoint's 2m fused output columns
        let gu_col: Vec<usize> = (0..2 * m)
            .map(|j| {
                let g = if j < m { j } else { j - m };
                if es.interleaved { 2 * g + usize::from(j >= m) } else { j }
            })
            .collect();
        if es.bias {
            rules.push(reorder_bias(&format!("{p}mlp.experts.gate_up_bias"), &format!("{f}experts.gate_up_proj_bias"), e, gu_col.clone()));
            rules.push(f32_of(&format!("{p}mlp.experts.down_bias"), &format!("{f}experts.down_proj_bias")));
        }
        let all: Vec<usize> = (0..dim).collect();
        if self.has(&format!("{f}experts.gate_up_proj_blocks")) {
            let gate = gu_col[..m].to_vec();
            let up = gu_col[m..].to_vec();
            rules.push(mxfp4(&format!("{p}mlp.experts.gate"), &format!("{f}experts.gate_up_proj"), e, 2 * m, dim, gate));
            rules.push(mxfp4(&format!("{p}mlp.experts.up"), &format!("{f}experts.gate_up_proj"), e, 2 * m, dim, up));
            rules.push(mxfp4(&format!("{p}mlp.experts.down"), &format!("{f}experts.down_proj"), e, dim, m, all));
            return rules;
        }
        rules.push(transposed_experts(&format!("{p}mlp.experts.gate_up"), &format!("{f}experts.gate_up_proj"), quant, e, dim, 2 * m, gu_col));
        rules.push(transposed_experts(&format!("{p}mlp.experts.down"), &format!("{f}experts.down_proj"), quant, e, m, dim, all));
        rules
    }

    fn layer_norms(&self, p: &str) -> Vec<String> {
        [
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "post_self_attn_layernorm.weight",
            "post_mlp_layernorm.weight",
        ]
        .iter()
        .map(|n| format!("{p}{n}"))
        .filter(|n| self.has(n))
        .collect()
    }

    fn router_name(&self, p: &str) -> String {
        if self.has(&format!("{p}mlp.gate.weight")) { format!("{p}mlp.gate.weight") } else { format!("{p}mlp.router.weight") }
    }

    /// Embedding, one unit per Mamba block, final norm (+ lm_head if the checkpoint has an untied one).
    fn plan_mamba(&self, m: &MambaArch) -> Vec<Unit> {
        let quant = self.quant;
        let mut units = vec![Unit { id: "embed".into(), rules: vec![quantize("backbone.embeddings.weight", self.head)] }];
        for l in 0..m.core.layers {
            let p = format!("backbone.layers.{l}.");
            let q = format!("{p}mixer.");
            let mut rules = vec![f32_of(&format!("{p}norm.weight"), &format!("{p}norm.weight"))];
            rules.push(quantize(&format!("{q}in_proj.weight"), quant));
            rules.push(f32_of(&format!("{q}conv1d.weight"), &format!("{q}conv1d.weight")));
            if m.conv_bias {
                rules.push(f32_of(&format!("{q}conv1d.bias"), &format!("{q}conv1d.bias")));
            }
            rules.push(quantize(&format!("{q}x_proj.weight"), quant));
            // dt_proj has dt_rank columns (48 for mamba-130m: not a multiple of the block size): stays f32
            rules.push(f32_of(&format!("{q}dt_proj.weight"), &format!("{q}dt_proj.weight")));
            rules.push(f32_of(&format!("{q}dt_proj.bias"), &format!("{q}dt_proj.bias")));
            rules.push(neg_exp(&format!("{q}A"), &format!("{q}A_log")));
            rules.push(f32_of(&format!("{q}D"), &format!("{q}D")));
            rules.push(quantize(&format!("{q}out_proj.weight"), quant));
            units.push(Unit { id: format!("layer.{l}"), rules });
        }
        let fin = "backbone.norm_f.weight";
        units.push(Unit { id: "final".into(), rules: self.final_rules(f32_of(fin, fin)) });
        units
    }

    /// Embedding, one unit per layer, final norm + head. The zero-centred norms (input / post-attention / q / k / final)
    /// get their `1 + w` folded in; the DeltaNet's gated norm is stored as is. `in_proj_qkvz` and `in_proj_ba` (rows
    /// grouped per key head: [q k v z] and [b a] of each group) become one `linear_attn.in_proj` with the rows [q | k | v
    /// | z | b | a], each part in head order; `q_proj` (per head: headDim query rows then headDim gate rows) becomes
    /// `q_proj` and `q_gate`. The shared expert is stored like DeepSeek's (`mlp.shared.gate_up` / `mlp.shared.down`) plus
    /// its gate vector. The multi-token-prediction tensors (`mtp.*`) are never read.
    fn plan_qwen3next(&self, q: &Qwen3NextArch) -> Vec<Unit> {
        let dim = q.core.dim;
        let quant = self.quant;
        let mut units = vec![Unit { id: "embed".into(), rules: vec![quantize(EMBED, self.head)] }];
        for l in 0..q.core.layers {
            let p = format!("model.layers.{l}.");
            let mut rules = vec![
                f32_plus_one(&format!("{p}input_layernorm.weight"), &format!("{p}input_layernorm.weight")),
                f32_plus_one(&format!("{p}post_attention_layernorm.weight"), &format!("{p}post_attention_layernorm.weight")),
            ];
            if q.is_full(l) {
                let a = format!("{p}self_attn.");
                let g: &Gqa = &q.attention;
                let hd = g.head_dim;
                let mut q_rows = Vec::with_capacity(g.q_dim());
                let mut gate_rows = Vec::with_capacity(g.q_dim());
                for h in 0..g.heads {
                    for i in 0..hd {
                        q_rows.push((0, h * 2 * hd + i));
                        gate_rows.push((0, h * 2 * hd + hd + i));
                    }
                }
                let q_proj = format!("{a}q_proj.weight");
                rules.push(gather(&q_proj, std::slice::from_ref(&q_proj), quant, q_rows, vec![2 * g.q_dim()], dim));
                rules.push(gather(&format!("{a}q_gate"), std::slice::from_ref(&q_proj), quant, gate_rows, vec![2 * g.q_dim()], dim));
                rules.push(quantize(&format!("{a}k_proj.weight"), quant));
                rules.push(quantize(&format!("{a}v_proj.weight"), quant));
                rules.push(quantize(&format!("{a}o_proj.weight"), quant));
                rules.push(f32_plus_one(&format!("{a}q_norm.weight"), &format!("{a}q_norm.weight")));
                rules.push(f32_plus_one(&format!("{a}k_norm.weight"), &format!("{a}k_norm.weight")));
            } else {
                let a = format!("{p}linear_attn.");
                let d = &q.delta_net;
                let (nk, dk) = (d.key_heads, d.key_dim);
                let rv = d.group() * d.value_dim; // v (and z) rows per key-head group
                let r = d.group();
                let group = 2 * dk + 2 * rv;
                let mut rows = Vec::with_capacity(d.proj_dim());
                for part in 0..4 {
                    // q, k, v, z
                    let start = [0, dk, 2 * dk, 2 * dk + rv][part];
                    let len = if part < 2 { dk } else { rv };
                    for g in 0..nk {
                        for i in 0..len {
                            rows.push((0, g * group + start + i));
                        }
                    }
                }
                for part in 0..2 {
                    // b, a
                    for g in 0..nk {
                        for j in 0..r {
                            rows.push((1, g * 2 * r + part * r + j));
                        }
                    }
                }
                rules.push(gather(&format!("{a}in_proj"), &[format!("{a}in_proj_qkvz.weight"), format!("{a}in_proj_ba.weight")], quant, rows, vec![nk * group, nk * 2 * r], dim));
                rules.push(f32_of(&format!("{a}conv1d.weight"), &format!("{a}conv1d.weight")));
                rules.push(neg_exp(&format!("{a}A"), &format!("{a}A_log")));
                rules.push(f32_of(&format!("{a}dt_bias"), &format!("{a}dt_bias")));
                rules.push(f32_of(&format!("{a}norm.weight"), &format!("{a}norm.weight")));
                rules.push(quantize(&format!("{a}out_proj.weight"), quant));
            }
            match &q.mlps[l] {
                Mlp::Moe(m) => {
                    let routed = Moe { shared: None, spec: crate::mlp::ExpertSpec::PLAIN, ..m.clone() };
                    rules.extend(self.moe_rules(&p, &routed, dim));
                    let sp = format!("{p}mlp.shared_expert.");
                    let sh = m.shared.map_or(0, |s| s.hidden);
                    rules.push(stack(&format!("{p}mlp.shared.gate_up"), &[format!("{sp}gate_proj.weight"), format!("{sp}up_proj.weight")], quant, sh, 0));
                    rules.push(quantize_as(&format!("{p}mlp.shared.down"), &format!("{sp}down_proj.weight"), quant, 0, sh));
                    rules.push(f32_of(&format!("{p}mlp.shared_gate"), &format!("{p}mlp.shared_expert_gate.weight")));
                }
                Mlp::Dense(_) => {
                    rules.push(stack(&format!("{p}mlp.gate_up"), &[format!("{p}mlp.gate_proj.weight"), format!("{p}mlp.up_proj.weight")], quant, 0, 0));
                    rules.push(quantize(&format!("{p}mlp.down_proj.weight"), quant));
                }
            }
            units.push(Unit { id: format!("layer.{l}"), rules });
        }
        units.push(Unit { id: "final".into(), rules: self.final_rules(f32_plus_one(FINAL_NORM, FINAL_NORM)) });
        units
    }

    /// Granite 4, Nemotron-H and Jamba under the canonical names of `HybridLayer`: `input_layernorm` /
    /// `post_attention_layernorm` for the one or two norms of a layer, `self_attn.*`, `mixer.*` for the state-space blocks
    /// (`A = -exp(A_log)`, a zero conv bias when absent, Jamba's three norms as `dt_norm` / `b_norm` / `c_norm`),
    /// `mlp.gate_up` / `mlp.down_proj.weight` for a dense block (Granite's `shared_mlp.input_linear` is already
    /// [gate; up]; Nemotron-H's `up_proj` has no gate) and the MoE tensors as for the decoders. Where the checkpoints name
    /// things: Granite `model.layers.N.mamba` / `.self_attn` / `.shared_mlp` / `.block_sparse_moe`, Nemotron-H
    /// `backbone.layers.N.norm` / `.mixer`, Jamba `model.layers.N.mamba` / `.self_attn` / `.feed_forward` /
    /// `pre_ff_layernorm`.
    fn plan_hybrid(&self, h: &HybridArch) -> Result<Vec<Unit>> {
        let ty = h.core.model_type.as_str();
        let (nemo, jamba) = (ty == "nemotron_h", ty == "jamba");
        let dim = h.core.dim;
        let quant = self.quant;
        let mut units = vec![Unit { id: "embed".into(), rules: vec![quantize_as(EMBED, if nemo { "backbone.embeddings.weight" } else { EMBED }, self.head, 0, 0)] }];
        for l in 0..h.core.layers {
            let spec = &h.layers[l];
            let sp = format!("{}{l}.", if nemo { "backbone.layers." } else { "model.layers." });
            let cp = format!("model.layers.{l}.");
            let mut rules = vec![f32_of(&format!("{cp}input_layernorm.weight"), &format!("{sp}{}", if nemo { "norm.weight" } else { "input_layernorm.weight" }))];
            if spec.mixer != Mixer::None && spec.ffn.is_some() {
                rules.push(f32_of(&format!("{cp}post_attention_layernorm.weight"), &format!("{sp}{}", if jamba { "pre_ff_layernorm.weight" } else { "post_attention_layernorm.weight" })));
            }
            let ms = format!("{sp}{}", if nemo { "mixer." } else if spec.mixer == Mixer::Attention { "self_attn." } else { "mamba." });
            let mc = format!("{cp}mixer.");
            match spec.mixer {
                Mixer::Attention => {
                    for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
                        rules.push(quantize_as(&format!("{cp}self_attn.{n}.weight"), &format!("{ms}{n}.weight"), quant, 0, 0));
                    }
                }
                Mixer::Mamba2 => {
                    let m2 = h.mamba2.as_ref().ok_or_else(|| Error::invalid("a MAMBA2 layer without Mamba-2 parameters"))?;
                    rules.push(quantize_as(&format!("{mc}in_proj.weight"), &format!("{ms}in_proj.weight"), quant, 0, 0));
                    rules.push(f32_of(&format!("{mc}conv1d.weight"), &format!("{ms}conv1d.weight")));
                    rules.push(if self.has(&format!("{ms}conv1d.bias")) {
                        f32_of(&format!("{mc}conv1d.bias"), &format!("{ms}conv1d.bias"))
                    } else {
                        zeros(&format!("{mc}conv1d.bias"), m2.conv_dim())
                    });
                    rules.push(f32_of(&format!("{mc}dt_bias"), &format!("{ms}dt_bias")));
                    rules.push(neg_exp(&format!("{mc}A"), &format!("{ms}A_log")));
                    rules.push(f32_of(&format!("{mc}D"), &format!("{ms}D")));
                    rules.push(f32_of(&format!("{mc}norm.weight"), &format!("{ms}norm.weight")));
                    rules.push(quantize_as(&format!("{mc}out_proj.weight"), &format!("{ms}out_proj.weight"), quant, 0, 0));
                }
                Mixer::Mamba1 => {
                    let m1 = h.mamba1.as_ref().ok_or_else(|| Error::invalid("a MAMBA1 layer without Mamba-1 parameters"))?;
                    rules.push(quantize_as(&format!("{mc}in_proj.weight"), &format!("{ms}in_proj.weight"), quant, 0, 0));
                    rules.push(f32_of(&format!("{mc}conv1d.weight"), &format!("{ms}conv1d.weight")));
                    rules.push(if self.has(&format!("{ms}conv1d.bias")) {
                        f32_of(&format!("{mc}conv1d.bias"), &format!("{ms}conv1d.bias"))
                    } else {
                        zeros(&format!("{mc}conv1d.bias"), m1.d_inner)
                    });
                    rules.push(quantize_as(&format!("{mc}x_proj.weight"), &format!("{ms}x_proj.weight"), quant, 0, 0));
                    rules.push(f32_of(&format!("{mc}dt_proj.weight"), &format!("{ms}dt_proj.weight")));
                    rules.push(f32_of(&format!("{mc}dt_proj.bias"), &format!("{ms}dt_proj.bias")));
                    rules.push(neg_exp(&format!("{mc}A"), &format!("{ms}A_log")));
                    rules.push(f32_of(&format!("{mc}D"), &format!("{ms}D")));
                    rules.push(quantize_as(&format!("{mc}out_proj.weight"), &format!("{ms}out_proj.weight"), quant, 0, 0));
                    rules.push(f32_of(&format!("{mc}dt_norm.weight"), &format!("{ms}dt_layernorm.weight")));
                    rules.push(f32_of(&format!("{mc}b_norm.weight"), &format!("{ms}b_layernorm.weight")));
                    rules.push(f32_of(&format!("{mc}c_norm.weight"), &format!("{ms}c_layernorm.weight")));
                }
                Mixer::None => {}
            }
            match &spec.ffn {
                None => {}
                Some(Mlp::Dense(_)) => {
                    if nemo {
                        // a ReLU-squared MLP: up_proj and down_proj only
                        rules.push(quantize_as(&format!("{cp}mlp.gate_up"), &format!("{ms}up_proj.weight"), quant, 0, 0));
                        rules.push(quantize_as(&format!("{cp}mlp.down_proj.weight"), &format!("{ms}down_proj.weight"), quant, 0, 0));
                    } else if jamba {
                        let f = format!("{sp}feed_forward.");
                        rules.push(stack(&format!("{cp}mlp.gate_up"), &[format!("{f}gate_proj.weight"), format!("{f}up_proj.weight")], quant, 0, 0));
                        rules.push(quantize_as(&format!("{cp}mlp.down_proj.weight"), &format!("{f}down_proj.weight"), quant, 0, 0));
                    } else {
                        rules.push(quantize_as(&format!("{cp}mlp.gate_up"), &format!("{sp}shared_mlp.input_linear.weight"), quant, 0, 0));
                        rules.push(quantize_as(&format!("{cp}mlp.down_proj.weight"), &format!("{sp}shared_mlp.output_linear.weight"), quant, 0, 0));
                    }
                }
                Some(Mlp::Moe(m)) => {
                    let (e, md) = (m.experts, m.moe_dim);
                    if jamba {
                        let f = format!("{sp}feed_forward.");
                        rules.push(f32_of(&format!("{cp}mlp.router"), &format!("{f}router.weight")));
                        if self.has(&format!("{f}experts.gate_up_proj")) {
                            rules.push(flatten3d(&format!("{cp}mlp.experts.gate_up"), &format!("{f}experts.gate_up_proj"), quant, [e, 2 * md, dim]));
                            rules.push(flatten3d(&format!("{cp}mlp.experts.down"), &format!("{f}experts.down_proj"), quant, [e, dim, md]));
                        } else {
                            let mut gate_up = Vec::with_capacity(2 * e);
                            let mut downs = Vec::with_capacity(e);
                            for i in 0..e {
                                let ep = format!("{f}experts.{i}.");
                                gate_up.push(format!("{ep}gate_proj.weight"));
                                gate_up.push(format!("{ep}up_proj.weight"));
                                downs.push(format!("{ep}down_proj.weight"));
                            }
                            rules.push(stack(&format!("{cp}mlp.experts.gate_up"), &gate_up, quant, md, 0));
                            rules.push(stack(&format!("{cp}mlp.experts.down"), &downs, quant, 0, md));
                        }
                    } else {
                        // Granite: input_linear [E, 2m, dim] is [gate; up] per expert, output_linear [E, dim, m]
                        let f = format!("{sp}block_sparse_moe.");
                        let router = if self.has(&format!("{f}router.layer.weight")) { format!("{f}router.layer.weight") } else { format!("{f}router.weight") };
                        rules.push(f32_of(&format!("{cp}mlp.router"), &router));
                        if self.has(&format!("{f}input_linear.weight")) {
                            rules.push(flatten3d(&format!("{cp}mlp.experts.gate_up"), &format!("{f}input_linear.weight"), quant, [e, 2 * md, dim]));
                            rules.push(flatten3d(&format!("{cp}mlp.experts.down"), &format!("{f}output_linear.weight"), quant, [e, dim, md]));
                        } else {
                            rules.push(flatten3d(&format!("{cp}mlp.experts.gate_up"), &format!("{f}experts.gate_up_proj"), quant, [e, 2 * md, dim]));
                            rules.push(flatten3d(&format!("{cp}mlp.experts.down"), &format!("{f}experts.down_proj"), quant, [e, dim, md]));
                        }
                        rules.push(quantize_as(&format!("{cp}mlp.shared.gate_up"), &format!("{sp}shared_mlp.input_linear.weight"), quant, 0, 0));
                        rules.push(quantize_as(&format!("{cp}mlp.shared.down"), &format!("{sp}shared_mlp.output_linear.weight"), quant, 0, 0));
                    }
                }
            }
            units.push(Unit { id: format!("layer.{l}"), rules });
        }
        let final_norm = if nemo { "backbone.norm_f.weight" } else if jamba { "model.final_layernorm.weight" } else { FINAL_NORM };
        units.push(Unit { id: "final".into(), rules: self.final_rules(f32_of(FINAL_NORM, final_norm)) });
        Ok(units)
    }
}

// ------------------------------------------------------------------------------------------------------ shards

/// Maps the prefixes of multimodal checkpoints onto the plain names: `language_model.model.X` (Gemma 3 4B+ as released)
/// and `model.language_model.X` (transformers >= 4.52) become `model.X`. Vision / projector tensors keep their names and
/// are never read.
fn canonical_name(n: &str) -> String {
    if let Some(rest) = n.strip_prefix("language_model.model.") {
        format!("model.{rest}")
    } else if let Some(rest) = n.strip_prefix("model.language_model.") {
        format!("model.{rest}")
    } else if let Some(rest) = n.strip_prefix("language_model.lm_head.") {
        format!("lm_head.{rest}")
    } else {
        n.to_string()
    }
}

/// The checkpoint's tensors by canonical name, the shards they live in, and which of them are still to be read.
struct Sources<'a> {
    dir: &'a Path,
    provider: &'a dyn ShardProvider,
    /// canonical tensor name -> shard file name
    shard_of: HashMap<String, String>,
    /// canonical tensor name -> name in the checkpoint, only where they differ (multimodal Gemma prefixes)
    checkpoint_name: HashMap<String, String>,
    /// per shard: how many planned tensor reads are still outstanding
    remaining: HashMap<String, i64>,
    open: IndexMap<String, SafeTensors>,
    /// MLX-quantized checkpoint (packed weight + scales + biases per linear layer), or `None`.
    mlx: Option<MlxQuant>,
    /// FP8 block-quantized checkpoint (`weight` + `weight_scale_inv` per linear layer), or `None`.
    fp8: Option<Fp8Quant>,
}

impl<'a> Sources<'a> {
    fn new(dir: &'a Path, provider: &'a dyn ShardProvider) -> Result<Sources<'a>> {
        let mut s = Sources {
            dir,
            provider,
            shard_of: HashMap::new(),
            checkpoint_name: HashMap::new(),
            remaining: HashMap::new(),
            open: IndexMap::new(),
            mlx: None,
            fp8: None,
        };
        s.shard_of = s.shard_map()?;
        Ok(s)
    }

    /// tensor name -> shard file name: the `weight_map` of `model.safetensors.index.json` when there is one, otherwise the
    /// contents of `model.safetensors` (the same set `Hub::download` fetches; other `.safetensors` files in the directory
    /// are not part of the checkpoint).
    fn shard_map(&mut self) -> Result<HashMap<String, String>> {
        let index = self.dir.join("model.safetensors.index.json");
        let raw: Vec<(String, String)> = if index.is_file() {
            // The index is downloaded data: every shard name is validated before it reaches the provider, whose
            // low-disk implementation deletes dir/name.
            let mut v = Vec::new();
            for (k, shard) in safetensors::read_weight_map(&index)? {
                v.push((k, check_name(self.dir, &shard)?.to_string()));
            }
            v
        } else {
            let single = self.provider.ensure("model.safetensors")?;
            let file = single.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let st = SafeTensors::open(&single)?;
            st.tensors().keys().map(|n| (n.clone(), file.clone())).collect()
        };
        let mut m = HashMap::new();
        for (k, shard) in raw {
            let c = canonical_name(&k);
            if c != k {
                self.checkpoint_name.insert(c.clone(), k);
            }
            m.insert(c, shard);
        }
        Ok(m)
    }

    fn detect_quantization(&mut self, quant: QType) -> Result<()> {
        self.fp8 = if self.shard_of.keys().any(|n| n.ends_with(".weight_scale_inv")) { Some(Fp8Quant::read(self.dir)?) } else { None };
        if let Some(f) = &self.fp8 {
            eprintln!("FP8 checkpoint ({}x{} blocks): dequantized while converting to {quant}", f.block_rows, f.block_cols);
        }
        self.mlx = MlxQuant::read(self.dir)?;
        if let Some(m) = &self.mlx {
            let again = if quant == QType::Q4_0 && m.bits <= 4 { " (re-quantized once more; --model.quant q8 keeps the MLX values almost exactly)" } else { "" };
            eprintln!("MLX checkpoint ({}, {}-bit, groups of {}): dequantized while converting to {quant}{again}", m.mode.key(), m.bits, m.group_size);
        }
        Ok(())
    }

    /// Counts the planned reads per shard (a skipped unit's reads count too: they are consumed by [`Sources::done`]).
    fn plan_reads(&mut self, units: &[Unit]) {
        for u in units {
            for name in u.inputs() {
                if let Some(shard) = self.shard_of.get(&name) {
                    *self.remaining.entry(shard.clone()).or_insert(0) += 1;
                }
            }
        }
    }

    fn tensor(&mut self, name: &str) -> Result<Src> {
        let Some(shard) = self.shard_of.get(name).cloned() else {
            return Err(io_err(format!("tensor not found in checkpoint: {name}")));
        };
        if !self.open.contains_key(&shard) {
            let path = self.provider.ensure(check_name(self.dir, &shard)?)?;
            self.open.insert(shard.clone(), SafeTensors::open(&path)?);
        }
        let ck = self.checkpoint_name.get(name).map_or(name, String::as_str);
        let t = self.open[&shard].get(ck)?.clone();
        if let Some(fp8) = self.fp8
            && matches!(t.dtype, DType::F8_E4M3 | DType::F8_E5M2)
            && self.shard_of.contains_key(&format!("{name}_scale_inv"))
        {
            let scale = self.tensor(&format!("{name}_scale_inv"))?;
            return Ok(Src { tensor: fp8.dequantized(name, &t, &scale.tensor)?, computed: true });
        }
        if let Some(mlx) = self.mlx
            && t.dtype == DType::U32
            && let Some(base) = name.strip_suffix(".weight")
        {
            let has_scales = self.shard_of.contains_key(&format!("{base}.scales"));
            if has_scales && mlx.mode != mlx_quant::Mode::Affine {
                let scales = self.tensor(&format!("{base}.scales"))?;
                return Ok(Src { tensor: mlx.dequantized(name, &t, &scales.tensor, None)?, computed: true });
            }
            if has_scales && self.shard_of.contains_key(&format!("{base}.biases")) {
                let scales = self.tensor(&format!("{base}.scales"))?;
                let biases = self.tensor(&format!("{base}.biases"))?;
                return Ok(Src { tensor: mlx.dequantized(name, &t, &scales.tensor, Some(&biases.tensor))?, computed: true });
            }
        }
        Ok(Src { tensor: t, computed: false })
    }

    /// Marks a planned tensor read consumed; closes and releases its shard once nothing else in it is needed.
    fn done(&mut self, name: &str) {
        let Some(shard) = self.shard_of.get(name).cloned() else { return };
        if let Some(left) = self.remaining.get_mut(&shard) {
            *left -= 1;
            if *left <= 0 {
                self.release(&shard);
            }
        }
    }

    /// Closes `shard` if it is open and hands it back to the provider (which may delete it).
    fn release(&mut self, shard: &str) {
        self.remaining.remove(shard);
        self.open.shift_remove(shard);
        let released = check_name(self.dir, shard).and_then(|n| self.provider.release(n));
        if let Err(e) = released {
            eprintln!("warning: could not release {shard}: {e}");
        }
    }
}

// ------------------------------------------------------------------------------------------------------ driver

/// The converter of a build with `ModelConverter`: [`crate::model_weights::ModelWeights::load`] calls it when no cache
/// exists.
pub struct ModelConverter;

impl Converter for ModelConverter {
    fn convert(&self, dir: &Path, arch: &Architecture, quant: QType, head: QType, shards: &dyn ShardProvider, identity: Option<&str>) -> Result<()> {
        convert(dir, arch, quant, head, shards, identity)
    }
}

/// Converts the checkpoint in `dir` into `jllm-<quant>[-h6k].bin` / `.json` (`ModelConverter.convert`). A conversion
/// interrupted by a crash is resumed from the units recorded in `jllm-<quant>.partial.json` (see [`Writer`]).
///
/// `identity` is `repo@revision` the checkpoint was requested as, recorded in the cache together with the provider's
/// commit; `None` for local files. The embedding and the LM head are stored as `head`.
pub fn convert(dir: &Path, arch: &Architecture, quant: QType, head: QType, provider: &dyn ShardProvider, identity: Option<&str>) -> Result<()> {
    let t0 = Instant::now();
    let mut src = Sources::new(dir, provider)?;
    src.detect_quantization(quant)?;
    let units = Planner { arch, quant, head, shard_of: &src.shard_of }.plan()?;
    src.plan_reads(&units);
    let id = Identity::parse(identity, provider.commit_sha().as_deref());
    let unit_ids: Vec<String> = units.iter().map(|u| u.id.clone()).collect();
    let mut w = Writer::open_or_resume(dir, quant, head, &arch.to_string(), id, &unit_ids)?;
    run(&mut src, &units, &mut w, quant)?;
    let written = w.bytes_written();
    w.finish()?;
    eprintln!(
        "\rConverted {} to {quant} in {:.0}s ({:.0} MB) -> {}",
        arch.core().architecture,
        t0.elapsed().as_secs_f64(),
        written as f64 / 1e6,
        quant_file::bin_path(dir, quant, head).display()
    );
    Ok(())
}

/// [`convert`] for local files with the default head and no identity.
pub fn convert_local(dir: &Path, arch: &Architecture, quant: QType, provider: &dyn ShardProvider) -> Result<()> {
    convert(dir, arch, quant, quant_file::DEFAULT_HEAD, provider, None)
}

fn run(src: &mut Sources, units: &[Unit], w: &mut Writer, quant: QType) -> Result<()> {
    let skip = w.completed_units().len(); // a prefix of the plan, verified by the writer
    if skip > 0 {
        eprintln!("Resuming conversion: {skip}/{} units already converted ({:.0} MB)", units.len(), w.bytes_written() as f64 / 1e6);
    }
    for (i, u) in units.iter().enumerate() {
        if i >= skip {
            for r in &u.rules {
                // Each cache tensor is written as soon as it is computed: peak memory is the largest tensor (the
                // stacked experts of a MoE layer), not the whole unit.
                apply(src, w, r)?;
            }
            w.commit_unit(&u.id)?;
        }
        // Also for skipped units: their shards are consumed, so a low-disk provider may delete them.
        for name in u.inputs() {
            src.done(&name);
        }
        eprint!("\rConverting to {quant}: {}/{} units ({:.0} MB written)", i + 1, units.len(), w.bytes_written() as f64 / 1e6);
    }
    // Everything has been read: nothing may stay open, whatever the bookkeeping says.
    let still_open: Vec<String> = src.open.keys().cloned().collect();
    for shard in still_open {
        src.release(&shard);
    }
    Ok(())
}

/// Reads the rule's sources, computes the cache tensor and writes it.
fn apply(src: &mut Sources, w: &mut Writer, r: &Rule) -> Result<()> {
    let mut inputs = Vec::with_capacity(r.sources.len());
    for name in &r.sources {
        inputs.push(src.tensor(name)?);
    }
    match (r.transform)(&inputs)? {
        Out::Q(t) => w.put(&r.cache_name, &t),
        Out::F(v) => w.put_floats(&r.cache_name, &v),
    }
}
