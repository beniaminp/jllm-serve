//! Port of `gguf/GgufWeights.java`: a [`TensorSource`] over a [`GgufFile`]: the canonical tensor names the loader asks for
//! (`model.layers.N.self_attn.q_proj.weight`, ...) are translated to llama.cpp's (`blk.N.attn_q.weight`, ...), and the
//! tensors are handed over as follows.
//!
//! * **Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, MXFP4, F16, BF16**: viewed in place, no
//!   copy ([`QTensor::mapped`] over a slice of the file mapping); the kernels read the file's pages. The
//!   [`RequantizePolicy`] (env `JLLM_GGUF_REQUANTIZE`) turns that off for the listed types.
//! * **F32 matrices** (and the types the policy lists): dequantized row by row and quantized to Q8_0 in memory at load.
//! * **gate and up of a dense MLP** (separate tensors in a GGUF, one stacked `[2*hidden, dim]` matrix in the engine): both
//!   are viewed in place and joined as a [split](QTensor::split) tensor. Only Q2_K / Q6_K, whose kernels read one stacked
//!   block, copy them into one block of memory.
//! * **MoE experts**: `ffn_down_exps` is viewed in place; `ffn_gate_exps` and `ffn_up_exps` are a split pair interleaved
//!   per expert (the stacked layout `[e*2m + k]`), also without a copy.
//! * **norms, biases, the router**: copied into float arrays.
//!
//! The q and k rows of the `llama` architecture are permuted in the file; they are not touched here, the architecture
//! selects interleaved RoPE instead (see [`super::architecture`]).
//!
//! The Java `Arena` that owns requantized memory becomes plain [`Bytes`] owned by the tensors themselves, so there is
//! nothing to close; the statistics `summary()` reports are kept behind a mutex because [`TensorSource`] methods take `&self`.
#![forbid(unsafe_code)]

use super::architecture::Family;
use super::qwen_next::QwenNext;
use jllm_base::{Error, Result};
use jllm_formats::codec::{self, RequantizePolicy};
use jllm_formats::gguf::Tensor;
use jllm_formats::{Bytes, GgmlType, GgufFile, QTensor, QType, TensorSource};
use std::sync::{Arc, Mutex};

/// What was converted at load, for the one-line report.
#[derive(Default)]
struct Stats {
    converted: Vec<(GgmlType, u32)>,
    converted_bytes: u64,
    /// Bytes of memory the conversions allocated (the Q8_0 results, the copies of Q2_K tensors).
    resident_bytes: u64,
    viewed_bytes: u64,
}

/// A row range of one GGUF tensor that a canonical tensor is (fused q|k|v, DeepSeek's kv_a latent | rotary key).
struct Slice {
    tensor: String,
    start: u64,
    rows: u64,
    vector: bool,
}

/// `^<prefix>(\d+)\.(.+)$`: the layer number (as text) and the rest.
pub(crate) fn split_layer<'a>(name: &'a str, prefix: &str) -> Option<(&'a str, &'a str)> {
    let rest = name.strip_prefix(prefix)?;
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    if digits == 0 || rest.as_bytes().get(digits) != Some(&b'.') || rest.len() == digits + 1 {
        return None;
    }
    Some((&rest[..digits], &rest[digits + 1..]))
}

pub struct GgufWeights {
    pub(crate) gguf: Arc<GgufFile>,
    policy: RequantizePolicy,
    family: Option<Family>,
    /// The Gated DeltaNet hybrids' own tensor mapping (qwen35, qwen3next), else `None`.
    hybrid: Option<QwenNext>,
    /// Rows of the q projection and of k (= v) in a fused `attn_qkv`; kv_lora_rank and rope width of DeepSeek's fused
    /// `attn_kv_a_mqa`.
    q_rows: u64,
    kv_rows: u64,
    kv_lora: u64,
    rope_dim: u64,
    stats: Mutex<Stats>,
}

fn unsigned(v: i64) -> u64 {
    v.max(0) as u64
}

impl GgufWeights {
    pub fn new(gguf: Arc<GgufFile>, policy: RequantizePolicy) -> GgufWeights {
        let arch = gguf.str("general.architecture", "").to_string();
        let family = Family::of(&arch);
        let hybrid = family.filter(|f| f.hybrid()).map(|_| QwenNext::new(&gguf, &arch));
        let p = format!("{arch}.");
        let heads = gguf.num(&format!("{p}attention.head_count"), 0);
        let kv = gguf.num(&format!("{p}attention.head_count_kv"), heads);
        let default_hd = if heads > 0 { gguf.num(&format!("{p}embedding_length"), 0) / heads } else { 0 };
        let hd = gguf.num(&format!("{p}attention.key_length"), default_hd);
        GgufWeights {
            q_rows: unsigned(heads * hd),
            kv_rows: unsigned(kv * hd),
            kv_lora: unsigned(gguf.num(&format!("{p}attention.kv_lora_rank"), 0)),
            rope_dim: unsigned(gguf.num(&format!("{p}rope.dimension_count"), 0)),
            gguf,
            policy,
            family,
            hybrid,
            stats: Mutex::new(Stats::default()),
        }
    }

    pub(crate) fn file(&self) -> &GgufFile {
        &self.gguf
    }

    fn native_type(&self, t: GgmlType) -> Option<QType> {
        self.policy.native_type(t)
    }

    pub(crate) fn native_type_of(&self, t: GgmlType) -> Option<QType> {
        self.native_type(t)
    }

    /// The row range behind `name` when the file fuses what the engine keeps apart, else `None`.
    fn slice(&self, name: &str) -> Option<Slice> {
        let (n, s) = split_layer(name, "model.layers.")?;
        let b = format!("blk.{n}.");
        for suffix in ["weight", "bias"] {
            let vector = suffix == "bias";
            let fused = format!("{b}attn_qkv.{suffix}");
            for (letter, start, rows) in [("q", 0, self.q_rows), ("k", self.q_rows, self.kv_rows), ("v", self.q_rows + self.kv_rows, self.kv_rows)] {
                if s == format!("self_attn.{letter}_proj.{suffix}") && !self.gguf.has_tensor(&format!("{b}attn_{letter}.{suffix}")) && self.gguf.has_tensor(&fused) {
                    return Some(Slice { tensor: fused, start, rows, vector });
                }
            }
        }
        match s {
            "self_attn.kv_a_latent.weight" => Some(Slice { tensor: format!("{b}attn_kv_a_mqa.weight"), start: 0, rows: self.kv_lora, vector: false }),
            "self_attn.k_pe_proj.weight" => Some(Slice { tensor: format!("{b}attn_kv_a_mqa.weight"), start: self.kv_lora, rows: self.rope_dim, vector: false }),
            _ => None,
        }
    }

    /// The rows of `sl` as a tensor of their own (a view of the same bytes).
    fn sub(&self, sl: &Slice) -> Result<Tensor> {
        let t = self.gguf.tensor(&sl.tensor)?;
        if sl.vector {
            let eb = t.ggml_type.row_bytes(1);
            return Ok(Tensor {
                name: format!("{}[{}+{}]", t.name, sl.start, sl.rows),
                dims: vec![sl.rows],
                ggml_type: t.ggml_type,
                part: t.part,
                offset: t.offset + sl.start * eb,
                size: sl.rows * eb,
            });
        }
        let rb = t.row_bytes();
        if sl.start + sl.rows > t.rows() {
            return Err(Error::invalid(format!("{t} has {} rows, {} are needed", t.rows(), sl.start + sl.rows)));
        }
        Ok(Tensor {
            name: format!("{}[{}+{}]", t.name, sl.start, sl.rows),
            dims: vec![t.cols(), sl.rows],
            ggml_type: t.ggml_type,
            part: t.part,
            offset: t.offset + sl.start * rb,
            size: sl.rows * rb,
        })
    }

    /// The llama.cpp names behind a canonical name: one, two for a fused pair, or `None` if the name is unknown.
    fn resolve(&self, name: &str) -> Option<Vec<String>> {
        match name {
            "model.embed_tokens.weight" | "backbone.embeddings.weight" => return Some(vec!["token_embd.weight".into()]),
            "lm_head.weight" => return Some(vec!["output.weight".into()]),
            "model.norm.weight" | "backbone.norm_f.weight" => return Some(vec!["output_norm.weight".into()]),
            _ => {}
        }
        if let Some((n, s)) = split_layer(name, "backbone.layers.") {
            let b = format!("blk.{n}.");
            let m = match s {
                "norm.weight" => "attn_norm.weight",
                "mixer.in_proj.weight" => "ssm_in.weight",
                "mixer.conv1d.weight" => "ssm_conv1d.weight",
                "mixer.conv1d.bias" => "ssm_conv1d.bias",
                "mixer.x_proj.weight" => "ssm_x.weight",
                "mixer.dt_proj.weight" => "ssm_dt.weight",
                "mixer.dt_proj.bias" => "ssm_dt.bias",
                "mixer.A" => "ssm_a",
                "mixer.D" => "ssm_d",
                "mixer.out_proj.weight" => "ssm_out.weight",
                _ => return None,
            };
            return Some(vec![format!("{b}{m}")]);
        }
        let (n, s) = split_layer(name, "model.layers.")?;
        let b = format!("blk.{n}.");
        let has = |t: &str| self.gguf.has_tensor(&format!("{b}{t}"));
        let one = |t: &str| Some(vec![format!("{b}{t}")]);
        match s {
            "input_layernorm.weight" => one("attn_norm.weight"),
            // Gemma: the norm on the attention output; GLM-4: the norm before the MLP (its attention output norm is
            // post_self_attn_layernorm); the hybrids (qwen35, qwen3next) store their MLP norm as post_attention_norm
            "post_attention_layernorm.weight" => one(if self.family.is_some_and(Family::gemma) {
                "post_attention_norm.weight"
            } else if self.family == Some(Family::Glm4) {
                "ffn_norm.weight"
            } else if has("post_attention_norm.weight") {
                "post_attention_norm.weight"
            } else {
                "ffn_norm.weight"
            }),
            "pre_feedforward_layernorm.weight" => one("ffn_norm.weight"),
            "post_feedforward_layernorm.weight" | "post_mlp_layernorm.weight" => one("post_ffw_norm.weight"),
            "post_self_attn_layernorm.weight" => one("post_attention_norm.weight"),
            "self_attn.o_proj.bias" => one("attn_output.bias"),
            "self_attn.q_a_proj.weight" => one("attn_q_a.weight"),
            "self_attn.q_a_layernorm.weight" => one("attn_q_a_norm.weight"),
            "self_attn.q_b_proj.weight" => one("attn_q_b.weight"),
            "self_attn.kv_a_layernorm.weight" => one("attn_kv_a_norm.weight"),
            "self_attn.kv_b_proj.weight" => one("attn_kv_b.weight"),
            "self_attn.k_b_proj.weight" => one("attn_k_b.weight"),
            "self_attn.v_b_proj.weight" => one("attn_v_b.weight"),
            // DeepSeek-V3's selection bias, or the linear bias of gpt-oss's router
            "mlp.router_bias" => one(if has("exp_probs_b.bias") { "exp_probs_b.bias" } else { "ffn_gate_inp.bias" }),
            // gpt-oss: a sink logit per head, the experts' biases (gate and up are joined per expert in floats())
            "self_attn.sinks" => one("attn_sinks.weight"),
            "mlp.experts.gate_up_bias" => Some(vec![format!("{b}ffn_gate_exps.bias"), format!("{b}ffn_up_exps.bias")]),
            "mlp.experts.down_bias" => one("ffn_down_exps.bias"),
            // the state-space mixers of Granite 4 / Nemotron-H (Mamba-2) and Jamba (Mamba-1): A is already -exp(A_log)
            "mixer.in_proj.weight" => one("ssm_in.weight"),
            "mixer.conv1d.weight" => one("ssm_conv1d.weight"),
            "mixer.conv1d.bias" => one("ssm_conv1d.bias"),
            "mixer.dt_bias" | "mixer.dt_proj.bias" => one("ssm_dt.bias"),
            "mixer.A" => one("ssm_a"),
            "mixer.D" => one("ssm_d"),
            "mixer.norm.weight" => one("ssm_norm.weight"),
            "mixer.out_proj.weight" => one("ssm_out.weight"),
            "mixer.x_proj.weight" => one("ssm_x.weight"),
            "mixer.dt_proj.weight" => one("ssm_dt.weight"),
            "mixer.dt_norm.weight" => one("ssm_dt_norm.weight"),
            "mixer.b_norm.weight" => one("ssm_b_norm.weight"),
            "mixer.c_norm.weight" => one("ssm_c_norm.weight"),
            "nextn.eh_proj" => one("nextn.eh_proj.weight"),
            "nextn.enorm" => one("nextn.enorm.weight"),
            "nextn.hnorm" => one("nextn.hnorm.weight"),
            "nextn.embed_tokens" => one("nextn.embed_tokens.weight"),
            "nextn.shared_head_head" => one("nextn.shared_head_head.weight"),
            "nextn.shared_head_norm" => one("nextn.shared_head_norm.weight"),
            "mlp.shared.gate_up" => Some(vec![format!("{b}ffn_gate_shexp.weight"), format!("{b}ffn_up_shexp.weight")]),
            "mlp.shared.down" => one("ffn_down_shexp.weight"),
            "mlp.shared_gate" => one("ffn_gate_inp_shexp.weight"),
            "self_attn.q_norm.weight" => one("attn_q_norm.weight"),
            "self_attn.k_norm.weight" => one("attn_k_norm.weight"),
            "self_attn.q_proj.weight" => one("attn_q.weight"),
            "self_attn.k_proj.weight" => one("attn_k.weight"),
            "self_attn.v_proj.weight" => one("attn_v.weight"),
            "self_attn.q_proj.bias" => one("attn_q.bias"),
            "self_attn.k_proj.bias" => one("attn_k.bias"),
            "self_attn.v_proj.bias" => one("attn_v.bias"),
            "self_attn.o_proj.weight" => one("attn_output.weight"),
            // Gemma 4's per-layer output scalar
            "layer_scalar" => one("layer_output_scale.weight"),
            // Phi-3, ChatGLM, GLM-4 store gate and up as one ffn_up of 2 x ff rows (gate first): already the stacked layout
            "mlp.gate_up" => {
                if has("ffn_gate.weight") || !has("ffn_up.weight") {
                    Some(vec![format!("{b}ffn_gate.weight"), format!("{b}ffn_up.weight")])
                } else {
                    one("ffn_up.weight")
                }
            }
            "mlp.down_proj.weight" => one("ffn_down.weight"),
            "mlp.router" => one("ffn_gate_inp.weight"),
            // llama.cpp's --fuse-gate-up-exps writes ffn_gate_up_exps: per expert gate rows then up rows, the engine's layout
            "mlp.experts.gate_up" => {
                if has("ffn_gate_up_exps.weight") {
                    one("ffn_gate_up_exps.weight")
                } else {
                    Some(vec![format!("{b}ffn_gate_exps.weight"), format!("{b}ffn_up_exps.weight")])
                }
            }
            "mlp.experts.down" => one("ffn_down_exps.weight"),
            _ => None,
        }
    }

    fn require(&self, name: &str) -> Result<Vec<String>> {
        let g = self.resolve(name);
        match g {
            Some(g) if self.has(name) => Ok(g),
            g => Err(Error::invalid(format!("tensor not in the GGUF file: {name}{}", g.map(|g| format!(" ({})", g.join(" + "))).unwrap_or_default()))),
        }
    }

    // ------------------------------------------------------------------ floats

    /// The elements of a float-typed tensor in file order.
    pub(crate) fn floats_of(&self, t: &Tensor) -> Result<Vec<f32>> {
        if !codec::is_float(t.ggml_type) {
            return Err(Error::invalid(format!("{t} is quantized; a float vector (norm, bias, router) was expected")));
        }
        let n = t.elements();
        if n > i32::MAX as u64 {
            return Err(Error::invalid(format!("{t} is too large for a float array")));
        }
        let mut out = vec![0f32; n as usize];
        codec::dequantize_row(t.ggml_type, &self.gguf.data(t), out.len(), &mut out)?;
        Ok(out)
    }

    /// `[E][m]` gate and up biases as `[E][gate m | up m]`, the order of the stacked expert rows.
    fn join_per_expert(gate: &[f32], up: &[f32], m: usize) -> Result<Vec<f32>> {
        if gate.len() != up.len() || m == 0 || !gate.len().is_multiple_of(m) {
            return Err(Error::invalid(format!("expert biases of {} / {} values do not split into rows of {m}", gate.len(), up.len())));
        }
        let mut out = vec![0f32; 2 * gate.len()];
        for e in 0..gate.len() / m {
            out[2 * e * m..(2 * e + 1) * m].copy_from_slice(&gate[e * m..(e + 1) * m]);
            out[(2 * e + 1) * m..(2 * e + 2) * m].copy_from_slice(&up[e * m..(e + 1) * m]);
        }
        Ok(out)
    }

    // ------------------------------------------------------------------ matrices

    pub(crate) fn count_converted(&self, t: GgmlType, bytes: u64) {
        let mut s = self.stats.lock().unwrap();
        match s.converted.iter_mut().find(|(x, _)| *x == t) {
            Some((_, n)) => *n += 1,
            None => s.converted.push((t, 1)),
        }
        s.converted_bytes += bytes;
    }

    /// A matrix (or the rows of a stack of matrices) in the engine's formats: a view when the format matches, else Q8_0.
    pub(crate) fn matrix(&self, t: &Tensor) -> Result<QTensor> {
        self.matrix_counted(t, true)
    }

    fn matrix_counted(&self, t: &Tensor, count: bool) -> Result<QTensor> {
        let (rows, cols) = (t.rows() as usize, t.cols() as usize);
        if let Some(q) = self.native_type(t.ggml_type)
            && cols.is_multiple_of(q.block_size())
        {
            if count {
                self.stats.lock().unwrap().viewed_bytes += t.size;
            }
            return QTensor::mapped(q, rows, cols, self.gguf.data(t));
        }
        self.requantize(rows, cols, &[t])
    }

    /// Rows `src[i]` of `t` as a Q8_0 matrix (for formats that are not viewed in place, or a small float matrix).
    pub(crate) fn requantize_rows(&self, t: &Tensor, src: &[usize]) -> Result<QTensor> {
        if !codec::can_dequantize(t.ggml_type) {
            return Err(Error::invalid(format!("{t}: ggml type {} is not supported", t.ggml_type)));
        }
        let cols = t.cols() as usize;
        if !cols.is_multiple_of(QType::BLOCK) {
            return Err(Error::invalid(format!("{t}: a row of {cols} elements cannot be quantized to Q8_0")));
        }
        self.count_converted(t.ggml_type, t.size);
        let data = self.gguf.data(t);
        let (ty, rb) = (t.ggml_type, t.row_bytes() as usize);
        let src = src.to_vec();
        QTensor::quantize(QType::Q8_0, src.len(), cols, &move |r, dst| {
            codec::dequantize_row(ty, &data[src[r] * rb..], cols, dst).expect("type checked");
        })
    }

    /// Q8_0 matrix of `rows` rows made of the rows of `parts`, one after the other.
    pub(crate) fn requantize(&self, rows: usize, cols: usize, parts: &[&Tensor]) -> Result<QTensor> {
        for t in parts {
            if !codec::can_dequantize(t.ggml_type) {
                return Err(Error::invalid(format!("{t}: ggml type {} is not supported (supported: {})", t.ggml_type, codec::SUPPORTED)));
            }
            self.count_converted(t.ggml_type, t.size);
        }
        if !cols.is_multiple_of(QType::BLOCK) {
            return Err(Error::invalid(format!("{}: a row of {cols} elements cannot be quantized to Q8_0 (needs a multiple of {})", parts[0], QType::BLOCK)));
        }
        let mut starts = vec![0usize];
        for t in parts {
            starts.push(starts.last().unwrap() + t.rows() as usize);
        }
        if *starts.last().unwrap() != rows {
            return Err(Error::invalid(format!("requantize: {rows} rows requested from {}", starts.last().unwrap())));
        }
        let segs: Vec<(Bytes, GgmlType, usize)> = parts.iter().map(|t| (self.gguf.data(t), t.ggml_type, t.row_bytes() as usize)).collect();
        self.stats.lock().unwrap().resident_bytes += jllm_formats::qtensor::byte_size(QType::Q8_0, rows, cols) as u64;
        QTensor::quantize(QType::Q8_0, rows, cols, &move |r, dst| {
            let mut i = 0;
            while r >= starts[i + 1] {
                i += 1;
            }
            let (data, ty, rb) = &segs[i];
            codec::dequantize_row(*ty, &data[(r - starts[i]) * rb..], cols, dst).expect("type checked");
        })
    }

    fn check_same(a: &Tensor, b: &Tensor) -> Result<()> {
        if a.cols() != b.cols() || a.rows() != b.rows() || a.dims.len() != b.dims.len() {
            return Err(Error::invalid(format!("{a} and {b} differ in shape")));
        }
        Ok(())
    }

    /// `[gate; up]` as one `[2*rows, cols]` matrix: two views of the file (llama.cpp sorts the tensors by name, so
    /// `ffn_norm` sits between them) joined by [`QTensor::split`], for the formats whose kernels take the two halves
    /// separately; Q2_K / Q6_K are copied into one block of memory; mixed or other types are requantized.
    fn stack_pair(&self, gate: &Tensor, up: &Tensor) -> Result<QTensor> {
        Self::check_same(gate, up)?;
        let (rows, cols) = (gate.rows() as usize, gate.cols() as usize);
        if let Some(q) = self.native_type(gate.ggml_type)
            && gate.ggml_type == up.ggml_type
        {
            if q.is_gguf() {
                self.stats.lock().unwrap().viewed_bytes += 2 * gate.size;
                return QTensor::split(self.matrix_counted(gate, false)?, self.matrix_counted(up, false)?, 0);
            }
            let mut dst = Vec::with_capacity(2 * gate.size as usize);
            dst.extend_from_slice(&self.gguf.data(gate));
            dst.extend_from_slice(&self.gguf.data(up));
            {
                let mut s = self.stats.lock().unwrap();
                s.converted_bytes += 2 * gate.size;
                s.resident_bytes += 2 * gate.size;
            }
            return QTensor::mapped(q, 2 * rows, cols, Bytes::from_vec(dst));
        }
        self.requantize(2 * rows, cols, &[gate, up])
    }

    /// Per expert, gate rows then up rows, from the two `[dim, moeDim, experts]` tensors: a split pair of views
    /// (interleaved per expert) for the formats whose kernels take them separately, else one block of memory.
    fn stack_experts(&self, gate: &Tensor, up: &Tensor) -> Result<QTensor> {
        Self::check_same(gate, up)?;
        if gate.dims.len() != 3 {
            return Err(Error::invalid(format!("{gate} is not a 3-d expert tensor")));
        }
        let experts = gate.dims[2] as usize;
        let m = gate.dims[1] as usize;
        let cols = gate.cols() as usize;
        let q = self.native_type(gate.ggml_type);
        if let Some(q) = q
            && q.is_gguf()
            && gate.ggml_type == up.ggml_type
        {
            self.stats.lock().unwrap().viewed_bytes += 2 * gate.size;
            return QTensor::split(self.matrix_counted(gate, false)?, self.matrix_counted(up, false)?, m);
        }
        if let Some(q) = q
            && gate.ggml_type == up.ggml_type
        {
            let rb = gate.row_bytes() as usize;
            let (g, u) = (self.gguf.data(gate), self.gguf.data(up));
            let mut dst = vec![0u8; 2 * gate.size as usize];
            for e in 0..experts {
                dst[e * 2 * m * rb..(e * 2 * m + m) * rb].copy_from_slice(&g[e * m * rb..(e + 1) * m * rb]);
                dst[(e * 2 + 1) * m * rb..(e * 2 + 2) * m * rb].copy_from_slice(&u[e * m * rb..(e + 1) * m * rb]);
            }
            {
                let mut s = self.stats.lock().unwrap();
                s.converted_bytes += 2 * gate.size;
                s.resident_bytes += 2 * gate.size;
            }
            return QTensor::mapped(q, 2 * experts * m, cols, Bytes::from_vec(dst));
        }
        // mixed or non-native types: interleave the rows through float
        if !codec::can_dequantize(gate.ggml_type) || !codec::can_dequantize(up.ggml_type) {
            return Err(Error::invalid(format!("{gate} / {up}: ggml type not supported")));
        }
        self.count_converted(gate.ggml_type, gate.size);
        self.count_converted(up.ggml_type, up.size);
        self.stats.lock().unwrap().resident_bytes += jllm_formats::qtensor::byte_size(QType::Q8_0, 2 * experts * m, cols) as u64;
        let (g, u) = (self.gguf.data(gate), self.gguf.data(up));
        let (gt, ut, grb, urb) = (gate.ggml_type, up.ggml_type, gate.row_bytes() as usize, up.row_bytes() as usize);
        QTensor::quantize(QType::Q8_0, 2 * experts * m, cols, &move |r, dst| {
            let e = r / (2 * m);
            let k = r % (2 * m);
            let is_up = k >= m;
            let row = e * m + if is_up { k - m } else { k };
            let (ty, data, rb) = if is_up { (ut, &u, urb) } else { (gt, &g, grb) };
            codec::dequantize_row(ty, &data[row * rb..], cols, dst).expect("type checked");
        })
    }

    /// Phi-3's / ChatGLM's `ffn_up`: gate rows then up rows in one tensor. The GPU's swiglu kernels read the up rows from a
    /// second buffer (the one the formats with separate scales use), so for the GGUF block types the stack is presented as
    /// a split pair of two views of the same bytes, as for separate tensors.
    fn fused_gate_up(&self, t: &Tensor) -> Result<QTensor> {
        let q = self.native_type(t.ggml_type);
        let (rows, cols) = (t.rows() as usize, t.cols() as usize);
        let Some(q) = q.filter(|q| q.is_gguf() && cols.is_multiple_of(q.block_size()) && rows.is_multiple_of(2)) else {
            return self.matrix(t);
        };
        let _ = q;
        let half = t.rows() / 2;
        self.stats.lock().unwrap().viewed_bytes += t.size;
        let first = self.sub(&Slice { tensor: t.name.clone(), start: 0, rows: half, vector: false })?;
        let second = self.sub(&Slice { tensor: t.name.clone(), start: half, rows: half, vector: false })?;
        QTensor::split(self.matrix_counted(&first, false)?, self.matrix_counted(&second, false)?, 0)
    }

    /// `ffn_gate_up_exps` (`--fuse-gate-up-exps`): per expert the gate rows then the up rows, which is the engine's stacked
    /// layout. The GGUF block types' GPU kernels need two views (gate, up) interleaved per expert, which these rows are
    /// not, so they are copied apart (the one fused layout that costs memory).
    fn fused_experts(&self, t: &Tensor) -> Result<QTensor> {
        let q = self.native_type(t.ggml_type);
        let cols = t.cols() as usize;
        let Some(q) = q.filter(|q| t.dims.len() == 3 && q.is_gguf() && cols.is_multiple_of(q.block_size())) else {
            return self.matrix(t);
        };
        let experts = t.dims[2] as usize;
        let m = (t.dims[1] / 2) as usize;
        let rb = t.row_bytes() as usize;
        let src = self.gguf.data(t);
        let mut gate = vec![0u8; experts * m * rb];
        let mut up = vec![0u8; experts * m * rb];
        for e in 0..experts {
            gate[e * m * rb..(e + 1) * m * rb].copy_from_slice(&src[e * 2 * m * rb..(e * 2 + 1) * m * rb]);
            up[e * m * rb..(e + 1) * m * rb].copy_from_slice(&src[(e * 2 + 1) * m * rb..(e * 2 + 2) * m * rb]);
        }
        {
            let mut s = self.stats.lock().unwrap();
            s.converted_bytes += t.size;
            s.resident_bytes += t.size;
        }
        QTensor::split(QTensor::mapped(q, experts * m, cols, Bytes::from_vec(gate))?, QTensor::mapped(q, experts * m, cols, Bytes::from_vec(up))?, m)
    }

    /// One line about what was converted at load (empty when every tensor is used in place).
    pub fn summary(&self) -> String {
        let s = self.stats.lock().unwrap();
        if s.converted.is_empty() && s.converted_bytes == 0 {
            return String::new();
        }
        let mut conv = s.converted.clone();
        conv.sort_by_key(|(t, _)| GgmlType::ALL.iter().position(|x| x == t));
        let list = conv.iter().map(|(t, n)| format!("{n} x {t}")).collect::<Vec<_>>().join(", ");
        format!(
            "{:.0} MB of weights used in place, {:.0} MB converted or copied at load ({:.0} MB of memory){}",
            s.viewed_bytes as f64 / 1e6,
            s.converted_bytes as f64 / 1e6,
            s.resident_bytes as f64 / 1e6,
            if list.is_empty() { String::new() } else { format!(" (requantized to Q8_0: {list})") }
        )
    }
}

impl TensorSource for GgufWeights {
    fn has(&self, name: &str) -> bool {
        if let Some(h) = &self.hybrid
            && h.owns(name)
        {
            return h.has(&self.gguf, name);
        }
        if let Some(sl) = self.slice(name) {
            return self.gguf.has_tensor(&sl.tensor);
        }
        match self.resolve(name) {
            Some(g) => g.iter().all(|n| self.gguf.has_tensor(n)),
            None => false,
        }
    }

    fn tensor(&self, name: &str) -> Result<QTensor> {
        if let Some(h) = &self.hybrid
            && h.owns(name)
        {
            return h.tensor(self, name);
        }
        if let Some(sl) = self.slice(name) {
            if !self.gguf.has_tensor(&sl.tensor) {
                return Err(Error::invalid(format!("tensor not in the GGUF file: {name} ({})", sl.tensor)));
            }
            return self.matrix(&self.sub(&sl)?);
        }
        let g = self.require(name)?;
        if g.len() == 1 {
            let t = self.gguf.tensor(&g[0])?;
            if name.ends_with("mlp.gate_up") && self.family == Some(Family::NemotronH) {
                return self.matrix(t); // a ReLU-squared MLP: ffn_up alone, no gate rows
            }
            if name.ends_with("mlp.gate_up") {
                return self.fused_gate_up(t);
            }
            if name.ends_with("experts.gate_up") {
                return self.fused_experts(t);
            }
            return self.matrix(t);
        }
        let (a, b) = (self.gguf.tensor(&g[0])?, self.gguf.tensor(&g[1])?);
        if name.ends_with("experts.gate_up") { self.stack_experts(a, b) } else { self.stack_pair(a, b) }
    }

    fn floats(&self, name: &str) -> Result<Vec<f32>> {
        if let Some(h) = &self.hybrid
            && h.owns(name)
        {
            return h.floats(self, name);
        }
        if let Some(sl) = self.slice(name) {
            if !self.gguf.has_tensor(&sl.tensor) {
                return Err(Error::invalid(format!("tensor not in the GGUF file: {name} ({})", sl.tensor)));
            }
            return self.floats_of(&self.sub(&sl)?);
        }
        let g = self.resolve(name);
        if name.ends_with("mixer.conv1d.bias")
            && let Some(g) = &g
            && !self.gguf.has_tensor(&g[0])
        {
            // a Mamba conv without a bias (llama.cpp's TENSOR_NOT_REQUIRED): zeros, as the safetensors conversion writes
            let w = split_layer(name, "model.layers.").map(|(n, _)| format!("blk.{n}.ssm_conv1d.weight")).unwrap_or_default();
            if self.gguf.has_tensor(&w) {
                return Ok(vec![0f32; self.gguf.tensor(&w)?.rows() as usize]);
            }
        }
        let g = self.require(name)?;
        if name.ends_with("mlp.experts.gate_up_bias") {
            let (a, b) = (self.gguf.tensor(&g[0])?, self.gguf.tensor(&g[1])?);
            return Self::join_per_expert(&self.floats_of(a)?, &self.floats_of(b)?, a.cols() as usize);
        }
        self.floats_of(self.gguf.tensor(&g[0])?)
    }
}
