//! Port of `gguf/GgufArchitecture.java`: resolves the [`Architecture`] of a GGUF file from its metadata. The keys
//! llama.cpp writes (`<arch>.block_count`, `embedding_length`, `attention.head_count`, `rope.freq_base`, ...) are
//! translated into the Hugging Face `config.json` keys the same model would have, and handed to the parsers of
//! [`crate::families`], so a family's defaults, validation and canonical `Core.description` are exactly those of a
//! safetensors load of the same model.
//!
//! Supported `general.architecture` values: those of [`Family`] (the Llama, Qwen, Gemma, Phi, GLM, Mamba, DeepSeek and
//! Mistral 3 decoders, the Gated DeltaNet hybrids, gpt-oss, Llama 4, and the attention / state-space hybrids Granite 4,
//! Nemotron-H and Jamba, whose metadata [`super::families`] maps as a whole).
//!
//! The mapping also writes the three `jllm_gguf_*` keys of [`crate::arch`] (interleaved RoPE, tiled value heads, grouped
//! SSM norm), which no Hugging Face config has: they say what llama.cpp's converter did to the weights.
#![forbid(unsafe_code)]

use super::families;
use super::meta::{Config, bools, double, get_long, io, long, need, put, scalar};
use crate::arch::{Architecture, GGUF_INTERLEAVED_ROPE, GGUF_TILED_VALUE_HEADS};
use crate::rope;
use jllm_base::{Error, Result, Value};
use jllm_formats::{GgmlType, GgufFile, MetaValue, codec};

/// The GGUF architectures this build can run, with the tensor naming they share ([`super::weights::GgufWeights`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Llama,
    Qwen2,
    /// Qwen2-VL / Qwen2.5-VL's text model: Qwen2 with multimodal RoPE sections (`rope.dimension_sections`).
    Qwen2Vl,
    Qwen3,
    /// Qwen3-VL's text model: Qwen3 with interleaved multimodal RoPE and deepstack features added after the first layers.
    Qwen3Vl,
    Qwen3Moe,
    /// Qwen3.5 dense hybrid (Gated DeltaNet + gated attention, tiled value heads): [`super::qwen_next`].
    Qwen35,
    /// Qwen3-Next (80B-A3B MoE hybrid, grouped value heads): [`super::qwen_next`].
    Qwen3Next,
    /// Qwen3.5 MoE (35B-A3B...): Qwen3-Next's experts and gated shared expert with Qwen3.5's tiled value heads.
    Qwen35Moe,
    /// Gemma 2: [`families::gemma`].
    Gemma2,
    /// Gemma 3 (text; the vision tower of the bigger sizes is a separate mmproj file): [`families::gemma`].
    Gemma3,
    /// Gemma 4 (E2B / E4B / 26B / 31B): per-layer head shapes, K = V on full layers, proportional RoPE.
    Gemma4,
    /// Gemma 4 12B "unified": the same decoder in the encoder-free multimodal wrapper.
    Gemma4Unified,
    /// Phi-3 / 3.5 / 4-mini / Phi-4: fused `attn_qkv` and `ffn_up`, LongRoPE tables.
    Phi3,
    /// `GlmForCausalLM` (GLM-4-9B-chat-hf, GLM-Edge): fused `ffn_up`, interleaved partial RoPE.
    ChatGlm,
    /// GLM-4-0414 (`Glm4ForCausalLM`): chatglm plus the post-attention / post-MLP norms.
    Glm4,
    /// Mamba v1: the `ssm_*` tensors, [`families::mamba`].
    Mamba,
    /// DeepSeek-V2 / V3 / R1 (MLA, shared + routed experts): [`families::deepseek2`].
    DeepSeek2,
    /// Mistral Small 3.x / Ministral / Devstral: the llama architecture under another name (and no attention temperature).
    Mistral3,
    /// gpt-oss (20B / 120B): attention sinks, alternating windows, MXFP4 experts with biases: [`families::gpt_oss`].
    GptOss,
    /// Llama 4 text (Scout, Maverick): chunked attention, NoPE layers with a temperature, sigmoid MoE: [`families::llama4`].
    Llama4,
    /// Granite 4 (Mamba-2 + attention, MoE with a shared expert, muP multipliers): [`families::granite_hybrid`].
    GraniteHybrid,
    /// Nemotron-H (Mamba-2, attention and ReLU-squared MLP layers): [`families::nemotron_h`].
    NemotronH,
    /// Jamba (Mamba-1 with dt / B / C norms + attention, MoE every other layer): [`families::jamba`].
    Jamba,
}

impl Family {
    pub const ALL: [Family; 24] = [
        Family::Llama,
        Family::Qwen2,
        Family::Qwen2Vl,
        Family::Qwen3,
        Family::Qwen3Vl,
        Family::Qwen3Moe,
        Family::Qwen35,
        Family::Qwen3Next,
        Family::Qwen35Moe,
        Family::Gemma2,
        Family::Gemma3,
        Family::Gemma4,
        Family::Gemma4Unified,
        Family::Phi3,
        Family::ChatGlm,
        Family::Glm4,
        Family::Mamba,
        Family::DeepSeek2,
        Family::Mistral3,
        Family::GptOss,
        Family::Llama4,
        Family::GraniteHybrid,
        Family::NemotronH,
        Family::Jamba,
    ];

    /// `general.architecture` of the file.
    pub fn gguf_name(self) -> &'static str {
        match self {
            Family::Llama => "llama",
            Family::Qwen2 => "qwen2",
            Family::Qwen2Vl => "qwen2vl",
            Family::Qwen3 => "qwen3",
            Family::Qwen3Vl => "qwen3vl",
            Family::Qwen3Moe => "qwen3moe",
            Family::Qwen35 => "qwen35",
            Family::Qwen3Next => "qwen3next",
            Family::Qwen35Moe => "qwen35moe",
            Family::Gemma2 => "gemma2",
            Family::Gemma3 => "gemma3",
            Family::Gemma4 => "gemma4",
            Family::Gemma4Unified => "gemma4_unified",
            Family::Phi3 => "phi3",
            Family::ChatGlm => "chatglm",
            Family::Glm4 => "glm4",
            Family::Mamba => "mamba",
            Family::DeepSeek2 => "deepseek2",
            Family::Mistral3 => "mistral3",
            Family::GptOss => "gpt-oss",
            Family::Llama4 => "llama4",
            Family::GraniteHybrid => "granitehybrid",
            Family::NemotronH => "nemotron_h",
            Family::Jamba => "jamba",
        }
    }

    /// The Hugging Face `model_type` whose parser reads the mapped config.
    pub fn model_type(self) -> &'static str {
        match self {
            Family::Llama => "llama",
            Family::Qwen2 | Family::Qwen2Vl => "qwen2",
            Family::Qwen3 | Family::Qwen3Vl => "qwen3",
            Family::Qwen3Moe => "qwen3_moe",
            Family::Qwen35 | Family::Qwen3Next | Family::Qwen35Moe => "qwen3_next",
            Family::Gemma2 => "gemma2",
            Family::Gemma3 => "gemma3_text",
            Family::Gemma4 => "gemma4_text",
            Family::Gemma4Unified => "gemma4_unified_text",
            Family::Phi3 => "phi3",
            Family::ChatGlm => "glm",
            Family::Glm4 => "glm4",
            Family::Mamba => "mamba",
            Family::DeepSeek2 => "deepseek_v3",
            Family::Mistral3 => "mistral",
            Family::GptOss => "gpt_oss",
            Family::Llama4 => "llama4_text",
            Family::GraniteHybrid => "granitemoehybrid",
            Family::NemotronH => "nemotron_h",
            Family::Jamba => "jamba",
        }
    }

    /// True for the Gated DeltaNet hybrids, whose tensors [`super::qwen_next`] maps.
    pub fn hybrid(self) -> bool {
        matches!(self, Family::Qwen35 | Family::Qwen3Next | Family::Qwen35Moe)
    }

    /// The Llama-style families whose q/k rows the converter permutes to the interleaved RoPE layout.
    pub fn llama_like(self) -> bool {
        matches!(self, Family::Llama | Family::Mistral3)
    }

    pub fn gemma(self) -> bool {
        matches!(self, Family::Gemma2 | Family::Gemma3) || self.gemma4()
    }

    /// Gemma 4 (E2B / E4B / 12B / 26B / 31B): per-layer attention shapes and proportional RoPE.
    pub fn gemma4(self) -> bool {
        matches!(self, Family::Gemma4 | Family::Gemma4Unified)
    }

    pub fn of(gguf_name: &str) -> Option<Family> {
        Family::ALL.iter().copied().find(|f| f.gguf_name() == gguf_name)
    }
}

/// What [`parse`] resolved.
#[derive(Debug)]
pub struct Resolved {
    pub arch: Architecture,
    pub family: Family,
    /// The Hugging Face config the metadata was mapped to.
    pub config: Config,
}

/// Architectures llama.cpp has that map onto jllm's blocks only with math the engine does not have, and why.
fn unsupported_reason(name: &str) -> Option<&'static str> {
    Some(match name {
        "granite" | "granitemoe" => "scales the embeddings, the residual branches and the logits",
        "olmo2" => "normalizes after the attention and the MLP and the whole q / k vector",
        "olmo" => "LayerNorm without gains",
        "smollm3" => "has NoPE layers without rotary embeddings",
        "qwen2moe" => "has a sigmoid-gated shared expert in a decoder layer",
        "stablelm" => "uses LayerNorm",
        "phi2" | "starcoder2" => "uses LayerNorm and a non-gated MLP",
        "command-r" | "cohere2" | "falcon" => "uses LayerNorm and a parallel residual",
        "gemma" => "Gemma 1 is not among the families (Gemma 2 and 3 are)",
        "mamba2" => "a plain Mamba 2 model is not among the families (Mamba 1 is, and Mamba-2 layers inside Granite 4 and Nemotron-H)",
        "nemotron_h_moe" => "Nemotron-H's mixture-of-experts layers are not implemented (the dense nemotron_h is)",
        "falcon-h1" => "Falcon-H1's parallel attention and Mamba-2 heads are not among the families",
        "internlm2" | "exaone" | "exaone4" => "has no chat template here",
        _ => return None,
    })
}

/// `GgufArchitecture.parse`: the architecture the file's metadata describes.
///
/// Errors (`Io`, as Java's `IOException`) for a file that is not a model GGUF, an unsupported architecture, or a model the
/// family's parser rejects.
pub fn parse(g: &GgufFile) -> Result<Resolved> {
    let Some(name) = g.get("general.architecture").and_then(MetaValue::as_str) else {
        return Err(io("not a model GGUF: no general.architecture"));
    };
    let Some(family) = Family::of(name) else {
        let ok: Vec<&str> = Family::ALL.iter().map(|f| f.gguf_name()).collect();
        let why = unsupported_reason(name).map(|w| format!(" ({w})")).unwrap_or_default();
        return Err(io(format!("unsupported GGUF architecture '{name}'{why} (supported: {})", ok.join(", "))));
    };
    let config = config(g, family)?;
    match Architecture::parse(&Value::Object(config.clone())) {
        Ok(arch) => Ok(Resolved { arch, family, config }),
        Err(Error::InvalidArgument(m)) => Err(io(format!("unsupported GGUF model ({name}): {m}"))),
        Err(e) => Err(e),
    }
}

/// The Hugging Face `config.json` the file's metadata describes.
pub fn config(g: &GgufFile, family: Family) -> Result<Config> {
    let p = format!("{}.", family.gguf_name());
    match family {
        Family::Mamba => return families::mamba(g),
        Family::GraniteHybrid => return families::granite_hybrid(g),
        Family::NemotronH => return families::nemotron_h(g),
        Family::Jamba => return families::jamba(g),
        _ => {}
    }
    let mut c = Config::new();
    put(&mut c, "model_type", family.model_type());
    let dim = need(g, &format!("{p}embedding_length"))?;
    let heads = scalar(g, &format!("{p}attention.head_count"))?;
    put(&mut c, "hidden_size", dim);
    // a multi-token-prediction block (nextn) is stored after the model's layers: not one of them
    let nextn = if family.hybrid() { g.num(&format!("{p}nextn_predict_layers"), 0) } else { 0 };
    let layers = need(g, &format!("{p}block_count"))? - nextn;
    put(&mut c, "num_hidden_layers", layers);
    put(&mut c, "num_attention_heads", heads);
    let kv_key = format!("{p}attention.head_count_kv");
    let kv_heads = match g.get(&kv_key) {
        None => heads,
        Some(MetaValue::Ints(a)) => a.first().copied().unwrap_or(heads),
        Some(_) => scalar(g, &kv_key)?,
    };
    put(&mut c, "num_key_value_heads", kv_heads);
    if let Some(kl) = long(g, &format!("{p}attention.key_length")) {
        put(&mut c, "head_dim", kl);
    }
    if family.gemma4() {
        // Gemma 4 stores one KV-head count per layer (8 on the sliding layers, 1 on the full ones) and a narrower head for
        // the sliding layers. The family parser reads the full layer's values from these keys.
        if let Some(per_layer) = g.longs(&kv_key)
            && !per_layer.is_empty()
        {
            let local = per_layer.iter().copied().fold(0, i64::max);
            put(&mut c, "num_key_value_heads", local);
            put(&mut c, "num_global_key_value_heads", per_layer[per_layer.len() - 1]); // the last layer is always full
        }
        if let Some(swa) = long(g, &format!("{p}attention.key_length_swa")) {
            put(&mut c, "head_dim", swa);
        }
    }
    if let Some(ff) = long(g, &format!("{p}feed_forward_length")) {
        put(&mut c, "intermediate_size", ff);
    }
    let embed = g.tensors().get("token_embd.weight").ok_or_else(|| io("GGUF has no token_embd.weight"))?;
    put(&mut c, "vocab_size", embed.rows() as i64);
    put(&mut c, "rope_theta", g.dbl(&format!("{p}rope.freq_base"), 10000.0));
    put(&mut c, "rms_norm_eps", g.dbl(&format!("{p}attention.layer_norm_rms_epsilon"), 1e-5));
    put(&mut c, "max_position_embeddings", g.num(&format!("{p}context_length"), 4096));
    put(&mut c, "tie_word_embeddings", !g.has_tensor("output.weight"));
    if let Some(b) = long(g, "tokenizer.ggml.bos_token_id") {
        put(&mut c, "bos_token_id", b);
    }
    put(&mut c, "eos_token_id", super::meta::eos_list(g));
    put(&mut c, "hidden_act", "silu");

    // q/k/v and o_proj biases are tensors in a GGUF: say so, so a family whose config key defaults to true (GLM) or false
    // (Llama, Qwen3, Gemma) is configured as the file is
    if g.has_tensor("blk.0.attn_q.bias") || g.has_tensor("blk.0.attn_qkv.bias") {
        put(&mut c, "attention_bias", true);
    } else if family != Family::Qwen2 && family != Family::Qwen2Vl {
        put(&mut c, "attention_bias", false);
    }
    let head_dim = match c.get("head_dim") {
        Some(Value::Long(h)) => *h,
        _ => dim / heads,
    };
    if let Some(rd) = long(g, &format!("{p}rope.dimension_count"))
        && rd > 0
        && rd < head_dim
    {
        put(&mut c, "partial_rotary_factor", rd as f64 / head_dim as f64);
    }

    if family.llama_like() {
        if family == Family::Mistral3 {
            if g.dbl(&format!("{p}attention.temperature_scale"), 0.0) != 0.0 {
                return Err(io(format!("{p}attention.temperature_scale (Ministral 3's position-dependent query scaling) is not supported")));
            }
            put(&mut c, "model_type", "mistral");
        }
        // llama.cpp's converter permutes the q and k rows of the llama architecture (and only of it) to the interleaved RoPE
        // layout that llama.cpp applies; qwen2 / qwen3 weights keep the Hugging Face layout
        put(&mut c, GGUF_INTERLEAVED_ROPE, true);
        let window = g.num(&format!("{p}attention.sliding_window"), 0);
        if window > 0 {
            put(&mut c, "model_type", "mistral");
            put(&mut c, "sliding_window", window);
        } else if g.str("general.name", "").to_lowercase().contains("mistral") {
            put(&mut c, "model_type", "mistral");
        }
    }
    if family.hybrid() {
        hybrid(g, &p, family, &mut c)?;
    }
    if family.gemma() {
        families::gemma(g, family, &p, &mut c, dim, heads, head_dim, layers);
    }
    if family == Family::Phi3 {
        families::phi3(g, &p, &mut c);
    }
    if family == Family::DeepSeek2 {
        families::deepseek2(g, &p, &mut c)?;
    }
    if family == Family::GptOss {
        families::gpt_oss(g, &p, &mut c, layers)?;
    }
    if family == Family::Llama4 {
        families::llama4(g, &p, &mut c, layers)?;
    }
    if family == Family::Qwen3Moe {
        put(&mut c, "num_experts", need(g, &format!("{p}expert_count"))?);
        put(&mut c, "num_experts_per_tok", need(g, &format!("{p}expert_used_count"))?);
        put(&mut c, "moe_intermediate_size", need(g, &format!("{p}expert_feed_forward_length"))?);
        put(&mut c, "norm_topk_prob", true); // llama.cpp always normalizes the selected expert weights for qwen3moe
    }
    let mut scaling = rope_scaling(g, &p, family, head_dim)?;
    // Qwen3.5 is a vision-language family too (its projector is qwen3vl_merger): interleaved sections when the file has them
    let sec_key = format!("{p}rope.dimension_sections");
    let qwen35_sections = matches!(family, Family::Qwen35 | Family::Qwen35Moe) && g.longs(&sec_key).is_some_and(|s| s.len() >= 3);
    if matches!(family, Family::Qwen2Vl | Family::Qwen3Vl) || qwen35_sections {
        let sec = match g.longs(&sec_key) {
            Some(s) if s.len() >= 3 => s,
            _ => return Err(io(format!("GGUF metadata has no {sec_key} (Qwen-VL's rotary sections)"))),
        };
        let mut rs = scaling.take().unwrap_or_default();
        rs.entry("rope_type".to_string()).or_insert_with(|| Value::from("mrope"));
        put(&mut rs, "mrope_section", Value::array(sec.iter().copied()));
        if family == Family::Qwen3Vl || qwen35_sections {
            put(&mut rs, "mrope_interleaved", true);
        }
        scaling = Some(rs);
    }
    if let Some(s) = scaling {
        put(&mut c, "rope_scaling", Value::Object(s));
    }
    Ok(c)
}

/// The Qwen3-Next keys: the Gated DeltaNet sizes (`ssm.*`), the full-attention interval (or the per-layer
/// `attention.recurrent_layers`), the experts of `qwen3next` (none for the dense `qwen35`) and the value-head order
/// (`jllm_gguf_tiled_value_heads`).
fn hybrid(g: &GgufFile, p: &str, family: Family, c: &mut Config) -> Result<()> {
    let key_dim = need(g, &format!("{p}ssm.state_size"))?;
    let value_heads = need(g, &format!("{p}ssm.time_step_rank"))?;
    let inner = need(g, &format!("{p}ssm.inner_size"))?;
    if inner != key_dim * value_heads {
        return Err(io(format!(
            "{p}ssm.inner_size {} is not state_size x time_step_rank ({key_dim} x {value_heads}): value heads of another width than key heads are not supported",
            g.get(&format!("{p}ssm.inner_size")).map(super::meta::show).unwrap_or_default()
        )));
    }
    put(c, "linear_conv_kernel_dim", need(g, &format!("{p}ssm.conv_kernel"))?);
    put(c, "linear_key_head_dim", key_dim);
    put(c, "linear_value_head_dim", key_dim);
    put(c, "linear_num_key_heads", need(g, &format!("{p}ssm.group_count"))?);
    put(c, "linear_num_value_heads", value_heads);
    let layers = get_long(c, "num_hidden_layers");
    if let Some(rec) = bools(g, &format!("{p}attention.recurrent_layers")) {
        if (rec.len() as i64) < layers {
            return Err(io(format!("{p}attention.recurrent_layers has {} entries for {layers} layers", rec.len())));
        }
        let types: Vec<Value> = (0..layers as usize).map(|l| Value::from(if rec[l] { "linear_attention" } else { "full_attention" })).collect();
        put(c, "layer_types", Value::Array(types));
    } else {
        put(c, "full_attention_interval", g.num(&format!("{p}full_attention_interval"), 4));
    }
    if family != Family::Qwen3Next {
        // the Qwen3.5 generation: value heads tiled
        put(c, GGUF_TILED_VALUE_HEADS, true);
    }
    if family == Family::Qwen35 {
        put(c, "num_experts", 0i64);
    } else {
        put(c, "num_experts", need(g, &format!("{p}expert_count"))?);
        put(c, "num_experts_per_tok", need(g, &format!("{p}expert_used_count"))?);
        put(c, "moe_intermediate_size", need(g, &format!("{p}expert_feed_forward_length"))?);
        let shared_default = c.get("intermediate_size").and_then(Value::as_i64).unwrap_or(0);
        put(c, "shared_expert_intermediate_size", g.num(&format!("{p}expert_shared_feed_forward_length"), shared_default));
        put(c, "norm_topk_prob", true);
        put(c, "decoder_sparse_step", 1i64);
        // llama.cpp's loader wants experts in every layer; a file with a dense layer between them still loads
        let dense: Vec<i64> = (0..layers).filter(|l| !g.has_tensor(&format!("blk.{l}.ffn_gate_inp.weight"))).collect();
        put(c, "mlp_only_layers", Value::array(dense));
    }
    Ok(())
}

fn rope_scaling(g: &GgufFile, p: &str, family: Family, head_dim: i64) -> Result<Option<Config>> {
    let ty = g.str(&format!("{p}rope.scaling.type"), "none");
    let mut rs = Config::new();
    match ty {
        "" | "none" => {}
        "linear" => {
            put(&mut rs, "rope_type", "linear");
            put(&mut rs, "factor", g.dbl(&format!("{p}rope.scaling.factor"), 1.0));
        }
        "yarn" => {
            // the keys convert_hf_to_gguf.py writes for a rope_scaling of type yarn; attn_factor multiplies ggml's own
            // 0.1 ln(factor) + 1 (ggml_rope_yarn), which is transformers' attention_factor
            let factor = g.dbl(&format!("{p}rope.scaling.factor"), 1.0);
            put(&mut rs, "rope_type", "yarn");
            put(&mut rs, "factor", factor);
            if let Some(o) = long(g, &format!("{p}rope.scaling.original_context_length")) {
                put(&mut rs, "original_max_position_embeddings", o);
            }
            if let Some(b) = double(g, &format!("{p}rope.scaling.yarn_beta_fast")) {
                put(&mut rs, "beta_fast", b);
            }
            if let Some(b) = double(g, &format!("{p}rope.scaling.yarn_beta_slow")) {
                put(&mut rs, "beta_slow", b);
            }
            if let Some(MetaValue::Bool(t)) = g.get(&format!("{p}rope.scaling.yarn_truncate")) {
                // gpt-oss: transformers' truncate=false keeps the correction range fractional; the converter writes it
                // (llama.cpp's ggml_rope_yarn_corr_dims always rounds it outwards)
                put(&mut rs, "truncate", *t);
            }
            let attn = g.dbl(&format!("{p}rope.scaling.attn_factor"), 1.0);
            if attn != 1.0 {
                put(&mut rs, "attention_factor", attn * rope::yarn_mscale(factor, 1.0));
            }
            if g.dbl(&format!("{p}rope.scaling.yarn_log_multiplier"), 0.0) != 0.0 {
                if family != Family::DeepSeek2 {
                    return Err(io(format!("{p}rope.scaling.yarn_log_multiplier (DeepSeek's mscale_all_dim) is not supported")));
                }
                families::deepseek_yarn(g, p, &mut rs);
            }
            if let Some(ya) = double(g, &format!("{p}rope.scaling.yarn_attn_factor"))
                && ya > 0.0
                && family != Family::DeepSeek2
            {
                // convert_hf_to_gguf.py writes a config's attention_factor here (llama.cpp's loader does not read it)
                put(&mut rs, "attention_factor", ya);
            }
        }
        other => {
            return Err(io(format!(
                "unsupported rope scaling type '{other}' ({p}rope.scaling.type); supported: none, linear, yarn, and llama3 via rope_freqs.weight"
            )));
        }
    }
    if let Some(long_rope) = families::long_rope(g, p)? {
        return Ok(Some(long_rope));
    }
    if g.has_tensor("rope_freqs.weight") {
        // llama.cpp stores Llama 3.x's scaled frequencies as per-pair divisors
        let t = g.tensor("rope_freqs.weight")?;
        if t.ggml_type != GgmlType::F32 || t.dims.len() != 1 {
            return Err(io(format!("rope_freqs.weight must be an F32 vector, got {t}")));
        }
        let n = t.cols() as usize;
        let mut row = vec![0f32; n];
        codec::dequantize_row(GgmlType::F32, &g.data(t), n, &mut row)?;
        let f: Vec<f64> = row.iter().map(|&x| f64::from(x)).collect();
        let max = f.iter().copied().fold(1.0, f64::max);
        let ctx = g.num(&format!("{p}context_length"), 8192);
        let mut out = Config::new();
        if matches_llama3(&f, max, g.dbl(&format!("{p}rope.freq_base"), 10000.0), head_dim) {
            put(&mut out, "rope_type", "llama3");
            put(&mut out, "factor", max);
            put(&mut out, "low_freq_factor", 1.0);
            put(&mut out, "high_freq_factor", 4.0);
            put(&mut out, "original_max_position_embeddings", 8192i64);
        } else {
            // any other table of divisors: the longrope form with one table for every length
            let table = Value::array(f.iter().copied());
            put(&mut out, "rope_type", "longrope");
            put(&mut out, "short_factor", table.clone());
            put(&mut out, "long_factor", table);
            put(&mut out, "factor", 1.0);
            put(&mut out, "attention_factor", 1.0);
            put(&mut out, "original_max_position_embeddings", ctx.max(2));
        }
        return Ok(Some(out));
    }
    Ok(if rs.is_empty() { None } else { Some(rs) })
}

/// True if `f` is the Llama 3.x table (low = 1, high = 4, original context 8192) for the largest divisor `factor`.
fn matches_llama3(f: &[f64], factor: f64, base: f64, head_dim: i64) -> bool {
    if factor <= 1.0 || f.len() as i64 != head_dim / 2 {
        return false;
    }
    let low = 8192.0 / 1.0;
    let high = 8192.0 / 4.0;
    for (i, &fi) in f.iter().enumerate() {
        let freq = 1.0 / base.powf((2.0 * i as f64) / head_dim as f64);
        let wavelen = 2.0 * std::f64::consts::PI / freq;
        let want = if wavelen < high {
            1.0
        } else if wavelen > low {
            factor
        } else {
            let smooth = (8192.0 / wavelen - 1.0) / (4.0 - 1.0);
            1.0 / ((1.0 - smooth) / factor + smooth)
        };
        if (fi - want).abs() > 1e-4 * want {
            return false;
        }
    }
    true
}
