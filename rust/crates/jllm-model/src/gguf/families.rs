//! Port of `gguf/GgufFamilies.java`: the metadata mapping of the architectures beyond the Llama / Qwen ones of
//! [`super::architecture`]: for each, the Hugging Face `config.json` keys that llama.cpp's converter wrote the GGUF keys
//! from, read back, with the defaults llama.cpp's loader applies where a key is absent. One function per family; see
//! docs/16-gguf.md (16.12).
#![forbid(unsafe_code)]

use super::architecture::Family;
use super::meta::{Config, bools, double, eos_list, get_long, io, long, need, put, scalar};
use crate::arch::{GGUF_GROUPED_SSM_NORM, GGUF_INTERLEAVED_ROPE};
use jllm_base::{Result, Value};
use jllm_formats::{GgmlType, GgufFile, MetaValue, codec, gguf};

type Tensor = gguf::Tensor;

// ------------------------------------------------------------------ Gemma 2 / Gemma 3 / Gemma 4

/// `gemma2` / `gemma3` / `gemma4`: GeLU-tanh, sandwich norms (the file's norms already hold `1 + w`, as the converter adds
/// the 1), the embedding scaled by `sqrt(dim)` in float, the attention scale `1/sqrt(head_dim)` (llama.cpp ignores
/// `query_pre_attn_scalar`; only the 27B models, 46 / 62 layers, use `1/sqrt(dim/heads)`), the local layers from
/// `attention.sliding_window` and its pattern (default every 2nd layer for Gemma 2, 5 of 6 for Gemma 3; or a per-layer
/// bool array), the local rope base `rope.freq_base_swa`, and the optional soft-caps.
pub fn gemma(g: &GgufFile, family: Family, p: &str, c: &mut Config, dim: i64, heads: i64, head_dim: i64, layers: i64) {
    let g3 = family == Family::Gemma3;
    let g4 = family.gemma4();
    put(c, "hidden_act", "gelu_pytorch_tanh");
    put(c, "hidden_activation", "gelu_pytorch_tanh");
    put(c, "torch_dtype", "float32"); // llama.cpp scales by sqrtf(n_embd) with no rounding to the checkpoint's dtype
    let big = if g3 { 62 } else { 46 };
    put(c, "query_pre_attn_scalar", (if layers == big { dim / heads } else { head_dim }) as f64);
    let window = g.num(&format!("{p}attention.sliding_window"), 0);
    let pat_key = format!("{p}attention.sliding_window_pattern");
    let pattern = bools(g, &pat_key);
    let n = g.num(&pat_key, if g3 || g4 { 6 } else { 2 });
    let mut types: Vec<&str> = Vec::new();
    for l in 0..layers {
        let local = if window <= 0 {
            false // no window: every layer is a global one with the global rope base
        } else if let Some(b) = pattern {
            (l as usize) < b.len() && b[l as usize]
        } else {
            n == 0 || (l % n) < (n - 1)
        };
        types.push(if local { "sliding_attention" } else { "full_attention" });
    }
    if window > 0 {
        put(c, "sliding_window", window);
    }
    put(c, "layer_types", Value::array(types.iter().map(|s| Value::from(*s))));
    if g3 {
        put(c, "rope_local_base_freq", g.dbl(&format!("{p}rope.freq_base_swa"), 10000.0));
    }
    if g4 {
        // Gemma 4: the full layers use proportional RoPE over the whole (wide) head; the sliding layers a plain table at the
        // local base. llama.cpp writes the proportional part as a rope_freqs table whose factors beyond the rotated pairs
        // are 1e30 (a zero frequency); its finite prefix gives partial_rotary_factor.
        let theta = g.dbl(&format!("{p}rope.freq_base"), 1_000_000.0);
        let local_theta = g.dbl(&format!("{p}rope.freq_base_swa"), 10_000.0);
        let full_head_dim = g.num(&format!("{p}attention.key_length"), head_dim);
        put(c, "global_head_dim", full_head_dim);
        c.entry("num_global_key_value_heads".to_string()).or_insert_with(|| Value::Long(1));
        let partial = proportional_factor(g, full_head_dim);
        let full = Value::obj([("rope_type", Value::from("proportional")), ("rope_theta", Value::from(theta)), ("partial_rotary_factor", Value::from(partial))]);
        let local = Value::obj([("rope_type", Value::from("default")), ("rope_theta", Value::from(local_theta))]);
        put(c, "rope_parameters", Value::obj([("full_attention", full), ("sliding_attention", local)]));
        // K = V when the full-attention layers have no attn_v tensor (the 12B); keep the projection otherwise
        let k_eq_v = !types.iter().enumerate().any(|(l, t)| *t != "sliding_attention" && g.has_tensor(&format!("blk.{l}.attn_v.weight")));
        put(c, "attention_k_eq_v", k_eq_v);
    }
    for k in ["attn_logit_softcapping", "final_logit_softcapping"] {
        if let Some(s) = double(g, &format!("{p}{k}")) {
            put(c, k, s);
        } else if g3 {
            put(c, k, Value::Null); // llama.cpp's loader switches Gemma 3's caps off when the keys are absent
        }
    }
}

/// The rotated fraction of a Gemma 4 full-attention head from its `rope_freqs.weight`: the factors before the 1e30 tail
/// (llama.cpp's zero frequency) divided by `head_dim / 2`; 0.25 when the file has no table.
fn proportional_factor(g: &GgufFile, head_dim: i64) -> f64 {
    if !g.has_tensor("rope_freqs.weight") || head_dim <= 0 {
        return 0.25;
    }
    let Ok(t) = g.tensor("rope_freqs.weight") else { return 0.25 };
    match table(g, t) {
        Ok(f) => {
            let active = f.iter().filter(|v| v.as_f64().unwrap_or(0.0) < 1e20).count();
            let p = 2.0 * active as f64 / head_dim as f64;
            if p > 0.0 && p <= 1.0 { p } else { 0.25 }
        }
        Err(_) => 0.25, // an unusual table: the released 12B's 0.25
    }
}

// ------------------------------------------------------------------ Phi-3

/// `phi3`: the sliding window of the file (llama.cpp ignores it, the engine applies it as transformers does).
pub fn phi3(g: &GgufFile, p: &str, c: &mut Config) {
    let window = g.num(&format!("{p}attention.sliding_window"), 0);
    if window > 0 {
        put(c, "sliding_window", window);
    }
}

/// LongRoPE from `rope_factors_long.weight` / `rope_factors_short.weight` (Phi-3 128k, Phi-4-mini): the two per-pair
/// divisor tables, `rope.scaling.original_context_length` as the switch point (the long table when the context exceeds
/// it), `rope.scaling.attn_factor` (1 when absent, as in llama.cpp) as the cos/sin amplitude. `None` when the file has no
/// such tables.
pub fn long_rope(g: &GgufFile, p: &str) -> Result<Option<Config>> {
    if !g.has_tensor("rope_factors_long.weight") || !g.has_tensor("rope_factors_short.weight") {
        return Ok(None);
    }
    let mut out = Config::new();
    put(&mut out, "rope_type", "longrope");
    put(&mut out, "long_factor", Value::Array(table(g, g.tensor("rope_factors_long.weight")?)?));
    put(&mut out, "short_factor", Value::Array(table(g, g.tensor("rope_factors_short.weight")?)?));
    let ctx = g.num(&format!("{p}context_length"), 4096);
    let orig = g.num(&format!("{p}rope.scaling.original_context_length"), ctx);
    put(&mut out, "original_max_position_embeddings", orig.max(2));
    put(&mut out, "factor", ctx as f64 / orig.max(1) as f64);
    put(&mut out, "attention_factor", g.dbl(&format!("{p}rope.scaling.attn_factor"), 1.0));
    Ok(Some(out))
}

/// An F32 vector tensor as a list of doubles.
pub fn table(g: &GgufFile, t: &Tensor) -> Result<Vec<Value>> {
    if t.ggml_type != GgmlType::F32 || t.dims.len() != 1 {
        return Err(io(format!("{} must be an F32 vector, got {t}", t.name)));
    }
    let n = t.cols() as usize;
    let mut row = vec![0f32; n];
    codec::dequantize_row(GgmlType::F32, &g.data(t), n, &mut row)?;
    Ok(row.iter().map(|&v| Value::Double(f64::from(v))).collect())
}

// ------------------------------------------------------------------ Mamba

/// `mamba` (Mamba v1, not the classic-with-B/C-norm `falcon_mamba` variant): the state-space sizes from `ssm.*`. The
/// converter writes `head_count 0`, `feed_forward_length 0` and a 2^20 context.
pub fn mamba(g: &GgufFile) -> Result<Config> {
    let p = "mamba.";
    let mut c = Config::new();
    put(&mut c, "model_type", "mamba");
    let dim = need(g, &format!("{p}embedding_length"))?;
    put(&mut c, "hidden_size", dim);
    put(&mut c, "num_hidden_layers", need(g, &format!("{p}block_count"))?);
    let embed = g.tensors().get("token_embd.weight").ok_or_else(|| io("GGUF has no token_embd.weight"))?;
    put(&mut c, "vocab_size", embed.rows() as i64);
    let inner = need(g, &format!("{p}ssm.inner_size"))?;
    put(&mut c, "intermediate_size", inner);
    put(&mut c, "expand", inner / dim);
    put(&mut c, "state_size", need(g, &format!("{p}ssm.state_size"))?);
    put(&mut c, "conv_kernel", need(g, &format!("{p}ssm.conv_kernel"))?);
    put(&mut c, "time_step_rank", need(g, &format!("{p}ssm.time_step_rank"))?);
    put(&mut c, "layer_norm_epsilon", g.dbl(&format!("{p}attention.layer_norm_rms_epsilon"), 1e-5));
    put(&mut c, "use_bias", false);
    put(&mut c, "use_conv_bias", g.has_tensor("blk.0.ssm_conv1d.bias"));
    put(&mut c, "hidden_act", "silu");
    put(&mut c, "tie_word_embeddings", !g.has_tensor("output.weight"));
    put(&mut c, "max_position_embeddings", g.num(&format!("{p}context_length"), 1 << 20));
    put(&mut c, "eos_token_id", eos_list(g));
    if g.bool(&format!("{p}ssm.dt_b_c_rms"), false) {
        return Err(io("Falcon-Mamba (mamba.ssm.dt_b_c_rms: RMS norm on dt, B and C) is not supported"));
    }
    Ok(c)
}

// ------------------------------------------------------------------ gpt-oss

/// `gpt-oss`: sliding-window and full attention layers alternating (llama.cpp's pattern of 2, the even layers sliding,
/// unless the file has an `attention.sliding_window_pattern`), a learned sink logit per head (`attn_sinks`), biases on
/// q / k / v / o, on the router and on the experts, the top-k-then-softmax router, YaRN. The expert width is
/// `expert_feed_forward_length`. The clamped SwiGLU's limit and alpha are not in the file: llama.cpp's graph uses
/// gpt-oss's 7.0 and 1.702 (`LLM_FFN_SWIGLU_OAI_MOE`), and so does this mapping.
pub fn gpt_oss(g: &GgufFile, p: &str, c: &mut Config, layers: i64) -> Result<()> {
    put(c, "model_type", "gpt_oss");
    put(c, "num_local_experts", need(g, &format!("{p}expert_count"))?);
    put(c, "num_experts_per_tok", need(g, &format!("{p}expert_used_count"))?);
    put(c, "intermediate_size", need(g, &format!("{p}expert_feed_forward_length"))?);
    put(c, "sliding_window", need(g, &format!("{p}attention.sliding_window"))?);
    put(c, "layer_types", window_types(g, p, layers, 2, "sliding_attention", "full_attention"));
    put(c, "swiglu_limit", 7.0);
    put(c, "swiglu_alpha", 1.702);
    if !c.contains_key("rope_scaling") {
        // the file says no scaling; the family's own default (YaRN x32) must not apply
        put(c, "rope_scaling", Value::obj([("rope_type", Value::from("default"))]));
    }
    Ok(())
}

/// The layer types of llama.cpp's `load_swa_pattern(n)`: the file's `attention.sliding_window_pattern` (a bool per layer)
/// when it has one, else layer `l` uses the window when `l % n < n - 1`.
pub fn window_types(g: &GgufFile, p: &str, layers: i64, n: i64, windowed: &str, full: &str) -> Value {
    let key = format!("{p}attention.sliding_window_pattern");
    let pattern = bools(g, &key);
    let every = long(g, &key).unwrap_or(n);
    Value::array((0..layers).map(|l| {
        let local = match pattern {
            Some(b) => (l as usize) < b.len() && b[l as usize],
            None => every == 0 || l % every < every - 1,
        };
        Value::from(if local { windowed } else { full })
    }))
}

// ------------------------------------------------------------------ Llama 4

/// `llama4` (text): llama.cpp writes none of the attention extras and hard-codes them in its loader, as Scout and Maverick
/// ship them: chunked attention of 8192 positions on three layers of four (the fourth is a NoPE layer with global
/// attention, `n_no_rope_layer_step` 4), the attention temperature of the NoPE layers (floor 8192, scale 0.1), and the L2
/// norm of q and k on the rotated layers unless the model has 128 experts (Maverick). A file with `attention.sliding_window`
/// 0 (MobileLLM-style) has neither chunks nor NoPE layers before the last. The dense width is `feed_forward_length`, the
/// experts' (and the shared expert's) `expert_feed_forward_length`; MoE layers every `interleave_moe_layer_step`. The q / k
/// rows are in the Hugging Face order (the converter does not permute them for llama4), which is the family's pairing
/// already.
pub fn llama4(g: &GgufFile, p: &str, c: &mut Config, layers: i64) -> Result<()> {
    put(c, "model_type", "llama4_text");
    let experts = need(g, &format!("{p}expert_count"))?;
    put(c, "num_local_experts", experts);
    put(c, "num_experts_per_tok", need(g, &format!("{p}expert_used_count"))?);
    let dense = c.get("intermediate_size").cloned().unwrap_or(Value::Null);
    put(c, "intermediate_size_mlp", dense);
    put(c, "intermediate_size", need(g, &format!("{p}expert_feed_forward_length"))?);
    put(c, "interleave_moe_layer_step", need(g, &format!("{p}interleave_moe_layer_step"))?);
    let no_chunks = long(g, &format!("{p}attention.sliding_window")) == Some(0);
    let types = if no_chunks {
        put(c, "attention_chunk_size", Value::Null);
        put(c, "no_rope_layer_interval", layers);
        put(c, "attn_temperature_tuning", false);
        Value::array((0..layers).map(|_| Value::from("full_attention")))
    } else {
        put(c, "attention_chunk_size", 8192i64);
        put(c, "no_rope_layer_interval", 4i64);
        put(c, "attn_temperature_tuning", true);
        put(c, "floor_scale", 8192i64);
        put(c, "attn_scale", 0.1);
        window_types(g, p, layers, 4, "chunked_attention", "full_attention")
    };
    put(c, "layer_types", types);
    put(c, "use_qk_norm", experts != 128);
    Ok(())
}

// ------------------------------------------------------------------ attention / state-space hybrids

/// The keys every hybrid shares: sizes, vocabulary, tokens, and the attention heads of the attention layers.
fn hybrid_base(g: &GgufFile, p: &str, model_type: &str) -> Result<Config> {
    let mut c = Config::new();
    put(&mut c, "model_type", model_type);
    put(&mut c, "hidden_size", need(g, &format!("{p}embedding_length"))?);
    put(&mut c, "num_hidden_layers", need(g, &format!("{p}block_count"))?);
    let embed = g.tensors().get("token_embd.weight").ok_or_else(|| io("GGUF has no token_embd.weight"))?;
    put(&mut c, "vocab_size", embed.rows() as i64);
    put(&mut c, "max_position_embeddings", g.num(&format!("{p}context_length"), 1 << 20));
    put(&mut c, "tie_word_embeddings", !g.has_tensor("output.weight"));
    if let Some(b) = long(g, "tokenizer.ggml.bos_token_id") {
        put(&mut c, "bos_token_id", b);
    }
    put(&mut c, "eos_token_id", eos_list(g));
    put(&mut c, "hidden_act", "silu");
    let kv = per_layer(g, &format!("{p}attention.head_count_kv"), get_long(&c, "num_hidden_layers") as usize)?;
    let kv_heads = kv.iter().copied().fold(0, i64::max);
    if kv_heads > 0 {
        put(&mut c, "num_attention_heads", scalar(g, &format!("{p}attention.head_count"))?);
        put(&mut c, "num_key_value_heads", kv_heads);
    }
    if let Some(kl) = long(g, &format!("{p}attention.key_length")) {
        put(&mut c, "head_dim", kl);
    }
    put(&mut c, "attention_bias", g.has_tensor(&format!("{}attn_q.bias", first_attention(&kv))));
    Ok(c)
}

/// A per-layer integer key: its array, or its one value for every layer (0 when absent).
pub fn per_layer(g: &GgufFile, key: &str, layers: usize) -> Result<Vec<i64>> {
    let mut out = vec![0i64; layers];
    match g.get(key) {
        Some(MetaValue::Ints(a)) => {
            if a.len() < layers {
                return Err(io(format!("{key} has {} entries for {layers} layers", a.len())));
            }
            out.copy_from_slice(&a[..layers]);
        }
        Some(v @ (MetaValue::Int(_) | MetaValue::Float(_))) => out.fill(v.as_long().unwrap_or(0)),
        _ => {}
    }
    Ok(out)
}

fn first_attention(kv: &[i64]) -> String {
    match kv.iter().position(|&v| v > 0) {
        Some(l) => format!("blk.{l}."),
        None => "blk.0.".to_string(),
    }
}

/// The Mamba-2 sizes of Granite 4 / Nemotron-H: `[d_inner, heads, head_dim, groups, state, conv_kernel]`.
fn mamba2(g: &GgufFile, p: &str) -> Result<[i64; 6]> {
    let inner = need(g, &format!("{p}ssm.inner_size"))?;
    let heads = need(g, &format!("{p}ssm.time_step_rank"))?; // llama.cpp keeps the Mamba-2 head count here
    if inner % heads != 0 {
        return Err(io(format!("{p}ssm.inner_size {inner} is not a multiple of ssm.time_step_rank {heads}")));
    }
    Ok([inner, heads, inner / heads, need(g, &format!("{p}ssm.group_count"))?, need(g, &format!("{p}ssm.state_size"))?, need(g, &format!("{p}ssm.conv_kernel"))?])
}

fn non_zero(v: f64) -> f64 {
    if v == 0.0 { 1.0 } else { v } // llama.cpp: 0 (absent) means no scaling
}

fn count_non_zero(a: &[i64]) -> usize {
    a.iter().filter(|&&v| v != 0).count()
}

/// `granitehybrid` (Granite 4): a layer is a Mamba-2 one when its `attention.head_count_kv` is 0, an attention one
/// otherwise; each has the MoE of `expert_count` experts of `feed_forward_length` plus the shared expert of
/// `expert_shared_feed_forward_length` (or, without experts, a dense MLP of `feed_forward_length`); the muP multipliers
/// (`attention.scale`, absent meaning llama.cpp's `1/sqrt(head_dim)`, `embedding_scale`, `residual_scale`, `logit_scale`);
/// RoPE only when `rope.scaling.finetuned` is true (its default), on q / k rows the converter permuted. The gated norm of
/// the Mamba-2 output is per group, as llama.cpp computes it (`jllm_gguf_grouped_ssm_norm`).
pub fn granite_hybrid(g: &GgufFile) -> Result<Config> {
    let p = "granitehybrid.";
    let mut c = hybrid_base(g, p, "granitemoehybrid")?;
    let layers = get_long(&c, "num_hidden_layers") as usize;
    let dim = get_long(&c, "hidden_size");
    let kv = per_layer(g, &format!("{p}attention.head_count_kv"), layers)?;
    put(&mut c, "layer_types", Value::array(kv.iter().map(|&v| Value::from(if v == 0 { "mamba" } else { "attention" }))));
    put(&mut c, "rms_norm_eps", g.dbl(&format!("{p}attention.layer_norm_rms_epsilon"), 1e-5));
    let experts = g.num(&format!("{p}expert_count"), 0);
    let ff = need(g, &format!("{p}feed_forward_length"))?;
    put(&mut c, "num_local_experts", experts);
    put(&mut c, "intermediate_size", ff);
    if experts > 0 {
        put(&mut c, "num_experts_per_tok", need(g, &format!("{p}expert_used_count"))?);
        if g.num(&format!("{p}expert_shared_feed_forward_length"), 0) <= 0 {
            return Err(io(format!("Granite 4 without a shared expert ({p}expert_shared_feed_forward_length) is not supported")));
        }
        put(&mut c, "shared_intermediate_size", g.num(&format!("{p}expert_shared_feed_forward_length"), 0));
    } else {
        put(&mut c, "shared_intermediate_size", ff);
    }
    let heads = g.num(&format!("{p}attention.head_count"), 0);
    if c.contains_key("num_attention_heads") {
        let head_dim = match c.get("head_dim") {
            Some(Value::Long(h)) => *h,
            _ => dim / heads.max(1),
        };
        let scale = g.dbl(&format!("{p}attention.scale"), 0.0);
        put(&mut c, "attention_multiplier", if scale != 0.0 { scale } else { 1.0 / (head_dim as f64).sqrt() });
    }
    put(&mut c, "embedding_multiplier", non_zero(g.dbl(&format!("{p}embedding_scale"), 0.0)));
    put(&mut c, "residual_multiplier", non_zero(g.dbl(&format!("{p}residual_scale"), 0.0)));
    put(&mut c, "logits_scaling", non_zero(g.dbl(&format!("{p}logit_scale"), 0.0)));
    let rope = g.bool(&format!("{p}rope.scaling.finetuned"), true);
    put(&mut c, "position_embedding_type", if rope { "rope" } else { "nope" });
    if rope {
        put(&mut c, "rope_theta", g.dbl(&format!("{p}rope.freq_base"), 10000.0));
        put(&mut c, GGUF_INTERLEAVED_ROPE, true);
    }
    if layers > count_non_zero(&kv) {
        let m = mamba2(g, p)?;
        put(&mut c, "mamba_n_heads", m[1]);
        put(&mut c, "mamba_d_head", m[2]);
        put(&mut c, "mamba_expand", m[0] / dim);
        put(&mut c, "mamba_n_groups", m[3]);
        put(&mut c, "mamba_d_state", m[4]);
        put(&mut c, "mamba_d_conv", m[5]);
        put(&mut c, GGUF_GROUPED_SSM_NORM, true);
    }
    Ok(c)
}

/// `nemotron_h`: per layer a Mamba-2 mixer (`attention.head_count_kv` and `feed_forward_length` both 0), an attention mixer
/// (`feed_forward_length` 0) or a ReLU-squared MLP of that width, written back as the `hybrid_override_pattern` ("M", "*",
/// "-"); one norm per layer with `attention.layer_norm_epsilon`; attention without positions. llama.cpp's scan does not
/// clamp the step size, so `time_step_min` is 0 here.
pub fn nemotron_h(g: &GgufFile) -> Result<Config> {
    let p = "nemotron_h.";
    let mut c = hybrid_base(g, p, "nemotron_h")?;
    let layers = get_long(&c, "num_hidden_layers") as usize;
    if g.num(&format!("{p}expert_count"), 0) > 0 {
        return Err(io("Nemotron-H mixture-of-experts layers are not supported"));
    }
    let kv = per_layer(g, &format!("{p}attention.head_count_kv"), layers)?;
    let ff = per_layer(g, &format!("{p}feed_forward_length"), layers)?;
    let mut pattern = String::new();
    let mut width = 0;
    for l in 0..layers {
        pattern.push(if ff[l] > 0 { '-' } else if kv[l] > 0 { '*' } else { 'M' });
        if ff[l] > 0 {
            if width != 0 && width != ff[l] {
                return Err(io(format!("{p}feed_forward_length differs between MLP layers ({width}, {})", ff[l])));
            }
            width = ff[l];
        }
    }
    put(&mut c, "hybrid_override_pattern", pattern.as_str());
    put(&mut c, "intermediate_size", width);
    let eps = g.dbl(&format!("{p}attention.layer_norm_epsilon"), g.dbl(&format!("{p}attention.layer_norm_rms_epsilon"), 1e-5));
    put(&mut c, "layer_norm_epsilon", eps);
    put(&mut c, "mamba_hidden_act", "silu");
    put(&mut c, "mlp_hidden_act", "relu2");
    if pattern.contains('M') {
        let m = mamba2(g, p)?;
        put(&mut c, "mamba_num_heads", m[1]);
        put(&mut c, "mamba_head_dim", m[2]);
        put(&mut c, "n_groups", m[3]);
        put(&mut c, "ssm_state_size", m[4]);
        put(&mut c, "conv_kernel", m[5]);
        put(&mut c, "time_step_min", 0.0);
    }
    Ok(c)
}

/// `jamba`: an attention layer where `attention.head_count_kv` is non-zero, a Mamba-1 one (with the norms of dt, B and C)
/// otherwise; a MoE where the layer has `ffn_gate_inp`, a SwiGLU MLP otherwise. The family's config describes both by a
/// period and an offset, which are recovered from the layers (and checked).
pub fn jamba(g: &GgufFile) -> Result<Config> {
    let p = "jamba.";
    let mut c = hybrid_base(g, p, "jamba")?;
    let layers = get_long(&c, "num_hidden_layers") as usize;
    let dim = get_long(&c, "hidden_size");
    let kv = per_layer(g, &format!("{p}attention.head_count_kv"), layers)?;
    let attn: Vec<bool> = kv.iter().map(|&v| v > 0).collect();
    let moe: Vec<bool> = (0..layers).map(|l| g.has_tensor(&format!("blk.{l}.ffn_gate_inp.weight"))).collect();
    let a = periodic(&attn, "attention")?;
    let e = periodic(&moe, "expert")?;
    put(&mut c, "attn_layer_period", a.0);
    put(&mut c, "attn_layer_offset", a.1);
    put(&mut c, "expert_layer_period", e.0);
    put(&mut c, "expert_layer_offset", e.1);
    put(&mut c, "num_experts", g.num(&format!("{p}expert_count"), 0));
    put(&mut c, "num_experts_per_tok", g.num(&format!("{p}expert_used_count"), 0));
    put(&mut c, "intermediate_size", need(g, &format!("{p}feed_forward_length"))?);
    put(&mut c, "rms_norm_eps", g.dbl(&format!("{p}attention.layer_norm_rms_epsilon"), 1e-6));
    if count_non_zero(&kv) < layers {
        let inner = need(g, &format!("{p}ssm.inner_size"))?;
        if inner % dim != 0 {
            return Err(io(format!("{p}ssm.inner_size {inner} is not a multiple of embedding_length {dim}")));
        }
        put(&mut c, "mamba_expand", inner / dim);
        put(&mut c, "mamba_d_state", need(g, &format!("{p}ssm.state_size"))?);
        put(&mut c, "mamba_d_conv", need(g, &format!("{p}ssm.conv_kernel"))?);
        put(&mut c, "mamba_dt_rank", need(g, &format!("{p}ssm.time_step_rank"))?);
    }
    Ok(c)
}

/// `(period, offset)` with `mask[l] == (l % period == offset)` for every layer, or an error.
pub fn periodic(mask: &[bool], what: &str) -> Result<(i64, i64)> {
    let on: Vec<usize> = mask.iter().enumerate().filter(|(_, m)| **m).map(|(l, _)| l).collect();
    let period = if on.len() >= 2 { (on[1] - on[0]) as i64 } else { mask.len() as i64 + 1 };
    let offset = if on.is_empty() { mask.len() as i64 } else { on[0] as i64 % period };
    for (l, &m) in mask.iter().enumerate() {
        if m != (l as i64 % period == offset) {
            let list = on.iter().map(usize::to_string).collect::<Vec<_>>().join(", ");
            return Err(io(format!("the {what} layers of this Jamba GGUF ([{list}]) are not every n-th layer")));
        }
    }
    Ok((period, offset))
}

// ------------------------------------------------------------------ DeepSeek-V2 / V3 (deepseek2)

/// `deepseek2`: Multi-head Latent Attention with the sizes of `attention.kv_lora_rank`, `q_lora_rank`,
/// `key_length_mla` / `value_length_mla` (the K and V widths after "decompression": `nope + rope` and `v`; older files only
/// have `key_length` / `value_length` with those meanings and an unsplit `attn_kv_b`), the dense prefix
/// `leading_dense_block_count`, routed experts with the gating function (sigmoid when 2) and the group-limited selection of
/// `expert_group_*`, shared experts and the YaRN of the rotary slice, whose `yarn_log_multiplier` is `0.1 * mscale_all_dim`.
pub fn deepseek2(g: &GgufFile, p: &str, c: &mut Config) -> Result<()> {
    c.shift_remove("head_dim");
    c.shift_remove("partial_rotary_factor");
    let rope = need(g, &format!("{p}rope.dimension_count"))?;
    let kv_lora = need(g, &format!("{p}attention.kv_lora_rank"))?;
    let (qk, v) = match (long(g, &format!("{p}attention.key_length_mla")), long(g, &format!("{p}attention.value_length_mla"))) {
        (Some(k), Some(v)) => (k, v),
        _ => (need(g, &format!("{p}attention.key_length"))?, need(g, &format!("{p}attention.value_length"))?),
    };
    if qk <= rope {
        return Err(io(format!("{p}attention.key_length_mla {qk} must exceed rope.dimension_count {rope}")));
    }
    put(c, "kv_lora_rank", kv_lora);
    put(c, "qk_rope_head_dim", rope);
    put(c, "qk_nope_head_dim", qk - rope);
    put(c, "v_head_dim", v);
    let q_lora = g.num(&format!("{p}attention.q_lora_rank"), 0);
    put(c, "q_lora_rank", if q_lora > 0 { Value::Long(q_lora) } else { Value::Null });
    let dense = g.num(&format!("{p}leading_dense_block_count"), 0);
    put(c, "first_k_dense_replace", dense);
    put(c, "moe_layer_freq", 1i64);
    let experts = g.num(&format!("{p}expert_count"), 0);
    let layers = get_long(c, "num_hidden_layers");
    if experts > 0 && dense < layers {
        put(c, "n_routed_experts", experts);
        put(c, "num_experts_per_tok", need(g, &format!("{p}expert_used_count"))?);
        put(c, "moe_intermediate_size", need(g, &format!("{p}expert_feed_forward_length"))?);
        put(c, "n_shared_experts", g.num(&format!("{p}expert_shared_count"), 0));
        let gating = g.num(&format!("{p}expert_gating_func"), 1);
        if gating != 1 && gating != 2 {
            return Err(io(format!("{p}expert_gating_func {gating} is not supported (1 = softmax, 2 = sigmoid)")));
        }
        put(c, "scoring_func", if gating == 2 { "sigmoid" } else { "softmax" });
        let scale = g.dbl(&format!("{p}expert_weights_scale"), 1.0);
        put(c, "routed_scaling_factor", scale);
        let norm = g.bool(&format!("{p}expert_weights_norm"), false);
        put(c, "norm_topk_prob", norm);
        let groups = g.num(&format!("{p}expert_group_count"), 1);
        put(c, "n_group", groups.max(1));
        put(c, "topk_group", g.num(&format!("{p}expert_group_used_count"), 1));
        let bias = g.has_tensor(&format!("blk.{dense}.exp_probs_b.bias"));
        // the file does not say how groups are scored: the selection bias belongs to DeepSeek-V3's noaux_tc (group score =
        // sum of its two best); without it V2's group_limited_greedy (group score = its best)
        put(c, "topk_method", if bias { "noaux_tc" } else if groups > 1 { "group_limited_greedy" } else { "greedy" });
        // V3's router normalizes the selected weights and then scales them; V2's scales only when it does not normalize.
        // llama.cpp always does the first (normalize if asked, then scale), so a file asking for both is V3's rule
        let norm_then_scale = norm && scale != 1.0;
        put(c, "model_type", if gating == 2 || bias || norm_then_scale { "deepseek_v3" } else { "deepseek_v2" });
    } else {
        put(c, "model_type", "deepseek_v2");
        put(c, "first_k_dense_replace", layers);
    }
    put(c, "tie_word_embeddings", !g.has_tensor("output.weight"));
    put(c, "attention_bias", false);
    Ok(())
}

/// DeepSeek's YaRN: llama.cpp needs `mscale == mscale_all_dim` (what DeepSeek-V2 / V3 ship), so the cos / sin amplitude is
/// 1 and only the softmax scale changes by `yarn_get_mscale(factor, mscale_all_dim)^2`.
pub fn deepseek_yarn(g: &GgufFile, p: &str, rs: &mut Config) {
    let log_mul = g.dbl(&format!("{p}rope.scaling.yarn_log_multiplier"), 0.0);
    if log_mul != 0.0 {
        let m = log_mul / 0.1;
        put(rs, "mscale", m);
        put(rs, "mscale_all_dim", m);
    }
}

