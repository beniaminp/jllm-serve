//! Port of `model/Families.java`: the parsers of the supported `model_type`s, one small function per family that holds
//! that family's defaults and switches, over a shared [`Draft`] that reads the keys every decoder has (with the
//! defaults of transformers' config classes) and resolves the per-layer [`LayerSpec`]s. Adding a family that fits the
//! existing vocabulary is a new function here plus a line in [`SUPPORTED`] (docs/14.12).
//!
//! Every error is Java's `IllegalArgumentException` message (`Error::InvalidArgument`), word for word: the tests compare
//! them with the Java parser's. The one exception is the tail of the "unsupported model" message, the list of supported
//! types, which Java prints in `Map.ofEntries` iteration order (different on every JVM start); here it is in the order of
//! [`SUPPORTED`].
#![forbid(unsafe_code)]

use crate::arch::{Architecture, Core, GGUF_INTERLEAVED_ROPE};
use crate::attention::{Attention, Gqa, Mla};
use crate::cfg;
use crate::decoder::Decoder;
use crate::hybrid;
use crate::jfmt;
use crate::layer_spec::{LayerSpec, Norms};
use crate::mamba::MambaArch;
use crate::mlp::{Activation, DeepSeek, Dense, ExpertSpec, Mlp, Moe, Router, TopK};
use crate::qwen3next;
use crate::rope::{Pairing, RopeTable};
use crate::scaling::Scaling;
use indexmap::IndexMap;
use jllm_base::{Error, Result, Value, javafmt};
use jllm_formats::halves::{f16_to_f32, f32_to_f16};

/// `model_type` values this engine implements, with the architecture class each corresponds to.
pub const SUPPORTED: [(&str, &str); 22] = [
    ("llama", "LlamaForCausalLM"),
    ("mistral", "MistralForCausalLM"),
    ("qwen2", "Qwen2ForCausalLM"),
    ("qwen3", "Qwen3ForCausalLM"),
    ("qwen3_moe", "Qwen3MoeForCausalLM"),
    ("glm", "GlmForCausalLM"),
    ("glm4", "Glm4ForCausalLM"),
    ("phi3", "Phi3ForCausalLM"),
    ("gemma2", "Gemma2ForCausalLM"),
    ("gemma3_text", "Gemma3ForCausalLM"),
    ("gemma4_text", "Gemma4ForCausalLM"),
    ("gemma4", "Gemma4ForCausalLM"),
    ("gemma4_unified_text", "Gemma4UnifiedForCausalLM"),
    ("mamba", "MambaForCausalLM"),
    ("deepseek_v2", "DeepseekV2ForCausalLM"),
    ("deepseek_v3", "DeepseekV3ForCausalLM"),
    ("qwen3_next", "Qwen3NextForCausalLM"),
    ("gpt_oss", "GptOssForCausalLM"),
    ("llama4_text", "Llama4ForCausalLM"),
    ("granitemoehybrid", "GraniteMoeHybridForCausalLM"),
    ("nemotron_h", "NemotronHForCausalLM"),
    ("jamba", "JambaForCausalLM"),
];

/// A multimodal wrapper whose `text_config` is a supported decoder (vision tensors are never read).
const WRAPPERS: [(&str, &str); 3] = [
    ("gemma3_text", "Gemma3ForConditionalGeneration"),
    ("gemma4_unified_text", "Gemma4UnifiedForConditionalGeneration"),
    ("llama4_text", "Llama4ForConditionalGeneration"),
];

fn supported_arch(model_type: &str) -> Option<&'static str> {
    SUPPORTED.iter().find(|(k, _)| *k == model_type).map(|(_, v)| *v)
}

fn wrapper_arch(model_type: &str) -> Option<&'static str> {
    WRAPPERS.iter().find(|(k, _)| *k == model_type).map(|(_, v)| *v)
}

/// `Families.parse`.
pub fn parse(c: &Value) -> Result<Architecture> {
    let archs = cfg::list(Some(c), "architectures");
    let declared_arch = archs.and_then(|a| a.first()).map(cfg::java_to_string);
    // the multimodal wrapper (Gemma 3 4B+): the decoder's hyper-parameters live in text_config; the wrapper-level ids
    // and dtype fill in what the text config leaves out
    let owned: Value;
    let c: &Value = if let Some(text) = cfg::map(Some(c), "text_config") {
        let mut merged: IndexMap<String, Value> = text.as_object().expect("object").clone();
        for k in ["bos_token_id", "torch_dtype"] {
            if matches!(merged.get(k), None | Some(Value::Null)) && !matches!(c.get(k), None | Some(Value::Null)) {
                merged.insert(k.to_string(), c.get(k).unwrap().clone());
            }
        }
        // a wrapper's eos list may add stops the text config does not list (Gemma 4: [1, 106])
        let m = Value::Object(merged.clone());
        let mut stops = cfg::int_list(Some(&m), "eos_token_id")?;
        for id in cfg::int_list(Some(c), "eos_token_id")? {
            if !stops.contains(&id) {
                stops.push(id);
            }
        }
        if !stops.is_empty() {
            merged.insert("eos_token_id".into(), Value::Array(stops.iter().map(|&i| Value::Long(i64::from(i))).collect()));
        }
        let mt = merged.get("model_type").and_then(Value::as_str).map(str::to_string);
        match mt.as_deref() {
            None | Some("gemma3") => {
                merged.insert("model_type".into(), "gemma3_text".into());
            }
            Some("gemma4") => {
                merged.insert("model_type".into(), "gemma4_text".into());
            }
            Some("gemma4_unified") => {
                merged.insert("model_type".into(), "gemma4_unified_text".into());
            }
            _ => {}
        }
        owned = Value::Object(merged);
        &owned
    } else {
        let mt = c.get("model_type").and_then(Value::as_str);
        let renamed = match mt {
            Some("gemma3") => Some("gemma3_text"),
            Some("gemma4") => Some("gemma4_text"),
            Some("gemma4_unified") => Some("gemma4_unified_text"),
            _ => None,
        };
        if let (Some(r), Value::Object(m)) = (renamed, c) {
            let mut m = m.clone();
            m.insert("model_type".into(), r.into());
            owned = Value::Object(m);
            &owned
        } else {
            c
        }
    };
    let mut model_type = cfg::get(Some(c), "model_type").and_then(Value::as_str).map(str::to_string);
    if let (None, Some(da)) = (&model_type, &declared_arch) {
        // Java takes whichever entry its hash map yields first; two keys share Gemma4ForCausalLM, here the first listed
        model_type = SUPPORTED.iter().find(|(_, v)| v == da).map(|(k, _)| (*k).to_string());
    }
    let ok = match &model_type {
        Some(mt) => match supported_arch(mt) {
            None => false,
            Some(a) => declared_arch.as_deref().is_none_or(|d| a == d || wrapper_arch(mt) == Some(d)),
        },
        None => false,
    };
    if !ok {
        return Err(Error::invalid(format!(
            "unsupported model: model_type={}, architectures={}; supported: {{{}}}",
            model_type.as_deref().unwrap_or("null"),
            archs.map_or("null".to_string(), |a| cfg::java_to_string(&Value::Array(a.clone()))),
            SUPPORTED.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(", ")
        )));
    }
    let model_type = model_type.unwrap();
    let arch = declared_arch.unwrap_or_else(|| supported_arch(&model_type).unwrap().to_string());
    let mt = model_type.as_str();
    let a = arch.as_str();
    Ok(match mt {
        "mamba" => Architecture::Mamba(mamba(c, a)?),
        "qwen3_next" => Architecture::Qwen3Next(qwen3next::parse(c, a)?),
        "granitemoehybrid" => Architecture::Hybrid(hybrid::granite(c, a)?),
        "nemotron_h" => Architecture::Hybrid(hybrid::nemotron(c, a)?),
        "jamba" => Architecture::Hybrid(hybrid::jamba(c, a)?),
        "llama" => Architecture::Decoder(llama(Draft::new(c, mt, a)?)?),
        "mistral" => Architecture::Decoder(mistral(Draft::new(c, mt, a)?)?),
        "qwen2" => Architecture::Decoder(qwen2(Draft::new(c, mt, a)?)?),
        "qwen3" | "qwen3_moe" => Architecture::Decoder(qwen3(Draft::new(c, mt, a)?)?),
        "glm" => Architecture::Decoder(glm(Draft::new(c, mt, a)?, false)?),
        "glm4" => Architecture::Decoder(glm(Draft::new(c, mt, a)?, true)?),
        "phi3" => Architecture::Decoder(phi3(Draft::new(c, mt, a)?)?),
        "gemma2" => Architecture::Decoder(gemma(Draft::new(c, mt, a)?, false)?),
        "gemma3_text" => Architecture::Decoder(gemma(Draft::new(c, mt, a)?, true)?),
        "gemma4" | "gemma4_text" | "gemma4_unified_text" => Architecture::Decoder(gemma4(Draft::new(c, mt, a)?)?),
        "deepseek_v2" => Architecture::Decoder(deepseek(Draft::new(c, mt, a)?, false)?),
        "deepseek_v3" => Architecture::Decoder(deepseek(Draft::new(c, mt, a)?, true)?),
        "gpt_oss" => Architecture::Decoder(gpt_oss(Draft::new(c, mt, a)?)?),
        "llama4_text" => Architecture::Decoder(llama4(Draft::new(c, mt, a)?)?),
        _ => unreachable!("SUPPORTED lists exactly the cases above: {mt}"),
    })
}

// ------------------------------------------------------------------ families

/// Llama 3.x: the reference decoder, every default of [`Draft`] is Llama's (rotate-half RoPE, llama3 scaling read
/// generically); `attention_bias` biases q, k, v and o_proj, as in transformers' LlamaAttention.
fn llama(mut d: Draft) -> Result<Decoder> {
    d.bias = Bias::ConfigQkvo;
    gguf_rope(&mut d);
    d.build()
}

/// Mistral: `sliding_window` applies to every layer.
fn mistral(mut d: Draft) -> Result<Decoder> {
    d.window = Window::All;
    gguf_rope(&mut d);
    d.build()
}

fn gguf_rope(d: &mut Draft) {
    if cfg::bool(Some(d.c), GGUF_INTERLEAVED_ROPE, false) {
        d.pairing = Pairing::Interleaved;
    }
}

/// Qwen2 / 2.5: q/k/v biases (the config omits the key); the window on layers >= `max_window_layers` only with
/// `use_sliding_window`.
fn qwen2(mut d: Draft) -> Result<Decoder> {
    d.bias = Bias::Always;
    d.window = Window::FromMaxWindowLayers;
    d.build()
}

/// Qwen3 dense and MoE: per-head q/k RMSNorm; the window rule of Qwen2; no biases unless `attention_bias` (then q, k, v
/// and o_proj); MoE from `num_experts`.
fn qwen3(mut d: Draft) -> Result<Decoder> {
    d.bias = Bias::ConfigQkvo;
    d.qk_norm = true;
    d.window = Window::FromMaxWindowLayers;
    d.build()
}

/// GLM (GLM-Edge, glm-4-9b-chat-hf) and GLM-4-0414: interleaved RoPE over `partial_rotary_factor` (0.5 by default) of
/// each head, `attention_bias` defaulting to true (q/k/v only), `rms_norm_eps` 1.5625e-7; `glm4` normalizes the
/// attention and MLP outputs before the residual add.
fn glm(mut d: Draft, glm4: bool) -> Result<Decoder> {
    d.bias = Bias::ConfigDefaultTrue;
    d.pairing = Pairing::Interleaved;
    d.partial_rotary_default = 0.5;
    d.norm_eps_default = 1.5625e-7;
    if glm4 {
        d.norms = Norms::SandwichGlm4;
    }
    d.build()
}

/// Phi-3 / 3.5 / 4-mini / phi-4: eps 1e-5, the window on every layer; longrope and the partial rotary are read generically.
fn phi3(mut d: Draft) -> Result<Decoder> {
    d.norm_eps_default = 1e-5;
    d.window = Window::All;
    d.build()
}

fn gemma_activation(c: &Value) -> Result<()> {
    // Gemma names the key hidden_activation (hidden_act is a stale duplicate in some configs)
    let cc = Some(c);
    let ga = cfg::str(cc, "hidden_activation", cfg::str(cc, "hidden_act", "gelu_pytorch_tanh"));
    if ga != "gelu_pytorch_tanh" && ga != "gelu_new" && ga != "gelu_tanh" {
        return Err(Error::invalid(format!("unsupported hidden_activation '{ga}': Gemma needs gelu_pytorch_tanh")));
    }
    Ok(())
}

/// `layer_types` of a Gemma-like family: `local[l]` per layer, with Java's exact messages.
fn sliding_layer_types(c: &Value, layers: usize, mut default: impl FnMut(usize) -> bool) -> Result<Vec<bool>> {
    let types = cfg::list(Some(c), "layer_types");
    if let Some(t) = types.filter(|t| t.len() < layers) {
        return Err(Error::invalid(format!("config.json: layer_types has {} entries for {layers} layers", t.len())));
    }
    let mut local = vec![false; layers];
    for (l, slot) in local.iter_mut().enumerate() {
        *slot = match types {
            Some(t) => {
                let s = t[l].as_str();
                if s != Some("sliding_attention") && s != Some("full_attention") {
                    return Err(Error::invalid(format!(
                        "config.json: unsupported layer_types[{l}] = {} (sliding_attention, full_attention)",
                        cfg::java_to_string(&t[l])
                    )));
                }
                s == Some("sliding_attention")
            }
            None => default(l),
        };
    }
    Ok(local)
}

/// `sqrt(dim)` rounded to the checkpoint dtype, as transformers' normalizer tensor is.
fn embed_scale_of(c: &Value, dim: usize) -> f32 {
    let cc = Some(c);
    let dtype = cfg::str(cc, "torch_dtype", cfg::str(cc, "dtype", "bfloat16"));
    let s = (dim as f64).sqrt() as f32;
    if dtype == "bfloat16" {
        f32::from_bits(round_bf16(s.to_bits()))
    } else if dtype == "float16" {
        f16_to_f32(f32_to_f16(s))
    } else {
        s
    }
}

/// Gemma 2 and Gemma 3 (text): GeLU-tanh MLP, norm gains `1 + w`, four norms per layer, embedding scaled by
/// `bf16(sqrt(dim))`, attention scale `query_pre_attn_scalar^-0.5`, optional logit soft-caps (Gemma 2: 50 / 30 by
/// default; Gemma 3: off), tied head by default, and per-layer local (sliding-window) / global attention; Gemma 3 adds
/// QK-norm, a 1e6 global base and a second table (base `rope_local_base_freq`, 1e4) for the local layers.
fn gemma(mut d: Draft, g3: bool) -> Result<Decoder> {
    let c = d.c;
    gemma_activation(c)?;
    d.gemma = true;
    d.bias = Bias::ConfigQkvo; // Gemma2/3Attention: q, k, v and o_proj all follow attention_bias
    d.act = Activation::GeluTanh;
    d.norms = Norms::SandwichGemma;
    d.norm_plus_one = true;
    d.tied_default = true; // Gemma configs omit the key; the class default is true
    d.qk_norm = g3;
    d.theta_default = if g3 { 1e6 } else { 1e4 }; // Gemma3TextConfig 1e6 (local layers 1e4), Gemma2Config 1e4
    d.window = Window::PerLayer;
    let pattern = cfg::int(Some(c), "sliding_window_pattern", 6);
    let layers = d.layers;
    d.local = Some(sliding_layer_types(c, layers, |l| if g3 { pattern > 0 && (l as i32 + 1) % pattern != 0 } else { l % 2 == 0 })?);
    d.embed_scale = embed_scale_of(c, d.dim);
    // Gemma2Config defaults the caps to 50 / 30; Gemma3TextConfig to None (off). An explicit null is off.
    d.attn_softcap = softcap(c, "attn_logit_softcapping", if g3 { 0.0 } else { 50.0 }) as f32;
    d.final_softcap = softcap(c, "final_logit_softcapping", if g3 { 0.0 } else { 30.0 }) as f32;
    d.query_scalar = cfg::dbl(Some(c), "query_pre_attn_scalar", 256.0);
    d.local_theta = if g3 { cfg::dbl(Some(c), "rope_local_base_freq", cfg::dbl(d.local_rope, "rope_theta", 1e4)) } else { 0.0 };
    d.build()
}

/// Gemma 4 (12B "unified" and the plain text models): as Gemma 3's sandwich decoder, but the norm gains are the stored
/// weights (no `1 + w`), attention is unscaled, every layer has a parameterless RMS norm on its values, and the 5:1 local
/// / full pattern changes the head shape: full layers use `global_head_dim` with `num_global_key_value_heads` and take
/// the value from the key projection (`attention_k_eq_v`), while local layers keep `head_dim` and `num_key_value_heads`.
/// The full layers rotate only `partial_rotary_factor` of their head with proportional RoPE.
fn gemma4(mut d: Draft) -> Result<Decoder> {
    let c = d.c;
    let cc = Some(c);
    gemma_activation(c)?;
    if cfg::num(cc, "num_kv_shared_layers", 0) > 0 {
        return Err(Error::invalid("Gemma 4 with num_kv_shared_layers > 0 is not supported"));
    }
    if cfg::num(cc, "hidden_size_per_layer_input", 0) > 0 {
        return Err(Error::invalid("Gemma 4 with per-layer input embeddings (hidden_size_per_layer_input > 0) is not supported"));
    }
    if cfg::bool(cc, "enable_moe_block", false) || cfg::num(cc, "num_experts", 0) > 0 {
        return Err(Error::invalid("Gemma 4's mixture-of-experts blocks are not supported (the 12B is dense)"));
    }
    if cfg::bool(cc, "use_double_wide_mlp", false) {
        return Err(Error::invalid("Gemma 4 with use_double_wide_mlp is not supported"));
    }
    d.gemma = true;
    d.bias = Bias::ConfigQkvo; // q, k and o_proj follow attention_bias; v_proj is absent on full layers
    d.act = Activation::GeluTanh;
    d.norms = Norms::SandwichGemma;
    d.tied_default = true;
    d.qk_norm = true;
    d.theta_default = 1e6;
    d.window = Window::PerLayer;
    let layers = d.layers;
    let mut local = sliding_layer_types(c, layers, |l| (l + 1) % 6 != 0)?;
    local[layers - 1] = false; // transformers forces the last layer to full attention
    let local_hd = cfg::int(cc, "head_dim", i64::from(d.head_dim));
    let full_hd = cfg::int(cc, "global_head_dim", i64::from(local_hd));
    let local_kv = cfg::int(cc, "num_key_value_heads", i64::from(d.kv_heads));
    let full_kv = cfg::int(cc, "num_global_key_value_heads", i64::from(local_kv));
    let k_eq_v = cfg::bool(cc, "attention_k_eq_v", false);
    let full_partial = cfg::dbl(d.global_rope, "partial_rotary_factor", 1.0);
    let local_partial = cfg::dbl(d.local_rope, "partial_rotary_factor", 1.0);
    let heads = d.heads as i32;
    if local_hd <= 0 || full_hd <= 0 || local_kv <= 0 || full_kv <= 0 || heads % local_kv != 0 || heads % full_kv != 0 {
        return Err(Error::invalid(format!(
            "invalid Gemma 4 head shapes: head_dim={local_hd} global_head_dim={full_hd} num_key_value_heads={local_kv} num_global_key_value_heads={full_kv}"
        )));
    }
    let full_pairs = (f64::from(full_hd) * full_partial / 2.0).floor() as i32;
    let local_pairs = (f64::from(local_hd) * local_partial / 2.0).floor() as i32;
    if full_pairs <= 0 || local_pairs <= 0 {
        return Err(Error::invalid(format!(
            "invalid Gemma 4 partial_rotary_factor: full={} local={}",
            javafmt::double_to_string(full_partial),
            javafmt::double_to_string(local_partial)
        )));
    }
    d.head_dim = local_hd;
    d.kv_heads = local_kv;
    let pick = |is_local: bool, l: i32, f: i32| if is_local { l } else { f };
    d.layer_head_dim = Some(local.iter().map(|&b| pick(b, local_hd, full_hd)).collect());
    d.layer_kv_heads = Some(local.iter().map(|&b| pick(b, local_kv, full_kv)).collect());
    d.layer_k_eq_v = Some(local.iter().map(|&b| k_eq_v && !b).collect());
    d.layer_v_norm = Some(vec![true; layers]);
    d.layer_rope_dim = Some(local.iter().map(|&b| pick(b, local_hd, full_hd)).collect());
    d.layer_active_pairs = Some(local.iter().map(|&b| pick(b, local_pairs, full_pairs)).collect());
    d.local = Some(local);
    d.per_layer_tables = true;
    d.local_theta = cfg::dbl(cc, "rope_local_base_freq", cfg::dbl(d.local_rope, "rope_theta", 1e4));
    d.query_scalar = 1.0; // Gemma4TextAttention: self.scaling = 1.0 (no pre-attention scaling)
    d.attn_softcap = 0.0;
    d.final_softcap = softcap(c, "final_logit_softcapping", 0.0) as f32;
    d.embed_scale = embed_scale_of(c, d.dim);
    d.build()
}

/// DeepSeek-V2 / V3: Multi-head Latent Attention, a dense prefix of `first_k_dense_replace` layers then routed + shared
/// experts every `moe_layer_freq` layers, the DeepSeek routing rule (V3: sigmoid scores, `noaux_tc` over 8 groups keeping
/// 4, `routed_scaling_factor` 2.5, `norm_topk_prob` on; V2: softmax, greedy), YaRN on the rotary slice.
fn deepseek(mut d: Draft, v3: bool) -> Result<Decoder> {
    let c = d.c;
    let cc = Some(c);
    let q_lora = cfg::int(cc, "q_lora_rank", 0);
    let kv_lora = cfg::int(cc, "kv_lora_rank", 0);
    let nope = cfg::int(cc, "qk_nope_head_dim", 0);
    let rope = cfg::int(cc, "qk_rope_head_dim", 0);
    let v_dim = cfg::int(cc, "v_head_dim", 0);
    if kv_lora <= 0 || nope <= 0 || rope <= 0 || rope % 2 != 0 || v_dim <= 0 || q_lora < 0 {
        return Err(Error::invalid(format!(
            "invalid DeepSeek MLA config: q_lora_rank={q_lora} kv_lora_rank={kv_lora} qk_nope_head_dim={nope} qk_rope_head_dim={rope} v_head_dim={v_dim}"
        )));
    }
    let scoring = cfg::str(cc, "scoring_func", if v3 { "sigmoid" } else { "softmax" });
    if scoring != "softmax" && scoring != "sigmoid" {
        return Err(Error::invalid(format!("unsupported scoring_func '{scoring}' (softmax, sigmoid)")));
    }
    let method = cfg::str(cc, "topk_method", if v3 { "noaux_tc" } else { "greedy" });
    let top_k = TopK::ALL
        .into_iter()
        .find(|t| t.key() == method)
        .ok_or_else(|| Error::invalid(format!("unsupported topk_method '{method}' (supported: greedy, group_limited_greedy, noaux_tc)")))?;
    let n_group = cfg::int(cc, "n_group", if v3 { 8 } else { 1 });
    let topk_group = cfg::int(cc, "topk_group", if v3 { 4 } else { 1 });
    let n_routed = cfg::int(cc, "n_routed_experts", 0);
    let per_tok = cfg::int(cc, "num_experts_per_tok", 0);
    if top_k != TopK::Greedy
        && (n_group <= 0
            || n_group > 64
            || n_routed % n_group != 0
            || topk_group <= 0
            || topk_group > n_group
            || per_tok > topk_group.wrapping_mul(n_routed / n_group))
    {
        return Err(Error::invalid(format!(
            "invalid group routing: n_group={n_group} topk_group={topk_group} n_routed_experts={n_routed} num_experts_per_tok={per_tok}"
        )));
    }
    let moe_freq = cfg::int(cc, "moe_layer_freq", 1);
    if moe_freq <= 0 {
        return Err(Error::invalid(format!("moe_layer_freq must be positive, got {moe_freq}")));
    }
    let n_shared = cfg::get(cc, "n_shared_experts").and_then(cfg::int_value).unwrap_or(0);

    let mut yarn: Option<Scaling> = None;
    let mut scale = 1.0 / f64::from(nope + rope).sqrt();
    if let Some(rs) = d.scaling_map {
        let rsm = Some(rs);
        let ty = cfg::str(rsm, "type", cfg::str(rsm, "rope_type", "default"));
        if ty == "yarn" {
            let factor = cfg::dbl(rsm, "factor", 1.0);
            let orig = cfg::int(rsm, "original_max_position_embeddings", 4096);
            if factor <= 0.0 || orig <= 0 {
                return Err(Error::invalid(format!("invalid yarn rope_scaling: {}", cfg::java_to_string(rs))));
            }
            let y = Scaling::yarn_deepseek(factor, orig, cfg::dbl(rsm, "beta_fast", 32.0), cfg::dbl(rsm, "beta_slow", 1.0), cfg::dbl(rsm, "mscale", 1.0), cfg::dbl(rsm, "mscale_all_dim", 0.0));
            if let Scaling::Yarn { mscale_all_dim, .. } = &y
                && *mscale_all_dim != 0.0
            {
                let m = crate::rope::yarn_mscale(factor, *mscale_all_dim);
                scale *= m * m;
            }
            yarn = Some(y);
        } else if ty != "default" {
            return Err(Error::invalid(format!("unsupported DeepSeek rope_scaling type '{ty}' (supported: yarn, none)")));
        }
    }
    let mla = Mla {
        heads: d.heads,
        q_lora_rank: q_lora as usize,
        kv_lora_rank: kv_lora as usize,
        nope: nope as usize,
        rope: rope as usize,
        v_dim: v_dim as usize,
        rope_table: 0,
        scale: scale as f32,
    };
    d.head_dim = (mla.nope + mla.rope) as i32; // per-head query/key width; MLA has no grouped KV heads
    d.kv_heads = d.heads as i32;
    d.mla = Some(mla);
    d.yarn = yarn;
    d.router = Router::DeepSeek(DeepSeek {
        sigmoid: scoring == "sigmoid",
        top_k,
        n_group,
        topk_group,
        routed_scale: cfg::dbl(cc, "routed_scaling_factor", if v3 { 2.5 } else { 1.0 }),
        scale_always: v3,
    });
    d.experts_key = "n_routed_experts";
    d.norm_top_k_default = v3; // DeepseekV3Config defaults to true
    d.n_shared = n_shared;
    d.first_k_dense = cfg::int(cc, "first_k_dense_replace", 0);
    let first = d.first_k_dense;
    d.moe_layer = Some(Box::new(move |l| l as i32 >= first && l as i32 % moe_freq == 0));
    d.build()
}

/// gpt-oss (transformers' `modeling_gpt_oss.py`): alternating sliding-window (`sliding_window`, 128) and full attention
/// layers (`layer_types`, else sliding on the even layers), a learned sink logit per head in every softmax, biases on q,
/// k, v and o_proj (`attention_bias` defaults to true), YaRN with `truncate` false, and in every layer a MoE of
/// `num_local_experts` experts of width `intermediate_size` with a biased router (top-k logits, then a softmax over the
/// selected ones) and the clamped SwiGLU of `swiglu_limit` / `swiglu_alpha`, with biases in the experts.
fn gpt_oss(mut d: Draft) -> Result<Decoder> {
    let c = d.c;
    let cc = Some(c);
    d.bias = Bias::ConfigQkvoDefaultTrue;
    d.theta_default = 150000.0;
    d.norm_eps_default = 1e-5;
    d.experts_key = "num_local_experts";
    d.moe_dim_override = cfg::int(cc, "intermediate_size", 0);
    d.sinks = true;
    d.window = Window::PerLayer;
    let layers = d.layers;
    d.local = Some(sliding_layer_types(c, layers, |l| l % 2 == 0)?);
    d.sliding_default = 128; // GptOssConfig's default
    let mut yarn = IndexMap::new();
    yarn.insert("rope_type".to_string(), Value::from("yarn"));
    yarn.insert("factor".to_string(), Value::Double(32.0));
    yarn.insert("beta_fast".to_string(), Value::Double(32.0));
    yarn.insert("beta_slow".to_string(), Value::Double(1.0));
    yarn.insert("truncate".to_string(), Value::Bool(false));
    yarn.insert("original_max_position_embeddings".to_string(), Value::Long(4096));
    d.scaling_default = Some(Value::Object(yarn));
    d.router = Router::TopLogits { sigmoid: false, bias: true };
    d.expert_spec = ExpertSpec {
        clamp_limit: cfg::float(cc, "swiglu_limit", 7.0),
        alpha: cfg::float(cc, "swiglu_alpha", 1.702),
        bias: true,
        weight_input: false,
        interleaved: true,
    };
    d.build()
}

/// Llama 4 text (Scout, Maverick; transformers' `modeling_llama4.py`): rotate-pairs RoPE (adjacent pairs, llama3-scaled)
/// on the layers `no_rope_layers` marks with 1, which also attend chunk-wise (`attention_chunk_size`, the `layer_types`
/// "chunked_attention"); the others (every 4th) are NoPE layers with global attention whose queries get the
/// position-dependent temperature of `attn_temperature_tuning`; the rotated layers L2-normalize q and k after the
/// rotation (`use_qk_norm`). Layers in `moe_layers` (else every `interleave_moe_layer_step`-th) route to
/// `num_local_experts` experts of width `intermediate_size` by the sigmoid of the top-k router logits applied to the
/// expert's input, plus one shared expert; the other layers are dense with `intermediate_size_mlp`.
fn llama4(mut d: Draft) -> Result<Decoder> {
    let c = d.c;
    let cc = Some(c);
    d.bias = Bias::ConfigQkvo;
    d.theta_default = 500000.0;
    d.norm_eps_default = 1e-5;
    d.pairing = Pairing::Interleaved;
    d.experts_key = "num_local_experts";
    d.moe_dim_override = cfg::int(cc, "intermediate_size", 0);
    d.hidden_dim = cfg::int(cc, "intermediate_size_mlp", 0);
    d.n_shared = 1;
    d.router = Router::TopLogits { sigmoid: true, bias: false };
    d.expert_spec = ExpertSpec { clamp_limit: 0.0, alpha: 0.0, bias: false, weight_input: true, interleaved: false };
    let layers = d.layers;
    let no_rope = cfg::list(cc, "no_rope_layers");
    let interval = cfg::int(cc, "no_rope_layer_interval", 4);
    if let Some(n) = no_rope.filter(|n| n.len() < layers) {
        return Err(Error::invalid(format!("config.json: no_rope_layers has {} entries for {layers} layers", n.len())));
    }
    let mut no_pe = vec![false; layers];
    for (l, slot) in no_pe.iter_mut().enumerate() {
        let rope = match no_rope {
            Some(n) => cfg::int_value(&n[l]).ok_or_else(|| Error::invalid("config.json: no_rope_layers must hold numbers"))? != 0,
            None => (l as i32 + 1) % 1.max(interval) != 0,
        };
        *slot = !rope;
    }
    let chunk = if matches!(cfg::get(cc, "attention_chunk_size"), Some(Value::Null)) { 0 } else { cfg::num(cc, "attention_chunk_size", 8192) };
    let types = cfg::list(cc, "layer_types");
    let mut chunked = vec![false; layers];
    for l in 0..layers {
        chunked[l] = match types {
            Some(t) if l < t.len() => {
                let s = t[l].as_str();
                if s != Some("chunked_attention") && s != Some("full_attention") {
                    return Err(Error::invalid(format!(
                        "config.json: unsupported layer_types[{l}] = {} (chunked_attention, full_attention)",
                        cfg::java_to_string(&t[l])
                    )));
                }
                s == Some("chunked_attention")
            }
            _ => !no_pe[l],
        };
    }
    d.chunk_size = chunk.clamp(0, i64::from(i32::MAX)) as i32;
    d.l2_norm = cfg::bool(cc, "use_qk_norm", true);
    if cfg::bool(cc, "attn_temperature_tuning", true) {
        d.temp_floor = cfg::int(cc, "floor_scale", 8192);
        d.temp_scale = cfg::float(cc, "attn_scale", 0.1);
    }
    let step = cfg::int(cc, "interleave_moe_layer_step", 1);
    let mut moe_set: Vec<i32> = Vec::new();
    if let Some(ml) = cfg::list(cc, "moe_layers") {
        for o in ml {
            moe_set.push(cfg::int_value(o).ok_or_else(|| Error::invalid("config.json: moe_layers must hold numbers"))?);
        }
    } else {
        let s = 1.max(step);
        let mut l = s - 1;
        while (l as usize) < layers {
            moe_set.push(l);
            l += s;
        }
    }
    d.chunked = Some(chunked);
    d.no_pe = Some(no_pe);
    d.moe_layer = Some(Box::new(move |l| moe_set.contains(&(l as i32))));
    d.build()
}

/// Mamba (v1) sizes: `state_size`, `conv_kernel`, `time_step_rank` (resolved from "auto" = ceil(d_model/16)), `d_inner`
/// (`intermediate_size` or `expand * hidden_size`) and the two optional biases. The LM head is tied to the embeddings
/// unless the config says otherwise (the released checkpoints have no lm_head).
fn mamba(c: &Value, arch: &str) -> Result<MambaArch> {
    let cc = Some(c);
    let dim = cfg::require_positive(cc, "hidden_size")?;
    let layers = cfg::require_positive(cc, "num_hidden_layers")?;
    let vocab = cfg::require_positive(cc, "vocab_size")?;
    let d_state = cfg::int(cc, "state_size", 16);
    let d_conv = cfg::int(cc, "conv_kernel", 4);
    let expand = cfg::int(cc, "expand", 2);
    let d_inner = cfg::int(cc, "intermediate_size", i64::from(expand) * dim as i64) as i64 as i32;
    let dt_rank = cfg::get(cc, "time_step_rank").and_then(cfg::int_value).unwrap_or((dim as i32 + 15) / 16); // "auto"
    if !(1..=64).contains(&d_state) || !(1..=8).contains(&d_conv) || d_inner <= 0 || dt_rank <= 0 {
        return Err(Error::invalid(format!(
            "invalid mamba config: state_size={d_state} (1..64), conv_kernel={d_conv} (1..8), d_inner={d_inner}, time_step_rank={dt_rank}"
        )));
    }
    let act = cfg::str(cc, "hidden_act", "silu");
    if act != "silu" {
        return Err(Error::invalid(format!("unsupported hidden_act '{act}': only silu is implemented")));
    }
    if cfg::bool(cc, "use_bias", false) {
        return Err(Error::invalid("mamba models with in_proj/out_proj biases (use_bias=true) are not supported; no released checkpoint uses them"));
    }
    let description = format!("{arch} dim={dim} dInner={d_inner} layers={layers} dState={d_state} dConv={d_conv} dtRank={dt_rank} vocab={vocab}");
    let core = Core {
        architecture: arch.to_string(),
        model_type: "mamba".to_string(),
        dim,
        layers,
        vocab_size: vocab,
        norm_eps: cfg::float(cc, "layer_norm_epsilon", 1e-5),
        tied_embeddings: cfg::bool(cc, "tie_word_embeddings", true),
        bos_token_id: -1,
        eos_token_ids: cfg::int_list(cc, "eos_token_id")?,
        max_positions: cfg::int(cc, "max_position_embeddings", 1 << 20),
        embed_scale: 1.0,
        final_softcap: 0.0,
        norm_plus_one: false,
        description,
    };
    Ok(MambaArch {
        core,
        d_state: d_state as usize,
        d_conv: d_conv as usize,
        dt_rank: dt_rank as usize,
        d_inner: d_inner as usize,
        conv_bias: cfg::bool(cc, "use_conv_bias", true),
    })
}

// ------------------------------------------------------------------ the shared decoder parser

/// Which layers get `sliding_window`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Window {
    None,
    All,
    /// Layers `>= max_window_layers`, only when `use_sliding_window` (Qwen2 / Qwen3).
    FromMaxWindowLayers,
    /// The layers flagged in `Draft::local` (Gemma).
    PerLayer,
}

/// How `attention_bias` is read.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Bias {
    /// Rejected when true: the family's transformers class does not read it, or it would bias projections this engine
    /// does not model.
    Reject,
    /// q/k/v biases always present, whatever the config says (Qwen2); no o_proj bias.
    Always,
    /// q/k/v biases from the config value, true when absent (GLM); no o_proj bias.
    ConfigDefaultTrue,
    /// The config value, false when absent, biases q, k, v and o_proj (Llama, Qwen3, Gemma).
    ConfigQkvo,
    /// As `ConfigQkvo` but true when absent (gpt-oss).
    ConfigQkvoDefaultTrue,
}

/// The decoder keys every family reads and the switches a family sets before [`Draft::build`] reads the rest with the
/// family's defaults, validates, and resolves the layer specs and the canonical description. The field defaults are
/// Llama's. Ints that Java reads with `(int)` stay `i32` so that a negative value in a config behaves as in Java.
struct Draft<'a> {
    c: &'a Value,
    model_type: &'a str,
    architecture: &'a str,
    /// transformers >= 5 nests the rope keys in rope_parameters (keyed by layer type for Gemma 3).
    global_rope: Option<&'a Value>,
    local_rope: Option<&'a Value>,
    /// The scaling map (`rope_scaling`, or the rope_parameters entry when it names a type), `None` for plain RoPE.
    scaling_map: Option<&'a Value>,
    dim: usize,
    layers: usize,
    vocab: usize,
    hidden_dim: i32,
    heads: usize,
    kv_heads: i32,
    head_dim: i32,

    bias: Bias,
    qk_norm: bool,
    norms: Norms,
    act: Activation,
    pairing: Pairing,
    partial_rotary_default: f64,
    theta_default: f64,
    norm_eps_default: f64,
    window: Window,
    local: Option<Vec<bool>>,
    tied_default: bool,
    norm_plus_one: bool,
    gemma: bool,
    layer_head_dim: Option<Vec<i32>>,
    layer_kv_heads: Option<Vec<i32>>,
    layer_k_eq_v: Option<Vec<bool>>,
    layer_v_norm: Option<Vec<bool>>,
    layer_rope_dim: Option<Vec<i32>>,
    layer_active_pairs: Option<Vec<i32>>,
    per_layer_tables: bool,
    embed_scale: f32,
    attn_softcap: f32,
    final_softcap: f32,
    /// Attention scale `query_scalar^-0.5` instead of `head_dim^-0.5` (Gemma), NaN = head_dim.
    query_scalar: f64,
    /// Base of a second rotary table for the `local` layers (Gemma 3), 0 = one table.
    local_theta: f64,
    experts_key: &'static str,
    norm_top_k_default: bool,
    router: Router,
    /// Which layers route to experts, given that the model has experts; `None` = the Qwen rule.
    moe_layer: Option<Box<dyn Fn(usize) -> bool + 'a>>,
    n_shared: i32,
    first_k_dense: i32,
    mla: Option<Mla>,
    yarn: Option<Scaling>,
    sinks: bool,
    expert_spec: ExpertSpec,
    moe_dim_override: i32,
    sliding_default: i64,
    scaling_default: Option<Value>,
    chunk_size: i32,
    chunked: Option<Vec<bool>>,
    no_pe: Option<Vec<bool>>,
    l2_norm: bool,
    temp_floor: i32,
    temp_scale: f32,
}

impl<'a> Draft<'a> {
    fn new(c: &'a Value, model_type: &'a str, architecture: &'a str) -> Result<Draft<'a>> {
        let cc = Some(c);
        let dim = cfg::require_positive(cc, "hidden_size")?;
        let layers = cfg::require_positive(cc, "num_hidden_layers")?;
        let vocab = cfg::require_positive(cc, "vocab_size")?;
        let heads = cfg::require_positive(cc, "num_attention_heads")?;
        let kv_heads = cfg::int(cc, "num_key_value_heads", heads as i64);
        let head_dim = cfg::int(cc, "head_dim", (dim / heads) as i64);
        let hidden_dim = cfg::int(cc, "intermediate_size", 0);
        // transformers >= 5 nests rope_theta / partial_rotary_factor and the scaling keys in rope_parameters (keyed by
        // layer type for Gemma 3); configs written by transformers 4 use the top-level keys and rope_scaling. The legacy
        // keys win when both are present.
        let rope_params = cfg::map(cc, "rope_parameters");
        let full_rope = cfg::map(rope_params, "full_attention");
        let global_rope = full_rope.or(rope_params);
        let local_rope = cfg::map(rope_params, "sliding_attention");
        let mut scaling_map = cfg::map(cc, "rope_scaling");
        if scaling_map.is_none() && global_rope.is_some_and(|g| g.get("rope_type").is_some() || g.get("type").is_some()) {
            scaling_map = global_rope;
        }
        Ok(Draft {
            c,
            model_type,
            architecture,
            global_rope,
            local_rope,
            scaling_map,
            dim,
            layers,
            vocab,
            hidden_dim,
            heads,
            kv_heads,
            head_dim,
            bias: Bias::Reject,
            qk_norm: false,
            norms: Norms::Pre,
            act: Activation::Silu,
            pairing: Pairing::Half,
            partial_rotary_default: 1.0,
            theta_default: 1e4,
            norm_eps_default: 1e-6,
            window: Window::None,
            local: None,
            tied_default: false,
            norm_plus_one: false,
            gemma: false,
            layer_head_dim: None,
            layer_kv_heads: None,
            layer_k_eq_v: None,
            layer_v_norm: None,
            layer_rope_dim: None,
            layer_active_pairs: None,
            per_layer_tables: false,
            embed_scale: 1.0,
            attn_softcap: 0.0,
            final_softcap: 0.0,
            query_scalar: f64::NAN,
            local_theta: 0.0,
            experts_key: "num_experts",
            norm_top_k_default: false,
            router: Router::Softmax,
            moe_layer: None,
            n_shared: 0,
            first_k_dense: 0,
            mla: None,
            yarn: None,
            sinks: false,
            expert_spec: ExpertSpec::PLAIN,
            moe_dim_override: 0,
            sliding_default: 0,
            scaling_default: None,
            chunk_size: 0,
            chunked: None,
            no_pe: None,
            l2_norm: false,
            temp_floor: 0,
            temp_scale: 0.0,
        })
    }

    fn build(self) -> Result<Decoder> {
        let c = self.c;
        let cc = Some(c);
        let layers = self.layers;
        if self.kv_heads <= 0 || !self.heads.is_multiple_of(self.kv_heads as usize) {
            return Err(Error::invalid(format!(
                "num_key_value_heads={} must be positive and divide num_attention_heads={}",
                self.kv_heads, self.heads
            )));
        }
        if self.head_dim <= 0 {
            return Err(Error::invalid(format!("head_dim must be positive, got {}", self.head_dim)));
        }
        if self.act == Activation::Silu {
            let a = cfg::str(cc, "hidden_act", "silu");
            if a != "silu" {
                return Err(Error::invalid(format!("unsupported hidden_act '{a}': only silu (SwiGLU) is implemented")));
            }
        }
        if cfg::bool(cc, "mlp_bias", false) {
            return Err(Error::invalid("models with an MLP bias (mlp_bias=true) are not supported"));
        }
        let attn_bias = match self.bias {
            Bias::Always => true,
            Bias::ConfigDefaultTrue | Bias::ConfigQkvoDefaultTrue => cfg::bool(cc, "attention_bias", true),
            Bias::ConfigQkvo => cfg::bool(cc, "attention_bias", false),
            Bias::Reject => {
                if cfg::bool(cc, "attention_bias", false) {
                    return Err(Error::invalid(format!(
                        "attention_bias=true is not supported for {} (supported: llama, qwen2, qwen3, glm, gemma)",
                        self.model_type
                    )));
                }
                false
            }
        };
        let out_bias = attn_bias && matches!(self.bias, Bias::ConfigQkvo | Bias::ConfigQkvoDefaultTrue);
        let head_dim = self.head_dim;
        let partial_rotary = cfg::dbl(cc, "partial_rotary_factor", cfg::dbl(self.global_rope, "partial_rotary_factor", self.partial_rotary_default));
        if partial_rotary <= 0.0 || partial_rotary > 1.0 || ((f64::from(head_dim) * partial_rotary) as i32) < 2 {
            return Err(Error::invalid(format!("invalid partial_rotary_factor {}", javafmt::double_to_string(partial_rotary))));
        }
        let rotary_dim = ((f64::from(head_dim) * partial_rotary) as i32 & !1) as usize;
        let rope_theta = cfg::dbl(cc, "rope_theta", cfg::dbl(self.global_rope, "rope_theta", self.theta_default));
        let mut sw: i32 = 0;
        let mut window_from: i32 = 0;
        let sw_raw = cfg::num(cc, "sliding_window", self.sliding_default);
        if sw_raw > 0 {
            match self.window {
                Window::None => {}
                Window::All | Window::PerLayer => sw = sw_raw.min(i64::from(i32::MAX)) as i32,
                Window::FromMaxWindowLayers => {
                    if cfg::bool(cc, "use_sliding_window", false) {
                        sw = sw_raw.min(i64::from(i32::MAX)) as i32;
                        window_from = cfg::int(cc, "max_window_layers", layers as i64);
                    }
                }
            }
        }
        let scaling_map = self.scaling_map.or(self.scaling_default.as_ref());
        let scaling = if self.per_layer_tables || self.mla.is_some() { Scaling::None } else { parse_rope_scaling(scaling_map, c, rotary_dim)? };
        let eos = cfg::int_list(cc, "eos_token_id")?;
        let mlp_only = cfg::int_list(cc, "mlp_only_layers")?;
        let norm_eps = cfg::dbl(cc, "rms_norm_eps", self.norm_eps_default);
        let num_experts = cfg::int(cc, self.experts_key, 0);
        let top_k = cfg::int(cc, "num_experts_per_tok", 0);
        let moe_dim = if self.moe_dim_override > 0 { self.moe_dim_override } else { cfg::int(cc, "moe_intermediate_size", 0) };
        if num_experts > 0 && (top_k <= 0 || top_k > num_experts || moe_dim <= 0) {
            return Err(Error::invalid(format!(
                "invalid MoE config: num_experts={num_experts} num_experts_per_tok={top_k} moe_intermediate_size={moe_dim}"
            )));
        }
        let norm_top_k = cfg::bool(cc, "norm_topk_prob", self.norm_top_k_default);
        let sparse_step = cfg::int(cc, "decoder_sparse_step", 1);
        // same rule as transformers' Qwen3MoeDecoderLayer unless the family set its own
        let rule = |l: usize| match &self.moe_layer {
            Some(f) => f(l),
            None => !mlp_only.contains(&(l as i32)) && (l as i32 + 1) % 1.max(sparse_step) == 0,
        };
        let is_moe: Vec<bool> = (0..layers).map(|l| num_experts > 0 && rule(l)).collect();
        if is_moe.iter().any(|&m| !m) && self.hidden_dim <= 0 {
            return Err(Error::invalid("intermediate_size must be positive for a model with dense MLP layers"));
        }

        let any_local = self.local_theta > 0.0 && self.local.as_ref().is_some_and(|l| l.iter().any(|&b| b));
        let mut tables: Vec<RopeTable> = Vec::with_capacity(3);
        if self.per_layer_tables {
            // Gemma 4: the full-attention table pairs across the whole (wide) head and zeroes all but the proportional
            // part; the local table is a plain one over the narrow head.
            let local = self.local.as_ref().expect("gemma4 sets local");
            let full = local.iter().position(|&b| !b).unwrap_or(0);
            let loc = local.iter().position(|&b| b).unwrap_or(0);
            let rope_dim = self.layer_rope_dim.as_ref().unwrap();
            let pairs = self.layer_active_pairs.as_ref().unwrap();
            tables.push(RopeTable::new(rope_dim[full] as usize, rope_theta, scaling.clone(), self.pairing, Vec::new(), false, pairs[full] as usize)?);
            if any_local {
                tables.push(RopeTable::new(rope_dim[loc] as usize, self.local_theta, Scaling::None, self.pairing, Vec::new(), false, pairs[loc] as usize)?);
            }
        } else {
            tables.push(if let Some(m) = &self.mla {
                RopeTable::simple(m.rope, rope_theta, self.yarn.clone().unwrap_or(Scaling::None), Pairing::Interleaved)?
            } else {
                RopeTable::with_mrope(
                    rotary_dim,
                    rope_theta,
                    scaling.clone(),
                    self.pairing,
                    mrope_sections(scaling_map)?,
                    scaling_map.is_some() && cfg::bool(scaling_map, "mrope_interleaved", false),
                )?
            });
            if any_local {
                tables.push(RopeTable::simple(rotary_dim, self.local_theta, Scaling::None, self.pairing)?);
            }
        }
        let mut no_pe_table = usize::MAX;
        if let Some(no_pe) = &self.no_pe {
            for &np in no_pe {
                if np && no_pe_table == usize::MAX {
                    no_pe_table = tables.len(); // an identity table: the NoPE layers go through the same rotary kernels
                    tables.push(RopeTable::simple(rotary_dim, rope_theta, Scaling::Identity, self.pairing)?);
                }
            }
        }
        let query_scalar = if self.query_scalar.is_nan() { f64::from(head_dim) } else { self.query_scalar };
        let scale = (1.0 / query_scalar.sqrt()) as f32;
        let shared = if self.n_shared > 0 {
            Some(Dense { hidden: self.n_shared.wrapping_mul(moe_dim) as usize, act: Activation::Silu })
        } else {
            None
        };
        let mut specs = Vec::with_capacity(layers);
        for l in 0..layers {
            let windowed = sw > 0 && (if self.window == Window::PerLayer { self.local.as_ref().unwrap()[l] } else { l as i32 >= window_from });
            let nope = self.no_pe.as_ref().is_some_and(|n| n[l]);
            let l_head_dim = self.layer_head_dim.as_ref().map_or(head_dim, |v| v[l]);
            let l_kv_heads = self.layer_kv_heads.as_ref().map_or(self.kv_heads, |v| v[l]);
            let attn = if let Some(m) = &self.mla {
                Attention::Mla(m.clone())
            } else {
                let table = if nope { no_pe_table } else if any_local && self.local.as_ref().unwrap()[l] { 1 } else { 0 };
                Attention::Gqa(Gqa {
                    heads: self.heads,
                    kv_heads: l_kv_heads as usize,
                    head_dim: l_head_dim as usize,
                    window: if windowed { sw } else { 0 },
                    rope_table: table,
                    qk_norm: self.qk_norm,
                    bias: attn_bias,
                    out_bias,
                    scale,
                    softcap: self.attn_softcap,
                    sinks: self.sinks,
                    chunk: if self.chunked.as_ref().is_some_and(|ch| ch[l]) { self.chunk_size } else { 0 },
                    l2_norm: self.l2_norm && !nope,
                    temp_floor: if nope { self.temp_floor } else { 0 },
                    temp_scale: if nope { self.temp_scale } else { 0.0 },
                    k_eq_v: self.layer_k_eq_v.as_ref().is_some_and(|v| v[l]),
                    v_norm: self.layer_v_norm.as_ref().is_some_and(|v| v[l]),
                })
            };
            let mlp = if is_moe[l] {
                Mlp::Moe(Moe {
                    experts: num_experts as usize,
                    top_k: top_k as usize,
                    moe_dim: moe_dim as usize,
                    norm_top_k,
                    router: self.router.clone(),
                    shared,
                    spec: self.expert_spec,
                })
            } else {
                Mlp::Dense(Dense { hidden: self.hidden_dim as usize, act: self.act })
            };
            specs.push(LayerSpec { attn, mlp, norms: self.norms });
        }

        // The canonical description. Features absent from the original Qwen3-only engine are appended only when set, so
        // the description (also stored in the quantized cache) of an existing model never changes.
        let moe_s = if num_experts > 0 { format!(" experts={top_k}/{num_experts} moeDim={moe_dim}") } else { String::new() };
        let mut mla_s = String::new();
        if let (Some(m), Router::DeepSeek(DeepSeek { top_k: tk, .. })) = (&self.mla, &self.router) {
            mla_s = format!(
                " mla(q={} kv={} nope={} rope={} v={}) shared={} dense={} {}",
                m.q_lora_rank,
                m.kv_lora_rank,
                m.nope,
                m.rope,
                m.v_dim,
                self.n_shared,
                self.first_k_dense,
                tk.key()
            );
            if let Some(y) = &self.yarn {
                mla_s.push_str(&format!(" yarnx{}", javafmt::double_to_string(y.factor())));
            }
        }
        let local_s = |v: &Option<Vec<bool>>| layer_string(v.as_deref().unwrap_or(&[]));
        let first_full = self.local.as_ref().and_then(|l| l.iter().position(|&b| !b)).unwrap_or(0);
        let mut extra = mla_s;
        if attn_bias {
            extra.push_str(" bias");
        }
        if out_bias {
            extra.push_str(" obias");
        }
        if sw > 0 {
            extra.push_str(&format!(" window={sw}{}", if window_from > 0 { format!("@{window_from}") } else { String::new() }));
        }
        if !matches!(scaling, Scaling::None) {
            extra.push_str(&format!(" rope={}x{}", scaling.key(), javafmt::double_to_string(scaling.factor())));
        }
        if self.pairing == Pairing::Interleaved {
            extra.push_str(&format!(" rope=interleaved/{rotary_dim}"));
        }
        if self.pairing != Pairing::Interleaved && !self.per_layer_tables && rotary_dim as i32 != head_dim {
            extra.push_str(&format!(" rotary={rotary_dim}"));
        }
        if self.norms.post() {
            extra.push_str(" postnorms");
        }
        if self.gemma {
            extra.push_str(&format!(
                " gemma(softcap={}/{} qscalar={} localRope={} layers={})",
                javafmt::float_to_string(self.attn_softcap),
                javafmt::float_to_string(self.final_softcap),
                javafmt::double_to_string(self.query_scalar),
                javafmt::double_to_string(self.local_theta),
                local_s(&self.local)
            ));
        }
        if self.per_layer_tables {
            extra.push_str(&format!(
                " gemma4(fullDim={} fullKv={} proportional={})",
                self.layer_head_dim.as_ref().unwrap()[first_full],
                self.layer_kv_heads.as_ref().unwrap()[first_full],
                self.layer_active_pairs.as_ref().unwrap()[first_full]
            ));
        }
        if self.sinks {
            extra.push_str(&format!(" sinks layers={}", local_s(&self.local)));
        }
        if self.expert_spec.special() {
            extra.push_str(&format!(
                " experts({}{}{})",
                if self.expert_spec.clamped() {
                    format!("clamp{}/{} ", javafmt::float_to_string(self.expert_spec.clamp_limit), javafmt::float_to_string(self.expert_spec.alpha))
                } else {
                    String::new()
                },
                if self.expert_spec.bias { "bias " } else { "" },
                if self.expert_spec.weight_input { "inputweight" } else { "" }
            ));
        }
        if let Router::TopLogits { sigmoid, bias } = &self.router {
            extra.push_str(&format!(" router=toplogits{}{}", if *sigmoid { "/sigmoid" } else { "/softmax" }, if *bias { "/bias" } else { "" }));
        }
        if let Some(ch) = &self.chunked {
            extra.push_str(&format!(
                " chunk={} layers={} nope={}{}{}",
                self.chunk_size,
                layer_string(ch),
                layer_string(self.no_pe.as_deref().unwrap_or(&[])),
                if self.l2_norm { " l2" } else { "" },
                if self.temp_floor > 0 { format!(" temp={}/{}", self.temp_floor, javafmt::float_to_string(self.temp_scale)) } else { String::new() }
            ));
        }
        if matches!(scaling, Scaling::Yarn { truncate: false, .. }) {
            extra.push_str(" yarn-notrunc");
        }
        let description = format!(
            "{} dim={} ffn={} layers={} heads={}/{} headDim={} vocab={} theta={}{}{}",
            self.architecture,
            self.dim,
            self.hidden_dim,
            layers,
            self.heads,
            self.kv_heads,
            head_dim,
            self.vocab,
            jfmt::f0(rope_theta),
            moe_s,
            extra
        );
        let core = Core {
            architecture: self.architecture.to_string(),
            model_type: self.model_type.to_string(),
            dim: self.dim,
            layers,
            vocab_size: self.vocab,
            norm_eps: norm_eps as f32,
            tied_embeddings: cfg::bool(cc, "tie_word_embeddings", self.tied_default),
            bos_token_id: cfg::int(cc, "bos_token_id", -1),
            eos_token_ids: eos,
            max_positions: cfg::int(cc, "max_position_embeddings", 4096),
            embed_scale: self.embed_scale,
            final_softcap: self.final_softcap,
            norm_plus_one: self.norm_plus_one,
            description,
        };
        Decoder::new(core, specs, tables)
    }
}

fn layer_string(flags: &[bool]) -> String {
    flags.iter().map(|&b| if b { 'L' } else { 'G' }).collect()
}

// ------------------------------------------------------------------ helpers

/// `mrope_section` of a Qwen-VL rope_scaling (three numbers; a trailing unused 4th section is dropped), else empty.
pub fn mrope_sections(rs: Option<&Value>) -> Result<Vec<i32>> {
    let Some(Value::Array(l)) = cfg::get(rs, "mrope_section") else { return Ok(Vec::new()) };
    if l.len() < 3 {
        return Ok(Vec::new());
    }
    let shown = || cfg::java_to_string(&Value::Array(l.clone()));
    let mut out = Vec::with_capacity(3);
    for o in &l[..3] {
        out.push(cfg::int_value(o).ok_or_else(|| Error::invalid(format!("invalid mrope_section {}", shown())))?);
    }
    for o in &l[3..] {
        if cfg::int_value(o).is_none_or(|n| n != 0) {
            return Err(Error::invalid(format!("mrope_section with a non-zero 4th section is not supported: {}", shown())));
        }
    }
    Ok(out)
}

/// `rs` is the scaling map (`rope_scaling`, or the `rope_parameters` entry), `None` for plain RoPE; `c` the config, for
/// the position limits longrope derives its factor from.
pub fn parse_rope_scaling(rs: Option<&Value>, c: &Value, rotary_dim: usize) -> Result<Scaling> {
    let Some(rsv) = rs else { return Ok(Scaling::None) };
    let r = Some(rsv);
    let cc = Some(c);
    let ty = cfg::str(r, "rope_type", cfg::str(r, "type", "default"));
    let factor = cfg::dbl(r, "factor", 1.0);
    let bad = |what: &str| Error::invalid(format!("invalid {what} rope_scaling: {}", cfg::java_to_string(rsv)));
    match ty {
        // Qwen-VL's multimodal RoPE is plain RoPE for text (the sections: mrope_sections)
        "default" | "mrope" => Ok(Scaling::None),
        "llama3" => {
            let low = cfg::dbl(r, "low_freq_factor", 1.0);
            let high = cfg::dbl(r, "high_freq_factor", 4.0);
            let orig = cfg::int(r, "original_max_position_embeddings", 8192);
            if factor <= 0.0 || low <= 0.0 || high < low || orig <= 0 {
                return Err(bad("llama3"));
            }
            Ok(Scaling::Llama3 { factor, low_freq_factor: low, high_freq_factor: high, original_max_positions: orig })
        }
        "longrope" | "su" => {
            let max_pos = cfg::int(cc, "max_position_embeddings", 4096);
            let orig = cfg::int(r, "original_max_position_embeddings", cfg::num(cc, "original_max_position_embeddings", i64::from(max_pos)));
            let short_f = factors(r, "short_factor", rotary_dim / 2)?;
            let long_f = factors(r, "long_factor", rotary_dim / 2)?;
            // Precedence as in transformers' _compute_longrope_parameters: an explicit rope_scaling.factor wins; without
            // one the factor is max_position_embeddings / original_max_position_embeddings, the latter taken from
            // rope_scaling first and the top level second (Phi-3 puts it there). The factor only feeds the
            // attention_factor default, not the frequencies.
            let f = if rsv.get("factor").is_some() { factor } else { f64::from(max_pos) / f64::from(orig) };
            if orig <= 1 || f <= 0.0 {
                return Err(bad("longrope"));
            }
            Ok(Scaling::LongRope { factor: f, original_max_positions: orig, short_factor: short_f, long_factor: long_f, attention_factor: cfg::dbl(r, "attention_factor", 0.0) })
        }
        "linear" => {
            if factor <= 0.0 {
                return Err(bad("linear"));
            }
            Ok(Scaling::Linear { factor })
        }
        "yarn" => yarn(rsv, c),
        _ => Err(Error::invalid(format!("unsupported rope_scaling type '{ty}' (supported: default, linear, llama3, longrope, yarn)"))),
    }
}

/// A `yarn` scaling map (Qwen2 / Qwen3 long context and the like): as transformers' `_compute_yarn_parameters`, with
/// `beta_fast` 32 and `beta_slow` 1 by default, the pretrained length from `original_max_position_embeddings` (else
/// `max_position_embeddings`) and the amplitude `attention_factor`, else `mscale / mscale_all_dim` when both are set,
/// else `0.1 ln(factor) + 1`. One deliberate difference: transformers replaces `factor` by
/// `max_position_embeddings / original_max_position_embeddings` when the latter is given; here the `factor` of the map is
/// used, as llama.cpp and vLLM do (and as a GGUF stores it).
fn yarn(rsv: &Value, c: &Value) -> Result<Scaling> {
    let r = Some(rsv);
    let factor = cfg::dbl(r, "factor", 1.0);
    let orig = cfg::int(r, "original_max_position_embeddings", cfg::num(Some(c), "max_position_embeddings", 0));
    let beta_fast = cfg::dbl(r, "beta_fast", 32.0);
    let beta_slow = cfg::dbl(r, "beta_slow", 1.0);
    let attention = cfg::dbl(r, "attention_factor", 0.0);
    // `!(x > y)` forms: NaN is rejected too
    if factor.is_nan() || factor <= 0.0 || orig <= 0 || beta_fast.is_nan() || beta_slow.is_nan() || beta_fast <= beta_slow || beta_slow <= 0.0 || attention < 0.0 {
        return Err(Error::invalid(format!("invalid yarn rope_scaling: {}", cfg::java_to_string(rsv))));
    }
    let truncate = cfg::bool(r, "truncate", true);
    let mscale = cfg::dbl(r, "mscale", 0.0);
    let mscale_all_dim = cfg::dbl(r, "mscale_all_dim", 0.0);
    let both = mscale != 0.0 && mscale_all_dim != 0.0;
    Ok(Scaling::Yarn {
        factor,
        original_max_positions: orig,
        beta_fast,
        beta_slow,
        mscale: if both { mscale } else { 1.0 },
        mscale_all_dim: if both { mscale_all_dim } else { 0.0 },
        attention_factor: attention,
        truncate,
    })
}

fn factors(rs: Option<&Value>, key: &str, n: usize) -> Result<Vec<f64>> {
    let l = cfg::list(rs, key);
    match l {
        Some(l) if l.len() == n => {
            let mut out = Vec::with_capacity(n);
            for (i, v) in l.iter().enumerate() {
                let x = v.as_f64().ok_or_else(|| Error::invalid(format!("rope_scaling.{key}[{i}] must be a number")))?;
                if x.is_nan() || x <= 0.0 {
                    return Err(Error::invalid(format!("rope_scaling.{key}[{i}] must be positive")));
                }
                out.push(x);
            }
            Ok(out)
        }
        _ => Err(Error::invalid(format!(
            "rope_scaling.{key} must have {n} entries (rotary_dim/2), got {}",
            l.map_or("nothing".to_string(), |l| l.len().to_string())
        ))),
    }
}

/// A soft-capping value: `def` when the key is absent, 0 (off) when it is null, else the number.
fn softcap(c: &Value, key: &str, def: f64) -> f64 {
    if c.get(key).is_some() { cfg::dbl(Some(c), key, 0.0) } else { def }
}

/// Round-to-nearest-even of a float's bits to the upper 16 bits (bfloat16).
pub fn round_bf16(bits: u32) -> u32 {
    let lsb = (bits >> 16) & 1;
    bits.wrapping_add(0x7FFF).wrapping_add(lsb) & 0xFFFF_0000
}
