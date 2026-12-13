//! Port of `model/Architecture.java`: what a checkpoint computes, resolved once from its Hugging Face `config.json`.
//!
//! The Java sealed interface becomes the enum [`Architecture`]: [`Decoder`] is every attention model, [`MambaArch`]
//! the Mamba state-space model, [`Qwen3NextArch`] the Qwen3-Next hybrid, [`HybridArch`] Granite 4 / Nemotron-H / Jamba.
//! A family's switches are read by that family's parser in [`crate::families`] and written into the per-layer specs, so
//! the loader, the converter and the backends only ever look at the typed vocabulary and never at the `model_type`.
#![forbid(unsafe_code)]

use crate::decoder::Decoder;
use crate::families;
use crate::hybrid::HybridArch;
use crate::mamba::MambaArch;
use crate::qwen3next::Qwen3NextArch;
use jllm_base::{Error, Result, Value, json};
use std::fmt;
use std::path::Path;

/// Config key written by the GGUF loader and never found in a Hugging Face config: the file's q/k rows were permuted
/// by llama.cpp's converter for its interleaved RoPE (llama architecture), so the rotary table pairs `2i` with `2i + 1`
/// instead of `i` with `i + rotary_dim/2` (docs/16-gguf.md).
pub const GGUF_INTERLEAVED_ROPE: &str = "jllm_gguf_interleaved_rope";
/// Config key set for a Qwen3.5 GGUF: its Gated DeltaNet value heads are in tiled, not grouped, order.
pub const GGUF_TILED_VALUE_HEADS: &str = "jllm_gguf_tiled_value_heads";
/// Config key set for a Granite 4 GGUF: llama.cpp normalizes the gated Mamba-2 output per group of
/// `d_inner / n_groups` channels, where transformers' Granite normalizes all of `d_inner` at once (docs/16-gguf.md).
pub const GGUF_GROUPED_SSM_NORM: &str = "jllm_gguf_grouped_ssm_norm";

/// What every model has.
///
/// `description` is the canonical one-line description of the model; it is recorded in the quantized cache index and
/// compared on resume, so for a given config it must never change. `embed_scale` multiplies every dequantized
/// embedding row (Gemma: `bf16(sqrt(dim))`; 1 elsewhere); `final_softcap` is `tanh(l / cap) * cap` on the logits,
/// 0 = off; `norm_plus_one`: norm gains are stored as `w` and applied as `1 + w` (Gemma; the converter folds the 1
/// in, so the backends never see this flag). `bos_token_id` is -1 if absent.
#[derive(Clone, Debug, PartialEq)]
pub struct Core {
    pub architecture: String,
    pub model_type: String,
    pub dim: usize,
    pub layers: usize,
    pub vocab_size: usize,
    pub norm_eps: f32,
    pub tied_embeddings: bool,
    pub bos_token_id: i32,
    pub eos_token_ids: Vec<i32>,
    pub max_positions: i32,
    pub embed_scale: f32,
    pub final_softcap: f32,
    pub norm_plus_one: bool,
    pub description: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Architecture {
    Decoder(Decoder),
    Mamba(MambaArch),
    Qwen3Next(Qwen3NextArch),
    Hybrid(HybridArch),
}

impl Architecture {
    pub fn core(&self) -> &Core {
        match self {
            Architecture::Decoder(d) => &d.core,
            Architecture::Mamba(m) => &m.core,
            Architecture::Qwen3Next(q) => &q.core,
            Architecture::Hybrid(h) => &h.core,
        }
    }

    /// Parses `dir/config.json`; see [`Architecture::parse`]. A read or syntax error is reported with the file name,
    /// like Java's `IOException(path + ": " + message)`.
    pub fn load(dir: &Path) -> Result<Architecture> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)?;
        Architecture::parse_text(&text).map_err(|e| Error::Io(std::io::Error::other(format!("{}: {e}", path.display()))))
    }

    /// `Json.parseObject(text)` then [`Architecture::parse`].
    pub fn parse_text(text: &str) -> Result<Architecture> {
        let v = json::parse(text)?;
        if !matches!(v, Value::Object(_)) {
            return Err(Error::invalid("expected a JSON object"));
        }
        Architecture::parse(&v)
    }

    /// Resolves a parsed `config.json` with the parser of its `model_type` (the `text_config` of a multimodal wrapper
    /// is unwrapped first).
    ///
    /// Errors (`InvalidArgument`) for an unsupported family or an invalid or unsupported configuration.
    pub fn parse(config: &Value) -> Result<Architecture> {
        families::parse(config)
    }

    /// Every quantized width (the residual stream, the MLPs, the query projection / mixer) is a multiple of the
    /// quantization block (`ArchSmoke.quantizable`).
    pub fn quantizable(&self) -> bool {
        use crate::mlp::Mlp;
        let b = jllm_formats::QType::BLOCK;
        if !self.core().dim.is_multiple_of(b) {
            return false;
        }
        let mlp_ok = |m: &Mlp| match m {
            Mlp::Dense(d) => d.hidden.is_multiple_of(b),
            Mlp::Moe(e) => e.moe_dim.is_multiple_of(b) && e.shared.is_none_or(|s| s.hidden.is_multiple_of(b)),
        };
        match self {
            Architecture::Mamba(m) => m.d_inner.is_multiple_of(b),
            Architecture::Hybrid(h) => {
                h.attention.as_ref().is_none_or(|a| a.q_dim().is_multiple_of(b))
                    && h.mamba2.as_ref().is_none_or(|m| m.d_inner().is_multiple_of(b))
                    && h.mamba1.as_ref().is_none_or(|m| m.d_inner.is_multiple_of(b))
                    && h.layers.iter().all(|l| l.ffn.as_ref().is_none_or(mlp_ok))
            }
            Architecture::Qwen3Next(q) => q.attention.q_dim().is_multiple_of(b) && q.delta_net.value_width().is_multiple_of(b) && q.mlps.iter().all(mlp_ok),
            Architecture::Decoder(d) => {
                d.attention().q_dim().is_multiple_of(b) && d.layers.iter().all(|s| !matches!(&s.mlp, Mlp::Dense(x) if !x.hidden.is_multiple_of(b)))
            }
        }
    }

    /// The decoder variant, if it is one.
    pub fn as_decoder(&self) -> Option<&Decoder> {
        match self {
            Architecture::Decoder(d) => Some(d),
            _ => None,
        }
    }
}

/// The canonical description (`toString` of every Java variant).
impl fmt::Display for Architecture {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.core().description)
    }
}
