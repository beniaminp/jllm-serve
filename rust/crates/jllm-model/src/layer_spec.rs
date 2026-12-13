//! Port of `model/LayerSpec.java`: one decoder layer `x += attn(norm(x))`, then `x += mlp(norm(x))`, where a post-norm
//! family additionally normalizes each sub-layer's output before the residual add.
#![forbid(unsafe_code)]

use crate::attention::Attention;
use crate::mlp::Mlp;

/// The RMSNorms of a layer and the checkpoint names they are stored under. Every layer has `input_layernorm` before
/// the attention and a norm before the MLP; the sandwich families add a norm on each sub-layer's output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Norms {
    /// Llama and most others: `input_layernorm`, `post_attention_layernorm` (before the MLP).
    Pre,
    /// GLM-4: the two above plus `post_self_attn_layernorm` / `post_mlp_layernorm` on the outputs.
    SandwichGlm4,
    /// Gemma: the MLP's input norm is `pre_feedforward_layernorm`; `post_attention_layernorm` is the attention output norm.
    SandwichGemma,
}

impl Norms {
    /// Tensor name (without the layer prefix and `.weight`) of the norm before the MLP.
    pub fn ffn_norm(self) -> &'static str {
        match self {
            Norms::Pre | Norms::SandwichGlm4 => "post_attention_layernorm",
            Norms::SandwichGemma => "pre_feedforward_layernorm",
        }
    }

    /// Tensor name of the norm on the attention output, `None` when the family has none.
    pub fn post_attn_norm(self) -> Option<&'static str> {
        match self {
            Norms::Pre => None,
            Norms::SandwichGlm4 => Some("post_self_attn_layernorm"),
            Norms::SandwichGemma => Some("post_attention_layernorm"),
        }
    }

    /// Tensor name of the norm on the MLP output, `None` when the family has none.
    pub fn post_mlp_norm(self) -> Option<&'static str> {
        match self {
            Norms::Pre => None,
            Norms::SandwichGlm4 => Some("post_mlp_layernorm"),
            Norms::SandwichGemma => Some("post_feedforward_layernorm"),
        }
    }

    /// True if the sub-layer outputs are normalized before they join the residual stream.
    pub fn post(self) -> bool {
        self != Norms::Pre
    }

    /// The Java constant name.
    pub fn name(self) -> &'static str {
        match self {
            Norms::Pre => "PRE",
            Norms::SandwichGlm4 => "SANDWICH_GLM4",
            Norms::SandwichGemma => "SANDWICH_GEMMA",
        }
    }
}

/// One decoder layer: its attention (with this layer's window, rotary table, scale and soft-cap), its MLP and its norms.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerSpec {
    pub attn: Attention,
    pub mlp: Mlp,
    pub norms: Norms,
}
