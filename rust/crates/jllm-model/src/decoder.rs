//! Port of `model/Decoder.java`: a decoder-only transformer, `layers` x (RMSNorm, attention, residual, RMSNorm, MLP,
//! residual), final RMSNorm, LM head. Each layer is a [`LayerSpec`]; the rotary tables the attention layers refer to (by
//! index) are listed once.
//!
//! Most families have the same attention variant and head shape in every layer; Gemma 4's full-attention layers are
//! the exception. A backend that sizes one cache from [`Decoder::attention`] requires [`Decoder::uniform_shape`]; a
//! backend that keeps a cache per layer does not.
#![forbid(unsafe_code)]

use crate::arch::Core;
use crate::attention::Attention;
use crate::layer_spec::LayerSpec;
use crate::mlp::Mlp;
use crate::rope::RopeTable;
use jllm_base::{Error, Result};

#[derive(Clone, Debug, PartialEq)]
pub struct Decoder {
    pub core: Core,
    pub layers: Vec<LayerSpec>,
    pub rope_tables: Vec<RopeTable>,
}

impl Decoder {
    /// The compact constructor of the Java record: checks the layer count and the rope table references.
    pub fn new(core: Core, layers: Vec<LayerSpec>, rope_tables: Vec<RopeTable>) -> Result<Decoder> {
        if layers.len() != core.layers {
            return Err(Error::invalid(format!("{} layer specs for {} layers", layers.len(), core.layers)));
        }
        if layers.is_empty() {
            return Err(Error::invalid("a decoder needs at least one layer"));
        }
        for s in &layers {
            let t = s.attn.rope_table();
            if t >= rope_tables.len() {
                return Err(Error::invalid(format!("rope table {t} of {}", rope_tables.len())));
            }
        }
        Ok(Decoder { core, layers, rope_tables })
    }

    /// The attention of layer 0: its variant and head shape are those of every layer when [`Self::uniform_shape`].
    pub fn attention(&self) -> &Attention {
        &self.layers[0].attn
    }

    /// True if every layer has layer 0's attention variant and head shape (a backend may size one cache from it).
    pub fn uniform_shape(&self) -> bool {
        let first = self.attention();
        self.layers.iter().all(|s| s.attn.same_shape(first))
    }

    /// Width of the widest dense GLU (the dense layers' hidden size or the shared experts'), 0 if there is none.
    pub fn max_mlp_dim(&self) -> usize {
        self.layers.iter().map(|s| s.mlp.dense_width()).max().unwrap_or(0)
    }

    pub fn any_moe(&self) -> bool {
        self.max_experts() > 0
    }

    fn moes(&self) -> impl Iterator<Item = &crate::mlp::Moe> {
        self.layers.iter().filter_map(|s| match &s.mlp {
            Mlp::Moe(m) => Some(m),
            Mlp::Dense(_) => None,
        })
    }

    /// Routed experts of the widest MoE layer, 0 for a dense model.
    pub fn max_experts(&self) -> usize {
        self.moes().map(|m| m.experts).max().unwrap_or(0)
    }

    pub fn max_top_k(&self) -> usize {
        self.moes().map(|m| m.top_k).max().unwrap_or(0)
    }

    pub fn max_moe_dim(&self) -> usize {
        self.moes().map(|m| m.moe_dim).max().unwrap_or(0)
    }

    /// True if any layer uses rotary table `t`.
    pub fn uses_rope_table(&self, t: usize) -> bool {
        self.layers.iter().any(|s| s.attn.rope_table() == t)
    }
}
