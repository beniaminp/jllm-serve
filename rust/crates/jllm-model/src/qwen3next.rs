//! Port of `model/Qwen3NextArch.java`: Qwen3-Next (`Qwen3NextForCausalLM`, e.g. Qwen3-Next-80B-A3B), a hybrid of linear
//! and full attention (docs/14.14).
//!
//! Every layer is `x += mixer(norm(x)); x += mlp(norm(x))`; the mixer is a **Gated DeltaNet** (linear attention with a
//! fixed-size recurrent state per head, a short causal conv and an output-gated norm) in most layers and **gated full
//! attention** in every `full_attention_interval`-th layer. The MLP is a dense SwiGLU or a high-sparsity mixture of
//! experts with one shared expert whose output is scaled by `sigmoid(shared_expert_gate . x)`. Only the full-attention
//! layers hold a KV cache. Every RMSNorm except the DeltaNet's gated one is zero-centred; the converter folds the 1 in.
#![forbid(unsafe_code)]

use crate::arch::{Core, GGUF_TILED_VALUE_HEADS};
use crate::attention::Gqa;
use crate::cfg;
use crate::families;
use crate::jfmt;
use crate::mlp::{Activation, Dense, ExpertSpec, Mlp, Moe, Router};
use crate::rope::{Pairing, RopeTable};
use crate::scaling::Scaling;
use jllm_base::{Error, Result, Value, javafmt};

/// The Gated DeltaNet of the linear-attention layers: `key_heads` heads of q and k (`linear_num_key_heads`),
/// `value_heads` heads of v, of the recurrent state and of the output (a multiple of `key_heads`), the head widths,
/// `conv_kernel` taps of the depthwise causal conv over `[q | k | v]`, and `tiled`: the order of the value heads
/// (false = grouped by key head: Hugging Face's Qwen3-Next, true = tiled `h % key_heads`: what llama.cpp's converter
/// writes for Qwen3.5, see docs/16-gguf.md).
#[derive(Clone, Debug, PartialEq)]
pub struct DeltaNet {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_kernel: usize,
    pub tiled: bool,
}

impl DeltaNet {
    /// The key head whose q and k value head `h` reads.
    pub fn key_head_of(&self, h: usize) -> usize {
        if self.tiled { h % self.key_heads } else { h / self.group() }
    }
    /// Width of all q (or k) heads of a token.
    pub fn key_width(&self) -> usize {
        self.key_heads * self.key_dim
    }
    /// Width of all v heads (also of the output and of the gate z).
    pub fn value_width(&self) -> usize {
        self.value_heads * self.value_dim
    }
    /// Channels of the causal conv: q, k and v.
    pub fn conv_dim(&self) -> usize {
        2 * self.key_width() + self.value_width()
    }
    /// Rows of the fused input projection the converter writes: `[q | k | v | z | b | a]`.
    pub fn proj_dim(&self) -> usize {
        self.conv_dim() + self.value_width() + 2 * self.value_heads
    }
    /// Value heads per key head.
    pub fn group(&self) -> usize {
        self.value_heads / self.key_heads
    }
    /// Floats of one layer's recurrent state: `value_heads x value_dim x key_dim`.
    pub fn state_size(&self) -> usize {
        self.value_heads * self.value_dim * self.key_dim
    }
    /// Floats of one layer's conv state: the last `conv_kernel - 1` inputs of every channel.
    pub fn conv_state_size(&self) -> usize {
        self.conv_dim() * (self.conv_kernel - 1)
    }
}

/// `full_attention[l]`: true = gated full attention, false = Gated DeltaNet; `attention`: the full-attention layers'
/// shape (q/k norm on, no bias, scale `head_dim^-0.5`; q and the output gate come from one `q_proj` the converter
/// splits); `rope`: the rotary table of those layers; `mlps`: per layer a dense MLP or a MoE whose `shared` is the gated
/// shared expert.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen3NextArch {
    pub core: Core,
    pub full_attention: Vec<bool>,
    pub attention: Gqa,
    pub rope: RopeTable,
    pub delta_net: DeltaNet,
    pub mlps: Vec<Mlp>,
}

impl Qwen3NextArch {
    pub fn new(core: Core, full_attention: Vec<bool>, attention: Gqa, rope: RopeTable, delta_net: DeltaNet, mlps: Vec<Mlp>) -> Result<Qwen3NextArch> {
        if full_attention.len() != core.layers || mlps.len() != core.layers {
            return Err(Error::invalid(format!("layer lists do not match {} layers", core.layers)));
        }
        Ok(Qwen3NextArch { core, full_attention, attention, rope, delta_net, mlps })
    }

    pub fn is_full(&self, layer: usize) -> bool {
        self.full_attention[layer]
    }

    /// Number of full-attention layers (the ones with a KV cache).
    pub fn full_layers(&self) -> usize {
        self.full_attention.iter().filter(|&&f| f).count()
    }

    /// Number of Gated DeltaNet layers.
    pub fn linear_layers(&self) -> usize {
        self.core.layers - self.full_layers()
    }

    /// Index of layer `l` among the layers of its own kind (its slot in the KV cache or in the recurrent states).
    pub fn kind_index(&self, l: usize) -> usize {
        let full = self.is_full(l);
        self.full_attention[..l].iter().filter(|&&f| f == full).count()
    }

    fn moes(&self) -> impl Iterator<Item = &Moe> {
        self.mlps.iter().filter_map(Mlp::as_moe)
    }
    pub fn any_moe(&self) -> bool {
        self.max_experts() > 0
    }
    pub fn max_experts(&self) -> usize {
        self.moes().map(|m| m.experts).max().unwrap_or(0)
    }
    pub fn max_top_k(&self) -> usize {
        self.moes().map(|m| m.top_k).max().unwrap_or(0)
    }
    pub fn max_moe_dim(&self) -> usize {
        self.moes().map(|m| m.moe_dim).max().unwrap_or(0)
    }
    /// Width of the widest dense SwiGLU: a dense layer's or the shared expert's.
    pub fn max_mlp_dim(&self) -> usize {
        self.mlps.iter().map(Mlp::dense_width).max().unwrap_or(0)
    }
}

/// Resolves a `qwen3_next` config with the defaults of transformers' `Qwen3NextConfig`: head_dim 256,
/// partial_rotary_factor 0.25, layer_types from `full_attention_interval` (4: layers 3, 7, ... are full attention), the
/// linear_* sizes 16 x 128 keys / 32 x 128 values / conv 4, and the MoE rule of Qwen3-MoE with a shared expert of
/// `shared_expert_intermediate_size`.
pub fn parse(c: &Value, arch: &str) -> Result<Qwen3NextArch> {
    let cc = Some(c);
    let dim = cfg::require_positive(cc, "hidden_size")?;
    let layers = cfg::require_positive(cc, "num_hidden_layers")?;
    let vocab = cfg::require_positive(cc, "vocab_size")?;
    let heads = cfg::require_positive(cc, "num_attention_heads")?;
    let kv_heads = cfg::int(cc, "num_key_value_heads", 2);
    let head_dim = cfg::int(cc, "head_dim", 256);
    if kv_heads <= 0 || heads % kv_heads as usize != 0 || head_dim <= 0 {
        return Err(Error::invalid(format!("invalid attention shape: heads={heads} kv_heads={kv_heads} head_dim={head_dim}")));
    }
    let act = cfg::str(cc, "hidden_act", "silu");
    if act != "silu" {
        return Err(Error::invalid(format!("unsupported hidden_act '{act}': only silu is implemented")));
    }
    if cfg::bool(cc, "attention_bias", false) {
        return Err(Error::invalid("qwen3_next with attention_bias=true is not supported"));
    }
    // rope: transformers 4 writes the top-level keys, transformers 5 nests them in rope_parameters
    let rp = cfg::map(cc, "rope_parameters");
    let theta = cfg::dbl(cc, "rope_theta", cfg::dbl(rp, "rope_theta", 10000.0));
    let partial = cfg::dbl(cc, "partial_rotary_factor", cfg::dbl(rp, "partial_rotary_factor", 0.25));
    let rotary_dim = ((f64::from(head_dim) * partial) as i32 & !1) as i64;
    if partial.is_nan() || partial <= 0.0 || partial > 1.0 || rotary_dim < 2 {
        return Err(Error::invalid(format!("invalid partial_rotary_factor {}", javafmt::double_to_string(partial))));
    }
    let rotary_dim = rotary_dim as usize;
    let mut rs = cfg::map(cc, "rope_scaling");
    if rs.is_none() && rp.is_some_and(|r| r.get("rope_type").is_some() || r.get("type").is_some()) {
        rs = rp;
    }
    let scaling = families::parse_rope_scaling(rs, c, rotary_dim)?;
    // Qwen3.5 (a vision-language model): interleaved multimodal sections over the rotary pairs, used when pictures give
    // the tokens their own positions; text-only runs never read them
    let sections = families::mrope_sections(rs)?;
    let rope = if sections.is_empty() {
        RopeTable::simple(rotary_dim, theta, scaling.clone(), Pairing::Half)?
    } else {
        RopeTable::with_mrope(rotary_dim, theta, scaling.clone(), Pairing::Half, sections, cfg::bool(rs, "mrope_interleaved", false))?
    };
    let attn = Gqa::basic(heads, kv_heads as usize, head_dim as usize, 0, 0, true, false, false, (1.0 / f64::from(head_dim).sqrt()) as f32, 0.0);

    let dn_raw = (
        cfg::int(cc, "linear_num_key_heads", 16),
        cfg::int(cc, "linear_num_value_heads", 32),
        cfg::int(cc, "linear_key_head_dim", 128),
        cfg::int(cc, "linear_value_head_dim", 128),
        cfg::int(cc, "linear_conv_kernel_dim", 4),
    );
    let tiled = cfg::bool(cc, GGUF_TILED_VALUE_HEADS, false);
    let (kh, vh, kd, vd, ck) = dn_raw;
    if kh <= 0 || vh <= 0 || vh % kh != 0 || kd <= 0 || vd <= 0 || !(1..=8).contains(&ck) {
        // Java prints the ints as they are, possibly negative
        let s = format!("DeltaNet[keyHeads={kh}, valueHeads={vh}, keyDim={kd}, valueDim={vd}, convKernel={ck}, tiled={tiled}]");
        return Err(Error::invalid(format!("invalid linear attention config: {s} (value heads a multiple of key heads, conv kernel 1..8)")));
    }
    let dn = DeltaNet { key_heads: kh as usize, value_heads: vh as usize, key_dim: kd as usize, value_dim: vd as usize, conv_kernel: ck as usize, tiled };

    let mut full: Vec<bool> = Vec::with_capacity(layers);
    if let Some(types) = cfg::list(cc, "layer_types") {
        if types.len() < layers {
            return Err(Error::invalid(format!("config.json: layer_types has {} entries for {layers} layers", types.len())));
        }
        for (l, t) in types.iter().take(layers).enumerate() {
            let s = t.as_str();
            if s != Some("linear_attention") && s != Some("full_attention") {
                return Err(Error::invalid(format!("config.json: unsupported layer_types[{l}] = {} (linear_attention, full_attention)", cfg::java_to_string(t))));
            }
            full.push(s == Some("full_attention"));
        }
    } else {
        let interval = cfg::int(cc, "full_attention_interval", 4);
        if interval <= 0 {
            return Err(Error::invalid(format!("full_attention_interval must be positive, got {interval}")));
        }
        for l in 0..layers as i32 {
            full.push((l + 1) % interval == 0);
        }
    }

    let experts = cfg::int(cc, "num_experts", 512);
    let top_k = cfg::int(cc, "num_experts_per_tok", 10);
    let moe_dim = cfg::int(cc, "moe_intermediate_size", 512);
    let shared_dim = cfg::int(cc, "shared_expert_intermediate_size", 512);
    let hidden = cfg::int(cc, "intermediate_size", 5632);
    let norm_top_k = cfg::bool(cc, "norm_topk_prob", true);
    let sparse_step = cfg::int(cc, "decoder_sparse_step", 1);
    let mlp_only = cfg::int_list(cc, "mlp_only_layers")?;
    if experts > 0 && (top_k <= 0 || top_k > experts || moe_dim <= 0 || shared_dim <= 0 || sparse_step <= 0) {
        return Err(Error::invalid(format!(
            "invalid MoE config: num_experts={experts} num_experts_per_tok={top_k} moe_intermediate_size={moe_dim} shared_expert_intermediate_size={shared_dim} decoder_sparse_step={sparse_step}"
        )));
    }
    let mut mlps = Vec::with_capacity(layers);
    let mut kinds = String::new();
    for l in 0..layers as i32 {
        let moe = experts > 0 && !mlp_only.contains(&l) && (l + 1) % sparse_step == 0;
        if !moe && hidden <= 0 {
            return Err(Error::invalid("intermediate_size must be positive for a dense MLP layer"));
        }
        mlps.push(if moe {
            Mlp::Moe(Moe {
                experts: experts as usize,
                top_k: top_k as usize,
                moe_dim: moe_dim as usize,
                norm_top_k,
                router: Router::Softmax,
                shared: Some(Dense { hidden: shared_dim as usize, act: Activation::Silu }),
                spec: ExpertSpec::PLAIN,
            })
        } else {
            Mlp::Dense(Dense { hidden: hidden as usize, act: Activation::Silu })
        });
        kinds.push(match (full[l as usize], moe) {
            (true, true) => 'A',
            (true, false) => 'a',
            (false, true) => 'L',
            (false, false) => 'l',
        });
    }

    let description = format!(
        "{arch} dim={dim} ffn={hidden} layers={layers} heads={heads}/{kv_heads} headDim={head_dim} rotary={rotary_dim} vocab={vocab} theta={}\
         \u{20}gdn(k={}x{} v={}x{} conv={}{}) kinds={kinds}{}{}",
        jfmt::f0(theta),
        dn.key_heads,
        dn.key_dim,
        dn.value_heads,
        dn.value_dim,
        dn.conv_kernel,
        if dn.tiled { " tiled" } else { "" },
        if experts > 0 {
            format!(" experts={top_k}/{experts} moeDim={moe_dim} shared={shared_dim}{}", if norm_top_k { "" } else { " unnormalized" })
        } else {
            String::new()
        },
        if matches!(scaling, Scaling::None) { "" } else { " scaled-rope" }
    );
    // Qwen3.5 (the GGUF qwen35, the only family with tiled value heads) has its own chat template
    let core = Core {
        architecture: arch.to_string(),
        model_type: if dn.tiled { "qwen3_5" } else { "qwen3_next" }.to_string(),
        dim,
        layers,
        vocab_size: vocab,
        norm_eps: cfg::float(cc, "rms_norm_eps", 1e-6),
        tied_embeddings: cfg::bool(cc, "tie_word_embeddings", false),
        bos_token_id: cfg::int(cc, "bos_token_id", -1),
        eos_token_ids: cfg::int_list(cc, "eos_token_id")?,
        max_positions: cfg::int(cc, "max_position_embeddings", 32768),
        embed_scale: 1.0,
        final_softcap: 0.0,
        norm_plus_one: false,
        description,
    };
    Qwen3NextArch::new(core, full, attn, rope, dn, mlps)
}
