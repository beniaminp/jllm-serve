//! Port of `model/HybridArch.java` and `HybridParsers.java`: the hybrids of attention and state-space layers
//! (docs/14.22): IBM Granite 4 (`granitemoehybrid`), NVIDIA Nemotron-H (`nemotron_h`) and AI21 Jamba (`jamba`).
//!
//! Every layer is `x += r * mixer(norm1(x))` followed by `x += r * ffn(norm2(x))`, where the mixer is grouped-query
//! attention (no rotary embedding in these three; Granite can have one), a Mamba-2 state-space block or a Mamba-1 block
//! (Jamba), and the feed-forward block is a gated SwiGLU, a plain ReLU-squared MLP (Nemotron-H), a mixture of experts or
//! absent. A Nemotron-H layer has either a mixer or a feed-forward block, never both, and one norm. Only the attention
//! layers hold a KV cache; the state-space layers keep a fixed-size recurrent state.
#![forbid(unsafe_code)]

use crate::arch::{Core, GGUF_GROUPED_SSM_NORM, GGUF_INTERLEAVED_ROPE};
use crate::attention::Gqa;
use crate::cfg;
use crate::families;
use crate::jfmt;
use crate::mlp::{Activation, Dense, ExpertSpec, Mlp, Moe, Router};
use crate::rope::{Pairing, RopeTable};
use crate::scaling::Scaling;
use jllm_base::{Error, Result, Value, javafmt};

/// What mixes the tokens of a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    Attention,
    Mamba2,
    Mamba1,
    /// Nemotron-H's feed-forward-only layers: the layer is just `ffn`.
    None,
}

impl Mixer {
    pub fn name(self) -> &'static str {
        match self {
            Mixer::Attention => "ATTENTION",
            Mixer::Mamba2 => "MAMBA2",
            Mixer::Mamba1 => "MAMBA1",
            Mixer::None => "NONE",
        }
    }
}

/// `ffn` is the feed-forward block or `None` (a Nemotron-H mixer layer); its norm is `post_attention_layernorm`
/// (`input_layernorm` when the layer has no mixer). `residual` multiplies both branches (Granite's
/// `residual_multiplier`, else 1).
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub mixer: Mixer,
    pub ffn: Option<Mlp>,
    pub residual: f32,
}

/// A Mamba-2 (SSD) block. `in_proj` gives `[z (d_inner) | x (d_inner) | B (groups*state) | C (groups*state) | dt
/// (heads)]`; the conv covers `[x | B | C]`; each of the `heads` heads has a state `head_dim x state` and reads group
/// `h / (heads / groups)`'s B and C. `norm_groups`: the gated RMSNorm covers `d_inner / norm_groups` channels at a time;
/// the step size `softplus(dt + bias)` is clamped to `[dt_min, dt_max]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Mamba2 {
    pub heads: usize,
    pub head_dim: usize,
    pub groups: usize,
    pub state: usize,
    pub conv_kernel: usize,
    pub norm_groups: usize,
    pub dt_min: f32,
    pub dt_max: f32,
    pub norm_eps: f32,
}

impl Mamba2 {
    pub fn d_inner(&self) -> usize {
        self.heads * self.head_dim
    }
    pub fn conv_dim(&self) -> usize {
        self.d_inner() + 2 * self.groups * self.state
    }
    pub fn proj_dim(&self) -> usize {
        self.d_inner() + self.conv_dim() + self.heads
    }
    /// Floats of the conv state: the last `conv_kernel - 1` inputs of every conv channel.
    pub fn conv_state_size(&self) -> usize {
        self.conv_dim() * (self.conv_kernel - 1)
    }
    /// Floats of the SSM state: `heads x head_dim x state`.
    pub fn ssm_state_size(&self) -> usize {
        self.heads * self.head_dim * self.state
    }

    /// Java's record `toString`, which the canonical description embeds.
    pub fn java_string(&self) -> String {
        format!(
            "Mamba2[heads={}, headDim={}, groups={}, state={}, convKernel={}, normGroups={}, dtMin={}, dtMax={}, normEps={}]",
            self.heads,
            self.head_dim,
            self.groups,
            self.state,
            self.conv_kernel,
            self.norm_groups,
            javafmt::float_to_string(self.dt_min),
            javafmt::float_to_string(self.dt_max),
            javafmt::float_to_string(self.norm_eps)
        )
    }
}

/// A Mamba-1 block (docs/15) with Jamba's three extra RMS norms on the `dt` (`dt_rank`), `B` and `C` (`state`) outputs
/// of `x_proj`.
#[derive(Clone, Debug, PartialEq)]
pub struct Mamba1 {
    pub d_inner: usize,
    pub state: usize,
    pub conv_kernel: usize,
    pub dt_rank: usize,
    pub norm_eps: f32,
}

impl Mamba1 {
    pub fn conv_state_size(&self) -> usize {
        self.d_inner * (self.conv_kernel - 1)
    }
    pub fn ssm_state_size(&self) -> usize {
        self.d_inner * self.state
    }

    /// Java's record `toString`.
    pub fn java_string(&self) -> String {
        format!(
            "Mamba1[dInner={}, state={}, convKernel={}, dtRank={}, normEps={}]",
            self.d_inner,
            self.state,
            self.conv_kernel,
            self.dt_rank,
            javafmt::float_to_string(self.norm_eps)
        )
    }
}

/// `attention`: the attention layers' shape (`None` if there are none; no biases, no q/k norm); `rope`: the rotary
/// table of the attention layers (identity unless the config has one); `logits_divisor`: `logits_scaling`.
#[derive(Clone, Debug, PartialEq)]
pub struct HybridArch {
    pub core: Core,
    pub layers: Vec<Layer>,
    pub attention: Option<Gqa>,
    pub rope: Option<RopeTable>,
    pub mamba2: Option<Mamba2>,
    pub mamba1: Option<Mamba1>,
    pub logits_divisor: f32,
}

impl HybridArch {
    /// The compact constructor of the Java record.
    pub fn new(core: Core, layers: Vec<Layer>, attention: Option<Gqa>, rope: Option<RopeTable>, mamba2: Option<Mamba2>, mamba1: Option<Mamba1>, logits_divisor: f32) -> Result<HybridArch> {
        if layers.len() != core.layers {
            return Err(Error::invalid(format!("{} layers for {}", layers.len(), core.layers)));
        }
        Ok(HybridArch { core, layers, attention, rope, mamba2, mamba1, logits_divisor })
    }

    /// Number of attention layers (the ones with a KV cache).
    pub fn attention_layers(&self) -> usize {
        self.count(Mixer::Attention)
    }

    pub fn count(&self, m: Mixer) -> usize {
        self.layers.iter().filter(|l| l.mixer == m).count()
    }

    /// Index of layer `l` among the layers of its own mixer kind (its slot in the KV cache or in the states).
    pub fn kind_index(&self, l: usize) -> usize {
        let m = self.layers[l].mixer;
        self.layers[..l].iter().filter(|x| x.mixer == m).count()
    }

    fn moes(&self) -> impl Iterator<Item = &Moe> {
        self.layers.iter().filter_map(|l| l.ffn.as_ref().and_then(Mlp::as_moe))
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

    /// Width of the widest dense block: a dense feed-forward layer's or a MoE layer's shared MLP.
    pub fn max_mlp_dim(&self) -> usize {
        self.layers.iter().map(|l| l.ffn.as_ref().map_or(0, Mlp::dense_width)).max().unwrap_or(0)
    }

    /// Width of the widest mixer output (the input of its output projection).
    pub fn max_mixer_width(&self) -> usize {
        let mut m = self.attention.as_ref().map_or(0, Gqa::out_dim);
        if let Some(a) = &self.mamba2 {
            m = m.max(a.d_inner());
        }
        if let Some(a) = &self.mamba1 {
            m = m.max(a.d_inner);
        }
        m
    }
}

// ------------------------------------------------------------------ parsers (HybridParsers.java)

/// A layer list entry: mamba / linear_attention, attention / full_attention, mlp, moe.
fn kind(t: &str) -> Result<char> {
    match t {
        "mamba" | "linear_attention" | "M" => Ok('M'),
        "attention" | "full_attention" | "*" => Ok('A'),
        "mlp" | "-" => Ok('F'),
        "moe" | "E" => Ok('E'),
        _ => Err(Error::invalid(format!("config.json: unsupported layer type '{t}' (mamba, attention, mlp)"))),
    }
}

/// `String.valueOf(Object)` of a list entry.
fn kind_of(v: &Value) -> Result<char> {
    kind(&cfg::java_to_string(v))
}

fn attention(c: &Value, dim: usize, scale: f64) -> Result<Gqa> {
    let heads = cfg::require_positive(Some(c), "num_attention_heads")?;
    let kv = cfg::int(Some(c), "num_key_value_heads", heads as i64);
    let head_dim = cfg::int(Some(c), "head_dim", cfg::num(Some(c), "attention_head_dim", (dim / heads) as i64));
    if kv <= 0 || heads % kv as usize != 0 || head_dim <= 0 {
        return Err(Error::invalid(format!("invalid attention shape: heads={heads} kv_heads={kv} head_dim={head_dim}")));
    }
    if cfg::bool(Some(c), "attention_bias", false) {
        return Err(Error::invalid("attention_bias=true is not supported for the hybrid families"));
    }
    let s = if scale.is_nan() { 1.0 / f64::from(head_dim).sqrt() } else { scale };
    Ok(Gqa::basic(heads, kv as usize, head_dim as usize, 0, 0, false, false, false, s as f32, 0.0))
}

fn identity_rope(a: &Gqa) -> Result<RopeTable> {
    RopeTable::simple(a.head_dim & !1, 10000.0, Scaling::Identity, Pairing::Half)
}

struct Build<'a> {
    arch: &'a str,
    model_type: &'a str,
    dim: usize,
    vocab: usize,
    eps: f64,
    layers: Vec<Layer>,
    attn: Option<Gqa>,
    rope: Option<RopeTable>,
    m2: Option<Mamba2>,
    m1: Option<Mamba1>,
    embed_scale: f32,
    logits_divisor: f32,
    extra: String,
}

fn build(c: &Value, b: Build<'_>) -> Result<HybridArch> {
    let mut pattern = String::new();
    for l in &b.layers {
        pattern.push(match l.mixer {
            Mixer::Attention => 'A',
            Mixer::Mamba2 => 'M',
            Mixer::Mamba1 => 'J',
            Mixer::None => '-',
        });
        if let Some(f) = &l.ffn {
            pattern.push(if matches!(f, Mlp::Moe(_)) { 'e' } else { 'f' });
        }
    }
    let attn_s = match (&b.attn, &b.rope) {
        (Some(a), Some(r)) => format!(
            " attn({}/{} x {} scale={}{})",
            a.heads,
            a.kv_heads,
            a.head_dim,
            jfmt::gf(a.scale),
            if matches!(r.scaling, Scaling::Identity) { " nope" } else { " rope" }
        ),
        _ => String::new(),
    };
    let description = format!(
        "{} dim={} layers={} vocab={} pattern={}{}{}{}{}",
        b.arch,
        b.dim,
        b.layers.len(),
        b.vocab,
        pattern,
        attn_s,
        b.m2.as_ref().map_or(String::new(), |m| format!(" mamba2({})", m.java_string())),
        b.m1.as_ref().map_or(String::new(), |m| format!(" mamba1({})", m.java_string())),
        b.extra
    );
    let core = Core {
        architecture: b.arch.to_string(),
        model_type: b.model_type.to_string(),
        dim: b.dim,
        layers: b.layers.len(),
        vocab_size: b.vocab,
        norm_eps: b.eps as f32,
        tied_embeddings: cfg::bool(Some(c), "tie_word_embeddings", false),
        bos_token_id: cfg::int(Some(c), "bos_token_id", -1),
        eos_token_ids: cfg::int_list(Some(c), "eos_token_id")?,
        max_positions: cfg::int(Some(c), "max_position_embeddings", 4096),
        embed_scale: b.embed_scale,
        final_softcap: 0.0,
        norm_plus_one: false,
        description,
    };
    HybridArch::new(core, b.layers, b.attn, b.rope, b.m2, b.m1, b.logits_divisor)
}

/// `granitemoehybrid`: `layer_types` of mamba / attention; every layer has the shared MLP (`shared_intermediate_size`)
/// and, with `num_local_experts > 0`, a MoE of experts of width `intermediate_size` (router: top-k of the logits, then a
/// softmax over them); the multipliers of the muP parametrization; attention without RoPE unless
/// `position_embedding_type` is "rope".
pub fn granite(c: &Value, arch: &str) -> Result<HybridArch> {
    let cc = Some(c);
    let dim = cfg::require_positive(cc, "hidden_size")?;
    let n = cfg::require_positive(cc, "num_hidden_layers")?;
    let vocab = cfg::require_positive(cc, "vocab_size")?;
    if cfg::str(cc, "hidden_act", "silu") != "silu" {
        return Err(Error::invalid(format!("unsupported hidden_act '{}': only silu", cfg::str(cc, "hidden_act", "silu"))));
    }
    if cfg::bool(cc, "mamba_proj_bias", false) || cfg::bool(cc, "attention_bias", false) {
        return Err(Error::invalid("Granite 4 with mamba_proj_bias / attention_bias is not supported"));
    }
    let types = cfg::list(cc, "layer_types").or_else(|| cfg::list(cc, "layers_block_type"));
    let mut is_attn = vec![false; n];
    for (l, a) in is_attn.iter_mut().enumerate() {
        *a = match types {
            Some(t) if l < t.len() => kind_of(&t[l])? == 'A',
            _ => false,
        };
    }
    if let Some(t) = types.filter(|t| t.len() < n) {
        return Err(Error::invalid(format!("config.json: layer_types has {} entries for {n} layers", t.len())));
    }
    let experts = cfg::int(cc, "num_local_experts", 8);
    let top_k = cfg::int(cc, "num_experts_per_tok", 2);
    let moe_dim = cfg::int(cc, "intermediate_size", 0);
    let shared = cfg::int(cc, "shared_intermediate_size", 1024);
    if experts > 0 && (top_k <= 0 || top_k > experts || moe_dim <= 0) {
        return Err(Error::invalid(format!("invalid MoE config: num_local_experts={experts} num_experts_per_tok={top_k} intermediate_size={moe_dim}")));
    }
    let shared_dense = Dense { hidden: shared as usize, act: Activation::Silu };
    let ffn = if experts > 0 {
        Mlp::Moe(Moe {
            experts: experts as usize,
            top_k: top_k as usize,
            moe_dim: moe_dim as usize,
            norm_top_k: false,
            router: Router::TopLogits { sigmoid: false, bias: false },
            shared: Some(shared_dense),
            spec: ExpertSpec::PLAIN,
        })
    } else {
        Mlp::Dense(shared_dense)
    };
    let res = cfg::float(cc, "residual_multiplier", 1.0);
    let layers: Vec<Layer> = (0..n).map(|l| Layer { mixer: if is_attn[l] { Mixer::Attention } else { Mixer::Mamba2 }, ffn: Some(ffn.clone()), residual: res }).collect();
    let any_attn = is_attn.iter().any(|&b| b);
    let attn = if any_attn { Some(attention(c, dim, cfg::dbl(cc, "attention_multiplier", 1.0))?) } else { None };
    let mut rope = None;
    if let Some(a) = &attn {
        if cfg::get(cc, "position_embedding_type").and_then(Value::as_str) == Some("rope") {
            let rp = cfg::map(cc, "rope_parameters");
            let theta = cfg::dbl(cc, "rope_theta", cfg::dbl(rp, "rope_theta", 10000.0));
            let mut rs = cfg::map(cc, "rope_scaling");
            if rs.is_none() && rp.is_some_and(|r| r.get("rope_type").is_some() || r.get("type").is_some()) {
                rs = rp;
            }
            // a GGUF's q / k rows were permuted by llama.cpp's converter (granitehybrid keeps Llama's undo_permute)
            let rd = a.head_dim & !1;
            rope = Some(RopeTable::simple(
                rd,
                theta,
                families::parse_rope_scaling(rs, c, rd)?,
                if cfg::bool(cc, GGUF_INTERLEAVED_ROPE, false) { Pairing::Interleaved } else { Pairing::Half },
            )?);
        } else {
            rope = Some(identity_rope(a)?);
        }
    }
    let heads = cfg::int(cc, "mamba_n_heads", 128);
    let expand = cfg::int(cc, "mamba_expand", 2);
    let head_dim = cfg::get(cc, "mamba_d_head").and_then(cfg::int_value).unwrap_or_else(|| expand.wrapping_mul(dim as i32) / 1.max(heads));
    let groups = cfg::int(cc, "mamba_n_groups", 1);
    let state = cfg::int(cc, "mamba_d_state", 256);
    let conv = cfg::int(cc, "mamba_d_conv", 4);
    let limit = cfg::list(cc, "time_step_limit").filter(|l| l.len() == 2);
    let dt_min = limit.and_then(|l| cfg::float_value(&l[0])).unwrap_or(0.0);
    let dt_max = limit.and_then(|l| cfg::float_value(&l[1])).unwrap_or(f32::INFINITY);
    let eps = cfg::dbl(cc, "rms_norm_eps", 1e-6);
    let mut m2 = None;
    if is_attn.iter().any(|&b| !b) {
        if heads.wrapping_mul(head_dim) != expand.wrapping_mul(dim as i32)
            || groups <= 0
            || heads % groups != 0
            || state <= 0
            || !(1..=8).contains(&conv)
        {
            return Err(Error::invalid(format!(
                "invalid mamba config: mamba_n_heads={heads} mamba_d_head={head_dim} expand={expand} hidden_size={dim} n_groups={groups} d_state={state} d_conv={conv}"
            )));
        }
        // transformers' gated norm spans all of d_inner; a GGUF's (llama.cpp's) is per group
        let norm_groups = if cfg::bool(cc, GGUF_GROUPED_SSM_NORM, false) { groups } else { 1 };
        m2 = Some(Mamba2 {
            heads: heads as usize,
            head_dim: head_dim as usize,
            groups: groups as usize,
            state: state as usize,
            conv_kernel: conv as usize,
            norm_groups: norm_groups as usize,
            dt_min,
            dt_max,
            norm_eps: eps as f32,
        });
    }
    let extra = format!(
        " mult(res={}){}",
        jfmt::gf(res),
        if experts > 0 { format!(" experts={top_k}/{experts} moeDim={moe_dim} shared={shared}") } else { format!(" shared={shared}") }
    );
    build(
        c,
        Build {
            arch,
            model_type: "granitemoehybrid",
            dim,
            vocab,
            eps,
            layers,
            attn,
            rope,
            m2,
            m1: None,
            embed_scale: cfg::float(cc, "embedding_multiplier", 1.0),
            logits_divisor: cfg::float(cc, "logits_scaling", 1.0),
            extra,
        },
    )
}

/// `nemotron_h`: `hybrid_override_pattern` ("M" Mamba-2, "*" attention, "-" a ReLU-squared MLP; layers hold one mixer or
/// one MLP, with a single norm), Mamba-2 with `n_groups` groups and a group-wise gated norm, the step size clamped
/// below at `time_step_min`, attention without positional rotation.
pub fn nemotron(c: &Value, arch: &str) -> Result<HybridArch> {
    let cc = Some(c);
    let dim = cfg::require_positive(cc, "hidden_size")?;
    let vocab = cfg::require_positive(cc, "vocab_size")?;
    let types = cfg::list(cc, "layers_block_type").or_else(|| cfg::list(cc, "layer_types"));
    let pattern = cfg::get(cc, "hybrid_override_pattern").and_then(Value::as_str);
    let mut kinds: Vec<char> = Vec::new();
    if let Some(p) = pattern {
        // Java iterates UTF-16 chars; every accepted pattern character is ASCII, so a non-ASCII one fails either way
        for ch in p.chars() {
            kinds.push(kind(&ch.to_string())?);
        }
    } else if let Some(t) = types {
        for x in t {
            kinds.push(kind_of(x)?);
        }
    } else {
        return Err(Error::invalid("config.json: nemotron_h needs hybrid_override_pattern"));
    }
    let n = kinds.len();
    if cfg::get(cc, "num_hidden_layers").is_some() && cfg::num(cc, "num_hidden_layers", n as i64) != n as i64 {
        return Err(Error::invalid("config.json: num_hidden_layers does not match hybrid_override_pattern"));
    }
    if kinds.contains(&'E') {
        return Err(Error::invalid("Nemotron-H mixture-of-experts layers (\"E\") are not supported"));
    }
    if cfg::bool(cc, "use_bias", false) || cfg::bool(cc, "mlp_bias", false) || cfg::bool(cc, "attention_bias", false) {
        return Err(Error::invalid("Nemotron-H with biases (use_bias / mlp_bias / attention_bias) is not supported"));
    }
    if cfg::str(cc, "mamba_hidden_act", "silu") != "silu" || cfg::str(cc, "mlp_hidden_act", "relu2") != "relu2" {
        return Err(Error::invalid("Nemotron-H needs mamba_hidden_act silu and mlp_hidden_act relu2"));
    }
    let eps = cfg::dbl(cc, "layer_norm_epsilon", cfg::dbl(cc, "rms_norm_eps", 1e-5));
    let ffn_dim = cfg::int(cc, "intermediate_size", 0);
    let mut layers = Vec::with_capacity(n);
    let (mut any_attn, mut any_mamba) = (false, false);
    for &k in &kinds {
        match k {
            'M' => {
                layers.push(Layer { mixer: Mixer::Mamba2, ffn: None, residual: 1.0 });
                any_mamba = true;
            }
            'A' => {
                layers.push(Layer { mixer: Mixer::Attention, ffn: None, residual: 1.0 });
                any_attn = true;
            }
            _ => {
                if ffn_dim <= 0 {
                    return Err(Error::invalid("intermediate_size must be positive for the MLP layers"));
                }
                layers.push(Layer { mixer: Mixer::None, ffn: Some(Mlp::Dense(Dense { hidden: ffn_dim as usize, act: Activation::Relu2 })), residual: 1.0 });
            }
        }
    }
    let attn = if any_attn { Some(attention(c, dim, f64::NAN)?) } else { None };
    let mut m2 = None;
    if any_mamba {
        let heads = cfg::require_positive(cc, "mamba_num_heads")? as i32;
        let head_dim = cfg::require_positive(cc, "mamba_head_dim")? as i32;
        let groups = cfg::int(cc, "n_groups", 8);
        let state = cfg::int(cc, "ssm_state_size", 128);
        let conv = cfg::int(cc, "conv_kernel", 4);
        if groups <= 0 || heads % groups != 0 || heads.wrapping_mul(head_dim) % groups != 0 || state <= 0 || !(1..=8).contains(&conv) {
            return Err(Error::invalid(format!(
                "invalid mamba config: mamba_num_heads={heads} mamba_head_dim={head_dim} n_groups={groups} ssm_state_size={state} conv_kernel={conv}"
            )));
        }
        // transformers: time_step_limit = (time_step_min, inf), whatever the config's time_step_limit says
        m2 = Some(Mamba2 {
            heads: heads as usize,
            head_dim: head_dim as usize,
            groups: groups as usize,
            state: state as usize,
            conv_kernel: conv as usize,
            norm_groups: groups as usize,
            dt_min: cfg::float(cc, "time_step_min", 0.001),
            dt_max: f32::INFINITY,
            norm_eps: eps as f32,
        });
    }
    let rope = match &attn {
        Some(a) => Some(identity_rope(a)?),
        None => None,
    };
    let extra = if ffn_dim > 0 { format!(" relu2={ffn_dim}") } else { String::new() };
    build(c, Build { arch, model_type: "nemotron_h", dim, vocab, eps, layers, attn, rope, m2, m1: None, embed_scale: 1.0, logits_divisor: 1.0, extra })
}

/// `jamba`: an attention layer where `i % attn_layer_period == attn_layer_offset`, a Mamba-1 layer otherwise; the
/// feed-forward block is a MoE (`num_experts` of `intermediate_size`, softmax then top-k, not renormalized) where
/// `i % expert_layer_period == expert_layer_offset`, else a SwiGLU MLP. Attention has no positional rotation; the
/// Mamba blocks normalize dt, B and C.
pub fn jamba(c: &Value, arch: &str) -> Result<HybridArch> {
    let cc = Some(c);
    let dim = cfg::require_positive(cc, "hidden_size")?;
    let n = cfg::require_positive(cc, "num_hidden_layers")?;
    let vocab = cfg::require_positive(cc, "vocab_size")?;
    if cfg::str(cc, "hidden_act", "silu") != "silu" {
        return Err(Error::invalid(format!("unsupported hidden_act '{}': only silu", cfg::str(cc, "hidden_act", "silu"))));
    }
    if cfg::bool(cc, "mamba_proj_bias", false) || cfg::bool(cc, "attention_bias", false) {
        return Err(Error::invalid("Jamba with mamba_proj_bias / attention_bias is not supported"));
    }
    let attn_period = cfg::int(cc, "attn_layer_period", 8);
    let attn_offset = cfg::int(cc, "attn_layer_offset", 4);
    let exp_period = cfg::int(cc, "expert_layer_period", 2);
    let exp_offset = cfg::int(cc, "expert_layer_offset", 1);
    let experts = cfg::int(cc, "num_experts", cfg::num(cc, "num_local_experts", 16));
    let top_k = cfg::int(cc, "num_experts_per_tok", 2);
    let ffn = cfg::int(cc, "intermediate_size", 14336);
    if attn_period <= 0 || exp_period <= 0 || ffn <= 0 || (experts > 1 && (top_k <= 0 || top_k > experts)) {
        return Err(Error::invalid(format!(
            "invalid Jamba config: attn_layer_period={attn_period} expert_layer_period={exp_period} intermediate_size={ffn} num_experts={experts} num_experts_per_tok={top_k}"
        )));
    }
    let eps = cfg::dbl(cc, "rms_norm_eps", 1e-6);
    let mut layers = Vec::with_capacity(n);
    let (mut any_attn, mut any_mamba) = (false, false);
    for l in 0..n as i32 {
        let attn = l % attn_period == attn_offset;
        let moe = experts > 1 && l % exp_period == exp_offset;
        let mlp = if moe {
            Mlp::Moe(Moe {
                experts: experts as usize,
                top_k: top_k as usize,
                moe_dim: ffn as usize,
                norm_top_k: false,
                router: Router::Softmax,
                shared: None,
                spec: ExpertSpec::PLAIN,
            })
        } else {
            Mlp::Dense(Dense { hidden: ffn as usize, act: Activation::Silu })
        };
        layers.push(Layer { mixer: if attn { Mixer::Attention } else { Mixer::Mamba1 }, ffn: Some(mlp), residual: 1.0 });
        any_attn |= attn;
        any_mamba |= !attn;
    }
    let attn = if any_attn { Some(attention(c, dim, f64::NAN)?) } else { None };
    let mut m1 = None;
    if any_mamba {
        let state = cfg::int(cc, "mamba_d_state", 16);
        let conv = cfg::int(cc, "mamba_d_conv", 4);
        let di = cfg::int(cc, "mamba_expand", 2).wrapping_mul(dim as i32);
        let dt_rank = cfg::get(cc, "mamba_dt_rank").and_then(cfg::int_value).unwrap_or((dim as i32 + 15) / 16);
        if state <= 0 || !(1..=8).contains(&conv) || dt_rank <= 0 {
            return Err(Error::invalid(format!("invalid mamba config: d_state={state} d_conv={conv} dt_rank={dt_rank}")));
        }
        m1 = Some(Mamba1 { d_inner: di as usize, state: state as usize, conv_kernel: conv as usize, dt_rank: dt_rank as usize, norm_eps: eps as f32 });
    }
    let rope = match &attn {
        Some(a) => Some(identity_rope(a)?),
        None => None,
    };
    let extra = format!(" ffn={ffn} experts={top_k}/{experts}");
    build(c, Build { arch, model_type: "jamba", dim, vocab, eps, layers, attn, rope, m2: None, m1, embed_scale: 1.0, logits_divisor: 1.0, extra })
}
