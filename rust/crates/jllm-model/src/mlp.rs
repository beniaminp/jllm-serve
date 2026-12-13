//! Port of `model/Mlp.java` and `model/Router.java`: the feed-forward block of one decoder layer and how a MoE layer
//! picks its experts.
#![forbid(unsafe_code)]

/// The gate activation of a gated MLP: `down(act(gate(x)) * up(x))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Silu,
    /// `gelu_pytorch_tanh` (Gemma).
    GeluTanh,
    /// `relu(x)^2` (Nemotron-H): the MLP has no gate, `down(relu(up(x))^2)`.
    Relu2,
}

impl Activation {
    /// True if the MLP multiplies an activated gate with an up projection (all but `Relu2`).
    pub fn gated(self) -> bool {
        self != Activation::Relu2
    }

    /// The Java constant name (`SILU`, `GELU_TANH`, `RELU2`).
    pub fn name(self) -> &'static str {
        match self {
            Activation::Silu => "SILU",
            Activation::GeluTanh => "GELU_TANH",
            Activation::Relu2 => "RELU2",
        }
    }
}

/// A dense gated MLP of width `hidden`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dense {
    pub hidden: usize,
    pub act: Activation,
}

/// What the routed experts of a layer compute besides the plain `down(silu(gate x) * up x)` weighted by the router.
///
/// * `clamp_limit`: gpt-oss's clamped SwiGLU `gate = min(gate, limit)`, `up = clamp(up, -limit, limit)`,
///   `h = (up + 1) * gate * sigmoid(alpha * gate)`; 0 = the plain SwiGLU; `alpha`: the sigmoid gain;
/// * `bias`: every expert has a gate/up bias (before the activation) and a down bias (added to the expert's output);
/// * `weight_input`: Llama 4: the routing weight multiplies the expert's *input* instead of its output;
/// * `interleaved`: the checkpoint's fused gate/up columns alternate gate, up, gate, up (gpt-oss); only the converter
///   cares.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertSpec {
    pub clamp_limit: f32,
    pub alpha: f32,
    pub bias: bool,
    pub weight_input: bool,
    pub interleaved: bool,
}

impl ExpertSpec {
    /// The plain experts of Qwen3-MoE / DeepSeek.
    pub const PLAIN: ExpertSpec = ExpertSpec { clamp_limit: 0.0, alpha: 0.0, bias: false, weight_input: false, interleaved: false };

    pub fn clamped(&self) -> bool {
        self.clamp_limit > 0.0
    }

    /// True if the experts need more than the plain SwiGLU weighted at the output.
    pub fn special(&self) -> bool {
        self.clamped() || self.bias || self.weight_input
    }
}

/// A mixture of experts: each token runs the `top_k` experts the [`Router`] picks (each a SwiGLU of width `moe_dim`)
/// and, when `shared` is set, a dense SwiGLU of every token on top (DeepSeek, Llama 4). `norm_top_k` renormalizes the
/// selected routing weights to sum to 1.
#[derive(Clone, Debug, PartialEq)]
pub struct Moe {
    pub experts: usize,
    pub top_k: usize,
    pub moe_dim: usize,
    pub norm_top_k: bool,
    pub router: Router,
    pub shared: Option<Dense>,
    pub spec: ExpertSpec,
}

/// The feed-forward block of one decoder layer.
#[derive(Clone, Debug, PartialEq)]
pub enum Mlp {
    Dense(Dense),
    Moe(Moe),
}

impl Mlp {
    /// Width of the dense GLU of this layer (the dense hidden size or the shared experts'), 0 if there is none.
    pub fn dense_width(&self) -> usize {
        match self {
            Mlp::Dense(d) => d.hidden,
            Mlp::Moe(m) => m.shared.map_or(0, |s| s.hidden),
        }
    }

    pub fn as_moe(&self) -> Option<&Moe> {
        match self {
            Mlp::Moe(m) => Some(m),
            Mlp::Dense(_) => None,
        }
    }
}

/// `topk_method` of the DeepSeek router.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopK {
    Greedy,
    GroupLimitedGreedy,
    NoauxTc,
}

impl TopK {
    pub const ALL: [TopK; 3] = [TopK::Greedy, TopK::GroupLimitedGreedy, TopK::NoauxTc];

    /// The config.json spelling.
    pub fn key(self) -> &'static str {
        match self {
            TopK::Greedy => "greedy",
            TopK::GroupLimitedGreedy => "group_limited_greedy",
            TopK::NoauxTc => "noaux_tc",
        }
    }

    /// The Java constant name.
    pub fn name(self) -> &'static str {
        match self {
            TopK::Greedy => "GREEDY",
            TopK::GroupLimitedGreedy => "GROUP_LIMITED_GREEDY",
            TopK::NoauxTc => "NOAUX_TC",
        }
    }
}

/// How a MoE layer turns the router logits of a token into its `top_k` experts and their weights.
#[derive(Clone, Debug, PartialEq)]
pub enum Router {
    /// Softmax over the logits, the top-k probabilities (transformers' `Qwen3MoeSparseMoeBlock`).
    Softmax,
    /// Top-k on the raw router logits (plus the learned bias of the router when `bias`), then a function of the
    /// selected logits only: gpt-oss softmaxes them, Llama 4 takes the sigmoid of each (`sigmoid`).
    TopLogits { sigmoid: bool, bias: bool },
    /// The DeepSeek-V2 / V3 rule ([`crate::deepseek_router`]).
    DeepSeek(DeepSeek),
}

/// The DeepSeek-V2 / V3 router parameters: `sigmoid` scores instead of softmax (V3), `n_group` expert groups,
/// `topk_group` groups kept, `routed_scale` = `routed_scaling_factor`, `scale_always`: V3 applies the scale also after
/// renormalizing; V2 only when not renormalized.
#[derive(Clone, Debug, PartialEq)]
pub struct DeepSeek {
    pub sigmoid: bool,
    pub top_k: TopK,
    pub n_group: i32,
    pub topk_group: i32,
    pub routed_scale: f64,
    pub scale_always: bool,
}

impl DeepSeek {
    /// Selection uses groups (`topk_method` is not `greedy`).
    pub fn has_groups(&self) -> bool {
        self.top_k != TopK::Greedy
    }

    /// `noaux_tc` selects on scores plus a learned `e_score_correction_bias`.
    pub fn has_bias(&self) -> bool {
        self.top_k == TopK::NoauxTc
    }
}

impl Router {
    /// DeepSeek: selection uses groups.
    pub fn has_groups(&self) -> bool {
        matches!(self, Router::DeepSeek(d) if d.has_groups())
    }

    /// DeepSeek: `noaux_tc` selects on scores plus a learned bias.
    pub fn has_bias(&self) -> bool {
        matches!(self, Router::DeepSeek(d) if d.has_bias())
    }
}
