//! Port of the weight records of `model/`: `LayerWeights`, `DecoderLayer`, `AttnWeights`, `MlpWeights`, `MambaLayer`,
//! `HybridLayer`, `Qwen3NextLayer` and `Qwen3NextMtp`: the tensors of one layer, each loaded for exactly what the
//! layer's spec asks (by the canonical names the converter writes, `model.layers.N.self_attn.q_proj.weight`, ...) and
//! checked against it, so that a mismatch fails at load and not as a silent out-of-bounds read.
//!
//! `ModelWeights` itself (package M3) is not here: these records are what it holds per layer.
#![forbid(unsafe_code)]

use crate::attention::{Attention, Gqa, Mla};
use crate::hybrid::{HybridArch, Mixer as HMixer};
use crate::layer_spec::{LayerSpec, Norms};
use crate::mamba::MambaArch;
use crate::mlp::{Dense, Mlp, Moe, Router};
use crate::qwen3next::Qwen3NextArch;
use jllm_base::{Error, Result};
use jllm_formats::{QTensor, TensorSource};

/// Appended to a shape-mismatch message of a converted cache (the remedy there is to reconvert).
pub const STALE_HINT: &str = " (stale cache)";

fn ones(n: usize) -> Vec<f32> {
    vec![1.0; n]
}

fn shape(t: &QTensor, rows: usize, cols: usize) -> bool {
    t.rows() == rows && t.cols() == cols
}

/// The tensors of one layer of a `ModelWeights`, mirroring the layer's spec in the architecture.
#[derive(Clone, Debug)]
pub enum LayerWeights {
    Decoder(DecoderLayer),
    Mamba(MambaLayer),
    Qwen3Next(Qwen3NextLayer),
    Hybrid(HybridLayer),
}

impl LayerWeights {
    /// The widest `cols` of any quantized tensor of the layer (the matmul scratch holds four rows of it).
    pub fn max_cols(&self) -> usize {
        match self {
            LayerWeights::Decoder(l) => l.max_cols(),
            LayerWeights::Mamba(l) => l.max_cols(),
            LayerWeights::Qwen3Next(l) => l.max_cols(),
            LayerWeights::Hybrid(l) => l.max_cols(),
        }
    }
}

// ------------------------------------------------------------------ attention

/// The attention projections of one decoder layer (`o_proj` is the layer's, see [`DecoderLayer`]).
#[derive(Clone, Debug)]
pub enum AttnWeights {
    Gqa(GqaWeights),
    Mla(MlaWeights),
}

impl AttnWeights {
    pub fn max_cols(&self) -> usize {
        match self {
            AttnWeights::Gqa(g) => g.max_cols(),
            AttnWeights::Mla(m) => m.max_cols(),
        }
    }

    /// True if every tensor has the shape `spec` implies for a model of width `dim`.
    pub fn matches(&self, spec: &Attention, dim: usize) -> bool {
        match (self, spec) {
            (AttnWeights::Gqa(w), Attention::Gqa(g)) => w.matches(g, dim),
            (AttnWeights::Mla(w), Attention::Mla(m)) => w.matches(m, dim),
            _ => false,
        }
    }

    /// The tensors the spec asks for, under `a` (`model.layers.N.self_attn.`).
    pub fn load(f: &dyn TensorSource, a: &str, spec: &Attention) -> Result<AttnWeights> {
        Ok(match spec {
            Attention::Gqa(g) => AttnWeights::Gqa(GqaWeights::load(f, a, g)?),
            Attention::Mla(m) => AttnWeights::Mla(MlaWeights::load(f, a, m)?),
        })
    }
}

/// Grouped-query attention: `q_proj [q_dim, dim]`, `k_proj` / `v_proj [kv_dim, dim]` (`v_proj` is absent when the layer
/// reuses the key projection as the value, Gemma 4), the q/k/v biases when the spec has them (all three or none), the
/// per-head `q_norm` / `k_norm` gains `[head_dim]` when it has QK-norm (both or none), and the per-head `sinks [heads]`
/// logits when it has attention sinks.
#[derive(Clone, Debug)]
pub struct GqaWeights {
    pub wq: QTensor,
    pub wk: QTensor,
    pub wv: Option<QTensor>,
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub sinks: Option<Vec<f32>>,
}

impl GqaWeights {
    pub fn load(f: &dyn TensorSource, a: &str, g: &Gqa) -> Result<GqaWeights> {
        let opt = |on: bool, name: &str| -> Result<Option<Vec<f32>>> { if on { f.floats(&format!("{a}{name}")).map(Some) } else { Ok(None) } };
        let norm = |name: &str| -> Result<Option<Vec<f32>>> {
            if g.qk_norm {
                f.floats(&format!("{a}{name}")).map(Some)
            } else if g.l2_norm {
                // Llama 4's L2 norm of q and k is an RMS norm with all gains 1 (a rotation does not change the norm, so
                // it runs before the RoPE)
                Ok(Some(ones(g.head_dim)))
            } else {
                Ok(None)
            }
        };
        Ok(GqaWeights {
            wq: f.tensor(&format!("{a}q_proj.weight"))?,
            wk: f.tensor(&format!("{a}k_proj.weight"))?,
            wv: if g.k_eq_v { None } else { Some(f.tensor(&format!("{a}v_proj.weight"))?) },
            bq: opt(g.bias, "q_proj.bias")?,
            bk: opt(g.bias, "k_proj.bias")?,
            bv: opt(g.bias, "v_proj.bias")?,
            q_norm: norm("q_norm.weight")?,
            k_norm: norm("k_norm.weight")?,
            sinks: opt(g.sinks, "sinks")?,
        })
    }

    pub fn matches(&self, g: &Gqa, dim: usize) -> bool {
        let n = |v: &Option<Vec<f32>>, len: usize| v.as_ref().is_none_or(|v| v.len() == len);
        shape(&self.wq, g.q_dim(), dim)
            && shape(&self.wk, g.kv_dim(), dim)
            && (if g.k_eq_v { self.wv.is_none() } else { self.wv.as_ref().is_some_and(|w| shape(w, g.kv_dim(), dim)) })
            && g.bias == self.bq.is_some()
            && g.bias == self.bk.is_some()
            && g.bias == self.bv.is_some()
            && n(&self.bq, g.q_dim())
            && n(&self.bk, g.kv_dim())
            && n(&self.bv, g.kv_dim())
            && (g.qk_norm || g.l2_norm) == self.q_norm.is_some()
            && (g.qk_norm || g.l2_norm) == self.k_norm.is_some()
            && n(&self.q_norm, g.head_dim)
            && n(&self.k_norm, g.head_dim)
            && g.sinks == self.sinks.is_some()
            && n(&self.sinks, g.heads)
    }

    pub fn max_cols(&self) -> usize {
        self.wq.cols().max(self.wk.cols()).max(self.wv.as_ref().map_or(0, QTensor::cols))
    }
}

/// The query projection of latent attention: one matrix, or the low-rank pair with a norm in between
/// (`q_lora_rank > 0`): `q_a_proj [q_lora, dim]`, `q_a_layernorm [q_lora]`, `q_b_proj [heads*qk, q_lora]`.
#[derive(Clone, Debug)]
pub enum MlaQuery {
    Proj(QTensor),
    Lora { a: QTensor, norm: Vec<f32>, b: QTensor },
}

impl MlaQuery {
    pub fn max_cols(&self) -> usize {
        match self {
            MlaQuery::Proj(w) => w.cols(),
            MlaQuery::Lora { a, b, .. } => a.cols().max(b.cols()),
        }
    }
}

/// DeepSeek Multi-head Latent Attention. `kv_a_proj_with_mqa [kv_lora + rope, dim]` is split by the converter into
/// `kv_a` (the first `kv_lora` rows) and `k_pe` (the last `rope` rows), so that both outputs are contiguous per token and
/// the latent can be normalized in place.
///
/// `kv_b`: `kv_b_proj [heads*(nope+v), kv_lora]`: per head, `nope` key rows then `v` value rows. The backends never
/// multiply by it directly: its two halves are absorbed into the query and applied after the softmax
/// ([`MlaWeights::kv_b_keys`], [`MlaWeights::kv_b_values`]), which is what lets the cache hold the latent. `k_b`, `v_b`:
/// `None` for a checkpoint; a GGUF written since llama.cpp's MLA absorption stores `kv_b_proj` already split (and the key
/// half transposed) as `attn_k_b` `[heads * kv_lora, nope]` and `attn_v_b` `[heads * v, kv_lora]`; then `kv_b` is `None`.
#[derive(Clone, Debug)]
pub struct MlaWeights {
    pub query: MlaQuery,
    pub kv_a: QTensor,
    pub k_pe: QTensor,
    pub kv_a_layernorm: Vec<f32>,
    pub kv_b: Option<QTensor>,
    pub k_b: Option<QTensor>,
    pub v_b: Option<QTensor>,
}

impl MlaWeights {
    pub fn load(f: &dyn TensorSource, a: &str, m: &Mla) -> Result<MlaWeights> {
        let query = if m.q_lora_rank > 0 {
            MlaQuery::Lora {
                a: f.tensor(&format!("{a}q_a_proj.weight"))?,
                norm: f.floats(&format!("{a}q_a_layernorm.weight"))?,
                b: f.tensor(&format!("{a}q_b_proj.weight"))?,
            }
        } else {
            MlaQuery::Proj(f.tensor(&format!("{a}q_proj.weight"))?)
        };
        let split = !f.has(&format!("{a}kv_b_proj.weight")) && f.has(&format!("{a}k_b_proj.weight"));
        Ok(MlaWeights {
            query,
            kv_a: f.tensor(&format!("{a}kv_a_latent.weight"))?,
            k_pe: f.tensor(&format!("{a}k_pe_proj.weight"))?,
            kv_a_layernorm: f.floats(&format!("{a}kv_a_layernorm.weight"))?,
            kv_b: if split { None } else { Some(f.tensor(&format!("{a}kv_b_proj.weight"))?) },
            k_b: if split { Some(f.tensor(&format!("{a}k_b_proj.weight"))?) } else { None },
            v_b: if split { Some(f.tensor(&format!("{a}v_b_proj.weight"))?) } else { None },
        })
    }

    pub fn matches(&self, m: &Mla, dim: usize) -> bool {
        let h = m.heads;
        let q = match &self.query {
            MlaQuery::Proj(w) => m.q_lora_rank == 0 && shape(w, h * m.qk_dim(), dim),
            MlaQuery::Lora { a, norm, b } => {
                m.q_lora_rank > 0 && shape(a, m.q_lora_rank, dim) && norm.len() == m.q_lora_rank && shape(b, h * m.qk_dim(), m.q_lora_rank)
            }
        };
        let kv = match (&self.kv_b, &self.k_b, &self.v_b) {
            (Some(b), _, _) => shape(b, h * (m.nope + m.v_dim), m.kv_lora_rank),
            (None, Some(kb), Some(vb)) => shape(kb, h * m.kv_lora_rank, m.nope) && shape(vb, h * m.v_dim, m.kv_lora_rank),
            _ => false,
        };
        q && shape(&self.kv_a, m.kv_lora_rank, dim) && shape(&self.k_pe, m.rope, dim) && self.kv_a_layernorm.len() == m.kv_lora_rank && kv
    }

    pub fn max_cols(&self) -> usize {
        let b = match &self.kv_b {
            Some(b) => b.cols(),
            None => self.k_b.as_ref().map_or(0, QTensor::cols).max(self.v_b.as_ref().map_or(0, QTensor::cols)),
        };
        self.query.max_cols().max(self.kv_a.cols()).max(self.k_pe.cols()).max(b)
    }

    /// The key half of `kv_b` dequantized to f32, `W_kb_k[h] [nope, kv_lora]` for every head: laid out
    /// `[heads][nope][kv_lora]` as stored, or `[heads][kv_lora][nope]` when `transposed`. Absorbed into the query:
    /// `q_abs[h] = W_kb_k[h]^T q_nope[h]` is `kv_lora` wide and is dotted with the cached latent directly.
    pub fn kv_b_keys(&self, m: &Mla, transposed: bool) -> Vec<f32> {
        self.half(m, 0, m.nope, transposed)
    }

    /// The value half of `kv_b`, `W_kb_v[h] [v, kv_lora]` per head: `[heads][v][kv_lora]` as stored or
    /// `[heads][kv_lora][v]` when `transposed`. Applied after the softmax to the attention-weighted latent.
    pub fn kv_b_values(&self, m: &Mla, transposed: bool) -> Vec<f32> {
        self.half(m, m.nope, m.v_dim, transposed)
    }

    /// The key (`keys`) or value half from the split tensors of a GGUF. `k_b` is `[heads][kvl][nope]`, which is the
    /// `transposed` key layout; `v_b` is `[heads][v][kvl]`, the plain value layout; the other layout of each is a
    /// transposition of every head's block.
    fn split_half(&self, m: &Mla, keys: bool, transposed: bool) -> Vec<f32> {
        let kvl = m.kv_lora_rank;
        let t = if keys { self.k_b.as_ref() } else { self.v_b.as_ref() }.expect("split tensors");
        let width = if keys { m.nope } else { m.v_dim }; // columns of t
        let rows_per_head = if keys { kvl } else { width }; // rows of t per head
        let as_stored = keys == transposed; // k: transposed layout is the stored one; v: the plain one
        let mut out = vec![0f32; m.heads * width * kvl];
        let mut row = vec![0f32; t.cols()];
        for h in 0..m.heads {
            let base = h * width * kvl;
            for r in 0..rows_per_head {
                t.dequantize_row(h * rows_per_head + r, &mut row);
                if as_stored {
                    out[base + r * t.cols()..base + (r + 1) * t.cols()].copy_from_slice(&row);
                } else {
                    for j in 0..t.cols() {
                        out[base + j * rows_per_head + r] = row[j];
                    }
                }
            }
        }
        out
    }

    /// Rows `[first, first + count)` of every head's `nope + v` block of `kv_b`, optionally transposed per head.
    fn half(&self, m: &Mla, first: usize, count: usize, transposed: bool) -> Vec<f32> {
        let Some(kv_b) = &self.kv_b else { return self.split_half(m, first == 0, transposed) };
        let kvl = m.kv_lora_rank;
        let block = m.nope + m.v_dim;
        let mut out = vec![0f32; m.heads * count * kvl];
        let mut row = vec![0f32; kvl];
        for h in 0..m.heads {
            let base = h * count * kvl;
            for r in 0..count {
                kv_b.dequantize_row(h * block + first + r, &mut row);
                if transposed {
                    for j in 0..kvl {
                        out[base + j * count + r] = row[j];
                    }
                } else {
                    out[base + r * kvl..base + (r + 1) * kvl].copy_from_slice(&row);
                }
            }
        }
        out
    }
}

// ------------------------------------------------------------------ feed-forward

/// The feed-forward tensors of one decoder layer.
#[derive(Clone, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum MlpWeights {
    Dense(DenseWeights),
    Moe(MoeWeights),
}

impl MlpWeights {
    pub fn max_cols(&self) -> usize {
        match self {
            MlpWeights::Dense(d) => d.max_cols(),
            MlpWeights::Moe(m) => m.max_cols(),
        }
    }

    /// True if every tensor has the shape `spec` implies for a model of width `dim`.
    pub fn matches(&self, spec: &Mlp, dim: usize) -> bool {
        match (self, spec) {
            (MlpWeights::Dense(w), Mlp::Dense(d)) => w.matches(d, dim),
            (MlpWeights::Moe(w), Mlp::Moe(m)) => w.matches(m, dim),
            _ => false,
        }
    }

    /// The tensors the spec asks for, under `p` (`model.layers.N.`).
    pub fn load(f: &dyn TensorSource, p: &str, spec: &Mlp) -> Result<MlpWeights> {
        Ok(match spec {
            Mlp::Dense(_) => MlpWeights::Dense(DenseWeights { gate_up: f.tensor(&format!("{p}mlp.gate_up"))?, down: f.tensor(&format!("{p}mlp.down_proj.weight"))? }),
            Mlp::Moe(m) => MlpWeights::Moe(MoeWeights::load(f, p, m)?),
        })
    }
}

/// A dense gated MLP: `gate_up` rows `[0, hidden)` are gate_proj, rows `[hidden, 2*hidden)` are up_proj; `down [dim, hidden]`.
#[derive(Clone, Debug)]
pub struct DenseWeights {
    pub gate_up: QTensor,
    pub down: QTensor,
}

impl DenseWeights {
    pub fn matches(&self, d: &Dense, dim: usize) -> bool {
        shape(&self.gate_up, if d.act.gated() { 2 } else { 1 } * d.hidden, dim) && shape(&self.down, dim, d.hidden)
    }

    pub fn max_cols(&self) -> usize {
        self.gate_up.cols().max(self.down.cols())
    }
}

/// A mixture of experts, all experts stacked: expert `e`'s gate/up is rows `[e*2*moe_dim, (e+1)*2*moe_dim)` of
/// `exp_gate_up` (gate first, then up), its down rows `[e*dim, (e+1)*dim)` of `exp_down` (cols = `moe_dim`).
///
/// `router` is `[experts x dim]`, f32; `router_bias`: DeepSeek-V3 `e_score_correction_bias [experts]` (a selection bias),
/// or the linear bias of a `TopLogits` router, else `None`; `shared`: DeepSeek's shared experts as one dense SwiGLU;
/// `gate_up_bias` (gpt-oss): `[experts * 2 * moe_dim]` f32, gate then up per expert; `down_bias`: `[experts * dim]` f32.
#[derive(Clone, Debug)]
pub struct MoeWeights {
    pub router: Vec<f32>,
    pub router_bias: Option<Vec<f32>>,
    pub exp_gate_up: QTensor,
    pub exp_down: QTensor,
    pub shared: Option<DenseWeights>,
    pub gate_up_bias: Option<Vec<f32>>,
    pub down_bias: Option<Vec<f32>>,
}

impl MoeWeights {
    pub fn load(f: &dyn TensorSource, p: &str, m: &Moe) -> Result<MoeWeights> {
        let bias = has_router_bias(m);
        let shared = if m.shared.is_some() {
            Some(DenseWeights { gate_up: f.tensor(&format!("{p}mlp.shared.gate_up"))?, down: f.tensor(&format!("{p}mlp.shared.down"))? })
        } else {
            None
        };
        // an MXFP4 checkpoint keeps the gate and the up experts apart (the GGUF kernels read them as two views)
        let gate_up = if f.has(&format!("{p}mlp.experts.gate_up")) {
            f.tensor(&format!("{p}mlp.experts.gate_up"))?
        } else {
            QTensor::split(f.tensor(&format!("{p}mlp.experts.gate"))?, f.tensor(&format!("{p}mlp.experts.up"))?, m.moe_dim)?
        };
        let eb = m.spec.bias;
        Ok(MoeWeights {
            router: f.floats(&format!("{p}mlp.router"))?,
            router_bias: if bias { Some(f.floats(&format!("{p}mlp.router_bias"))?) } else { None },
            exp_gate_up: gate_up,
            exp_down: f.tensor(&format!("{p}mlp.experts.down"))?,
            shared,
            gate_up_bias: if eb { Some(f.floats(&format!("{p}mlp.experts.gate_up_bias"))?) } else { None },
            down_bias: if eb { Some(f.floats(&format!("{p}mlp.experts.down_bias"))?) } else { None },
        })
    }

    pub fn matches(&self, m: &Moe, dim: usize) -> bool {
        let bias = has_router_bias(m);
        let eb = m.spec.bias;
        self.router.len() == m.experts * dim
            && shape(&self.exp_gate_up, m.experts * 2 * m.moe_dim, dim)
            && shape(&self.exp_down, m.experts * dim, m.moe_dim)
            && (match (&m.shared, &self.shared) {
                (None, None) => true,
                (Some(s), Some(w)) => w.matches(s, dim),
                _ => false,
            })
            && (if bias { self.router_bias.as_ref().is_some_and(|b| b.len() == m.experts) } else { self.router_bias.is_none() })
            && (if eb {
                self.gate_up_bias.as_ref().is_some_and(|b| b.len() == m.experts * 2 * m.moe_dim) && self.down_bias.as_ref().is_some_and(|b| b.len() == m.experts * dim)
            } else {
                self.gate_up_bias.is_none() && self.down_bias.is_none()
            })
    }

    pub fn max_cols(&self) -> usize {
        let m = self.exp_gate_up.cols().max(self.exp_down.cols());
        self.shared.as_ref().map_or(m, |s| m.max(s.max_cols()))
    }
}

/// Whether the router has a bias vector: DeepSeek-V3's correction bias or the linear bias of a top-logits router.
pub fn has_router_bias(m: &Moe) -> bool {
    match &m.router {
        Router::DeepSeek(r) => r.has_bias(),
        Router::TopLogits { bias, .. } => *bias,
        Router::Softmax => false,
    }
}

// ------------------------------------------------------------------ decoder layer

/// The tensors of one decoder layer: the norms, the attention projections, `o_proj` and the feed-forward block.
///
/// `ffn_norm` is the norm before the MLP (`Norms::ffn_norm`); `post_attn_norm` / `post_mlp_norm` are `None` unless the
/// layer's norms are a sandwich; `wo` is `o_proj [dim, attn.out_dim()]`; `bo` the `o_proj.bias [dim]` when the attention
/// spec has `out_bias`; `layer_scalar` multiplies the layer's output (Gemma 4's `layer_scalar`), 1 when absent.
#[derive(Clone, Debug)]
pub struct DecoderLayer {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub post_attn_norm: Option<Vec<f32>>,
    pub post_mlp_norm: Option<Vec<f32>>,
    pub attn: AttnWeights,
    pub wo: QTensor,
    pub bo: Option<Vec<f32>>,
    pub mlp: MlpWeights,
    pub layer_scalar: f32,
}

impl DecoderLayer {
    pub fn load(f: &dyn TensorSource, p: &str, s: &LayerSpec) -> Result<DecoderLayer> {
        let n: Norms = s.norms;
        let post = |name: Option<&str>| -> Result<Option<Vec<f32>>> {
            match name {
                Some(name) if n.post() => f.floats(&format!("{p}{name}.weight")).map(Some),
                _ => Ok(None),
            }
        };
        let scalar_name = format!("{p}layer_scalar");
        Ok(DecoderLayer {
            attn_norm: f.floats(&format!("{p}input_layernorm.weight"))?,
            ffn_norm: f.floats(&format!("{p}{}.weight", n.ffn_norm()))?,
            post_attn_norm: post(n.post_attn_norm())?,
            post_mlp_norm: post(n.post_mlp_norm())?,
            attn: AttnWeights::load(f, &format!("{p}self_attn."), &s.attn)?,
            wo: f.tensor(&format!("{p}self_attn.o_proj.weight"))?,
            bo: if s.attn.out_bias() { Some(f.floats(&format!("{p}self_attn.o_proj.bias"))?) } else { None },
            mlp: MlpWeights::load(f, p, &s.mlp)?,
            layer_scalar: if f.has(&scalar_name) { f.floats(&scalar_name)?.first().copied().ok_or_else(|| Error::invalid(format!("{scalar_name} is empty")))? } else { 1.0 },
        })
    }

    /// Every shape a backend relies on: a mismatch here would otherwise surface as a silent out-of-bounds read.
    pub fn matches(&self, s: &LayerSpec, dim: usize) -> bool {
        let post = s.norms.post();
        self.attn_norm.len() == dim
            && self.ffn_norm.len() == dim
            && post == self.post_attn_norm.is_some()
            && post == self.post_mlp_norm.is_some()
            && self.post_attn_norm.as_ref().is_none_or(|v| v.len() == dim)
            && self.post_mlp_norm.as_ref().is_none_or(|v| v.len() == dim)
            && self.attn.matches(&s.attn, dim)
            && shape(&self.wo, dim, s.attn.out_dim())
            && s.attn.out_bias() == self.bo.is_some()
            && self.bo.as_ref().is_none_or(|b| b.len() == dim)
            && self.mlp.matches(&s.mlp, dim)
            && self.layer_scalar.is_finite()
    }

    /// The grouped-query projections; `None` if this is a latent-attention layer.
    pub fn gqa(&self) -> Option<&GqaWeights> {
        match &self.attn {
            AttnWeights::Gqa(g) => Some(g),
            AttnWeights::Mla(_) => None,
        }
    }

    /// The latent-attention projections; `None` if this is a grouped-query layer.
    pub fn mla(&self) -> Option<&MlaWeights> {
        match &self.attn {
            AttnWeights::Mla(m) => Some(m),
            AttnWeights::Gqa(_) => None,
        }
    }

    pub fn max_cols(&self) -> usize {
        self.attn.max_cols().max(self.wo.cols()).max(self.mlp.max_cols())
    }
}

// ------------------------------------------------------------------ Mamba

/// Weights of one Mamba block (`backbone.layers.N`). Projections that read `d_model` or `d_inner` features are
/// quantized; everything with an awkward width (`dt_proj` has `dt_rank` columns), the small per-channel tensors and the
/// norm stay f32. `in_proj [2*d_inner, d_model]`: rows `[0, d_inner)` are the conv/SSM branch x, the rest the gate z;
/// `conv [d_inner, d_conv]` channel-major, tap `k` sees input `t-(d_conv-1)+k`; `x_proj [dt_rank + 2*d_state, d_inner]`
/// rows are dt, B, C; `dt_proj [d_inner, dt_rank]`; `a = -exp(A_log) [d_inner, d_state]`; `d [d_inner]`.
#[derive(Clone, Debug)]
pub struct MambaLayer {
    pub norm: Vec<f32>,
    pub in_proj: QTensor,
    pub conv: Vec<f32>,
    pub conv_bias: Vec<f32>,
    pub x_proj: QTensor,
    pub dt_proj: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub a: Vec<f32>,
    pub d: Vec<f32>,
    pub out_proj: QTensor,
}

impl MambaLayer {
    pub fn load(f: &dyn TensorSource, p: &str, m: &MambaArch) -> Result<MambaLayer> {
        let q = format!("{p}mixer.");
        let bias_name = format!("{q}conv1d.bias");
        let l = MambaLayer {
            norm: f.floats(&format!("{p}norm.weight"))?,
            in_proj: f.tensor(&format!("{q}in_proj.weight"))?,
            conv: f.floats(&format!("{q}conv1d.weight"))?,
            conv_bias: if f.has(&bias_name) { f.floats(&bias_name)? } else { vec![0.0; m.d_inner] },
            x_proj: f.tensor(&format!("{q}x_proj.weight"))?,
            dt_proj: f.floats(&format!("{q}dt_proj.weight"))?,
            dt_bias: f.floats(&format!("{q}dt_proj.bias"))?,
            a: f.floats(&format!("{q}A"))?,
            d: f.floats(&format!("{q}D"))?,
            out_proj: f.tensor(&format!("{q}out_proj.weight"))?,
        };
        if !l.matches(m) {
            return Err(Error::invalid(format!("{p} weight shapes do not match config {}{STALE_HINT}", m.core.description)));
        }
        Ok(l)
    }

    pub fn matches(&self, m: &MambaArch) -> bool {
        let dim = m.core.dim;
        self.norm.len() == dim
            && shape(&self.in_proj, 2 * m.d_inner, dim)
            && self.conv.len() == m.d_inner * m.d_conv
            && self.conv_bias.len() == m.d_inner
            && shape(&self.x_proj, m.dt_rank + 2 * m.d_state, m.d_inner)
            && self.dt_proj.len() == m.d_inner * m.dt_rank
            && self.dt_bias.len() == m.d_inner
            && self.a.len() == m.d_inner * m.d_state
            && self.d.len() == m.d_inner
            && shape(&self.out_proj, dim, m.d_inner)
    }

    pub fn max_cols(&self) -> usize {
        self.in_proj.cols().max(self.x_proj.cols()).max(self.out_proj.cols())
    }
}

// ------------------------------------------------------------------ hybrids

/// The token mixer of a [`HybridLayer`].
#[derive(Clone, Debug)]
pub enum HybridMixer {
    /// Grouped-query attention: the projections and `o_proj [dim, q_dim]`.
    Attn { gqa: GqaWeights, wo: QTensor },
    /// Mamba-2: `in_proj [proj_dim, dim]` rows `[z | x | B | C | dt]`, depthwise conv `[conv_dim, conv_kernel]`
    /// channel-major, `conv_bias [conv_dim]` (zeros when the checkpoint has none), `dt_bias [heads]`,
    /// `a = -exp(A_log) [heads]`, skip `d [heads]`, the gated RMSNorm's gain `norm [d_inner]`, `out_proj [dim, d_inner]`.
    M2 { in_proj: QTensor, conv: Vec<f32>, conv_bias: Vec<f32>, dt_bias: Vec<f32>, a: Vec<f32>, d: Vec<f32>, norm: Vec<f32>, out_proj: QTensor },
    /// Mamba-1 weights (as [`MambaLayer`]) with Jamba's norms of dt (`[dt_rank]`), B and C (`[state]`).
    M1 {
        in_proj: QTensor,
        conv: Vec<f32>,
        conv_bias: Vec<f32>,
        x_proj: QTensor,
        dt_proj: Vec<f32>,
        dt_bias: Vec<f32>,
        a: Vec<f32>,
        d: Vec<f32>,
        out_proj: QTensor,
        dt_norm: Vec<f32>,
        b_norm: Vec<f32>,
        c_norm: Vec<f32>,
    },
}

impl HybridMixer {
    pub fn max_cols(&self) -> usize {
        match self {
            HybridMixer::Attn { gqa, wo } => gqa.max_cols().max(wo.cols()),
            HybridMixer::M2 { in_proj, out_proj, .. } => in_proj.cols().max(out_proj.cols()),
            HybridMixer::M1 { in_proj, x_proj, out_proj, .. } => in_proj.cols().max(x_proj.cols()).max(out_proj.cols()),
        }
    }
}

/// The tensors of one [`HybridArch`] layer under the names the converter writes (`model.layers.N.`): `norm1`
/// `input_layernorm [dim]` (before the mixer; before the feed-forward block of a layer without mixer), `norm2`
/// `post_attention_layernorm [dim]` (before the feed-forward block of a layer that has a mixer, else `None`), the
/// mixer (`None` for a feed-forward-only layer) and the feed-forward block.
#[derive(Clone, Debug)]
pub struct HybridLayer {
    pub norm1: Vec<f32>,
    pub norm2: Option<Vec<f32>>,
    pub mixer: Option<HybridMixer>,
    pub mlp: Option<MlpWeights>,
}

impl HybridLayer {
    pub fn load(f: &dyn TensorSource, p: &str, arch: &HybridArch, l: usize) -> Result<HybridLayer> {
        let spec = &arch.layers[l];
        let fl = |n: &str| f.floats(n);
        let mixer = match spec.mixer {
            HMixer::Attention => {
                let g = arch.attention.as_ref().ok_or_else(|| Error::invalid("hybrid attention layer without an attention shape"))?;
                Some(HybridMixer::Attn { gqa: GqaWeights::load(f, &format!("{p}self_attn."), g)?, wo: f.tensor(&format!("{p}self_attn.o_proj.weight"))? })
            }
            HMixer::Mamba2 => {
                let q = format!("{p}mixer.");
                Some(HybridMixer::M2 {
                    in_proj: f.tensor(&format!("{q}in_proj.weight"))?,
                    conv: fl(&format!("{q}conv1d.weight"))?,
                    conv_bias: fl(&format!("{q}conv1d.bias"))?,
                    dt_bias: fl(&format!("{q}dt_bias"))?,
                    a: fl(&format!("{q}A"))?,
                    d: fl(&format!("{q}D"))?,
                    norm: fl(&format!("{q}norm.weight"))?,
                    out_proj: f.tensor(&format!("{q}out_proj.weight"))?,
                })
            }
            HMixer::Mamba1 => {
                let q = format!("{p}mixer.");
                Some(HybridMixer::M1 {
                    in_proj: f.tensor(&format!("{q}in_proj.weight"))?,
                    conv: fl(&format!("{q}conv1d.weight"))?,
                    conv_bias: fl(&format!("{q}conv1d.bias"))?,
                    x_proj: f.tensor(&format!("{q}x_proj.weight"))?,
                    dt_proj: fl(&format!("{q}dt_proj.weight"))?,
                    dt_bias: fl(&format!("{q}dt_proj.bias"))?,
                    a: fl(&format!("{q}A"))?,
                    d: fl(&format!("{q}D"))?,
                    out_proj: f.tensor(&format!("{q}out_proj.weight"))?,
                    dt_norm: fl(&format!("{q}dt_norm.weight"))?,
                    b_norm: fl(&format!("{q}b_norm.weight"))?,
                    c_norm: fl(&format!("{q}c_norm.weight"))?,
                })
            }
            HMixer::None => None,
        };
        let layer = HybridLayer {
            norm1: fl(&format!("{p}input_layernorm.weight"))?,
            norm2: if mixer.is_some() && spec.ffn.is_some() { Some(fl(&format!("{p}post_attention_layernorm.weight"))?) } else { None },
            mixer,
            mlp: match &spec.ffn {
                Some(m) => Some(MlpWeights::load(f, p, m)?),
                None => None,
            },
        };
        if !layer.matches(arch, l) {
            return Err(Error::invalid(format!("layer {l} weight shapes do not match config {}{STALE_HINT}", arch.core.description)));
        }
        Ok(layer)
    }

    /// Every shape a backend relies on.
    pub fn matches(&self, arch: &HybridArch, l: usize) -> bool {
        let spec = &arch.layers[l];
        let dim = arch.core.dim;
        let norms_ok = self.norm1.len() == dim
            && (if self.mixer.is_some() && spec.ffn.is_some() { self.norm2.as_ref().is_some_and(|n| n.len() == dim) } else { self.norm2.is_none() });
        let mlp_ok = match (&spec.ffn, &self.mlp) {
            (None, None) => true,
            (Some(s), Some(w)) => w.matches(s, dim),
            _ => false,
        };
        if !(norms_ok && mlp_ok) {
            return false;
        }
        match (&self.mixer, spec.mixer) {
            (None, m) => m == HMixer::None,
            (Some(HybridMixer::Attn { gqa, wo }), HMixer::Attention) => {
                arch.attention.as_ref().is_some_and(|a| gqa.matches(a, dim) && shape(wo, dim, a.q_dim()))
            }
            (Some(HybridMixer::M2 { in_proj, conv, conv_bias, dt_bias, a, d, norm, out_proj }), HMixer::Mamba2) => arch.mamba2.as_ref().is_some_and(|s| {
                shape(in_proj, s.proj_dim(), dim)
                    && conv.len() == s.conv_dim() * s.conv_kernel
                    && conv_bias.len() == s.conv_dim()
                    && dt_bias.len() == s.heads
                    && a.len() == s.heads
                    && d.len() == s.heads
                    && norm.len() == s.d_inner()
                    && shape(out_proj, dim, s.d_inner())
            }),
            (Some(HybridMixer::M1 { in_proj, conv, conv_bias, x_proj, dt_proj, dt_bias, a, d, out_proj, dt_norm, b_norm, c_norm }), HMixer::Mamba1) => {
                arch.mamba1.as_ref().is_some_and(|s| {
                    shape(in_proj, 2 * s.d_inner, dim)
                        && conv.len() == s.d_inner * s.conv_kernel
                        && conv_bias.len() == s.d_inner
                        && shape(x_proj, s.dt_rank + 2 * s.state, s.d_inner)
                        && dt_proj.len() == s.d_inner * s.dt_rank
                        && dt_bias.len() == s.d_inner
                        && a.len() == s.d_inner * s.state
                        && d.len() == s.d_inner
                        && shape(out_proj, dim, s.d_inner)
                        && dt_norm.len() == s.dt_rank
                        && b_norm.len() == s.state
                        && c_norm.len() == s.state
                })
            }
            _ => false,
        }
    }

    pub fn max_cols(&self) -> usize {
        self.mixer.as_ref().map_or(0, HybridMixer::max_cols).max(self.mlp.as_ref().map_or(0, MlpWeights::max_cols))
    }
}

// ------------------------------------------------------------------ Qwen3-Next

/// Gated DeltaNet weights. `in_proj [proj_dim, dim]`: the checkpoint's `in_proj_qkvz` and `in_proj_ba`, whose rows are
/// grouped per key head, reordered into `[q (all heads) | k | v | z | b | a]`, so that the first `conv_dim` outputs are
/// the conv channels in order; `conv [conv_dim, conv_kernel]` channel-major (no bias); `a = -exp(A_log)` and `dt_bias` per
/// value head; `norm [value_dim]` the gated RMSNorm's gain, applied as is (not zero-centred); `out_proj [dim,
/// value_width]`. `z`, `ba` are `None` for the fused layout above. A GGUF file stores the projections separately, and
/// keeps the tiny b / a one in floats: then `in_proj` is `[conv_dim, dim]` (q, k, v only), `z` is `[value_width, dim]` and
/// `ba` is `[2 * value_heads, dim]`, rows `[b (all heads) | a]`.
#[derive(Clone, Debug)]
pub struct DeltaNetWeights {
    pub in_proj: QTensor,
    pub conv: Vec<f32>,
    pub a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm: Vec<f32>,
    pub out_proj: QTensor,
    pub z: Option<QTensor>,
    pub ba: Option<QTensor>,
}

impl DeltaNetWeights {
    /// The constructor's check of the Java record: `z` and `ba` are both set or both absent.
    pub fn new(in_proj: QTensor, conv: Vec<f32>, a: Vec<f32>, dt_bias: Vec<f32>, norm: Vec<f32>, out_proj: QTensor, z: Option<QTensor>, ba: Option<QTensor>) -> Result<DeltaNetWeights> {
        if z.is_some() != ba.is_some() {
            return Err(Error::invalid("z and ba are both set or both null"));
        }
        Ok(DeltaNetWeights { in_proj, conv, a, dt_bias, norm, out_proj, z, ba })
    }

    /// True if the projections are separate tensors (`z`, `ba`) rather than one fused matrix.
    pub fn split(&self) -> bool {
        self.z.is_some()
    }
}

/// The token mixer of a [`Qwen3NextLayer`].
#[derive(Clone, Debug)]
pub enum Qwen3NextMixer {
    DeltaNet(DeltaNetWeights),
    /// Gated full attention: q/k/v with the per-head norms, the output gate (the second half of every head of the
    /// checkpoint's `q_proj`, split off by the converter) and `o_proj`.
    GatedAttention { gqa: GqaWeights, gate: QTensor, wo: QTensor },
}

impl Qwen3NextMixer {
    pub fn max_cols(&self) -> usize {
        match self {
            Qwen3NextMixer::DeltaNet(d) => d.in_proj.cols().max(d.out_proj.cols()),
            Qwen3NextMixer::GatedAttention { gqa, gate, wo } => gqa.max_cols().max(gate.cols()).max(wo.cols()),
        }
    }
}

/// The tensors of one Qwen3-Next layer under the names the converter writes (`model.layers.N.`): the two norms (with the
/// zero-centred `1 + w` folded in), the mixer and the MLP; `shared_gate` is `mlp.shared_expert_gate [dim]`: the shared
/// expert's output is scaled by `sigmoid(shared_gate . x)`; `None` for a dense layer.
#[derive(Clone, Debug)]
pub struct Qwen3NextLayer {
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub mixer: Qwen3NextMixer,
    pub mlp: MlpWeights,
    pub shared_gate: Option<Vec<f32>>,
}

impl Qwen3NextLayer {
    pub fn load(f: &dyn TensorSource, p: &str, arch: &Qwen3NextArch, l: usize) -> Result<Qwen3NextLayer> {
        let mixer = if arch.is_full(l) {
            let a = format!("{p}self_attn.");
            Qwen3NextMixer::GatedAttention { gqa: GqaWeights::load(f, &a, &arch.attention)?, gate: f.tensor(&format!("{a}q_gate"))?, wo: f.tensor(&format!("{a}o_proj.weight"))? }
        } else {
            let q = format!("{p}linear_attn.");
            let has_z = f.has(&format!("{q}in_proj_z"));
            Qwen3NextMixer::DeltaNet(DeltaNetWeights::new(
                f.tensor(&format!("{q}in_proj"))?,
                f.floats(&format!("{q}conv1d.weight"))?,
                f.floats(&format!("{q}A"))?,
                f.floats(&format!("{q}dt_bias"))?,
                f.floats(&format!("{q}norm.weight"))?,
                f.tensor(&format!("{q}out_proj.weight"))?,
                if has_z { Some(f.tensor(&format!("{q}in_proj_z"))?) } else { None },
                if has_z { Some(f.tensor(&format!("{q}in_proj_ba"))?) } else { None },
            )?)
        };
        let spec = &arch.mlps[l];
        let layer = Qwen3NextLayer {
            attn_norm: f.floats(&format!("{p}input_layernorm.weight"))?,
            ffn_norm: f.floats(&format!("{p}post_attention_layernorm.weight"))?,
            mixer,
            mlp: MlpWeights::load(f, p, spec)?,
            shared_gate: if matches!(spec, Mlp::Moe(_)) { Some(f.floats(&format!("{p}mlp.shared_gate"))?) } else { None },
        };
        if !layer.matches_spec(arch, arch.is_full(l), spec) {
            return Err(Error::invalid(format!("layer {l} weight shapes do not match config {}{STALE_HINT}", arch.core.description)));
        }
        Ok(layer)
    }

    /// The multi-token-prediction block of a Qwen3.5 GGUF (`blk.<layers>.*`): a full-attention layer with the MLP of the
    /// model's last layer, under `model.layers.<layers>.` like any layer.
    pub fn load_mtp(f: &dyn TensorSource, p: &str, arch: &Qwen3NextArch) -> Result<Qwen3NextLayer> {
        let a = format!("{p}self_attn.");
        let mixer = Qwen3NextMixer::GatedAttention { gqa: GqaWeights::load(f, &a, &arch.attention)?, gate: f.tensor(&format!("{a}q_gate"))?, wo: f.tensor(&format!("{a}o_proj.weight"))? };
        let spec = arch.mlps.last().ok_or_else(|| Error::invalid("a Qwen3-Next model without layers"))?;
        let layer = Qwen3NextLayer {
            attn_norm: f.floats(&format!("{p}input_layernorm.weight"))?,
            ffn_norm: f.floats(&format!("{p}post_attention_layernorm.weight"))?,
            mixer,
            mlp: MlpWeights::load(f, p, spec)?,
            shared_gate: if matches!(spec, Mlp::Moe(_)) { Some(f.floats(&format!("{p}mlp.shared_gate"))?) } else { None },
        };
        if !layer.matches_spec(arch, true, spec) {
            return Err(Error::invalid(format!("the multi-token-prediction layer's weight shapes do not match config {}{STALE_HINT}", arch.core.description)));
        }
        Ok(layer)
    }

    /// Every shape a backend relies on, for layer `l`.
    pub fn matches(&self, arch: &Qwen3NextArch, l: usize) -> bool {
        self.matches_spec(arch, arch.is_full(l), &arch.mlps[l])
    }

    fn matches_spec(&self, arch: &Qwen3NextArch, full: bool, mlp_spec: &Mlp) -> bool {
        let dim = arch.core.dim;
        let ok = self.attn_norm.len() == dim
            && self.ffn_norm.len() == dim
            && self.mlp.matches(mlp_spec, dim)
            && (if matches!(mlp_spec, Mlp::Moe(_)) { self.shared_gate.as_ref().is_some_and(|g| g.len() == dim) } else { self.shared_gate.is_none() });
        let d = &arch.delta_net;
        ok && match &self.mixer {
            Qwen3NextMixer::GatedAttention { gqa, gate, wo } => {
                full && gqa.matches(&arch.attention, dim) && shape(gate, arch.attention.q_dim(), dim) && shape(wo, dim, arch.attention.q_dim())
            }
            Qwen3NextMixer::DeltaNet(n) => {
                !full
                    && shape(&n.in_proj, if n.split() { d.conv_dim() } else { d.proj_dim() }, dim)
                    && (!n.split()
                        || n.z.as_ref().is_some_and(|z| shape(z, d.value_width(), dim)) && n.ba.as_ref().is_some_and(|b| shape(b, 2 * d.value_heads, dim)))
                    && n.conv.len() == d.conv_dim() * d.conv_kernel
                    && n.a.len() == d.value_heads
                    && n.dt_bias.len() == d.value_heads
                    && n.norm.len() == d.value_dim
                    && shape(&n.out_proj, dim, d.value_width())
            }
        }
    }

    pub fn max_cols(&self) -> usize {
        self.mixer.max_cols().max(self.mlp.max_cols())
    }
}

/// The multi-token-prediction ("nextn") head of Qwen3.5 (llama.cpp: `qwen35.nextn_predict_layers = 1`, tensors
/// `blk.<layers>.nextn.*` and that block's own attention and MLP). It predicts the token *after* the one the main model
/// has just chosen, from the main model's last hidden state and the embedding of the chosen token, so the main model can
/// verify its guess together with the next position in one pass (speculative decoding, docs/10):
///
/// ```text
/// x = eh_proj . [ rmsnorm(embedding(token), enorm) ; rmsnorm(h, hnorm) ]        [2*dim] -> [dim]
/// x += gated_attention(rmsnorm(x, attn_norm))      the block's own KV cache, RoPE at the position of h
/// x += swiglu(rmsnorm(x, post_attention_norm))
/// logits = head . rmsnorm(x, shared_head_norm)
/// ```
///
/// where `h` is the main model's hidden state after its final norm at the position before the token, and head / norm /
/// embedding default to the main model's.
#[derive(Clone, Debug)]
pub struct Qwen3NextMtp {
    /// `[dim, 2*dim]`: columns `[0, dim)` read the normed token embedding, the rest the normed hidden state.
    pub eh_proj: QTensor,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    /// Gain before the head; the main model's final norm when the file has none.
    pub head_norm: Vec<f32>,
    /// `nextn.shared_head_head`; the main model's when the file has none.
    pub head: QTensor,
    /// `nextn.embed_tokens`; the main model's when the file has none.
    pub embed: QTensor,
    /// The block: gated full attention and the model's MLP.
    pub layer: Qwen3NextLayer,
}

impl Qwen3NextMtp {
    pub fn load(f: &dyn TensorSource, p: &str, arch: &Qwen3NextArch, main_embed: &QTensor, main_head: &QTensor, main_norm: &[f32]) -> Result<Qwen3NextMtp> {
        let dim = arch.core.dim;
        let eh = f.tensor(&format!("{p}nextn.eh_proj"))?;
        let enorm = f.floats(&format!("{p}nextn.enorm"))?;
        let hnorm = f.floats(&format!("{p}nextn.hnorm"))?;
        let name = |n: &str| format!("{p}nextn.{n}");
        let embed = if f.has(&name("embed_tokens")) { f.tensor(&name("embed_tokens"))? } else { main_embed.clone() };
        let head = if f.has(&name("shared_head_head")) { f.tensor(&name("shared_head_head"))? } else { main_head.clone() };
        let norm = if f.has(&name("shared_head_norm")) { f.floats(&name("shared_head_norm"))? } else { main_norm.to_vec() };
        if eh.rows() != dim || eh.cols() != 2 * dim || enorm.len() != dim || hnorm.len() != dim || norm.len() != dim || embed.cols() != dim || head.cols() != dim || head.rows() != arch.core.vocab_size {
            return Err(Error::invalid(format!("the multi-token-prediction head's shapes do not match config {}{STALE_HINT}", arch.core.description)));
        }
        Ok(Qwen3NextMtp { eh_proj: eh, enorm, hnorm, head_norm: norm, head, embed, layer: Qwen3NextLayer::load_mtp(f, p, arch)? })
    }
}
