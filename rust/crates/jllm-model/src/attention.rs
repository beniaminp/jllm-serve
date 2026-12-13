//! Port of `model/Attention.java`: the attention of one decoder layer, grouped-query ([`Gqa`]) or latent ([`Mla`]).
#![forbid(unsafe_code)]

/// The attention of one decoder layer (a sealed interface in Java).
#[derive(Clone, Debug, PartialEq)]
pub enum Attention {
    Gqa(Gqa),
    Mla(Mla),
}

/// Grouped-query attention over a per-layer key/value cache.
///
/// * `kv_heads`: key/value heads (`heads` for MHA); `window`: attention window in tokens, 0 = the full causal context;
///   `rope_table`: index into `Decoder::rope_tables` (Gemma 3 sliding layers use a second one);
/// * `qk_norm`: per-head RMSNorm on queries and keys before RoPE (Qwen3, Gemma 3); `bias`: q/k/v projections have a
///   bias (Qwen2, GLM); `out_bias`: `o_proj` has a bias too (`attention_bias` of Llama, Qwen3, Gemma);
/// * `scale`: multiplier of `q.k` before the softmax; `softcap`: `tanh(s / cap) * cap` on the scaled score, 0 = off;
/// * `sinks`: one learned logit per query head joins the softmax as an extra "key" with a zero value (gpt-oss);
/// * `chunk`: chunked attention (Llama 4): a query sees only the keys of its own chunk, `[p / chunk * chunk, p]`;
/// * `l2_norm`: parameterless RMS norm of every q / k head after the rotation (Llama 4's `use_qk_norm`);
/// * `temp_floor`, `temp_scale`: Llama 4's attention temperature tuning of the NoPE layers: the query of position `p`
///   is multiplied by `1 + temp_scale * ln(1 + floor((p + 1) / temp_floor))`; `temp_floor` 0 = off;
/// * `k_eq_v`: the value is the key projection's output (Gemma 4's full-attention layers: no `v_proj`);
/// * `v_norm`: a parameterless RMS norm on every value head, before the cache (Gemma 4).
///
/// `window`, `chunk` and `temp_floor` are Java `int`s and stay `i32`: a config can carry a negative one, which the
/// accessors treat as "off" exactly like Java's `> 0` tests.
#[derive(Clone, Debug, PartialEq)]
pub struct Gqa {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub window: i32,
    pub rope_table: usize,
    pub qk_norm: bool,
    pub bias: bool,
    pub out_bias: bool,
    pub scale: f32,
    pub softcap: f32,
    pub sinks: bool,
    pub chunk: i32,
    pub l2_norm: bool,
    pub temp_floor: i32,
    pub temp_scale: f32,
    pub k_eq_v: bool,
    pub v_norm: bool,
}

impl Gqa {
    /// The attention every family but gpt-oss, Llama 4 and Gemma 4 has (the ten-argument Java constructor).
    pub fn basic(heads: usize, kv_heads: usize, head_dim: usize, window: i32, rope_table: usize, qk_norm: bool, bias: bool, out_bias: bool, scale: f32, softcap: f32) -> Gqa {
        Gqa {
            heads,
            kv_heads,
            head_dim,
            window,
            rope_table,
            qk_norm,
            bias,
            out_bias,
            scale,
            softcap,
            sinks: false,
            chunk: 0,
            l2_norm: false,
            temp_floor: 0,
            temp_scale: 0.0,
            k_eq_v: false,
            v_norm: false,
        }
    }

    /// The keys a query at position `p` sees start at this position.
    pub fn first_key(&self, p: i64) -> i64 {
        let first = if self.window > 0 { 0.max(p + 1 - i64::from(self.window)) } else { 0 };
        if self.chunk > 0 { first.max(p / i64::from(self.chunk) * i64::from(self.chunk)) } else { first }
    }

    /// The multiplier of a query at position `p` (1 unless `temp_floor` is set).
    pub fn temp_factor(&self, p: i64) -> f32 {
        if self.temp_floor <= 0 {
            1.0
        } else {
            ((((p + 1) as f64) / f64::from(self.temp_floor)).floor().ln_1p() * f64::from(self.temp_scale) + 1.0) as f32
        }
    }

    /// True if the layer needs more than the plain causal / windowed softmax.
    pub fn special(&self) -> bool {
        self.sinks || self.chunk > 0 || self.temp_floor > 0
    }

    /// This layer as a backend of context length `ctx` sees it: a chunk or a temperature threshold that no position
    /// below `ctx` reaches changes nothing, so it is switched off and the layer keeps the fast kernels.
    pub fn for_context(&self, ctx: usize) -> Gqa {
        let ctx = ctx as i64;
        let c = if i64::from(self.chunk) >= ctx { 0 } else { self.chunk };
        let t = if i64::from(self.temp_floor) > ctx { 0 } else { self.temp_floor };
        Gqa { chunk: c, temp_floor: t, ..self.clone() }
    }

    /// Width of the projected queries of one token, `heads * head_dim`.
    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Width of the keys (and values) of one token, `kv_heads * head_dim`.
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Width of the attention output of one token (the input of `o_proj`).
    pub fn out_dim(&self) -> usize {
        self.q_dim()
    }
}

/// DeepSeek Multi-head Latent Attention (docs/14.11): the key/value of every head is expanded from one cached
/// `[c | k_pe]` latent row of `kv_lora_rank + rope` values per token.
///
/// `q_lora_rank` is 0 when the query is a single `q_proj`; `nope` the per-head key/query width that carries no
/// position; `rope` the per-head query width (and the shared key width) that is rotated; `scale` the softmax scale
/// `(nope + rope)^-0.5`, times `mscale^2` for YaRN.
#[derive(Clone, Debug, PartialEq)]
pub struct Mla {
    pub heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub nope: usize,
    pub rope: usize,
    pub v_dim: usize,
    pub rope_table: usize,
    pub scale: f32,
}

impl Mla {
    /// Per-head query / key width.
    pub fn qk_dim(&self) -> usize {
        self.nope + self.rope
    }

    /// Width of one cached latent row, `kv_lora_rank + rope`.
    pub fn latent_dim(&self) -> usize {
        self.kv_lora_rank + self.rope
    }
}

impl Attention {
    pub fn heads(&self) -> usize {
        match self {
            Attention::Gqa(g) => g.heads,
            Attention::Mla(m) => m.heads,
        }
    }

    /// Per-head query / key width: `head_dim`, or `nope + rope` for latent attention.
    pub fn head_dim(&self) -> usize {
        match self {
            Attention::Gqa(g) => g.head_dim,
            Attention::Mla(m) => m.qk_dim(),
        }
    }

    /// Width of the projected queries of one token.
    pub fn q_dim(&self) -> usize {
        match self {
            Attention::Gqa(g) => g.q_dim(),
            Attention::Mla(m) => m.heads * m.qk_dim(),
        }
    }

    /// Width of the attention output of one token (the input of `o_proj`).
    pub fn out_dim(&self) -> usize {
        match self {
            Attention::Gqa(g) => g.out_dim(),
            Attention::Mla(m) => m.heads * m.v_dim,
        }
    }

    /// Index into the decoder's rope tables of the table this layer rotates with.
    pub fn rope_table(&self) -> usize {
        match self {
            Attention::Gqa(g) => g.rope_table,
            Attention::Mla(m) => m.rope_table,
        }
    }

    /// True if `o_proj` has a bias (DeepSeek's `attention_bias` is rejected by the family, so never for latent).
    pub fn out_bias(&self) -> bool {
        match self {
            Attention::Gqa(g) => g.out_bias,
            Attention::Mla(_) => false,
        }
    }

    /// True if `o` is the same variant with the same head shape (what a backend sizes its caches from).
    pub fn same_shape(&self, o: &Attention) -> bool {
        match (self, o) {
            (Attention::Gqa(a), Attention::Gqa(b)) => a.heads == b.heads && a.kv_heads == b.kv_heads && a.head_dim == b.head_dim,
            (Attention::Mla(a), Attention::Mla(b)) => {
                a.heads == b.heads && a.q_lora_rank == b.q_lora_rank && a.kv_lora_rank == b.kv_lora_rank && a.nope == b.nope && a.rope == b.rope && a.v_dim == b.v_dim
            }
            _ => false,
        }
    }

    /// The grouped-query variant, if it is one.
    pub fn as_gqa(&self) -> Option<&Gqa> {
        match self {
            Attention::Gqa(g) => Some(g),
            Attention::Mla(_) => None,
        }
    }

    /// The latent variant, if it is one.
    pub fn as_mla(&self) -> Option<&Mla> {
        match self {
            Attention::Mla(m) => Some(m),
            Attention::Gqa(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn llama4_nope() -> Gqa {
        Gqa { chunk: 8, temp_floor: 8, temp_scale: 0.1, ..Gqa::basic(4, 2, 32, 4, 0, false, false, false, 0.25, 0.0) }
    }

    #[test]
    fn visible_keys_window_and_chunk() {
        let g = llama4_nope();
        // window 4: position 10 sees [7, 10]; chunk 8: it is in chunk [8, 15]; the stricter wins
        assert_eq!(g.first_key(10), 8);
        assert_eq!(g.first_key(9), 8);
        assert_eq!(g.first_key(2), 0);
        assert_eq!(Gqa::basic(1, 1, 8, 0, 0, false, false, false, 1.0, 0.0).first_key(100), 0);
    }

    #[test]
    fn temperature_and_context_pruning() {
        let g = llama4_nope();
        // p = 15: floor(16 / 8) = 2, 1 + 0.1 * ln(3)
        assert_eq!(g.temp_factor(15), ((3f64).ln() * f64::from(0.1f32) + 1.0) as f32);
        assert_eq!(g.temp_factor(3), 1.0);
        assert!(g.special());
        let pruned = g.for_context(8);
        assert_eq!((pruned.chunk, pruned.temp_floor), (0, 8));
        let pruned = g.for_context(4);
        assert_eq!((pruned.chunk, pruned.temp_floor), (0, 0));
        assert!(!pruned.special());
    }

    #[test]
    fn mla_widths() {
        let m = Attention::Mla(Mla { heads: 4, q_lora_rank: 0, kv_lora_rank: 16, nope: 8, rope: 4, v_dim: 6, rope_table: 0, scale: 0.1 });
        assert_eq!((m.head_dim(), m.q_dim(), m.out_dim()), (12, 48, 24));
        assert_eq!(m.as_mla().unwrap().latent_dim(), 20);
        assert!(!m.same_shape(&Attention::Gqa(llama4_nope())));
    }
}
