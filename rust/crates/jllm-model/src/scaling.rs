//! Port of `model/Scaling.java`: RoPE frequency scaling of a [`RopeTable`](crate::rope::RopeTable)
//! (`rope_scaling` in config.json); see [`crate::rope::inv_freq`].
#![forbid(unsafe_code)]

/// The scaling variants. `f64` fields are Java `double`s, `i32` ones Java `int`s.
#[derive(Clone, Debug, PartialEq)]
pub enum Scaling {
    /// Plain RoPE.
    None,
    /// No rotation at all: every frequency is 0, so the table holds cos = 1 and sin = 0 and a head passes through the
    /// rotary kernel unchanged (the NoPE layers of Llama 4, which share the kernels of the rotated layers).
    Identity,
    /// Every frequency divided by `factor`.
    Linear { factor: f64 },
    /// Llama 3.1+: long wavelengths divided by `factor`, short ones kept, a smooth blend in between.
    Llama3 { factor: f64, low_freq_factor: f64, high_freq_factor: f64, original_max_positions: i32 },
    /// Phi-3 LongRoPE: one divisor per rotary pair, the `short_factor`s up to `original_max_positions` and the
    /// `long_factor`s beyond; cos and sin are multiplied by `attention_factor` (0 = derive it from `factor`).
    LongRope { factor: f64, original_max_positions: i32, short_factor: Vec<f64>, long_factor: Vec<f64>, attention_factor: f64 },
    /// YaRN: frequencies by `yarn_inv_freq`; cos and sin multiplied by `attention_factor` when it is positive, else by
    /// `yarn_get_mscale(factor, mscale) / yarn_get_mscale(factor, mscale_all_dim)` as in `modeling_deepseek.py`.
    /// `truncate = false` (gpt-oss) keeps the correction range fractional instead of rounding it to whole dimensions.
    Yarn {
        factor: f64,
        original_max_positions: i32,
        beta_fast: f64,
        beta_slow: f64,
        mscale: f64,
        mscale_all_dim: f64,
        attention_factor: f64,
        truncate: bool,
    },
}

impl Scaling {
    /// DeepSeek's YaRN form: the amplitude derived from `mscale` / `mscale_all_dim`, truncated range.
    pub fn yarn_deepseek(factor: f64, original_max_positions: i32, beta_fast: f64, beta_slow: f64, mscale: f64, mscale_all_dim: f64) -> Scaling {
        Scaling::Yarn { factor, original_max_positions, beta_fast, beta_slow, mscale, mscale_all_dim, attention_factor: 0.0, truncate: true }
    }

    /// The config.json name of the type (the description prints it).
    pub fn key(&self) -> &'static str {
        match self {
            Scaling::None => "default",
            Scaling::Identity => "none",
            Scaling::Linear { .. } => "linear",
            Scaling::Llama3 { .. } => "llama3",
            Scaling::LongRope { .. } => "longrope",
            Scaling::Yarn { .. } => "yarn",
        }
    }

    /// The scaling factor (1 for the types without one).
    pub fn factor(&self) -> f64 {
        match self {
            Scaling::None | Scaling::Identity => 1.0,
            Scaling::Linear { factor } | Scaling::Llama3 { factor, .. } | Scaling::LongRope { factor, .. } | Scaling::Yarn { factor, .. } => *factor,
        }
    }
}
