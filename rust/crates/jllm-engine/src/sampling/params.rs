//! Port of `sampling/SamplingParams.java`: the decoding parameters of one request.

use jllm_base::javafmt::float_to_string;
use jllm_base::{Error, Result};

/// Decoding parameters (a Java record; the fields are public, validation is in [`SamplingParams::new`]).
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingParams {
    /// 0 means greedy (argmax).
    pub temperature: f32,
    /// 0 disables top-k.
    pub top_k: i32,
    /// 1 disables nucleus sampling.
    pub top_p: f32,
    /// 0 disables min-p (keep tokens with p >= min_p * p_max).
    pub min_p: f32,
    /// 1 disables; HF-style, applied to every token in prompt and output.
    pub repetition_penalty: f32,
    /// OpenAI-style, applied to tokens generated so far.
    pub presence_penalty: f32,
    /// OpenAI-style, scaled by how often a generated token occurred.
    pub frequency_penalty: f32,
    /// -1 for a random seed.
    pub seed: i64,
    /// Maximum number of generated tokens.
    pub max_tokens: i32,
    /// Stop strings (not included in the output).
    pub stop: Vec<String>,
}

impl SamplingParams {
    /// The record's compact constructor: every float must be finite, and
    /// `temperature >= 0, top_k >= 0, 0 < top_p <= 1, 0 <= min_p <= 1, repetition_penalty > 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        temperature: f32,
        top_k: i32,
        top_p: f32,
        min_p: f32,
        repetition_penalty: f32,
        presence_penalty: f32,
        frequency_penalty: f32,
        seed: i64,
        max_tokens: i32,
        stop: Vec<String>,
    ) -> Result<Self> {
        let describe = || {
            format!(
                "temperature={}, top_k={}, top_p={}, min_p={}, repetition_penalty={}, presence_penalty={}, frequency_penalty={}",
                float_to_string(temperature),
                top_k,
                float_to_string(top_p),
                float_to_string(min_p),
                float_to_string(repetition_penalty),
                float_to_string(presence_penalty),
                float_to_string(frequency_penalty)
            )
        };
        if !temperature.is_finite()
            || !top_p.is_finite()
            || !min_p.is_finite()
            || !repetition_penalty.is_finite()
            || !presence_penalty.is_finite()
            || !frequency_penalty.is_finite()
        {
            return Err(Error::invalid(format!("sampling parameters must be finite numbers: {}", describe())));
        }
        if temperature < 0.0 || top_k < 0 || top_p <= 0.0 || top_p > 1.0 || !(0.0..=1.0).contains(&min_p) || repetition_penalty <= 0.0 {
            return Err(Error::invalid(format!(
                "invalid sampling parameters (temperature >= 0, top_k >= 0, 0 < top_p <= 1, 0 <= min_p <= 1, repetition_penalty > 0): {}",
                describe()
            )));
        }
        Ok(SamplingParams {
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            seed,
            max_tokens,
            stop,
        })
    }

    /// Qwen3's `generation_config.json` values.
    pub fn defaults() -> Self {
        SamplingParams {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: -1,
            max_tokens: 2048,
            stop: Vec::new(),
        }
    }

    /// The same parameters with another seed (OpenAI `n`: choice i of a seeded request uses seed + i).
    pub fn with_seed(&self, seed: i64) -> Self {
        SamplingParams { seed, ..self.clone() }
    }

    /// The same parameters with another token limit.
    pub fn with_max_tokens(&self, n: i32) -> Self {
        SamplingParams { max_tokens: n, ..self.clone() }
    }
}
