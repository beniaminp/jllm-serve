//! Port of `audio/WhisperConfig.java`: the hyper-parameters of a Hugging Face Whisper checkpoint (`config.json`).
//!
//! The same keys and defaults as Java. One difference: Java divides by the head count without a check (a zero count is
//! an `ArithmeticException`), here a head count that is zero or does not divide `d_model` is an argument error.

#![forbid(unsafe_code)]

use jllm_base::{Error, Result, Value};

/// The sizes of one checkpoint (`WhisperConfig` record; the field names are the Java ones in snake case).
#[derive(Clone, Debug, PartialEq)]
pub struct WhisperConfig {
    pub d_model: usize,
    pub enc_layers: usize,
    pub dec_layers: usize,
    pub enc_heads: usize,
    pub dec_heads: usize,
    pub enc_ffn: usize,
    pub dec_ffn: usize,
    pub n_mels: usize,
    pub vocab: usize,
    /// Encoder positions after the stride-2 convolution: 1500 for a 30 s window.
    pub source_pos: usize,
    /// Decoder positions: 448 for the released models.
    pub target_pos: usize,
    /// Whether token embeddings are scaled by sqrt(d_model) (never for the released checkpoints).
    pub scale_embedding: bool,
}

impl WhisperConfig {
    /// `WhisperConfig.parse`: the `config.json` object. `d_model` is required; the rest have Hugging Face's defaults.
    pub fn parse(c: &Value) -> Result<WhisperConfig> {
        let d = c.num("d_model", 0);
        if d <= 0 {
            return Err(Error::invalid("config.json has no d_model: not a Whisper checkpoint"));
        }
        let dim = |key: &str, def: i64| -> Result<usize> {
            let v = c.num(key, def);
            usize::try_from(v).map_err(|_| Error::invalid(format!("config.json: {key} is {v}")))
        };
        let cfg = WhisperConfig {
            d_model: d as usize,
            enc_layers: dim("encoder_layers", 0)?,
            dec_layers: dim("decoder_layers", 0)?,
            enc_heads: dim("encoder_attention_heads", 0)?,
            dec_heads: dim("decoder_attention_heads", 0)?,
            enc_ffn: dim("encoder_ffn_dim", 4 * d)?,
            dec_ffn: dim("decoder_ffn_dim", 4 * d)?,
            n_mels: dim("num_mel_bins", 80)?,
            vocab: dim("vocab_size", 51865)?,
            source_pos: dim("max_source_positions", 1500)?,
            target_pos: dim("max_target_positions", 448)?,
            scale_embedding: c.bool("scale_embedding", false),
        };
        for (what, heads) in [("encoder", cfg.enc_heads), ("decoder", cfg.dec_heads)] {
            if heads == 0 || !cfg.d_model.is_multiple_of(heads) {
                return Err(Error::invalid(format!(
                    "config.json: {what} attention heads ({heads}) must divide d_model ({})",
                    cfg.d_model
                )));
            }
        }
        Ok(cfg)
    }

    pub fn enc_head_dim(&self) -> usize {
        self.d_model / self.enc_heads
    }

    pub fn dec_head_dim(&self) -> usize {
        self.d_model / self.dec_heads
    }

    /// Mel frames of one window: twice the encoder positions (3000 for the released models).
    pub fn window_frames(&self) -> usize {
        2 * self.source_pos
    }

    /// Whether the vocabulary is the multilingual one (51865 / 51866 tokens), with language and task tokens.
    pub fn multilingual(&self) -> bool {
        self.vocab >= 51865
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jllm_base::json;

    #[test]
    fn tiny_config_parses_with_defaults() {
        let v = json::parse(
            r#"{"model_type":"whisper","d_model":64,"encoder_layers":2,"decoder_layers":2,
            "encoder_attention_heads":4,"decoder_attention_heads":4,"vocab_size":100,"max_source_positions":50,
            "max_target_positions":32}"#,
        )
        .unwrap();
        let c = WhisperConfig::parse(&v).unwrap();
        assert_eq!(c.d_model, 64);
        assert_eq!(c.enc_ffn, 256, "the FFN defaults to 4 * d_model");
        assert_eq!(c.n_mels, 80);
        assert_eq!(c.enc_head_dim(), 16);
        assert_eq!(c.window_frames(), 100);
        assert!(!c.multilingual());
    }

    #[test]
    fn a_missing_d_model_is_not_a_whisper_checkpoint() {
        let v = json::parse(r#"{"model_type":"whisper"}"#).unwrap();
        let err = WhisperConfig::parse(&v).unwrap_err();
        assert_eq!(err.to_string(), "config.json has no d_model: not a Whisper checkpoint");
    }
}
