//! Port of `audio/WhisperNet.java`: the numerical part of Whisper on one device, the encoder over one window of log-mel
//! frames and the decoder with its KV caches. The protocol around it (language, special tokens, timestamps, windows) is
//! `WhisperTranscriber` (work package A3). Two implementations: [`super::WhisperCpu`] (A2) and
//! [`super::WhisperMetal`] (A6, chapter `rust/docs/26-whisper-metal.md`).

#![forbid(unsafe_code)]

use jllm_base::{Error, Result};

use super::whisper_config::WhisperConfig;

/// A device that runs Whisper's encoder and decoder.
pub trait WhisperNet: Send + Sync {
    fn config(&self) -> &WhisperConfig;

    /// "cpu (...)" or the device name.
    fn name(&self) -> String;

    /// Runs the encoder over a window of `mel[n_mels][window_frames]` and the cross-attention projections of every
    /// decoder layer. The session owns the decoder's self-attention cache.
    fn encode<'a>(&'a self, mel: &[Vec<f32>]) -> Result<Box<dyn WhisperSession + 'a>>;
}

/// One window's decoder state (`WhisperNet.Session`). Not thread-safe: `decode` takes `&mut self`.
pub trait WhisperSession {
    /// Feeds `tokens` at positions `[pos, pos + tokens.len())` (positions at and after `pos` are overwritten) and writes
    /// the logits after the last one into `logits[0..vocab)`.
    fn decode(&mut self, tokens: &[usize], pos: usize, logits: &mut [f32]) -> Result<()>;

    /// The cross-attention probabilities of some decoder heads over the encoder positions, for a run of `tokens` from
    /// position 0 (the cache is overwritten). `result[i][t * positions + p]` is the weight head `heads[i] = (layer,
    /// head)` gives query token `t` to encoder position `p`. Word timestamps need it.
    fn cross_attention(&mut self, _tokens: &[usize], _heads: &[(usize, usize)]) -> Result<Vec<Vec<f32>>> {
        Err(Error::Unsupported(
            "this device cannot return cross-attention weights".into(),
        ))
    }

    /// The encoder output `[positions][d_model]` (tests and diagnostics).
    fn encoder_output(&self) -> &[f32];
}
