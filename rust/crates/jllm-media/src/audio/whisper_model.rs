//! Port of `audio/WhisperModel.java`: a loaded Whisper checkpoint - weights, the net on a device, tokenizer and the
//! decoding protocol.
//!
//! In Java the model owns a `WhisperTranscriber` that borrows the net and the tokenizer. Rust cannot hold those
//! self-references without `unsafe`; [`WhisperModel::transcriber`] builds the transcriber on demand instead (it reads
//! `generation_config.json` and the tokenizer tables, so it is cheap next to a transcription).

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use jllm_base::Result;
use jllm_tokenizer::Tokenizer;

use super::whisper_metal_loader::select_net;
use super::whisper_net::WhisperNet;
use super::whisper_transcriber::WhisperTranscriber;
use super::whisper_weights::WhisperWeights;

/// A loaded Whisper checkpoint (`WhisperModel`).
pub struct WhisperModel {
    pub dir: PathBuf,
    pub net: Arc<dyn WhisperNet>,
    pub tokenizer: Tokenizer,
    weights: Arc<WhisperWeights>,
    backend_name: String,
    multilingual: bool,
}

impl WhisperModel {
    /// `WhisperModel.load(dir, backend, threads, residentMb, metalDecoder)`: `"cpu"` uses `WhisperCpu`, `"metal"`
    /// tries the A6 `WhisperMetal` through its loader and reports `the Metal backend is not available` when the
    /// device is absent, `"auto"` uses Metal when available and prints Java's message and falls back to the CPU when
    /// Metal cannot be built. `resident_mb` is ignored because A2 always keeps the weights as floats (Java's
    /// mapped-file path for bigger checkpoints is not ported).
    pub fn load(
        dir: &Path,
        backend: &str,
        threads: usize,
        _resident_mb: i64,
        metal_decoder: &str,
    ) -> Result<WhisperModel> {
        let weights = Arc::new(WhisperWeights::load(dir)?);
        let tokenizer = Tokenizer::load(&dir.join("tokenizer.json"))?;
        let net = select_net(weights.clone(), backend, threads, metal_decoder)?;
        let multilingual = WhisperTranscriber::new(net.as_ref(), &tokenizer, Some(dir))?.multilingual();
        let backend_name = net.name();
        Ok(WhisperModel {
            dir: dir.to_path_buf(),
            net,
            tokenizer,
            weights,
            backend_name,
            multilingual,
        })
    }

    /// The weights (`WhisperWeights`).
    pub fn weights(&self) -> &WhisperWeights {
        &self.weights
    }

    /// A transcriber over this model's net and tokenizer (Java `model.transcriber`).
    pub fn transcriber(&self) -> Result<WhisperTranscriber<'_>> {
        WhisperTranscriber::new(self.net.as_ref(), &self.tokenizer, Some(&self.dir))
    }

    /// The backend name shown in model listings (`WhisperNet.name`).
    pub fn backend_name(&self) -> &str {
        &self.backend_name
    }

    /// Whether the checkpoint is multilingual (`WhisperTranscriber.multilingual`).
    pub fn multilingual(&self) -> bool {
        self.multilingual
    }
}
