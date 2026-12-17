//! Port of `audio/WhisperModel.java`: a loaded Whisper checkpoint - weights, the net on a device, tokenizer and the
//! decoding protocol.
//!
//! In Java the model owns a `WhisperTranscriber` that borrows the net and the tokenizer. Rust cannot hold those
//! self-references without `unsafe`; [`WhisperModel::transcriber`] builds the transcriber on demand instead (it reads
//! `generation_config.json` and the tokenizer tables, so it is cheap next to a transcription).

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};

use jllm_base::{Error, Result};
use jllm_tokenizer::Tokenizer;

use super::whisper_cpu::WhisperCpu;
use super::whisper_transcriber::WhisperTranscriber;
use super::whisper_weights::WhisperWeights;

/// A loaded Whisper checkpoint (`WhisperModel`).
pub struct WhisperModel {
    pub dir: PathBuf,
    pub net: WhisperCpu,
    pub tokenizer: Tokenizer,
    backend_name: String,
    multilingual: bool,
}

impl WhisperModel {
    /// `WhisperModel.load(dir, backend, threads, residentMb, metalDecoder)`: the Metal backends are WP A6, not ported, so
    /// `"auto"` and `"cpu"` use the CPU and `"metal"` reports that the backend is not available. `resident_mb` is ignored
    /// because A2 always keeps the weights as floats.
    pub fn load(
        dir: &Path,
        backend: &str,
        threads: usize,
        _resident_mb: i64,
        _metal_decoder: &str,
    ) -> Result<WhisperModel> {
        if backend == "metal" {
            return Err(Error::format("the Metal backend is not available"));
        }
        let weights = WhisperWeights::load(dir)?;
        let tokenizer = Tokenizer::load(&dir.join("tokenizer.json"))?;
        let net = WhisperCpu::new(weights, threads);
        let multilingual = WhisperTranscriber::new(&net, &tokenizer, Some(dir))?.multilingual();
        let backend_name = format!("cpu ({threads} threads, 8-lane float kernels)");
        Ok(WhisperModel { dir: dir.to_path_buf(), net, tokenizer, backend_name, multilingual })
    }

    /// The weights (`WhisperWeights`).
    pub fn weights(&self) -> &WhisperWeights {
        self.net.weights()
    }

    /// A transcriber over this model's net and tokenizer (Java `model.transcriber`).
    pub fn transcriber(&self) -> Result<WhisperTranscriber<'_>> {
        WhisperTranscriber::new(&self.net, &self.tokenizer, Some(&self.dir))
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
