//! Audio: the front end (work package A1: file readers and writers, ffmpeg, FFT, log-mel, resampling), Whisper on the
//! CPU (work package A2: the dense kernels, the checkpoint, the encoder and decoder) and the transcriber (work package A3:
//! the decoding protocol, word timestamps, the transcript renderings).
//!
//! Port of `audio/Wav.java`, `AudioDecoder.java`, `AudioEncoder.java`, `Fft.java`, `LogMel.java`, `Resampler.java`,
//! of `Dense.java`, `WhisperConfig.java`, `WhisperWeights.java`, `WhisperNet.java`, `WhisperCpu.java` (A2),
//! `WhisperTranscriber.java`, `WordAligner.java`, `Transcript.java`, `Languages.java` (A3), and of `WhisperMetal.java`
//! and `WhisperMetalLoader.java` (A6).

pub mod decoder;
pub mod dense;
pub mod encoder;
pub mod fft;
pub mod languages;
pub mod log_mel;
pub mod resampler;
pub mod transcript;
pub mod wav;
pub mod whisper_config;
pub mod whisper_cpu;
pub mod whisper_metal;
pub mod whisper_metal_loader;
pub mod whisper_net;
pub mod whisper_transcriber;
pub mod whisper_weights;
pub mod word_aligner;

pub use decoder::AudioDecoder;
pub use fft::Fft;
pub use log_mel::LogMel;
pub use wav::Audio;
pub use whisper_config::WhisperConfig;
pub use whisper_cpu::WhisperCpu;
pub use whisper_metal::WhisperMetal;
pub use whisper_metal_loader as metal_loader;
pub use whisper_net::{WhisperNet, WhisperSession};
pub use transcript::{Segment, Transcript, Word};
pub use whisper_transcriber::{NoHooks, Options, TranscribeHooks, WhisperTranscriber};
pub use whisper_weights::WhisperWeights;
