//! Audio: the front end (work package A1: file readers and writers, ffmpeg, FFT, log-mel, resampling) and Whisper on the
//! CPU (work package A2: the dense kernels, the checkpoint, the encoder and decoder).
//!
//! Port of `audio/Wav.java`, `AudioDecoder.java`, `AudioEncoder.java`, `Fft.java`, `LogMel.java`, `Resampler.java`,
//! and of `Dense.java`, `WhisperConfig.java`, `WhisperWeights.java`, `WhisperNet.java`, `WhisperCpu.java`.

pub mod decoder;
pub mod dense;
pub mod encoder;
pub mod fft;
pub mod log_mel;
pub mod resampler;
pub mod wav;
pub mod whisper_config;
pub mod whisper_cpu;
pub mod whisper_net;
pub mod whisper_weights;

pub use decoder::AudioDecoder;
pub use fft::Fft;
pub use log_mel::LogMel;
pub use wav::Audio;
pub use whisper_config::WhisperConfig;
pub use whisper_cpu::WhisperCpu;
pub use whisper_net::{WhisperNet, WhisperSession};
pub use whisper_weights::WhisperWeights;
