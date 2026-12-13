//! Audio front end (work package A1): file readers and writers, ffmpeg, FFT, log-mel, resampling.
//!
//! Port of `audio/Wav.java`, `AudioDecoder.java`, `AudioEncoder.java`, `Fft.java`, `LogMel.java`, `Resampler.java`.

pub mod decoder;
pub mod encoder;
pub mod fft;
pub mod log_mel;
pub mod resampler;
pub mod wav;

pub use decoder::AudioDecoder;
pub use fft::Fft;
pub use log_mel::LogMel;
pub use wav::Audio;
