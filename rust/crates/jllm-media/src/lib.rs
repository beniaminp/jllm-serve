//! vision, audio, diffusion and video.
//!
//! Work packages A1 (audio front end), A2 (Whisper on the CPU), A3 (the transcriber), A6 (Whisper on Metal) and V1
//! (picture front end) are here; the other models and Metal paths (A4 on, D*, V2) come with later packages.
//!
//! * [`audio`]: `audio/Wav`, `Fft`, `LogMel`, `Resampler`, `AudioDecoder`, `AudioEncoder`; `Dense`, `WhisperConfig`,
//!   `WhisperWeights`, `WhisperNet`, `WhisperCpu`, `WhisperMetal`, `WhisperMetalLoader`; `WhisperTranscriber`,
//!   `WordAligner`, `Transcript`, `Languages`.
//! * [`vision`]: `vision/ImageDecoder`, `Preprocess`, `Resize`, `ImageParts`, `ImageFetcher`, `Rgb`, and the parsing
//!   parts of `MediaChat`.
//!
//! See `rust/docs/12-media-front-ends.md`, `rust/docs/15-whisper.md` and `rust/docs/26-whisper-metal.md`.

pub mod audio;
mod javamath;
mod javastr;
pub mod vision;
