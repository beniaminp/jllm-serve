//! vision, audio, diffusion and video.
//!
//! Work packages A1 (audio front end), A2 (Whisper on the CPU), A3 (the transcriber) and V1 (picture front end) are here;
//! the other models and the Metal paths (A4 on, D*, V2, A6) come with later packages.
//!
//! * [`audio`]: `audio/Wav`, `Fft`, `LogMel`, `Resampler`, `AudioDecoder`, `AudioEncoder`; `Dense`, `WhisperConfig`,
//!   `WhisperWeights`, `WhisperNet`, `WhisperCpu`; `WhisperTranscriber`, `WordAligner`, `Transcript`, `Languages`.
//! * [`vision`]: `vision/ImageDecoder`, `Preprocess`, `Resize`, `ImageParts`, `ImageFetcher`, `Rgb`, and the parsing
//!   parts of `MediaChat`.
//! * [`diffusion`]: `diffusion/Ops`, `CpuOps`, `Rng`, `Scheduler`, `ClipTokenizer`, `UnigramTokenizer`, `ClipText`,
//!   `Umt5Encoder`, `UNet`, `Vae` (work packages D1-D3).
//!
//! See `rust/docs/12-media-front-ends.md` and `rust/docs/25-diffusion.md`.

pub mod audio;
pub mod diffusion;
mod javamath;
mod javastr;
pub mod vision;
