//! vision, audio, diffusion and video.
//!
//! Work packages A1 (audio front end) and V1 (picture front end) are here; the encoders and models that sit behind
//! them (Whisper, CLIP, OuteTTS, diffusion, video) come with later packages.
//!
//! * [`audio`]: `audio/Wav`, `Fft`, `LogMel`, `Resampler`, `AudioDecoder`, `AudioEncoder`.
//! * [`vision`]: `vision/ImageDecoder`, `Preprocess`, `Resize`, `ImageParts`, `ImageFetcher`, `Rgb`, and the parsing
//!   parts of `MediaChat`.
//!
//! See `rust/docs/12-media-front-ends.md`.

pub mod audio;
mod javamath;
pub mod vision;
