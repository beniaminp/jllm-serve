//! vision, audio, diffusion and video.
//!
//! Work packages A1 (audio front end), A2 (Whisper on the CPU), A3 (the transcriber), V1 (picture front end), V2
//! (projector, CPU vision encoder) and V3 (vision context, MediaChat) are here; the other models and the Metal paths
//! (A4 on, D*, V4, A6) come with later packages.
//!
//! * [`audio`]: `audio/Wav`, `Fft`, `LogMel`, `Resampler`, `AudioDecoder`, `AudioEncoder`; `Dense`, `WhisperConfig`,
//!   `WhisperWeights`, `WhisperNet`, `WhisperCpu`; `WhisperTranscriber`, `WordAligner`, `Transcript`, `Languages`.
//! * [`vision`]: `vision/ImageDecoder`, `Preprocess`, `Resize`, `ImageParts`, `ImageFetcher`, `Rgb`, `ClipModel`, `Mat`,
//!   `Mmproj`, `VMath`, `ClipCpu`, `VisionEncoder`, `VisionContext` and `MediaChat`.
//! * [`diffusion`]: `diffusion/Ops`, `CpuOps`, `Rng`, `Scheduler`, `ClipTokenizer`, `UnigramTokenizer`, `ClipText`,
//!   `Umt5Encoder`, `UNet`, `Vae` (D1-D3) and `ImagePipeline`, `Imaging`, `ImageApi`, `ImageCli`, `ImageStore`,
//!   `Vp8l`, `Devices`, `LatentPreview`, `DiffusionParams`, `DiffusersRepo`, `ImageModels`, `Multipart` (D4).
//!
//! See `rust/docs/12-media-front-ends.md`, `rust/docs/25-diffusion.md` and `rust/docs/29-image-pipeline.md`.

pub mod audio;
pub mod diffusion;
mod javamath;
mod javastr;
pub mod vision;
