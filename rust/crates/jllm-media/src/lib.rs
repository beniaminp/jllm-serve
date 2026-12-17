//! vision, audio, diffusion and video.
//!
//! Work packages A1 (audio front end), A2 (Whisper on the CPU), A3 (the transcriber), A4 (OuteText, OuteTts,
//! WavTokenizerDecoder, TimeStretch, Speech), A5 (AudioApi, AudioCli, AudioModels, AudioSettings, WhisperModel),
//! V1 (picture front end), V2 (projector, CPU vision encoder), V3 (vision context, MediaChat), D1-D3 (diffusion ops,
//! text encoders, UNet and VAE), D4 (image pipeline, imaging, API, store, VP8L), D5 (Wan 2.1 transformer, causal
//! 3-D VAE, flow scheduler and pipeline), D6 (AnimateDiff video pipeline, GIF/WebP/MP4 encoders, video API, store,
//! models and CLI) and D7 (`MetalOps`) are here; the Metal paths (A6, V4) are here too.
//!
//! * [`audio`]: `audio/Wav`, `Fft`, `LogMel`, `Resampler`, `AudioDecoder`, `AudioEncoder`; `Dense`, `WhisperConfig`,
//!   `WhisperWeights`, `WhisperNet`, `WhisperCpu`; `WhisperTranscriber`, `WordAligner`, `Transcript`, `Languages`;
//!   `OuteText`, `NumberWords`, `OuteTts`, `WavTokenizerDecoder`, `TimeStretch`, `Speech`, `SpeechModel`; `AudioApi`,
//!   `AudioCli`, `AudioModels`, `AudioSettings`, `WhisperModel`, `WhisperMetal`.
//! * [`vision`]: `vision/ImageDecoder`, `Preprocess`, `Resize`, `ImageParts`, `ImageFetcher`, `Rgb`, `ClipModel`, `Mat`,
//!   `Mmproj`, `VMath`, `ClipCpu`, `VisionEncoder`, `VisionContext` and `MediaChat`.
//! * [`diffusion`]: `diffusion/Ops`, `CpuOps`, `Rng`, `Scheduler`, `ClipTokenizer`, `UnigramTokenizer`, `ClipText`,
//!   `Umt5Encoder`, `UNet`, `Vae` (D1-D3) and `ImagePipeline`, `Imaging`, `ImageApi`, `ImageCli`, `ImageStore`,
//!   `Vp8l`, `Devices`, `LatentPreview`, `DiffusionParams`, `DiffusersRepo`, `ImageModels`, `Multipart` (D4);
//!   `FlowScheduler`, `WanTransformer`, `WanVae`, `WanPipeline` (D5); `MetalOps` (D7); `VideoPipeline`, `VideoEncoder`, `VideoApi`, `VideoStore`, `VideoModels`, `VideoCli` (D6).
//!
//! See `rust/docs/12-media-front-ends.md`, `rust/docs/15-whisper.md`, `rust/docs/22-audio-transcriber-tts.md`,
//! `rust/docs/24-vision.md`, `rust/docs/28-vision-metal.md`, `rust/docs/25-diffusion.md` and
//! `rust/docs/29-image-pipeline.md`.

pub mod audio;
pub mod diffusion;
mod javamath;
mod javastr;
pub mod vision;
