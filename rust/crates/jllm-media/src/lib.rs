//! vision, audio, diffusion and video.
//!
//! Work packages A1 (audio front end), A2 (Whisper on the CPU), A3 (the transcriber), A4 (OuteText, OuteTts,
//! WavTokenizerDecoder, TimeStretch, Speech), A5 (AudioApi, AudioCli, AudioModels, AudioSettings, WhisperModel),
//! V1 (picture front end), V2 (projector, CPU vision encoder), V3 (vision context, MediaChat), D1-D3 (diffusion ops,
//! text encoders, UNet and VAE) and D7 (`MetalOps`, `Devices`, the deterministic `diffusion.metal` kernel writers)
//! are here; the Metal paths (A6, V4) and the image/video pipelines (D4+) come with later packages.
//!
//! * [`audio`]: `audio/Wav`, `Fft`, `LogMel`, `Resampler`, `AudioDecoder`, `AudioEncoder`; `Dense`, `WhisperConfig`,
//!   `WhisperWeights`, `WhisperNet`, `WhisperCpu`; `WhisperTranscriber`, `WordAligner`, `Transcript`, `Languages`;
//!   `OuteText`, `NumberWords`, `OuteTts`, `WavTokenizerDecoder`, `TimeStretch`, `Speech`, `SpeechModel`; `AudioApi`,
//!   `AudioCli`, `AudioModels`, `AudioSettings`.
//! * [`vision`]: `vision/ImageDecoder`, `Preprocess`, `Resize`, `ImageParts`, `ImageFetcher`, `Rgb`, `ClipModel`, `Mat`,
//!   `Mmproj`, `VMath`, `ClipCpu`, `VisionEncoder`, `VisionContext` and `MediaChat`.
//! * [`diffusion`]: `diffusion/Ops`, `CpuOps`, `MetalOps`, `Devices`, `Rng`, `Scheduler`, `ClipTokenizer`,
//!   `UnigramTokenizer`, `ClipText`, `Umt5Encoder`, `UNet`, `Vae` (work packages D1-D3, D7).
//!
//! See `rust/docs/12-media-front-ends.md`, `rust/docs/15-whisper.md`, `rust/docs/22-audio-transcriber-tts.md`,
//! `rust/docs/24-vision.md` and `rust/docs/25-diffusion.md`.

pub mod audio;
pub mod diffusion;
mod javamath;
mod javastr;
pub mod vision;
