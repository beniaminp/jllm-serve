//! vision, audio, diffusion and video.
//!
//! Work packages A1 (audio front end), A2 (Whisper on the CPU), A3 (the transcriber), A4 (OuteText, OuteTts,
//! WavTokenizerDecoder, TimeStretch, Speech), A5 (AudioApi, AudioCli, AudioModels, AudioSettings, WhisperModel) and V1
//! (picture front end) are here; the Metal paths (A6), the diffusion / video models (D*) and V2+ come with later packages.
//!
//! * [`audio`]: `audio/Wav`, `Fft`, `LogMel`, `Resampler`, `AudioDecoder`, `AudioEncoder`; `Dense`, `WhisperConfig`,
//!   `WhisperWeights`, `WhisperNet`, `WhisperCpu`; `WhisperTranscriber`, `WordAligner`, `Transcript`, `Languages`;
//!   `OuteText`, `NumberWords`, `OuteTts`, `WavTokenizerDecoder`, `TimeStretch`, `Speech`, `SpeechModel`; `AudioApi`,
//!   `AudioCli`, `AudioModels`, `AudioSettings`.
//! * [`vision`]: `vision/ImageDecoder`, `Preprocess`, `Resize`, `ImageParts`, `ImageFetcher`, `Rgb`, and the parsing
//!   parts of `MediaChat`.
//!
//! See `rust/docs/12-media-front-ends.md`, `rust/docs/15-whisper.md` and `rust/docs/22-audio-transcriber-tts.md`.

pub mod audio;
mod javamath;
mod javastr;
pub mod vision;
