//! Audio: the front end (work package A1: file readers and writers, ffmpeg, FFT, log-mel, resampling), Whisper on the
//! CPU (A2: the dense kernels, the checkpoint, the encoder and decoder), the transcriber (A3: the decoding protocol,
//! word timestamps, the transcript renderings), text-to-speech and the codec (A4: OuteText, NumberWords, OuteTts,
//! WavTokenizerDecoder, TimeStretch, Speech, SpeechModel), and the API-level types, settings and CLI glue (A5: AudioApi,
//! AudioCli, AudioModels, AudioSettings, plus WhisperModel).
//!
//! Port of `audio/Wav.java`, `AudioDecoder.java`, `AudioEncoder.java`, `Fft.java`, `LogMel.java`, `Resampler.java`,
//! of `Dense.java`, `WhisperConfig.java`, `WhisperWeights.java`, `WhisperNet.java`, `WhisperCpu.java` (A2),
//! `WhisperTranscriber.java`, `WordAligner.java`, `Transcript.java`, `Languages.java` (A3), of `OuteText.java`,
//! `NumberWords.java`, `OuteTts.java`, `WavTokenizerDecoder.java`, `TimeStretch.java`, `Speech.java`, `SpeechModel.java`
//! (A4), of `AudioApi.java`, `AudioCli.java`, `AudioModels.java`, `AudioSettings.java`, `WhisperModel.java` (A5),
//! and of `WhisperMetal.java` and `WhisperMetalLoader.java` (A6).

pub mod audio_api;
pub mod audio_cli;
pub mod audio_models;
pub mod audio_settings;
pub mod decoder;
pub mod dense;
pub mod encoder;
pub mod fft;
pub mod languages;
pub mod log_mel;
pub mod number_words;
pub mod oute_text;
pub mod outetts;
pub mod resampler;
pub mod speech;
pub mod time_stretch;
pub mod transcript;
pub mod wav;
pub mod wav_tokenizer_decoder;
pub mod whisper_config;
pub mod whisper_cpu;
pub mod whisper_metal;
pub mod whisper_metal_loader;
pub mod whisper_model;
pub mod whisper_net;
pub mod whisper_transcriber;
pub mod whisper_weights;
pub mod word_aligner;

pub use audio_api::{Reply, WhisperDefaults};
pub use audio_models::{AudioModelError, AudioModels, Entry, Kind};
pub use audio_settings::AudioSettings;
pub use decoder::AudioDecoder;
pub use fft::Fft;
pub use log_mel::LogMel;
pub use outetts::OuteTts;
pub use speech::{NoSpeechHooks, SpeechHooks, SpeechModel, SpeechOptions};
pub use transcript::{Segment, Transcript, Word};
pub use wav::Audio;
pub use wav_tokenizer_decoder::WavTokenizerDecoder;
pub use whisper_config::WhisperConfig;
pub use whisper_cpu::WhisperCpu;
pub use whisper_metal::WhisperMetal;
pub use whisper_metal_loader as metal_loader;
pub use whisper_model::WhisperModel;
pub use whisper_net::{WhisperNet, WhisperSession};
pub use whisper_transcriber::{NoHooks, Options, TranscribeHooks, WhisperTranscriber};
pub use whisper_weights::WhisperWeights;
