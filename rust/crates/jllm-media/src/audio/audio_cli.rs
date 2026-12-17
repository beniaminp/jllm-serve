//! Port of `audio/AudioCli.java`: the command line side of the audio models:
//! `./jllm transcribe --model openai/whisper-small --audio clip.wav [--language de] [--translate true]
//! [--format text|json|srt|vtt|verbose_json] [--words true]` and
//! `./jllm speak --model OuteAI/OuteTTS-0.3-500M --prompt "Hello" --voice en_male_1 --out hello.wav [--speed 1.2]`,
//! and loading the models `./jllm serve` offers on the audio endpoints (`audio.stt-model`, `audio.tts-model`).
//!
//! The functions return `Result` and print as the Java command does; the CLI crate (CL1) calls them.

#![forbid(unsafe_code)]

use std::path::Path;
use std::time::Instant;

use jllm_base::{Error, Result, Settings};
use jllm_engine::loader::ModelLoader;
use jllm_model::hub::HuggingFaceHub;

use super::audio_api::WhisperDefaults;
use super::audio_models::{AudioModels, Entry};
use super::audio_settings::AudioSettings;
use super::decoder::AudioDecoder;
use super::speech::{self, NoSpeechHooks, SpeechOptions};
use super::wav;
use super::whisper_transcriber::{NoHooks, Options};
use crate::javastr;

/// Downloads (when missing) and loads the checkpoint named by `repo` as an audio model, through
/// `ModelLoader.download` as `AudioCli.load` does (so a GGUF repository picks its file and only downloads that).
pub fn load(
    s: &Settings,
    hub: &HuggingFaceHub,
    models: &AudioModels,
    repo: &str,
) -> Result<Entry> {
    let base = Path::new(s.get("model.dir")?);
    let dir = base.join(repo.replace('/', "_"));
    if !dir.join("config.json").is_file() {
        let ls = s.with(&[
            ("model.repo", repo),
            ("model.gguf-file", ""),
            ("model.gguf-quant", ""),
        ])?;
        ModelLoader::download(&ls, hub, repo)?;
    }
    models.load(s, hub, repo, repo, &dir)
}

/// `AudioCli.transcribe`: transcribes `audio_file`, printing the rendered transcript to stdout and the timing line to
/// stderr.
#[allow(clippy::too_many_arguments)]
pub fn transcribe(
    s: &Settings,
    hub: &HuggingFaceHub,
    repo: &str,
    audio_file: Option<&str>,
    language: Option<&str>,
    translate: bool,
    format: Option<&str>,
    words: bool,
) -> Result<()> {
    let file = match audio_file {
        Some(f) if !javastr::is_blank(f) => f,
        _ => return Err(Error::invalid("transcribe needs --audio <file>")),
    };
    let models = AudioModels::new();
    let e = load(s, hub, &models, repo)?;
    let Some(stt) = e.stt.as_ref() else {
        return Err(Error::invalid(format!("{repo} is not a speech-to-text model")));
    };
    let a = AudioSettings::of(s)?;
    let decoder = AudioDecoder::new(&a.ffmpeg, a.max_seconds);
    let bytes = std::fs::read(file)?;
    let pcm = decoder.decode16k(&bytes)?;
    let lang = match language {
        Some(l) if !javastr::is_blank(l) => Some(l),
        _ => None,
    };
    let o = WhisperDefaults::of(&a).apply(
        Options::default().with_language(lang).with_translate(translate).with_words(words),
    );
    let t0 = Instant::now();
    let tr = stt.transcriber()?;
    let t = tr.transcribe(&pcm, &o, &mut NoHooks)?;
    let sec = t0.elapsed().as_secs_f64();
    print!("{}", t.render(format)?);
    eprintln!(
        "[{}: {:.1} s of audio in {:.2} s, real-time factor {:.3}, language {}]",
        e.backend,
        t.duration,
        sec,
        sec / 1e-9f64.max(t.duration),
        t.language
    );
    Ok(())
}

/// `AudioCli.speak`: synthesizes `text` into `out` (default `speech.wav`), printing the real-time factor to stderr.
#[allow(clippy::too_many_arguments)]
pub fn speak(
    s: &Settings,
    hub: &HuggingFaceHub,
    repo: &str,
    text: Option<&str>,
    voice: Option<&str>,
    speed: f64,
    out: Option<&str>,
) -> Result<()> {
    let text = match text {
        Some(t) if !javastr::is_blank(t) => t,
        _ => return Err(Error::invalid("speak needs --prompt \"text\"")),
    };
    let models = AudioModels::new();
    let e = load(s, hub, &models, repo)?;
    let Some(tts) = e.tts.as_ref() else {
        return Err(Error::invalid(format!("{repo} is not a text-to-speech model")));
    };
    let a = AudioSettings::of(s)?;
    let v = match voice {
        Some(v) if !javastr::is_blank(v) => Some(v),
        _ => None,
    };
    let t0 = Instant::now();
    let o = SpeechOptions::default().with_speed(speed).with_temperature(a.tts_temperature);
    let pcm = speech::synthesize_long(tts.as_ref(), text, v, &o, a.tts_max_chars.max(0) as usize, &mut NoSpeechHooks)?;
    let sec = t0.elapsed().as_secs_f64();
    let audio = pcm.len() as f64 / tts.sample_rate() as f64;
    let file = Path::new(match out {
        Some(o) if !javastr::is_blank(o) => o,
        _ => "speech.wav",
    });
    std::fs::write(file, wav::write16(&pcm, tts.sample_rate()))?;
    eprintln!(
        "[{}: {:.1} s of audio in {:.2} s, real-time factor {:.2}, wrote {}]",
        tts.describe(),
        audio,
        sec,
        sec / 1e-9f64.max(audio),
        file.display()
    );
    Ok(())
}
