//! Port of `audio/OuteTts.java`: OuteTTS 0.2 / 0.3 text-to-speech. A Qwen2 language model (run by the ordinary
//! [`Engine`]: the same CPU and Metal backends, quantization and KV cache as a chat model) reads a prompt of the words to
//! say and writes the speech as audio-codec tokens (`<|1234|>`, 75 per second, a code of the WavTokenizer codebook
//! each); [`WavTokenizerDecoder`] turns the codes into a 24 kHz waveform.
//!
//! Prompt (OuteTTS interface v2): `<|im_start|>\n<|text_start|>` the reference speaker's words and the new words joined
//! by `<|space|>`, with `<|comma|>`-style punctuation tokens fused to the words ([`OuteText`]), `<|text_end|>\n
//! <|audio_start|>\n`, then the reference speaker's audio as `word<|t_0.40|><|7|><|1090|>...` per word, each followed by
//! `<|space|>\n`. The model continues with the same pattern for the new words; every audio token it emits is a codec
//! frame.
//!
//! `OuteTts.load` resolves the WavTokenizer codec GGUF (next to the model folder or through the Hub) and loads the
//! Qwen2 language model through the ordinary `ModelLoader` (work package L1), exactly as Java's `OuteTts.load`; a
//! caller that already has an [`Engine`] and codec can still use [`OuteTts::new`].

#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop)]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use jllm_base::{Error, Result, Settings, Value, json};
use jllm_engine::engine::{Engine, EngineError, FinishReason};
use jllm_engine::loader::{Loaded, ModelLoader};
use jllm_engine::sampling::SamplingParams;
use jllm_model::hub::HuggingFaceHub;

use super::audio_settings::AudioSettings;
use super::oute_text::{self};
use super::speech::{SpeechHooks, SpeechModel, SpeechOptions};
use super::wav_tokenizer_decoder::{SAMPLE_RATE, WavTokenizerDecoder};
use super::whisper_transcriber::Cancelled;

const AUDIO_CODES: i32 = 4100; // <|0|> .. <|4099|> (the codebook has 4096 entries)
const MAX_ATTEMPTS: usize = 3;

#[derive(Clone, Debug)]
struct SWord {
    word: String,
    duration: f64,
    codes: Vec<i32>,
}

#[derive(Clone, Debug)]
struct Speaker {
    #[allow(dead_code)]
    name: String,
    text: String,
    words: Vec<SWord>,
}

/// The built-in reference voices (Java's `outetts-speakers.json`, copied into `rust/fixtures/media/audio/`).
const SPEAKERS_JSON: &str = include_str!("../../../../fixtures/media/audio/outetts-speakers.json");

/// OuteTTS text-to-speech over a loaded language-model [`Engine`] and WavTokenizer codec.
pub struct OuteTts {
    /// `Some` when the engine came from `OuteTts.load` (closing the model closes the loader's engine, as Java's
    /// `OuteTts.close` calls `lm.close()`).
    _lm: Option<Loaded>,
    engine: Arc<Engine>,
    codec: WavTokenizerDecoder,
    speakers: Vec<(String, Speaker)>,
    cfg: AudioSettings,
    audio_base: i32,
    ctx: usize,
    lm_name: String,
    lm_arch: String,
}

impl OuteTts {
    /// `new OuteTts(lm, codec, speakers, cfg, ctx)`, with the engine and its description (the architecture name and
    /// backend name that the Java `ModelLoader.Loaded` carries) supplied by the caller.
    pub fn new(
        engine: Arc<Engine>,
        codec: WavTokenizerDecoder,
        cfg: AudioSettings,
        ctx: usize,
        lm_arch: impl Into<String>,
        lm_name: impl Into<String>,
    ) -> Result<OuteTts> {
        let speakers = load_speakers()?;
        Self::with_parts(None, engine, codec, speakers, cfg, ctx, lm_arch, lm_name)
    }

    #[allow(clippy::too_many_arguments)]
    fn with_parts(
        lm: Option<Loaded>,
        engine: Arc<Engine>,
        codec: WavTokenizerDecoder,
        speakers: Vec<(String, Speaker)>,
        cfg: AudioSettings,
        ctx: usize,
        lm_arch: impl Into<String>,
        lm_name: impl Into<String>,
    ) -> Result<OuteTts> {
        let audio_base = engine.tokenizer().token_id("<|0|>");
        if audio_base < 0 || engine.tokenizer().token_id("<|4099|>") != audio_base + AUDIO_CODES - 1 {
            return Err(Error::invalid(
                "the tokenizer has no contiguous <|0|> .. <|4099|> audio tokens: not an OuteTTS model",
            ));
        }
        Ok(OuteTts {
            _lm: lm,
            engine,
            codec,
            speakers,
            cfg,
            audio_base,
            ctx,
            lm_name: lm_name.into(),
            lm_arch: lm_arch.into(),
        })
    }

    /// Whether `dir` holds an OuteTTS language model: a Qwen2 checkpoint whose tokenizer has the audio tokens.
    pub fn is_oute_tts(dir: &Path) -> bool {
        let cfg = dir.join("tokenizer_config.json");
        let tj = dir.join("tokenizer.json");
        let ok = || -> std::result::Result<bool, std::io::Error> {
            if !dir.join("config.json").is_file() || !cfg.is_file() {
                return Ok(false);
            }
            let c = std::fs::read_to_string(&cfg)?;
            Ok(c.contains("<|audio_start|>")
                && c.contains("<|text_start|>")
                && c.contains("<|space|>")
                && !c.contains("<|c1_0|>") // OuteTTS 1.0 uses another prompt format
                && tj.is_file())
        };
        ok().unwrap_or(false)
    }

    /// `OuteTts.load(s, hub, dir)`: loads the language model from `dir` (a model folder under some `model.dir`) and
    /// the WavTokenizer GGUF (`audio.codec-repo` / `audio.codec-file`, looked for in the model folders first,
    /// downloaded when missing).
    pub fn load(s: &Settings, hub: &HuggingFaceHub, dir: &Path) -> Result<OuteTts> {
        let a = AudioSettings::of(s)?;
        let speakers = load_speakers()?;
        let codec_file = find_codec(s, hub, &a, dir)?;
        let threads = AudioSettings::cpu_threads(s)?.max(1) as usize;
        let codec = WavTokenizerDecoder::new(&codec_file, threads)?;
        let abs = std::path::absolute(dir)?;
        let parent = abs
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        let name = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .ok_or_else(|| Error::invalid(format!("OuteTTS model folder has no name: {}", dir.display())))?;
        let parent_text = parent.to_string_lossy().into_owned();
        let quant = a.tts_quant.clone();
        let ctx = a.tts_ctx;
        let ctx_text = ctx.to_string();
        let ls = s.with(&[
            ("model.dir", parent_text.as_str()),
            ("model.repo", name.as_str()),
            ("model.quant", quant.as_str()),
            ("backend.ctx", ctx_text.as_str()),
            ("model.gguf-file", ""),
            ("model.gguf-quant", ""),
            ("model.revision", "main"),
        ])?;
        let loaded = ModelLoader::load(&ls, hub, &name)?;
        let arch = loaded.weights().arch.core().architecture.clone();
        let lm_name = loaded.engine().model().name().to_string();
        let engine = loaded.engine.clone();
        Self::with_parts(
            Some(loaded),
            engine,
            codec,
            speakers,
            a,
            ctx.max(0) as usize,
            arch,
            lm_name,
        )
    }

    /// The prompt for `text` read by `voice` (`None`: the model's own voice), as the text the tokenizer sees.
    pub fn prompt(&self, text: &str, voice: Option<&str>) -> Result<String> {
        prompt_with(text, voice, &self.speakers)
    }

    /// The prompt text for `text` and `voice` (`None`: none, the model invents one).
    pub fn prompt_text(&self, text: &str, voice: Option<&str>) -> Result<String> {
        self.prompt(text, voice)
    }

    /// The prompt token ids for `text` and `voice`.
    pub fn prompt_ids(&self, text: &str, voice: Option<&str>) -> Result<Vec<i32>> {
        Ok(self.engine.tokenizer().encode_with(&self.prompt(text, voice)?, true))
    }

    /// The audio codes among `tokens`.
    pub fn codes_of(&self, tokens: &[i32]) -> Vec<i32> {
        tokens
            .iter()
            .map(|t| t - self.audio_base)
            .filter(|c| (0..AUDIO_CODES).contains(c))
            .collect()
    }

    /// The tokens the model writes for `text` (for tests and tools).
    pub fn generate_tokens(&self, text: &str, voice: Option<&str>, temperature: f64, max_new: i32) -> Result<Vec<i32>> {
        let ids = self.prompt_ids(text, voice)?;
        let sp = SamplingParams::new(
            temperature as f32,
            self.cfg.tts_top_k,
            self.cfg.tts_top_p as f32,
            0.0,
            self.cfg.tts_repetition_penalty as f32,
            0.0,
            0.0,
            1,
            max_new,
            Vec::new(),
        )?;
        let cancelled = || false;
        let mut sink = |_: &str| -> std::io::Result<()> { Ok(()) };
        let r = self.engine.generate(&ids, &sp, &mut sink, &cancelled).map_err(map_engine_error)?;
        Ok(r.tokens)
    }

    /// The audio codes the model writes for `text` (for tests and tools), without the decoder.
    pub fn generate_codes(&self, text: &str, voice: Option<&str>, temperature: f64, max_new: i32) -> Result<Vec<i32>> {
        Ok(self.codes_of(&self.generate_tokens(text, voice, temperature, max_new)?))
    }

    /// The language-model engine.
    pub fn engine(&self) -> &Arc<Engine> {
        &self.engine
    }

    /// The WavTokenizer codec.
    pub fn codec(&self) -> &WavTokenizerDecoder {
        &self.codec
    }

    fn default_voice(&self, voice: Option<&str>) -> Option<String> {
        match voice {
            Some(v) if !crate::javastr::is_blank(v) => Some(v.to_string()),
            _ => {
                if self.speakers.iter().any(|(n, _)| *n == self.cfg.tts_voice) {
                    Some(self.cfg.tts_voice.clone())
                } else {
                    self.speakers.first().map(|(n, _)| n.clone())
                }
            }
        }
    }
}

impl SpeechModel for OuteTts {
    fn sample_rate(&self) -> i32 {
        SAMPLE_RATE
    }

    fn voices(&self) -> Vec<String> {
        self.speakers.iter().map(|(n, _)| n.clone()).collect()
    }

    fn describe(&self) -> String {
        format!(
            "OuteTTS ({} LM {} + WavTokenizer codec on the CPU), {} voices",
            self.lm_arch,
            self.lm_name,
            self.speakers.len()
        )
    }

    fn synthesize(
        &self,
        text: &str,
        voice: Option<&str>,
        o: &SpeechOptions,
        hooks: &mut dyn SpeechHooks,
    ) -> Result<Vec<f32>> {
        let selected = self.default_voice(voice);
        let ids = self.prompt_ids(text, selected.as_deref())?;
        let max_new = (if o.max_frames > 0 { i64::from(o.max_frames) * 2 } else { 4096 })
            .min(self.ctx as i64 - ids.len() as i64 - 8);
        if max_new < 64 {
            return Err(Error::invalid(format!(
                "the prompt ({} tokens) leaves no room in the context of {} tokens (audio.tts.ctx)",
                ids.len(),
                self.ctx
            )));
        }
        let max_new = max_new as i32;
        let temp = o.temperature;
        let words = oute_text::process(text).len();
        // a sampled run sometimes ends after a few frames, writes silence, or never ends (the model is not infallible at
        // temperature > 0): the speech of a word lasts between ~0.08 s and 2 s, so a result outside that is generated again
        // with another seed, up to 3 times
        let min_seconds = 0.08 * words as f64;
        let max_seconds = 2.0 * words as f64 + 3.0;
        let mut n = 0i32;
        let mut pcm: Option<Vec<f32>> = None;
        for attempt in 0..MAX_ATTEMPTS {
            let seed = if o.seed < 0 { -1 } else { o.seed + 7919 * attempt as i64 };
            let sp = SamplingParams::new(
                temp as f32,
                self.cfg.tts_top_k,
                self.cfg.tts_top_p as f32,
                0.0,
                self.cfg.tts_repetition_penalty as f32,
                0.0,
                0.0,
                seed,
                max_new,
                Vec::new(),
            )?;
            let r = {
                let cancelled = || hooks.cancelled();
                let mut sink = |_: &str| -> std::io::Result<()> { Ok(()) };
                self.engine
                    .generate(&ids, &sp, &mut sink, &cancelled)
                    .map_err(map_engine_error)?
            };
            if r.finish_reason == FinishReason::Cancelled {
                return Err(Error::other(Cancelled));
            }
            let codes = self.codes_of(&r.tokens);
            n = codes.len() as i32;
            if n == 0 {
                if attempt == MAX_ATTEMPTS - 1 {
                    return Err(Error::format("the model produced no audio for this text"));
                }
                continue;
            }
            let c0 = Instant::now();
            let mut decoded = self.codec.decode(&codes);
            let trimmed = super::speech::trim_silence(&decoded, SAMPLE_RATE);
            let spoken = trimmed.len() as f64 / f64::from(SAMPLE_RATE) - 0.32; // minus the margins trimSilence keeps
            let plausible = spoken >= min_seconds && (n as f64) / 75.0 <= max_seconds;
            if self.cfg.tts_trim {
                decoded = trimmed;
            }
            if plausible || temp == 0.0 || attempt == MAX_ATTEMPTS - 1 {
                if std::env::var("JLLM_AUDIO_TRACE").is_ok() {
                    let _ = c0;
                    eprintln!(
                        "tts: {} tokens = {:.2} s; codec {:.0} ms",
                        n,
                        n as f64 / 75.0,
                        c0.elapsed().as_secs_f64() * 1000.0
                    );
                }
                pcm = Some(decoded);
                break;
            }
            if std::env::var("JLLM_AUDIO_TRACE").is_ok() {
                eprintln!(
                    "tts: {} words came out as {:.2} s of speech in {:.2} s of audio, trying again",
                    words,
                    spoken,
                    n as f64 / 75.0
                );
            }
        }
        hooks.progress(n);
        pcm.ok_or_else(|| Error::format("the model produced no audio for this text"))
    }
}

/// `OuteTts.findCodec`: `audio.codec-repo` / `audio.codec-file` looked for next to `dir` and under `model.dir` first,
/// downloaded into the first candidate's repository folder when missing.
fn find_codec(s: &Settings, hub: &HuggingFaceHub, a: &AudioSettings, dir: &Path) -> Result<PathBuf> {
    let repo_dir = a.codec_repo.replace('/', "_");
    let abs = std::path::absolute(dir)?;
    let parent = abs
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    let first = parent.join(&repo_dir).join(&a.codec_file);
    let second = Path::new(s.get("model.dir")?).join(&repo_dir).join(&a.codec_file);
    if first.is_file() {
        return Ok(first);
    }
    if second.is_file() {
        return Ok(second);
    }
    let target = first.parent().unwrap_or(&parent);
    std::fs::create_dir_all(target)?;
    hub.ensure(&a.codec_repo, "main", target, &a.codec_file)
}

/// `OuteTts.prompt`: the OuteTTS interface-v2 prompt for `text` in `voice`.
fn prompt_with(text: &str, voice: Option<&str>, speakers: &[(String, Speaker)]) -> Result<String> {
    let words = oute_text::process(text);
    if words.is_empty() {
        return Err(Error::invalid(
            "nothing to say: the text has no letters or digits (OuteTTS reads Latin script; Chinese, Japanese and Korean are not supported)",
        ));
    }
    let mut words_text = oute_text::prompt_text(&words);
    let sp = match voice {
        None => None,
        Some(v) => {
            let found = speakers.iter().find(|(name, _)| name == v).map(|(_, sp)| sp);
            if found.is_none() {
                let names: Vec<String> = speakers.iter().map(|(n, _)| n.clone()).collect();
                return Err(Error::invalid(format!(
                    "unknown voice '{v}'; available: [{}]",
                    names.join(", ")
                )));
            }
            found
        }
    };
    let mut audio = String::new();
    if let Some(sp) = sp {
        let sw = oute_text::process(&sp.text);
        for i in 0..sw.len() {
            let w = &sp.words[i];
            let pw = &sw[i];
            if i > 0 {
                audio.push_str("<|space|>\n");
            }
            for b in &pw.before {
                audio.push_str(b);
            }
            audio.push_str(&w.word);
            for a in &pw.after {
                audio.push_str(a);
            }
            audio.push_str(&format!("<|t_{:.2}|>", w.duration));
            for c in &w.codes {
                audio.push_str(&format!("<|{c}|>"));
            }
        }
        words_text = format!("{}<|space|>{words_text}", oute_text::prompt_text(&sw));
    }
    let mut p = format!("<|im_start|>\n<|text_start|>{words_text}<|text_end|>\n<|audio_start|>\n");
    if sp.is_some() {
        p.push_str(&audio);
        p.push_str("<|space|>\n");
    }
    Ok(p)
}

fn map_engine_error(e: EngineError) -> Error {
    match e {
        EngineError::InvalidArgument(m) => Error::invalid(m),
        EngineError::Base(b) => b,
        EngineError::Io(io) => Error::Io(io),
        other => Error::other(other),
    }
}

fn load_speakers() -> Result<Vec<(String, Speaker)>> {
    let v = json::parse(SPEAKERS_JSON)?;
    let Value::Array(all) = v else {
        return Err(Error::format("outetts-speakers.json is not a JSON list"));
    };
    let mut out = Vec::new();
    for o in &all {
        let words: Vec<SWord> = o
            .list("words")
            .map(|ws| {
                ws.iter()
                    .map(|wm| {
                        let codes = wm
                            .list("codes")
                            .map(|cs| cs.iter().map(|c| c.as_i64().unwrap_or(0) as i32).collect())
                            .unwrap_or_default();
                        SWord {
                            word: wm.str("word", "").to_string(),
                            duration: wm.dbl("duration", 0.0),
                            codes,
                        }
                    })
                    .collect()
            })
            .unwrap_or_default();
        let name = o.str("speaker", "").to_string();
        let text = o.str("text", "").to_string();
        // the profile's words must be what the text processor makes of its text, else the prompt cannot be built
        let proc = oute_text::process(&text);
        let mut ok = proc.len() == words.len();
        for i in 0..proc.len().min(words.len()) {
            if ok && proc[i].word != words[i].word {
                ok = false;
            }
        }
        if ok {
            out.push((name.clone(), Speaker { name, text, words }));
        } else {
            eprintln!("outetts: speaker {name} skipped (its words do not match its text)");
        }
    }
    Ok(out)
}

/// Re-export for the unit tests: the built-in speakers as `(name, text, words)`.
#[cfg(test)]
fn speaker_summaries() -> Result<Vec<(String, String, usize)>> {
    Ok(load_speakers()?.into_iter().map(|(n, s)| (n, s.text, s.words.len())).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ten_builtin_voices_load_and_match_their_text() {
        let s = speaker_summaries().unwrap();
        assert_eq!(s.len(), 10);
        assert!(s.iter().any(|(n, _, _)| n == "en_male_1"));
        assert!(s.iter().all(|(_, _, n)| *n > 5));
    }

    #[test]
    fn tiny_whisper_is_not_oute_tts() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../src/test/resources/audio/tiny-whisper");
        assert!(!OuteTts::is_oute_tts(&dir));
    }

    #[test]
    fn the_prompt_for_a_voice_matches_the_documented_shape() {
        let speakers = load_speakers().unwrap();
        let p = prompt_with("Hello, world!", Some("en_male_1"), &speakers).unwrap();
        assert!(p.starts_with("<|im_start|>\n<|text_start|>"));
        assert!(p.contains("<|text_end|>\n<|audio_start|>\n"));
        assert!(p.contains("the<|space|>difference"));
        let tail = p.split("<|text_end|>").next().unwrap();
        assert!(tail.ends_with("hello<|comma|><|space|>world<|exclamation_mark|>"));
        let audio = p.split("<|audio_start|>\n").nth(1).unwrap();
        assert!(audio.starts_with("the<|t_0.23|><|235|>"));
        assert!(audio.ends_with("<|space|>\n"));
        assert!(prompt_with("Hello", None, &speakers).unwrap().ends_with("<|audio_start|>\n"));
        let err = prompt_with("Hello", Some("nobody"), &speakers).unwrap_err();
        assert!(err.to_string().starts_with("unknown voice 'nobody'; available: [en_female_1, en_male_1,"));
        let err = prompt_with("!!!", None, &speakers).unwrap_err();
        assert!(err.to_string().starts_with("nothing to say: the text has no letters or digits"));
    }
}
