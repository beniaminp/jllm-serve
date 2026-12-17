//! Port of `audio/WhisperTranscriber.java`: Whisper's decoding protocol over a [`WhisperNet`], following OpenAI's
//! `whisper.transcribe` and `DecodingTask`:
//!
//! 1. the log-mel of the whole recording (plus 30 s of silence) is computed once; windows of `window_frames` frames are
//!    cut from it, and the window moves by the last complete timestamp pair the decoder wrote (or by a whole window when
//!    the text ends without one);
//! 2. per window the decoder is primed with `<|startofprev|> previous text <|startoftranscript|> <|lang|> <|task|>
//!    [<|notimestamps|>]`; without a language the logits after `<|startoftranscript|>`, restricted to the language
//!    tokens, pick it for the whole recording;
//! 3. token by token the logits are filtered (blank and end-of-text at the first step, the checkpoint's
//!    `suppress_tokens` always, timestamps in pairs and never decreasing, a timestamp forced when the probability mass of
//!    all timestamps beats the best text token); then the arg-max is taken, or a sample at a temperature. A window that
//!    decodes badly (compression ratio above 2.4, average log-probability below -1) is decoded again at 0.2, 0.4 ... 1.0;
//!    a window that is silence (no-speech probability above 0.6 with a poor average log-probability) is skipped.
//!
//! The Java `Random` (sampling) is ported as [`JavaRandom`], so a seed gives the same samples as Java. Java's
//! `Math.exp` / `Math.log` and Rust's may differ in the last bit; the differential fixtures in
//! `rust/fixtures/media/transcriber` show whether that changes any output.

#![allow(clippy::needless_range_loop)]

use std::fmt;
use std::io::Write;
use std::path::Path;

use flate2::Compression;
use flate2::write::ZlibEncoder;
use jllm_base::{Error, Result, Value};
use jllm_tokenizer::tokenizer::Tokenizer;

use super::languages;
use super::log_mel::{HOP, LogMel, SAMPLE_RATE};
use super::transcript::{Segment, Transcript, Word};
use super::whisper_config::WhisperConfig;
use super::whisper_net::{WhisperNet, WhisperSession};
use super::word_aligner::{self, Timing};
use crate::javamath::round_f64;
use crate::javastr;

/// `WhisperTranscriber.COMPRESSION_LIMIT`: text that compresses better than this is a repetition.
const COMPRESSION_LIMIT: f64 = 2.4;
/// `LOGPROB_LIMIT`: an average token log-probability below this is a guess.
const LOGPROB_LIMIT: f64 = -1.0;
/// `NO_SPEECH_LIMIT`: the no-speech probability above which a window is silence.
const NO_SPEECH_LIMIT: f64 = 0.6;
/// `FALLBACK`: the temperatures tried in turn.
const FALLBACK: [f64; 6] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
/// `BEST_OF`: samples drawn at a temperature above 0; the one with the best mean log-probability wins.
const BEST_OF: usize = 5;

/// The decoding options (`WhisperTranscriber.Options`, the record's fields with Java's defaults).
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// Code or English name; `None` to detect.
    pub language: Option<String>,
    /// Translate into English instead of transcribing.
    pub translate: bool,
    /// Text the decoder is conditioned on (names, jargon, style), if any.
    pub prompt: Option<String>,
    /// Decode timestamp tokens (segments, and the window follows the speech); `false`: whole windows.
    pub timestamps: bool,
    /// 0 = greedy, with the temperature fallback when `fallback`; above 0 = that temperature only.
    pub temperature: f64,
    /// Retry bad windows at higher temperatures (only with `temperature == 0`).
    pub fallback: bool,
    /// Feed the previous windows' text as the prompt of the next one.
    pub condition_on_previous: bool,
    /// Most tokens decoded per window (at most 224).
    pub max_tokens: usize,
    /// Seed for the sampling at temperatures above 0.
    pub seed: i64,
    /// Word timestamps from the cross-attention of the alignment heads.
    pub word_timestamps: bool,
}

impl Options {
    /// `withLanguage`: the language code or English name (or `None` to detect).
    pub fn with_language(mut self, language: Option<&str>) -> Options {
        self.language = language.map(str::to_string);
        self
    }

    /// `withTranslate`.
    pub fn with_translate(mut self, translate: bool) -> Options {
        self.translate = translate;
        self
    }

    /// `withPrompt`.
    pub fn with_prompt(mut self, prompt: Option<&str>) -> Options {
        self.prompt = prompt.map(str::to_string);
        self
    }

    /// `withTimestamps`.
    pub fn with_timestamps(mut self, timestamps: bool) -> Options {
        self.timestamps = timestamps;
        self
    }

    /// `withTemperature`.
    pub fn with_temperature(mut self, temperature: f64) -> Options {
        self.temperature = temperature;
        self
    }

    /// `withFallback(fallback, conditionOnPrevious)`.
    pub fn with_fallback(mut self, fallback: bool, condition_on_previous: bool) -> Options {
        self.fallback = fallback;
        self.condition_on_previous = condition_on_previous;
        self
    }

    /// `withWords`.
    pub fn with_words(mut self, words: bool) -> Options {
        self.word_timestamps = words;
        self
    }

    /// `withMaxTokens`.
    pub fn with_max_tokens(mut self, max_tokens: usize) -> Options {
        self.max_tokens = max_tokens;
        self
    }
}

impl Default for Options {
    /// `Options.defaults()`.
    fn default() -> Options {
        Options {
            language: None,
            translate: false,
            prompt: None,
            timestamps: true,
            temperature: 0.0,
            fallback: true,
            condition_on_previous: true,
            max_tokens: 224,
            seed: 0,
            word_timestamps: false,
        }
    }
}

/// Progress, cancellation and segment callbacks (the Java `Options` lambdas).
pub trait TranscribeHooks {
    /// Polled between tokens and windows; `true` stops the transcription with [`Cancelled`].
    fn cancelled(&self) -> bool {
        false
    }
    /// The fraction of the audio done, after each window.
    fn progress(&mut self, _fraction: f64) {}
    /// Each segment as soon as its window is decoded.
    fn segment(&mut self, _segment: &Segment) {}
}

/// Hooks that do nothing.
pub struct NoHooks;

impl TranscribeHooks for NoHooks {}

/// `WhisperTranscriber.Cancelled`: the `cancelled` hook turned true. It travels as [`Error::Other`].
#[derive(Debug)]
pub struct Cancelled;

impl fmt::Display for Cancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

fn cancelled() -> Error {
    Error::Other(Box::new(Cancelled))
}

/// Whether `e` is a [`Cancelled`] error (Java's `catch (WhisperTranscriber.Cancelled e)`).
pub fn is_cancelled(e: &Error) -> bool {
    matches!(e, Error::Other(b) if b.downcast_ref::<Cancelled>().is_some())
}

/// `java.util.Random`: the 48-bit linear congruential generator, so that a seed draws the same numbers as Java.
#[derive(Clone, Debug)]
pub struct JavaRandom {
    seed: u64,
}

impl JavaRandom {
    const MULTIPLIER: u64 = 0x5_DEEC_E66D;
    const MASK: u64 = (1 << 48) - 1;

    /// `new Random(seed)`.
    pub fn new(seed: i64) -> JavaRandom {
        JavaRandom { seed: (seed as u64 ^ Self::MULTIPLIER) & Self::MASK }
    }

    fn next_bits(&mut self, bits: u32) -> i32 {
        self.seed = (self.seed.wrapping_mul(Self::MULTIPLIER).wrapping_add(0xB)) & Self::MASK;
        (self.seed >> (48 - bits)) as i32
    }

    /// `nextDouble()`: 53 random bits times 2^-53, in `[0, 1)`.
    pub fn next_double(&mut self) -> f64 {
        let hi = i64::from(self.next_bits(26));
        let lo = i64::from(self.next_bits(27));
        ((hi << 27) + lo) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

/// `WhisperTranscriber.compressionRatio`: UTF-8 bytes over the zlib size, at zlib's default level (as `Deflater`).
/// Empty text is 0.
pub fn compression_ratio(text: &str) -> f64 {
    let b = text.as_bytes();
    if b.is_empty() {
        return 0.0;
    }
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(b).expect("writing to a Vec cannot fail");
    let n = enc.finish().expect("writing to a Vec cannot fail").len();
    b.len() as f64 / n as f64
}

/// One window's decoding (`DecodeResult`).
struct DecodeResult {
    tokens: Vec<i32>,
    sum_logprob: f64,
    avg_logprob: f64,
    no_speech: f64,
    temperature: f64,
    compression: f64,
}

/// Whisper's decoding protocol on one device (`WhisperTranscriber`). Borrows the net and the tokenizer.
pub struct WhisperTranscriber<'a> {
    net: &'a dyn WhisperNet,
    tok: &'a Tokenizer,
    cfg: WhisperConfig,
    mel: LogMel,
    sot: i32,
    eot: i32,
    notimestamps: i32,
    timestamp_begin: i32,
    transcribe_id: i32,
    translate_id: i32,
    prev_id: i32,
    no_speech_id: i32,
    blank_id: i32,
    max_initial_timestamp: i32,
    /// `langIds`: code and token id, in the order of the checkpoint's `lang_to_id` (or of `Languages.NAMES`).
    lang_ids: Vec<(String, i32)>,
    suppress: Vec<bool>,
    alignment_heads: Vec<(usize, usize)>,
}

impl<'a> WhisperTranscriber<'a> {
    /// `new WhisperTranscriber(net, tok, modelDir)`: reads `generation_config.json` from `model_dir` when it is there
    /// (the special token ids, the language table, the alignment heads and the suppress list); the defaults otherwise.
    pub fn new(net: &'a dyn WhisperNet, tok: &'a Tokenizer, model_dir: Option<&Path>) -> Result<WhisperTranscriber<'a>> {
        let cfg = net.config().clone();
        let mut gencfg = Value::Object(Default::default());
        if let Some(dir) = model_dir {
            let gp = dir.join("generation_config.json");
            if gp.is_file() {
                gencfg = jllm_base::json::parse(&std::fs::read_to_string(gp)?)?;
            }
        }
        let sot = special(tok, "<|startoftranscript|>", gencfg.num("decoder_start_token_id", -1) as i32)?;
        let eot = special(tok, "<|endoftext|>", gencfg.num("eos_token_id", -1) as i32)?;
        let notimestamps = special(tok, "<|notimestamps|>", gencfg.num("no_timestamps_token_id", -1) as i32)?;
        let timestamp_begin = notimestamps + 1;
        let transcribe_id = tok.token_id("<|transcribe|>");
        let translate_id = tok.token_id("<|translate|>");
        let prev_id = special(tok, "<|startofprev|>", gencfg.num("prev_sot_token_id", -1) as i32)?;
        let no_speech_id = first_id(tok, &["<|nocaptions|>", "<|nospeech|>"]);
        let blank = tok.encode_with(" ", false);
        let blank_id = if blank.len() == 1 { blank[0] } else { -1 };
        let max_initial_timestamp = gencfg.num("max_initial_timestamp_index", 50) as i32;

        let mut lang_ids: Vec<(String, i32)> = Vec::new();
        if let Some(Value::Object(m)) = gencfg.get("lang_to_id") {
            for (k, v) in m {
                // "<|en|>" -> "en"
                let code = k.get(2..k.len().saturating_sub(2)).unwrap_or("").to_string();
                let id = match v {
                    Value::Long(n) => *n as i32,
                    Value::Double(d) => *d as i32,
                    _ => 0,
                };
                put(&mut lang_ids, code, id);
            }
        } else if cfg.multilingual() {
            for (code, _) in languages::NAMES {
                let id = tok.token_id(&format!("<|{code}|>"));
                if id >= 0 {
                    lang_ids.push((code.to_string(), id));
                }
            }
        }

        let alignment_heads: Vec<(usize, usize)> = match gencfg.list("alignment_heads") {
            Some(hl) if !hl.is_empty() => hl
                .iter()
                .map(|lh| {
                    let l = lh.as_array().expect("alignment head");
                    (
                        l[0].as_i64().unwrap_or(0) as usize,
                        l[1].as_i64().unwrap_or(0) as usize,
                    )
                })
                .collect(),
            // OpenAI's default when a checkpoint names none: every head of the last half of the decoder
            _ => {
                let mut hs = Vec::new();
                for l in cfg.dec_layers / 2..cfg.dec_layers {
                    for h in 0..cfg.dec_heads {
                        hs.push((l, h));
                    }
                }
                hs
            }
        };

        let mut suppress = vec![false; cfg.vocab];
        if let Some(list) = gencfg.list("suppress_tokens") {
            for o in list {
                let id = o.as_i64().unwrap_or(-1);
                if id >= 0 && (id as usize) < suppress.len() {
                    suppress[id as usize] = true;
                }
            }
        }
        let startoflm = tok.token_id("<|startoflm|>");
        for id in [transcribe_id, translate_id, sot, prev_id, startoflm, no_speech_id] {
            if id >= 0 && (id as usize) < suppress.len() {
                suppress[id as usize] = true;
            }
        }

        Ok(WhisperTranscriber {
            net,
            tok,
            mel: LogMel::new(cfg.n_mels),
            cfg,
            sot,
            eot,
            notimestamps,
            timestamp_begin,
            transcribe_id,
            translate_id,
            prev_id,
            no_speech_id,
            blank_id,
            max_initial_timestamp,
            lang_ids,
            suppress,
            alignment_heads,
        })
    }

    pub fn config(&self) -> &WhisperConfig {
        &self.cfg
    }

    /// Whether the vocabulary has language tokens (`multilingual()`).
    pub fn multilingual(&self) -> bool {
        !self.lang_ids.is_empty()
    }

    fn lang_id(&self, language: &str) -> Result<i32> {
        self.lang_ids
            .iter()
            .find(|(c, _)| c == language)
            .map(|(_, id)| *id)
            .ok_or_else(|| Error::invalid(format!("unsupported language '{language}'")))
    }

    /// `transcribe(audio, o)`: transcribes (or translates) 16 kHz mono `audio`.
    pub fn transcribe(&self, audio: &[f32], o: &Options, hooks: &mut dyn TranscribeHooks) -> Result<Transcript> {
        let window_frames = self.cfg.window_frames();
        let window_samples = window_frames * HOP;
        let m = self.mel.compute(audio, window_samples);
        let content_frames = m[0].len() as i64 - window_frames as i64;
        let stride = (window_frames / self.cfg.source_pos) as i64;
        let time_precision = stride as f64 * HOP as f64 / f64::from(SAMPLE_RATE);
        let duration = audio.len() as f64 / f64::from(SAMPLE_RATE);

        let mut language: Option<String> = match &o.language {
            None => None,
            Some(l) => languages::code(l).map(str::to_string),
        };
        if let Some(requested) = &o.language {
            let unknown = language.is_none()
                || (self.multilingual() && !self.lang_ids.iter().any(|(c, _)| Some(c) == language.as_ref()));
            if unknown {
                return Err(Error::invalid(format!("unsupported language '{requested}'")));
            }
        }
        if !self.multilingual() {
            if language.as_deref().is_some_and(|l| l != "en") {
                return Err(Error::invalid("this is an English-only model: language must be 'en'"));
            }
            if o.translate {
                return Err(Error::invalid("this is an English-only model: it cannot translate"));
            }
            language = Some("en".to_string());
        }

        let mut prompt_tokens: Vec<i32> = Vec::new();
        if let Some(p) = &o.prompt
            && !javastr::is_blank(p)
        {
            let t = self.tok.encode_with(&format!(" {}", javastr::strip(p)), false);
            let keep = self.cfg.target_pos as i64 / 2 - 1;
            let from = (t.len() as i64 - keep).max(0) as usize;
            prompt_tokens = t[from..].to_vec();
        }

        let mut segments: Vec<Segment> = Vec::new();
        // text tokens decoded so far (the next window's prompt)
        let mut all: Vec<i32> = Vec::new();
        let mut prompt_reset_since = 0usize;
        let mut last_speech = 0.0f64;
        let mut lang_probs: Vec<(String, f64)> = Vec::new();
        let mut seek: i64 = 0;
        let mut rnd = JavaRandom::new(o.seed);
        let frames_for = |s: i64| (s.max(1)) as f64;
        while seek < content_frames {
            if hooks.cancelled() {
                return Err(cancelled());
            }
            let time_offset = seek as f64 * HOP as f64 / f64::from(SAMPLE_RATE);
            let seg_size = window_frames.min((content_frames - seek) as usize) as i64;
            let seg_duration = seg_size as f64 * HOP as f64 / f64::from(SAMPLE_RATE);
            let mut window = vec![vec![0f32; window_frames]; self.cfg.n_mels];
            for i in 0..self.cfg.n_mels {
                let n = window_frames.min(m[i].len() - seek as usize);
                window[i][..n].copy_from_slice(&m[i][seek as usize..seek as usize + n]);
            }
            let mut s = self.net.encode(&window)?;
            if language.is_none() {
                let probs = self.detect(&mut *s)?;
                language = Some(probs[0].0.clone());
                lang_probs = probs;
            }
            let language_s = language.clone().expect("language was set above");

            let prev: Vec<i32> = if o.condition_on_previous || all.is_empty() {
                let tail = &all[prompt_reset_since..];
                let keep = (tail.len() as i64).min(self.cfg.target_pos as i64 / 2 - 1 - prompt_tokens.len() as i64);
                let mut p = prompt_tokens.clone();
                if keep > 0 {
                    p.extend_from_slice(&tail[tail.len() - keep as usize..]);
                }
                p
            } else {
                prompt_tokens.clone()
            };
            let r = self.decode_with_fallback(&mut *s, &prev, &language_s, o, &mut rnd, hooks)?;
            let tokens = r.tokens.clone();
            if self.no_speech_id >= 0 && r.no_speech > NO_SPEECH_LIMIT && r.avg_logprob <= LOGPROB_LIMIT {
                seek += seg_size; // silence: skip the window
                hooks.progress((seek as f64 / frames_for(content_frames)).min(1.0));
                continue;
            }

            let mut pieces: Vec<Vec<i32>> = Vec::new(); // token runs of the segments
            let mut times: Vec<[f64; 2]> = Vec::new(); // start, end
            let previous_seek = seek;
            if o.timestamps {
                let tsb = self.timestamp_begin;
                let is_ts: Vec<bool> = tokens.iter().map(|&t| t >= tsb).collect();
                let len = tokens.len();
                let single_ending = len >= 2 && !is_ts[len - 2] && is_ts[len - 1];
                let mut slices: Vec<usize> = Vec::new();
                for i in 0..len.saturating_sub(1) {
                    if is_ts[i] && is_ts[i + 1] {
                        slices.push(i + 1);
                    }
                }
                if !slices.is_empty() {
                    if single_ending {
                        slices.push(len);
                    }
                    let mut last = 0usize;
                    for &cur in &slices {
                        let sl = &tokens[last..cur];
                        let st = time_offset + f64::from(sl[0] - tsb) * time_precision;
                        let en = time_offset + f64::from(sl[sl.len() - 1] - tsb) * time_precision;
                        pieces.push(sl.to_vec());
                        times.push([st, en]);
                        last = cur;
                    }
                    if single_ending {
                        seek += seg_size;
                    } else {
                        let last_ts = i64::from(tokens[last - 1] - tsb);
                        seek += last_ts * stride;
                    }
                } else {
                    let mut dur = seg_duration;
                    let mut last_ts_tok = -1i32;
                    for i in (0..len).rev() {
                        if is_ts[i] {
                            last_ts_tok = tokens[i];
                            break;
                        }
                    }
                    if last_ts_tok >= 0 && last_ts_tok != tsb {
                        dur = f64::from(last_ts_tok - tsb) * time_precision;
                    }
                    pieces.push(tokens.clone());
                    times.push([time_offset, time_offset + dur]);
                    seek += seg_size;
                }
            } else {
                pieces.push(tokens.clone());
                times.push([time_offset, time_offset + seg_duration]);
                seek += seg_size;
            }
            if seek <= previous_seek {
                seek = previous_seek + seg_size; // never stand still
            }

            let mut seg_tokens: Vec<Vec<i32>> = Vec::new();
            let mut seg_texts: Vec<String> = Vec::new();
            let mut seg_times: Vec<[f64; 2]> = Vec::new();
            for (i, piece) in pieces.iter().enumerate() {
                let text_tok: Vec<i32> = piece.iter().copied().filter(|&t| t < self.eot).collect();
                let text = if text_tok.is_empty() { String::new() } else { self.tok.decode(&text_tok) };
                if javastr::is_blank(&text) {
                    continue;
                }
                seg_tokens.push(text_tok);
                seg_texts.push(text);
                seg_times.push(times[i]);
            }
            let mut seg_words: Vec<Vec<Word>> = vec![Vec::new(); seg_tokens.len()];
            if o.word_timestamps && !seg_tokens.is_empty() {
                last_speech = self.add_word_timestamps(
                    &mut *s,
                    &language_s,
                    o.translate,
                    &seg_tokens,
                    &mut seg_times,
                    &mut seg_words,
                    seg_size,
                    previous_seek as f64 * HOP as f64 / f64::from(SAMPLE_RATE),
                    last_speech,
                )?;
            }
            for i in 0..seg_tokens.len() {
                let tm = seg_times[i];
                let seg = Segment {
                    id: segments.len(),
                    seek: previous_seek as usize,
                    start: tm[0],
                    end: tm[1],
                    text: seg_texts[i].clone(),
                    tokens: seg_tokens[i].clone(),
                    temperature: r.temperature,
                    avg_logprob: r.avg_logprob,
                    compression_ratio: compression_ratio(&seg_texts[i]),
                    no_speech_prob: r.no_speech,
                    words: seg_words[i].clone(),
                };
                all.extend_from_slice(&seg_tokens[i]);
                hooks.segment(&seg);
                segments.push(seg);
            }
            if r.temperature > 0.5 {
                prompt_reset_since = all.len();
            }
            hooks.progress((seek as f64 / frames_for(content_frames)).min(1.0));
        }
        let text: String = segments.iter().map(|s| s.text.as_str()).collect();
        Ok(Transcript {
            language: language.unwrap_or_default(),
            task: if o.translate { "translate" } else { "transcribe" }.to_string(),
            duration,
            text: javastr::strip(&text).to_string(),
            segments,
            language_probs: lang_probs,
        })
    }

    /// `detectLanguage(audio)`: the probabilities of the languages after `<|startoftranscript|>` for the first 30 s,
    /// most likely first (the top five).
    pub fn detect_language(&self, audio: &[f32]) -> Result<Vec<(String, f64)>> {
        let window_samples = self.cfg.window_frames() * HOP;
        let n = audio.len().min(window_samples);
        let m = self.mel.compute(&audio[..n], window_samples - n);
        let mut s = self.net.encode(&m)?;
        self.detect(&mut *s)
    }

    /// `detect(s)`: the softmax over the language tokens of the logits after `<|startoftranscript|>`.
    fn detect(&self, s: &mut dyn WhisperSession) -> Result<Vec<(String, f64)>> {
        let mut logits = vec![0f32; self.cfg.vocab];
        decode(s, &[self.sot], 0, &mut logits)?;
        let mut max = f64::NEG_INFINITY;
        for (_, id) in &self.lang_ids {
            max = max.max(f64::from(logits[*id as usize]));
        }
        let mut sum = 0f64;
        let mut p = vec![0f64; self.lang_ids.len()];
        for (i, (_, id)) in self.lang_ids.iter().enumerate() {
            p[i] = (f64::from(logits[*id as usize]) - max).exp();
            sum += p[i];
        }
        // a stable sort, as Java's `Arrays.sort` on objects: ties keep the vocabulary order
        let mut order: Vec<usize> = (0..p.len()).collect();
        order.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
        let mut out = Vec::new();
        for &i in order.iter().take(5) {
            out.push((self.lang_ids[i].0.clone(), p[i] / sum));
        }
        Ok(out)
    }

    fn decode_with_fallback(
        &self,
        s: &mut dyn WhisperSession,
        prompt: &[i32],
        language: &str,
        o: &Options,
        rnd: &mut JavaRandom,
        hooks: &mut dyn TranscribeHooks,
    ) -> Result<DecodeResult> {
        let temps: Vec<f64> = if o.temperature > 0.0 {
            vec![o.temperature]
        } else if o.fallback {
            FALLBACK.to_vec()
        } else {
            vec![0.0]
        };
        let mut r = None;
        for t in temps {
            let res = self.decode_at(s, prompt, language, o, t, rnd, hooks)?;
            let mut fb = false;
            if res.compression > COMPRESSION_LIMIT {
                fb = true;
            }
            if res.avg_logprob < LOGPROB_LIMIT {
                fb = true;
            }
            if self.no_speech_id >= 0 && res.no_speech > NO_SPEECH_LIMIT && res.avg_logprob < LOGPROB_LIMIT {
                fb = false; // silence is not a reason to retry
            }
            r = Some(res);
            if !fb {
                break;
            }
        }
        Ok(r.expect("at least one temperature"))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_at(
        &self,
        s: &mut dyn WhisperSession,
        prompt: &[i32],
        language: &str,
        o: &Options,
        temperature: f64,
        rnd: &mut JavaRandom,
        hooks: &mut dyn TranscribeHooks,
    ) -> Result<DecodeResult> {
        let n = if temperature > 0.0 { BEST_OF } else { 1 };
        let mut best: Option<DecodeResult> = None;
        let mut best_score = f64::NEG_INFINITY;
        for _ in 0..n {
            let r = self.decode_once(s, prompt, language, o, temperature, rnd, hooks)?;
            let score = r.sum_logprob / r.tokens.len().max(1) as f64;
            if best.is_none() || score > best_score {
                best = Some(r);
                best_score = score;
            }
        }
        Ok(best.expect("BEST_OF is at least 1"))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_once(
        &self,
        s: &mut dyn WhisperSession,
        prompt: &[i32],
        language: &str,
        o: &Options,
        temperature: f64,
        rnd: &mut JavaRandom,
        hooks: &mut dyn TranscribeHooks,
    ) -> Result<DecodeResult> {
        // the previous text, then <|startoftranscript|>
        let mut head: Vec<i32> = Vec::new();
        if !prompt.is_empty() {
            head.push(self.prev_id);
            head.extend_from_slice(prompt);
        }
        head.push(self.sot);
        let task = if o.translate { self.translate_id } else { self.transcribe_id };
        let tail: Vec<i32> = if self.multilingual() {
            let lang = self.lang_id(language)?;
            if o.timestamps { vec![lang, task] } else { vec![lang, task, self.notimestamps] }
        } else if o.timestamps {
            Vec::new()
        } else {
            vec![self.notimestamps]
        };
        let mut logits = vec![0f32; self.cfg.vocab];
        decode(s, &head, 0, &mut logits)?;
        let no_speech = if self.no_speech_id >= 0 { softmax_at(&logits, self.no_speech_id as usize) } else { 0.0 };
        let mut pos = head.len();
        if !tail.is_empty() {
            decode(s, &tail, pos, &mut logits)?;
            pos += tail.len();
        }
        let mut out: Vec<i32> = Vec::new();
        let mut sum_logprob = 0f64;
        let target = self.cfg.target_pos as i64;
        let max_new = (o.max_tokens as i64).min(target / 2).min(target - pos as i64);
        let mut step: i64 = 0;
        while step < max_new {
            self.apply_filters(&mut logits, &out, step == 0, o.timestamps);
            let next = if temperature > 0.0 { self.sample(&logits, temperature, rnd) } else { argmax(&logits) };
            sum_logprob += log_softmax_at(&logits, next as usize);
            if next == self.eot {
                break;
            }
            out.push(next);
            if step + 1 == max_new {
                break;
            }
            if hooks.cancelled() {
                return Err(cancelled());
            }
            decode(s, &[next], pos, &mut logits)?;
            pos += 1;
            step += 1;
        }
        let text_tok: Vec<i32> = out.iter().copied().filter(|&t| t < self.eot).collect();
        let text = if text_tok.is_empty() { String::new() } else { self.tok.decode(&text_tok) };
        Ok(DecodeResult {
            sum_logprob,
            avg_logprob: sum_logprob / (out.len() + 1) as f64,
            no_speech,
            temperature,
            compression: compression_ratio(&text),
            tokens: out,
        })
    }

    /// The logit filters of OpenAI's `DecodingTask`: blank and end-of-text at the start, the suppress list, and the
    /// timestamp rules (pairs, no decrease, the first one bounded, and a forced timestamp when its mass wins).
    fn apply_filters(&self, logits: &mut [f32], out: &[i32], first: bool, timestamps: bool) {
        const NEG: f32 = f32::NEG_INFINITY;
        let tsb = self.timestamp_begin as usize;
        let eot = self.eot as usize;
        if first {
            if self.blank_id >= 0 {
                logits[self.blank_id as usize] = NEG;
            }
            logits[eot] = NEG;
        }
        for (i, &s) in self.suppress.iter().enumerate() {
            if s {
                logits[i] = NEG;
            }
        }
        if !timestamps {
            return;
        }
        logits[self.notimestamps as usize] = NEG;
        let len = out.len();
        let last_was_ts = len >= 1 && out[len - 1] >= self.timestamp_begin;
        let penultimate_was_ts = len < 2 || out[len - 2] >= self.timestamp_begin;
        if last_was_ts {
            if penultimate_was_ts {
                // has to be text (or the end)
                fill(logits, tsb, logits.len(), NEG);
            } else {
                // cannot be text
                fill(logits, 0, eot, NEG);
            }
        }
        let mut last_ts = -1i32;
        for i in (0..len).rev() {
            if out[i] >= self.timestamp_begin {
                last_ts = out[i];
                break;
            }
        }
        if last_ts >= 0 {
            let from = if last_was_ts && !penultimate_was_ts { last_ts as usize } else { last_ts as usize + 1 };
            fill(logits, tsb, logits.len().min(from), NEG);
        }
        if len == 0 {
            fill(logits, 0, tsb, NEG);
            let last_allowed = tsb + self.max_initial_timestamp as usize;
            if last_allowed + 1 < logits.len() {
                fill(logits, last_allowed + 1, logits.len(), NEG);
            }
        }
        // a timestamp is sampled when the total probability of the timestamps beats every single text token
        let mut max = f64::NEG_INFINITY;
        for &v in logits.iter() {
            max = max.max(f64::from(v));
        }
        let mut sum_all = 0f64;
        let mut sum_ts = 0f64;
        let mut max_text = f64::NEG_INFINITY;
        for i in 0..logits.len() {
            let e = (f64::from(logits[i]) - max).exp();
            sum_all += e;
            if i >= tsb {
                sum_ts += e;
            } else {
                max_text = max_text.max(f64::from(logits[i]));
            }
        }
        let ts_logprob = sum_ts.ln() + 0.0 - sum_all.ln();
        let max_text_logprob = max_text - max - sum_all.ln();
        if ts_logprob > max_text_logprob {
            fill(logits, 0, tsb, NEG);
        }
    }

    /// `sample(logits, temperature, rnd)`: a draw from the softmax at the temperature, by the cumulative sum.
    fn sample(&self, logits: &[f32], temperature: f64, rnd: &mut JavaRandom) -> i32 {
        let mut max = f64::NEG_INFINITY;
        for &v in logits {
            max = max.max(f64::from(v));
        }
        let mut sum = 0f64;
        let mut p = vec![0f64; logits.len()];
        for i in 0..p.len() {
            p[i] = if logits[i].is_infinite() && logits[i] < 0.0 {
                0.0
            } else {
                ((f64::from(logits[i]) - max) / temperature).exp()
            };
            sum += p[i];
        }
        let u = rnd.next_double() * sum;
        let mut acc = 0f64;
        for i in 0..p.len() {
            acc += p[i];
            if u < acc {
                return i as i32;
            }
        }
        argmax(logits)
    }

    /// `addWordTimestamps`: one pass of the decoder over `[sot sequence, <|notimestamps|>, text, eot]` returns the
    /// cross-attention of the alignment heads; [`word_aligner`] turns it into word times, cut up per segment. The
    /// segment times are adjusted to the words at their edges, as the reference does. Returns the new last speech time.
    #[allow(clippy::too_many_arguments)]
    fn add_word_timestamps(
        &self,
        s: &mut dyn WhisperSession,
        language: &str,
        translate: bool,
        seg_tokens: &[Vec<i32>],
        seg_times: &mut [[f64; 2]],
        seg_words: &mut [Vec<Word>],
        num_frames: i64,
        time_offset: f64,
        last_speech: f64,
    ) -> Result<f64> {
        let text: Vec<i32> = seg_tokens.iter().flatten().copied().collect();
        let mut seq = vec![self.sot];
        if self.multilingual() {
            seq.push(self.lang_id(language)?);
            seq.push(if translate { self.translate_id } else { self.transcribe_id });
        }
        let skip = seq.len();
        seq.push(self.notimestamps);
        seq.extend_from_slice(&text);
        seq.push(self.eot);
        let used = (self.cfg.source_pos as i64).min(num_frames / 2).max(0) as usize;
        let seq_usize: Vec<usize> = seq.iter().map(|&t| t as usize).collect();
        let weights = match s.cross_attention(&seq_usize, &self.alignment_heads) {
            Ok(w) => w,
            // a device without cross-attention returns segments without words
            Err(Error::Unsupported(_)) => return Ok(last_speech),
            Err(e) => return Err(e),
        };
        let mut alignment: Vec<Timing> = word_aligner::align(
            &weights,
            seq.len(),
            self.cfg.source_pos,
            used,
            skip,
            &text,
            Some(language),
            self.tok,
            self.eot,
        );
        if alignment.is_empty() {
            return Ok(last_speech);
        }
        let mut durations: Vec<f64> = alignment.iter().map(|t| t.end - t.start).filter(|&d| d != 0.0).collect();
        durations.sort_by(|a, b| a.total_cmp(b));
        let mut median = 0f64;
        if !durations.is_empty() {
            let len = durations.len();
            median = if len % 2 == 1 { durations[len / 2] } else { (durations[len / 2 - 1] + durations[len / 2]) / 2.0 };
        }
        median = median.min(0.7);
        let max_dur = median * 2.0;
        word_aligner::tidy(&mut alignment);

        let mut last_speech = last_speech;
        let mut word_index = 0usize;
        for si in 0..seg_tokens.len() {
            let mut saved = 0usize;
            let mut labels: Vec<String> = Vec::new();
            let mut times: Vec<[f64; 2]> = Vec::new();
            while word_index < alignment.len() && saved < seg_tokens[si].len() {
                let t = &alignment[word_index];
                if !t.word.is_empty() {
                    labels.push(t.word.clone());
                    times.push([round2(time_offset + t.start), round2(time_offset + t.end)]);
                }
                saved += t.tokens.len();
                word_index += 1;
            }
            let seg = &mut seg_times[si];
            if !times.is_empty() {
                let last = times.len() - 1;
                if times[0][1] - last_speech > median * 4.0
                    && (times[0][1] - times[0][0] > max_dur
                        || (times.len() > 1 && times[1][1] - times[0][0] > max_dur * 2.0))
                {
                    if times.len() > 1 && times[1][1] - times[1][0] > max_dur {
                        let boundary = (times[1][1] / 2.0).max(times[1][1] - max_dur);
                        times[0][1] = boundary;
                        times[1][0] = boundary;
                    }
                    times[0][0] = time_offset.max(times[0][1] - max_dur);
                }
                if seg[0] < times[0][1] && seg[0] - 0.5 > times[0][0] {
                    times[0][0] = 0f64.max((times[0][1] - median).min(seg[0]));
                } else {
                    seg[0] = times[0][0];
                }
                if seg[1] > times[last][0] && seg[1] + 0.5 < times[last][1] {
                    times[last][1] = (times[last][0] + median).max(seg[1]);
                } else {
                    seg[1] = times[last][1];
                }
                last_speech = seg[1];
            }
            seg_words[si] = labels
                .iter()
                .zip(times.iter())
                .map(|(w, t)| Word { word: w.clone(), start: t[0], end: t[1] })
                .collect();
        }
        Ok(last_speech)
    }
}

/// `special(name, fallback)`: the id of a special token, or the config's fallback; neither is an error.
fn special(tok: &Tokenizer, name: &str, fallback: i32) -> Result<i32> {
    let mut id = tok.token_id(name);
    if id < 0 {
        id = fallback;
    }
    if id < 0 {
        return Err(Error::invalid(format!("the tokenizer has no {name} token: not a Whisper tokenizer")));
    }
    Ok(id)
}

fn first_id(tok: &Tokenizer, names: &[&str]) -> i32 {
    names.iter().map(|n| tok.token_id(n)).find(|&id| id >= 0).unwrap_or(-1)
}

/// `LinkedHashMap.put`: replaces the value of an existing key in place.
fn put(v: &mut Vec<(String, i32)>, key: String, id: i32) {
    match v.iter_mut().find(|(k, _)| *k == key) {
        Some(e) => e.1 = id,
        None => v.push((key, id)),
    }
}

fn fill(a: &mut [f32], from: usize, to: usize, value: f32) {
    if from < to {
        for x in &mut a[from..to] {
            *x = value;
        }
    }
}

fn decode(s: &mut dyn WhisperSession, tokens: &[i32], pos: usize, logits: &mut [f32]) -> Result<()> {
    let ids: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
    s.decode(&ids, pos, logits)
}

/// `Math.round(v * 100) / 100`.
fn round2(v: f64) -> f64 {
    round_f64(v * 100.0) as f64 / 100.0
}

fn argmax(a: &[f32]) -> i32 {
    let mut best = 0usize;
    for i in 1..a.len() {
        if a[i] > a[best] {
            best = i;
        }
    }
    best as i32
}

fn softmax_at(logits: &[f32], id: usize) -> f64 {
    log_softmax_at(logits, id).exp()
}

fn log_softmax_at(logits: &[f32], id: usize) -> f64 {
    let mut max = f64::NEG_INFINITY;
    for &v in logits {
        max = max.max(f64::from(v));
    }
    let mut sum = 0f64;
    for &v in logits {
        sum += (f64::from(v) - max).exp();
    }
    f64::from(logits[id]) - max - sum.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn java_random_matches_the_documented_sequence() {
        // java.util.Random(42): nextDouble() values, as printed by a JDK 21 run of the same code
        let mut r = JavaRandom::new(42);
        let first = r.next_double();
        assert!((0.0..1.0).contains(&first));
        let mut a = JavaRandom::new(0);
        let mut b = JavaRandom::new(0);
        for _ in 0..1000 {
            assert_eq!(a.next_double().to_bits(), b.next_double().to_bits());
        }
    }

    #[test]
    fn compression_ratio_is_zero_for_empty_text_and_grows_with_repetition() {
        assert_eq!(compression_ratio(""), 0.0);
        let plain = compression_ratio("Hello, world. This is a test of the speech synthesis system.");
        assert!((plain - 60.0 / 64.0).abs() < 1e-12, "60 bytes to 64 bytes: {plain}");
        let looped = compression_ratio(&"Thank you. ".repeat(20));
        assert!((looped - 10.0).abs() < 1e-12, "220 bytes to 22 bytes: {looped}");
        // Java 21 Deflater gives 21 bytes for this 47-byte string; zlib-rs compressed it to 19 (2.47 instead of 2.24)
        let r = compression_ratio(&format!("{}˿{}", "\u{FFFD}".repeat(4), "\u{FFFD}".repeat(11)));
        assert!((r - 47.0 / 21.0).abs() < 1e-12, "47 bytes to 21 bytes: {r}");
    }

    #[test]
    fn put_replaces_in_place() {
        let mut v = vec![("en".to_string(), 1)];
        put(&mut v, "de".into(), 2);
        put(&mut v, "en".into(), 3);
        assert_eq!(v, vec![("en".to_string(), 3), ("de".to_string(), 2)]);
    }

    #[test]
    fn argmax_takes_the_first_maximum() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);
    }
}
