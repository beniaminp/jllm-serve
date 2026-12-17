//! Port of `server/AudioRoutes.java` (and the endpoint logic of `audio/AudioApi.java` it calls):
//! `POST /v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/audio/speech` and `GET /api/audio/models`.
//!
//! The audio front end (`AudioDecoder`, `Wav`, `Resampler`), the Whisper transcriber (`WhisperTranscriber` of A3)
//! and the reply encoding (`AudioEncoder`) already exist in `jllm-media` and are wired here. The text-to-speech models
//! (`OuteTTS`, `WavTokenizerDecoder`, `TimeStretch`) belong to WP A4; a [`SpeechModel`] is the A4 seam and
//! [`UnavailableSpeechModel`] returns an explicit WP A4 error at the synthesis boundary after all request validation.
#![forbid(unsafe_code)]

use crate::media_common::{is_blank, jdbl, jnum, jstr};
use crate::multipart;
use crate::request::Request;
use crate::response::Response;
use jllm_base::{json, Error, Result, Settings, Value};
use jllm_media::audio::encoder;
use jllm_media::audio::whisper_transcriber::{Cancelled, Options as TranscribeOptions, TranscribeHooks, WhisperTranscriber};
use jllm_media::audio::transcript::FORMATS as TRANSCRIPT_FORMATS;
use jllm_media::audio::{
    wav, AudioDecoder, Segment, Transcript, WhisperCpu, WhisperNet, WhisperWeights,
};
use jllm_tokenizer::Tokenizer;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

/// The `audio.stt.*` / `audio.tts.max-chars` settings `AudioRoutes` reads (`AudioSettings` of A5).
#[derive(Clone, Debug)]
pub struct AudioSettings {
    pub stt_fallback: bool,
    pub stt_condition_on_previous: bool,
    pub tts_max_chars: usize,
}

impl Default for AudioSettings {
    fn default() -> Self {
        AudioSettings { stt_fallback: true, stt_condition_on_previous: true, tts_max_chars: 4096 }
    }
}

impl AudioSettings {
    pub fn from_settings(s: &Settings) -> Result<AudioSettings> {
        let max = s.get_int("audio.tts.max-chars")?;
        if !(16..=100_000).contains(&max) {
            return Err(Error::invalid(format!(
                "audio.tts.max-chars must be 16..100000, got '{}'",
                s.get("audio.tts.max-chars")?
            )));
        }
        Ok(AudioSettings {
            stt_fallback: s.get_bool("audio.stt.fallback")?,
            stt_condition_on_previous: s.get_bool("audio.stt.condition-on-previous")?,
            tts_max_chars: max as usize,
        })
    }
}

/// `AudioModels.Kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioKind {
    SpeechToText,
    TextToSpeech,
}

impl AudioKind {
    pub fn label(self) -> &'static str {
        match self {
            AudioKind::SpeechToText => "speech-to-text",
            AudioKind::TextToSpeech => "text-to-speech",
        }
    }
}

/// The speech-to-text pipeline seam (`WhisperModel.transcriber`).
pub trait SpeechToText: Send + Sync {
    fn backend(&self) -> String;
    fn description(&self) -> String;
    fn transcribe(
        &self,
        audio: &[f32],
        o: &TranscribeOptions,
        hooks: &mut dyn TranscribeHooks,
    ) -> Result<Transcript>;
}

/// The Whisper adapter over `jllm-media` (A2/A3).
pub struct WhisperModel {
    net: Arc<dyn WhisperNet>,
    tok: Arc<Tokenizer>,
    dir: Option<PathBuf>,
    backend: String,
    description: String,
}

impl WhisperModel {
    /// A Whisper model from a network and tokenizer already built (for example the tiny test checkpoint).
    pub fn new(net: Arc<dyn WhisperNet>, tok: Arc<Tokenizer>, dir: Option<PathBuf>) -> WhisperModel {
        let cfg = net.config();
        let backend = net.name();
        let multilingual = cfg.multilingual()
            || WhisperTranscriber::new(net.as_ref(), tok.as_ref(), dir.as_deref())
                .map(|t| t.multilingual())
                .unwrap_or(false);
        let description = format!(
            "Whisper {}-wide, {}+{} layers, {}",
            cfg.d_model,
            cfg.enc_layers,
            cfg.dec_layers,
            if multilingual { "multilingual" } else { "English only" }
        );
        WhisperModel { net, tok, dir, backend, description }
    }

    /// Loads a checkpoint directory (`model.safetensors`, `config.json`, `tokenizer.json`), on the CPU.
    pub fn load(dir: &Path, threads: usize) -> Result<WhisperModel> {
        let w = WhisperWeights::load(dir)?;
        let tok = Arc::new(Tokenizer::load(&dir.join("tokenizer.json"))?);
        let net = Arc::new(WhisperCpu::new(w, threads));
        Ok(WhisperModel::new(net, tok, Some(dir.to_path_buf())))
    }
}

impl SpeechToText for WhisperModel {
    fn backend(&self) -> String {
        self.backend.clone()
    }
    fn description(&self) -> String {
        self.description.clone()
    }
    fn transcribe(
        &self,
        audio: &[f32],
        o: &TranscribeOptions,
        hooks: &mut dyn TranscribeHooks,
    ) -> Result<Transcript> {
        let t = WhisperTranscriber::new(self.net.as_ref(), self.tok.as_ref(), self.dir.as_deref())?;
        t.transcribe(audio, o, hooks)
    }
}

/// The text-to-speech pipeline seam (`SpeechModel` of A4).
#[derive(Clone, Debug)]
pub struct SpeechOptions {
    pub speed: f64,
    pub temperature: f64,
    pub seed: i64,
    pub max_frames: i32,
}

impl Default for SpeechOptions {
    fn default() -> Self {
        SpeechOptions { speed: 1.0, temperature: 0.1, seed: -1, max_frames: 0 }
    }
}

pub trait SpeechModel: Send + Sync {
    fn sample_rate(&self) -> i32;
    fn voices(&self) -> Vec<String>;
    fn describe(&self) -> String;
    /// `SpeechModel.synthesize`: mono samples in [-1, 1] at `sample_rate()`. `Err(InvalidArgument)` becomes a 400,
    /// `Err(Other(Cancelled))` a 499, `Err(Unsupported)` names the missing work package.
    fn synthesize(&self, text: &str, voice: Option<&str>, o: &SpeechOptions) -> Result<Vec<f32>>;
}

/// Boundary until A4: a metadata-only TTS model whose synthesis fails naming WP A4.
pub struct UnavailableSpeechModel {
    pub voices: Vec<String>,
    pub description: String,
}

impl SpeechModel for UnavailableSpeechModel {
    fn sample_rate(&self) -> i32 {
        24000
    }
    fn voices(&self) -> Vec<String> {
        self.voices.clone()
    }
    fn describe(&self) -> String {
        self.description.clone()
    }
    fn synthesize(&self, _text: &str, _voice: Option<&str>, _o: &SpeechOptions) -> Result<Vec<f32>> {
        Err(Error::Unsupported(
            "text-to-speech synthesis (OuteTTS / WavTokenizerDecoder) belongs to WP A4".into(),
        ))
    }
}

/// One loaded audio model (`AudioModels.Entry`).
pub struct AudioEntry {
    pub id: String,
    pub kind: AudioKind,
    pub source: String,
    pub backend: String,
    /// Milliseconds since the Unix epoch (Java `System.currentTimeMillis()`).
    pub loaded_at: i64,
    pub load_seconds: f64,
    pub description: String,
    pub stt: Option<Arc<dyn SpeechToText>>,
    pub tts: Option<Arc<dyn SpeechModel>>,
}

/// The audio models in memory (`AudioModels`).
pub struct AudioModels {
    entries: Mutex<Vec<AudioEntry>>,
}

impl Default for AudioModels {
    fn default() -> Self {
        AudioModels { entries: Mutex::new(Vec::new()) }
    }
}

impl AudioModels {
    pub fn new() -> AudioModels {
        AudioModels::default()
    }

    pub fn add(&self, entry: AudioEntry) -> Result<()> {
        let mut list = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if list.iter().any(|e| e.id == entry.id) {
            return Err(Error::invalid(format!("a model named '{}' is already loaded", entry.id)));
        }
        list.push(entry);
        Ok(())
    }

    /// Registers a loaded speech-to-text model (backend and description come from the adapter).
    pub fn add_stt(&self, id: &str, source: &str, model: Arc<dyn SpeechToText>) -> Result<()> {
        let now = now_ms();
        self.add(AudioEntry {
            id: id.to_string(),
            kind: AudioKind::SpeechToText,
            source: source.to_string(),
            backend: model.backend(),
            loaded_at: now,
            load_seconds: 0.0,
            description: model.description(),
            stt: Some(model),
            tts: None,
        })
    }

    /// Registers a text-to-speech model.
    pub fn add_tts(&self, id: &str, source: &str, backend: &str, model: Arc<dyn SpeechModel>) -> Result<()> {
        self.add(AudioEntry {
            id: id.to_string(),
            kind: AudioKind::TextToSpeech,
            source: source.to_string(),
            backend: backend.to_string(),
            loaded_at: now_ms(),
            load_seconds: 0.0,
            description: model.describe(),
            stt: None,
            tts: Some(model),
        })
    }

    /// Loads a Whisper checkpoint directory and registers it.
    pub fn load_whisper(&self, id: &str, source: &str, dir: &Path, threads: usize) -> Result<()> {
        let m = WhisperModel::load(dir, threads)?;
        self.add_stt(id, source, Arc::new(m))
    }

    pub fn list(&self) -> Vec<AudioEntryView> {
        let list = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        list.iter().map(AudioEntryView::from).collect()
    }

    pub fn has(&self, id: &str) -> bool {
        self.entries.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|e| e.id == id)
    }

    /// The model of `kind` a request names; with no (or an unknown) name and exactly one of that kind loaded, that one.
    pub fn resolve(&self, kind: AudioKind, id: Option<&str>) -> std::result::Result<ResolvedEntry, String> {
        let list = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(id) = id
            && let Some(e) = list.iter().find(|e| e.id == id)
                && e.kind == kind {
                    return Ok(ResolvedEntry::from(e));
                }
        let same: Vec<&AudioEntry> = list.iter().filter(|e| e.kind == kind).collect();
        if same.len() == 1 {
            return Ok(ResolvedEntry::from(same[0]));
        }
        if same.is_empty() {
            return Err(format!(
                "no {} model is loaded: load one (a Whisper checkpoint such as openai/whisper-small for speech-to-text, OuteAI/OuteTTS-0.3-500M for text-to-speech)",
                kind.label()
            ));
        }
        let loaded: Vec<&str> = same.iter().map(|e| e.id.as_str()).collect();
        Err(format!(
            "model '{}' is not a loaded {} model; loaded: {}",
            id.unwrap_or("null"),
            kind.label(),
            loaded.join(", ")
        ))
    }

    pub fn unload(&self, id: &str) -> Result<()> {
        let mut list = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = list.iter().position(|e| e.id == id) {
            list.remove(p);
            Ok(())
        } else {
            Err(Error::invalid(format!("model '{id}' is not loaded")))
        }
    }
}

/// A lightweight copy of an `AudioEntry` (the models behind the `Arc`s, usable outside the lock).
#[derive(Clone)]
pub struct AudioEntryView {
    pub id: String,
    pub kind: AudioKind,
    pub source: String,
    pub backend: String,
    pub loaded_at: i64,
    pub description: String,
    pub voices: Option<Vec<String>>,
    pub sample_rate: Option<i32>,
}

impl From<&AudioEntry> for AudioEntryView {
    fn from(e: &AudioEntry) -> Self {
        let (voices, sample_rate) = match &e.tts {
            Some(t) => (Some(t.voices()), Some(t.sample_rate())),
            None => (None, None),
        };
        AudioEntryView {
            id: e.id.clone(),
            kind: e.kind,
            source: e.source.clone(),
            backend: e.backend.clone(),
            loaded_at: e.loaded_at,
            description: e.description.clone(),
            voices,
            sample_rate,
        }
    }
}

#[derive(Clone)]
pub struct ResolvedEntry {
    pub id: String,
    pub kind: AudioKind,
    pub stt: Option<Arc<dyn SpeechToText>>,
    pub tts: Option<Arc<dyn SpeechModel>>,
}

impl From<&AudioEntry> for ResolvedEntry {
    fn from(e: &AudioEntry) -> Self {
        ResolvedEntry { id: e.id.clone(), kind: e.kind, stt: e.stt.clone(), tts: e.tts.clone() }
    }
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// `AudioApi.Reply`.
#[derive(Clone, Debug)]
pub struct Reply {
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
}

impl Reply {
    pub fn json(status: u16, v: &Value) -> Reply {
        Reply { status, content_type: "application/json".into(), body: json::write(v).into_bytes() }
    }

    pub fn error(status: u16, message: &str, kind: &str, code: Option<&str>) -> Reply {
        let e = Value::obj([
            ("message", Value::Str(message.to_string())),
            ("type", Value::Str(kind.to_string())),
            ("param", Value::Null),
            ("code", match code {
                Some(c) => Value::Str(c.to_string()),
                None => Value::Null,
            }),
        ]);
        Reply::json(status, &Value::obj([("error", e)]))
    }

    pub fn bad(message: &str) -> Reply {
        Reply::error(400, message, "invalid_request_error", None)
    }
}

fn send_reply(res: &mut Response, r: &Reply) -> io::Result<()> {
    res.send(r.status, &r.content_type, &r.body)
}

/// `AudioRoutes`.
pub struct AudioRoutes {
    models: Arc<AudioModels>,
    decoder: AudioDecoder,
    settings: AudioSettings,
}

impl AudioRoutes {
    pub fn new(models: Arc<AudioModels>, decoder: AudioDecoder, settings: AudioSettings) -> AudioRoutes {
        AudioRoutes { models, decoder, settings }
    }

    /// The loaded audio models as `/v1/models` entries.
    pub fn model_objects(&self) -> Vec<Value> {
        self.models
            .list()
            .into_iter()
            .map(|e| {
                Value::obj([
                    ("id", Value::Str(e.id)),
                    ("object", Value::Str("model".into())),
                    ("created", Value::Long(e.loaded_at / 1000)),
                    ("owned_by", Value::Str("jllm-serve".into())),
                    ("kind", Value::Str(e.kind.label().into())),
                    ("backend", Value::Str(e.backend)),
                ])
            })
            .collect()
    }

    fn list(&self) -> Value {
        let out: Vec<Value> = self
            .models
            .list()
            .into_iter()
            .map(|e| {
                let mut m = indexmap::IndexMap::new();
                m.insert("id".into(), Value::Str(e.id));
                m.insert("kind".into(), Value::Str(e.kind.label().into()));
                m.insert("source".into(), Value::Str(e.source));
                m.insert("backend".into(), Value::Str(e.backend));
                m.insert("description".into(), Value::Str(e.description));
                if let Some(voices) = e.voices {
                    m.insert(
                        "voices".into(),
                        Value::Array(voices.into_iter().map(Value::Str).collect()),
                    );
                    m.insert(
                        "sampleRate".into(),
                        Value::Long(i64::from(e.sample_rate.unwrap_or(0))),
                    );
                }
                Value::Object(m)
            })
            .collect();
        Value::Array(out)
    }

    /// `@return true when the path was an audio endpoint (and the response has been sent)`.
    pub fn handle(&self, path: &str, req: &Request, res: &mut Response) -> io::Result<bool> {
        match path {
            "/v1/audio/transcriptions" => self.transcribe(req, res, false)?,
            "/v1/audio/translations" => self.transcribe(req, res, true)?,
            "/v1/audio/speech" => self.speech(req, res)?,
            "/api/audio/models" => res.send_str(200, "application/json", &json::write(&self.list()))?,
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn transcribe(&self, req: &Request, res: &mut Response, translate: bool) -> io::Result<()> {
        if req.method != "POST" {
            return send_reply(res, &Reply::error(405, "use POST", "invalid_request_error", None));
        }
        let ct = req.headers.get("content-type");
        if !multipart::is(ct) {
            return send_reply(res, &Reply::bad("Content-Type must be multipart/form-data"));
        }
        let parts = match multipart::parse(ct.unwrap_or(""), &req.body) {
            Ok(p) => p,
            Err(e) => return send_reply(res, &Reply::bad(&format!("invalid multipart body: {e}"))),
        };
        let file = multipart::find(&parts, "file");
        let m = match self.models.resolve(AudioKind::SpeechToText, multipart::field(&parts, "model").as_deref()) {
            Ok(m) => m,
            Err(e) => {
                return send_reply(res, &Reply::error(404, &e, "invalid_request_error", Some("model_not_found")))
            }
        };
        let mut gran = String::new();
        for p in &parts {
            if p.name == "timestamp_granularities[]" || p.name == "timestamp_granularities" {
                if !gran.is_empty() {
                    gran.push(',');
                }
                gran.push_str(&p.text());
            }
        }
        let field = |name: &str| -> Option<String> {
            if name.starts_with("timestamp_granularities") {
                if gran.is_empty() { None } else { Some(gran.clone()) }
            } else {
                multipart::field(&parts, name)
            }
        };
        let data = file.map(|f| f.data.clone());
        let stt = m.stt.expect("resolved speech-to-text model");
        if multipart::field(&parts, "stream").is_some_and(|s| s.eq_ignore_ascii_case("true")) {
            let prep = match self.prepare(&data, &field, translate, &req.cancel) {
                Ok(p) => p,
                Err(r) => return send_reply(res, &r),
            };
            let mut hooks = SseHooks {
                res,
                started: false,
                cancel: req.cancel.clone(),
                failure: None,
            };
            let opts = prep.options;
            let result = stt.transcribe(&prep.audio, &opts, &mut hooks);
            if let Some(e) = hooks.failure {
                return Err(e);
            }
            let ok = match result {
                Ok(tr) => {
                    let ev = Value::obj([
                        ("type", Value::Str("transcript.text.done".into())),
                        ("text", Value::Str(tr.text.clone())),
                        ("language", Value::Str(tr.language.clone())),
                        ("duration", Value::Double(tr.duration)),
                        ("transcript", tr.verbose()),
                    ]);
                    hooks.send_event(&ev).map(|_| ())
                }
                Err(Error::InvalidArgument(m)) => {
                    let ev = Value::obj([
                        ("type", Value::Str("error".into())),
                        ("error", Value::obj([
                            ("message", Value::Str(m)),
                            ("type", Value::Str("invalid_request_error".into())),
                        ])),
                    ]);
                    hooks.send_event(&ev).map(|_| ())
                }
                Err(e) if is_cancelled(&e) => {
                    let ev = Value::obj([
                        ("type", Value::Str("error".into())),
                        ("error", Value::obj([
                            ("message", Value::Str("cancelled".into())),
                            ("type", Value::Str("invalid_request_error".into())),
                        ])),
                    ]);
                    hooks.send_event(&ev).map(|_| ())
                }
                Err(e) => {
                    return Err(io::Error::other(e.to_string()));
                }
            };
            if let Some(e) = hooks.failure {
                return Err(e);
            }
            double_end(&mut hooks, ok)?;
            return Ok(());
        }
        let prep = match self.prepare(&data, &field, translate, &req.cancel) {
            Ok(p) => p,
            Err(r) => return send_reply(res, &r),
        };
        let mut hooks = NoHooks;
        match stt.transcribe(&prep.audio, &prep.options, &mut hooks) {
            Ok(tr) => match tr.render(Some(&prep.format)) {
                Ok(body) => send_reply(
                    res,
                    &Reply {
                        status: 200,
                        content_type: Transcript::content_type(Some(&prep.format)).into(),
                        body: body.into_bytes(),
                    },
                ),
                Err(e) => send_reply(res, &Reply::bad(&e.to_string())),
            },
            Err(Error::InvalidArgument(m)) => send_reply(res, &Reply::bad(&m)),
            Err(e) if is_cancelled(&e) => {
                send_reply(res, &Reply::error(499, "cancelled", "invalid_request_error", Some("cancelled")))
            }
            Err(e) => send_reply(res, &Reply::error(500, &e.to_string(), "server_error", None)),
        }
    }

    fn prepare(
        &self,
        file: &Option<Vec<u8>>,
        field: &dyn Fn(&str) -> Option<String>,
        translate: bool,
        cancel: &crate::CancelFlag,
    ) -> std::result::Result<Prepared, Reply> {
        let Some(file) = file else {
            return Err(Reply::bad("the 'file' field is required (an audio file)"));
        };
        if file.is_empty() {
            return Err(Reply::bad("the 'file' field is required (an audio file)"));
        }
        let mut format = field("response_format").unwrap_or_default();
        if is_blank(&format) {
            format = "json".to_string();
        }
        if !TRANSCRIPT_FORMATS.contains(&format.as_str()) {
            return Err(Reply::bad(&format!(
                "response_format must be one of [{}]",
                TRANSCRIPT_FORMATS.join(", ")
            )));
        }
        let mut temperature = 0.0;
        if let Some(t) = field("temperature")
            && !is_blank(&t) {
                let parsed = jllm_base::javafmt::parse_double(jllm_base::javafmt::trim(&t));
                let Some(d) = parsed else {
                    return Err(Reply::bad("temperature must be a number between 0 and 1"));
                };
                temperature = d;
                if !(0.0..=1.0).contains(&temperature) {
                    return Err(Reply::bad("temperature must be between 0 and 1"));
                }
            }
        let audio = match self.decoder.decode16k(file) {
            Ok(a) => a,
            Err(e) => return Err(Reply::bad(&format!("cannot read the audio: {e}"))),
        };
        let mut o = TranscribeOptions {
            language: blank_to_null(field("language").as_deref()),
            translate,
            prompt: blank_to_null(field("prompt").as_deref()),
            temperature,
            fallback: self.settings.stt_fallback,
            condition_on_previous: self.settings.stt_condition_on_previous,
            ..TranscribeOptions::default()
        };
        let mut gran = field("timestamp_granularities[]");
        if gran.is_none() {
            gran = field("timestamp_granularities");
        }
        if gran.as_deref().is_some_and(|g| g.contains("word")) {
            o.word_timestamps = true;
        }
        // cancelled is polled by the hooks; keep the current state visible through the shared flag
        let _ = cancel;
        Ok(Prepared { audio, options: o, format })
    }

    fn speech(&self, req: &Request, res: &mut Response) -> io::Result<()> {
        if req.method != "POST" {
            return send_reply(res, &Reply::error(405, "use POST", "invalid_request_error", None));
        }
        let body = match json::parse_object(&req.body_text()) {
            Ok(b) => b,
            Err(e) => return send_reply(res, &Reply::bad(&format!("invalid JSON: {e}"))),
        };
        let model_name = match body.get("model") {
            Some(Value::Str(s)) => Some(s.as_str()),
            _ => None,
        };
        let m = match self.models.resolve(AudioKind::TextToSpeech, model_name) {
            Ok(m) => m,
            Err(e) => {
                return send_reply(res, &Reply::error(404, &e, "invalid_request_error", Some("model_not_found")))
            }
        };
        let tts = m.tts.expect("resolved text-to-speech model");
        let r = self.speech_api(tts.as_ref(), &self.decoder, &body, self.settings.tts_max_chars, &req.cancel);
        send_reply(res, &r)
    }

    fn speech_api(
        &self,
        model: &dyn SpeechModel,
        tools: &AudioDecoder,
        body: &indexmap::IndexMap<String, Value>,
        max_chars: usize,
        cancel: &crate::CancelFlag,
    ) -> Reply {
        let input = match body.get("input") {
            Some(Value::Str(s)) => Some(s.as_str()),
            _ => None,
        };
        let Some(input) = input else {
            return Reply::bad("'input' (the text to speak) is required");
        };
        if is_blank(input) {
            return Reply::bad("'input' (the text to speak) is required");
        }
        let format = jstr(body, "response_format", "wav");
        if !encoder::FORMATS.contains(&format) {
            return Reply::bad(&format!("response_format must be one of [{}]", encoder::FORMATS.join(", ")));
        }
        let speed = jdbl(body, "speed", 1.0);
        if !(0.25..=4.0).contains(&speed) {
            return Reply::bad("speed must be between 0.25 and 4.0");
        }
        let voice = match body.get("voice") {
            Some(Value::Str(s)) => Some(s.as_str()),
            _ => None,
        };
        let voices = model.voices();
        if let Some(v) = voice
            && !is_blank(v) && !voices.iter().any(|x| x == v) && v != "default" {
                return Reply::bad(&format!("unknown voice '{v}'; available: [{}]", voices.join(", ")));
            }
        let mut o = SpeechOptions { speed, temperature: 0.1, seed: -1, max_frames: 0 };
        if body.contains_key("temperature") {
            o.temperature = jdbl(body, "temperature", 0.1);
        }
        if body.contains_key("seed") {
            o.seed = jnum(body, "seed", -1);
        }
        let out = self.synthesize_long(model, input, voice, &o, max_chars, cancel);
        let pcm = match out {
            Ok(p) => p,
            Err(SynthError::Invalid(m)) => return Reply::bad(&m),
            Err(SynthError::Cancelled) => {
                return Reply::error(499, "cancelled", "invalid_request_error", Some("cancelled"))
            }
            Err(SynthError::Io(m)) => return Reply::bad(&m),
            Err(SynthError::Unsupported(m)) => {
                return Reply::error(500, &format!("unsupported: {m}"), "server_error", None)
            }
        };
        match encoder::encode(format, &pcm, model.sample_rate(), tools) {
            Ok(out) => Reply {
                status: 200,
                content_type: encoder::content_type(format)
                    .replace("rate=24000", &format!("rate={}", model.sample_rate())),
                body: out,
            },
            Err(e) => match e {
                Error::Unsupported(m) => Reply::error(500, &format!("unsupported: {m}"), "server_error", None),
                other => Reply::bad(&other.to_string()),
            },
        }
    }

    fn synthesize_long(
        &self,
        model: &dyn SpeechModel,
        text: &str,
        voice: Option<&str>,
        o: &SpeechOptions,
        max_chars: usize,
        cancel: &crate::CancelFlag,
    ) -> std::result::Result<Vec<f32>, SynthError> {
        let len = text.encode_utf16().count();
        if len > max_chars {
            return Err(SynthError::Invalid(format!(
                "input is {len} characters; at most {max_chars} per request (audio.tts.max-chars)"
            )));
        }
        let pieces = speech_split(text, 220);
        let mut parts: Vec<Vec<f32>> = Vec::new();
        let mut plain = o.clone();
        plain.speed = 1.0;
        let pause = (model.sample_rate() * 25 / 100).max(0) as usize;
        let voice_param = match voice {
            Some("default") | None => None,
            Some(v) if is_blank(v) => None,
            Some(v) => Some(v),
        };
        for (i, piece) in pieces.iter().enumerate() {
            if cancel.is_set() {
                return Err(SynthError::Cancelled);
            }
            let p = model
                .synthesize(piece, voice_param, &plain)
                .map_err(|e| match e {
                    Error::InvalidArgument(m) => SynthError::Invalid(m),
                    Error::Unsupported(m) => SynthError::Unsupported(m),
                    other if is_cancelled(&other) => SynthError::Cancelled,
                    other => SynthError::Io(other.to_string()),
                })?;
            parts.push(p);
            if i + 1 < pieces.len() {
                parts.push(vec![0.0; pause]);
            }
        }
        let pcm = wav::concat(&parts);
        if (o.speed - 1.0).abs() > 0.0 {
            // TimeStretch is WP A4; it sits after synthesis at the pipeline boundary.
            return Err(SynthError::Unsupported(
                "speed adjustment (TimeStretch) belongs to WP A4".into(),
            ));
        }
        Ok(pcm)
    }
}

enum SynthError {
    Invalid(String),
    Cancelled,
    Io(String),
    Unsupported(String),
}

struct Prepared {
    audio: Vec<f32>,
    options: TranscribeOptions,
    format: String,
}

struct NoHooks;
impl TranscribeHooks for NoHooks {}

struct SseHooks<'a> {
    res: &'a mut Response,
    started: bool,
    cancel: crate::CancelFlag,
    failure: Option<io::Error>,
}
impl SseHooks<'_> {
    fn send_event(&mut self, event: &Value) -> io::Result<()> {
        if !self.started {
            self.res.start_stream(200, "text/event-stream")?;
            self.started = true;
        }
        self.res.write(&format!("data: {}\n\n", json::write(event)))
    }
}
impl TranscribeHooks for SseHooks<'_> {
    fn cancelled(&self) -> bool {
        self.cancel.is_set() || self.failure.is_some()
    }
    fn progress(&mut self, fraction: f64) {
        let ev = Value::obj([
            ("type", Value::Str("transcript.progress".into())),
            ("progress", Value::Double((fraction * 1000.0 + 0.5).floor() / 1000.0)),
        ]);
        if let Err(e) = self.send_event(&ev) {
            self.failure = Some(e);
        }
    }
    fn segment(&mut self, sg: &Segment) {
        let ev = Value::obj([
            ("type", Value::Str("transcript.text.segment".into())),
            ("id", Value::Long(sg.id as i64)),
            ("start", Value::Double(sg.start)),
            ("end", Value::Double(sg.end)),
            ("text", Value::Str(sg.text.clone())),
        ]);
        if let Err(e) = self.send_event(&ev) {
            self.failure = Some(e);
        }
    }
}

fn double_end(hooks: &mut SseHooks<'_>, _ok: io::Result<()>) -> io::Result<()> {
    hooks.res.write("data: [DONE]\n\n")?;
    hooks.res.end()
}

fn blank_to_null(s: Option<&str>) -> Option<String> {
    match s {
        Some(x) if !is_blank(x) => Some(jllm_base::javafmt::trim(x).to_string()),
        _ => None,
    }
}

fn is_cancelled(e: &Error) -> bool {
    match e {
        Error::Other(o) => o.downcast_ref::<Cancelled>().is_some(),
        _ => false,
    }
}

/// `Speech.split`: sentence ends, then commas and spaces, into pieces of at most `max` UTF-16 units.
fn speech_split(text: &str, max: usize) -> Vec<String> {
    let max = max.max(1);
    let t: String = jllm_base::javafmt::trim(text)
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let chars: Vec<char> = t.chars().collect();
    let len = |s: &str| s.encode_utf16().count();
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut i = 0;
    while i < chars.len() {
        let mut end = i;
        while end < chars.len() {
            let c = chars[end];
            end += 1;
            if matches!(c, '.' | '!' | '?' | '。' | '！' | '？' | '\n')
                && (end >= chars.len() || chars[end] == ' ')
            {
                break;
            }
        }
        let sentence: String = chars[i..end].iter().collect();
        let sentence = jllm_base::javafmt::trim(&sentence).to_string();
        i = end;
        if sentence.is_empty() {
            continue;
        }
        if len(&sentence) > max {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            split_long(&sentence, max, &mut out);
        } else if !cur.is_empty() && len(&cur) + 1 + len(&sentence) > max {
            out.push(std::mem::take(&mut cur));
            cur.push_str(&sentence);
        } else {
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(&sentence);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    if out.is_empty() {
        out.push(t);
    }
    out
}

/// `Speech.splitLong`: cut at `,;:` before `max` (if far enough), else at the last space, else hard at `max`; the
/// cut punctuation stays in the piece and the rest starts after it. Indices are character indices; for ASCII, where
/// punctuation and spaces live, UTF-16 units and characters are the same.
fn split_long(s: &str, max: usize, out: &mut Vec<String>) {
    let mut rest: Vec<char> = s.chars().collect();
    let unit_len = |v: &[char]| -> usize { v.iter().map(|c| c.len_utf16()).sum() };
    while unit_len(&rest) > max {
        let c = rest.clone();
        // Java lastIndexBefore(rest, ",;:", max): i < min(max, len)
        let mut cut: i32 = -1;
        let mut units = 0usize;
        for (idx, ch) in c.iter().enumerate() {
            if idx >= max || units >= max {
                break;
            }
            if matches!(ch, ',' | ';' | ':') {
                cut = idx as i32;
            }
            units += ch.len_utf16();
        }
        if cut < (max / 3) as i32 {
            // Java rest.lastIndexOf(' ', max): the last space at index <= max
            let mut last = -1i32;
            let mut u = 0usize;
            for (idx, ch) in c.iter().enumerate() {
                if idx > max {
                    break;
                }
                if *ch == ' ' && u <= max {
                    last = idx as i32;
                }
                u += ch.len_utf16();
            }
            cut = last;
        }
        if cut <= 0 {
            cut = max as i32;
        }
        let cut = (cut as usize).min(c.len());
        let extra = cut < c.len() && matches!(c[cut], ',' | ';' | ':');
        let take = (cut + usize::from(extra)).min(c.len());
        let head: String = c[..take].iter().collect();
        out.push(jllm_base::javafmt::trim(&head).to_string());
        let skip = (cut + 1).min(c.len());
        let tail: String = c[skip..].iter().collect();
        rest = jllm_base::javafmt::trim(&tail).chars().collect();
    }
    if !rest.is_empty() {
        let s: String = rest.iter().collect();
        out.push(jllm_base::javafmt::trim(&s).to_string());
    }
}
