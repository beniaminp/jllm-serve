//! Port of `server/AudioRoutes.java` (and the endpoint logic of `audio/AudioApi.java` it calls):
//! `POST /v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/audio/speech` and `GET /api/audio/models`.
//!
//! The audio front end (`AudioDecoder`, `Wav`, `Resampler`), the Whisper transcriber (`WhisperTranscriber` of A3),
//! the text-to-speech pipeline (`OuteTts`, `WavTokenizerDecoder`, `TimeStretch`, `Speech::synthesize_long` of A4) and
//! the reply encoding (`AudioEncoder`) live in `jllm-media` and are wired here; `/v1/audio/speech` calls the A5
//! `audio_api::speech` function as Java's route calls `AudioApi.speech`.
#![forbid(unsafe_code)]

use crate::media_common::is_blank;
use crate::multipart;
use crate::request::Request;
use crate::response::Response;
use jllm_base::{json, Error, Result, Settings, Value};
use jllm_media::audio::audio_api;
use jllm_media::audio::metal_loader;
use jllm_media::audio::whisper_transcriber::{Cancelled, Options as TranscribeOptions, TranscribeHooks, WhisperTranscriber};
use jllm_media::audio::transcript::FORMATS as TRANSCRIPT_FORMATS;
use jllm_media::audio::{AudioDecoder, Segment, Transcript, WhisperNet, WhisperWeights};
pub use jllm_media::audio::{SpeechHooks, SpeechModel, SpeechOptions};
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

    /// Loads a checkpoint directory (`model.safetensors`, `config.json`, `tokenizer.json`) on the CPU (the SV4
    /// test/helper entry point; settings-driven loading uses [`load_with`](Self::load_with)).
    pub fn load(dir: &Path, threads: usize) -> Result<WhisperModel> {
        WhisperModel::load_with(dir, "cpu", threads, 0, "auto")
    }

    /// `WhisperModel.load(dir, backend, threads, residentMb, metalDecoder)`: `"cpu"` builds the CPU net, `"metal"`
    /// requires [`WhisperMetal`](jllm_media::audio::WhisperMetal)/the A6 loader, and `"auto"` uses Metal when available
    /// and prints Java's message and falls back to the CPU when Metal cannot be built. `resident_mb` is accepted for
    /// the Java signature and ignored by the resident-float A2 weights port.
    pub fn load_with(
        dir: &Path,
        backend: &str,
        threads: usize,
        _resident_mb: i64,
        metal_decoder: &str,
    ) -> Result<WhisperModel> {
        let weights = Arc::new(WhisperWeights::load(dir)?);
        let tok = Arc::new(Tokenizer::load(&dir.join("tokenizer.json"))?);
        let net = metal_loader::select_net(weights, backend, threads, metal_decoder)?;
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

    /// Loads a Whisper checkpoint directory on the CPU and registers it.
    pub fn load_whisper(&self, id: &str, source: &str, dir: &Path, threads: usize) -> Result<()> {
        self.load_whisper_with(id, source, dir, "cpu", threads, 0, "auto")
    }

    /// Loads a Whisper checkpoint directory with the Java backend selection (`audio.backend`, `audio.threads`,
    /// `audio.resident-mb`, `audio.metal.decoder`) and registers it.
    #[allow(clippy::too_many_arguments)]
    pub fn load_whisper_with(
        &self,
        id: &str,
        source: &str,
        dir: &Path,
        backend: &str,
        threads: usize,
        resident_mb: i64,
        metal_decoder: &str,
    ) -> Result<()> {
        let m = WhisperModel::load_with(dir, backend, threads, resident_mb, metal_decoder)?;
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
        let body = Value::Object(body);
        let cancel = || req.cancel.is_set();
        let r = audio_api::speech(
            tts.as_ref(),
            &self.decoder,
            &body,
            self.settings.tts_max_chars,
            &cancel,
        );
        send_reply(
            res,
            &Reply { status: r.status, content_type: r.content_type, body: r.body },
        )
    }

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
