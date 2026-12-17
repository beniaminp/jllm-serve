//! Port of `web/audio/AudioController.java`: OpenAI's `/v1/audio/transcriptions`, `/v1/audio/translations`
//! and `/v1/audio/speech`, and the console's `/api/audio/models`, `/voices` and `/files` clip store. The work is
//! `jllm_media::audio::audio_api` (A5), the same functions the engine's own server calls.
#![forbid(unsafe_code)]

use super::audio_store::Clip;
use super::chat_support;
use super::media_http::round_java;
use super::routes::{percent_decode, query_get, query_pairs};
use super::ConsoleState;
use crate::handler::HandlerError;
use crate::multipart;
use crate::request::Request;
use crate::response::Response;
use indexmap::IndexMap;
use jllm_base::{json, Value};
use jllm_media::audio::audio_api::{self, Reply};
use jllm_media::audio::audio_models::{AudioModelError, Kind};
use jllm_media::audio::languages;
use std::io;

pub fn handle(state: &ConsoleState, req: &Request, res: &mut Response) -> Result<bool, HandlerError> {
    let path = req.path.as_str();
    match path {
        "/v1/audio/transcriptions" => {
            transcribe(state, req, res, false)?;
            Ok(true)
        }
        "/v1/audio/translations" => {
            transcribe(state, req, res, true)?;
            Ok(true)
        }
        "/v1/audio/speech" => {
            speech(state, req, res)?;
            Ok(true)
        }
        "/api/audio/models" => {
            models(state, req, res)?;
            Ok(true)
        }
        "/api/audio/voices" => {
            voices(state, req, res)?;
            Ok(true)
        }
        "/api/audio/files" => {
            upload(state, req, res)?;
            Ok(true)
        }
        _ => {
            if let Some(rest) = path.strip_prefix("/api/audio/files/") {
                if rest.is_empty() {
                    return Ok(false);
                }
                file(state, req, res, rest)?;
                Ok(true)
            } else {
                Ok(false)
            }
        }
    }
}

fn audio_image_kind_error(e: &jllm_base::Error) -> (u16, String) {
    match AudioModelError::of(e) {
        Some(AudioModelError::NoSuchModel(m)) => (404, m.clone()),
        Some(AudioModelError::AlreadyLoaded(m)) => (409, m.clone()),
        None => (500, e.to_string()),
    }
}

fn send_reply(res: &mut Response, r: &Reply) -> io::Result<()> {
    res.send(r.status, &r.content_type, &r.body)
}

fn transcribe(state: &ConsoleState, req: &Request, res: &mut Response, translate: bool) -> io::Result<()> {
    if req.method != "POST" {
        chat_support::send_error(res, 405, "use POST", "invalid_request_error", None)?;
        return Ok(());
    }
    let ct = req.header("content-type");
    if !multipart::is(ct) {
        chat_support::send_error(
            res,
            415,
            "Content-Type must be multipart/form-data",
            "invalid_request_error",
            None,
        )?;
        return Ok(());
    }
    let parts = match multipart::parse(ct.unwrap_or(""), &req.body) {
        Ok(p) => p,
        Err(e) => {
            chat_support::send_error(res, 400, &format!("invalid multipart body: {e}"), "invalid_request_error", None)?;
            return Ok(());
        }
    };
    let file = multipart::find(&parts, "file").map(|p| p.data.clone());
    let mut fields: IndexMap<String, String> = IndexMap::new();
    for (k, v) in query_pairs(req) {
        fields.insert(k, v);
    }
    for p in &parts {
        if p.filename.is_none() {
            fields.insert(p.name.clone(), p.text());
        }
    }
    // timestamp_granularities[] may be repeated: Console joins all values with commas.
    let mut gran: Vec<String> = Vec::new();
    for (k, v) in query_pairs(req) {
        if k == "timestamp_granularities[]" {
            gran.push(v);
        }
    }
    for p in &parts {
        if p.name == "timestamp_granularities[]" {
            gran.push(p.text());
        }
    }
    if !gran.is_empty() {
        fields.insert("timestamp_granularities[]".into(), gran.join(","));
    }
    let audio = state.models.audio();
    let model_name = fields.get("model").map(String::as_str);
    let entry = match audio.models().resolve(Kind::SpeechToText, model_name) {
        Ok(e) => e,
        Err(e) => {
            let (status, msg) = audio_image_kind_error(&e);
            chat_support::send_error(res, status, &msg, "invalid_request_error", Some("model_not_found"))?;
            return Ok(());
        }
    };
    let settings = match audio.audio_settings() {
        Ok(s) => s,
        Err(e) => {
            chat_support::send_error(res, e.status(), e.message(), "invalid_request_error", None)?;
            return Ok(());
        }
    };
    let limit = settings.max_upload_bytes;
    if let Some(bytes) = &file
        && bytes.len() as i64 > limit
    {
        chat_support::send_error(
            res,
            413,
            &format!("the audio file is larger than audio.max-upload-mb ({} MB)", limit >> 20),
            "invalid_request_error",
            Some("file_too_large"),
        )?;
        return Ok(());
    }
    let decoder = match audio.decoder() {
        Ok(d) => d,
        Err(e) => {
            chat_support::send_error(res, e.status(), e.message(), "internal_error", None)?;
            return Ok(());
        }
    };
    let defaults = match audio.whisper_defaults() {
        Ok(d) => d,
        Err(e) => {
            chat_support::send_error(res, e.status(), e.message(), "internal_error", None)?;
            return Ok(());
        }
    };
    let field = |name: &str| -> Option<String> { fields.get(name).cloned() };
    let cancel = req.cancel.clone();
    let cancelled = || cancel.is_set();
    let Some(stt) = entry.stt.clone() else {
        chat_support::send_error(res, 404, "no speech-to-text model is loaded", "invalid_request_error", Some("model_not_found"))?;
        return Ok(());
    };
    let streaming = fields
        .get("stream")
        .is_some_and(|s| s.eq_ignore_ascii_case("true"));
    if streaming {
        let mut state = StreamWrite { started: false, failure: None };
        let bad = audio_api::transcribe_stream(
            stt.as_ref(),
            &decoder,
            file.as_deref(),
            &field,
            translate,
            defaults,
            &cancelled,
            &mut |event| {
                if state.failure.is_some() {
                    return;
                }
                if let Err(e) = state.write(res, &event) {
                    state.failure = Some(e);
                }
            },
        );
        if let Some(e) = state.failure {
            return Err(e);
        }
        if let Some(r) = bad {
            return send_reply(res, &r);
        }
        if !state.started {
            res.start_stream(200, "text/event-stream;charset=UTF-8")?;
        }
        res.write("data: [DONE]\n\n")?;
        res.end()?;
        return Ok(());
    }
    let r = audio_api::transcribe(
        stt.as_ref(),
        &decoder,
        file.as_deref(),
        &field,
        translate,
        defaults,
        &cancelled,
    );
    send_reply(res, &r)
}

struct StreamWrite {
    started: bool,
    failure: Option<io::Error>,
}

impl StreamWrite {
    fn write(&mut self, res: &mut Response, event: &Value) -> io::Result<()> {
        if !self.started {
            res.start_stream(200, "text/event-stream;charset=UTF-8")?;
            self.started = true;
        }
        res.write(&format!("data: {}\n\n", json::write(event)))
    }
}

fn speech(state: &ConsoleState, req: &Request, res: &mut Response) -> io::Result<()> {
    if req.method != "POST" {
        chat_support::send_error(res, 405, "use POST", "invalid_request_error", None)?;
        return Ok(());
    }
    if !chat_support::is_json(req.header("content-type")) {
        chat_support::send_error(res, 415, "Content-Type must be application/json", "invalid_request_error", None)?;
        return Ok(());
    }
    let text = req.body_text();
    let body = match json::parse_object(&text) {
        Ok(b) => b,
        Err(e) => {
            chat_support::send_error(res, 400, &format!("invalid JSON: {e}"), "invalid_request_error", None)?;
            return Ok(());
        }
    };
    let audio = state.models.audio();
    let model_name = match body.get("model") {
        Some(Value::Str(s)) => Some(s.as_str()),
        _ => None,
    };
    let entry = match audio.models().resolve(Kind::TextToSpeech, model_name) {
        Ok(e) => e,
        Err(e) => {
            let (status, msg) = audio_image_kind_error(&e);
            chat_support::send_error(res, status, &msg, "invalid_request_error", Some("model_not_found"))?;
            return Ok(());
        }
    };
    let settings = match audio.audio_settings() {
        Ok(s) => s,
        Err(e) => {
            chat_support::send_error(res, e.status(), e.message(), "internal_error", None)?;
            return Ok(());
        }
    };
    let decoder = match audio.decoder() {
        Ok(d) => d,
        Err(e) => {
            chat_support::send_error(res, e.status(), e.message(), "internal_error", None)?;
            return Ok(());
        }
    };
    let Some(tts) = entry.tts.clone() else {
        chat_support::send_error(res, 404, "no text-to-speech model is loaded", "invalid_request_error", Some("model_not_found"))?;
        return Ok(());
    };
    let cancel = req.cancel.clone();
    let cancelled = || cancel.is_set();
    let r = audio_api::speech(
        tts.as_ref(),
        &decoder,
        &Value::Object(body),
        settings.tts_max_chars.max(0) as usize,
        &cancelled,
    );
    send_reply(res, &r)
}

fn models(state: &ConsoleState, req: &Request, res: &mut Response) -> io::Result<()> {
    if req.method != "GET" {
        chat_support::send_error(res, 405, "use GET", "invalid_request_error", None)?;
        return Ok(());
    }
    let audio = state.models.audio();
    let mut out = Vec::new();
    for e in audio.loaded() {
        let mut m = IndexMap::new();
        m.insert("id".to_string(), Value::Str(e.id.clone()));
        m.insert("kind".to_string(), Value::Str(e.kind.label().to_string()));
        m.insert("source".to_string(), Value::Str(e.source.clone()));
        m.insert("backend".to_string(), Value::Str(e.backend.clone()));
        m.insert("description".to_string(), Value::Str(e.description()));
        m.insert("loadedAt".to_string(), Value::Long(e.loaded_at));
        m.insert(
            "loadSeconds".to_string(),
            Value::Double(round_java(e.load_seconds * 10.0) / 10.0),
        );
        if let Some(tts) = &e.tts {
            m.insert(
                "voices".to_string(),
                Value::Array(tts.voices().into_iter().map(Value::Str).collect()),
            );
            m.insert("sampleRate".to_string(), Value::Long(i64::from(tts.sample_rate())));
        } else if let Some(stt) = &e.stt {
            let multilingual = stt.multilingual();
            m.insert("multilingual".to_string(), Value::Bool(multilingual));
            let langs: Vec<Value> = if multilingual {
                languages::NAMES.iter().map(|(c, _)| Value::Str((*c).to_string())).collect()
            } else {
                vec![Value::Str("en".into())]
            };
            m.insert("languages".to_string(), Value::Array(langs));
        }
        out.push(Value::Object(m));
    }
    chat_support::send(res, 200, &json::write(&Value::Array(out)))
}

fn voices(state: &ConsoleState, req: &Request, res: &mut Response) -> io::Result<()> {
    if req.method != "GET" {
        chat_support::send_error(res, 405, "use GET", "invalid_request_error", None)?;
        return Ok(());
    }
    let model = query_get(req, "model");
    let audio = state.models.audio();
    match audio.models().resolve(Kind::TextToSpeech, model.as_deref()) {
        Ok(e) => {
            let voices: Vec<Value> = e
                .tts
                .as_ref()
                .map(|t| t.voices().into_iter().map(Value::Str).collect())
                .unwrap_or_default();
            let sample_rate = e.tts.as_ref().map_or(0, |t| t.sample_rate());
            let body = Value::obj([
                ("model", Value::Str(e.id)),
                ("voices", Value::Array(voices)),
                ("sampleRate", Value::Long(i64::from(sample_rate))),
            ]);
            chat_support::send(res, 200, &json::write(&body))
        }
        Err(err) => {
            let (status, msg) = audio_image_kind_error(&err);
            let body = Value::obj([("error", Value::Str(msg))]);
            res.send_str(if status == 404 { 404 } else { status }, "application/json", &json::write(&body))
        }
    }
}

fn clip_value(c: &Clip) -> Value {
    Value::obj([
        ("id", Value::Str(c.id.clone())),
        ("seconds", Value::Double(round_java(c.seconds * 1000.0) / 1000.0)),
        ("sampleRate", Value::Long(i64::from(c.sample_rate))),
        ("bytes", Value::Long(c.wav.len() as i64)),
        ("label", Value::Str(c.label.clone())),
        ("url", Value::Str(format!("/api/audio/files/{}", c.id))),
    ])
}

fn upload(state: &ConsoleState, req: &Request, res: &mut Response) -> io::Result<()> {
    if req.method != "POST" {
        chat_support::send_error(res, 405, "use POST", "invalid_request_error", None)?;
        return Ok(());
    }
    let label = query_get(req, "label").unwrap_or_default();
    let audio = state.models.audio();
    match audio.store_wav(&req.body, &label) {
        Ok(c) => chat_support::send(res, 200, &json::write(&clip_value(&c))),
        Err(e) => {
            let body = Value::obj([("error", Value::Str(format!("not a WAV, AIFF or AU file: {e}")))]);
            chat_support::send(res, 400, &json::write(&body))
        }
    }
}

fn file(state: &ConsoleState, req: &Request, res: &mut Response, raw_id: &str) -> io::Result<()> {
    let id = percent_decode(raw_id, false);
    let audio = state.models.audio();
    match req.method.as_str() {
        "GET" => {
            let clip = { audio.store().lock().unwrap_or_else(|e| e.into_inner()).get(&id) };
            match clip {
                Ok(c) => {
                    res.header(
                        "Content-Disposition",
                        &format!("inline; filename=\"{}.wav\"", c.id),
                    );
                    res.send(200, "audio/wav", &c.wav)
                }
                Err(msg) => {
                    let body = Value::obj([("error", Value::Str(msg))]);
                    chat_support::send(res, 404, &json::write(&body))
                }
            }
        }
        "DELETE" => {
            let deleted = audio.store().lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
            let body = Value::obj([("deleted", Value::Bool(deleted))]);
            chat_support::send(res, 200, &json::write(&body))
        }
        _ => chat_support::send_error(res, 405, "use GET or DELETE", "invalid_request_error", None),
    }
}

