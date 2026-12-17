//! Port of `audio/AudioApi.java`: the OpenAI audio endpoints as plain functions over the models, shared by the engine's
//! own server and the web console: `/v1/audio/transcriptions`, `/v1/audio/translations` and `/v1/audio/speech`.
//! The HTTP routes (`AudioRoutes`, SV4) call these; no HTTP types live here.

#![forbid(unsafe_code)]

use jllm_base::{Error, Result, Value, json};

use super::audio_models::AudioModels;
use super::audio_settings::AudioSettings;
use super::decoder::AudioDecoder;
use super::encoder;
use super::speech::{self, SpeechHooks, SpeechModel, SpeechOptions};
use super::transcript::{self, Segment, Transcript};
use super::whisper_model::WhisperModel;
use super::whisper_transcriber::{self, Options, TranscribeHooks};
use crate::javamath::round_f64;
use crate::javastr;

/// An HTTP answer (`AudioApi.Reply`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reply {
    pub status: u16,
    pub content_type: String,
    pub body: Vec<u8>,
}

impl Reply {
    pub fn new(status: u16, content_type: impl Into<String>, body: Vec<u8>) -> Reply {
        Reply { status, content_type: content_type.into(), body }
    }

    /// `Reply.json`: the JSON text of `json` as UTF-8 bytes.
    pub fn json(status: u16, json: &Value) -> Reply {
        Reply::new(status, "application/json", json::write(json).into_bytes())
    }

    /// `Reply.error`: OpenAI's `{"error":{"message","type","param":null,"code"}}`.
    pub fn error(status: u16, message: &str, kind: &str, code: Option<&str>) -> Reply {
        let err = Value::obj([
            ("message", Value::Str(message.to_string())),
            ("type", Value::Str(kind.to_string())),
            ("param", Value::Null),
            ("code", code.map_or(Value::Null, |c| Value::Str(c.to_string()))),
        ]);
        Reply::json(status, &Value::obj([("error", err)]))
    }

    /// `Reply.bad`: a 400 `invalid_request_error`.
    pub fn bad(message: &str) -> Reply {
        Reply::error(400, message, "invalid_request_error", None)
    }
}

/// A validated transcription request: the samples, the decoding options and the response format.
struct Prepared {
    audio: Vec<f32>,
    options: Options,
    format: String,
}

/// `AudioApi.WhisperDefaults`: the transcription settings of `audio.stt.*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WhisperDefaults {
    pub fallback: bool,
    pub condition_on_previous: bool,
}

impl WhisperDefaults {
    pub fn new(fallback: bool, condition_on_previous: bool) -> WhisperDefaults {
        WhisperDefaults { fallback, condition_on_previous }
    }

    pub fn of(s: &AudioSettings) -> WhisperDefaults {
        WhisperDefaults { fallback: s.stt_fallback, condition_on_previous: s.stt_condition_on_previous }
    }

    pub fn apply(&self, o: Options) -> Options {
        o.with_fallback(self.fallback, self.condition_on_previous)
    }
}

fn blank_to_null(s: Option<String>) -> Option<String> {
    match s {
        Some(v) if !javastr::is_blank(&v) => Some(javastr::trim(&v).to_string()),
        _ => None,
    }
}

/// `AudioApi.prepare`: the request or, for a bad request, the 400 reply.
fn prepare(
    decoder: &AudioDecoder,
    file: Option<&[u8]>,
    field: &dyn Fn(&str) -> Option<String>,
    translate: bool,
    defaults: WhisperDefaults,
) -> std::result::Result<Prepared, Reply> {
    let file = match file {
        Some(f) if !f.is_empty() => f,
        _ => return Err(Reply::bad("the 'file' field is required (an audio file)")),
    };
    let format = match field("response_format") {
        Some(f) if !javastr::is_blank(&f) => f,
        _ => "json".to_string(),
    };
    if !transcript::FORMATS.contains(&format.as_str()) {
        return Err(Reply::bad(&format!(
            "response_format must be one of [{}]",
            transcript::FORMATS.join(", ")
        )));
    }
    let mut temperature = 0.0;
    if let Some(t) = field("temperature")
        && !javastr::is_blank(&t)
    {
        let trimmed = javastr::trim(&t);
        match jllm_base::javafmt::parse_double(trimmed) {
            Some(v) => {
                if !(0.0..=1.0).contains(&v) {
                    return Err(Reply::bad("temperature must be between 0 and 1"));
                }
                temperature = v;
            }
            None => return Err(Reply::bad("temperature must be a number between 0 and 1")),
        }
    }
    let audio = match decoder.decode16k(file) {
        Ok(a) => a,
        Err(e) => return Err(Reply::bad(&format!("cannot read the audio: {e}"))),
    };
    let language = blank_to_null(field("language"));
    let prompt = blank_to_null(field("prompt"));
    let mut o = Options::default()
        .with_language(language.as_deref())
        .with_translate(translate)
        .with_prompt(prompt.as_deref())
        .with_temperature(temperature);
    let gran = field("timestamp_granularities[]").or_else(|| field("timestamp_granularities"));
    if let Some(g) = gran
        && g.contains("word")
    {
        o = o.with_words(true); // "words" in verbose_json (and in every segment)
    }
    Ok(Prepared { audio, options: defaults.apply(o), format })
}

#[derive(Default)]
struct BasicHooks<'a> {
    cancelled: Option<&'a dyn Fn() -> bool>,
}

impl TranscribeHooks for BasicHooks<'_> {
    fn cancelled(&self) -> bool {
        self.cancelled.is_some_and(|c| c())
    }
}

struct StreamHooks<'a> {
    cancelled: &'a dyn Fn() -> bool,
    events: &'a mut dyn FnMut(Value),
}

impl TranscribeHooks for StreamHooks<'_> {
    fn cancelled(&self) -> bool {
        (self.cancelled)()
    }

    fn progress(&mut self, fraction: f64) {
        let progress = round_f64(fraction * 1000.0) as f64 / 1000.0;
        (self.events)(Value::obj([
            ("type", Value::Str("transcript.progress".to_string())),
            ("progress", Value::Double(progress)),
        ]));
    }

    fn segment(&mut self, sg: &Segment) {
        (self.events)(Value::obj([
            ("type", Value::Str("transcript.text.segment".to_string())),
            ("id", Value::Long(sg.id as i64)),
            ("start", Value::Double(sg.start)),
            ("end", Value::Double(sg.end)),
            ("text", Value::Str(sg.text.clone())),
        ]));
    }
}

fn resolve_transcribe_result(model: &WhisperModel, p: &Prepared, cancelled: &dyn Fn() -> bool) -> Result<Transcript> {
    let tr = model.transcriber()?;
    let mut hooks = BasicHooks { cancelled: Some(cancelled) };
    tr.transcribe(&p.audio, &p.options, &mut hooks)
}

fn transcribe_error(e: Error) -> Reply {
    if whisper_transcriber::is_cancelled(&e) {
        return Reply::error(499, "cancelled", "invalid_request_error", Some("cancelled"));
    }
    Reply::bad(&e.to_string())
}

/// `AudioApi.transcribe`: transcribes (or translates) an uploaded file.
///
/// `field` looks up the multipart form fields by name (`None` for an absent one); `file` is the file's bytes.
pub fn transcribe(
    model: &WhisperModel,
    decoder: &AudioDecoder,
    file: Option<&[u8]>,
    field: &dyn Fn(&str) -> Option<String>,
    translate: bool,
    defaults: WhisperDefaults,
    cancelled: &dyn Fn() -> bool,
) -> Reply {
    let p = match prepare(decoder, file, field, translate, defaults) {
        Ok(p) => p,
        Err(r) => return r,
    };
    match resolve_transcribe_result(model, &p, cancelled) {
        Ok(tr) => match tr.render(Some(&p.format)) {
            Ok(body) => Reply::new(
                200,
                Transcript::content_type(Some(&p.format)),
                body.into_bytes(),
            ),
            Err(e) => Reply::bad(&e.to_string()),
        },
        Err(e) => transcribe_error(e),
    }
}

/// `AudioApi.transcribeStream`: the same as [`transcribe`] with `stream=true`.
///
/// A bad request is returned as `Some(Reply)` (nothing was streamed); otherwise `None` after the events went to
/// `events`: `transcript.text.segment` per segment as soon as its window is decoded, `transcript.progress` after each
/// window, a last `transcript.text.done` with the verbose transcript, or an `error` event if a failure happens in the
/// middle.
#[allow(clippy::too_many_arguments)]
pub fn transcribe_stream(
    model: &WhisperModel,
    decoder: &AudioDecoder,
    file: Option<&[u8]>,
    field: &dyn Fn(&str) -> Option<String>,
    translate: bool,
    defaults: WhisperDefaults,
    cancelled: &dyn Fn() -> bool,
    events: &mut dyn FnMut(Value),
) -> Option<Reply> {
    let p = match prepare(decoder, file, field, translate, defaults) {
        Ok(p) => p,
        Err(r) => return Some(r),
    };
    let tr = match model.transcriber() {
        Ok(t) => t,
        Err(e) => return Some(transcribe_error(e)),
    };
    let result = {
        let mut hooks = StreamHooks { cancelled, events };
        tr.transcribe(&p.audio, &p.options, &mut hooks)
    };
    match result {
        Ok(tr) => {
            let done = Value::obj([
                ("type", Value::Str("transcript.text.done".to_string())),
                ("text", Value::Str(tr.text.clone())),
                ("language", Value::Str(tr.language.clone())),
                ("duration", Value::Double(tr.duration)),
                ("transcript", tr.verbose()),
            ]);
            events(done);
        }
        Err(e) => {
            let message = if whisper_transcriber::is_cancelled(&e) {
                "cancelled".to_string()
            } else {
                e.to_string()
            };
            events(Value::obj([
                ("type", Value::Str("error".to_string())),
                (
                    "error",
                    Value::obj([
                        ("message", Value::Str(message)),
                        ("type", Value::Str("invalid_request_error".to_string())),
                    ]),
                ),
            ]));
        }
    }
    None
}

struct CancelSpeechHooks<'a>(&'a dyn Fn() -> bool);

impl SpeechHooks for CancelSpeechHooks<'_> {
    fn cancelled(&self) -> bool {
        (self.0)()
    }
}

/// `AudioApi.speech`: `POST /v1/audio/speech` with the JSON `body`: `input`, `voice`, `response_format` (`wav` by
/// default), `speed`, plus `temperature` and `seed` of this server.
pub fn speech(
    model: &dyn SpeechModel,
    tools: &AudioDecoder,
    body: &Value,
    max_chars: usize,
    cancelled: &dyn Fn() -> bool,
) -> Reply {
    let input = match body.get("input").and_then(Value::as_str) {
        Some(s) if !javastr::is_blank(s) => s,
        _ => return Reply::bad("'input' (the text to speak) is required"),
    };
    let format = body.get("response_format").and_then(Value::as_str).unwrap_or("wav");
    if !encoder::FORMATS.contains(&format) {
        return Reply::bad(&format!(
            "response_format must be one of [{}]",
            encoder::FORMATS.join(", ")
        ));
    }
    let speed = body.dbl("speed", 1.0);
    if !(0.25..=4.0).contains(&speed) {
        return Reply::bad("speed must be between 0.25 and 4.0");
    }
    let voice = body.get("voice").and_then(Value::as_str);
    let voices = model.voices();
    if let Some(v) = voice
        && !javastr::is_blank(v)
        && !voices.iter().any(|x| x == v)
        && v != "default"
    {
        return Reply::bad(&format!(
            "unknown voice '{v}'; available: [{}]",
            voices.join(", ")
        ));
    }
    let mut o = SpeechOptions::default().with_speed(speed);
    if body.get("temperature").is_some() {
        o = o.with_temperature(body.dbl("temperature", 0.1));
    }
    if body.get("seed").is_some() {
        o = o.with_seed(body.num("seed", -1));
    }
    let selected_voice = match voice {
        Some(v) if v != "default" => Some(v),
        _ => None,
    };
    let pcm = {
        let mut hooks = CancelSpeechHooks(cancelled);
        match speech::synthesize_long(model, input, selected_voice, &o, max_chars, &mut hooks) {
            Ok(p) => p,
            Err(e) => {
                if whisper_transcriber::is_cancelled(&e) {
                    return Reply::error(499, "cancelled", "invalid_request_error", Some("cancelled"));
                }
                return Reply::bad(&e.to_string());
            }
        }
    };
    let out = match encoder::encode(format, &pcm, model.sample_rate(), tools) {
        Ok(out) => out,
        Err(e) => return Reply::bad(&e.to_string()),
    };
    let content_type = encoder::content_type(format).replace("rate=24000", &format!("rate={}", model.sample_rate()));
    Reply::new(200, content_type, out)
}

/// `AudioApi.modelObjects`: the loaded models as `/v1/models` entries.
pub fn model_objects(models: &AudioModels) -> Vec<Value> {
    models
        .list()
        .into_iter()
        .map(|e| {
            Value::obj([
                ("id", Value::Str(e.id)),
                ("object", Value::Str("model".to_string())),
                ("created", Value::Long(e.loaded_at / 1000)),
                ("owned_by", Value::Str("jllm-serve".to_string())),
                ("kind", Value::Str(e.kind.label().to_string())),
                ("backend", Value::Str(e.backend)),
            ])
        })
        .collect()
}
