//! Port of `server/ApiServer.java`: the OpenAI-compatible endpoints on top of the engine.
//!
//! `POST /v1/chat/completions`, `POST /v1/completions` (both with `"stream": true` SSE support), `GET /v1/models`,
//! `GET /health`, the tiny chat page at `/`, plus the optional image, video and audio routes of SV4.
//!
//! The text model is a [`SlotPool`]: with one slot (the default) requests take turns on its engine; with
//! `server.slots` of them each request picks a slot through [`SlotPool::pick`], so several users are served at once.
//! What differs from Java is only structure (docs/18 §18.7): the handler owns an `Arc<Inner>` because the HTTP server
//! takes its handler at [`HttpServer::bind`] time, while Java sets the media routes with `volatile` fields after
//! constructing the server.
#![forbid(unsafe_code)]

use crate::audio_routes::AudioRoutes;
use crate::image_http::ImageHttp;
use crate::video_http::VideoHttp;
use crate::handler::{Handler, HandlerError};
use crate::request::{CancelFlag, Request};
use crate::response::Response;
use crate::HttpServer;
use jllm_base::javafmt::trim;
use jllm_base::{json, Value};
use jllm_engine::engine::{Completion, Decoding, Engine, EngineError, FinishReason, Lease, SlotPool, Stats, TokenLogprob};
use jllm_engine::sampling::SamplingParams;
use jllm_tokenizer::chat_template::Message;
use jllm_tokenizer::Tokenizer;
use std::cell::RefCell;
use std::io;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

/// `ApiServer.Options`.
#[derive(Clone, Debug)]
pub struct Options {
    /// Sampling values used when a request omits a field.
    pub sampling: SamplingParams,
    /// Whether Qwen3 thinking is on when a request does not say.
    pub thinking_default: bool,
    /// Reject prompts larger than this (text, before tokenizing); 0 = 16 * context length.
    pub max_prompt_bytes: i64,
    /// Wall-clock limit for one request's generation (finish_reason "length" when hit); 0 = none.
    pub request_timeout_ms: i64,
    /// Connection limits of the underlying HTTP server.
    pub http: crate::Options,
}

impl Options {
    /// `ApiServer.Options.defaults()`.
    pub fn defaults() -> Options {
        Options {
            sampling: SamplingParams::defaults(),
            thinking_default: false,
            max_prompt_bytes: 0,
            request_timeout_ms: 0,
            http: crate::Options::defaults(),
        }
    }
}

impl Default for Options {
    fn default() -> Self {
        Options::defaults()
    }
}

/// Cancels generation once the request has run for longer than the limit. The clock starts at the first poll,
/// which the engine makes right after acquiring its lock, so time spent queued does not count.
struct Deadline {
    limit_nanos: i64,
    state: Mutex<DeadlineState>,
}

struct DeadlineState {
    start_nanos: Option<i64>,
    expired: bool,
}

impl Deadline {
    fn new(limit_ms: i64) -> Deadline {
        Deadline {
            limit_nanos: limit_ms.saturating_mul(1_000_000),
            state: Mutex::new(DeadlineState { start_nanos: None, expired: false }),
        }
    }

    fn now_nanos() -> i64 {
        // Java System.nanoTime(): monotonic; an Instant converted to nanos since an arbitrary start is close
        // enough for a wall-clock generation limit (the process start time is a valid origin).
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let s = START.get_or_init(std::time::Instant::now);
        s.elapsed().as_nanos().min(i64::MAX as u128) as i64
    }

    fn poll(&self) -> bool {
        if self.limit_nanos <= 0 {
            return false;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = Self::now_nanos();
        let Some(start) = st.start_nanos else {
            st.start_nanos = Some(now);
            return false;
        };
        st.expired = now - start >= self.limit_nanos;
        st.expired
    }

    /// Maps the engine's "cancelled" to the OpenAI finish reason "length" when it was this deadline that fired.
    fn finish_reason(&self, r: &Completion) -> String {
        let expired = self.state.lock().unwrap_or_else(|e| e.into_inner()).expired;
        if expired && r.finish_reason == FinishReason::Cancelled {
            "length".to_string()
        } else {
            r.finish_reason.as_str().to_string()
        }
    }
}

/// A client error: carried out of the request parsing helpers and turned into a JSON error response.
#[derive(Debug)]
struct RequestError {
    status: u16,
    message: String,
    kind: &'static str,
    code: Option<String>,
}

impl RequestError {
    fn invalid(message: impl Into<String>) -> RequestError {
        RequestError {
            status: 400,
            message: message.into(),
            kind: "invalid_request_error",
            code: None,
        }
    }

    fn with_code(message: impl Into<String>, kind: &'static str, code: &str) -> RequestError {
        RequestError { status: 400, message: message.into(), kind, code: Some(code.to_string()) }
    }

    fn from_engine(e: EngineError) -> RequestError {
        RequestError::invalid(e.to_string())
    }
}

struct Inner {
    slots: Option<Arc<SlotPool>>,
    /// The first slot's engine: tokenizer, template, context and vision encoder (the same for every slot);
    /// `None` without a text model.
    engine: Option<Arc<Engine>>,
    model_id: String,
    audio: Mutex<Option<Arc<AudioRoutes>>>,
    images: Mutex<Option<Arc<ImageHttp>>>,
    video: Mutex<Option<Arc<VideoHttp>>>,
    counter: AtomicI64,
    thinking_noted: AtomicBool,
    defaults: SamplingParams,
    thinking_default: bool,
    max_prompt_bytes: i64,
    request_timeout_ms: i64,
    image_max_bytes: AtomicI64,
    image_max_pixels: AtomicI64,
    image_allow_private: AtomicBool,
}

struct ApiHandler(Arc<Inner>);

impl Handler for ApiHandler {
    fn handle(&self, req: &Request, res: &mut Response) -> Result<(), HandlerError> {
        handle(&self.0, req, res)
    }
}

/// The OpenAI-compatible server (`ApiServer`).
pub struct ApiServer {
    inner: Arc<Inner>,
    http: HttpServer,
}

impl ApiServer {
    /// A server with one engine and the default options.
    pub fn with_defaults(engine: Arc<Engine>, model_id: &str, host: &str, port: u16) -> jllm_base::Result<ApiServer> {
        ApiServer::new(engine, model_id, host, port, Options::defaults())
    }

    /// A server whose requests run on one engine (Java: `new ApiServer(engine, modelId, host, port, options)`).
    pub fn new(
        engine: Arc<Engine>,
        model_id: &str,
        host: &str,
        port: u16,
        options: Options,
    ) -> jllm_base::Result<ApiServer> {
        let slots = SlotPool::new(vec![engine], None, None, model_id)
            .map_err(|e| jllm_base::Error::invalid(e.to_string()))?;
        ApiServer::build(Some(Arc::new(slots)), Some(model_id.to_string()), host, port, options)
    }

    /// A server whose requests run on the slots of `slots` (`server.slots`); `None` = no text model, images / video /
    /// audio only.
    pub fn on_slots(
        slots: Option<Arc<SlotPool>>,
        model_id: &str,
        host: &str,
        port: u16,
        options: Options,
    ) -> jllm_base::Result<ApiServer> {
        ApiServer::build(slots, Some(model_id.to_string()), host, port, options)
    }

    fn build(
        slots: Option<Arc<SlotPool>>,
        model_id: Option<String>,
        host: &str,
        port: u16,
        options: Options,
    ) -> jllm_base::Result<ApiServer> {
        let engine = slots.as_ref().map(|s| s.first().clone());
        let model_id = model_id.unwrap_or_default();
        let max_prompt_bytes = if options.max_prompt_bytes > 0 {
            options.max_prompt_bytes
        } else if let Some(e) = &engine {
            16i64 * e.model().context_length() as i64
        } else {
            0
        };
        let inner = Arc::new(Inner {
            slots,
            engine,
            model_id,
            audio: Mutex::new(None),
            images: Mutex::new(None),
            video: Mutex::new(None),
            counter: AtomicI64::new(0),
            thinking_noted: AtomicBool::new(false),
            defaults: options.sampling,
            thinking_default: options.thinking_default,
            max_prompt_bytes,
            request_timeout_ms: options.request_timeout_ms,
            image_max_bytes: AtomicI64::new(32i64 << 20),
            image_max_pixels: AtomicI64::new(jllm_media::vision::image_decoder::MAX_PIXELS),
            image_allow_private: AtomicBool::new(false),
        });
        let http = HttpServer::bind(host, port, options.http, ApiHandler(inner.clone()))?;
        Ok(ApiServer { inner, http })
    }

    pub fn port(&self) -> u16 {
        self.http.port()
    }

    /// Adds the image endpoints (`/v1/images/*`); the text engine may be `None` (images only).
    pub fn with_images(&self, images: Arc<ImageHttp>) -> &Self {
        *self.inner.images.lock().unwrap_or_else(|e| e.into_inner()) = Some(images);
        self
    }

    /// Adds the video endpoints (`/v1/videos/*`); the text engine may be `None` (video only).
    pub fn with_video(&self, video: Arc<VideoHttp>) -> &Self {
        *self.inner.video.lock().unwrap_or_else(|e| e.into_inner()) = Some(video);
        self
    }

    /// Limits for the pictures of a request: file size, decoded pixels, and whether http(s) URLs on private networks
    /// may be fetched.
    pub fn image_limits(&self, max_bytes: i64, max_pixels: i64, allow_private_urls: bool) -> &Self {
        self.inner.image_max_bytes.store(max_bytes, Ordering::Release);
        self.inner.image_max_pixels.store(max_pixels, Ordering::Release);
        self.inner.image_allow_private.store(allow_private_urls, Ordering::Release);
        self
    }

    /// Offers the OpenAI audio endpoints of `audio` as well.
    pub fn set_audio(&self, audio: Arc<AudioRoutes>) {
        *self.inner.audio.lock().unwrap_or_else(|e| e.into_inner()) = Some(audio);
    }

    pub fn serve(&self) {
        self.http.serve();
    }

    pub fn close(&self) {
        self.http.close();
    }
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn error_value(msg: &str, kind: &str, code: Option<&str>) -> String {
    let mut e = vec![("message", Value::Str(msg.to_string())), ("type", Value::Str(kind.to_string()))];
    if let Some(c) = code {
        e.push(("code", Value::Str(c.to_string())));
    }
    json::write(&Value::obj([("error", Value::obj(e))]))
}

fn error_str(msg: &str) -> String {
    error_value(msg, "invalid_request_error", None)
}

fn handle_error(res: &mut Response, e: &RequestError) -> io::Result<()> {
    res.send_str(e.status, "application/json", &error_value(&e.message, e.kind, e.code.as_deref()))
}

fn handle(inner: &Arc<Inner>, req: &Request, res: &mut Response) -> Result<(), HandlerError> {
    let path = req.path.as_str();
    if req.method == "OPTIONS" {
        if res.cors() {
            res.header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                .header(
                    "Access-Control-Allow-Headers",
                    &format!("Content-Type, Authorization, {}", crate::openai::PRIORITY_HEADER),
                )
                .header("Access-Control-Max-Age", "86400");
        }
        res.send(204, "text/plain", b"")?;
        return Ok(());
    }
    let img = inner.images.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(img) = &img
        && img.handle(path, req, res)? {
            return Ok(());
        }
    let vid = inner.video.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(vid) = &vid
        && vid.handle(path, req, res)? {
            return Ok(());
        }
    let ar = inner.audio.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(ar) = &ar
        && ar.handle(path, req, res)? {
            return Ok(());
        }
    match path {
        "/" | "/index.html" => {
            res.send_str(200, "text/html; charset=utf-8", crate::web_ui::HTML)?;
        }
        "/health" => {
            let body = if let Some(slots) = &inner.slots {
                let queued = slots.admission().map_or(0i64, |a| a.queued() as i64);
                Value::obj([
                    ("status", Value::Str("ok".into())),
                    ("model", Value::Str(inner.model_id.clone())),
                    ("slots", Value::Long(slots.size() as i64)),
                    ("busy_slots", Value::Long(slots.busy() as i64)),
                    ("queued", Value::Long(queued)),
                ])
            } else {
                Value::obj([
                    ("status", Value::Str("ok".into())),
                    ("model", Value::Str(inner.model_id.clone())),
                ])
            };
            res.send_str(200, "application/json", &json::write(&body))?;
        }
        "/v1/models" => {
            let mut data: Vec<Value> = Vec::new();
            if inner.engine.is_some() {
                data.push(Value::obj([
                    ("id", Value::Str(inner.model_id.clone())),
                    ("object", Value::Str("model".into())),
                    ("owned_by", Value::Str("jllm-serve".into())),
                    ("kind", Value::Str("text".into())),
                ]));
            }
            if let Some(img) = &img {
                data.push(img.model_object());
            }
            if let Some(vid) = &vid {
                data.push(vid.model_object());
            }
            if let Some(ar) = &ar {
                data.extend(ar.model_objects());
            }
            let body = Value::obj([
                ("object", Value::Str("list".into())),
                ("data", Value::Array(data)),
            ]);
            res.send_str(200, "application/json", &json::write(&body))?;
        }
        "/v1/chat/completions" => completion(inner, req, res, true)?,
        "/v1/completions" => completion(inner, req, res, false)?,
        _ => {
            res.send_str(404, "application/json", &error_str(&format!("not found: {path}")))?;
        }
    }
    Ok(())
}

fn get_nn<'a>(b: &'a indexmap::IndexMap<String, Value>, key: &str) -> Option<&'a Value> {
    b.get(key).filter(|v| !v.is_null())
}

fn jstr<'a>(b: &'a indexmap::IndexMap<String, Value>, key: &str, def: &'a str) -> &'a str {
    match b.get(key) {
        Some(Value::Str(s)) => s,
        _ => def,
    }
}

fn jbool(b: &indexmap::IndexMap<String, Value>, key: &str, def: bool) -> bool {
    match b.get(key) {
        Some(Value::Bool(x)) => *x,
        _ => def,
    }
}

fn jmap<'a>(
    b: &'a indexmap::IndexMap<String, Value>,
    key: &str,
) -> Option<&'a indexmap::IndexMap<String, Value>> {
    match b.get(key) {
        Some(Value::Object(m)) => Some(m),
        _ => None,
    }
}

fn jlist<'a>(b: &'a indexmap::IndexMap<String, Value>, key: &str) -> Option<&'a Vec<Value>> {
    match b.get(key) {
        Some(Value::Array(a)) => Some(a),
        _ => None,
    }
}

fn value_to_java_string(v: &Value) -> String {
    match v {
        Value::Null => "null".into(),
        Value::Bool(b) => b.to_string(),
        Value::Long(n) => n.to_string(),
        Value::Double(d) => jllm_base::javafmt::double_to_string(*d),
        Value::Float(f) => jllm_base::javafmt::float_to_string(*f),
        Value::Str(s) => s.clone(),
        other => json::write(other),
    }
}

fn utf8_length(s: &str) -> i64 {
    let u: Vec<u16> = s.encode_utf16().collect();
    let mut n = 0i64;
    let mut i = 0;
    while i < u.len() {
        let c = u[i];
        if c < 0x80 {
            n += 1;
        } else if c < 0x800 {
            n += 2;
        } else if (0xD800..=0xDBFF).contains(&c) && i + 1 < u.len() && (0xDC00..=0xDFFF).contains(&u[i + 1]) {
            n += 4;
            i += 1;
        } else {
            n += 3;
        }
        i += 1;
    }
    n
}

fn check_unsupported(b: &indexmap::IndexMap<String, Value>, chat: bool) -> Result<(), RequestError> {
    if let Some(Value::Array(l)) = b.get("tools")
        && !l.is_empty() {
            return Err(RequestError::invalid("'tools' is not supported"));
        }
    if let Some(tc) = get_nn(b, "tool_choice")
        && !matches!(tc, Value::Str(s) if s == "none") {
            return Err(RequestError::invalid("'tool_choice' is not supported"));
        }
    if !chat
        && let Some(Value::Array(l)) = b.get("prompt")
            && (l.len() != 1 || !matches!(l.first(), Some(Value::Str(_)))) {
                return Err(RequestError::invalid(
                    "'prompt' must be a string or a single-element array of strings (batches and token-id arrays are not supported)",
                ));
            }
    Ok(())
}

fn content_type_is_json(content_type: Option<&str>) -> bool {
    let Some(ct) = content_type else { return false };
    let media = match ct.find(';') {
        Some(i) => &ct[..i],
        None => ct,
    };
    trim(media).eq_ignore_ascii_case("application/json")
}

fn prompt_text(body: &indexmap::IndexMap<String, Value>) -> String {
    let mut p = body.get("prompt");
    if let Some(Value::Array(l)) = p {
        p = l.first();
    }
    match p {
        Some(Value::Str(s)) => s.clone(),
        _ => String::new(),
    }
}

fn check_prompt_bytes(inner: &Inner, bytes: i64) -> Result<(), RequestError> {
    if bytes > inner.max_prompt_bytes {
        return Err(RequestError::with_code(
            format!("prompt is {bytes} bytes, the limit is {}", inner.max_prompt_bytes),
            "invalid_request_error",
            "context_length_exceeded",
        ));
    }
    Ok(())
}

fn chat_prompt(inner: &Inner, engine: &Engine, body: &indexmap::IndexMap<String, Value>, json_out: bool) -> Result<Vec<i32>, RequestError> {
    let msgs = jlist(body, "messages");
    let Some(msgs) = msgs else {
        return Err(RequestError::invalid("'messages' is required"));
    };
    if msgs.is_empty() {
        return Err(RequestError::invalid("'messages' is required"));
    }
    let mut list: Vec<Message> = Vec::with_capacity(msgs.len());
    let mut bytes = 0i64;
    for m in msgs {
        let role = match m {
            Value::Object(mm) => jstr(mm, "role", "user"),
            _ => "user",
        };
        let content = match m {
            Value::Object(mm) => mm.get("content"),
            _ => None,
        };
        let text = match content {
            Some(Value::Str(s)) => s.clone(),
            Some(Value::Array(parts)) => {
                let mut sb = String::new();
                for p in parts {
                    let ty = match p {
                        Value::Object(pm) => jstr(pm, "type", "text").to_string(),
                        _ => "?".to_string(),
                    };
                    if ty != "text" {
                        return Err(RequestError::invalid(format!(
                            "message content parts must be of type \"text\" (got \"{ty}\"); images and audio are not supported"
                        )));
                    }
                    if let Value::Object(pm) = p {
                        sb.push_str(jstr(pm, "text", ""));
                    }
                }
                sb
            }
            _ => String::new(),
        };
        bytes += utf8_length(role) + utf8_length(&text);
        check_prompt_bytes(inner, bytes)?;
        list.push(Message::new(role, text));
    }
    let mut thinking = jbool(body, "enable_thinking", inner.thinking_default);
    let extra = jmap(body, "chat_template_kwargs");
    if let Some(extra) = extra {
        thinking = jbool(extra, "enable_thinking", thinking);
    }
    let thinking_given = body.contains_key("enable_thinking")
        || extra.is_some_and(|m| m.contains_key("enable_thinking"));
    let template = engine.template().name();
    if thinking_given && template != "chatml-qwen3" && !inner.thinking_noted.swap(true, Ordering::AcqRel) {
        eprintln!(
            "note: enable_thinking only applies to the Qwen3 chat template; this model uses \"{template}\", the field is ignored (reported once)"
        );
    }
    engine.render_chat(&list, thinking && !json_out, None).map_err(RequestError::from_engine)
}

/// An integer request field in `[0, Integer.MAX_VALUE]`; fractions, negatives and larger values are a 400.
fn int_field(b: &indexmap::IndexMap<String, Value>, key: &str, def: i32) -> Result<i32, RequestError> {
    let Some(v) = get_nn(b, key) else {
        return Ok(def);
    };
    let x = match v {
        Value::Long(n) => *n as f64,
        Value::Double(d) => {
            if *d != d.round_ties_even() {
                return Err(RequestError::invalid(format!("'{key}' must be an integer")));
            }
            *d
        }
        Value::Float(f) => {
            let d = f64::from(*f);
            if d != d.round_ties_even() {
                return Err(RequestError::invalid(format!("'{key}' must be an integer")));
            }
            d
        }
        _ => return Err(RequestError::invalid(format!("'{key}' must be an integer"))),
    };
    if x < 0.0 || x > f64::from(i32::MAX) {
        return Err(RequestError::invalid(format!(
            "'{key}' must be between 0 and {}",
            i32::MAX
        )));
    }
    Ok(x as i32)
}

fn params(inner: &Inner, b: &indexmap::IndexMap<String, Value>, room: usize, allow_zero: bool) -> Result<SamplingParams, RequestError> {
    let d = &inner.defaults;
    let mut stop: Vec<String> = Vec::new();
    if let Some(s) = get_nn(b, "stop") {
        match s {
            Value::Str(st) => stop.push(st.clone()),
            Value::Array(l) => {
                for o in l {
                    stop.push(value_to_java_string(o));
                }
            }
            _ => {}
        }
    }
    let max_tokens = match b.get("max_completion_tokens") {
        Some(Value::Long(_)) | Some(Value::Double(_)) | Some(Value::Float(_)) => {
            // Json.num(b, "max_completion_tokens", Json.num(b, "max_tokens", d.maxTokens()))
            match &b["max_completion_tokens"] {
                Value::Long(n) => *n,
                Value::Double(x) => *x as i64,
                Value::Float(f) => *f as i64,
                _ => unreachable!(),
            }
        }
        _ => match b.get("max_tokens") {
            Some(Value::Long(n)) => *n,
            Some(Value::Double(x)) => *x as i64,
            Some(Value::Float(f)) => *f as i64,
            _ => i64::from(d.max_tokens),
        },
    };
    let min = if allow_zero { 0 } else { 1 };
    if max_tokens < min {
        return Err(RequestError::invalid(format!("max_tokens must be at least {min}")));
    }
    let max_tokens = max_tokens.min(room as i64);
    let temperature = jdbl(b, "temperature", f64::from(d.temperature)) as f32;
    let top_p = jdbl(b, "top_p", f64::from(d.top_p)) as f32;
    let min_p = jdbl(b, "min_p", f64::from(d.min_p)) as f32;
    let rep = jdbl(b, "repetition_penalty", f64::from(d.repetition_penalty)) as f32;
    let pres = jdbl(b, "presence_penalty", f64::from(d.presence_penalty)) as f32;
    let freq = jdbl(b, "frequency_penalty", f64::from(d.frequency_penalty)) as f32;
    let seed = jnum(b, "seed", d.seed);
    let top_k = int_field(b, "top_k", d.top_k)?;
    SamplingParams::new(
        temperature,
        top_k,
        top_p,
        min_p,
        rep,
        pres,
        freq,
        seed,
        max_tokens as i32,
        stop,
    )
    .map_err(|e| RequestError::invalid(e.to_string()))
}

fn jdbl(b: &indexmap::IndexMap<String, Value>, key: &str, def: f64) -> f64 {
    match b.get(key) {
        Some(Value::Long(n)) => *n as f64,
        Some(Value::Double(d)) => *d,
        Some(Value::Float(f)) => f64::from(*f),
        _ => def,
    }
}

fn jnum(b: &indexmap::IndexMap<String, Value>, key: &str, def: i64) -> i64 {
    match b.get(key) {
        Some(Value::Long(n)) => *n,
        Some(Value::Double(d)) => *d as i64,
        Some(Value::Float(f)) => *f as i64,
        _ => def,
    }
}

fn completion(inner: &Arc<Inner>, req: &Request, res: &mut Response, chat: bool) -> Result<(), HandlerError> {
    let Some(engine) = inner.engine.clone() else {
        res.send_str(
            404,
            "application/json",
            &error_str("no text model is loaded (this server was started with --model none)"),
        )?;
        return Ok(());
    };
    if req.method != "POST" {
        res.send_str(405, "application/json", &error_str("use POST"))?;
        return Ok(());
    }
    if !content_type_is_json(req.headers.get("content-type")) {
        res.send_str(415, "application/json", &error_str("Content-Type must be application/json"))?;
        return Ok(());
    }
    let mut body = match json::parse_object(&req.body_text()) {
        Ok(b) => b,
        Err(e) => {
            res.send_str(400, "application/json", &error_str(&format!("invalid JSON: {e}")))?;
            return Ok(());
        }
    };
    crate::openai::header_priority(&mut body, req.headers.get("x-jllm-priority"));
    let tok = engine.tokenizer().clone();
    let prepared: Result<_, RequestError> = (|| {
        check_unsupported(&body, chat)?;
        let o = crate::openai::parse(&body, chat, tok.vocab_size() as i32)
            .map_err(|e| RequestError::invalid(e.to_string()))?;
        let ids: Vec<i32>;
        let mut echo_text = String::new();
        if chat {
            if let Some(raw) = jlist(&body, "messages")
                && jllm_media::vision::image_parts::has_images(raw) {
                    if !engine.model().supports_embeds() {
                        return Err(RequestError::invalid(
                            "this model cannot see images: it was loaded without a vision projector (mmproj); see model.mmproj",
                        ));
                    }
                    // The vision projector and MediaPrompt builder are V2/V3; this server has no engine.vision() yet.
                    let _ = (
                        inner.image_allow_private.load(Ordering::Acquire),
                        inner.image_max_bytes.load(Ordering::Acquire),
                        inner.image_max_pixels.load(Ordering::Acquire),
                    );
                    return Err(RequestError::invalid(
                        "image messages need the vision projector, which is not ported yet (WP V2/V3)",
                    ));
                }
            ids = chat_prompt(inner, &engine, &body, o.json())?;
        } else if o.suffix.is_some() {
            let suffix = o.suffix.as_deref().unwrap_or("");
            let text = prompt_text(&body);
            check_prompt_bytes(inner, utf8_length(&text) + utf8_length(suffix))?;
            ids = crate::openai::fim_prompt(&tok, &text, suffix)
                .map_err(|e| RequestError::invalid(e.to_string()))?;
        } else {
            let text = prompt_text(&body);
            check_prompt_bytes(inner, utf8_length(&text))?;
            ids = tok.encode(&text);
        }
        let prepared = engine.prepare_prompt(&ids).map_err(RequestError::from_engine)?;
        let echo_from = prepared.len() - ids.len();
        if o.echo {
            echo_text = prompt_text(&body);
        }
        let ctx = engine.model().context_length();
        if prepared.len() >= ctx {
            return Err(RequestError::with_code(
                format!(
                    "prompt has {} tokens, context is {ctx} (at least one token must be left for the completion)",
                    prepared.len()
                ),
                "invalid_request_error",
                "context_length_exceeded",
            ));
        }
        let p = params(inner, &body, ctx - prepared.len(), o.echo)?;
        Ok((o, ids, prepared, echo_from, echo_text, p))
    })();
    let (o, _ids, prompt, echo_from, echo_text, sampling) = match prepared {
        Ok(v) => v,
        Err(e) => {
            handle_error(res, &e)?;
            return Ok(());
        }
    };
    let stream = jbool(&body, "stream", false);
    let stream_options = jmap(&body, "stream_options");
    let separate_usage = stream_options.is_some();
    let include_usage = stream_options.is_none_or(|so| jbool(so, "include_usage", false));
    let id = format!(
        "{}{:x}-{}",
        if chat { "chatcmpl-" } else { "cmpl-" },
        now_ms(),
        inner.counter.fetch_add(1, Ordering::AcqRel) + 1
    );
    let created = now_ms() / 1000;
    let object = if chat {
        if stream { "chat.completion.chunk" } else { "chat.completion" }
    } else {
        "text_completion"
    };
    let decoding = o.decoding(&tok);
    let session = match body.get("user") {
        Some(Value::Str(s)) => Some(s.clone()),
        _ => None,
    };
    let slots = inner.slots.as_ref().expect("engine implies slots");
    let lease = match pick(slots, &engine, &prompt, session.as_deref(), &decoding, req, res)? {
        Some(l) => l,
        None => return Ok(()),
    };
    generate(
        inner,
        lease.engine(),
        req,
        res,
        chat,
        stream,
        &o,
        &prompt,
        &sampling,
        &decoding,
        echo_from,
        &echo_text,
        separate_usage,
        include_usage,
        &id,
        created,
        object,
        &tok,
    )
}

fn pick(
    slots: &SlotPool,
    engine: &Engine,
    prompt: &[i32],
    session: Option<&str>,
    decoding: &Decoding,
    req: &Request,
    res: &mut Response,
) -> Result<Option<Lease>, HandlerError> {
    let _scope = jllm_engine::engine::priority::enter(decoding.priority);
    match slots.pick(prompt, session, decoding.priority, &|| req.client_gone(), engine.queue_timeout_ms()) {
        Ok(l) => Ok(Some(l)),
        Err(EngineError::Abandoned) => {
            Err(HandlerError::Io(io::Error::other("client disconnected while queued for a slot")))
        }
        Err(EngineError::Overloaded(m)) => {
            res.send_str(
                503,
                "application/json",
                &error_value(&m, "server_error", Some("overloaded")),
            )?;
            Ok(None)
        }
        Err(e) => Err(HandlerError::Failed(e.to_string())),
    }
}

fn usage(s: &Stats) -> Value {
    let round = |x: f64| -> i64 { (x + 0.5).floor() as i64 };
    Value::obj([
        ("prompt_tokens", Value::Long(s.prompt_tokens as i64)),
        ("completion_tokens", Value::Long(s.generated_tokens as i64)),
        ("total_tokens", Value::Long((s.prompt_tokens + s.generated_tokens) as i64)),
        ("cached_tokens", Value::Long(s.cached_tokens as i64)),
        (
            "prompt_tokens_details",
            Value::obj([("cached_tokens", Value::Long(s.cached_tokens as i64))]),
        ),
        ("prefill_ms", Value::Long(round(s.prefill_ms))),
        ("decode_ms", Value::Long(round(s.decode_ms))),
        ("drafted_tokens", Value::Long(s.drafted_tokens as i64)),
        ("accepted_draft_tokens", Value::Long(s.accepted_tokens as i64)),
        ("forced_tokens", Value::Long(s.forced_tokens as i64)),
        ("tokens_per_second", Value::Double(round(s.tok_per_sec() * 10.0) as f64 / 10.0)),
    ])
}

fn chunk_event(id: &str, object: &str, created: i64, model_id: &str, choice: Value) -> Value {
    Value::obj([
        ("id", Value::Str(id.to_string())),
        ("object", Value::Str(object.to_string())),
        ("created", Value::Long(created)),
        ("model", Value::Str(model_id.to_string())),
        ("choices", Value::Array(vec![choice])),
    ])
}

fn start_stream(res: &mut Response) -> io::Result<()> {
    if !res.started() {
        res.start_stream(200, "text/event-stream; charset=utf-8")?;
    }
    Ok(())
}

fn sse(res: &mut Response, event: &Value) -> io::Result<()> {
    res.write(&format!("data: {}\n\n", json::write(event)))
}

#[allow(clippy::too_many_arguments)]
fn generate(
    inner: &Arc<Inner>,
    engine: &Engine,
    req: &Request,
    res: &mut Response,
    chat: bool,
    stream: bool,
    o: &crate::openai::Options,
    prompt: &[i32],
    sampling: &SamplingParams,
    decoding: &Decoding,
    echo_from: usize,
    echo_text: &str,
    separate_usage: bool,
    include_usage: bool,
    id: &str,
    created: i64,
    object: &str,
    tok: &Tokenizer,
) -> Result<(), HandlerError> {
    let deadline = Deadline::new(inner.request_timeout_ms);
    if !stream {
        let cancelled = || req.client_gone() || deadline.poll();
        let all = engine
            .generate_choices(prompt, sampling, decoding, o.count(), None, &cancelled)
            .map_err(|e| match e {
                EngineError::Overloaded(m) => OverloadOrInvalid::Overloaded(m),
                EngineError::InvalidArgument(m) => OverloadOrInvalid::Invalid(m),
                other => OverloadOrInvalid::Other(other.to_string()),
            });
        let all = match all {
            Ok(a) => a,
            Err(OverloadOrInvalid::Overloaded(m)) => {
                res.send_str(503, "application/json", &error_value(&m, "server_error", Some("overloaded")))?;
                return Ok(());
            }
            Err(OverloadOrInvalid::Invalid(m)) => {
                res.send_str(
                    400,
                    "application/json",
                    &error_value(&m, "invalid_request_error", Some("context_length_exceeded")),
                )?;
                return Ok(());
            }
            Err(OverloadOrInvalid::Other(m)) => return Err(HandlerError::Failed(m)),
        };
        let chosen = crate::openai::select(all.clone(), o);
        let mut choices: Vec<Value> = Vec::with_capacity(chosen.len());
        for (i, r) in chosen.iter().enumerate() {
            let mut choice = indexmap::IndexMap::new();
            choice.insert("index".into(), Value::Long(i as i64));
            if chat {
                choice.insert(
                    "message".into(),
                    Value::obj([
                        ("role", Value::Str("assistant".into())),
                        ("content", Value::Str(r.text.clone())),
                    ]),
                );
            } else {
                choice.insert("text".into(), Value::Str(format!("{echo_text}{}", r.text)));
            }
            if o.logprobs {
                choice.insert(
                    "logprobs".into(),
                    crate::openai::choice_logprobs(chat, r, o, prompt, echo_from, tok),
                );
            }
            choice.insert(
                "finish_reason".into(),
                Value::Str(deadline.finish_reason(r)),
            );
            choices.push(Value::Object(choice));
        }
        let body = Value::obj([
            ("id", Value::Str(id.to_string())),
            ("object", Value::Str(object.to_string())),
            ("created", Value::Long(created)),
            ("model", Value::Str(inner.model_id.clone())),
            ("choices", Value::Array(choices)),
            ("usage", usage(&crate::openai::total(&all))),
        ]);
        res.send_str(200, "application/json", &json::write(&body))?;
        return Ok(());
    }

    // The stream headers are sent lazily, once the engine has the request: until then a queue timeout can still
    // be a 503. The choices run one after the other; every chunk carries its choice's index.
    let failure: Rc<RefCell<Option<io::Error>>> = Rc::new(RefCell::new(None));
    let finished: Rc<RefCell<Vec<Completion>>> = Rc::new(RefCell::new(Vec::new()));
    let count = o.count();
    let cancel = req.cancel.clone();
    let mut sink = StreamSink {
        res,
        failure: failure.clone(),
        chat,
        o,
        prompt,
        echo_from,
        echo_text,
        tok,
        id,
        object,
        created,
        model_id: &inner.model_id,
        cancel: cancel.clone(),
        begun: vec![false; count],
        pending: (0..count).map(|_| Vec::new()).collect(),
        offsets: vec![0i32; count],
        finished: finished.clone(),
        prompt_lps: None,
        include_usage,
        separate_usage,
        deadline: &deadline,
    };
    let cancelled = || {
        failure.borrow().is_some() || cancel.is_set() || deadline.poll()
    };
    let result = engine.generate_choices(prompt, sampling, decoding, count, Some(&mut sink), &cancelled);
    drop(sink);
    if let Err(e) = result {
        if res.started() {
            // The status line is long gone: tell the client in-band, then end the stream without [DONE].
            let ev = Value::obj([(
                "error",
                Value::obj([
                    ("message", Value::Str("internal server error".into())),
                    ("type", Value::Str("server_error".into())),
                ]),
            )]);
            let _ = sse(res, &ev);
            let _ = res.end();
            return Err(HandlerError::Failed(e.to_string()));
        }
        match e {
            EngineError::Overloaded(m) => {
                res.send_str(503, "application/json", &error_value(&m, "server_error", Some("overloaded")))?;
            }
            EngineError::InvalidArgument(m) => {
                res.send_str(
                    400,
                    "application/json",
                    &error_value(&m, "invalid_request_error", Some("context_length_exceeded")),
                )?;
            }
            other => return Err(HandlerError::Failed(other.to_string())),
        }
        return Ok(());
    }
    if let Some(e) = failure.borrow_mut().take() {
        return Err(HandlerError::Io(e));
    }
    if req.client_gone() {
        return Err(HandlerError::Io(io::Error::other("client disconnected")));
    }
    start_stream(res)?;
    if include_usage && separate_usage {
        let ev = Value::obj([
            ("id", Value::Str(id.to_string())),
            ("object", Value::Str(object.to_string())),
            ("created", Value::Long(created)),
            ("model", Value::Str(inner.model_id.clone())),
            ("choices", Value::Array(Vec::new())),
            ("usage", usage(&crate::openai::total(&finished.borrow()))),
        ]);
        sse(res, &ev)?;
    }
    res.write("data: [DONE]\n\n")?;
    res.end()?;
    Ok(())
}

enum OverloadOrInvalid {
    Overloaded(String),
    Invalid(String),
    Other(String),
}

struct StreamSink<'a> {
    res: &'a mut Response,
    failure: Rc<RefCell<Option<io::Error>>>,
    chat: bool,
    o: &'a crate::openai::Options,
    prompt: &'a [i32],
    echo_from: usize,
    echo_text: &'a str,
    tok: &'a Tokenizer,
    id: &'a str,
    object: &'a str,
    created: i64,
    model_id: &'a str,
    cancel: CancelFlag,
    begun: Vec<bool>,
    pending: Vec<Vec<TokenLogprob>>,
    offsets: Vec<i32>,
    finished: Rc<RefCell<Vec<Completion>>>,
    prompt_lps: Option<Vec<Option<TokenLogprob>>>,
    include_usage: bool,
    separate_usage: bool,
    deadline: &'a Deadline,
}

impl StreamSink<'_> {
    fn begin(&mut self, i: usize) -> io::Result<()> {
        start_stream(self.res)?;
        if self.begun[i] {
            return Ok(());
        }
        self.begun[i] = true;
        if self.chat {
            let choice = Value::obj([
                ("index", Value::Long(i as i64)),
                (
                    "delta",
                    Value::obj([
                        ("role", Value::Str("assistant".into())),
                        ("content", Value::Str(String::new())),
                    ]),
                ),
                ("finish_reason", Value::Null),
            ]);
            sse(self.res, &chunk_event(self.id, self.object, self.created, self.model_id, choice))?;
        } else if self.o.echo {
            let mut c = indexmap::IndexMap::new();
            c.insert("index".into(), Value::Long(i as i64));
            c.insert("text".into(), Value::Str(self.echo_text.to_string()));
            if self.o.logprobs {
                c.insert(
                    "logprobs".into(),
                    crate::openai::echo_logprobs(
                        self.prompt,
                        self.echo_from,
                        self.prompt_lps.as_deref(),
                        self.tok,
                        &mut self.offsets[i],
                    ),
                );
            }
            c.insert("finish_reason".into(), Value::Null);
            sse(self.res, &chunk_event(self.id, self.object, self.created, self.model_id, Value::Object(c)))?;
        }
        Ok(())
    }

    fn send(&mut self, i: usize, text: Option<&str>, finish: Option<&str>, last: Option<&Completion>) {
        if self.failure.borrow().is_some() {
            return;
        }
        let r = (|| -> io::Result<()> {
            self.begin(i)?;
            let mut c = indexmap::IndexMap::new();
            c.insert("index".into(), Value::Long(i as i64));
            if self.chat {
                let delta = match text {
                    Some(t) => Value::obj([("content", Value::Str(t.to_string()))]),
                    None => Value::Object(indexmap::IndexMap::new()),
                };
                c.insert("delta".into(), delta);
            } else {
                c.insert("text".into(), Value::Str(text.unwrap_or("").to_string()));
            }
            if self.o.logprobs {
                let value = match crate::openai::drain_logprobs(
                    self.chat,
                    &mut self.pending[i],
                    self.tok,
                    &mut self.offsets[i],
                ) {
                    Some(v) => v,
                    None => Value::Null,
                };
                c.insert("logprobs".into(), value);
            }
            c.insert(
                "finish_reason".into(),
                match finish {
                    Some(f) => Value::Str(f.to_string()),
                    None => Value::Null,
                },
            );
            let mut event = indexmap::IndexMap::new();
            event.insert("id".into(), Value::Str(self.id.to_string()));
            event.insert("object".into(), Value::Str(self.object.to_string()));
            event.insert("created".into(), Value::Long(self.created));
            event.insert("model".into(), Value::Str(self.model_id.to_string()));
            event.insert("choices".into(), Value::Array(vec![Value::Object(c)]));
            if last.is_some() && i == self.begun.len().saturating_sub(1) && self.include_usage && !self.separate_usage {
                event.insert(
                    "usage".into(),
                    usage(&crate::openai::total(&self.finished.borrow())),
                );
            }
            sse(self.res, &Value::Object(event))
        })();
        if let Err(e) = r {
            *self.failure.borrow_mut() = Some(e);
        }
    }
}

impl jllm_engine::engine::ChoiceSink for StreamSink<'_> {
    fn prefilled(
        &mut self,
        i: usize,
        lps: Option<&[Option<TokenLogprob>]>,
    ) -> io::Result<()> {
        if i == 0 {
            self.prompt_lps = lps.map(|s| s.to_vec());
        }
        if self.failure.borrow().is_none() && self.o.echo
            && let Err(e) = self.begin(i) {
                *self.failure.borrow_mut() = Some(e);
            }
        Ok(())
    }

    fn text(&mut self, i: usize, text: &str) -> io::Result<()> {
        self.send(i, Some(text), None, None);
        Ok(())
    }

    fn token(&mut self, i: usize, lp: &TokenLogprob) -> io::Result<()> {
        self.pending[i].push(lp.clone());
        Ok(())
    }

    fn done(&mut self, i: usize, r: &Completion) -> io::Result<()> {
        self.finished.borrow_mut().push(r.clone());
        if !self.cancel.is_set() {
            let reason = self.deadline.finish_reason(r);
            self.send(i, None, Some(&reason), Some(r));
        }
        Ok(())
    }
}

