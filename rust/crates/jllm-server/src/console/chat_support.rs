//! Port of `web/chat/ChatSupport.java` (plus the disconnect probe of `ClientGone.java`, which the SV1 HTTP server's
//! `Request::cancel` flag already implements): request validation shared by `/api/chat` and the console's OpenAI
//! endpoints, sampling parameters, usage, errors and the SSE response with its 15 s keep-alive comments.
#![forbid(unsafe_code)]

use crate::request::CancelFlag;
use crate::response::{Response, StreamHandle};
use indexmap::IndexMap;
use jllm_base::javafmt;
use jllm_base::{json, Value};
use jllm_engine::engine::{Completion, FinishReason, Stats};
use jllm_engine::sampling::SamplingParams;
use std::cell::RefCell;
use std::io;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Monotonic nanoseconds from a process-wide origin (`System.nanoTime()`).
pub fn now_nanos() -> i64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let s = START.get_or_init(Instant::now);
    s.elapsed().as_nanos().min(i64::MAX as u128) as i64
}

/// Java `Character.isWhitespace`: Unicode space separators except the non-breaking ones, plus the ASCII controls
/// 1C..1F (and no U+0085).
pub fn is_java_whitespace(c: char) -> bool {
    match c {
        '\u{00A0}' | '\u{2007}' | '\u{202F}' => false,
        '\t' | '\n' | '\u{0B}' | '\u{0C}' | '\r' | '\u{1C}'..='\u{1F}' => true,
        c => c.is_whitespace() && c != '\u{85}',
    }
}

/// `String.strip()`.
pub fn strip_java(s: &str) -> &str {
    s.trim_matches(is_java_whitespace)
}

/// `String.stripLeading()`.
pub fn strip_leading_java(s: &str) -> &str {
    s.trim_start_matches(is_java_whitespace)
}

/// `String.stripTrailing()`.
pub fn strip_trailing_java(s: &str) -> &str {
    s.trim_end_matches(is_java_whitespace)
}

/// `String.isBlank()`.
pub fn is_java_blank(s: &str) -> bool {
    s.chars().all(is_java_whitespace)
}

/// `String.valueOf(value)` for a JSON value (`null` -> `"null"`, collections in Java's `toString` format).
pub fn java_string_of_value(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "null".to_string(),
        Some(Value::Str(s)) => s.clone(),
        Some(Value::Bool(b)) => b.to_string(),
        Some(Value::Long(n)) => n.to_string(),
        Some(Value::Double(d)) => javafmt::double_to_string(*d),
        Some(Value::Float(f)) => javafmt::float_to_string(*f),
        Some(Value::Array(a)) => {
            let items: Vec<String> = a.iter().map(|x| java_string_of_value(Some(x))).collect();
            format!("[{}]", items.join(", "))
        }
        Some(Value::Object(m)) => {
            let items: Vec<String> = m
                .iter()
                .map(|(k, v)| format!("{k}={}", java_string_of_value(Some(v))))
                .collect();
            format!("{{{}}}", items.join(", "))
        }
    }
}

/// `Json.str(o, key, null)`: only a JSON string counts.
pub fn opt_str<'a>(b: &'a IndexMap<String, Value>, key: &str) -> Option<&'a str> {
    match b.get(key) {
        Some(Value::Str(s)) => Some(s.as_str()),
        _ => None,
    }
}

/// `b.get(key)` with JSON `null` read as absent (Java's `Map.get` returning `null`).
pub fn get_nn<'a>(b: &'a IndexMap<String, Value>, key: &str) -> Option<&'a Value> {
    b.get(key).filter(|v| !v.is_null())
}

pub fn jstr<'a>(b: &'a IndexMap<String, Value>, key: &str, def: &'a str) -> &'a str {
    match b.get(key) {
        Some(Value::Str(s)) => s.as_str(),
        _ => def,
    }
}

pub fn jbool(b: &IndexMap<String, Value>, key: &str, def: bool) -> bool {
    match b.get(key) {
        Some(Value::Bool(x)) => *x,
        _ => def,
    }
}

pub fn jmap<'a>(b: &'a IndexMap<String, Value>, key: &str) -> Option<&'a IndexMap<String, Value>> {
    match b.get(key) {
        Some(Value::Object(m)) => Some(m),
        _ => None,
    }
}

pub fn jlist<'a>(b: &'a IndexMap<String, Value>, key: &str) -> Option<&'a Vec<Value>> {
    match b.get(key) {
        Some(Value::Array(a)) => Some(a),
        _ => None,
    }
}

/// A client error, turned into an OpenAI-style JSON error response (`ChatSupport.RequestError`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestError {
    pub status: u16,
    pub message: String,
    pub kind: String,
    pub code: Option<String>,
}

impl RequestError {
    pub fn invalid(message: impl Into<String>) -> RequestError {
        RequestError {
            status: 400,
            message: message.into(),
            kind: "invalid_request_error".into(),
            code: None,
        }
    }

    pub fn context_exceeded(message: impl Into<String>) -> RequestError {
        RequestError {
            status: 400,
            message: message.into(),
            kind: "invalid_request_error".into(),
            code: Some("context_length_exceeded".into()),
        }
    }

    pub fn message(&self) -> &str {
        &self.message
    }
}

/// Cancels generation once it has run longer than the limit (the clock starts at the first poll, when the engine
/// starts its work).
pub struct Deadline {
    limit_nanos: i64,
    state: Mutex<DeadlineState>,
}

struct DeadlineState {
    start_nanos: Option<i64>,
    expired: bool,
}

impl Deadline {
    pub fn new(limit_ms: i64) -> Deadline {
        Deadline {
            limit_nanos: limit_ms.saturating_mul(1_000_000),
            state: Mutex::new(DeadlineState { start_nanos: None, expired: false }),
        }
    }

    pub fn poll(&self) -> bool {
        if self.limit_nanos <= 0 {
            return false;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let now = now_nanos();
        let Some(start) = st.start_nanos else {
            st.start_nanos = Some(now);
            return false;
        };
        st.expired = now - start >= self.limit_nanos;
        st.expired
    }

    /// The engine's "cancelled" is the OpenAI finish reason "length" when it was this deadline that fired.
    pub fn finish_reason(&self, r: &Completion) -> String {
        let expired = self.state.lock().unwrap_or_else(|e| e.into_inner()).expired;
        if expired && r.finish_reason == FinishReason::Cancelled {
            "length".to_string()
        } else {
            r.finish_reason.as_str().to_string()
        }
    }
}

/// SSE writer (`ChatSupport.Sse`): starts lazily on the first event with the console's headers and flushes every
/// event; a failed write sets `failed` so generation stops at its next check.
pub struct Sse<'a> {
    res: &'a mut Response,
    started: bool,
    failed: Arc<AtomicBool>,
    last_write: Arc<AtomicU64>,
}

impl<'a> Sse<'a> {
    pub fn new(res: &'a mut Response) -> Sse<'a> {
        Sse {
            res,
            started: false,
            failed: Arc::new(AtomicBool::new(false)),
            last_write: Arc::new(AtomicU64::new(now_nanos() as u64)),
        }
    }

    pub fn started(&self) -> bool {
        self.started
    }

    pub fn failed(&self) -> bool {
        self.failed.load(Ordering::Acquire)
    }

    pub fn failed_flag(&self) -> Arc<AtomicBool> {
        self.failed.clone()
    }

    pub fn start(&mut self) -> io::Result<()> {
        if self.started {
            return Ok(());
        }
        // Java sets the content type exactly as "text/event-stream;charset=UTF-8" (no spaces).
        self.res.header("X-Accel-Buffering", "no");
        self.res.start_stream(200, "text/event-stream;charset=UTF-8")?;
        self.started = true;
        Ok(())
    }

    pub fn event(&mut self, e: &Value) -> io::Result<()> {
        self.raw(&format!("data: {}\n\n", json::write(e)))
    }

    pub fn raw(&mut self, s: &str) -> io::Result<()> {
        self.start()?;
        match self.res.write(s) {
            Ok(()) => {
                self.last_write.store(now_nanos() as u64, Ordering::Release);
                Ok(())
            }
            Err(e) => {
                self.failed.store(true, Ordering::Release);
                Err(e)
            }
        }
    }

    /// Starts the stream now and keeps it alive until the returned guard is dropped: an SSE comment every 15 s
    /// when nothing was written for more than 10 s.
    pub fn keep_alive(&mut self) -> io::Result<KeepAlive> {
        self.start()?;
        let handle: StreamHandle = self
            .res
            .stream_handle()
            .ok_or_else(|| io::Error::other("the response stream has no writer"))?;
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let stop2 = stop.clone();
        let failed = self.failed.clone();
        let last_write = self.last_write.clone();
        let join = std::thread::Builder::new()
            .name("sse-keepalive".into())
            .spawn(move || keep_alive_loop(handle, failed, last_write, stop2))
            .map_err(|e| io::Error::other(format!("cannot start the SSE keep-alive thread: {e}")))?;
        Ok(KeepAlive { stop, handle: Some(join) })
    }
}

fn keep_alive_loop(handle: StreamHandle, failed: Arc<AtomicBool>, last_write: Arc<AtomicU64>, stop: Arc<(Mutex<bool>, Condvar)>) {
    let (lock, cv) = &*stop;
    loop {
        let mut s = lock.lock().unwrap_or_else(|e| e.into_inner());
        if *s {
            return;
        }
        let (guard, _) = cv.wait_timeout(s, Duration::from_secs(15)).unwrap_or_else(|e| e.into_inner());
        s = guard;
        if *s {
            return;
        }
        drop(s);
        if failed.load(Ordering::Acquire) {
            continue;
        }
        let now = now_nanos();
        let last = last_write.load(Ordering::Acquire) as i64;
        if now - last > 10_000_000_000 {
            match handle.write(": keep-alive\n\n") {
                Ok(()) => last_write.store(now as u64, Ordering::Release),
                Err(_) => failed.store(true, Ordering::Release),
            }
        }
    }
}

/// Stops the `sse-keepalive` timer when dropped (`task.cancel(false)`).
pub struct KeepAlive {
    stop: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl Drop for KeepAlive {
    fn drop(&mut self) {
        let (lock, cv) = &*self.stop;
        *lock.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cv.notify_all();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// `{"error":{"message":...,"type":...}}` plus `code` when present.
pub fn error_value(message: &str, kind: &str, code: Option<&str>) -> Value {
    let mut fields = vec![
        ("message", Value::Str(message.to_string())),
        ("type", Value::Str(kind.to_string())),
    ];
    if let Some(c) = code {
        fields.push(("code", Value::Str(c.to_string())));
    }
    Value::obj([("error", Value::obj(fields))])
}

/// `ChatSupport.error`: the JSON text of an error body.
pub fn error(message: &str, kind: &str, code: Option<&str>) -> String {
    json::write(&error_value(message, kind, code))
}

/// `ChatSupport.send`: a JSON response with `Content-Length`.
pub fn send(res: &mut Response, status: u16, json_text: &str) -> io::Result<()> {
    res.send_str(status, "application/json", json_text)
}

/// Sends `ChatSupport.error` with the given status.
pub fn send_error(res: &mut Response, status: u16, message: &str, kind: &str, code: Option<&str>) -> io::Result<()> {
    send(res, status, &error(message, kind, code))
}

/// Sends a [`RequestError`] exactly as Java's `ChatSupport.send(res, e.status, error(...))`.
pub fn send_request_error(res: &mut Response, e: &RequestError) -> io::Result<()> {
    send_error(res, e.status, &e.message, &e.kind, e.code.as_deref())
}

/// `application/json`, case-insensitively and with optional parameters such as `; charset=utf-8`.
pub fn is_json(content_type: Option<&str>) -> bool {
    let Some(ct) = content_type else { return false };
    let media = match ct.find(';') {
        Some(i) => &ct[..i],
        None => ct,
    };
    javafmt::trim(media).eq_ignore_ascii_case("application/json")
}

/// With `engine.constrained-tools` off, `response_format` cannot be combined with `tools`.
pub fn check_format_without_tool_constraint(b: &IndexMap<String, Value>) -> Result<(), RequestError> {
    let format = jmap(b, "response_format");
    if jlist(b, "tools").is_some_and(|l| !l.is_empty())
        && jstr(b, "tool_choice", "") != "none"
        && format.is_some()
        && format.is_some_and(|f| jstr(f, "type", "text") != "text")
    {
        return Err(RequestError::invalid(
            "'response_format' cannot be combined with 'tools': the JSON constraint would keep the model from calling them (engine.constrained-tools=false)",
        ));
    }
    Ok(())
}

/// Rejects request features the engine cannot honour rather than silently ignoring them, and checks the tool
/// fields. The other OpenAI extras are validated by `crate::openai::parse`.
pub fn check_unsupported(b: &IndexMap<String, Value>, chat: bool) -> Result<(), RequestError> {
    let tools = get_nn(b, "tools");
    if tools.is_some() && !chat {
        return Err(RequestError::invalid("'tools' is only supported on /v1/chat/completions"));
    }
    if let Some(t) = tools
        && !matches!(t, Value::Array(_)) {
            return Err(RequestError::invalid("'tools' must be an array"));
        }
    if let Some(Value::Array(l)) = tools {
        for t in l {
            let ty = t.str("type", "function");
            let function = t.map("function");
            let name_present = function.is_some_and(|f| matches!(f.get("name"), Some(Value::Str(_))));
            if ty != "function" || function.is_none() || !name_present {
                return Err(RequestError::invalid(
                    "each tool must be {\"type\": \"function\", \"function\": {\"name\": ...}}",
                ));
            }
        }
    }
    if let Some(choice) = get_nn(b, "tool_choice") {
        let valid = match choice {
            Value::Str(s) => s == "none" || s == "auto" || s == "required",
            Value::Object(_) => choice
                .map("function")
                .is_some_and(|f| matches!(f.get("name"), Some(Value::Str(_)))),
            _ => false,
        };
        if !valid {
            return Err(RequestError::invalid(
                "'tool_choice' must be \"none\", \"auto\", \"required\" or {\"type\": \"function\", \"function\": {\"name\": ...}}",
            ));
        }
    }
    if !chat
        && let Some(l) = jlist(b, "prompt")
        && (l.len() != 1 || !matches!(l.first(), Some(Value::Str(_))))
    {
        return Err(RequestError::invalid(
            "'prompt' must be a string or a single-element array of strings (batches and token-id arrays are not supported)",
        ));
    }
    Ok(())
}

/// `Engine.Stats` as OpenAI's `usage` object (key order and number types as Java's `Json.obj`).
pub fn usage(s: &Stats) -> Value {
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

pub fn check_prompt_bytes(bytes: i64, max: i64) -> Result<(), RequestError> {
    if bytes > max {
        return Err(RequestError::context_exceeded(format!("prompt is {bytes} bytes, the limit is {max}")));
    }
    Ok(())
}

/// UTF-8 bytes as Java's `ChatSupport.utf8Length` counts them (UTF-16 surrogate pairs = 4).
pub fn utf8_length(s: &str) -> i64 {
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

/// The prompt ids (with the family BOS) after checking that at least one token is left for the answer.
pub fn check_context(engine: &jllm_engine::engine::Engine, prompt: &[i32]) -> Result<Vec<i32>, RequestError> {
    let p = engine
        .prepare_prompt(prompt)
        .map_err(|e| RequestError::invalid(e.to_string()))?;
    let ctx = engine.model().context_length();
    if p.len() >= ctx {
        return Err(RequestError::context_exceeded(format!(
            "prompt has {} tokens, context is {ctx} (at least one token must be left for the completion)",
            p.len()
        )));
    }
    Ok(p)
}

/// `ChatSupport.params(b, d, room)` (`allowZero = false`).
pub fn params(b: &IndexMap<String, Value>, d: &SamplingParams, room: i32) -> Result<SamplingParams, RequestError> {
    params_with(b, d, room, false)
}

/// `ChatSupport.params`: stop strings, max tokens (clamped to `room`), sampling fields; `allow_zero` is `echo`.
pub fn params_with(
    b: &IndexMap<String, Value>,
    d: &SamplingParams,
    room: i32,
    allow_zero: bool,
) -> Result<SamplingParams, RequestError> {
    let mut stop: Vec<String> = Vec::new();
    match b.get("stop") {
        Some(Value::Str(s)) => stop.push(s.clone()),
        Some(Value::Array(l)) => {
            for o in l {
                stop.push(java_string_of_value(Some(o)));
            }
        }
        _ => {}
    }
    let min = if allow_zero { 0 } else { 1 };
    let mut max_tokens = jnum_opt(b, "max_completion_tokens")
        .or_else(|| jnum_opt(b, "max_tokens"))
        .unwrap_or(i64::from(d.max_tokens));
    if max_tokens < min {
        return Err(RequestError::invalid(format!("max_tokens must be at least {min}")));
    }
    max_tokens = max_tokens.min(i64::from(room));
    let temperature = jdbl(b, "temperature", f64::from(d.temperature)) as f32;
    let top_k = int_field(b, "top_k", d.top_k)?;
    let top_p = jdbl(b, "top_p", f64::from(d.top_p)) as f32;
    let min_p = jdbl(b, "min_p", f64::from(d.min_p)) as f32;
    let rep = jdbl(b, "repetition_penalty", f64::from(d.repetition_penalty)) as f32;
    let pres = jdbl(b, "presence_penalty", f64::from(d.presence_penalty)) as f32;
    let freq = jdbl(b, "frequency_penalty", f64::from(d.frequency_penalty)) as f32;
    let seed = jnum_opt(b, "seed").unwrap_or(d.seed);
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

fn jnum_opt(b: &IndexMap<String, Value>, key: &str) -> Option<i64> {
    match b.get(key) {
        Some(Value::Long(n)) => Some(*n),
        Some(Value::Double(d)) => Some(*d as i64),
        Some(Value::Float(f)) => Some(*f as i64),
        _ => None,
    }
}

fn jdbl(b: &IndexMap<String, Value>, key: &str, def: f64) -> f64 {
    match b.get(key) {
        Some(Value::Long(n)) => *n as f64,
        Some(Value::Double(d)) => *d,
        Some(Value::Float(f)) => f64::from(*f),
        _ => def,
    }
}

fn int_field(b: &IndexMap<String, Value>, key: &str, def: i32) -> Result<i32, RequestError> {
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

/// Whether Qwen3 thinking is on: the request's `enable_thinking` (or `chat_template_kwargs`), else the default.
pub fn thinking(body: &IndexMap<String, Value>, def: bool) -> bool {
    let mut thinking = jbool(body, "enable_thinking", def);
    if let Some(extra) = jmap(body, "chat_template_kwargs") {
        thinking = jbool(extra, "enable_thinking", thinking);
    }
    thinking
}

fn text_bytes(content: Option<&Value>) -> Result<String, RequestError> {
    if let Some(Value::Array(parts)) = content {
        let mut sb = String::new();
        for p in parts {
            if let Some(pm) = p.as_object() {
                let ty = pm.get("type").and_then(Value::as_str);
                if ty == Some("image_url") || ty == Some("input_image") {
                    continue;
                }
            }
            sb.push_str(&crate::console::tool_call_format::text(Some(p))?);
        }
        return Ok(sb);
    }
    crate::console::tool_call_format::text(content)
}

/// Validates the messages array and its size in bytes (before tokenizing).
pub fn messages(body: &IndexMap<String, Value>, max_prompt_bytes: i64) -> Result<Vec<Value>, RequestError> {
    let Some(msgs) = jlist(body, "messages") else {
        return Err(RequestError::invalid("'messages' is required"));
    };
    if msgs.is_empty() {
        return Err(RequestError::invalid("'messages' is required"));
    }
    let mut bytes = 0i64;
    for m in msgs {
        let Some(mm) = m.as_object() else {
            return Err(RequestError::invalid("each message must be an object"));
        };
        bytes += utf8_length(&java_string_of_value(mm.get("role")));
        bytes += utf8_length(&text_bytes(mm.get("content"))?);
        if let Some(calls) = mm.get("tool_calls")
            && !calls.is_null()
        {
            bytes += utf8_length(&json::write(calls));
        }
        check_prompt_bytes(bytes, max_prompt_bytes)?;
    }
    Ok(msgs.clone())
}

/// `ClientGone.of(req)` in Java: the SV1 HTTP server's probe sets the request's cancellation flag as soon as the
/// client closes its connection (or a write failed), so there is no need for Tomcat's coyote internals.
pub fn client_gone(flag: &CancelFlag) -> bool {
    flag.is_set()
}

/// One failure recorded by `emit` (Java's `IOException[] failure`).
pub type Failure = Rc<RefCell<Option<io::Error>>>;

/// Sends an event unless a write already failed (then generation and tool calls stop at the next check).
pub fn emit(sse: &mut Sse<'_>, failure: &Failure, event: Value) {
    if failure.borrow().is_some() {
        return;
    }
    if let Err(e) = sse.event(&event) {
        *failure.borrow_mut() = Some(e);
    }
}
