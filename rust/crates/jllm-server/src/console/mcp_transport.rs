//! Port of `web/mcp/McpTransport.java`: JSON-RPC 2.0 over one transport, with request ids, a pending-request table,
//! server-request answers (`ping`, `roots/list`), notifications and connection shutdown.
#![forbid(unsafe_code)]

use indexmap::IndexMap;
use jllm_base::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::io::{self, Read};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// An error from a transport. `Rpc` is Java `McpTransport.RpcException` (an error response from the server);
/// everything else is an `IOException` with the same message Java would pass to `getMessage()`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum McpError {
    Rpc { code: i64, message: String },
    Io(String),
}

impl McpError {
    pub fn message(&self) -> &str {
        match self {
            McpError::Rpc { message, .. } => message,
            McpError::Io(message) => message,
        }
    }

    pub fn code(&self) -> Option<i64> {
        match self {
            McpError::Rpc { code, .. } => Some(*code),
            McpError::Io(_) => None,
        }
    }

    pub fn io(message: impl Into<String>) -> McpError {
        McpError::Io(message.into())
    }
}

impl fmt::Display for McpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for McpError {}

/// One waiting request (public only because the default trait method names it; its fields stay private).
pub struct Pending {
    result: Mutex<Option<Result<Value, McpError>>>,
    ready: Condvar,
}

impl Pending {
    fn new() -> Pending {
        Pending { result: Mutex::new(None), ready: Condvar::new() }
    }

    fn complete(&self, value: Result<Value, McpError>) {
        let mut g = self.result.lock().unwrap_or_else(|e| e.into_inner());
        if g.is_none() {
            *g = Some(value);
            self.ready.notify_all();
        }
    }
}

/// The notification listener of a transport (`Consumer<String>` in Java).
pub type NotificationListener = Arc<dyn Fn(String) + Send + Sync>;

/// The state shared by a transport: request ids, waiting requests, the notification listener and the close reason.
pub struct TransportCore {
    ids: AtomicU64,
    pending: Mutex<HashMap<i64, Arc<Pending>>>,
    notifications: Mutex<Option<NotificationListener>>,
    closed_because: Mutex<Option<String>>,
}

impl Default for TransportCore {
    fn default() -> Self {
        TransportCore {
            ids: AtomicU64::new(0),
            pending: Mutex::new(HashMap::new()),
            notifications: Mutex::new(None),
            closed_because: Mutex::new(None),
        }
    }
}

impl TransportCore {
    pub fn new() -> TransportCore {
        TransportCore::default()
    }

    fn next_id(&self) -> i64 {
        self.ids.fetch_add(1, Ordering::SeqCst) as i64 + 1
    }

    pub fn set_notification_listener(&self, listener: NotificationListener) {
        *self.notifications.lock().unwrap_or_else(|e| e.into_inner()) = Some(listener);
    }

    pub fn is_closed(&self) -> bool {
        self.closed_because.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    pub fn closed_reason(&self) -> Option<String> {
        self.closed_because.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Java `closed(IOException why)`: remembers the reason and fails every waiting request with it.
    pub fn closed(&self, why: McpError) {
        *self.closed_because.lock().unwrap_or_else(|e| e.into_inner()) = Some(why.message().to_string());
        let pending: Vec<Arc<Pending>> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        for p in pending {
            p.complete(Err(why.clone()));
        }
    }

    pub fn mark_closed(&self, why: impl Into<String>) {
        self.closed(McpError::Io(why.into()));
    }
}

/// Port of `web/mcp/McpTransport.java`. Subclasses implement [`McpTransport::send`] and [`McpTransport::close`];
/// responses (however they arrive) go through [`McpTransport::dispatch`], which completes the waiting request,
/// answers the server's own requests and hands notifications to the listener.
pub trait McpTransport: Send + Sync {
    fn core(&self) -> &TransportCore;

    /// Writes one message. `id` is the request id, or -1 for notifications and responses.
    fn send(&self, message: &Value, id: i64) -> Result<(), McpError>;

    /// Stops the transport and marks it closed with Java's "closed" reason.
    fn close(&self);

    /// Streamable HTTP remembers the protocol version the server chose at initialization; others ignore this.
    fn set_protocol_version(&self, _version: &str) {}

    /// Sends a request and waits for its result.
    fn request(
        &self,
        method: &str,
        params: Option<Value>,
        timeout: Duration,
    ) -> Result<IndexMap<String, Value>, McpError> {
        if let Some(why) = self.core().closed_reason() {
            return Err(McpError::Io(format!("connection closed: {why}")));
        }
        let id = self.core().next_id();
        let pending = Arc::new(Pending::new());
        self.core()
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, pending.clone());
        let result = self.request_inner(method, params, timeout, id, &pending);
        self.core().pending.lock().unwrap_or_else(|e| e.into_inner()).remove(&id);
        result
    }

    fn request_inner(
        &self,
        method: &str,
        params: Option<Value>,
        timeout: Duration,
        id: i64,
        pending: &Pending,
    ) -> Result<IndexMap<String, Value>, McpError> {
        let mut msg = IndexMap::new();
        msg.insert("jsonrpc".to_string(), Value::Str("2.0".into()));
        msg.insert("id".to_string(), Value::Long(id));
        msg.insert("method".to_string(), Value::Str(method.to_string()));
        if let Some(params) = params {
            msg.insert("params".to_string(), params);
        }
        self.send(&Value::Object(msg), id)?;
        let deadline = Instant::now() + timeout;
        let mut guard = pending.result.lock().unwrap_or_else(|e| e.into_inner());
        let resp = loop {
            if let Some(r) = guard.clone() {
                break r?;
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(McpError::Io(format!(
                    "{method}: no answer within {} s",
                    timeout.as_secs()
                )));
            }
            let (g, _) = pending
                .ready
                .wait_timeout(guard, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            guard = g;
        };
        let Value::Object(m) = resp else {
            return Ok(IndexMap::new());
        };
        if let Some(Value::Object(err)) = m.get("error") {
            let code = match err.get("code") {
                Some(v) => v.as_i64().unwrap_or(0),
                None => 0,
            };
            let message = match err.get("message") {
                Some(Value::Str(s)) => s.clone(),
                _ => "error".to_string(),
            };
            return Err(McpError::Rpc { code, message });
        }
        let result = match m.get("result") {
            Some(Value::Object(r)) => r.clone(),
            _ => IndexMap::new(),
        };
        Ok(result)
    }

    fn notify(&self, method: &str, params: Option<Value>) -> Result<(), McpError> {
        let mut msg = IndexMap::new();
        msg.insert("jsonrpc".to_string(), Value::Str("2.0".into()));
        msg.insert("method".to_string(), Value::Str(method.to_string()));
        if let Some(params) = params {
            msg.insert("params".to_string(), params);
        }
        self.send(&Value::Object(msg), -1)
    }

    fn on_notification(&self, listener: NotificationListener) {
        self.core().set_notification_listener(listener);
    }

    /// Routes a message received from the server (a batch is dispatched element by element).
    fn dispatch(&self, msg: Value) {
        if let Value::Array(batch) = msg {
            for item in batch {
                self.dispatch(item);
            }
            return;
        }
        let Value::Object(m) = msg else {
            return;
        };
        let id = m.get("id").filter(|v| !v.is_null()).cloned();
        let method = match m.get("method") {
            Some(Value::Str(s)) => Some(s.clone()),
            _ => None,
        };
        match (method, id) {
            (None, Some(Value::Long(n))) => self.complete_number_id(n, &m),
            (None, Some(Value::Double(d))) => self.complete_number_id(d as i64, &m),
            (None, Some(Value::Float(f))) => self.complete_number_id(f as i64, &m),
            (Some(method), Some(id)) => {
                // A request from the server.
                let mut reply = IndexMap::new();
                reply.insert("jsonrpc".to_string(), Value::Str("2.0".into()));
                reply.insert("id".to_string(), id);
                match method.as_str() {
                    "ping" => {
                        reply.insert("result".to_string(), Value::Object(IndexMap::new()));
                    }
                    "roots/list" => {
                        reply.insert("result".to_string(), Value::Object(IndexMap::from([(
                            "roots".to_string(),
                            Value::Array(Vec::new()),
                        )])));
                    }
                    _ => {
                        reply.insert(
                            "error".to_string(),
                            Value::obj([
                                ("code", Value::Long(-32601)),
                                (
                                    "message",
                                    Value::Str(format!("method not supported by jllm-web: {method}")),
                                ),
                            ]),
                        );
                    }
                }
                let _ = self.send(&Value::Object(reply), -1);
            }
            (Some(method), None) => {
                let listener = self
                    .core()
                    .notifications
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                if let Some(l) = listener {
                    l(method);
                }
            }
            _ => {}
        }
    }

    fn complete_number_id(&self, id: i64, msg: &IndexMap<String, Value>) {
        let pending = self
            .core()
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
            .cloned();
        if let Some(p) = pending {
            p.complete(Ok(Value::Object(msg.clone())));
        }
    }

    fn is_closed(&self) -> bool {
        self.core().is_closed()
    }

    fn closed_reason(&self) -> Option<String> {
        self.core().closed_reason()
    }
}

/// `BufferedReader.readLine()` in Java: lines end at `\n`, `\r` or `\r\n`; malformed UTF-8 becomes U+FFFD.
/// Used by stdio and both SSE readers so a server that writes bare `\r` lines behaves the same.
pub struct JavaLines<R: Read> {
    reader: R,
    pending: Vec<u8>,
    skip_lf: bool,
    eof: bool,
}

impl<R: Read> JavaLines<R> {
    pub fn new(reader: R) -> JavaLines<R> {
        JavaLines { reader, pending: Vec::new(), skip_lf: false, eof: false }
    }

    fn fill(&mut self) -> io::Result<()> {
        let mut chunk = [0u8; 4096];
        match self.reader.read(&mut chunk) {
            Ok(0) => {
                self.eof = true;
                Ok(())
            }
            Ok(n) => {
                self.pending.extend_from_slice(&chunk[..n]);
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    pub fn next_line(&mut self) -> io::Result<Option<String>> {
        loop {
            if self.skip_lf {
                if self.pending.is_empty() && !self.eof {
                    self.fill()?;
                }
                if self.pending.first() == Some(&b'\n') {
                    self.pending.drain(..1);
                }
                self.skip_lf = false;
            }
            if let Some(pos) = self.pending.iter().position(|&b| b == b'\n' || b == b'\r') {
                let line = String::from_utf8_lossy(&self.pending[..pos]).into_owned();
                let term = self.pending[pos];
                self.pending.drain(..=pos);
                if term == b'\r' {
                    if self.pending.first() == Some(&b'\n') {
                        self.pending.drain(..1);
                    } else {
                        self.skip_lf = true;
                    }
                }
                return Ok(Some(line));
            }
            if self.eof {
                if self.pending.is_empty() {
                    return Ok(None);
                }
                let line = String::from_utf8_lossy(&self.pending).into_owned();
                self.pending.clear();
                return Ok(Some(line));
            }
            self.fill()?;
        }
    }

    /// Iterates lines, ignoring read errors the way Java's `(line = r.readLine()) != null` loop ends on EOF;
    /// callers that need the error use [`JavaLines::next_line`].
    pub fn try_iter(mut self) -> impl Iterator<Item = String> {
        std::iter::from_fn(move || match self.next_line() {
            Ok(Some(line)) => Some(line),
            _ => None,
        })
    }
}

/// Extracts the nested object `key`.
pub fn json_map<'a>(v: &'a Value, key: &str) -> Option<&'a IndexMap<String, Value>> {
    v.get(key).and_then(Value::as_object)
}

/// Extracts the nested array `key`.
pub fn json_list<'a>(v: &'a Value, key: &str) -> Option<&'a Vec<Value>> {
    v.get(key).and_then(Value::as_array)
}

/// Parses JSON text with Java's `Json.parse`, mapping a parse error to `McpError::Io` (the manager reports its
/// message as the connection error, as Java catches the runtime exception in `connect`).
pub fn parse_json(text: &str) -> Result<Value, McpError> {
    json::parse(text).map_err(|e| McpError::Io(e.to_string()))
}

/// Keeps the last three non-noise stderr lines of a stdio server, as Java's `lastErrors` deque.
pub struct TailLines(pub VecDeque<String>);

impl Default for TailLines {
    fn default() -> Self {
        TailLines::new()
    }
}

impl TailLines {
    pub fn new() -> TailLines {
        TailLines(VecDeque::new())
    }

    pub fn push(&mut self, line: &str) {
        let trimmed = crate::console::chat_support::strip_java(line);
        if trimmed.is_empty() || line.starts_with("npm notice") || line.starts_with("npm warn") {
            return;
        }
        self.0.push_back(trimmed.to_string());
        while self.0.len() > 3 {
            self.0.pop_front();
        }
    }

    pub fn joined(&self) -> String {
        self.0.iter().cloned().collect::<Vec<_>>().join(" | ")
    }
}
