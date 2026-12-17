//! The response side of `server/HttpServer.java`: `Response` with `send`, and `start_stream` / `write` / `end` for
//! chunked streams (SSE), written by a thread of its own so that the producer never blocks on a slow client.

use crate::request::CancelFlag;
use crate::sync::{lock, ChunkQueue, Item, Offer};
use std::io::{self, BufWriter, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Chunks that may wait for the writer thread (`QUEUE_CHUNKS`).
const QUEUE_CHUNKS: usize = 256;

pub(crate) type Out = Arc<Mutex<BufWriter<TcpStream>>>;

/// Response writer; either call [`Response::send`] once, or [`Response::start_stream`] followed by
/// [`Response::write`] / [`Response::end`].
///
/// A stream is written by a writer thread of its own: `write` only queues the chunk, so the caller (the engine
/// thread, holding the engine lock) never blocks on a client that has stopped reading. When the queue stays full
/// for longer than `write_timeout_ms` the socket is closed, which unblocks the writer, and `write` fails so the
/// caller stops producing.
///
/// Calling `header`, `send` or `start_stream` after the response has started, or `write` without a stream, is a
/// programming error and panics (Java: `IllegalStateException`); the server logs it and drops the connection.
pub struct Response {
    out: Out,
    socket: TcpStream,
    write_timeout_ms: u32,
    keep_alive: bool,
    cors_origin: Option<String>,
    head: bool,
    chunked: bool,
    extra_headers: String,
    started: bool,
    streaming: bool,
    ended: bool,
    queue: Option<Arc<ChunkQueue>>,
    aborted: Arc<AtomicBool>,
    cancel: CancelFlag,
}

impl Response {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        out: Out,
        socket: TcpStream,
        write_timeout_ms: u32,
        keep_alive: bool,
        cors_origin: Option<String>,
        head: bool,
        chunked: bool,
        cancel: CancelFlag,
    ) -> Self {
        Response {
            out,
            socket,
            write_timeout_ms,
            keep_alive,
            cors_origin,
            head,
            chunked,
            extra_headers: String::new(),
            started: false,
            streaming: false,
            ended: false,
            queue: None,
            aborted: Arc::new(AtomicBool::new(false)),
            cancel,
        }
    }

    /// Adds a header to the response; must be called before `send` or `start_stream`.
    pub fn header(&mut self, name: &str, value: &str) -> &mut Self {
        assert!(!self.started, "response already started");
        self.extra_headers.push_str(name);
        self.extra_headers.push_str(": ");
        self.extra_headers.push_str(value);
        self.extra_headers.push_str("\r\n");
        self
    }

    /// Whether CORS headers are configured (and therefore an OPTIONS preflight deserves an answer).
    pub fn cors(&self) -> bool {
        self.cors_origin.is_some()
    }

    fn common_headers(&self, h: &mut String) {
        if let Some(origin) = &self.cors_origin {
            h.push_str("Access-Control-Allow-Origin: ");
            h.push_str(origin);
            h.push_str("\r\n");
            if origin != "*" {
                h.push_str("Vary: Origin\r\n");
            }
        }
        h.push_str(&self.extra_headers);
        h.push_str("Connection: ");
        h.push_str(if self.keep_alive { "keep-alive" } else { "close" });
        h.push_str("\r\n\r\n");
    }

    /// A complete response with a `Content-Length`. For a HEAD request only the headers are written.
    pub fn send(&mut self, status: u16, content_type: &str, body: &[u8]) -> io::Result<()> {
        assert!(!self.started, "response already started");
        self.started = true;
        self.ended = true;
        let mut h = String::new();
        h.push_str(&format!("HTTP/1.1 {status} {}\r\n", reason(status)));
        h.push_str(&format!("Content-Type: {content_type}\r\n"));
        h.push_str(&format!("Content-Length: {}\r\n", body.len()));
        self.common_headers(&mut h);
        let mut out = lock(&self.out);
        out.write_all(&latin1(&h))?;
        if !self.head {
            out.write_all(body)?;
        }
        out.flush()
    }

    /// `send` with a text body (UTF-8).
    pub fn send_str(&mut self, status: u16, content_type: &str, body: &str) -> io::Result<()> {
        self.send(status, content_type, body.as_bytes())
    }

    /// A response without a body or `Content-Type` / `Content-Length` (an HTTP 304 from Spring's static resource
    /// handler, docs/29 section 29.4).
    pub fn send_status(&mut self, status: u16) -> io::Result<()> {
        assert!(!self.started, "response already started");
        self.started = true;
        self.ended = true;
        let mut h = format!("HTTP/1.1 {status} {}\r\n", reason(status));
        self.common_headers(&mut h);
        let mut out = lock(&self.out);
        out.write_all(&latin1(&h))?;
        out.flush()
    }

    /// Sends the headers of a streamed response (chunked on HTTP/1.1, raw bytes until close on HTTP/1.0).
    pub fn start_stream(&mut self, status: u16, content_type: &str) -> io::Result<()> {
        assert!(!self.started, "response already started");
        self.started = true;
        self.streaming = true;
        let mut h = String::new();
        h.push_str(&format!("HTTP/1.1 {status} {}\r\n", reason(status)));
        h.push_str(&format!("Content-Type: {content_type}\r\n"));
        if self.chunked {
            h.push_str("Transfer-Encoding: chunked\r\n");
        }
        h.push_str("Cache-Control: no-cache\r\n");
        self.common_headers(&mut h);
        let queue = Arc::new(ChunkQueue::new(QUEUE_CHUNKS));
        self.queue = Some(queue.clone());
        let out = self.out.clone();
        std::thread::Builder::new()
            .name("http-writer".into())
            .spawn(move || drain(&queue, &out))
            .map_err(|e| io::Error::other(format!("cannot start the writer thread: {e}")))?;
        self.enqueue(Item::Bytes(latin1(&h)))
    }

    /// Queues one chunk of a stream (framed as an HTTP chunk when the connection is HTTP/1.1). Fails when the
    /// client has gone or stopped reading for `write_timeout_ms`; the caller should then stop producing.
    pub fn write(&mut self, chunk: &str) -> io::Result<()> {
        assert!(self.streaming, "not streaming");
        let b = chunk.as_bytes();
        if b.is_empty() || self.head {
            return Ok(());
        }
        let framed = if self.chunked {
            let mut f = format!("{:x}\r\n", b.len()).into_bytes();
            f.extend_from_slice(b);
            f.extend_from_slice(b"\r\n");
            f
        } else {
            b.to_vec()
        };
        self.enqueue(Item::Bytes(framed))
    }

    /// Finishes the response; for a stream, waits until everything queued has reached the socket.
    pub fn end(&mut self) -> io::Result<()> {
        if self.ended {
            return Ok(());
        }
        self.ended = true;
        if !self.streaming {
            return lock(&self.out).flush();
        }
        if self.chunked && !self.head {
            self.enqueue(Item::Bytes(b"0\r\n\r\n".to_vec()))?;
        }
        self.enqueue(Item::End)?;
        let queue = self.queue.clone().expect("stream has a queue");
        let timeout = (self.write_timeout_ms > 0).then(|| Duration::from_millis(self.write_timeout_ms as u64));
        if !queue.wait_done(timeout) {
            self.abort();
            return Err(io::Error::other(format!(
                "client stopped reading the stream for {} ms",
                self.write_timeout_ms
            )));
        }
        if let Some(f) = queue.failure() {
            return Err(io::Error::other(format!("client connection failed: {f}")));
        }
        Ok(())
    }

    fn enqueue(&mut self, item: Item) -> io::Result<()> {
        let queue = self.queue.clone().expect("stream has a queue");
        if let Some(f) = queue.failure() {
            self.cancel.set();
            return Err(io::Error::other(format!("client connection failed: {f}")));
        }
        if self.aborted.load(Ordering::Acquire) {
            return Err(io::Error::other("stream aborted"));
        }
        let timeout = (self.write_timeout_ms > 0).then(|| Duration::from_millis(self.write_timeout_ms as u64));
        match queue.offer(item, timeout) {
            Offer::Queued => Ok(()),
            Offer::Failed(f) => {
                self.cancel.set();
                Err(io::Error::other(format!("client connection failed: {f}")))
            }
            Offer::TimedOut => {
                self.abort();
                Err(io::Error::other(format!(
                    "client stopped reading the stream for {} ms",
                    self.write_timeout_ms
                )))
            }
        }
    }

    /// Drops the connection: shuts the socket down so that a writer blocked in `write` unblocks, and tells the
    /// cancellation flag.
    pub(crate) fn abort(&mut self) {
        self.aborted.store(true, Ordering::Release);
        self.cancel.set();
        let _ = self.socket.shutdown(Shutdown::Both);
    }

    /// A stream that died must not look complete: sends what is already queued, but not the chunked terminator,
    /// then drops the connection. (Java's `abort()` races with its writer thread; waiting for the queue makes the
    /// bytes the client sees deterministic, and a stalled client is still cut off after the write timeout.)
    pub(crate) fn cut_off(&mut self) {
        if self.streaming && self.enqueue(Item::End).is_ok() {
            let timeout = (self.write_timeout_ms > 0).then(|| Duration::from_millis(self.write_timeout_ms as u64));
            if let Some(q) = &self.queue {
                q.wait_done(timeout);
            }
        }
        self.abort();
    }

    pub(crate) fn started(&self) -> bool {
        self.started
    }

    pub(crate) fn ended(&self) -> bool {
        self.ended
    }

    /// The cancellation flag of the request this response answers.
    pub fn cancel_flag(&self) -> CancelFlag {
        self.cancel.clone()
    }

    /// A thread-safe writer for a started stream (the console's SSE keep-alive writes from its own thread while
    /// the engine generates). `None` before `start_stream`.
    pub fn stream_handle(&self) -> Option<StreamHandle> {
        if !self.streaming {
            return None;
        }
        let queue = self.queue.clone()?;
        let socket = self.socket.try_clone().ok()?;
        Some(StreamHandle {
            queue,
            socket,
            write_timeout_ms: self.write_timeout_ms,
            chunked: self.chunked,
            head: self.head,
            cancel: self.cancel.clone(),
            aborted: self.aborted.clone(),
        })
    }
}

/// A cloneable writer for a streamed [`Response`] (Java's synchronized `Sse.raw` usable from the keep-alive timer).
pub struct StreamHandle {
    queue: Arc<ChunkQueue>,
    socket: TcpStream,
    write_timeout_ms: u32,
    chunked: bool,
    head: bool,
    cancel: CancelFlag,
    aborted: Arc<AtomicBool>,
}

impl StreamHandle {
    /// Queues one UTF-8 chunk, framed as an HTTP chunk on HTTP/1.1 (same contract as [`Response::write`]).
    pub fn write(&self, chunk: &str) -> io::Result<()> {
        let b = chunk.as_bytes();
        if b.is_empty() || self.head {
            return Ok(());
        }
        let framed = if self.chunked {
            let mut f = format!("{:x}\r\n", b.len()).into_bytes();
            f.extend_from_slice(b);
            f.extend_from_slice(b"\r\n");
            f
        } else {
            b.to_vec()
        };
        if let Some(f) = self.queue.failure() {
            self.cancel.set();
            return Err(io::Error::other(format!("client connection failed: {f}")));
        }
        if self.aborted.load(Ordering::Acquire) {
            return Err(io::Error::other("stream aborted"));
        }
        let timeout = (self.write_timeout_ms > 0).then(|| Duration::from_millis(self.write_timeout_ms as u64));
        match self.queue.offer(Item::Bytes(framed), timeout) {
            Offer::Queued => Ok(()),
            Offer::Failed(f) => {
                self.cancel.set();
                Err(io::Error::other(format!("client connection failed: {f}")))
            }
            Offer::TimedOut => {
                self.aborted.store(true, Ordering::Release);
                self.cancel.set();
                let _ = self.socket.shutdown(Shutdown::Both);
                Err(io::Error::other(format!(
                    "client stopped reading the stream for {} ms",
                    self.write_timeout_ms
                )))
            }
        }
    }
}

/// The writer thread: copies queued chunks to the socket, flushing whenever the queue runs empty.
fn drain(queue: &ChunkQueue, out: &Mutex<BufWriter<TcpStream>>) {
    let result: io::Result<()> = (|| {
        loop {
            let (item, empty) = queue.take();
            let Item::Bytes(b) = item else { break };
            let mut o = lock(out);
            o.write_all(&b)?;
            if empty {
                o.flush()?;
            }
        }
        lock(out).flush()
    })();
    queue.finish(result.err().map(|e| e.to_string()));
}

/// `getBytes(ISO_8859_1)`: a char above U+00FF becomes `?`.
pub(crate) fn latin1(s: &str) -> Vec<u8> {
    s.chars().map(|c| if (c as u32) < 256 { c as u32 as u8 } else { b'?' }).collect()
}

/// The reason phrase of a status (`reason`), `Status` for anything the server does not know.
pub fn reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        204 => "No Content",
        304 => "Not Modified",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        409 => "Conflict",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "Status",
    }
}

/// The error body of every error the HTTP layer sends (`errorJson`): `{"error":{"message":...,"type":...}}`
/// with only `"`, `\` and control characters escaped (controls as `\u00xx`, lower case).
pub fn error_json(kind: &str, message: &str) -> String {
    let mut sb = String::from("{\"error\":{\"message\":\"");
    for c in message.chars() {
        match c {
            '"' | '\\' => {
                sb.push('\\');
                sb.push(c);
            }
            c if (c as u32) < 0x20 => sb.push_str(&format!("\\u{:04x}", c as u32)),
            c => sb.push(c),
        }
    }
    sb.push_str("\",\"type\":\"");
    sb.push_str(kind);
    sb.push_str("\"}}");
    sb
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_json_escapes_like_java() {
        assert_eq!(
            error_json("invalid_request_error", "a\"b\\c\n\u{7f}é"),
            "{\"error\":{\"message\":\"a\\\"b\\\\c\\u000a\u{7f}é\",\"type\":\"invalid_request_error\"}}"
        );
    }

    #[test]
    fn latin1_replaces_wide_chars() {
        assert_eq!(latin1("caf\u{e9} \u{4e2d}"), b"caf\xe9 ?");
    }
}
