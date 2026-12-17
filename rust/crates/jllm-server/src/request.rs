//! The request side of `server/HttpServer.java`: the request type handlers see and the parser behind it.
//!
//! Like Java (which reads bytes as `char`s), header names, header values, the method and the target are
//! ISO-8859-1 strings: every byte becomes the `char` of the same value. Bytes above 0x7f therefore come out as
//! two UTF-8 bytes if a handler writes the string back, exactly as in Java.

use crate::options::Options;
use crate::sync::lock;
use jllm_base::javafmt::trim;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Longest request line / header line / sum of all header lines (`MAX_HEADER`).
pub(crate) const MAX_HEADER: usize = 64 * 1024;

/// The cancellation flag of a request: true once the client has closed the connection (also when it only shut
/// down its sending side) or a write to it failed. It replaces Java's `Request.clientGone()` /
/// `BooleanSupplier`; the engine polls it between prefill chunks and before every token.
#[derive(Clone, Debug, Default)]
pub struct CancelFlag(Arc<AtomicBool>);

impl CancelFlag {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether the client is gone.
    pub fn is_set(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }

    pub(crate) fn set(&self) {
        self.0.store(true, Ordering::Release);
    }

    /// For tests and for non-HTTP callers of the engine: a flag that is set by hand.
    pub fn cancel(&self) {
        self.set();
    }
}

/// Request headers in arrival order, names lower-cased. A repeated name keeps its first position and takes the
/// last value (`LinkedHashMap.put`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Headers(Vec<(String, String)>);

impl Headers {
    /// The value of a header; `name` must be lower case.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.0.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }

    pub fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.0.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(crate) fn put(&mut self, name: String, value: String) {
        match self.0.iter_mut().find(|(k, _)| *k == name) {
            Some(e) => e.1 = value,
            None => self.0.push((name, value)),
        }
    }
}

/// One parsed HTTP request.
#[derive(Debug)]
pub struct Request {
    /// The method as sent (case is kept).
    pub method: String,
    /// The request target as sent, query included (Java's `Request.path`).
    pub target: String,
    /// The target up to the first `?`.
    pub path: String,
    /// What follows the first `?`, if there is one.
    pub query: Option<String>,
    pub headers: Headers,
    pub body: Vec<u8>,
    /// True for an HTTP/1.0 (or version-less) request: no keep-alive, no chunked responses.
    pub http10: bool,
    /// True once the client has closed the connection since the request was read.
    pub cancel: CancelFlag,
}

impl Request {
    /// `bodyText()`: the body as UTF-8 (malformed bytes become U+FFFD).
    pub fn body_text(&self) -> String {
        jllm_tokenizer::javatext::decode_utf8(&self.body)
    }

    /// `clientGone()`.
    pub fn client_gone(&self) -> bool {
        self.cancel.is_set()
    }

    /// A header by lower-case name.
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name)
    }
}

/// A malformed request: answered with the status and the connection is closed.
pub(crate) enum ReadError {
    Http(u16, String),
    #[allow(dead_code)] // kept for debugging: the connection is dropped silently either way
    Io(io::Error),
}

impl From<io::Error> for ReadError {
    fn from(e: io::Error) -> Self {
        ReadError::Io(e)
    }
}

fn eof() -> ReadError {
    ReadError::Io(io::Error::from(io::ErrorKind::UnexpectedEof))
}

fn http(status: u16, msg: impl Into<String>) -> ReadError {
    ReadError::Http(status, msg.into())
}

/// The buffered input of a connection (`BufferedInputStream`).
pub(crate) struct Input {
    stream: TcpStream,
    buf: Box<[u8]>,
    pos: usize,
    end: usize,
}

impl Input {
    pub(crate) fn new(stream: TcpStream) -> Self {
        Input { stream, buf: vec![0; 8192].into_boxed_slice(), pos: 0, end: 0 }
    }

    /// Bytes already read from the socket but not consumed (a pipelined request).
    pub(crate) fn buffered(&self) -> usize {
        self.end - self.pos
    }

    fn fill(&mut self) -> io::Result<usize> {
        loop {
            match self.stream.read(&mut self.buf) {
                Ok(n) => {
                    self.pos = 0;
                    self.end = n;
                    return Ok(n);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
    }

    fn read_byte(&mut self) -> io::Result<Option<u8>> {
        if self.pos == self.end && self.fill()? == 0 {
            return Ok(None);
        }
        let b = self.buf[self.pos];
        self.pos += 1;
        Ok(Some(b))
    }

    /// Reads up to `dst.len()` bytes; 0 = end of stream.
    fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
        if self.pos == self.end && self.fill()? == 0 {
            return Ok(0);
        }
        let n = dst.len().min(self.end - self.pos);
        dst[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

/// Overall deadline for receiving one request, started at its first byte: `read_timeout_ms` bounds each
/// individual read, this bounds the whole request (headers and body), so a client trickling one byte per read
/// timeout cannot hold a connection open indefinitely. 408 when exceeded.
struct RequestClock {
    timeout_ms: u32,
    deadline: Option<Instant>,
}

impl RequestClock {
    fn tick(&mut self) -> Result<(), ReadError> {
        if self.timeout_ms == 0 {
            return Ok(());
        }
        let now = Instant::now();
        match self.deadline {
            None => self.deadline = Some(now + Duration::from_millis(self.timeout_ms as u64)),
            Some(d) if now > d => {
                return Err(http(408, format!("request not received within {} ms", self.timeout_ms)));
            }
            Some(_) => {}
        }
        Ok(())
    }
}

/// Returns `None` at EOF before any request bytes.
pub(crate) fn read_request(
    input: &mut Input,
    out: &Mutex<std::io::BufWriter<TcpStream>>,
    opts: &Options,
) -> Result<Option<Request>, ReadError> {
    let mut clock = RequestClock { timeout_ms: opts.read_timeout_ms, deadline: None };
    let mut request_line = match read_line(input, &mut clock)? {
        Some(l) => l,
        None => return Ok(None),
    };
    while request_line.is_empty() {
        // tolerate stray CRLFs between keep-alive requests
        request_line = match read_line(input, &mut clock)? {
            Some(l) => l,
            None => return Ok(None),
        };
    }
    let parts = java_split_space(&request_line);
    if parts.len() < 2 || parts.len() > 3 || parts[0].is_empty() || parts[1].is_empty() {
        return Err(http(400, "malformed request line"));
    }
    let http10 = parts.len() < 3 || parts[2] != "HTTP/1.1";
    if parts.len() == 3 && !parts[2].starts_with("HTTP/1.") {
        return Err(http(400, "unsupported HTTP version"));
    }
    let mut headers = Headers::default();
    let mut total = 0usize;
    loop {
        let line = match read_line(input, &mut clock)? {
            None => return Err(eof()),
            Some(l) if l.is_empty() => break,
            Some(l) => l,
        };
        total += line.chars().count();
        if total > MAX_HEADER {
            return Err(http(431, "request headers too large"));
        }
        if let Some(c) = line.find(':').filter(|&c| c > 0) {
            let name = trim(&line[..c]).to_lowercase();
            if (name == "content-length" || name == "transfer-encoding") && headers.contains(&name) {
                return Err(http(400, format!("duplicate {name} header"))); // ambiguous framing: refuse it
            }
            headers.put(name, trim(&line[c + 1..]).to_string());
        }
    }
    let cl = headers.get("content-length").map(str::to_string);
    let te = headers.get("transfer-encoding").map(str::to_string);
    if cl.is_some() && te.is_some() {
        // ambiguous framing (request smuggling vector): refuse it
        return Err(http(400, "both Content-Length and Transfer-Encoding present"));
    }
    let chunked = te.is_some();
    if te.as_ref().is_some_and(|te| !te.eq_ignore_ascii_case("chunked")) {
        return Err(http(400, "unsupported Transfer-Encoding"));
    }
    let mut len = 0i64;
    if let Some(cl) = &cl {
        len = match jllm_base::javafmt::parse_long(trim(cl)) {
            Some(n) if n >= 0 => n,
            _ => return Err(http(400, "malformed Content-Length")),
        };
        if len as u64 > opts.max_body_bytes {
            return Err(http(413, format!("request body larger than {} bytes", opts.max_body_bytes)));
        }
    }
    if (cl.is_some() || chunked)
        && headers.get("expect").is_some_and(|e| e.eq_ignore_ascii_case("100-continue"))
    {
        // the client holds the body back until told to go ahead (curl does this for bodies > 1 KB)
        let mut o = lock(out);
        o.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        o.flush()?;
    }
    let body = if cl.is_some() {
        read_fully(input, len as usize, &mut clock)?
    } else if chunked {
        read_chunked(input, &mut clock, opts)?
    } else {
        Vec::new()
    };
    let target = parts[1].to_string();
    let (path, query) = match target.find('?') {
        Some(q) => (target[..q].to_string(), Some(target[q + 1..].to_string())),
        None => (target.clone(), None),
    };
    Ok(Some(Request {
        method: parts[0].to_string(),
        target,
        path,
        query,
        headers,
        body,
        http10,
        cancel: CancelFlag::new(),
    }))
}

fn read_chunked(input: &mut Input, clock: &mut RequestClock, opts: &Options) -> Result<Vec<u8>, ReadError> {
    let mut body: Vec<u8> = Vec::new();
    loop {
        let size_line = read_line(input, clock)?.ok_or_else(eof)?;
        let size_text = match size_line.find(';') {
            Some(semi) => &size_line[..semi],
            None => &size_line,
        };
        let size = match i64::from_str_radix(trim(size_text), 16) {
            Ok(s) if s >= 0 => s,
            _ => return Err(http(400, "malformed chunk size")),
        };
        if size == 0 {
            // trailers ignored
            while let Some(l) = read_line(input, clock)? {
                if l.is_empty() {
                    break;
                }
            }
            return Ok(body);
        }
        // subtract, never add: the size can be near Long.MAX_VALUE
        if size as u64 > opts.max_body_bytes - body.len() as u64 {
            return Err(http(413, format!("request body larger than {} bytes", opts.max_body_bytes)));
        }
        body.extend(read_fully(input, size as usize, clock)?);
        if read_line(input, clock)?.as_deref() != Some("") {
            return Err(http(400, "malformed chunk")); // CRLF after chunk
        }
    }
}

/// Reads exactly `n` body bytes (EOF before that is an error), checking the deadline after every read. The
/// buffer grows with what arrives, so a lying Content-Length costs no memory.
fn read_fully(input: &mut Input, n: usize, clock: &mut RequestClock) -> Result<Vec<u8>, ReadError> {
    let mut body = Vec::with_capacity(n.min(1 << 20));
    let mut tmp = [0u8; 8192];
    while body.len() < n {
        let want = 8192.min(n - body.len());
        let r = input.read(&mut tmp[..want])?;
        if r == 0 {
            return Err(eof());
        }
        body.extend_from_slice(&tmp[..r]);
        clock.tick()?;
    }
    Ok(body)
}

/// One line without its CR LF (a lone LF also ends it; a CR is dropped only in front of the LF), one `char` per
/// byte. `None` at EOF with nothing read; an unterminated last line is returned as it is.
fn read_line(input: &mut Input, clock: &mut RequestClock) -> Result<Option<String>, ReadError> {
    let mut line = String::new();
    let mut n = 0usize;
    while let Some(c) = input.read_byte()? {
        clock.tick()?;
        if c == b'\n' {
            if line.ends_with('\r') {
                line.pop();
            }
            return Ok(Some(line));
        }
        line.push(c as char);
        n += 1;
        if n > MAX_HEADER {
            return Err(http(431, format!("request line or header longer than {MAX_HEADER} bytes")));
        }
    }
    Ok(if line.is_empty() { None } else { Some(line) })
}

/// `String.split(" ")`: trailing empty strings are dropped (`"a  "` gives `["a"]`, `"   "` gives `[]`).
pub(crate) fn java_split_space(s: &str) -> Vec<&str> {
    let mut parts: Vec<&str> = s.split(' ').collect();
    while parts.last().is_some_and(|p| p.is_empty()) {
        parts.pop();
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_matches_java() {
        assert_eq!(java_split_space("GET / HTTP/1.1"), ["GET", "/", "HTTP/1.1"]);
        assert_eq!(java_split_space("GET / "), ["GET", "/"]);
        assert_eq!(java_split_space("   "), Vec::<&str>::new());
        assert_eq!(java_split_space(" a"), ["", "a"]);
        assert_eq!(java_split_space("GET  / x"), ["GET", "", "/", "x"]);
    }

    #[test]
    fn headers_put_keeps_first_position() {
        let mut h = Headers::default();
        h.put("a".into(), "1".into());
        h.put("b".into(), "2".into());
        h.put("a".into(), "3".into());
        assert_eq!(h.iter().collect::<Vec<_>>(), [("a", "3"), ("b", "2")]);
    }
}
