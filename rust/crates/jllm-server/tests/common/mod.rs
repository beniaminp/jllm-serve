//! Shared helpers of the integration tests: the stub handler (mirrors the Java one used to record the
//! transcripts), raw-socket clients and a server fixture.
#![allow(dead_code)]

use jllm_server::{Handler, HandlerError, HttpServer, Options, Request, Response};
use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

pub fn err_body(m: &str) -> String {
    format!("{{\"error\":{{\"message\":\"{m}\",\"type\":\"invalid_request_error\"}}}}")
}

/// The stub of the differential test: the routes and bytes are those of `Diff.handle` in the Java harness.
pub fn stub(req: &Request, res: &mut Response) -> Result<(), HandlerError> {
    let path = req.path.as_str();
    if req.method == "OPTIONS" {
        if res.cors() {
            res.header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                .header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Priority")
                .header("Access-Control-Max-Age", "86400");
        }
        res.send(204, "text/plain", b"")?;
        return Ok(());
    }
    match path {
        "/" | "/index.html" => res.send_str(200, "text/html; charset=utf-8", jllm_server::web_ui::HTML)?,
        "/health" => res.send_str(200, "application/json", "{\"status\":\"ok\"}")?,
        "/echo" => {
            let mut sb = format!("{} {}\nhttp10={}\n", req.method, req.target, req.http10);
            for (k, v) in req.headers.iter() {
                sb.push_str(&format!("{k}: {v}\n"));
            }
            sb.push_str("--\n");
            sb.push_str(&req.body_text());
            res.send_str(200, "text/plain; charset=utf-8", &sb)?;
        }
        "/v1/chat/completions" => {
            if req.method != "POST" {
                res.send_str(405, "application/json", &err_body("use POST"))?;
            } else {
                res.send_str(200, "application/json", &format!("{{\"bytes\":{}}}", req.body.len()))?;
            }
        }
        "/stream" | "/stream-fail" | "/stream-end-fail" => {
            res.start_stream(200, "text/event-stream; charset=utf-8")?;
            res.write("data: {\"n\":1}\n\n")?;
            res.write("data: h\u{e9}llo \u{2713}\n\n")?;
            res.write("")?;
            if path == "/stream-fail" {
                return Err("boom".into());
            }
            if path == "/stream-end-fail" {
                res.write("data: [DONE]\n\n")?;
                res.end()?;
                return Err("boom".into());
            }
            res.write("data: [DONE]\n\n")?;
        }
        "/throw" => panic!("x"),
        "/ioe" => return Err(std::io::Error::other("x").into()),
        "/headers" => {
            res.header("X-One", "1").header("X-Two", "caf\u{e9} \u{4e2d}");
            res.send_str(200, "text/plain", "ok")?;
        }
        "/nothing" => {}
        _ => res.send_str(404, "application/json", &err_body(&format!("not found: {path}")))?,
    }
    Ok(())
}

pub fn options(cors: Option<&str>) -> Options {
    Options::new(400, 1000, 16, 1024, cors).unwrap()
}

/// A running server on a free port.
pub struct Fixture {
    pub server: HttpServer,
}

impl Fixture {
    pub fn start(options: Options, handler: impl Handler) -> Fixture {
        let server = HttpServer::bind("127.0.0.1", 0, options, handler).unwrap();
        let s = server.clone();
        thread::spawn(move || s.serve());
        Fixture { server }
    }

    pub fn connect(&self) -> TcpStream {
        let s = TcpStream::connect(("127.0.0.1", self.server.port())).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        s
    }

    /// Writes `raw`, half-closes and reads to EOF.
    pub fn exchange(&self, raw: &[u8]) -> Vec<u8> {
        let mut s = self.connect();
        let _ = s.write_all(raw);
        let _ = s.shutdown(Shutdown::Write);
        read_to_end(&mut s)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.server.close();
    }
}

pub fn read_to_end(s: &mut TcpStream) -> Vec<u8> {
    let mut v = Vec::new();
    let mut buf = [0u8; 8192];
    loop {
        match s.read(&mut buf) {
            Ok(0) | Err(_) => return v,
            Ok(n) => v.extend_from_slice(&buf[..n]),
        }
    }
}

/// Reads until the header block is complete; returns it with whatever followed in the same reads.
pub fn read_headers(s: &mut TcpStream) -> Vec<u8> {
    let mut v = Vec::new();
    let mut buf = [0u8; 4096];
    while !v.windows(4).any(|w| w == b"\r\n\r\n") {
        match s.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => v.extend_from_slice(&buf[..n]),
        }
    }
    v
}

/// One response with a Content-Length body, read off a keep-alive connection: (status, headers text, body).
pub fn read_response(s: &mut TcpStream) -> (u16, String, Vec<u8>) {
    let mut v = Vec::new();
    let mut buf = [0u8; 4096];
    let end = loop {
        if let Some(p) = v.windows(4).position(|w| w == b"\r\n\r\n") {
            break p + 4;
        }
        let n = s.read(&mut buf).expect("read");
        assert!(n > 0, "eof before the end of the headers: {:?}", String::from_utf8_lossy(&v));
        v.extend_from_slice(&buf[..n]);
    };
    let head = String::from_utf8_lossy(&v[..end]).into_owned();
    let status: u16 = head[9..12].parse().unwrap();
    let len = head
        .lines()
        .find_map(|l| l.strip_prefix("Content-Length: "))
        .map(|l| l.trim().parse::<usize>().unwrap())
        .unwrap_or(0);
    while v.len() < end + len {
        let n = s.read(&mut buf).expect("read");
        assert!(n > 0, "eof in body");
        v.extend_from_slice(&buf[..n]);
    }
    (status, head, v[end..end + len].to_vec())
}

pub fn wait_until(what: &str, ms: u64, mut f: impl FnMut() -> bool) {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed() < Duration::from_millis(ms), "timed out waiting for {what}");
        thread::sleep(Duration::from_millis(5));
    }
}

pub fn arc<T>(t: T) -> Arc<T> {
    Arc::new(t)
}
