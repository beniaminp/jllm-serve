//! Small shared helpers of the console media controllers: the SSE framing of `ChatSupport.Sse` (the header set
//! `text/event-stream;charset=UTF-8`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`, started lazily on the
//! first event), the base URL from the `Host` header, and Java's rounding.
#![forbid(unsafe_code)]

use crate::request::Request;
use crate::response::Response;
use jllm_base::{json, Value};
use std::io;

/// Tracks the lazily started stream; `failed` stops generation at its next check, as `ChatSupport.Sse`.
#[derive(Default)]
pub struct SseState {
    pub started: bool,
    pub failed: bool,
}

impl SseState {
    pub fn new() -> SseState {
        SseState::default()
    }

    /// Makes sure the stream headers are out (first event).
    pub fn start(&mut self, res: &mut Response) -> io::Result<()> {
        if self.started {
            return Ok(());
        }
        res.header("X-Accel-Buffering", "no");
        res.start_stream(200, "text/event-stream;charset=UTF-8")?;
        self.started = true;
        Ok(())
    }

    pub fn raw(&mut self, res: &mut Response, text: &str) -> io::Result<()> {
        self.start(res)?;
        match res.write(text) {
            Ok(()) => Ok(()),
            Err(e) => {
                self.failed = true;
                Err(e)
            }
        }
    }

    pub fn event(&mut self, res: &mut Response, event: &Value) -> io::Result<()> {
        self.raw(res, &format!("data: {}\n\n", json::write(event)))
    }
}

/// The console media error object: `{"type":"error","error":{"message":..,"type":..}}`.
pub fn error_event(message: &str, kind: &str) -> Value {
    Value::obj([
        ("type", Value::Str("error".into())),
        (
            "error",
            Value::obj([
                ("message", Value::Str(message.to_string())),
                ("type", Value::Str(kind.to_string())),
            ]),
        ),
    ])
}

/// `req.getScheme() + "://" + req.getHeader("Host")` (the server speaks plain HTTP).
pub fn base_url(req: &Request) -> String {
    format!("http://{}", req.header("host").unwrap_or("null"))
}

/// Java `Math.round(x)` for non-negative doubles (`floor(x + 0.5)`).
pub fn round_java(x: f64) -> f64 {
    (x + 0.5).floor()
}
