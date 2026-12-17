//! Port of `web/logs/LogBuffer.java`: the last N log lines for the console's Logs tab, with a pending progress
//! line (the engine rewrites progress on stderr with `\r`).
//!
//! Java tees `System.out` and `System.err`; Rust has no safe way to replace the process's standard streams, so the
//! console's own log calls (`err`, `out`) write to the buffer and to stderr/stdout. Engine crates that use `eprintln!`
//! directly are not captured; see `rust/docs/32-console.md`.
#![forbid(unsafe_code)]

use jllm_tokenizer::javatext::decode_utf8;
use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// One buffered line (JSON field order: seq, time, stream, text).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Line {
    pub seq: i64,
    pub time: i64,
    pub stream: String,
    pub text: String,
}

struct State {
    lines: VecDeque<Line>,
    capacity: usize,
    seq: i64,
    pending: String,
    line: Vec<u8>,
}

/// The process-wide log buffer (`LogBuffer.get()`).
pub struct LogBuffer {
    state: Mutex<State>,
}

fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

impl LogBuffer {
    fn new() -> LogBuffer {
        LogBuffer {
            state: Mutex::new(State {
                lines: VecDeque::new(),
                capacity: 2000,
                seq: 0,
                pending: String::new(),
                line: Vec::new(),
            }),
        }
    }

    /// `LogBuffer.get()`.
    pub fn global() -> &'static LogBuffer {
        static INSTANCE: OnceLock<LogBuffer> = OnceLock::new();
        INSTANCE.get_or_init(LogBuffer::new)
    }

    /// `LogBuffer.install()`: Java wraps `System.out` / `System.err`. Here it only returns the global buffer;
    /// console code that wants its lines captured writes them through [`err`] / [`out`].
    pub fn install() -> &'static LogBuffer {
        LogBuffer::global()
    }

    pub fn set_capacity(&self, capacity: i32) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.capacity = capacity.max(100) as usize;
        self.trim(&mut st);
    }

    fn trim(&self, st: &mut State) {
        while st.lines.len() > st.capacity {
            st.lines.pop_front();
        }
    }

    /// The lines with a sequence number greater than `after`, oldest first.
    pub fn after(&self, after: i64) -> Vec<Line> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.lines.iter().filter(|l| l.seq > after).cloned().collect()
    }

    /// The line currently being rewritten (a progress bar), or empty.
    pub fn pending(&self) -> String {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).pending.clone()
    }

    pub fn last_seq(&self) -> i64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).seq
    }

    pub fn add(&self, stream: &str, text: &str) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.seq += 1;
        let seq = st.seq;
        st.lines.push_back(Line { seq, time: now_ms(), stream: stream.to_string(), text: text.to_string() });
        self.trim(&mut st);
    }

    pub fn set_pending(&self, text: &str) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).pending = text.to_string();
    }

    /// The `LineSplitter`: splits a copy into lines on `\n` / `\r`, passes the bytes to the pending line and
    /// flushes a runaway line over 64 KiB.
    pub fn write_bytes(&self, stream: &str, bytes: &[u8]) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for &b in bytes {
            if b == b'\n' {
                let text = decode_utf8(&st.line);
                st.line.clear();
                st.seq += 1;
                let seq = st.seq;
                st.lines.push_back(Line { seq, time: now_ms(), stream: stream.to_string(), text });
                self.trim(&mut st);
                st.pending.clear();
            } else if b == b'\r' {
                st.line.clear();
            } else {
                st.line.push(b);
                if st.line.len() > 64 * 1024 {
                    let text = decode_utf8(&st.line);
                    st.line.clear();
                    st.seq += 1;
                    let seq = st.seq;
                    st.lines.push_back(Line { seq, time: now_ms(), stream: stream.to_string(), text });
                    self.trim(&mut st);
                }
            }
        }
        if !st.line.is_empty() {
            st.pending = decode_utf8(&st.line);
        }
    }

    /// Writes one complete line (`stream` = `"out"` or `"err"`).
    pub fn write_line(&self, stream: &str, text: &str) {
        let mut bytes = text.as_bytes().to_vec();
        bytes.push(b'\n');
        self.write_bytes(stream, &bytes);
    }
}

/// A `System.err.println` that also reaches the console's Logs tab.
pub fn err(text: impl AsRef<str>) {
    let s = text.as_ref();
    eprintln!("{s}");
    LogBuffer::global().write_line("err", s);
}

/// A `System.out.println` that also reaches the console's Logs tab.
pub fn out(text: impl AsRef<str>) {
    let s = text.as_ref();
    println!("{s}");
    LogBuffer::global().write_line("out", s);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_pending_and_capacity() {
        let b = LogBuffer::new();
        b.set_capacity(2);
        b.write_bytes("err", b"downloading 10%");
        assert_eq!(b.pending(), "downloading 10%");
        b.write_bytes("err", b"\r");
        assert_eq!(b.pending(), "downloading 10%");
        b.write_line("err", "downloading 50%");
        assert_eq!(b.pending(), "");
        let lines = b.after(0);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].text, "downloading 50%");
        assert_eq!(lines[0].stream, "err");
        assert_eq!(lines[0].seq, 1);
        b.write_bytes("err", b"50%\r100%\n");
        assert_eq!(b.pending(), "");
        let lines = b.after(1);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].text, "100%");
        b.write_line("out", "one");
        b.write_line("out", "two");
        let all = b.after(0);
        assert_eq!(all.len(), 4);
        assert_eq!(b.last_seq(), 4);
        assert_eq!(b.after(3)[0].text, "two");
    }

    #[test]
    fn line_splitter_handles_long_lines_and_utf8() {
        let b = LogBuffer::new();
        b.write_line("err", "héllo ✓");
        assert_eq!(b.after(0)[0].text, "héllo ✓");
        let long = vec![b'x'; 64 * 1024 + 1];
        b.write_bytes("err", &long);
        b.write_bytes("err", b"\n");
        let lines = b.after(1);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].text.len(), 64 * 1024 + 1);
        assert_eq!(lines[1].text, "");
    }
}
