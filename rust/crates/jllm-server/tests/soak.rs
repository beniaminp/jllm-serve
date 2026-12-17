//! Bounded-time HTTP server soak over the deterministic paged model of `tests/e9`: mixed scheduler, four slots, chat and
//! completion requests checked against their alone answers, streaming and non-streaming disconnects that cancel
//! generations, and a fixed prompt set so memory stays bounded for long runs.
//!
//! `cargo test -p jllm-server --test soak` runs for 2 seconds by default; `JLLM_SOAK_SECONDS` overrides it, and the
//! ignored variant defaults to 24 hours (`scripts/rust-soak.sh [seconds]`).
#![allow(clippy::needless_range_loop)]
mod e9;

use e9::*;
use jllm_base::Value;
use std::io::Write;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

fn soak_duration(default_secs: u64) -> Duration {
    let secs = std::env::var("JLLM_SOAK_SECONDS")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(default_secs as f64);
    Duration::from_secs_f64(secs)
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' | '\\' => {
                out.push('\\');
                out.push(c);
            }
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn chat(user: &str, max: u32) -> String {
    format!(
        "{{\"model\":\"test\",\"messages\":[{{\"role\":\"user\",\"content\":{}}}],\"temperature\":0,\"max_tokens\":{max}}}",
        json_string(user)
    )
}

fn completion(prompt: &str, max: u32) -> String {
    format!(
        "{{\"model\":\"test\",\"prompt\":{},\"temperature\":0,\"max_tokens\":{max}}}",
        json_string(prompt)
    )
}

struct Body {
    path: &'static str,
    body: String,
    max: u32,
}

fn bodies() -> Vec<Body> {
    vec![
        Body { path: "/v1/chat/completions", body: chat("What is the capital of France?", 6), max: 6 },
        Body { path: "/v1/chat/completions", body: chat("Write a haiku about autumn leaves.", 6), max: 6 },
        Body { path: "/v1/chat/completions", body: chat("Explain a hash map in one sentence.", 6), max: 6 },
        Body { path: "/v1/completions", body: completion("The quick brown fox jumps over the lazy dog", 6), max: 6 },
        Body { path: "/v1/completions", body: completion("Pack my box with five dozen liquor jugs", 6), max: 6 },
        Body { path: "/v1/completions", body: completion("How vexingly quick daft zebras jump", 6), max: 6 },
        Body {
            path: "/v1/completions",
            body: completion(&"long robot instructions and careful item details ".repeat(3), 3),
            max: 3,
        },
        Body {
            path: "/v1/chat/completions",
            body: format!(
                "{{\"model\":\"test\",\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":\"Name a planet.\"}}],\"temperature\":0,\"max_tokens\":4}}",
                json_string(&"Rule: answer briefly and never invent facts. ".repeat(8))
            ),
            max: 4,
        },
    ]
}

fn answer_text_of(path: &str, v: &Value) -> String {
    let choice = v.get("choices").and_then(Value::as_array).and_then(|a| a.first()).expect("choices[0]");
    if path == "/v1/chat/completions" {
        choice
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    } else {
        choice.get("text").and_then(Value::as_str).unwrap_or("").to_string()
    }
}

fn health(port: u16) -> Value {
    get(port, "/health").json()
}

fn health_i64(v: &Value, k: &str) -> i64 {
    v.get(k).and_then(Value::as_i64).unwrap_or(-1)
}

#[derive(Default)]
struct Stats {
    requests: usize,
    ok: usize,
    cancelled: usize,
    disconnected: usize,
    overloaded: usize,
    errors: Vec<String>,
}

fn run_soak(duration: Duration) {
    let Some(tok) = tokenizer() else { return };
    let mut setup = Setup::mixed(4);
    setup.delay_ms = 1;
    setup.max_running = 3;
    setup.preempt = true;
    setup.queue_timeout_ms = 1_000;
    setup.speculate = true;
    setup.blocks = 256;
    let f = ServerFixture::start(tok.clone(), setup);
    let port = f.port();
    let body_list = Arc::new(bodies());
    // Alone answers for the normal requests (also warm-up).
    let mut expected = Vec::new();
    for b in body_list.iter() {
        let r = post(port, b.path, &b.body);
        assert_eq!(r.status, 200, "baseline {}: {}", b.path, r.text());
        let v = r.json();
        assert_eq!(
            v.get("usage").and_then(|u| u.get("completion_tokens")).and_then(Value::as_i64),
            Some(b.max as i64),
            "baseline completion_tokens"
        );
        expected.push(answer_text_of(b.path, &v));
    }
    let expected = Arc::new(expected);
    let start = Instant::now();
    let deadline = start + duration;
    let mut handles = Vec::new();
    for wid in 0..4usize {
        let body_list = body_list.clone();
        let expected = expected.clone();
        handles.push(std::thread::spawn(move || {
            let mut st = Stats::default();
            let mut iter = (wid * 3) as u64;
            let mut loops = 0usize;
            loop {
                let scenario = (iter % 10) as usize;
                iter += 1;
                loops += 1;
                match scenario {
                    0..=7 => {
                        let idx = scenario % body_list.len();
                        let b = &body_list[idx];
                        let r = post(port, b.path, &b.body);
                        st.requests += 1;
                        if r.status == 200 {
                            let v = r.json();
                            let got = answer_text_of(b.path, &v);
                            let completion = v.get("usage").and_then(|u| u.get("completion_tokens")).and_then(Value::as_i64);
                            if got != expected[idx] || completion != Some(b.max as i64) {
                                st.errors.push(format!("body {idx}: text/completion mismatch ({completion:?})"));
                            } else {
                                st.ok += 1;
                            }
                        } else if r.status == 503 && r.json().get("error").and_then(|e| e.get("code")).and_then(Value::as_str) == Some("overloaded") {
                            st.overloaded += 1;
                        } else {
                            st.errors.push(format!("body {idx}: HTTP {}: {}", r.status, r.text()));
                        }
                    }
                    8 => {
                        // A streaming client that disconnects after the stream started.
                        let body = "{\"model\":\"test\",\"messages\":[{\"role\":\"user\",\"content\":\"long streaming request\"}],\"temperature\":0,\"max_tokens\":500,\"stream\":true}".to_string();
                        let raw = request_bytes("POST", "/v1/chat/completions", Some(&body), &[("Content-Type", "application/json")]);
                        match connect(port).and_then(|mut s| {
                            s.write_all(&raw)?;
                            s.flush()?;
                            read_headers(&mut s).map(|h| (s, h))
                        }) {
                            Ok((s, h)) => {
                                st.requests += 1;
                                if h.status == 200 {
                                    st.cancelled += 1;
                                } else if h.status == 503 {
                                    st.overloaded += 1;
                                } else {
                                    st.errors.push(format!("stream scenario HTTP {}", h.status));
                                }
                                disconnect(s);
                            }
                            Err(e) => st.errors.push(format!("stream scenario: {e}")),
                        }
                    }
                    _ => {
                        // A non-streaming client that vanishes during a long answer.
                        let body = chat("client that disappears during a long non-stream answer", 500);
                        let raw = request_bytes("POST", "/v1/chat/completions", Some(&body), &[("Content-Type", "application/json")]);
                        match connect(port) {
                            Ok(mut s) => {
                                if let Err(e) = s.write_all(&raw).and_then(|_| s.flush()) {
                                    st.errors.push(format!("disconnect scenario write: {e}"));
                                } else {
                                    st.requests += 1;
                                    st.disconnected += 1;
                                }
                                std::thread::sleep(Duration::from_millis(3));
                                disconnect(s);
                            }
                            Err(e) => st.errors.push(format!("disconnect scenario connect: {e}")),
                        }
                    }
                }
                if Instant::now() >= deadline && loops >= 4 {
                    break;
                }
            }
            st
        }));
    }
    let mut total = Stats::default();
    for h in handles {
        let s = h.join().unwrap();
        total.requests += s.requests;
        total.ok += s.ok;
        total.cancelled += s.cancelled;
        total.disconnected += s.disconnected;
        total.overloaded += s.overloaded;
        total.errors.extend(s.errors);
    }
    let elapsed = start.elapsed();
    // Wait for cancelled/disconnected handlers to unwind and release their slots.
    let t0 = Instant::now();
    loop {
        let h = health(port);
        if health_i64(&h, "busy_slots") == 0 && health_i64(&h, "queued") == 0 {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(5), "soak slots did not drain: {h}");
        std::thread::sleep(Duration::from_millis(10));
    }
    wait_until("soak KV blocks released", 5_000, || f.model.kv_pool().stats().used_blocks == 0);
    let admission = f.pool.admission().unwrap().stats();
    let mixed = f.group.mixed_stats();
    let batches = f.group.stats();
    let kv = f.model.kv_pool().stats();
    let forwards = f.model.forwards.load(Ordering::Relaxed);
    let mixed_passes = f.model.mixed_passes.load(Ordering::Relaxed);
    let kv_blocks = f.model.kv_pool().max_blocks();
    let resident = f.model.kv_pool().resident_blocks();
    eprintln!(
        "server soak {:.2}s: requests {}, ok {}, cancelled streams {}, disconnected {}, overloaded {}; forwards {}, mixed passes {}; \
         group mixed {:?}, batches {:?}, admission {:?}, kv used {} cached {} resident {} / {}; submitted bodies fixed at 8",
        elapsed.as_secs_f64(),
        total.requests,
        total.ok,
        total.cancelled,
        total.disconnected,
        total.overloaded,
        forwards,
        mixed_passes,
        mixed,
        batches,
        admission,
        kv.used_blocks,
        kv.cached_blocks,
        resident,
        kv_blocks,
    );
    assert!(total.errors.is_empty(), "soak errors: {:?}", total.errors);
    assert!(total.ok > 0, "normal requests succeeded");
    assert!(total.cancelled > 0, "at least one streaming disconnect was exercised");
    assert!(total.disconnected > 0, "at least one non-streaming disconnect was exercised");
    assert_eq!(kv.used_blocks, 0, "no KV block pinned after the soak");
    assert!(resident <= kv_blocks && kv.cached_blocks <= kv_blocks, "KV pool stayed within its budget");
    assert!(mixed[0] > 0 && mixed[1] > 0, "mixed passes carried chunks and riders: {mixed:?}");
    let h = health(port);
    assert_eq!((health_i64(&h, "busy_slots"), health_i64(&h, "queued")), (0, 0));
    let r = post(port, "/v1/chat/completions", &chat("still serving after the soak?", 2));
    assert_eq!(r.status, 200, "server healthy after soak");
    f.close();
}

#[test]
fn server_soak_is_bounded_and_leak_free() {
    run_soak(soak_duration(2));
}

#[test]
#[ignore = "long soak (default 24 h): run with scripts/rust-soak.sh [seconds] or JLLM_SOAK_SECONDS=<s> -- --ignored"]
fn server_soak_24_hours() {
    run_soak(soak_duration(24 * 3600));
}
