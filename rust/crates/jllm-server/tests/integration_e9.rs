//! Work package E9: multi-slot HTTP server integration checks (`ServerSlotsTest` and the protocol cancellation /
//! overload parts of `ServerTest`) on the deterministic paged model of `tests/e9`.
mod e9;

use e9::*;
use jllm_base::Value;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

fn chat_body(user: &str, max_tokens: u32) -> String {
    format!(
        "{{\"model\":\"test\",\"messages\":[{{\"role\":\"user\",\"content\":{}}}],\"temperature\":0,\"max_tokens\":{max_tokens}}}",
        json_string(user)
    )
}

fn chat_body_stream(user: &str, max_tokens: u32) -> String {
    format!(
        "{{\"model\":\"test\",\"messages\":[{{\"role\":\"user\",\"content\":{}}}],\"temperature\":0,\"max_tokens\":{max_tokens},\"stream\":true}}",
        json_string(user)
    )
}

fn chat_body_system(system: &str, user: &str, max_tokens: u32) -> String {
    format!(
        "{{\"model\":\"test\",\"messages\":[{{\"role\":\"system\",\"content\":{}}},{{\"role\":\"user\",\"content\":{}}}],\"temperature\":0,\"max_tokens\":{max_tokens}}}",
        json_string(system),
        json_string(user)
    )
}

fn completion_body(prompt: &str, max_tokens: u32) -> String {
    format!(
        "{{\"model\":\"test\",\"prompt\":{},\"temperature\":0,\"max_tokens\":{max_tokens}}}",
        json_string(prompt)
    )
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

fn health(port: u16) -> Value {
    let r = get(port, "/health");
    assert_eq!(r.status, 200, "/health: {}", r.text());
    r.json()
}

fn health_i64(v: &Value, key: &str) -> i64 {
    v.get(key).and_then(Value::as_i64).unwrap_or(-1)
}

fn wait_health(port: u16, what: &str, pred: impl Fn(&Value) -> bool) {
    let t0 = Instant::now();
    loop {
        let h = health(port);
        if pred(&h) {
            return;
        }
        assert!(t0.elapsed() < Duration::from_secs(5), "timed out waiting for {what}; last health {h}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn usage_i64(v: &Value, key: &str) -> Option<i64> {
    v.get("usage").and_then(|u| u.get(key)).and_then(Value::as_i64)
}

fn nested_cached(v: &Value) -> Option<i64> {
    v.get("usage")
        .and_then(|u| u.get("prompt_tokens_details"))
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_i64)
}

fn stream_chat_text(body: &str) -> String {
    let mut out = String::new();
    for ev in events(body) {
        if let Some(choices) = ev.get("choices").and_then(Value::as_array) {
            for c in choices {
                if let Some(piece) = c
                    .get("delta")
                    .and_then(|d| d.get("content"))
                    .and_then(Value::as_str)
                {
                    out.push_str(piece);
                }
            }
        }
    }
    out
}

fn max_tokens_in(body: &str) -> i64 {
    body.rsplit_once("\"max_tokens\":")
        .and_then(|(_, rest)| rest.trim_end_matches('}').parse::<i64>().ok())
        .unwrap_or(0)
}

#[test]
fn server_slots_and_mixed_concurrent_requests_and_prefix_sharing() {
    let Some(tok) = tokenizer() else { return };
    let long_prompt = "long robot instructions and careful item details ".repeat(3);
    for mixed in [false, true] {
        let setup = if mixed { Setup::mixed(4) } else { Setup::slots(4) };
        let f = ServerFixture::start(tok.clone(), setup);
        let port = f.port();
        let h = health(port);
        assert_eq!(
            (health_i64(&h, "slots"), health_i64(&h, "busy_slots")),
            (4, 0),
            "{}: /health reports 4 idle slots: {h:?}",
            if mixed { "mixed" } else { "slots" }
        );
        if mixed {
            assert_eq!(health_i64(&h, "queued"), 0);
            assert!(f.pool.admission().is_some(), "mixed has an admission queue");
        } else {
            assert!(f.pool.admission().is_none(), "slots mode has no admission queue");
        }
        let reqs = vec![
            ("/v1/chat/completions", chat_body("What is the capital of France?", 8), false),
            ("/v1/chat/completions", chat_body("Write a haiku about autumn leaves.", 8), false),
            ("/v1/chat/completions", chat_body("Explain what a hash map is one sentence.", 8), false),
            ("/v1/chat/completions", chat_body_stream("Tell me a short story about a robot.", 8), true),
            ("/v1/completions", completion_body("The quick brown fox jumps over the lazy dog", 8), false),
            ("/v1/completions", completion_body("Pack my box with five dozen liquor jugs", 8), false),
            ("/v1/completions", completion_body("How vexingly quick daft zebras jump", 8), false),
            ("/v1/completions", completion_body(&long_prompt, 4), false),
        ];
        // Alone runs (also the reference for content and token counts).
        let mut expected = Vec::new();
        for (path, body, stream) in &reqs {
            let r = post(port, path, body);
            assert_eq!(r.status, 200, "{} sequential {path}: {}", if mixed { "mixed" } else { "slots" }, r.text());
            let text = if *stream {
                stream_chat_text(&r.text())
            } else {
                let v = r.json();
                assert_eq!(usage_i64(&v, "completion_tokens"), Some(max_tokens_in(body)), "usage completion_tokens");
                answer_text(*path == "/v1/chat/completions", &v)
            };
            assert!(!text.is_empty(), "sequential answer text is not empty");
            expected.push(text);
        }
        let before = if mixed { f.group.mixed_stats() } else { [f.group.stats()[0], f.group.stats()[1], 0, 0] };
        let barrier = Arc::new(Barrier::new(reqs.len()));
        let mut threads = Vec::new();
        for (i, (path, body, stream)) in reqs.clone().into_iter().enumerate() {
            let barrier = barrier.clone();
            let want = expected[i].clone();
            threads.push(std::thread::spawn(move || {
                barrier.wait();
                let t0 = Instant::now();
                let r = post(port, path, &body);
                let t1 = Instant::now();
                assert_eq!(r.status, 200, "concurrent {path}: {}", r.text());
                let got = if stream {
                    stream_chat_text(&r.text())
                } else {
                    answer_text(path == "/v1/chat/completions", &r.json())
                };
                assert_eq!(got, want, "concurrent answer equals the alone answer ({path})");
                (t0, t1)
            }));
        }
        let mut times = Vec::new();
        for t in threads {
            times.push(t.join().unwrap());
        }
        let last_start = times.iter().map(|x| x.0).max().unwrap();
        let first_end = times.iter().map(|x| x.1).min().unwrap();
        assert!(last_start < first_end, "{}: all requests were in flight together", if mixed { "mixed" } else { "slots" });
        if mixed {
            let after = f.group.mixed_stats();
            assert!(after[0] > before[0], "mixed scheduler formed shared passes: before {before:?}, after {after:?}");
            assert!(after[1] > before[1], "mixed passes carried riders: before {before:?}, after {after:?}");
        } else {
            let after = f.group.stats();
            assert!(after[1] > before[1], "slots scheduler batched decode steps: before {before:?}, after {after:?}");
        }

        // Shared system prompt: the second request finds the first one's paged blocks on whichever slot runs it.
        let system = format!(
            "You are a careful assistant. Follow these rules exactly.\n{}",
            (1..=8)
                .map(|i| format!("Rule {i}: answer briefly and never invent facts about item {}.\n", i * 7))
                .collect::<String>()
        );
        let r1 = post(port, "/v1/chat/completions", &chat_body_system(&system, "Name a primary color.", 4));
        assert_eq!(r1.status, 200, "{}", r1.text());
        let j1 = r1.json();
        let prompt1 = usage_i64(&j1, "prompt_tokens").unwrap_or(0);
        assert!(prompt1 > 120, "the system prompt is long ({prompt1} prompt tokens)");
        let r2 = post(port, "/v1/chat/completions", &chat_body_system(&system, "Name a planet.", 4));
        assert_eq!(r2.status, 200, "{}", r2.text());
        let j2 = r2.json();
        let cached = usage_i64(&j2, "cached_tokens").unwrap_or(-1);
        let prompt2 = usage_i64(&j2, "prompt_tokens").unwrap_or(0);
        assert!(
            cached > prompt2 / 2,
            "{}: the second user reused the shared system prompt ({cached} of {prompt2} cached)",
            if mixed { "mixed" } else { "slots" }
        );
        assert_eq!(cached, nested_cached(&j2).unwrap_or(-2), "prompt_tokens_details.cached_tokens matches usage.cached_tokens");
        wait_health(port, "all slots idle", |h| health_i64(h, "busy_slots") == 0);
        assert_eq!(health_i64(&health(port), "queued"), 0);
        f.pool.release_idle(0);
        wait_until("all KV blocks released", 2_000, || f.model.kv_pool().stats().used_blocks == 0);
        let s = f.model.kv_pool().stats();
        assert!(s.cached_blocks > 0 && s.cached_blocks <= f.model.kv_pool().max_blocks(), "KV stats after close: {s:?}");
        f.close();
    }
}

#[test]
fn queue_timeout_503_priority_and_queued_disconnect() {
    let Some(tok) = tokenizer() else { return };
    for mixed in [false, true] {
        let mut setup = if mixed { Setup::mixed(2) } else { Setup::slots(2) };
        setup.delay_ms = 8;
        setup.queue_timeout_ms = 300;
        let f = ServerFixture::start(tok.clone(), setup);
        let port = f.port();
        let mut busy = Vec::new();
        for i in 0..2 {
            let body = chat_body(&format!("Tell me a long story about robot number {} in many words.", i + 1), 100);
            busy.push(std::thread::spawn(move || post(port, "/v1/chat/completions", &body)));
        }
        wait_health(port, "both slots busy", |h| health_i64(h, "busy_slots") == 2);
        std::thread::sleep(Duration::from_millis(100));
        let t0 = Instant::now();
        let r = post(port, "/v1/chat/completions", &chat_body("Hello", 4));
        let waited = t0.elapsed();
        let j = r.json();
        assert_eq!(r.status, 503, "{}: third user gets 503: {}", if mixed { "mixed" } else { "slots" }, r.text());
        assert_eq!(error_code(&j), Some("overloaded"), "503 overloaded code: {}", r.text());
        assert!(error_message(&j).is_some_and(|m| m.contains("busy") || m.contains("no capacity")), "503 message: {}", r.text());
        assert!(waited >= Duration::from_millis(250), "waited the queue timeout: {waited:?}");
        for t in busy {
            let r = t.join().unwrap();
            assert_eq!(r.status, 200, "busy user response: {}", r.text());
            let text = answer_text(true, &r.json());
            assert!(text.len() > 20, "busy answer unaffected ({})", text.len());
        }
        wait_health(port, "busy slots freed", |h| health_i64(h, "busy_slots") == 0 && health_i64(h, "queued") == 0);
        f.close();
    }

    // Mixed scheduler priority order and a client that leaves while queued.
    let mut setup = Setup::mixed(2);
    setup.delay_ms = 4;
    setup.max_running = 1;
    setup.preempt = false;
    setup.queue_timeout_ms = 5_000;
    let f = ServerFixture::start(tok.clone(), setup);
    let port = f.port();
    let holder_body = chat_body("Hold the one running place for a moment please", 80);
    let forwards0 = f.model.forwards.load(Ordering::SeqCst);
    let hthread = {
        let body = holder_body.clone();
        std::thread::spawn(move || post(port, "/v1/chat/completions", &body))
    };
    wait_health(port, "holder running", |h| health_i64(h, "busy_slots") == 1);
    wait_until("holder generating", 2_000, || f.model.forwards.load(Ordering::SeqCst) > forwards0);
    let (order_tx, order_rx) = mpsc::channel::<&'static str>();
    let tx = order_tx.clone();
    let bg = std::thread::spawn(move || {
        let body = chat_body("background job", 4);
        let r = post_with_headers(port, "/v1/chat/completions", &body, &[("X-Jllm-Priority", "background")]);
        tx.send("bg").unwrap();
        r
    });
    wait_health(port, "background queued", |h| health_i64(h, "queued") == 1);
    let tx = order_tx.clone();
    let ia = std::thread::spawn(move || {
        let body = chat_body("interactive person", 4);
        let r = post(port, "/v1/chat/completions", &body);
        tx.send("ia").unwrap();
        r
    });
    wait_health(port, "both queued", |h| health_i64(h, "queued") == 2);
    assert_eq!(order_rx.recv_timeout(Duration::from_secs(5)).unwrap(), "ia", "interactive request overtakes older background one");
    assert_eq!(order_rx.recv_timeout(Duration::from_secs(5)).unwrap(), "bg", "background follows the interactive lease");
    for r in [ia.join().unwrap(), bg.join().unwrap(), hthread.join().unwrap()] {
        assert_eq!(r.status, 200, "priority responses: {}", r.text());
    }
    let admission = f.pool.admission().unwrap().stats();
    assert_eq!(admission[1], 0, "no preemption with preempt off: {admission:?}");
    wait_health(port, "priority queue empty", |h| health_i64(h, "busy_slots") == 0 && health_i64(h, "queued") == 0);

    // A client that closes while queued is dropped from the queue and its place is not held.
    let forwards1 = f.model.forwards.load(Ordering::SeqCst);
    let holder_body = chat_body("Hold the one running place once more", 120);
    let h2 = std::thread::spawn(move || post(port, "/v1/chat/completions", &holder_body));
    wait_health(port, "second holder running", |h| health_i64(h, "busy_slots") == 1);
    wait_until("second holder generating", 2_000, || f.model.forwards.load(Ordering::SeqCst) > forwards1);
    let queued_body = chat_body("queued then gone", 4);
    let raw = request_bytes("POST", "/v1/chat/completions", Some(&queued_body), &[("Content-Type", "application/json")]);
    let mut sock = connect(port).unwrap();
    use std::io::Write;
    sock.write_all(&raw).unwrap();
    sock.flush().unwrap();
    wait_health(port, "disconnected requester queued", |h| health_i64(h, "queued") == 1);
    disconnect(sock);
    wait_until("queued client removed", 2_000, || health_i64(&health(port), "queued") == 0);
    assert_eq!(h2.join().unwrap().status, 200);
    let admission = f.pool.admission().unwrap().stats();
    assert!(admission[3] >= 1, "the queued client was abandoned: {admission:?}");
    wait_health(port, "everything idle", |h| health_i64(h, "busy_slots") == 0 && health_i64(h, "queued") == 0);
    f.close();
}

#[test]
fn server_disconnect_cancels_generation_and_frees_slots() {
    let Some(tok) = tokenizer() else { return };
    let mut setup = Setup::mixed(4);
    setup.delay_ms = 2;
    setup.queue_timeout_ms = 5_000;
    let f = ServerFixture::start(tok.clone(), setup);
    let port = f.port();
    let c_body = chat_body("Tell me a long story about a robot for the surviving user", 80);
    let baseline = post(port, "/v1/chat/completions", &c_body);
    assert_eq!(baseline.status, 200);
    let want = answer_text(true, &baseline.json());

    let long_a = chat_body("client A will disconnect during this long answer", 500);
    let raw_a = request_bytes("POST", "/v1/chat/completions", Some(&long_a), &[("Content-Type", "application/json")]);
    let mut a = connect(port).unwrap();
    use std::io::Write;
    a.write_all(&raw_a).unwrap();
    a.flush().unwrap();

    let long_b = chat_body_stream("client B streams then disconnects during a long answer", 500);
    let raw_b = request_bytes("POST", "/v1/chat/completions", Some(&long_b), &[("Content-Type", "application/json")]);
    let mut b = connect(port).unwrap();
    b.write_all(&raw_b).unwrap();
    b.flush().unwrap();
    let headers = read_headers(&mut b).unwrap();
    assert_eq!(headers.status, 200, "stream B started");

    let forwards0 = f.model.forwards.load(Ordering::SeqCst);
    let c = std::thread::spawn(move || post(port, "/v1/chat/completions", &c_body));
    wait_until("generations started", 3_000, || f.model.forwards.load(Ordering::SeqCst) >= forwards0 + 25);
    disconnect(a);
    disconnect(b);
    let at_close = f.model.forwards.load(Ordering::SeqCst);
    let r = c.join().unwrap();
    assert_eq!(r.status, 200, "surviving request: {}", r.text());
    let j = r.json();
    assert_eq!(answer_text(true, &j), want, "surviving user gets the same answer");
    assert_eq!(usage_i64(&j, "completion_tokens"), Some(80));
    wait_health(port, "cancelled slots freed", |h| health_i64(h, "busy_slots") == 0 && health_i64(h, "queued") == 0);
    let settled = f.model.forwards.load(Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(f.model.forwards.load(Ordering::SeqCst), settled, "the disconnected generations stopped");
    assert!(
        settled < at_close + 200 && settled < 500,
        "disconnected requests did not run to 500 tokens (at close {at_close}, settled {settled})"
    );
    let next = post(port, "/v1/chat/completions", &chat_body("Are you still serving?", 4));
    assert_eq!(next.status, 200, "the server keeps serving after disconnects");
    wait_health(port, "idle after next request", |h| health_i64(h, "busy_slots") == 0);
    let kv = f.model.kv_pool().stats();
    assert_eq!(kv.used_blocks, 0, "no KV block pinned after cancellations");
    assert!(kv.cached_blocks > 0 && kv.cached_blocks <= f.model.kv_pool().max_blocks());
    f.close();
}
