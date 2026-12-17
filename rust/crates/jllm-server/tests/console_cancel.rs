//! Port of `jllm-web/src/test/java/org/robomiri/jllm/web/models/CancellationTest.java`: a client that closes its
//! socket during a long generation stops the generation within about one forward call, streaming or not, during
//! prefill or during decode; the slot becomes free and the backend is not fed another token.

mod chat_common;
use chat_common::*;

use jllm_base::Value;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::thread;
use std::time::{Duration, Instant};

fn abandon(stream: bool, prompt_words: usize, delay_ms: i64, max_tokens: i64) {
    let Some(tok) = tokenizer() else { return };
    let server = TestServer::start(None);
    let model = slow_model(&tok, 16384, delay_ms);
    let engine = slow_engine(tok.clone(), model.clone());
    server.server.models().register_for_test("slow", engine.clone());
    let prompt = "word ".repeat(prompt_words);
    let body = jllm_base::json::write(&Value::obj([
        ("model", Value::Str("slow".into())),
        ("stream", Value::Bool(stream)),
        ("max_tokens", Value::Long(max_tokens)),
        ("temperature", Value::Long(0)),
        (
            "messages",
            Value::Array(vec![Value::obj([
                ("role", Value::Str("user".into())),
                ("content", Value::Str(prompt.clone())),
            ])]),
        ),
    ]));
    let bytes = body.into_bytes();
    let prompt_tokens = tok.encode(&prompt).len();
    let loaded = server.server.models().resolve(Some("slow")).unwrap();
    let mut s = TcpStream::connect(("127.0.0.1", server.port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    {
        let mut out = s.try_clone().unwrap();
        let header = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
            bytes.len()
        );
        out.write_all(header.as_bytes()).unwrap();
        out.write_all(&bytes).unwrap();
        out.flush().unwrap();
    }
    if stream {
        let mut b = [0u8; 1];
        let n = s.read(&mut b).unwrap_or(0);
        assert!(n > 0, "the stream started");
    }
    let target = if max_tokens < 100 { prompt_tokens / 2 } else { prompt_tokens + 30 };
    let t0 = Instant::now();
    while model.fed.load(std::sync::atomic::Ordering::SeqCst) < target {
        assert!(t0.elapsed() < Duration::from_secs(60), "the generation got going");
        thread::sleep(Duration::from_millis(5));
    }
    let t_leave = Instant::now();
    drop(s);
    let t0 = Instant::now();
    while loaded.busy_slots() > 0 || engine.busy() {
        assert!(t0.elapsed() < Duration::from_secs(10), "the slot is freed");
        thread::sleep(Duration::from_millis(5));
    }
    let freed_ms = t_leave.elapsed().as_secs_f64() * 1000.0;
    let fed_at_stop = model.fed.load(std::sync::atomic::Ordering::SeqCst);
    thread::sleep(Duration::from_millis((3 * delay_ms + 200) as u64));
    assert_eq!(fed_at_stop, model.fed.load(std::sync::atomic::Ordering::SeqCst), "nothing is fed after the slot is free");
    let generated = fed_at_stop.saturating_sub(prompt_tokens);
    eprintln!(
        "cancellation ({}, {}): slot free {:.0} ms after the client left (one forward call: {delay_ms} ms); fed {} of {} prompt tokens, {} generated of max {max_tokens}",
        if stream { "stream" } else { "non-stream" },
        if max_tokens < 100 { "prefill" } else { "decode" },
        freed_ms,
        fed_at_stop.min(prompt_tokens),
        prompt_tokens,
        generated
    );
    assert!(freed_ms < 2.0 * delay_ms as f64 + 1000.0, "freed within about one forward call: {freed_ms} ms");
    if max_tokens < 100 {
        assert!(fed_at_stop < prompt_tokens, "the prefill stopped half-way: {} of {}", fed_at_stop, prompt_tokens);
    } else {
        assert!(generated < (max_tokens / 4) as usize, "decoding stopped: {} of {max_tokens}", generated);
    }
}

#[test]
fn non_streaming_during_decode() {
    abandon(false, 300, 20, 2000);
}

#[test]
fn non_streaming_during_prefill() {
    abandon(false, 3000, 150, 50);
}

#[test]
fn streaming_during_decode() {
    abandon(true, 300, 20, 2000);
}

#[test]
fn streaming_during_prefill() {
    abandon(true, 3000, 150, 50);
}
