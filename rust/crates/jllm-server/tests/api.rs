//! Port of the `ApiServer` checks of `ServerTest.java` (plus the priority checks of `AgentDefaultsTest.java`) with
//! the same requests and assertions against a deterministic fake backend and the tiny committed tokenizer fixture
//! `fixtures/server/tokenizer.json` (the Java test uses the Qwen3 tokenizer; the same assertions only need
//! `" hello"`, `" world"` and `<|fim_*|>` tokens, which the fixture has).
//!
//! The replay fixtures under `fixtures/server/transcripts/` hold the normalized chat / completion transcripts
//! (volatile id, created and timing fields replaced); tests skip with a `SKIPPED:` message when a fixture is absent.

mod common;

use common::*;
use jllm_base::{json, Value};
use jllm_engine::engine::{Decoding, Engine};
use jllm_engine::sampling::{JsonConstraint, SamplingParams, Schema, TokenTable};
use jllm_model::backend::{Backend, Model, SlotState};
use jllm_model::rope::RopePositions;
use jllm_model::Core;
use jllm_server::api::{ApiServer, Options as ApiOptions};
use jllm_server::openai;
use jllm_server::Options;
use jllm_tokenizer::chat_template::ChatTemplate;
use jllm_tokenizer::Tokenizer;
use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicI32, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const READ_TIMEOUT: i32 = 1000;
const WRITE_TIMEOUT: i32 = 1000;
const QUEUE_TIMEOUT: u64 = 15000;

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/server")
}

fn require(rel: &str) -> Option<String> {
    let p = fixtures().join(rel);
    if !p.is_file() {
        eprintln!("SKIPPED: fixture {} not present", p.display());
        return None;
    }
    Some(std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display())))
}

fn tokenizer() -> Option<Arc<Tokenizer>> {
    let p = fixtures().join("tokenizer.json");
    if !p.is_file() {
        eprintln!("SKIPPED: fixture {} not present", p.display());
        return None;
    }
    Some(Arc::new(Tokenizer::load(&p).expect("tiny server tokenizer fixture")))
}

fn noisy_logits(logits: &mut [f32], pos: usize) {
    let h = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul((pos + 1) as u64);
    for (i, slot) in logits.iter_mut().enumerate() {
        let mut x = h.wrapping_add((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        x = (x ^ (x >> 31)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 29;
        *slot = (x >> 40) as f32 * (8.0 / (1u32 << 24) as f32);
    }
}

type LogitsFn = Box<dyn Fn(&mut [f32], usize) + Send + Sync>;

struct FakeModel {
    ctx: usize,
    token: i32,
    forwards: AtomicUsize,
    fed: AtomicUsize,
    logits_fn: Mutex<Option<LogitsFn>>,
    delay_ms: AtomicU64,
    fail_after: AtomicI64,
    first_token: AtomicI32,
}

struct FakeSlot;
impl SlotState for FakeSlot {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

impl Model for FakeModel {
    fn name(&self) -> &str {
        "fake"
    }
    fn context_length(&self) -> usize {
        self.ctx
    }
    fn max_batch(&self) -> usize {
        64
    }
    fn new_slot(&self) -> jllm_base::Result<Box<dyn SlotState>> {
        Ok(Box::new(FakeSlot))
    }
    fn set_rope_positions(&self, _slot: &mut dyn SlotState, _from: usize, p: Option<&RopePositions>) -> jllm_base::Result<bool> {
        Ok(p.is_none())
    }
    fn forward(
        &self,
        _slot: &mut dyn SlotState,
        tokens: &[u32],
        pos: usize,
        logits: Option<&mut [f32]>,
    ) -> jllm_base::Result<()> {
        let calls = self.forwards.fetch_add(1, Ordering::SeqCst) + 1;
        self.fed.fetch_add(tokens.len(), Ordering::SeqCst);
        if pos == 0 {
            self.first_token.store(tokens[0] as i32, Ordering::SeqCst);
        }
        let fail_after = self.fail_after.load(Ordering::SeqCst);
        if fail_after >= 0 && calls as i64 > fail_after {
            return Err(jllm_base::Error::format("fake backend failure"));
        }
        let d = self.delay_ms.load(Ordering::SeqCst);
        if d > 0 {
            thread::sleep(Duration::from_millis(d));
        }
        if let Some(out) = logits {
            let guard = self.logits_fn.lock().unwrap();
            if let Some(f) = guard.as_ref() {
                f(out, pos + tokens.len() - 1);
            } else {
                out.fill(0.0);
                if (self.token as usize) < out.len() {
                    out[self.token as usize] = 1.0;
                }
            }
        }
        Ok(())
    }
}

struct Fixture {
    tok: Arc<Tokenizer>,
    backend: Arc<FakeModel>,
    engine: Arc<Engine>,
    server: Arc<ApiServer>,
}

impl Fixture {
    fn start(tok: Arc<Tokenizer>, model_type: &str, ctx: usize) -> Fixture {
        let token = tok.encode(" hello")[0];
        let im_end = tok.token_id("<|im_end|>");
        let vocab = tok.vocab_size();
        let backend = Arc::new(FakeModel {
            ctx,
            token,
            forwards: AtomicUsize::new(0),
            fed: AtomicUsize::new(0),
            logits_fn: Mutex::new(None),
            delay_ms: AtomicU64::new(0),
            fail_after: AtomicI64::new(-1),
            first_token: AtomicI32::new(-1),
        });
        let core = Core {
            architecture: model_type.to_string(),
            model_type: model_type.to_string(),
            dim: 64,
            layers: 1,
            vocab_size: vocab,
            norm_eps: 1e-5,
            tied_embeddings: false,
            bos_token_id: -1,
            eos_token_ids: vec![im_end],
            max_positions: ctx as i32,
            embed_scale: 1.0,
            final_softcap: 0.0,
            norm_plus_one: false,
            description: String::new(),
        };
        let template = ChatTemplate::for_model_type("qwen3").unwrap();
        let engine = Arc::new(
            Engine::builder(Backend::new(backend.clone()).unwrap(), tok.clone(), &core, &[im_end])
                .queue_timeout_ms(QUEUE_TIMEOUT)
                .template(template)
                .build()
                .unwrap(),
        );
        let http = Options::new(READ_TIMEOUT, WRITE_TIMEOUT, 16, 64 * 1024, None).unwrap();
        let server = Arc::new(
            ApiServer::new(
                engine.clone(),
                "test-model",
                "127.0.0.1",
                0,
                ApiOptions {
                    sampling: SamplingParams::defaults(),
                    thinking_default: false,
                    max_prompt_bytes: 0,
                    request_timeout_ms: 0,
                    http,
                },
            )
            .unwrap(),
        );
        let s2 = server.clone();
        thread::spawn(move || s2.serve());
        Fixture { tok, backend, engine, server }
    }

    fn connect(&self) -> TcpStream {
        let s = TcpStream::connect(("127.0.0.1", self.server.port())).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
        s
    }

    fn post(&self, path: &str, body: &str) -> Resp {
        self.exchange(&request("POST", path, Some(body), &["Content-Type: application/json"]))
    }

    fn get(&self, path: &str) -> Resp {
        self.exchange(&request("GET", path, None, &[]))
    }

    fn exchange(&self, raw: &[u8]) -> Resp {
        let mut s = self.connect();
        s.write_all(raw).unwrap();
        s.flush().unwrap();
        read_response(&mut s).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        self.server.close();
        self.engine.close();
    }
}

#[derive(Debug)]
struct Resp {
    status: u16,
    headers: HashMap<String, String>,
    body: Vec<u8>,
}

impl Resp {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
    fn header(&self, k: &str) -> &str {
        self.headers.get(k).map(String::as_str).unwrap_or("")
    }
}

fn request(method: &str, path: &str, body: Option<&str>, headers: &[&str]) -> Vec<u8> {
    let mut sb = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\n");
    for h in headers {
        sb.push_str(h);
        sb.push_str("\r\n");
    }
    let b = body.map(str::as_bytes).unwrap_or(&[]);
    if body.is_some() {
        sb.push_str(&format!("Content-Length: {}\r\n", b.len()));
    }
    sb.push_str("\r\n");
    let mut out = sb.into_bytes();
    out.extend_from_slice(b);
    out
}

fn read_line(s: &mut TcpStream) -> io::Result<Option<String>> {
    let mut v = Vec::new();
    let mut b = [0u8; 1];
    loop {
        match s.read(&mut b)? {
            0 => {
                if v.is_empty() {
                    return Ok(None);
                }
                break;
            }
            _ => {
                if b[0] == b'\n' {
                    if v.last() == Some(&b'\r') {
                        v.pop();
                    }
                    break;
                }
                v.push(b[0]);
            }
        }
    }
    Ok(Some(String::from_utf8_lossy(&v).into_owned()))
}

fn read_headers(s: &mut TcpStream) -> io::Result<Resp> {
    let status = read_line(s)?.ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "closed before status"))?;
    let code: u16 = status.split(' ').nth(1).unwrap_or("0").parse().unwrap_or(0);
    let mut headers = HashMap::new();
    while let Some(line) = read_line(s)? {
        if line.is_empty() {
            break;
        }
        if let Some(c) = line.find(':') {
            headers.insert(line[..c].trim().to_lowercase(), line[c + 1..].trim().to_string());
        }
    }
    Ok(Resp { status: code, headers, body: Vec::new() })
}

fn read_response(s: &mut TcpStream) -> io::Result<Resp> {
    let mut h = read_headers(s)?;
    let mut body = Vec::new();
    if h.header("transfer-encoding") == "chunked" {
        loop {
            let size = read_line(s)?.unwrap_or_default();
            let n = usize::from_str_radix(size.trim(), 16).unwrap_or(0);
            if n == 0 {
                let _ = read_line(s)?;
                break;
            }
            let mut chunk = vec![0u8; n];
            s.read_exact(&mut chunk)?;
            body.extend_from_slice(&chunk);
            let _ = read_line(s)?;
        }
    } else {
        let n: usize = h.header("content-length").parse().unwrap_or(0);
        body.resize(n, 0);
        if n > 0 {
            s.read_exact(&mut body)?;
        }
    }
    h.body = body;
    Ok(h)
}

fn check(ok: bool, what: &str) {
    assert!(ok, "{what}");
    println!("ok  {what}");
}

fn fake_logprob(f: &Fixture, favoured: bool) -> f64 {
    let v = f.tok.vocab_size() as f64;
    let lse = (std::f64::consts::E + (v - 1.0)).ln();
    (if favoured { 1.0 } else { 0.0 }) - lse
}

fn near(v: Option<&Value>, want: f64) -> bool {
    v.and_then(|x| x.as_f64()).is_some_and(|x| (x - want).abs() < 1e-4)
}

fn events(body: &str) -> Vec<Value> {
    body.split("\n\n")
        .filter(|e| e.starts_with("data: {"))
        .map(|e| json::parse(&e[6..]).unwrap())
        .collect()
}

trait JGet {
    fn getv(&self, k: &str) -> Option<&Value>;
}
impl JGet for Value {
    fn getv(&self, k: &str) -> Option<&Value> {
        self.get(k)
    }
}
impl JGet for indexmap::IndexMap<String, Value> {
    fn getv(&self, k: &str) -> Option<&Value> {
        self.get(k)
    }
}

fn jmap<'a>(v: &'a impl JGet, k: &str) -> Option<&'a indexmap::IndexMap<String, Value>> {
    v.getv(k).and_then(|x| x.as_object())
}

fn jlist<'a>(v: &'a impl JGet, k: &str) -> Option<&'a Vec<Value>> {
    v.getv(k).and_then(|x| x.as_array())
}

#[test]
fn basics() {
    let Some(tok) = tokenizer() else { return };
    let f = Fixture::start(tok, "qwen3", 1 << 20);
    let r = f.get("/health");
    check(r.status == 200 && r.text().contains("\"ok\""), "GET /health -> 200");
    let body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":5,\"temperature\":0}";
    let r = f.post("/v1/chat/completions", body);
    let j = json::parse(&r.text()).unwrap();
    check(
        r.status == 200 && jmap(&j, "usage").unwrap().get("completion_tokens").and_then(|v| v.as_i64()) == Some(5),
        "non-stream chat: 200 with 5 completion tokens",
    );
    let r = f.post("/v1/completions", "{\"prompt\":\"\",\"max_tokens\":2,\"temperature\":0}");
    let j = json::parse(&r.text()).unwrap();
    let eos = if f.tok.eos_id() >= 0 { f.tok.eos_id() } else { f.tok.token_id("<|im_end|>") };
    check(
        r.status == 200
            && jmap(&j, "usage").unwrap().get("prompt_tokens").and_then(|v| v.as_i64()) == Some(1)
            && f.backend.first_token.load(Ordering::SeqCst) == eos,
        "empty prompt: one EOS token is fed",
    );
    let r = f.post(
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":3,\"temperature\":0,\"stream\":true}",
    );
    let t = r.text();
    check(
        r.status == 200 && r.header("transfer-encoding") == "chunked" && t.ends_with("data: [DONE]\n\n")
            && t.contains("\"finish_reason\":\"length\""),
        "stream chat: chunked SSE ending in [DONE]",
    );
}

#[test]
fn bad_requests() {
    let Some(tok) = tokenizer() else { return };
    let f = Fixture::start(tok, "qwen3", 1 << 20);
    let msgs = "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]";
    let r = f.post("/v1/chat/completions", &format!("{{{msgs},\"temperature\":1e400}}"));
    check(r.status == 400 && r.text().contains("finite"), "temperature 1e400 (infinite): 400");
    let r = f.get("/nope");
    check(
        r.status == 404 && r.header("content-type") == "application/json" && r.text().contains("\"message\""),
        "unknown route: 404 JSON error",
    );
    // L16: the HTTP server's fallback for a handler that does not answer
    {
        let bare = common::Fixture::start(options(None), stub);
        let mut s = bare.connect();
        s.write_all(&request("GET", "/x", None, &[])).unwrap();
        let r = read_response(&mut s).unwrap();
        check(
            r.status == 404 && r.header("content-type") == "application/json" && r.text().contains("not found: /x"),
            "handler without a response: 404 JSON error",
        );
    }
    for top_k in ["10000000000", "1.5", "-1", "\"5\""] {
        let r = f.post("/v1/chat/completions", &format!("{{{msgs},\"top_k\":{top_k}}}"));
        check(r.status == 400 && r.text().contains("top_k"), &format!("top_k {top_k}: 400"));
    }
    let chunked = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n7fffffffffffffff\r\n";
    let r = f.exchange(chunked);
    check(r.status == 413, &format!("chunk size 0x7fffffffffffffff after 5 bytes: 413 (got {})", r.status));
    let long = format!("X-Long: {}", "y".repeat(70 * 1024));
    let r = f.exchange(&request("GET", "/health", None, &[&long]));
    check(r.status == 431, &format!("70 KB header line: 431 (got {})", r.status));
    let r = f.exchange(&request(
        "POST",
        "/v1/chat/completions",
        Some("{}"),
        &["Content-Type: application/json", "Content-Length: 2"],
    ));
    check(r.status == 400 && r.text().contains("duplicate"), "two Content-Length headers: 400");
    let r = f.exchange(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n");
    check(r.status == 400 && r.text().contains("duplicate"), "two Transfer-Encoding headers: 400");
    let r = f.post(
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"x\"}}]}]}",
    );
    check(r.status == 400 && r.text().contains("cannot see images"), "image content part without a vision projector: 400");
    let r = f.post(
        "/v1/chat/completions",
        &format!("{{{msgs},\"tools\":[{{\"type\":\"function\",\"function\":{{\"name\":\"f\"}}}}]}}"),
    );
    check(r.status == 400 && r.text().contains("not supported"), "tools: 400 (the web console's job)");
    let bad: &[(&str, &str, &str)] = &[
        ("/v1/completions", "\"logit_bias\":{\"x\":5}", "logit_bias"),
        ("/v1/completions", "\"logit_bias\":{\"1\":101}", "logit_bias"),
        ("/v1/completions", "\"logit_bias\":{\"999999999\":1}", "logit_bias"),
        ("/v1/completions", "\"best_of\":2,\"stream\":true", "best_of"),
        ("/v1/completions", "\"best_of\":2,\"n\":3", "best_of"),
        ("/v1/completions", "\"n\":17", "'n'"),
        ("/v1/completions", "\"n\":0", "'n'"),
        ("/v1/completions", "\"logprobs\":21", "logprobs"),
        ("/v1/completions", "\"echo\":true,\"suffix\":\"x\"", "echo"),
        ("/v1/chat/completions", "\"echo\":true", "echo"),
        ("/v1/chat/completions", "\"top_logprobs\":3", "top_logprobs"),
        ("/v1/chat/completions", "\"logprobs\":true,\"top_logprobs\":21", "top_logprobs"),
        ("/v1/chat/completions", "\"response_format\":{\"type\":\"xml\"}", "response_format"),
        ("/v1/chat/completions", "\"response_format\":{\"type\":\"json_schema\"}", "json_schema"),
        (
            "/v1/chat/completions",
            "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"schema\":{\"type\":\"string\",\"pattern\":\"a+\"}}}",
            "'pattern'",
        ),
        (
            "/v1/chat/completions",
            "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"schema\":{\"anyOf\":[{\"type\":\"string\"},{\"type\":\"string\"}]}}}",
            "anyOf",
        ),
    ];
    for (path, extra, needle) in bad {
        let prompt = if path.contains("chat") { msgs } else { "\"prompt\":\"hi\"" };
        let r = f.post(path, &format!("{{{prompt},\"max_tokens\":2,{extra}}}"));
        check(
            r.status == 400 && r.text().contains(needle),
            &format!("{path} {extra}: 400 naming {needle} ({})", r.text()),
        );
    }
}

#[test]
fn logprobs_and_logit_bias() {
    let Some(tok) = tokenizer() else { return };
    let f = Fixture::start(tok, "qwen3", 1 << 20);
    let hello = openai::token_text(&f.tok, f.backend.token);
    let r = f.post(
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"lp\"}],\"max_tokens\":3,\"temperature\":0,\"logprobs\":true,\"top_logprobs\":2}",
    );
    let j = json::parse(&r.text()).unwrap();
    let choice = jlist(&j, "choices").unwrap().first().unwrap();
    let content = jlist(jmap(choice, "logprobs").unwrap(), "content").unwrap();
    let first = content.first().unwrap();
    let top = jlist(first, "top_logprobs").unwrap();
    check(
        r.status == 200
            && content.len() == 3
            && first.get("token").and_then(|v| v.as_str()) == Some(hello.as_str())
            && near(first.get("logprob"), fake_logprob(&f, true))
            && top.len() == 2
            && near(top[0].get("logprob"), fake_logprob(&f, true))
            && near(top[1].get("logprob"), fake_logprob(&f, false))
            && jlist(first, "bytes").unwrap().len() == hello.len(),
        "chat logprobs: log-softmax of the logits, top 2, bytes",
    );
    let r = f.post(
        "/v1/completions",
        "{\"prompt\":\"lp\",\"max_tokens\":3,\"temperature\":0,\"logprobs\":1}",
    );
    let j = json::parse(&r.text()).unwrap();
    let choice = jlist(&j, "choices").unwrap().first().unwrap();
    let lp = jmap(choice, "logprobs").unwrap();
    let tokens: Vec<&str> = jlist(lp, "tokens").unwrap().iter().filter_map(|v| v.as_str()).collect();
    let offsets: Vec<i64> = jlist(lp, "text_offset").unwrap().iter().filter_map(|v| v.as_i64()).collect();
    check(
        r.status == 200
            && tokens == vec![hello.as_str(), hello.as_str(), hello.as_str()]
            && near(jlist(lp, "token_logprobs").unwrap().get(2), fake_logprob(&f, true))
            && offsets == vec![0, hello.len() as i64, 2 * hello.len() as i64]
            && jlist(lp, "top_logprobs")
                .unwrap()
                .first()
                .and_then(|v| v.as_object())
                .is_some_and(|m| m.contains_key(&hello)),
        "completion logprobs: tokens, token_logprobs, top_logprobs, text_offset",
    );
    let r = f.post(
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"lp\"}],\"max_tokens\":4,\"temperature\":0,\"logprobs\":true,\"stream\":true}",
    );
    let mut entries = 0;
    for ev in events(&r.text()) {
        for c in jlist(&ev, "choices").unwrap() {
            if let Some(l) = jmap(c, "logprobs") {
                entries += jlist(l, "content").unwrap().len();
            }
        }
    }
    check(
        r.status == 200 && entries == 4 && r.text().ends_with("data: [DONE]\n\n"),
        "streamed logprobs: 4 entries over the chunks",
    );

    let other = f.tok.encode(" world")[0];
    let r = f.post(
        "/v1/completions",
        &format!("{{\"prompt\":\"bias\",\"max_tokens\":3,\"temperature\":0,\"logit_bias\":{{\"{other}\":50}}}}"),
    );
    let j = json::parse(&r.text()).unwrap();
    let text = jlist(&j, "choices").unwrap()[0].get("text").and_then(|v| v.as_str()).unwrap_or("").to_string();
    check(r.status == 200 && text == " world world world", &format!("logit_bias +50: the biased token wins ({text})"));
    let r = f.post(
        "/v1/completions",
        &format!("{{\"prompt\":\"bias\",\"max_tokens\":2,\"temperature\":0.8,\"seed\":3,\"logit_bias\":{{\"{}\":-100}}}}", f.backend.token),
    );
    let j = json::parse(&r.text()).unwrap();
    let text = jlist(&j, "choices").unwrap()[0].get("text").and_then(|v| v.as_str()).unwrap_or("").to_string();
    check(r.status == 200 && !text.contains("hello"), "logit_bias -100: the favourite is never sampled");
}

#[test]
fn multiple_choices_best_of_echo_and_suffix() {
    let Some(tok) = tokenizer() else { return };
    let f = Fixture::start(tok, "qwen3", 1 << 20);
    let eos_id = f.tok.token_id("<|im_end|>") as usize;
    let noisy = move |logits: &mut [f32], pos: usize| {
        noisy_logits(logits, pos);
        if eos_id < logits.len() {
            logits[eos_id] = -1.0;
        }
    };
    let body = "{\"prompt\":\"many choices please\",\"max_tokens\":4,\"temperature\":1,\"top_k\":0,\"top_p\":1,\"seed\":7,\"n\":3}";
    let fed0 = f.backend.fed.load(Ordering::SeqCst);
    let r = f.post("/v1/completions", body);
    let fed = f.backend.fed.load(Ordering::SeqCst) - fed0;
    let j = json::parse(&r.text()).unwrap();
    let choices = jlist(&j, "choices").unwrap();
    let prompt_tokens = jmap(&j, "usage").unwrap().get("prompt_tokens").and_then(|v| v.as_i64()).unwrap_or(-1);
    let mut texts = HashSet::new();
    for (i, c) in choices.iter().enumerate() {
        texts.insert(c.get("text").and_then(|v| v.as_str()).unwrap_or("").to_string());
        check(c.get("index").and_then(|v| v.as_i64()) == Some(i as i64), &format!("n=3: choice {i} has index {i}"));
    }
    check(
        r.status == 200
            && choices.len() == 3
            && texts.len() == 3
            && jmap(&j, "usage").unwrap().get("completion_tokens").and_then(|v| v.as_i64()) == Some(12),
        "n=3: three different samples, usage counts all 12 completion tokens",
    );
    check(fed as i64 == prompt_tokens + 3 * 4 - 1, &format!("n=3: prompt prefilled once ({fed} tokens fed)"));
    let again = f.post("/v1/completions", body);
    let j2 = json::parse(&again.text()).unwrap();
    check(
        again.status == 200 && jlist(&j2, "choices") == Some(choices),
        "n=3 with a seed: the same choices again",
    );
    let one = f.post("/v1/completions", &body.replace(",\"n\":3", ""));
    let j1 = json::parse(&one.text()).unwrap();
    check(
        jlist(&j1, "choices").unwrap()[0].get("text") == choices[0].get("text"),
        "n=3: choice 0 is the single request's sample",
    );
    let r = f.post(
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2,\"temperature\":0,\"n\":2,\"stream\":true,\"stream_options\":{\"include_usage\":true}}",
    );
    let mut roles = [0; 2];
    let mut finishes = [0; 2];
    let mut content = [String::new(), String::new()];
    let mut completion = -1i64;
    for ev in events(&r.text()) {
        for c in jlist(&ev, "choices").unwrap() {
            let i = c.get("index").and_then(|v| v.as_i64()).unwrap_or(-1) as usize;
            let delta = jmap(c, "delta").unwrap();
            if delta.contains_key("role") {
                roles[i] += 1;
            }
            if let Some(piece) = delta.get("content").and_then(|v| v.as_str()) {
                content[i].push_str(piece);
            }
            if !c.get("finish_reason").is_some_and(|v| v.is_null()) {
                finishes[i] += 1;
            }
        }
        if let Some(u) = jmap(&ev, "usage") {
            completion = u.get("completion_tokens").and_then(|v| v.as_i64()).unwrap_or(-1);
        }
    }
    check(
        r.status == 200
            && roles == [1, 1]
            && finishes == [1, 1]
            && content[0] == " hello hello"
            && content[1] == " hello hello"
            && completion == 4,
        "stream n=2: per-index role, content and finish chunks; usage sums both choices",
    );

    // best_of
    *f.backend.logits_fn.lock().unwrap() = Some(Box::new(noisy));
    let base = "{\"prompt\":\"pick the best\",\"max_tokens\":3,\"temperature\":1,\"top_k\":0,\"seed\":11";
    let all = f.post("/v1/completions", &format!("{base},\"n\":4,\"logprobs\":0}}"));
    let j = json::parse(&all.text()).unwrap();
    let choices = jlist(&j, "choices").unwrap();
    let mut best = String::new();
    let mut best_score = f64::NEG_INFINITY;
    for c in choices {
        let sum: f64 = jlist(jmap(c, "logprobs").unwrap(), "token_logprobs")
            .unwrap()
            .iter()
            .filter_map(|x| x.as_f64())
            .sum();
        if sum > best_score {
            best_score = sum;
            best = c.get("text").and_then(|v| v.as_str()).unwrap_or("").to_string();
        }
    }
    let r = f.post("/v1/completions", &format!("{base},\"best_of\":4}}"));
    let j = json::parse(&r.text()).unwrap();
    let got = jlist(&j, "choices").unwrap();
    check(
        r.status == 200
            && got.len() == 1
            && got[0].get("text").and_then(|v| v.as_str()) == Some(best.as_str())
            && !got[0].as_object().unwrap().contains_key("logprobs")
            && jmap(&j, "usage").unwrap().get("completion_tokens").and_then(|v| v.as_i64()) == Some(12),
        &format!("best_of=4: the most likely of the 4 candidates ({best}), usage counts all 12 tokens"),
    );
    *f.backend.logits_fn.lock().unwrap() = None;

    // echo and suffix
    let prompt = "echo this";
    let n = f.tok.encode(prompt).len();
    let r = f.post(
        "/v1/completions",
        &format!("{{\"prompt\":\"{prompt}\",\"max_tokens\":2,\"temperature\":0,\"echo\":true,\"logprobs\":1}}"),
    );
    let j = json::parse(&r.text()).unwrap();
    let c = jlist(&j, "choices").unwrap().first().unwrap();
    let lp = jmap(c, "logprobs").unwrap();
    let tl = jlist(lp, "token_logprobs").unwrap();
    let offsets = jlist(lp, "text_offset").unwrap();
    let expected_second = if f.backend.token == f.tok.encode(prompt)[1] {
        fake_logprob(&f, true)
    } else {
        fake_logprob(&f, false)
    };
    check(
        r.status == 200
            && c.get("text").and_then(|v| v.as_str()) == Some(format!("{prompt} hello hello").as_str())
            && tl.len() == n + 2
            && tl[0].is_null()
            && near(tl.get(1), expected_second)
            && offsets.get(n).and_then(|v| v.as_i64()) == Some(prompt.len() as i64),
        "echo + logprobs: prompt text and its token logprobs (first null), then the completion",
    );
    let r = f.post(
        "/v1/completions",
        &format!("{{\"prompt\":\"{prompt}\",\"max_tokens\":0,\"echo\":true,\"logprobs\":0}}"),
    );
    let j = json::parse(&r.text()).unwrap();
    let c = jlist(&j, "choices").unwrap().first().unwrap();
    check(
        r.status == 200
            && c.get("text").and_then(|v| v.as_str()) == Some(prompt)
            && jlist(jmap(c, "logprobs").unwrap(), "tokens").unwrap().len() == n,
        "echo with max_tokens 0: scores the prompt only",
    );
    let r = f.post(
        "/v1/completions",
        &format!("{{\"prompt\":\"{prompt}\",\"max_tokens\":2,\"temperature\":0,\"echo\":true,\"stream\":true}}"),
    );
    let mut text = String::new();
    for ev in events(&r.text()) {
        for ch in jlist(&ev, "choices").unwrap() {
            text.push_str(ch.get("text").and_then(|v| v.as_str()).unwrap_or(""));
        }
    }
    check(r.status == 200 && text == format!("{prompt} hello hello"), "streamed echo: the prompt comes first");
    let r = f.post(
        "/v1/completions",
        "{\"prompt\":\"def f(\",\"suffix\":\"\\n    return x\",\"max_tokens\":1,\"temperature\":0}",
    );
    check(
        r.status == 200 && f.backend.first_token.load(Ordering::SeqCst) == f.tok.token_id("<|fim_prefix|>"),
        "suffix: a fill-in-the-middle prompt",
    );
    let mut v = json::parse(&require("tokenizer.json").expect("fixture")).unwrap();
    if let Value::Object(m) = &mut v
        && let Some(Value::Array(at)) = m.get_mut("added_tokens") {
            at.retain(|t| !t.str("content", "").starts_with("<|fim_"));
        }
    let plain = Tokenizer::from_value(&v, None).unwrap();
    let err = openai::fim_prompt(&plain, "a", "b").unwrap_err().to_string();
    check(err.contains("fim_prefix"), &format!("suffix without FIM tokens: {err}"));
}

#[test]
fn json_output_and_json_constraint_unit() {
    // jsonConstraintUnit of ServerTest
    let schema = "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"maxLength\":3},\"age\":{\"type\":\"integer\"},\"tags\":{\"type\":\"array\",\"items\":{\"enum\":[\"a\",\"b\"]},\"maxItems\":2},\"next\":{\"anyOf\":[{\"$ref\":\"#\"},{\"type\":\"null\"}]}},\"required\":[\"name\"],\"additionalProperties\":false}";
    let s = Schema::compile(&json::parse(schema).unwrap()).unwrap();
    let table = TokenTable::empty();
    let cases = [
        ("{\"name\":\"bob\",\"age\":42,\"tags\":[\"a\",\"b\"],\"next\":null}", true),
        ("{\"name\":\"x\",\"next\":{\"name\":\"y\",\"next\":null}}", true),
        (" {\n  \"name\" : \"\\u00e9\\n\"\n}", true),
        ("{\"name\":\"bobby\"}", false),
        ("{\"age\":1}", false),
        ("{\"age\":1.5", false),
        ("{\"name\":\"x\",\"other\":1}", false),
        ("{\"name\":\"x\",\"name\":\"y\"}", false),
        ("{\"tags\":[\"c\"]}", false),
        ("{\"tags\":[\"a\",\"a\",\"a\"]}", false),
        ("{\"next\":5}", false),
        ("{\"name\":\"\\x\"}", false),
        ("{\"name\":\"x\"} ", false),
        ("{\"name\":\"x\",}", false),
        ("{\"name\":\"a\tb\"}", false),
    ];
    for (text, want) in cases {
        let c = JsonConstraint::new(&s, table.clone(), None);
        let ok = if want { c.completes_with(text) } else { !c.allows_text(text) };
        check(ok, &format!("json schema automaton: {text:?} -> {want}"));
    }
    let num = JsonConstraint::new(&Schema::compile(&json::parse("{\"type\":\"number\"}").unwrap()).unwrap(), table.clone(), None);
    check(
        num.completes_with("-12.5e+3") && num.completes_with("0") && !num.allows_text("012") && num.allows_text("1.")
            && !num.completes_with("1.") && !num.allows_text("1.5.") && !num.allows_text("--1"),
        "json schema automaton: numbers",
    );
    let deep = "{\"type\":\"array\",\"items\":{\"type\":\"array\"},\"minItems\":1}";
    let arr = JsonConstraint::new(&Schema::compile(&json::parse(deep).unwrap()).unwrap(), table, None);
    check(
        arr.completes_with("[[1,[2]],[]]") && !arr.allows_text("[]") && !arr.allows_text("[1]")
            && !arr.allows_text(&format!("[{}[]]", " ".repeat(65))) && !arr.allows_text("[\n\n[]]")
            && arr.completes_with("[\n  [\n    1\n  ]\n]"),
        "json schema automaton: minItems, nested items, whitespace cap (one newline per gap)",
    );

    let Some(tok) = tokenizer() else { return };
    let f = Fixture::start(tok, "qwen3", 1 << 20);
    let eos_id = f.tok.token_id("<|im_end|>") as usize;
    let noisy2 = move |logits: &mut [f32], pos: usize| {
        noisy_logits(logits, pos);
        if eos_id < logits.len() {
            logits[eos_id] = -1.0;
        }
    };
    *f.backend.logits_fn.lock().unwrap() = Some(Box::new(noisy2));
    let schema = "{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"},\"n\":{\"type\":\"integer\"},\"color\":{\"enum\":[\"red\",\"green\"]}},\"required\":[\"ok\",\"n\",\"color\"],\"additionalProperties\":false}";
    let body = format!(
        "{{\"messages\":[{{\"role\":\"user\",\"content\":\"json please\"}}],\"max_tokens\":300,\"temperature\":0,\"response_format\":{{\"type\":\"json_schema\",\"json_schema\":{{\"name\":\"x\",\"schema\":{schema}}}}}}}"
    );
    let r = f.post("/v1/chat/completions", &body);
    let j = json::parse(&r.text()).unwrap();
    let c = jlist(&j, "choices").unwrap().first().unwrap();
    let content = jmap(c, "message").unwrap().get("content").and_then(|v| v.as_str()).unwrap().to_string();
    let obj = json::parse(&content).unwrap();
    let keys: HashSet<&str> = obj.as_object().unwrap().keys().map(String::as_str).collect();
    let color_ok = matches!(obj.get("color").and_then(|v| v.as_str()), Some("red" | "green"));
    check(
        r.status == 200
            && c.get("finish_reason").and_then(|v| v.as_str()) == Some("stop")
            && keys == HashSet::from(["ok", "n", "color"])
            && matches!(obj.get("ok"), Some(Value::Bool(_)))
            && matches!(obj.get("n"), Some(Value::Long(_)))
            && color_ok,
        &format!("json_schema: {content}"),
    );
    let stream_body = body.replace("\"temperature\":0,", "\"temperature\":0,\"stream\":true,");
    let r = f.post("/v1/chat/completions", &stream_body);
    let mut streamed = String::new();
    for ev in events(&r.text()) {
        for ch in jlist(&ev, "choices").unwrap() {
            if let Some(piece) = jmap(ch, "delta").unwrap().get("content").and_then(|v| v.as_str()) {
                streamed.push_str(piece);
            }
        }
    }
    check(streamed == content, "json_schema streamed: the same output");
    let r = f.post(
        "/v1/completions",
        "{\"prompt\":\"obj\",\"max_tokens\":40,\"temperature\":0.7,\"seed\":5,\"n\":2,\"response_format\":{\"type\":\"json_object\"}}",
    );
    let j = json::parse(&r.text()).unwrap();
    for ch in jlist(&j, "choices").unwrap() {
        let text = ch.get("text").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let complete = ch.get("finish_reason").and_then(|v| v.as_str()) == Some("stop");
        let jc = JsonConstraint::new(&Schema::any_object(), TokenTable::empty(), None);
        let ok = text.trim().starts_with('{')
            && jc.allows_text(&text)
            && (!complete || matches!(json::parse(&text), Ok(Value::Object(_))));
        check(ok, &format!("json_object: {}: {}", if complete { "a complete object" } else { "a valid prefix" }, text.trim()));
    }
    *f.backend.logits_fn.lock().unwrap() = None;
    let r = f.post(
        "/v1/completions",
        "{\"prompt\":\"bool\",\"max_tokens\":10,\"temperature\":0,\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"schema\":{\"type\":\"boolean\"}}}}",
    );
    let j = json::parse(&r.text()).unwrap();
    let c = jlist(&j, "choices").unwrap().first().unwrap();
    let text = c.get("text").and_then(|v| v.as_str()).unwrap_or("").trim().to_string();
    check(
        r.status == 200 && (text == "true" || text == "false")
            && c.get("finish_reason").and_then(|v| v.as_str()) == Some("stop"),
        &format!("json_schema boolean: {text}"),
    );
}

#[test]
fn keep_alive_disconnect_slow_and_failure_cases() {
    let Some(tok) = tokenizer() else { return };
    let f = Fixture::start(tok, "qwen3", 1 << 20);
    // keep-alive
    {
        let mut s = f.connect();
        let body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2,\"temperature\":0}";
        s.write_all(&request("POST", "/v1/chat/completions", Some(body), &["Content-Type: application/json"])).unwrap();
        let a = read_response(&mut s).unwrap();
        s.write_all(&request("GET", "/health", None, &[])).unwrap();
        let b = read_response(&mut s).unwrap();
        check(
            a.status == 200 && b.status == 200 && a.header("connection") == "keep-alive",
            "keep-alive: second request on the same connection is served",
        );
    }
    // stalled stream client
    {
        let before = f.backend.forwards.load(Ordering::SeqCst);
        let mut stalled = TcpStream::connect(("127.0.0.1", f.server.port())).unwrap();
        stalled.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let body = "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":1000000,\"temperature\":0,\"stream\":true}";
        stalled.write_all(&request("POST", "/v1/chat/completions", Some(body), &["Content-Type: application/json"])).unwrap();
        let _ = read_headers(&mut stalled).unwrap();
        let t0 = Instant::now();
        let r = f.post(
            "/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"next\"}],\"max_tokens\":1,\"temperature\":0}",
        );
        let ms = t0.elapsed().as_millis();
        check(r.status == 200, &format!("stalled stream client: the next request is served (status {})", r.status));
        check(ms < QUEUE_TIMEOUT as u128, &format!("stalled stream client: served in {ms} ms (< engine queue timeout)"));
        let after_first = f.backend.forwards.load(Ordering::SeqCst);
        thread::sleep(Duration::from_millis(200));
        check(
            f.backend.forwards.load(Ordering::SeqCst) == after_first,
            "stalled stream client: its generation was cancelled",
        );
        check(after_first - before < 1_000_000, "stalled stream client: generation did not run to max_tokens");
        let closed = {
            let mut buf = vec![0u8; 1 << 16];
            loop {
                match stalled.read(&mut buf) {
                    Ok(0) | Err(_) => break true,
                    Ok(_) => {}
                }
            }
        };
        check(closed, "stalled stream client: server closed the connection");
    }
    // disconnected client (non-stream and stream)
    for stream in [false, true] {
        let what = format!("{} client disconnect", if stream { "stream" } else { "non-stream" });
        f.backend.delay_ms.store(2, Ordering::SeqCst);
        let mut s = f.connect();
        let body = format!(
            "{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}],\"max_tokens\":100000,\"temperature\":0,\"stream\":{stream}}}"
        );
        s.write_all(&request("POST", "/v1/chat/completions", Some(&body), &["Content-Type: application/json"])).unwrap();
        if stream {
            let _ = read_headers(&mut s).unwrap();
        } else {
            thread::sleep(Duration::from_millis(150));
        }
        let at_close = f.backend.forwards.load(Ordering::SeqCst);
        let _ = s.shutdown(Shutdown::Both);
        drop(s);
        let t0 = Instant::now();
        let r = f.post(
            "/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"next\"}],\"max_tokens\":1,\"temperature\":0}",
        );
        let ms = t0.elapsed().as_millis();
        check(r.status == 200 && ms < 1500, &format!("{what}: the next request is served in {ms} ms"));
        let settled = f.backend.forwards.load(Ordering::SeqCst);
        thread::sleep(Duration::from_millis(200));
        check(f.backend.forwards.load(Ordering::SeqCst) == settled, &format!("{what}: generation stopped"));
        check(
            settled.saturating_sub(at_close) < 50,
            &format!("{what}: stopped within a few tokens"),
        );
        f.backend.delay_ms.store(0, Ordering::SeqCst);
    }
    // slow request and idle keep-alive
    {
        let mut s = f.connect();
        s.write_all(b"GET /health HTTP/1.1\r\nHost: x\r\nX-Slow: ").unwrap();
        let t0 = Instant::now();
        for _ in 0..10 {
            thread::sleep(Duration::from_millis(300));
            if s.write_all(b"x").is_err() {
                break;
            }
        }
        let r = read_headers(&mut s).unwrap();
        check(
            r.status == 408,
            &format!("slow request: 408 after {} ms (per-read timeout never fired)", t0.elapsed().as_millis()),
        );
    }
    {
        let mut s = f.connect();
        s.write_all(&request("GET", "/health", None, &[])).unwrap();
        check(read_response(&mut s).unwrap().status == 200, "idle keep-alive: first request served");
        let t0 = Instant::now();
        let mut b = [0u8; 1];
        let n = s.read(&mut b).unwrap_or(0);
        let ms = t0.elapsed().as_millis();
        check(
            n == 0 && (READ_TIMEOUT as u128 - 50..3 * READ_TIMEOUT as u128).contains(&ms),
            &format!("idle keep-alive: closed silently after {ms} ms"),
        );
    }
    // mid-stream failure
    {
        let fails = f.backend.forwards.load(Ordering::SeqCst) + 4;
        f.backend.fail_after.store(fails as i64, Ordering::SeqCst);
        let r = f.post(
            "/v1/chat/completions",
            "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":50,\"temperature\":0,\"stream\":true}",
        );
        let t = r.text();
        let parts: Vec<&str> = t.split("\n\n").filter(|p| !p.is_empty()).collect();
        let last = parts.last().copied().unwrap_or("");
        check(
            r.status == 200
                && last.starts_with("data: {\"error\":")
                && last.contains("\"server_error\"")
                && !t.contains("[DONE]")
                && t.contains("\"content\":\" hello\""),
            "mid-stream failure: tokens, then an error event, then a proper end without [DONE]",
        );
        f.backend.fail_after.store(-1, Ordering::SeqCst);
        check(
            f.post(
                "/v1/chat/completions",
                "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2,\"temperature\":0}",
            )
            .status
                == 200,
            "mid-stream failure: the server keeps serving afterwards",
        );
    }
}

#[test]
fn bos_context_check() {
    let Some(tok) = tokenizer() else { return };
    let tok_bos = {
        let p = fixtures().join("tokenizer.json");
        if !p.is_file() {
            return;
        }
        let text = std::fs::read_to_string(&p).unwrap();
        Arc::new(Tokenizer::from_json(&text, Some("{\"add_bos_token\": true, \"bos_token\": \"<|im_start|>\"}")).unwrap())
    };
    let f = Fixture::start(tok_bos, "llama", 64);
    let ctx = 64usize;
    let prompt_of = |n: usize| -> String {
        let mut sb = String::from("x");
        while f.tok.encode(&sb).len() < n {
            sb.push_str(" x");
        }
        assert_eq!(f.tok.encode(&sb).len(), n, "built a {n}-token prompt");
        sb
    };
    let p = json::write(&Value::Str(prompt_of(ctx - 1)));
    let r = f.post("/v1/completions", &format!("{{\"prompt\":{p},\"max_tokens\":1,\"temperature\":0}}"));
    check(
        r.status == 400 && r.text().contains("context_length_exceeded"),
        &format!("prompt of ctx-1 tokens plus BOS: 400 context_length_exceeded (got {})", r.status),
    );
    let p = json::write(&Value::Str(prompt_of(ctx - 2)));
    let r = f.post("/v1/completions", &format!("{{\"prompt\":{p},\"max_tokens\":5,\"temperature\":0}}"));
    let j = json::parse(&r.text()).unwrap();
    let usage = jmap(&j, "usage").unwrap();
    check(
        r.status == 200
            && usage.get("prompt_tokens").and_then(|v| v.as_i64()) == Some((ctx - 1) as i64)
            && usage.get("completion_tokens").and_then(|v| v.as_i64()) == Some(1),
        "prompt of ctx-2 tokens plus BOS: served, one token of room",
    );
    let _ = tok;
}

#[test]
fn priority_checks_of_agent_defaults_test() {
    use jllm_engine::engine::Priority;
    let Some(tok) = tokenizer() else { return };
    let _ = tok;
    let mut body = indexmap::IndexMap::new();
    body.insert("messages".into(), Value::Array(vec![]));
    check(openai::parse(&body, true, 100).unwrap().priority == Priority::Interactive, "no field: interactive");
    body.insert("priority".into(), Value::Str("background".into()));
    let o = openai::parse(&body, true, 100).unwrap();
    let d = o.decoding(&tokenizer().unwrap());
    check(o.priority == Priority::Background && d.priority == Priority::Background, "\"priority\": \"background\" reaches the engine options");
    let mut via_header = indexmap::IndexMap::new();
    openai::header_priority(&mut via_header, Some("background"));
    check(openai::parse(&via_header, true, 100).unwrap().priority == Priority::Background, "the X-Jllm-Priority header");
    openai::header_priority(&mut body, Some("interactive"));
    check(openai::parse(&body, true, 100).unwrap().priority == Priority::Background, "the body wins over the header");
    body.insert("priority".into(), Value::Str("soon".into()));
    check(openai::parse(&body, true, 100).is_err(), "a bad priority field is a 400");
    body.insert("priority".into(), Value::Long(3));
    check(openai::parse(&body, true, 100).is_err(), "a non-string priority is a 400");
    let d = Decoding::none().with_priority(Priority::Background).with_constraint(None);
    check(d.priority == Priority::Background, "Decoding keeps the priority when the constraint changes");
}

#[test]
fn replay_recorded_transcripts() {
    let Some(tok) = tokenizer() else { return };
    let f = Fixture::start(tok, "qwen3", 1 << 20);
    let Some(text) = require("transcripts/chat.json") else { return };
    let fx = json::parse(&text).unwrap();
    let req = fx.get("request").and_then(|v| v.as_str()).unwrap();
    let r = f.post("/v1/chat/completions", req);
    let mut actual = json::parse(&r.text()).unwrap();
    normalize(&mut actual);
    check(r.status == 200 && json::write(&actual) == json::write(fx.get("response").unwrap()), "replay: chat transcript");
    let Some(text) = require("transcripts/completion.json") else { return };
    let fx = json::parse(&text).unwrap();
    let req = fx.get("request").and_then(|v| v.as_str()).unwrap();
    let r = f.post("/v1/completions", req);
    let mut actual = json::parse(&r.text()).unwrap();
    normalize(&mut actual);
    check(r.status == 200 && json::write(&actual) == json::write(fx.get("response").unwrap()), "replay: completion transcript");
    let Some(text) = require("transcripts/chat_stream.json") else { return };
    let fx = json::parse(&text).unwrap();
    let req = fx.get("request").and_then(|v| v.as_str()).unwrap();
    let r = f.post("/v1/chat/completions", req);
    let mut evs: Vec<Value> = events(&r.text());
    for e in &mut evs {
        normalize_stream_event(e);
    }
    let want: Vec<Value> = fx.list("events").unwrap().clone();
    check(
        r.status == 200
            && json::write(&Value::Array(evs)) == json::write(&Value::Array(want))
            && r.text().ends_with("data: [DONE]\n\n"),
        "replay: chat stream transcript",
    );
}

fn normalize(v: &mut Value) {
    if let Value::Object(m) = v {
        if m.contains_key("id") {
            let s = m.get("id").and_then(|x| x.as_str()).unwrap_or("");
            let prefix = if s.starts_with("chatcmpl-") { "chatcmpl-ID" } else { "cmpl-ID" };
            m.insert("id".into(), Value::Str(prefix.into()));
        }
        if m.contains_key("created") {
            m.insert("created".into(), Value::Long(0));
        }
        if let Some(Value::Object(u)) = m.get_mut("usage") {
            u.insert("prefill_ms".into(), Value::Long(0));
            u.insert("decode_ms".into(), Value::Long(0));
            u.insert("tokens_per_second".into(), Value::Double(0.0));
        }
        for (_, child) in m.iter_mut() {
            normalize(child);
        }
    } else if let Value::Array(a) = v {
        for x in a {
            normalize(x);
        }
    }
}

fn normalize_stream_event(v: &mut Value) {
    normalize(v);
    if let Value::Object(m) = v
        && m.get("object").and_then(|x| x.as_str()) == Some("chat.completion.chunk") {
            m.insert("id".into(), Value::Str("chatcmpl-ID".into()));
            m.insert("created".into(), Value::Long(0));
        }
}


#[test]
fn stop_strings_and_stop_arrays() {
    let Some(tok) = tokenizer() else { return };
    let f = Fixture::start(tok, "qwen3", 1 << 20);
    // a stop string is not returned and ends the choice with finish_reason "stop"
    let r = f.post(
        "/v1/completions",
        "{\"prompt\":\"hi\",\"max_tokens\":5,\"temperature\":0,\"stop\":\"hello\"}",
    );
    let j = json::parse(&r.text()).unwrap();
    let c = jlist(&j, "choices").unwrap().first().unwrap();
    let text = c.get("text").and_then(|v| v.as_str()).unwrap_or("");
    check(
        r.status == 200
            && c.get("finish_reason").and_then(|v| v.as_str()) == Some("stop")
            && !text.contains("hello"),
        &format!("completions stop string: {text:?}"),
    );
    // an array of stop strings; streamed too
    let r = f.post(
        "/v1/chat/completions",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":5,\"temperature\":0,\"stream\":true,\"stop\":[\"zzz\",\"hello\"]}",
    );
    let t = r.text();
    let evs = events(&t);
    let last = evs.last().unwrap();
    let c = jlist(last, "choices").unwrap().first().unwrap();
    check(
        r.status == 200
            && c.get("finish_reason").and_then(|v| v.as_str()) == Some("stop")
            && !t.contains("hello")
            && t.ends_with("data: [DONE]\n\n"),
        "chat stream stop array",
    );
    // stop is parsed from a single string or a list of strings (non-strings become String.valueOf)
    use indexmap::IndexMap;
    let mut b = IndexMap::new();
    b.insert("prompt".to_string(), Value::Str("hi".into()));
    b.insert("max_tokens".to_string(), Value::Long(2));
    b.insert("stop".to_string(), Value::Array(vec![Value::Long(123), Value::Bool(true)]));
    let body = json::write(&Value::Object(b));
    let r = f.post("/v1/completions", &body);
    check(r.status == 200, "stop array with non-string values is a 200");
}
