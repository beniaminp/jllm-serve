//! Shared helpers for the W3 console chat/OpenAI/cancellation tests: a deterministic scripted fake model, a running
//! `ConsoleServer` and a small HTTP client/SSE parser.
#![allow(dead_code)]

use jllm_base::{json, Result as BaseResult, Value};
use jllm_engine::engine::Engine;
use jllm_model::backend::{Backend, Model, SlotState};
use jllm_model::Core;
use jllm_server::{ConsoleServer, Options, WebProperties};
use jllm_tokenizer::chat_template::ChatTemplate;
use jllm_tokenizer::Tokenizer;
use std::any::Any;
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

pub fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/server")
}

pub fn tokenizer() -> Option<Arc<Tokenizer>> {
    let p = fixtures().join("tokenizer.json");
    if !p.is_file() {
        eprintln!("SKIPPED: fixture {} not present", p.display());
        return None;
    }
    Some(Arc::new(Tokenizer::load(&p).expect("tiny server tokenizer fixture")))
}

#[derive(Debug)]
pub struct Resp {
    pub status: u16,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
}

impl Resp {
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
    pub fn header(&self, k: &str) -> &str {
        self.headers.get(k).map(String::as_str).unwrap_or("")
    }
    pub fn json(&self) -> Value {
        json::parse(&self.text()).unwrap_or_else(|e| panic!("not JSON ({e}): {}", self.text()))
    }
}

pub struct TestServer {
    pub dir: tempfile::TempDir,
    pub server: Arc<ConsoleServer>,
    pub port: u16,
}

impl TestServer {
    pub fn start(initial_settings: Option<&str>) -> TestServer {
        let dir = tempfile::tempdir().unwrap();
        let props = WebProperties {
            settings_file: dir.path().join("jllm-web.properties").display().to_string(),
            tools_file: dir.path().join("jllm-web-tools.json").display().to_string(),
            kv_cache: false,
            kv_cache_dir: dir.path().join("kv-cache").display().to_string(),
            model_dirs: Vec::new(),
            ..WebProperties::defaults()
        };
        if let Some(text) = initial_settings {
            std::fs::write(&props.settings_file, text).unwrap();
        }
        let server = Arc::new(ConsoleServer::new(props, "127.0.0.1", 0, Options::defaults()).unwrap());
        let port = server.port();
        let s2 = server.clone();
        thread::spawn(move || s2.serve());
        TestServer { dir, server, port }
    }

    pub fn request(&self, method: &str, path: &str, body: Option<&str>, headers: &[(&str, &str)]) -> Resp {
        let mut raw = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
        for (k, v) in headers {
            raw.push_str(&format!("{k}: {v}\r\n"));
        }
        let bytes = body.map(str::as_bytes).unwrap_or(&[]);
        if body.is_some() {
            raw.push_str(&format!("Content-Length: {}\r\n", bytes.len()));
        }
        raw.push_str("\r\n");
        let mut raw = raw.into_bytes();
        raw.extend_from_slice(bytes);
        let mut s = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(60))).unwrap();
        s.write_all(&raw).unwrap();
        s.flush().unwrap();
        read_response(&mut s).unwrap()
    }

    pub fn post_json(&self, path: &str, body: &str) -> Resp {
        self.request("POST", path, Some(body), &[("Content-Type", "application/json")])
    }

    pub fn get(&self, path: &str) -> Resp {
        self.request("GET", path, None, &[])
    }

    pub fn update_setting(&self, key: &str, value: &str) {
        let mut m = indexmap::IndexMap::new();
        m.insert(key.to_string(), value.to_string());
        self.server.settings().update(Some(&m), None).unwrap();
    }

    pub fn reset_setting(&self, key: &str) {
        self.server.settings().update(None, Some(&[key.to_string()])).unwrap();
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.server.close();
    }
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

pub fn read_response(s: &mut TcpStream) -> io::Result<Resp> {
    let status_line = read_line(s)?.ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "closed before status"))?;
    let code: u16 = status_line.split(' ').nth(1).unwrap_or("0").parse().unwrap_or(0);
    let mut headers = HashMap::new();
    while let Some(line) = read_line(s)? {
        if line.is_empty() {
            break;
        }
        if let Some(c) = line.find(':') {
            headers.insert(line[..c].trim().to_lowercase(), line[c + 1..].trim().to_string());
        }
    }
    let mut body = Vec::new();
    if headers.get("transfer-encoding").map(String::as_str) == Some("chunked") {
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
    } else if let Some(len) = headers.get("content-length") {
        let n: usize = len.parse().unwrap_or(0);
        body.resize(n, 0);
        if n > 0 {
            s.read_exact(&mut body)?;
        }
    }
    Ok(Resp { status: code, headers, body })
}

pub fn sse_events(body: &str) -> Vec<Value> {
    let mut out = Vec::new();
    for block in body.split("\n\n") {
        for line in block.lines() {
            if let Some(data) = line.strip_prefix("data: ") {
                if data == "[DONE]" {
                    continue;
                }
                out.push(json::parse(data).unwrap_or_else(|e| panic!("bad SSE JSON ({e}): {data}")));
            }
        }
    }
    out
}

pub struct ScriptSlot {
    generated: usize,
    script: Vec<i32>,
    finished: bool,
}

impl SlotState for ScriptSlot {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// A deterministic model: at the start of every generation it picks a script text from the decoded prompt and emits
/// `tok.encode(script)`, then EOS. Emitting token ids directly makes the generated text independent of greedy
/// tokenizer quirks while still exercising the real engine, sampling and stream splitting.
pub struct ScriptModel {
    pub tok: Arc<Tokenizer>,
    pub vocab: usize,
    pub eos: i32,
    pub ctx: usize,
    pub max_batch: usize,
    pub selector: Arc<dyn Fn(&str) -> String + Send + Sync>,
    pub forwards: AtomicUsize,
}

impl Model for ScriptModel {
    fn name(&self) -> &str {
        "script"
    }
    fn context_length(&self) -> usize {
        self.ctx
    }
    fn max_batch(&self) -> usize {
        self.max_batch
    }
    fn new_slot(&self) -> BaseResult<Box<dyn SlotState>> {
        Ok(Box::new(ScriptSlot { generated: 0, script: Vec::new(), finished: false }))
    }
    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> BaseResult<()> {
        self.forwards.fetch_add(1, Ordering::SeqCst);
        let s = slot.as_any_mut().downcast_mut::<ScriptSlot>().unwrap();
        if pos == 0 || tokens.len() > 1 || s.finished {
            let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
            let prompt = self.tok.decode(&ids);
            let script = (self.selector)(&prompt);
            s.script = self.tok.encode(&script);
            s.generated = 0;
            s.finished = false;
        }
        if let Some(out) = logits {
            out.fill(0.0);
            let id = if s.generated < s.script.len() {
                let id = s.script[s.generated];
                s.generated += 1;
                id
            } else {
                s.finished = true;
                self.eos
            };
            if id >= 0 && (id as usize) < out.len() {
                out[id as usize] = 1.0;
            }
        }
        Ok(())
    }
}

pub fn script_model(
    tok: Arc<Tokenizer>,
    ctx: usize,
    selector: impl Fn(&str) -> String + Send + Sync + 'static,
) -> Arc<ScriptModel> {
    let eos = tok.token_id("<|im_end|>");
    let vocab = tok.vocab_size();
    Arc::new(ScriptModel {
        tok,
        vocab,
        eos,
        ctx,
        max_batch: 4096,
        selector: Arc::new(selector),
        forwards: AtomicUsize::new(0),
    })
}

pub fn engine_for(tok: Arc<Tokenizer>, model: Arc<ScriptModel>, eos: i32) -> Arc<Engine> {
    let core = Core {
        architecture: "qwen3".into(),
        model_type: "qwen3".into(),
        dim: 64,
        layers: 1,
        vocab_size: model.vocab,
        norm_eps: 1e-5,
        tied_embeddings: false,
        bos_token_id: -1,
        eos_token_ids: vec![eos],
        max_positions: model.ctx as i32,
        embed_scale: 1.0,
        final_softcap: 0.0,
        norm_plus_one: false,
        description: String::new(),
    };
    let template = ChatTemplate::for_model_type("qwen3").unwrap();
    Arc::new(
        Engine::builder(Backend::new(model).unwrap(), tok, &core, &[eos])
            .queue_timeout_ms(15_000)
            .template(template)
            .build()
            .unwrap(),
    )
}

pub fn register_model(server: &TestServer, id: &str, tok: &Arc<Tokenizer>, model: Arc<ScriptModel>) -> Arc<Engine> {
    let eos = tok.token_id("<|im_end|>");
    let engine = engine_for(tok.clone(), model, eos);
    server.server.models().register_for_test(id, engine.clone());
    engine
}

/// A model that sleeps `delay_ms` per forward call and always predicts `token` (`CancellationTest.SlowBackend`).
pub struct SlowSlot;
impl SlotState for SlowSlot {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

pub struct SlowModel {
    pub token: i32,
    pub vocab: usize,
    pub ctx: usize,
    pub delay_ms: AtomicI64,
    pub fed: AtomicUsize,
    pub calls: AtomicUsize,
}

impl Model for SlowModel {
    fn name(&self) -> &str {
        "slow-fake"
    }
    fn context_length(&self) -> usize {
        self.ctx
    }
    fn max_batch(&self) -> usize {
        64
    }
    fn new_slot(&self) -> BaseResult<Box<dyn SlotState>> {
        Ok(Box::new(SlowSlot))
    }
    fn forward(&self, _slot: &mut dyn SlotState, tokens: &[u32], _pos: usize, logits: Option<&mut [f32]>) -> BaseResult<()> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let d = self.delay_ms.load(Ordering::SeqCst);
        if d > 0 {
            thread::sleep(Duration::from_millis(d as u64));
        }
        self.fed.fetch_add(tokens.len(), Ordering::SeqCst);
        if let Some(out) = logits {
            out.fill(0.0);
            if self.token >= 0 && (self.token as usize) < out.len() {
                out[self.token as usize] = 1.0;
            }
        }
        Ok(())
    }
}

pub fn slow_model(tok: &Tokenizer, ctx: usize, delay_ms: i64) -> Arc<SlowModel> {
    let token = tok.encode(" hello")[0];
    Arc::new(SlowModel {
        token,
        vocab: tok.vocab_size(),
        ctx,
        delay_ms: AtomicI64::new(delay_ms),
        fed: AtomicUsize::new(0),
        calls: AtomicUsize::new(0),
    })
}

pub fn slow_engine(tok: Arc<Tokenizer>, model: Arc<SlowModel>) -> Arc<Engine> {
    let im_end = tok.token_id("<|im_end|>");
    let core = Core {
        architecture: "qwen3".into(),
        model_type: "qwen3".into(),
        dim: 64,
        layers: 1,
        vocab_size: model.vocab,
        norm_eps: 1e-5,
        tied_embeddings: false,
        bos_token_id: -1,
        eos_token_ids: vec![im_end],
        max_positions: model.ctx as i32,
        embed_scale: 1.0,
        final_softcap: 0.0,
        norm_plus_one: false,
        description: String::new(),
    };
    let template = ChatTemplate::for_model_type("qwen3").unwrap();
    Arc::new(
        Engine::builder(Backend::new(model).unwrap(), tok, &core, &[im_end])
            .queue_timeout_ms(15_000)
            .template(template)
            .build()
            .unwrap(),
    )
}

/// Normalizes volatile fields of a recorded console chat/OpenAI response (same idea as the server transcript
/// replay fixtures): `id` gets a placeholder suffix, `created` becomes 0 and timings zero.
pub fn normalize_transcript(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut out = indexmap::IndexMap::new();
            for (k, val) in m {
                let key = k.as_str();
                let nv = match key {
                    "id" if matches!(val, Value::Str(s) if s.starts_with("chatcmpl-") || s.starts_with("cmpl-")) => {
                        let prefix = if matches!(val, Value::Str(s) if s.starts_with("chatcmpl-")) { "chatcmpl-ID" } else { "cmpl-ID" };
                        Value::Str(prefix.to_string())
                    }
                    "created" => Value::Long(0),
                    "prefill_ms" | "decode_ms" => Value::Long(0),
                    "tokens_per_second" => Value::Double(0.0),
                    _ => normalize_transcript(val),
                };
                out.insert(k.clone(), nv);
            }
            Value::Object(out)
        }
        Value::Array(a) => Value::Array(a.iter().map(normalize_transcript).collect()),
        other => other.clone(),
    }
}

pub fn assert_json_eq(got: &Value, want: &Value, context: &str) {
    assert_eq!(json::write(got), json::write(want), "{context}");
}

pub fn set_kv_disabled(_server: &TestServer) {}
