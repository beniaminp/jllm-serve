//! Shared support for the E9 server integration and soak tests: a deterministic paged fake model whose rows are chained
//! hashes of the tokens fed and whose logits pick safe vocabulary tokens from the row, a multi-slot server fixture on the
//! real `SlotPool` / `BatchGroup` / `KvPool`, and a minimal HTTP/1.1 client.
#![forbid(unsafe_code)]
#![allow(dead_code)]

use jllm_base::{Error, Result, Value, json};
use jllm_engine::engine::batch_group::{BatchGroup, Member, MixedConfig};
use jllm_engine::engine::{Engine, SlotPool};
use jllm_engine::sampling::SamplingParams;
use jllm_kv::testing::RowStorage;
use jllm_kv::{KvPool, KvSequence, PagedSequence};
use jllm_model::backend::{Backend, BatchRow, Model, Segment, SegmentLogits, SlotState};
use jllm_model::Core;
use jllm_server::api::{ApiServer, Options as ApiOptions};
use jllm_server::Options as HttpOptions;
use jllm_tokenizer::chat_template::ChatTemplate;
use jllm_tokenizer::Tokenizer;
use std::any::Any;
use std::collections::HashMap;
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const BLOCK: usize = 16;
const SEED: u64 = 1_469_598_103_934_665_603;

pub fn fixtures() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/server")
}

/// The committed tiny tokenizer (`fixtures/server/tokenizer.json`), or `None` with a SKIPPED message.
pub fn tokenizer() -> Option<Arc<Tokenizer>> {
    let p = fixtures().join("tokenizer.json");
    if !p.is_file() {
        eprintln!("SKIPPED: fixture {} not present", p.display());
        return None;
    }
    Some(Arc::new(Tokenizer::load(&p).expect("fixtures/server/tokenizer.json")))
}

pub fn next_row(prev: u64, tok: u32, pos: usize) -> u64 {
    (prev ^ (u64::from(tok) + 1)).wrapping_mul(1_099_511_628_211).wrapping_add(pos as u64)
}

/// A deterministic paged model: a position's row is the rolling hash of every token up to it, so shared/adopted blocks
/// carry the right values and any sharing, copy-on-write or paused-resume mistake shows as a different token.
pub struct E9Model {
    storage: Arc<RowStorage>,
    pool: Arc<KvPool>,
    ctx: usize,
    vocab: usize,
    safe: Vec<u32>,
    eos: Vec<i32>,
    batch: usize,
    pub delay_ms: AtomicU64,
    pub forwards: AtomicUsize,
    pub batches: AtomicUsize,
    pub mixed_passes: AtomicUsize,
}

impl E9Model {
    pub fn new(tok: &Tokenizer, blocks: usize, batch: usize, delay_ms: u64) -> Arc<E9Model> {
        let storage = Arc::new(RowStorage::new(BLOCK, blocks));
        let pool = KvPool::new(storage.clone(), blocks, "e9-e2e").expect("KV pool");
        let mut safe = Vec::new();
        for s in [" hello", " world", " planet", " answer", " story"] {
            let ids = tok.encode(s);
            if ids.len() == 1 && !safe.contains(&(ids[0] as u32)) {
                safe.push(ids[0] as u32);
            }
        }
        if safe.is_empty() {
            safe.push(tok.encode(" hello")[0] as u32);
        }
        let eos = tok.token_id("<|im_end|>");
        Arc::new(E9Model {
            storage,
            pool,
            ctx: 4096,
            vocab: tok.vocab_size(),
            safe,
            eos: vec![eos],
            batch,
            delay_ms: AtomicU64::new(delay_ms),
            forwards: AtomicUsize::new(0),
            batches: AtomicUsize::new(0),
            mixed_passes: AtomicUsize::new(0),
        })
    }

    pub fn kv_pool(&self) -> &Arc<KvPool> {
        &self.pool
    }

    pub fn core(&self, _tok: &Tokenizer) -> Core {
        Core {
            architecture: "e9".into(),
            model_type: "qwen3".into(),
            dim: 8,
            layers: 1,
            vocab_size: self.vocab,
            norm_eps: 1e-5,
            tied_embeddings: false,
            bos_token_id: -1,
            eos_token_ids: self.eos.clone(),
            max_positions: self.ctx as i32,
            embed_scale: 1.0,
            final_softcap: 0.0,
            norm_plus_one: false,
            description: String::new(),
        }
    }

    fn delay(&self) {
        let d = self.delay_ms.load(Ordering::Relaxed);
        if d > 0 {
            std::thread::sleep(Duration::from_millis(d));
        }
    }

    fn logits(&self, row: u64, pos: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; self.vocab];
        let mut x = row ^ (pos as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let pick = ((x ^ (x >> 31)) as usize) % self.safe.len();
        if let Some(&tok) = self.safe.get(pick)
            && (tok as usize) < self.vocab
        {
            out[tok as usize] = 2.0;
        }
        for &t in &self.eos {
            if t >= 0 && (t as usize) < self.vocab {
                out[t as usize] = -1000.0;
            }
        }
        out
    }

    fn write_logits(&self, out: &mut [f32], row: u64, pos: usize) -> Result<()> {
        if out.len() < self.vocab {
            return Err(Error::invalid(format!("logits slice {} is shorter than vocab {}", out.len(), self.vocab)));
        }
        out[..self.vocab].copy_from_slice(&self.logits(row, pos));
        Ok(())
    }
}

struct E9Slot {
    seq: PagedSequence,
    storage: Arc<RowStorage>,
    ctx: usize,
}

impl E9Slot {
    fn row(&self, pos: usize) -> u64 {
        self.storage.row(self.seq.block(pos / BLOCK), pos % BLOCK)
    }

    fn feed(&mut self, tokens: &[u32], pos: usize) -> Result<Vec<u64>> {
        if pos > self.seq.length() || pos + tokens.len() > self.ctx {
            return Err(Error::invalid(format!(
                "positions {pos}..{} outside the cache (len {}, ctx {})",
                pos + tokens.len(),
                self.seq.length(),
                self.ctx
            )));
        }
        self.seq.begin_write(pos, tokens.len()).map_err(Error::other)?;
        let mut prev = if pos == 0 { SEED } else { self.row(pos - 1) };
        let mut out = Vec::with_capacity(tokens.len());
        for (i, &t) in tokens.iter().enumerate() {
            let p = pos + i;
            prev = next_row(prev, t, p);
            self.storage.set_row(self.seq.block(p / BLOCK), p % BLOCK, prev);
            out.push(prev);
        }
        Ok(out)
    }
}

impl SlotState for E9Slot {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn kv_sequence(&self) -> Option<&dyn KvSequence> {
        Some(&self.seq)
    }
    fn kv_sequence_mut(&mut self) -> Option<&mut dyn KvSequence> {
        Some(&mut self.seq)
    }
}

fn slot_mut(slot: &mut dyn SlotState) -> Result<&mut E9Slot> {
    slot.as_any_mut().downcast_mut::<E9Slot>().ok_or_else(|| Error::invalid("not an E9 slot"))
}

impl Model for E9Model {
    fn name(&self) -> &str {
        "e9-fake"
    }
    fn context_length(&self) -> usize {
        self.ctx
    }
    fn max_batch(&self) -> usize {
        self.batch
    }
    fn supports_prefix_reuse(&self) -> bool {
        true
    }
    fn new_slot(&self) -> Result<Box<dyn SlotState>> {
        Ok(Box::new(E9Slot { seq: self.pool.new_sequence(self.ctx), storage: self.storage.clone(), ctx: self.ctx }))
    }
    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        if tokens.is_empty() || tokens.len() > self.batch {
            return Err(Error::invalid(format!("bad forward of {} tokens (batch {})", tokens.len(), self.batch)));
        }
        self.forwards.fetch_add(1, Ordering::Relaxed);
        self.delay();
        let rows = slot_mut(slot)?.feed(tokens, pos)?;
        if let Some(out) = logits {
            let last = *rows.last().expect("non-empty");
            self.write_logits(out, last, pos + tokens.len() - 1)?;
        }
        Ok(())
    }
    fn forward_all(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, out: &mut [f32], stride: usize) -> Result<()> {
        if stride < self.vocab || out.len() < tokens.len() * stride {
            return Err(Error::invalid("forward_all logits buffer or stride too small"));
        }
        self.forwards.fetch_add(1, Ordering::Relaxed);
        self.delay();
        let rows = slot_mut(slot)?.feed(tokens, pos)?;
        for (i, row) in rows.iter().enumerate() {
            self.write_logits(&mut out[i * stride..], *row, pos + i)?;
        }
        Ok(())
    }
    fn forward_batch(&self, rows: &mut [BatchRow<'_>]) -> Result<bool> {
        if rows.is_empty() || rows.len() > self.batch {
            return Err(Error::invalid(format!("bad batch of {} rows", rows.len())));
        }
        self.batches.fetch_add(1, Ordering::Relaxed);
        self.forwards.fetch_add(1, Ordering::Relaxed);
        self.delay();
        for row in rows.iter_mut() {
            let r = slot_mut(row.slot)?.feed(&[row.token], row.pos)?[0];
            self.write_logits(row.logits, r, row.pos)?;
        }
        Ok(true)
    }
    fn forward_mixed(&self, segments: &mut [Segment<'_>]) -> Result<bool> {
        let total: usize = segments.iter().map(|s| s.tokens.len()).sum();
        if segments.is_empty() || total > self.batch {
            return Err(Error::invalid(format!("bad mixed pass of {total} rows")));
        }
        self.mixed_passes.fetch_add(1, Ordering::Relaxed);
        self.forwards.fetch_add(1, Ordering::Relaxed);
        self.delay();
        for seg in segments.iter_mut() {
            let n = seg.tokens.len();
            let pos = seg.pos;
            let rows = slot_mut(seg.slot)?.feed(seg.tokens, pos)?;
            match &mut seg.logits {
                SegmentLogits::None => {}
                SegmentLogits::Last(out) => self.write_logits(out, rows[n - 1], pos + n - 1)?,
                SegmentLogits::Rows { out, stride } => {
                    let stride = *stride;
                    if stride < self.vocab || out.len() < n * stride {
                        return Err(Error::invalid("mixed rows buffer too small"));
                    }
                    for (i, r) in rows.iter().enumerate() {
                        self.write_logits(&mut out[i * stride..], *r, pos + i)?;
                    }
                }
            }
        }
        Ok(true)
    }
}

/// How one server fixture is built.
pub struct Setup {
    pub slots: usize,
    pub mixed: bool,
    pub max_running: usize,
    pub preempt: bool,
    pub session_max: usize,
    pub age_promote_ms: i64,
    pub queue_timeout_ms: u64,
    pub delay_ms: u64,
    pub blocks: usize,
    pub batch: usize,
    pub speculate: bool,
    pub read_timeout_ms: u32,
    pub write_timeout_ms: u32,
}

impl Setup {
    pub fn slots(slots: usize) -> Setup {
        Setup {
            slots,
            mixed: false,
            max_running: 0,
            preempt: true,
            session_max: 0,
            age_promote_ms: 10_000,
            queue_timeout_ms: 5_000,
            delay_ms: 2,
            blocks: 256,
            batch: 64,
            speculate: false,
            read_timeout_ms: 5_000,
            write_timeout_ms: 1_000,
        }
    }
    pub fn mixed(slots: usize) -> Setup {
        Setup { mixed: true, ..Setup::slots(slots) }
    }
}

pub struct ServerFixture {
    pub tok: Arc<Tokenizer>,
    pub model: Arc<E9Model>,
    pub engines: Vec<Arc<Engine>>,
    pub pool: Arc<SlotPool>,
    pub server: Arc<ApiServer>,
    pub group: BatchGroup,
    pub members: Vec<Member>,
    serve: Option<JoinHandle<()>>,
}

impl ServerFixture {
    pub fn start(tok: Arc<Tokenizer>, cfg: Setup) -> ServerFixture {
        let model = E9Model::new(&tok, cfg.blocks, cfg.batch, cfg.delay_ms);
        let group = BatchGroup::with_timing(true, 20_000_000, 2_000);
        if cfg.mixed {
            group.enable_mixed(MixedConfig { budget: 0, reserve: 0, min_chunk: 16, age_promote: 10_000 * 1_000_000, background_cap: 0 });
        }
        let eos = tok.token_id("<|im_end|>");
        let core = model.core(&tok);
        let template = ChatTemplate::for_model_type("qwen3").unwrap();
        let mut engines = Vec::new();
        let mut members = Vec::new();
        for _ in 0..cfg.slots {
            let backend = Backend::new(model.clone()).unwrap();
            let member = group.join(backend);
            let engine = Engine::builder(member.clone(), tok.clone(), &core, &[eos])
                .queue_timeout_ms(cfg.queue_timeout_ms)
                .template(template.clone())
                .build()
                .expect("engine");
            if cfg.speculate {
                let spec = jllm_engine::engine::SpeculatorConfig::new(jllm_engine::engine::SpeculatorMode::Ngram, 4, 3, 1, 4096).unwrap();
                assert!(
                    engine
                        .enable_speculation_with(
                            spec,
                            None,
                            jllm_engine::engine::SpeculatorOptions { adaptive_ngram: false, adaptive_draft: false, debug: false }
                        )
                        .unwrap(),
                    "speculation enabled"
                );
            }
            engines.push(Arc::new(engine));
            members.push(member);
        }
        let mixed_cfg = cfg.mixed.then_some(jllm_engine::engine::admission::Config {
            max_running: cfg.max_running,
            preempt: cfg.preempt,
            session_max: cfg.session_max,
            age_promote: cfg.age_promote_ms * 1_000_000,
        });
        let pool = Arc::new(SlotPool::new(engines.clone(), mixed_cfg, None, "e9-server").expect("slot pool"));
        let http = HttpOptions::new(cfg.read_timeout_ms as i32, cfg.write_timeout_ms as i32, 128, 64 * 1024, None).unwrap();
        let server = Arc::new(
            ApiServer::on_slots(
                Some(pool.clone()),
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
            .expect("api server"),
        );
        let s = server.clone();
        let serve = std::thread::Builder::new().name("e9-http".into()).spawn(move || s.serve()).expect("serve thread");
        ServerFixture { tok, model, engines, pool, server, group, members, serve: Some(serve) }
    }

    pub fn port(&self) -> u16 {
        self.server.port()
    }

    pub fn close(mut self) {
        self.shutdown();
    }

    fn shutdown(&mut self) {
        self.server.close();
        self.pool.stop();
        if let Some(h) = self.serve.take() {
            let _ = h.join();
        }
    }
}

impl Drop for ServerFixture {
    fn drop(&mut self) {
        self.shutdown();
    }
}

// ------------------------------------------------------------------ HTTP client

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
        self.headers.get(&k.to_lowercase()).map(String::as_str).unwrap_or("")
    }
    pub fn json(&self) -> Value {
        json::parse(&self.text()).unwrap_or_else(|e| panic!("bad JSON response ({}): {e}\n{}", self.status, self.text()))
    }
}

pub fn request_bytes(method: &str, path: &str, body: Option<&str>, headers: &[(&str, &str)]) -> Vec<u8> {
    let mut sb = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    for (k, v) in headers {
        sb.push_str(&format!("{k}: {v}\r\n"));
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

pub fn connect(port: u16) -> io::Result<TcpStream> {
    let s = TcpStream::connect(("127.0.0.1", port))?;
    s.set_read_timeout(Some(Duration::from_secs(30)))?;
    s.set_write_timeout(Some(Duration::from_secs(30)))?;
    Ok(s)
}

pub fn read_line(s: &mut TcpStream) -> io::Result<Option<String>> {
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

pub fn read_headers(s: &mut TcpStream) -> io::Result<Resp> {
    let status_line = read_line(s)?.ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "closed before status"))?;
    let status: u16 = status_line.split(' ').nth(1).unwrap_or("0").parse().unwrap_or(0);
    let mut headers = HashMap::new();
    while let Some(line) = read_line(s)? {
        if line.is_empty() {
            break;
        }
        if let Some(c) = line.find(':') {
            headers.insert(line[..c].trim().to_lowercase(), line[c + 1..].trim().to_string());
        }
    }
    Ok(Resp { status, headers, body: Vec::new() })
}

pub fn read_response(s: &mut TcpStream) -> io::Result<Resp> {
    let mut h = read_headers(s)?;
    if h.headers.get("transfer-encoding").map(String::as_str) == Some("chunked") {
        loop {
            let size_line = read_line(s)?.unwrap_or_default();
            let n = usize::from_str_radix(size_line.trim().split(';').next().unwrap_or("0"), 16).unwrap_or(0);
            if n == 0 {
                // trailers up to the empty line
                while let Some(l) = read_line(s)? {
                    if l.is_empty() {
                        break;
                    }
                }
                break;
            }
            let mut chunk = vec![0u8; n];
            s.read_exact(&mut chunk)?;
            h.body.extend_from_slice(&chunk);
            let _ = read_line(s)?;
        }
    } else {
        let n: usize = h.headers.get("content-length").and_then(|v| v.parse().ok()).unwrap_or(0);
        h.body.resize(n, 0);
        if n > 0 {
            s.read_exact(&mut h.body)?;
        }
    }
    Ok(h)
}

pub fn exchange(port: u16, raw: &[u8]) -> io::Result<Resp> {
    let mut s = connect(port)?;
    s.write_all(raw)?;
    s.flush()?;
    read_response(&mut s)
}

pub fn post(port: u16, path: &str, body: &str) -> Resp {
    exchange(port, &request_bytes("POST", path, Some(body), &[("Content-Type", "application/json")]))
        .unwrap_or_else(|e| panic!("POST {path}: {e}"))
}

pub fn post_with_headers(port: u16, path: &str, body: &str, headers: &[(&str, &str)]) -> Resp {
    let mut all = vec![("Content-Type", "application/json")];
    all.extend_from_slice(headers);
    exchange(port, &request_bytes("POST", path, Some(body), &all)).unwrap_or_else(|e| panic!("POST {path}: {e}"))
}

pub fn get(port: u16, path: &str) -> Resp {
    exchange(port, &request_bytes("GET", path, None, &[])).unwrap_or_else(|e| panic!("GET {path}: {e}"))
}

pub fn wait_until(what: &str, ms: u64, mut f: impl FnMut() -> bool) {
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed() < Duration::from_millis(ms), "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Parses a JSON body into the content text of a non-stream chat or completion response.
pub fn answer_text(chat: bool, v: &Value) -> String {
    let choice = v.get("choices").and_then(Value::as_array).and_then(|a| a.first()).expect("choices[0]");
    if chat {
        choice
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .unwrap_or("")
            .to_string()
    } else {
        choice.get("text").and_then(|t| t.as_str()).unwrap_or("").to_string()
    }
}

pub fn error_message(v: &Value) -> Option<&str> {
    v.get("error").and_then(|e| e.get("message")).and_then(|m| m.as_str())
}

pub fn error_code(v: &Value) -> Option<&str> {
    v.get("error").and_then(|e| e.get("code")).and_then(|c| c.as_str())
}

/// Shuts a raw connection silently (a client that disappears).
pub fn disconnect(s: TcpStream) {
    let _ = s.shutdown(Shutdown::Both);
    drop(s);
}

/// Extracts all SSE `data: {...}` JSON events from a streamed response body.
pub fn events(body: &str) -> Vec<Value> {
    body.split("\n\n")
        .filter_map(|e| e.strip_prefix("data: "))
        .filter(|e| *e != "[DONE]")
        .map(|e| json::parse(e).unwrap_or_else(|err| panic!("bad SSE JSON {e:?}: {err}")))
        .collect()
}

/// Drains a reader with a bounded timeout thread (used by disconnect tests to avoid hanging on a dropped socket).
pub fn drain_after_disconnect(mut s: TcpStream, ms: u64) {
    let _ = s.set_read_timeout(Some(Duration::from_millis(ms)));
    let mut buf = [0u8; 8192];
    let _ = s.read(&mut buf);
}
