//! A deterministic mock `Model` for the engine tests (the pattern of `jllm-model/tests/mock_backend.rs`).
//!
//! The "KV row" of a position is the rolling hash of the tokens up to it, so a row depends on the whole prefix and every
//! mistake in reuse, adoption or copying shows up as a wrong logit. The logits after a position are a function of its row
//! (`Mode::Hash`) or scripted: `script[(pos + 1 - script_start) % len]` is the argmax (`Mode::Script`), so stop strings
//! and constraints can be tested with known output. The cache is flat (a vector of rows) or paged (a real `PagedSequence`
//! over `jllm_kv::testing::RowStorage`, so the prefix tree, adoption and publishing are the real ones).
#![allow(dead_code)]

use jllm_base::{Error, Result, Value};
use jllm_engine::engine::Priority;
use jllm_kv::testing::RowStorage;
use jllm_kv::{KvPool, KvSequence, PagedSequence};
use jllm_model::backend::*;
use jllm_model::rope::RopePositions;
use jllm_model::Core;
use jllm_tokenizer::Tokenizer;
use std::any::Any;
use std::collections::VecDeque;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

pub const VOCAB: usize = 285; // <unk> <eos> a..z ' ' <0x00>..<0xFF>
pub const EOS: i32 = 1;
pub const CTX: usize = 1024;
pub const BLOCK: usize = 16;

/// A tiny byte-fallback tokenizer: ids 2..=27 are `a`..`z`, 28 is a space, 29 + b is the byte `b`.
pub fn tokenizer() -> Arc<Tokenizer> {
    let mut vocab = String::from("\"<unk>\":0,\"<eos>\":1");
    for (i, c) in ('a'..='z').enumerate() {
        vocab.push_str(&format!(",\"{c}\":{}", 2 + i));
    }
    vocab.push_str(",\" \":28");
    for b in 0..256 {
        vocab.push_str(&format!(",\"<0x{b:02X}>\":{}", 29 + b));
    }
    let json = format!(
        r#"{{"model":{{"type":"BPE","unk_token":"<unk>","byte_fallback":true,"vocab":{{{vocab}}},"merges":[]}},
        "added_tokens":[{{"id":1,"content":"<eos>","special":true}}],
        "decoder":{{"type":"Sequence","decoders":[{{"type":"ByteFallback"}},{{"type":"Fuse"}}]}}}}"#
    );
    Arc::new(Tokenizer::from_json(&json, None).expect("the test tokenizer"))
}

pub fn byte_token(b: u8) -> i32 {
    29 + i32::from(b)
}

/// The tokens that spell `s` in bytes.
pub fn byte_tokens(s: &str) -> Vec<i32> {
    s.bytes().map(byte_token).collect()
}

pub fn core() -> Core {
    Core {
        architecture: "mock".into(),
        model_type: "qwen3".into(),
        dim: 8,
        layers: 1,
        vocab_size: VOCAB,
        norm_eps: 1e-5,
        tied_embeddings: false,
        bos_token_id: -1,
        eos_token_ids: vec![EOS],
        max_positions: CTX as i32,
        embed_scale: 1.0,
        final_softcap: 0.0,
        norm_plus_one: false,
        description: String::new(),
    }
}

#[derive(Clone)]
pub enum Mode {
    Hash,
    Script(Vec<u32>),
}

const SEED: u64 = 1469598103934665603;

pub fn next_row(prev: u64, tok: u32, pos: usize) -> u64 {
    (prev ^ (u64::from(tok) + 1)).wrapping_mul(1099511628211).wrapping_add(pos as u64)
}

/// The rows of a whole token sequence.
pub fn rows_of(tokens: &[i32]) -> Vec<u64> {
    let mut h = SEED;
    tokens
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            h = next_row(h, t as u32, i);
            h
        })
        .collect()
}

pub fn logits_from(mode: &Mode, start: usize, row: u64, pos: usize) -> Vec<f32> {
    let mut out = vec![0f32; VOCAB];
    match mode {
        Mode::Hash => {
            for (v, o) in out.iter_mut().enumerate() {
                *o = ((row.wrapping_add(v as u64 * 7919)).wrapping_mul(0x9E3779B97F4A7C15) >> 40) as f32 / 1000.0;
            }
        }
        Mode::Script(s) => out[s[(pos + 1).saturating_sub(start) % s.len()] as usize] = 10.0,
    }
    out
}

pub fn argmax(l: &[f32]) -> i32 {
    let mut best = 0;
    for (i, &v) in l.iter().enumerate() {
        if v > l[best] {
            best = i;
        }
    }
    best as i32
}

/// The greedy continuation of `prompt` under `Mode::Hash`, computed without any engine: the oracle of the tests.
pub fn greedy_oracle(prompt: &[i32], n: usize) -> Vec<i32> {
    let mut toks = prompt.to_vec();
    let mut rows = rows_of(&toks);
    let mut out = Vec::new();
    for _ in 0..n {
        let pos = toks.len() - 1;
        let t = argmax(&logits_from(&Mode::Hash, 0, rows[pos], pos));
        if t == EOS {
            break;
        }
        out.push(t);
        let prev = *rows.last().unwrap();
        rows.push(next_row(prev, t as u32, toks.len()));
        toks.push(t);
    }
    out
}

/// One call of `forward` / `forward_all` / `forward_embeds`, as the mock saw it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Call {
    pub kind: &'static str,
    pub pos: usize,
    pub n: usize,
    pub wants_logits: bool,
}

pub struct MockModel {
    pub mode: Mutex<Mode>,
    pub script_start: AtomicUsize,
    pub batch: usize,
    pub calls: Mutex<Vec<Call>>,
    pub priorities: Mutex<Vec<Priority>>,
    /// A paged cache: the pool and its storage.
    pub pool: Option<(Arc<KvPool>, Arc<RowStorage>)>,
    pub pipe: bool,
    pub partial_load: bool,
    pub embeds: bool,
    /// When >= 0, `checkpoint` pretends the cache lost everything after this many positions (once).
    pub lose_after: AtomicI64,
    pub checkpoints: AtomicUsize,
    pub reader: bool,
    pub copies: AtomicUsize,
    /// A gate the tests close to hold a forward pass (the engine stays busy).
    pub hold: AtomicBool,
    /// When false, calls and priorities are not recorded (long soak runs, where the logs would grow without bound).
    pub record: bool,
    /// Artificial time per `forward` / `forward_all` / batched-pass log call (`0` = instant): lets a generation stay in
    /// flight while concurrent requests arrive. Waiters on `hold` do not count as this delay.
    pub delay_ms: AtomicU64,
    /// `supports_prefix_reuse`: false behaves like a recurrent state (Mamba).
    pub reuse: bool,
    /// Whether `forward_batch` / `forward_mixed` implement a shared pass (false: return `Ok(false)`, the caller's fallback).
    pub forward_batch_ok: bool,
    pub forward_mixed_ok: bool,
}

impl MockModel {
    pub fn new(mode: Mode) -> MockModel {
        MockModel {
            mode: Mutex::new(mode),
            script_start: AtomicUsize::new(0),
            batch: 8,
            calls: Mutex::new(Vec::new()),
            priorities: Mutex::new(Vec::new()),
            pool: None,
            pipe: false,
            partial_load: true,
            embeds: false,
            lose_after: AtomicI64::new(-1),
            checkpoints: AtomicUsize::new(0),
            reader: true,
            copies: AtomicUsize::new(0),
            hold: AtomicBool::new(false),
            record: true,
            delay_ms: AtomicU64::new(0),
            reuse: true,
            forward_batch_ok: true,
            forward_mixed_ok: true,
        }
    }

    /// A model whose slots page their cache in a pool of `blocks` blocks of [`BLOCK`] positions.
    pub fn paged(mode: Mode, blocks: usize) -> MockModel {
        let storage = Arc::new(RowStorage::new(BLOCK, blocks));
        let pool = KvPool::new(storage.clone(), blocks, "mock").expect("pool");
        let mut m = MockModel::new(mode);
        m.pool = Some((pool, storage));
        m
    }

    pub fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap().clone()
    }

    pub fn clear_calls(&self) {
        self.calls.lock().unwrap().clear();
    }

    fn log(&self, kind: &'static str, pos: usize, n: usize, wants_logits: bool) {
        if self.record {
            self.calls.lock().unwrap().push(Call { kind, pos, n, wants_logits });
            self.priorities.lock().unwrap().push(Priority::current());
        }
        while self.hold.load(Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let delay = self.delay_ms.load(Ordering::Relaxed);
        if delay > 0 {
            std::thread::sleep(std::time::Duration::from_millis(delay));
        }
    }
}

enum Cache {
    Flat(Arc<RwLock<Vec<u64>>>),
    Paged(PagedSequence, Arc<RowStorage>),
}

pub struct MockSlot {
    cache: Cache,
    custom_rope: bool,
}

impl MockSlot {
    pub fn len(&self) -> usize {
        match &self.cache {
            Cache::Flat(r) => r.read().unwrap().len(),
            Cache::Paged(s, _) => s.length(),
        }
    }

    fn row(&self, p: usize) -> u64 {
        match &self.cache {
            Cache::Flat(r) => r.read().unwrap()[p],
            Cache::Paged(s, st) => st.row(s.block(p / BLOCK), p % BLOCK),
        }
    }

    pub fn rows(&self, n: usize) -> Vec<u64> {
        (0..n).map(|p| self.row(p)).collect()
    }

    /// Appends `tokens` at `pos` (later positions become invalid); returns the row after each.
    fn feed(&mut self, tokens: &[u32], pos: usize) -> Result<Vec<u64>> {
        if pos > self.len() || pos + tokens.len() > CTX {
            return Err(Error::invalid(format!("positions {pos}..{} outside the cache (len {})", pos + tokens.len(), self.len())));
        }
        let mut prev = if pos == 0 { SEED } else { self.row(pos - 1) };
        let mut out = Vec::with_capacity(tokens.len());
        match &mut self.cache {
            Cache::Flat(r) => {
                let mut r = r.write().unwrap();
                r.truncate(pos);
                for (i, &t) in tokens.iter().enumerate() {
                    prev = next_row(prev, t, pos + i);
                    r.push(prev);
                    out.push(prev);
                }
            }
            Cache::Paged(s, st) => {
                s.begin_write(pos, tokens.len()).map_err(Error::other)?;
                for (i, &t) in tokens.iter().enumerate() {
                    prev = next_row(prev, t, pos + i);
                    let p = pos + i;
                    st.set_row(s.block(p / BLOCK), p % BLOCK, prev);
                    out.push(prev);
                }
            }
        }
        Ok(out)
    }

    fn truncate(&mut self, n: usize) {
        match &mut self.cache {
            Cache::Flat(r) => r.write().unwrap().truncate(n),
            Cache::Paged(s, _) => s.truncate(n),
        }
    }
}

impl SlotState for MockSlot {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn kv_sequence(&self) -> Option<&dyn KvSequence> {
        match &self.cache {
            Cache::Paged(s, _) => Some(s),
            Cache::Flat(_) => None,
        }
    }
    fn kv_sequence_mut(&mut self) -> Option<&mut dyn KvSequence> {
        match &mut self.cache {
            Cache::Paged(s, _) => Some(s),
            Cache::Flat(_) => None,
        }
    }
    fn rope_positions_custom(&self) -> bool {
        self.custom_rope
    }
    fn state_reader(&self) -> Option<Arc<dyn StateReader>> {
        match &self.cache {
            Cache::Flat(r) => Some(Arc::new(MockReader(r.clone()))),
            Cache::Paged(..) => None,
        }
    }
}

struct MockReader(Arc<RwLock<Vec<u64>>>);

impl StateReader for MockReader {
    fn write(&self, n: usize, out: &mut dyn Write) -> Result<()> {
        for r in &self.0.read().unwrap()[..n] {
            out.write_all(&r.to_le_bytes())?;
        }
        Ok(())
    }
}

struct MockSnapshot(Vec<u64>);

impl StateSnapshot for MockSnapshot {
    fn write(&self, out: &mut dyn Write) -> Result<()> {
        for r in &self.0 {
            out.write_all(&r.to_le_bytes())?;
        }
        Ok(())
    }
}

fn slot_of(s: &mut dyn SlotState) -> Result<&mut MockSlot> {
    s.as_any_mut().downcast_mut::<MockSlot>().ok_or_else(|| Error::invalid("not a slot of the mock model"))
}

fn slot_ref(s: &dyn SlotState) -> Result<&MockSlot> {
    s.as_any().downcast_ref::<MockSlot>().ok_or_else(|| Error::invalid("not a slot of the mock model"))
}

/// The pipe of the mock: each step's argmax goes to a queue.
struct MockPipeState {
    results: VecDeque<u32>,
}

struct MockPipe<'a> {
    model: &'a MockModel,
    slot: &'a mut MockSlot,
    results: VecDeque<u32>,
}

impl GreedyPipe for MockPipe<'_> {
    fn submit(&mut self, token: Option<u32>, pos: usize) -> Result<()> {
        let t = match token {
            Some(t) => t,
            None => *self.results.back().ok_or_else(|| Error::invalid("no step to take the argmax of"))?,
        };
        let row = self.slot.feed(&[t], pos)?[0];
        self.model.log("pipe", pos, 1, true);
        let l = logits_from(&self.model.mode.lock().unwrap(), self.model.script_start.load(Ordering::SeqCst), row, pos);
        self.results.push_back(argmax(&l) as u32);
        Ok(())
    }
    fn next(&mut self) -> Result<u32> {
        self.results.pop_front().ok_or_else(|| Error::invalid("no pipelined step"))
    }
    fn pending(&self) -> usize {
        self.results.len()
    }
    fn drain(&mut self) -> Result<()> {
        self.results.clear();
        Ok(())
    }
}

impl Model for MockModel {
    fn name(&self) -> &str {
        "mock"
    }
    fn context_length(&self) -> usize {
        CTX
    }
    fn max_batch(&self) -> usize {
        self.batch
    }
    fn supports_prefix_reuse(&self) -> bool {
        self.reuse
    }
    fn new_slot(&self) -> Result<Box<dyn SlotState>> {
        let cache = match &self.pool {
            Some((pool, st)) => Cache::Paged(pool.new_sequence(CTX), st.clone()),
            None => Cache::Flat(Arc::new(RwLock::new(Vec::new()))),
        };
        Ok(Box::new(MockSlot { cache, custom_rope: false }))
    }

    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        if tokens.len() > self.batch {
            return Err(Error::invalid("more tokens than max_batch"));
        }
        self.log("forward", pos, tokens.len(), logits.is_some());
        let s = slot_of(slot)?;
        let rows = s.feed(tokens, pos)?;
        if let (Some(out), Some(&last)) = (logits, rows.last()) {
            let l = logits_from(&self.mode.lock().unwrap(), self.script_start.load(Ordering::SeqCst), last, pos + tokens.len() - 1);
            out[..VOCAB].copy_from_slice(&l);
        }
        Ok(())
    }

    fn forward_all(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, out: &mut [f32], stride: usize) -> Result<()> {
        self.log("forward_all", pos, tokens.len(), true);
        let rows = slot_of(slot)?.feed(tokens, pos)?;
        for (i, r) in rows.iter().enumerate() {
            let l = logits_from(&self.mode.lock().unwrap(), self.script_start.load(Ordering::SeqCst), *r, pos + i);
            out[i * stride..i * stride + VOCAB].copy_from_slice(&l);
        }
        Ok(())
    }

    fn forward_batch(&self, rows: &mut [BatchRow<'_>]) -> Result<bool> {
        if !self.forward_batch_ok {
            return Ok(false);
        }
        if rows.is_empty() || rows.len() > self.batch {
            return Err(Error::invalid(format!("a batch of {} rows does not fit {}", rows.len(), self.batch)));
        }
        self.log("forward_batch", rows[0].pos, rows.len(), true);
        let mode = self.mode.lock().unwrap().clone();
        let start = self.script_start.load(Ordering::SeqCst);
        for row in rows.iter_mut() {
            let r = slot_of(row.slot)?.feed(&[row.token], row.pos)?[0];
            let l = logits_from(&mode, start, r, row.pos);
            row.logits[..VOCAB].copy_from_slice(&l);
        }
        Ok(true)
    }

    fn forward_mixed(&self, segments: &mut [Segment<'_>]) -> Result<bool> {
        if !self.forward_mixed_ok {
            return Ok(false);
        }
        let total: usize = segments.iter().map(|s| s.tokens.len()).sum();
        if segments.is_empty() || total > self.batch {
            return Err(Error::invalid(format!("a mixed pass of {total} rows does not fit {}", self.batch)));
        }
        let first_pos = segments[0].pos;
        self.log("forward_mixed", first_pos, total, true);
        let mode = self.mode.lock().unwrap().clone();
        let start = self.script_start.load(Ordering::SeqCst);
        for seg in segments.iter_mut() {
            let n = seg.tokens.len();
            let pos = seg.pos;
            let rows = slot_of(seg.slot)?.feed(seg.tokens, pos)?;
            match &mut seg.logits {
                SegmentLogits::None => {}
                SegmentLogits::Last(out) => {
                    let l = logits_from(&mode, start, rows[n - 1], pos + n - 1);
                    out[..VOCAB].copy_from_slice(&l);
                }
                SegmentLogits::Rows { out, stride } => {
                    let stride = *stride;
                    for (i, r) in rows.iter().enumerate() {
                        let l = logits_from(&mode, start, *r, pos + i);
                        out[i * stride..i * stride + VOCAB].copy_from_slice(&l);
                    }
                }
            }
        }
        Ok(true)
    }

    fn supports_embeds(&self) -> bool {
        self.embeds
    }

    /// An embedding row stands for the token `embeds[0]` of its row (the tests put a picture id there).
    fn forward_embeds(&self, slot: &mut dyn SlotState, embeds: &[f32], n: usize, pos: usize, _ds: Option<&[&[f32]]>, logits: Option<&mut [f32]>) -> Result<()> {
        self.log("embeds", pos, n, logits.is_some());
        let dim = embeds.len() / n.max(1);
        let _ = dim;
        let toks: Vec<u32> = (0..n).map(|i| embeds[i * (embeds.len() / n)] as u32 + 100_000).collect();
        let rows = slot_of(slot)?.feed(&toks, pos)?;
        if let (Some(out), Some(&last)) = (logits, rows.last()) {
            let l = logits_from(&self.mode.lock().unwrap(), self.script_start.load(Ordering::SeqCst), last, pos + n - 1);
            out[..VOCAB].copy_from_slice(&l);
        }
        Ok(())
    }

    fn set_rope_positions(&self, slot: &mut dyn SlotState, _from: usize, p: Option<&RopePositions>) -> Result<bool> {
        slot_of(slot)?.custom_rope = p.is_some();
        Ok(true)
    }

    fn checkpoint(&self, slot: &mut dyn SlotState, _tokens: &dyn Fn() -> Vec<u32>, n: usize, _c: &dyn Fn() -> bool) -> Result<usize> {
        self.checkpoints.fetch_add(1, Ordering::SeqCst);
        let lose = self.lose_after.load(Ordering::SeqCst);
        if lose >= 0 && (lose as usize) < n {
            self.lose_after.store(-1, Ordering::SeqCst);
            slot_of(slot)?.truncate(lose as usize);
            return Ok(lose as usize);
        }
        Ok(n)
    }

    fn state_format(&self) -> Option<String> {
        Some("mock rows=u64".into())
    }

    fn save_state(&self, slot: &dyn SlotState, n: usize, out: &mut dyn Write) -> Result<()> {
        for r in slot_ref(slot)?.rows(n) {
            out.write_all(&r.to_le_bytes())?;
        }
        Ok(())
    }

    fn load_state(&self, slot: &mut dyn SlotState, n: usize, input: &mut dyn Read) -> Result<()> {
        let s = slot_of(slot)?;
        let mut rows = Vec::with_capacity(n);
        let mut b = [0u8; 8];
        for _ in 0..n {
            input.read_exact(&mut b)?;
            rows.push(u64::from_le_bytes(b));
        }
        s.truncate(0);
        match &mut s.cache {
            Cache::Flat(r) => *r.write().unwrap() = rows,
            Cache::Paged(seq, st) => {
                seq.begin_write(0, n).map_err(Error::other)?;
                for (p, v) in rows.iter().enumerate() {
                    st.set_row(seq.block(p / BLOCK), p % BLOCK, *v);
                }
            }
        }
        Ok(())
    }

    fn load_state_prefix(&self, slot: &mut dyn SlotState, n: usize, stored: usize, input: &mut dyn Read) -> Result<()> {
        if n != stored && !self.partial_load {
            return Err(Error::Unsupported("mock cannot load part of a saved cache".into()));
        }
        self.load_state(slot, n, input)?;
        skip_state(input, (stored - n) as u64 * 8)
    }

    fn can_save_while_serving(&self) -> bool {
        self.reader && self.pool.is_none()
    }

    fn snapshot_state(&self, slot: &mut dyn SlotState, n: usize) -> Result<Option<Box<dyn StateSnapshot>>> {
        if self.pool.is_none() {
            return Ok(None);
        }
        Ok(Some(Box::new(MockSnapshot(slot_ref(slot)?.rows(n)))))
    }

    fn copy_state_from(&self, dst: &mut dyn SlotState, src: &dyn SlotState, n: usize) -> Result<()> {
        self.copies.fetch_add(1, Ordering::SeqCst);
        let rows = slot_ref(src)?.rows(n);
        let d = slot_of(dst)?;
        d.truncate(0);
        match &mut d.cache {
            Cache::Flat(r) => *r.write().unwrap() = rows,
            Cache::Paged(seq, st) => {
                seq.begin_write(0, n).map_err(Error::other)?;
                for (p, v) in rows.iter().enumerate() {
                    st.set_row(seq.block(p / BLOCK), p % BLOCK, *v);
                }
            }
        }
        Ok(())
    }

    fn greedy_pipe<'a>(&'a self, slot: &'a mut dyn SlotState, _vocab: usize) -> Option<Box<dyn GreedyPipe + 'a>> {
        if !self.pipe {
            return None;
        }
        let slot = slot_of(slot).ok()?;
        Some(Box::new(MockPipe { model: self, slot, results: VecDeque::new() }))
    }

    fn greedy_pipe_state(&self, _vocab: usize) -> Option<Box<dyn Any>> {
        if !self.pipe {
            return None;
        }
        Some(Box::new(MockPipeState { results: VecDeque::new() }))
    }

    fn greedy_pipe_submit(&self, slot: &mut dyn SlotState, state: &mut dyn Any, token: Option<u32>, pos: usize) -> Result<()> {
        let st = state.downcast_mut::<MockPipeState>().ok_or_else(|| Error::invalid("not a mock pipe"))?;
        let slot = slot_of(slot)?;
        let t = match token {
            Some(t) => t,
            None => *st.results.back().ok_or_else(|| Error::invalid("no step to take the argmax of"))?,
        };
        let row = slot.feed(&[t], pos)?[0];
        self.log("pipe", pos, 1, true);
        let l = logits_from(&self.mode.lock().unwrap(), self.script_start.load(Ordering::SeqCst), row, pos);
        st.results.push_back(argmax(&l) as u32);
        Ok(())
    }

    fn greedy_pipe_next(&self, state: &mut dyn Any) -> Result<u32> {
        let st = state.downcast_mut::<MockPipeState>().ok_or_else(|| Error::invalid("not a mock pipe"))?;
        st.results.pop_front().ok_or_else(|| Error::invalid("no pipelined step"))
    }

    fn greedy_pipe_pending(&self, state: &dyn Any) -> usize {
        state.downcast_ref::<MockPipeState>().map_or(0, |s| s.results.len())
    }

    fn greedy_pipe_drain(&self, state: &mut dyn Any) -> Result<()> {
        let st = state.downcast_mut::<MockPipeState>().ok_or_else(|| Error::invalid("not a mock pipe"))?;
        st.results.clear();
        Ok(())
    }

    fn memory_report(&self, _slot: &dyn SlotState) -> Option<Value> {
        None
    }
}

pub fn engine_with(model: Arc<MockModel>, queue_timeout_ms: u64, clock: Option<Arc<dyn jllm_engine::engine::Clock>>) -> jllm_engine::engine::Engine {
    let backend = Backend::new(model).unwrap();
    engine_from_backend(backend, queue_timeout_ms, clock)
}

pub fn engine_from_backend(backend: impl Into<jllm_engine::engine::SlotBackend>, queue_timeout_ms: u64, clock: Option<Arc<dyn jllm_engine::engine::Clock>>) -> jllm_engine::engine::Engine {
    let mut b = jllm_engine::engine::Engine::builder(backend, tokenizer(), &core(), &[EOS]).queue_timeout_ms(queue_timeout_ms);
    if let Some(c) = clock {
        b = b.clock(c);
    }
    b.build().unwrap()
}

pub fn engine(model: &Arc<MockModel>) -> jllm_engine::engine::Engine {
    engine_with(model.clone(), 0, None)
}

pub fn greedy(max_tokens: i32) -> jllm_engine::sampling::SamplingParams {
    jllm_engine::sampling::SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, max_tokens, vec![]).unwrap()
}

pub const NEVER: &dyn Fn() -> bool = &|| false;
