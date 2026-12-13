//! A mock backend that implements the `Model` / `SlotState` traits of `backend.rs` and exercises every borrow pattern the
//! engine and the schedulers will use: `forward` with and without logits, `forward_all`, `forward_batch` over distinct
//! slots, `forward_mixed` with a prefill chunk plus decode and verification segments, `copy_state_from` between two slots,
//! the greedy pipe that borrows its slot, saving and loading, and slots driven from several threads over one
//! `Arc<dyn Model>`. The "KV cache" of a mock slot is the list of tokens it has seen; the logits after position `p` are a
//! hash of tokens `[0, p]`, so every pass has to put the right tokens in the right slot to produce the right logits.

use jllm_base::{Error, Result, Value};
use jllm_kv::KvSequence;
use jllm_model::backend::*;
use jllm_model::rope::RopePositions;
use std::any::Any;
use std::collections::VecDeque;
use std::io::{Cursor, Read, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

const VOCAB: usize = 16;
const CTX: usize = 64;

/// The logits after the last token of `history`: a hash of the whole history.
fn logits_of(history: &[u32]) -> [f32; VOCAB] {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in history {
        h = (h ^ u64::from(t)).wrapping_mul(0x100000001b3);
    }
    let mut out = [0f32; VOCAB];
    for (v, o) in out.iter_mut().enumerate() {
        *o = ((h.wrapping_add(v as u64 * 7919)).wrapping_mul(0x9E3779B97F4A7C15) >> 40) as f32 / 1000.0;
    }
    out
}

fn argmax(l: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in l.iter().enumerate() {
        if v > l[best] {
            best = i;
        }
    }
    best as u32
}

struct MockSeq {
    len: usize,
}

impl KvSequence for MockSeq {
    fn block_tokens(&self) -> usize {
        16
    }
    fn max_positions(&self) -> usize {
        CTX
    }
    fn length(&self) -> usize {
        self.len
    }
    fn pool_report(&self) -> Value {
        Value::obj([("blockTokens", Value::from(16)), ("length", Value::from(self.len))])
    }
}

struct MockSlot {
    /// The tokens at positions `0..` (the mock KV cache); shared so that a `StateReader` can read it from another thread.
    toks: Arc<RwLock<Vec<u32>>>,
    len: usize,
    custom_rope: bool,
    seq: MockSeq,
    /// The state `checkpoint_state` armed: the length after the first token of the pass.
    armed: Option<usize>,
}

impl SlotState for MockSlot {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
    fn kv_sequence(&self) -> Option<&dyn KvSequence> {
        Some(&self.seq)
    }
    fn rope_positions_custom(&self) -> bool {
        self.custom_rope
    }
    fn state_reader(&self) -> Option<Arc<dyn StateReader>> {
        Some(Arc::new(MockReader { toks: self.toks.clone() }))
    }
}

struct MockReader {
    toks: Arc<RwLock<Vec<u32>>>,
}

impl StateReader for MockReader {
    fn write(&self, n: usize, out: &mut dyn Write) -> Result<()> {
        for t in &self.toks.read().unwrap()[..n] {
            out.write_all(&t.to_le_bytes())?;
        }
        Ok(())
    }
}

struct MockSnapshot(Vec<u32>);

impl StateSnapshot for MockSnapshot {
    fn write(&self, out: &mut dyn Write) -> Result<()> {
        for t in &self.0 {
            out.write_all(&t.to_le_bytes())?;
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

impl MockSlot {
    /// Appends `tokens` at `pos` (positions after them become invalid) and returns the logits after each of them.
    fn feed(&mut self, tokens: &[u32], pos: usize) -> Result<Vec<[f32; VOCAB]>> {
        if pos > self.len || pos + tokens.len() > CTX {
            return Err(Error::invalid(format!("positions {pos}..{} outside the cache (len {}, ctx {CTX})", pos + tokens.len(), self.len)));
        }
        let mut t = self.toks.write().unwrap();
        t.truncate(pos);
        t.extend_from_slice(tokens);
        self.len = t.len();
        self.seq.len = self.len;
        Ok((0..tokens.len()).map(|i| logits_of(&t[..pos + i + 1])).collect())
    }
}

/// The mock model: a device lock around the batch scratch (Java's `BatchGroup`) and counters of the passes.
struct MockModel {
    batch_scratch: Mutex<Vec<u32>>,
    batched_passes: AtomicUsize,
    mixed_passes: AtomicUsize,
}

impl MockModel {
    fn new() -> Arc<MockModel> {
        Arc::new(MockModel { batch_scratch: Mutex::new(Vec::new()), batched_passes: AtomicUsize::new(0), mixed_passes: AtomicUsize::new(0) })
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
        8
    }
    fn new_slot(&self) -> Result<Box<dyn SlotState>> {
        Ok(Box::new(MockSlot { toks: Arc::new(RwLock::new(Vec::new())), len: 0, custom_rope: false, seq: MockSeq { len: 0 }, armed: None }))
    }

    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        if tokens.len() > self.max_batch() {
            return Err(Error::invalid("more tokens than max_batch"));
        }
        let rows = slot_of(slot)?.feed(tokens, pos)?;
        if let (Some(out), Some(last)) = (logits, rows.last()) {
            out[..VOCAB].copy_from_slice(last);
        }
        Ok(())
    }

    fn set_rope_positions(&self, slot: &mut dyn SlotState, _from: usize, p: Option<&RopePositions>) -> Result<bool> {
        slot_of(slot)?.custom_rope = p.is_some();
        Ok(true)
    }

    fn forward_batch(&self, rows: &mut [BatchRow<'_>]) -> Result<bool> {
        // the device lock serializes passes; the batch scratch is the model's own
        let mut scratch = self.batch_scratch.lock().unwrap();
        scratch.clear();
        for r in rows.iter() {
            scratch.push(r.token);
        }
        for (i, r) in rows.iter_mut().enumerate() {
            let out = slot_of(&mut *r.slot)?.feed(&scratch[i..=i], r.pos)?;
            r.logits[..VOCAB].copy_from_slice(&out[0]);
        }
        self.batched_passes.fetch_add(1, Ordering::SeqCst);
        Ok(true)
    }

    fn forward_mixed(&self, segments: &mut [Segment<'_>]) -> Result<bool> {
        let total: usize = segments.iter().map(|s| s.tokens.len()).sum();
        if total > self.max_batch() {
            return Ok(false); // cannot: the caller runs them one by one
        }
        let _device = self.batch_scratch.lock().unwrap();
        for s in segments.iter_mut() {
            let rows = slot_of(&mut *s.slot)?.feed(s.tokens, s.pos)?;
            match &mut s.logits {
                SegmentLogits::None => {}
                SegmentLogits::Last(out) => out[..VOCAB].copy_from_slice(rows.last().unwrap()),
                SegmentLogits::Rows { out, stride } => {
                    for (i, r) in rows.iter().enumerate() {
                        out[i * *stride..i * *stride + VOCAB].copy_from_slice(r);
                    }
                }
            }
        }
        self.mixed_passes.fetch_add(1, Ordering::SeqCst);
        Ok(true)
    }

    fn supports_rollback(&self) -> bool {
        true
    }
    fn checkpoint_state(&self, slot: &mut dyn SlotState) -> Result<()> {
        let s = slot_of(slot)?;
        s.armed = Some(s.len + 1);
        Ok(())
    }
    fn rollback_state(&self, slot: &mut dyn SlotState, keep: usize) -> Result<()> {
        let s = slot_of(slot)?;
        let armed = s.armed.take().ok_or_else(|| Error::invalid("not armed"))?;
        assert_eq!(keep, 1);
        s.toks.write().unwrap().truncate(armed);
        s.len = armed;
        s.seq.len = armed;
        Ok(())
    }

    fn state_format(&self) -> Option<String> {
        Some("mock-u32".into())
    }
    fn can_save_while_serving(&self) -> bool {
        true
    }
    fn save_state(&self, slot: &dyn SlotState, n: usize, out: &mut dyn Write) -> Result<()> {
        MockReader { toks: slot_ref(slot)?.toks.clone() }.write(n, out)
    }
    fn load_state(&self, slot: &mut dyn SlotState, n: usize, input: &mut dyn Read) -> Result<()> {
        let s = slot_of(slot)?;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let mut b = [0u8; 4];
            input.read_exact(&mut b)?;
            v.push(u32::from_le_bytes(b));
        }
        *s.toks.write().unwrap() = v;
        s.len = n;
        s.seq.len = n;
        Ok(())
    }
    fn snapshot_state(&self, slot: &mut dyn SlotState, n: usize) -> Result<Option<Box<dyn StateSnapshot>>> {
        Ok(Some(Box::new(MockSnapshot(slot_of(slot)?.toks.read().unwrap()[..n].to_vec()))))
    }
    fn copy_state_from(&self, dst: &mut dyn SlotState, src: &dyn SlotState, n: usize) -> Result<()> {
        let prefix = slot_ref(src)?.toks.read().unwrap()[..n].to_vec();
        let d = slot_of(dst)?;
        *d.toks.write().unwrap() = prefix;
        d.len = n;
        d.seq.len = n;
        Ok(())
    }

    fn greedy_pipe<'a>(&'a self, slot: &'a mut dyn SlotState, vocab: usize) -> Option<Box<dyn GreedyPipe + 'a>> {
        assert_eq!(vocab, VOCAB);
        Some(Box::new(MockPipe { slot: slot_of(slot).ok()?, queue: VecDeque::new(), last: None }))
    }
}

struct MockPipe<'a> {
    slot: &'a mut MockSlot,
    queue: VecDeque<u32>,
    last: Option<u32>,
}

impl GreedyPipe for MockPipe<'_> {
    fn submit(&mut self, token: Option<u32>, pos: usize) -> Result<()> {
        let t = token.or(self.last).ok_or_else(|| Error::invalid("no step before"))?;
        let rows = self.slot.feed(&[t], pos)?;
        let a = argmax(&rows[0]);
        self.last = Some(a);
        self.queue.push_back(a);
        Ok(())
    }
    fn next(&mut self) -> Result<u32> {
        self.queue.pop_front().ok_or_else(|| Error::invalid("nothing in flight"))
    }
    fn pending(&self) -> usize {
        self.queue.len()
    }
    fn drain(&mut self) -> Result<()> {
        self.queue.clear();
        Ok(())
    }
}

/// A model that implements only the required methods: everything else is the trait's default.
struct MinimalModel;

impl Model for MinimalModel {
    fn name(&self) -> &str {
        "minimal"
    }
    fn context_length(&self) -> usize {
        CTX
    }
    fn max_batch(&self) -> usize {
        4
    }
    fn new_slot(&self) -> Result<Box<dyn SlotState>> {
        MockModel::new().new_slot()
    }
    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        let rows = slot_of(slot)?.feed(tokens, pos)?;
        if let Some(out) = logits {
            out[..VOCAB].copy_from_slice(rows.last().unwrap());
        }
        Ok(())
    }
}

/// The logits a sequence of tokens leaves, computed without any model.
fn expect(history: &[u32]) -> [f32; VOCAB] {
    logits_of(history)
}

// ------------------------------------------------------------------ tests

#[test]
fn forward_with_and_without_logits_and_the_invalidation_of_later_positions() {
    let m = MockModel::new();
    let mut b = Backend::new(m.clone()).unwrap();
    let mut l = [0f32; VOCAB];
    b.forward(&[1, 2, 3], 0, None).unwrap(); // a prefill chunk nobody wants logits for (Java: null)
    assert_eq!(b.kv_sequence().unwrap().length(), 3);
    b.forward(&[4], 3, Some(&mut l)).unwrap();
    assert_eq!(l, expect(&[1, 2, 3, 4]));
    // positions after pos + n are invalid: going back overwrites
    b.forward(&[9], 2, Some(&mut l)).unwrap();
    assert_eq!(l, expect(&[1, 2, 9]));
    assert_eq!(b.kv_sequence().unwrap().length(), 3);
    // a gap is the backend's error
    assert!(b.forward(&[5], 7, None).is_err());
    assert_eq!((b.name(), b.context_length(), b.max_batch()), ("mock", CTX, 8));
}

#[test]
fn forward_all_default_runs_single_token_steps() {
    let m = MockModel::new();
    let mut b = Backend::new(m).unwrap();
    let stride = VOCAB + 3;
    let mut out = vec![-1f32; 4 * stride];
    b.forward_all(&[5, 6, 7, 8], 0, &mut out, stride).unwrap();
    for i in 0..4 {
        assert_eq!(&out[i * stride..i * stride + VOCAB], &expect(&[5, 6, 7, 8][..=i]));
    }
}

#[test]
fn forward_batch_over_distinct_backends_equals_one_by_one() {
    let m = MockModel::new();
    let mut backends: Vec<Backend> = (0..4).map(|_| Backend::new(m.clone()).unwrap()).collect();
    let prompts: [&[u32]; 4] = [&[1, 2], &[3, 4, 5], &[6], &[7, 8, 9, 10]];
    for (b, p) in backends.iter_mut().zip(prompts) {
        b.forward(p, 0, None).unwrap();
    }
    let tokens = [11u32, 12, 13, 14];
    let positions: Vec<usize> = prompts.iter().map(|p| p.len()).collect();
    let mut out = vec![[0f32; VOCAB]; 4];
    {
        // distinct &mut borrows of the members and of the logits rows, all alive at once
        let mut members: Vec<&mut Backend> = backends.iter_mut().collect();
        let mut rows: Vec<&mut [f32]> = out.iter_mut().map(|r| &mut r[..]).collect();
        assert!(Backend::forward_batch(&mut members, &tokens, &positions, &mut rows).unwrap());
    }
    assert_eq!(m.batched_passes.load(Ordering::SeqCst), 1);
    for i in 0..4 {
        let mut h = prompts[i].to_vec();
        h.push(tokens[i]);
        assert_eq!(out[i], expect(&h), "member {i}");
        assert_eq!(backends[i].kv_sequence().unwrap().length(), h.len());
    }
}

#[test]
fn a_member_with_custom_rope_positions_cannot_join_a_batch() {
    let m = MockModel::new();
    let (mut a, mut b) = (Backend::new(m.clone()).unwrap(), Backend::new(m.clone()).unwrap());
    a.forward(&[1], 0, None).unwrap();
    b.forward(&[2], 0, None).unwrap();
    assert!(a.set_rope_positions(0, Some(&RopePositions::new(vec![0], vec![0], vec![0], None, [1, 1, 1], false, 0).unwrap())).unwrap());
    assert!(a.rope_positions_custom() && !b.rope_positions_custom());
    let (mut l1, mut l2) = ([0f32; VOCAB], [0f32; VOCAB]);
    let mut members = [&mut a, &mut b];
    let mut rows: Vec<&mut [f32]> = vec![&mut l1, &mut l2];
    // false, having done nothing: the caller runs them one by one
    assert!(!Backend::forward_batch(&mut members, &[3, 4], &[1, 1], &mut rows).unwrap());
    assert_eq!(m.batched_passes.load(Ordering::SeqCst), 0);
    assert_eq!(a.kv_sequence().unwrap().length(), 1);
    // and slots of two different models never batch together
    let other = Backend::new(MockModel::new()).unwrap();
    let mut c = other;
    c.forward(&[1], 0, None).unwrap();
    b.set_rope_positions(0, None).unwrap();
    let mut members = [&mut b, &mut c];
    let mut l3 = [0f32; VOCAB];
    let mut l4 = [0f32; VOCAB];
    let mut rows: Vec<&mut [f32]> = vec![&mut l3, &mut l4];
    assert!(!Backend::forward_batch(&mut members, &[3, 4], &[1, 1], &mut rows).unwrap());
}

#[test]
fn forward_mixed_a_prefill_chunk_with_decode_and_verification_segments() {
    let m = MockModel::new();
    let mut slots: Vec<Backend> = (0..4).map(|_| Backend::new(m.clone()).unwrap()).collect();
    // slots 1..3 hold earlier history: a decode step each, and a speculative verification of three tokens on slot 3
    for (i, h) in [(1usize, &[1u32, 2][..]), (2, &[3]), (3, &[4, 5, 6])] {
        slots[i].forward(h, 0, None).unwrap();
    }
    let prompt = [20u32, 21, 22]; // slot 0: a prefill chunk that is not the prompt's last: no logits
    let (mut l1, mut l2) = ([0f32; VOCAB], [0f32; VOCAB]);
    let stride = VOCAB + 2;
    let mut verify = vec![0f32; 3 * stride];
    let draft = [30u32, 31, 32];
    let (t1, t2) = ([40u32], [41u32]);
    {
        let mut it = slots.iter_mut();
        let (s0, s1, s2, s3) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
        let mut segs = vec![
            s0.segment(&prompt, 0, SegmentLogits::None),
            s1.segment(&t1, 2, SegmentLogits::Last(&mut l1)),
            s2.segment(&t2, 1, SegmentLogits::Last(&mut l2)),
            // 3 + 1 + 1 + 3 = 8 rows = max_batch
            s3.segment(&draft, 3, SegmentLogits::Rows { out: &mut verify, stride }),
        ];
        assert!(m.forward_mixed(&mut segs).unwrap());
    }
    assert_eq!(m.mixed_passes.load(Ordering::SeqCst), 1);
    assert_eq!(l1, expect(&[1, 2, 40]));
    assert_eq!(l2, expect(&[3, 41]));
    for i in 0..3 {
        let mut h = vec![4u32, 5, 6];
        h.extend_from_slice(&draft[..=i]);
        assert_eq!(&verify[i * stride..i * stride + VOCAB], &expect(&h));
    }
    assert_eq!(slots[0].kv_sequence().unwrap().length(), 3);
    // more rows than max_batch: false, nothing done
    let big = [1u32; 9];
    let mut segs = vec![slots[0].segment(&big, 3, SegmentLogits::None)];
    assert!(!m.forward_mixed(&mut segs).unwrap());
    assert_eq!(m.mixed_passes.load(Ordering::SeqCst), 1);
}

#[test]
fn copy_state_between_two_slots_borrows_one_mutably_and_one_shared() {
    let m = MockModel::new();
    let (mut src, mut dst) = (Backend::new(m.clone()).unwrap(), Backend::new(m.clone()).unwrap());
    src.forward(&[1, 2, 3, 4, 5], 0, None).unwrap();
    dst.copy_state_from(&src, 3).unwrap();
    assert_eq!(dst.kv_sequence().unwrap().length(), 3);
    let (mut a, mut b) = ([0f32; VOCAB], [0f32; VOCAB]);
    dst.forward(&[9], 3, Some(&mut a)).unwrap();
    src.forward(&[9], 3, Some(&mut b)).unwrap();
    assert_eq!(a, b, "the copied prefix gives the same continuation");
    assert_eq!(a, expect(&[1, 2, 3, 9]));
    // slots of different models do not copy
    let stranger = Backend::new(MockModel::new()).unwrap();
    assert!(dst.copy_state_from(&stranger, 0).unwrap_err().to_string().contains("different models"));
}

#[test]
fn save_load_snapshot_and_the_reader_of_another_thread() {
    let m = MockModel::new();
    let mut b = Backend::new(m.clone()).unwrap();
    b.forward(&[1, 2, 3, 4], 0, None).unwrap();
    assert_eq!(m.state_format().as_deref(), Some("mock-u32"));
    let mut bytes = Vec::new();
    b.save_state(4, &mut bytes).unwrap();
    assert_eq!(bytes.len(), 16);
    // a snapshot is frozen: later writes do not change it
    let snap = m.snapshot_state(b.slot_mut(), 4).unwrap().unwrap();
    b.forward(&[99], 2, None).unwrap();
    let mut from_snap = Vec::new();
    snap.write(&mut from_snap).unwrap();
    assert_eq!(from_snap, bytes);
    drop(snap);
    // the detached reader is used from another thread while the owner writes positions >= n
    let reader = b.slot().state_reader().unwrap();
    let t = std::thread::spawn(move || {
        let mut out = Vec::new();
        reader.write(2, &mut out).unwrap();
        out
    });
    b.forward(&[7, 7], 3, None).unwrap();
    assert_eq!(t.join().unwrap(), bytes[..8].to_vec());
    // load into a fresh slot of the model
    let mut c = Backend::new(m.clone()).unwrap();
    c.load_state(4, &mut Cursor::new(bytes.clone())).unwrap();
    let mut l = [0f32; VOCAB];
    c.forward(&[5], 4, Some(&mut l)).unwrap();
    assert_eq!(l, expect(&[1, 2, 3, 4, 5]));
    // the default of the three-argument load: only n == stored
    let mut d = Backend::new(m.clone()).unwrap();
    assert!(m.load_state_prefix(d.slot_mut(), 2, 4, &mut Cursor::new(bytes.clone())).unwrap_err().to_string().contains("cannot load part of a saved cache"));
    m.load_state_prefix(d.slot_mut(), 4, 4, &mut Cursor::new(bytes.clone())).unwrap();
    // skipping, both ways
    let mut cur = Cursor::new(bytes.clone());
    skip_state(&mut cur, 8).unwrap();
    assert_eq!(cur.position(), 8);
    let mut cur = Cursor::new(bytes.clone());
    skip_state_seek(&mut cur, 12).unwrap();
    assert_eq!(cur.position(), 12);
    assert!(skip_state(&mut Cursor::new(vec![0u8; 3]), 5).unwrap_err().to_string().contains("truncated"));
}

#[test]
fn greedy_pipe_borrows_its_slot_and_matches_unpipelined_decoding() {
    let m = MockModel::new();
    let mut plain = Backend::new(m.clone()).unwrap();
    let mut piped = Backend::new(m.clone()).unwrap();
    let prompt = [3u32, 1, 4];
    let mut l = [0f32; VOCAB];
    plain.forward(&prompt, 0, Some(&mut l)).unwrap();
    piped.forward(&prompt, 0, Some(&mut l)).unwrap();
    let mut want = Vec::new();
    let mut next = argmax(&l);
    for i in 0..6 {
        want.push(next);
        plain.forward(&[next], prompt.len() + i, Some(&mut l)).unwrap();
        next = argmax(&l);
    }
    let first = argmax(&l_after(&prompt));
    let mut got = vec![first];
    {
        // while the pipe lives, `piped` is mutably borrowed: no other method can be called (a compile-time rule)
        let mut pipe = piped.greedy_pipe(VOCAB).unwrap();
        pipe.submit(Some(first), prompt.len()).unwrap();
        for i in 1..6 {
            pipe.submit(None, prompt.len() + i).unwrap(); // feeds the argmax of the step before, queued before it was read
        }
        assert_eq!(pipe.pending(), 6);
        for _ in 0..5 {
            got.push(pipe.next().unwrap());
        }
        pipe.drain().unwrap();
        assert_eq!(pipe.pending(), 0);
    }
    assert_eq!(got, want);
    // after the pipe is gone the slot is usable again
    piped.forward(&[1], 0, None).unwrap();
}

fn l_after(h: &[u32]) -> [f32; VOCAB] {
    expect(h)
}

#[test]
fn rollback_and_memory_report() {
    let m = MockModel::new();
    let mut b = Backend::new(m.clone()).unwrap();
    b.forward(&[1, 2], 0, None).unwrap();
    assert!(m.supports_rollback());
    m.checkpoint_state(b.slot_mut()).unwrap();
    b.forward(&[3, 4], 2, None).unwrap(); // a verification pass of two tokens
    m.rollback_state(b.slot_mut(), 1).unwrap(); // the draft (the second) is rejected
    assert_eq!(b.kv_sequence().unwrap().length(), 3);
    let report = b.memory_report().unwrap();
    assert_eq!(report.num("length", -1), 3);
    assert_eq!(report.num("blockTokens", -1), 16);
}

#[test]
fn defaults_of_a_model_that_implements_only_the_required_methods() {
    let m: Arc<dyn Model> = Arc::new(MinimalModel);
    let mut b = Backend::new(m.clone()).unwrap();
    assert!(!m.supports_embeds() && !m.supports_bidirectional_span() && !m.has_mtp() && !m.supports_rollback() && !m.can_save_while_serving());
    assert!(m.supports_prefix_reuse());
    assert_eq!(m.thermal_state(), -1);
    assert_eq!(m.state_format(), None);
    assert!(b.kv_sequence().is_some() && b.memory_report().is_some()); // the default report is the paged pool's, via the slot
    assert!(b.greedy_pipe(VOCAB).is_none());
    // set_rope_positions: true only for "plain"
    assert!(b.set_rope_positions(0, None).unwrap());
    assert!(!b.set_rope_positions(0, Some(&RopePositions::new(vec![], vec![], vec![], None, [1, 1, 1], false, 0).unwrap())).unwrap());
    // checkpoint: the default does nothing and returns n
    assert_eq!(m.checkpoint(b.slot_mut(), &|| vec![1, 2, 3], 3, &|| false).unwrap(), 3);
    // batched passes: false, having done nothing
    let mut l = [0f32; VOCAB];
    let mut rows = vec![BatchRow { slot: b.slot_mut(), token: 1, pos: 0, logits: &mut l }];
    assert!(!m.forward_batch(&mut rows).unwrap());
    assert!(!m.forward_mixed(&mut []).unwrap());
    // the Java UnsupportedOperationException messages
    let msg = |e: Error| e.to_string();
    assert_eq!(msg(b.forward_embeds(&[], 0, 0, None, None).unwrap_err()), "unsupported: minimal cannot run from embeddings");
    assert_eq!(msg(m.enable_mtp(b.slot_mut(), true).unwrap_err()), "unsupported: minimal has no multi-token-prediction head");
    assert_eq!(msg(m.mtp_draft(b.slot_mut(), 1, &mut l).unwrap_err()), "unsupported: minimal has no multi-token-prediction head");
    assert_eq!(msg(m.checkpoint_state(b.slot_mut()).unwrap_err()), "unsupported: minimal cannot checkpoint its state");
    assert_eq!(msg(m.rollback_state(b.slot_mut(), 1).unwrap_err()), "unsupported: minimal cannot roll back its state");
    assert_eq!(msg(b.save_state(0, &mut Vec::new()).unwrap_err()), "unsupported: minimal cannot save its cache");
    assert_eq!(msg(b.load_state(0, &mut Cursor::new(vec![])).unwrap_err()), "unsupported: minimal cannot load a saved cache");
    let other = Backend::new(m.clone()).unwrap();
    assert_eq!(msg(b.copy_state_from(&other, 0).unwrap_err()), "unsupported: minimal cannot copy a cache");
    assert!(m.snapshot_state(b.slot_mut(), 0).unwrap().is_none());
}

#[test]
fn slots_of_one_arc_model_run_on_several_threads() {
    let m = MockModel::new();
    let dynm: Arc<dyn Model> = m.clone();
    let handles: Vec<_> = (0..4u32)
        .map(|k| {
            let model = dynm.clone();
            std::thread::spawn(move || {
                let mut b = Backend::new(model).unwrap();
                let mut hist = vec![k, k + 1];
                let mut l = [0f32; VOCAB];
                b.forward(&hist, 0, None).unwrap();
                for step in 0..20 {
                    let t = (k * 3 + step) % VOCAB as u32;
                    b.forward(&[t], hist.len(), Some(&mut l)).unwrap();
                    hist.push(t);
                    assert_eq!(l, expect(&hist), "thread {k} step {step}");
                }
                hist
            })
        })
        .collect();
    let hists: Vec<Vec<u32>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(hists.iter().all(|h| h.len() == 22));
}

#[test]
fn batched_passes_from_two_threads_are_serialized_by_the_device_lock() {
    let m = MockModel::new();
    let dynm: Arc<dyn Model> = m.clone();
    let handles: Vec<_> = (0..2u32)
        .map(|k| {
            let model = dynm.clone();
            std::thread::spawn(move || {
                let mut members: Vec<Backend> = (0..3).map(|_| Backend::new(model.clone()).unwrap()).collect();
                for b in &mut members {
                    b.forward(&[k], 0, None).unwrap();
                }
                for step in 1..=10usize {
                    let mut out = [[0f32; VOCAB]; 3];
                    let mut refs: Vec<&mut Backend> = members.iter_mut().collect();
                    let mut rows: Vec<&mut [f32]> = out.iter_mut().map(|r| &mut r[..]).collect();
                    assert!(Backend::forward_batch(&mut refs, &[5, 6, 7], &[step, step, step], &mut rows).unwrap());
                    for (i, t) in [5u32, 6, 7].iter().enumerate() {
                        let mut h = vec![k];
                        h.extend((1..step).map(|_| *t));
                        h.push(*t);
                        assert_eq!(out[i], expect(&h));
                    }
                }
            })
        })
        .collect();
    for h in handles {
        h.join().unwrap();
    }
    assert_eq!(m.batched_passes.load(Ordering::SeqCst), 20);
}
