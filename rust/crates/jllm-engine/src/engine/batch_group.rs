//! Port of `engine/BatchGroup.java` (work package E3) and the `SlotBackend` adapter the engine uses for the Java
//! `Backend` façade.
//!
//! Batched decoding across the slots of one model: a single-token `forward` (a decode step) queues a [`Step`]; the first
//! thread to take the group's device lock becomes the leader, waits up to `WINDOW_NANOS` for the other slots that are
//! generating, runs every queued step in one [`Model::forward_batch`] pass and hands each step its logits. In mixed mode
//! ([`BatchGroup::enable_mixed`]) prefill chunks and verification runs queue too, and the leader forms one pass with
//! [`PassPlanner`] and [`Model::forward_mixed`].
//!
//! Rust shape: Java's `BatchGroup.Member` is a `Backend` wrapper whose inner backend is shared with the leader thread. In
//! safe Rust that inner backend lives behind a `Mutex<Backend>`; [`SlotBackend`] is the small façade the engine owns
//! (plain `Backend` or [`Member`]) and every call takes the member's mutex for the duration of the operation. A step
//! copies its logits into a buffer owned by the step and the submitting thread copies them back into its caller's slice,
//! so no borrowed buffer crosses threads and no `unsafe` is needed.
//!
//! Differences from Java: `ReentrantLock` becomes `parking_lot::ReentrantMutex`; interrupt handling disappears (no
//! interrupt in Rust, the 50 ms wait for cancellation is kept); the CPU thread pool is no longer stored here (the Rust
//! CPU model owns its pool, docs/04 §4.7); `Member::greedy_pipe` returns `None` because a pipe borrowing the slot mutably
//! cannot be returned through a mutex (pipelined decoding is used with plain backends).
#![forbid(unsafe_code)]

use super::pause::PauseControl;
use super::planner::{self, Kind as PlanKind};
use super::priority::Priority;
use jllm_base::{Error, Result, Value};
use jllm_kv::{KvPool, PagedSequence};
use jllm_model::backend::{
    Backend, BatchRow, GreedyPipe, Model, Segment, SegmentLogits, SlotState, StateReader, StateSnapshot,
};
use jllm_model::rope::RopePositions;
use parking_lot::{Condvar, Mutex, MutexGuard, ReentrantMutex, ReentrantMutexGuard};
use std::cell::RefCell;
use std::any::Any;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// Java `BatchGroup.WINDOW_NANOS` (`jllm.engine.batchWindowMicros`, default 2000 µs).
pub const DEFAULT_WINDOW_NANOS: i64 = 2_000 * 1_000;
/// Java `BatchGroup.BACKGROUND_MAX_WAIT_MS` (`jllm.engine.backgroundMaxWaitMs`, default 2000 ms).
pub const DEFAULT_BACKGROUND_MAX_WAIT_MS: i64 = 2_000;
const ACTIVE_NANOS: i64 = 200_000_000;

fn env_long(primary: &str, fallback: &str, default: i64) -> i64 {
    for name in [primary, fallback] {
        if let Ok(v) = std::env::var(name) {
            if let Ok(n) = v.trim().parse::<i64>() {
                return n;
            }
        }
    }
    default
}

/// A monotonic clock with an arbitrary origin, like Java's `System.nanoTime()`.
fn now_nanos() -> i64 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    BASE.get_or_init(Instant::now).elapsed().as_nanos().min(i64::MAX as u128) as i64
}

/// `BatchGroup.MixedConfig` (the fields are the Java record's, in the same order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixedConfig {
    /// Most rows in a pass (0 = everything the backend's buffers hold).
    pub budget: i32,
    /// Rows the backend's buffers hold beyond `backend.batch`, for the riders of a full chunk.
    pub reserve: i32,
    /// A chunk is trimmed to the leftover budget only down to this many rows.
    pub min_chunk: i32,
    /// Nanoseconds of waiting that lift an item one priority class (0 = no aging).
    pub age_promote: i64,
    /// Rows of a background chunk while an interactive stream rides the pass (0 = no cap).
    pub background_cap: i32,
}

#[derive(Default)]
struct GroupState {
    members: Vec<Arc<MemberShared>>,
    pending: Vec<Arc<Step>>,
    batches: i64,
    batched_steps: i64,
    mixed: Option<MixedConfig>,
    mixed_passes: i64,
    rider_rows: i64,
    trimmed_chunks: i64,
    verify_runs: i64,
}

struct GroupInner {
    device: ReentrantMutex<()>,
    priority_order: bool,
    interactive_waiting: AtomicUsize,
    window_nanos: i64,
    background_max_wait_ms: i64,
    state: Mutex<GroupState>,
    cv: Condvar,
}

fn group_key(g: &GroupInner) -> usize {
    g as *const GroupInner as usize
}

thread_local! {
    /// Group identities whose device lock the calling thread currently holds (Java `device.isHeldByCurrentThread()`).
    static HELD_GROUPS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

fn held_by_current(key: usize) -> bool {
    HELD_GROUPS.with(|h| h.borrow().contains(&key))
}

fn mark_held(key: usize) {
    HELD_GROUPS.with(|h| h.borrow_mut().push(key));
}

fn unmark_held(key: usize) {
    HELD_GROUPS.with(|h| {
        let mut v = h.borrow_mut();
        if let Some(i) = v.iter().rposition(|&x| x == key) {
            v.remove(i);
        }
    });
}

/// The device lock held; releasing it wakes waiters on the group's condition variable (Java `device.unlock();
/// synchronized (BatchGroup.this) { notifyAll(); }`).
struct DeviceGuard<'a> {
    guard: Option<ReentrantMutexGuard<'a, ()>>,
    group: &'a GroupInner,
    key: usize,
}

impl<'a> DeviceGuard<'a> {
    fn new(group: &'a GroupInner, guard: ReentrantMutexGuard<'a, ()>) -> DeviceGuard<'a> {
        let key = group_key(group);
        mark_held(key);
        DeviceGuard { guard: Some(guard), group, key }
    }
}

impl Drop for DeviceGuard<'_> {
    fn drop(&mut self) {
        self.guard.take(); // unlock first
        unmark_held(self.key);
        let _g = self.group.state.lock();
        self.group.cv.notify_all();
    }
}

/// A snapshot of a `jllm_base::Error` that can be handed to every step of a failed batch (Java rethrows the same
/// exception object to each waiting thread; Rust errors are not `Clone`).
#[derive(Clone, Debug)]
enum ErrorSnap {
    Invalid(String),
    Json(String),
    Io(std::io::ErrorKind, String),
    Format(String),
    Unsupported(String),
    Other(String),
}

impl From<&Error> for ErrorSnap {
    fn from(e: &Error) -> ErrorSnap {
        match e {
            Error::InvalidArgument(m) => ErrorSnap::Invalid(m.clone()),
            Error::Json(m) => ErrorSnap::Json(m.clone()),
            Error::Io(io) => ErrorSnap::Io(io.kind(), io.to_string()),
            Error::Format(m) => ErrorSnap::Format(m.clone()),
            Error::Unsupported(m) => ErrorSnap::Unsupported(m.clone()),
            Error::Other(o) => ErrorSnap::Other(o.to_string()),
            _ => ErrorSnap::Other(e.to_string()),
        }
    }
}

impl ErrorSnap {
    fn restore(&self) -> Error {
        match self {
            ErrorSnap::Invalid(m) => Error::invalid(m.clone()),
            ErrorSnap::Json(m) => Error::Json(m.clone()),
            ErrorSnap::Io(kind, m) => Error::Io(std::io::Error::new(*kind, m.clone())),
            ErrorSnap::Format(m) => Error::format(m.clone()),
            ErrorSnap::Unsupported(m) => Error::Unsupported(m.clone()),
            ErrorSnap::Other(m) => Error::invalid(m.clone()),
        }
    }
}

struct StepProgress {
    ran: usize,
    done: bool,
    error: Option<ErrorSnap>,
}

/// One forward call waiting for a pass (Java `BatchGroup.Step`).
struct Step {
    member: Arc<MemberShared>,
    tokens: Vec<u32>,
    off: usize,
    n: usize,
    pos: usize,
    stride: usize,
    has_logits: bool,
    logits: Mutex<Vec<f32>>,
    enqueued: i64,
    priority: Priority,
    rank: i32,
    progress: Mutex<StepProgress>,
}

impl Step {
    fn kind(&self) -> PlanKind {
        if self.stride > 0 {
            PlanKind::Verify
        } else if self.n == 1 && self.has_logits {
            PlanKind::Decode
        } else {
            PlanKind::Chunk
        }
    }

    fn ran(&self) -> usize {
        self.progress.lock().ran
    }

    fn done(&self) -> bool {
        self.progress.lock().done
    }
}

struct MemberShared {
    group: Arc<GroupInner>,
    /// The slot's own backend. Held across an operation of this member or of a leader pass.
    inner: Mutex<Backend>,
    model: Arc<dyn Model>,
    reserve: usize,
    last_decode: AtomicI64,
    pause_requested: AtomicBool,
    paused: AtomicBool,
    /// Last known "the paged sequence can suspend": readable while a pass holds the inner backend mutex.
    suspendable_hint: AtomicBool,
}

impl MemberShared {
    fn raw_batch(&self) -> usize {
        self.model.max_batch()
    }

    fn member_batch(&self) -> usize {
        self.model.max_batch().saturating_sub(self.reserve)
    }

    fn pause_requested(&self) -> bool {
        self.pause_requested.load(Ordering::Acquire)
    }

    fn paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    fn with_device<R>(&self, f: impl FnOnce() -> R) -> R {
        let _g = self.group.lock_device();
        f()
    }
}

/// Java `BatchGroup.Member`: one slot's backend in the group. Cloneable handle; the member leaves its group when the
/// last handle is dropped (Java `Member.close`, which also frees the inner slot when no step holds it).
pub struct Member {
    shared: Arc<MemberShared>,
    _registration: Arc<MemberRegistration>,
}

impl Clone for Member {
    fn clone(&self) -> Member {
        Member { shared: self.shared.clone(), _registration: self._registration.clone() }
    }
}

struct MemberRegistration {
    group: Arc<GroupInner>,
    shared: Arc<MemberShared>,
}

impl Drop for MemberRegistration {
    fn drop(&mut self) {
        let mut st = self.group.state.lock();
        st.members.retain(|m| !Arc::ptr_eq(m, &self.shared));
        self.group.cv.notify_all();
    }
}

impl Member {
    /// The group this slot decodes with.
    pub fn group(&self) -> BatchGroup {
        BatchGroup { inner: self.shared.group.clone() }
    }

    /// Whether the generation on this slot is waiting, paused, right now.
    pub fn paused(&self) -> bool {
        self.shared.paused()
    }

    pub fn pause_requested(&self) -> bool {
        self.shared.pause_requested()
    }

    /// The number of blocks the slot's paged cache holds right now (0: flat cache or none). Tests and logs use it where
    /// Java reads `member.kvSequence().blocks()`.
    pub fn paged_blocks(&self) -> usize {
        let g = self.shared.inner.lock();
        g.slot().kv_sequence().and_then(|s| s.as_paged()).map_or(0, |p| p.blocks())
    }

    /// The slot's inner backend for a short operation (the Rust counterpart of `Member.inner()`, which cannot hand out a
    /// reference across threads).
    pub fn with_inner<R>(&self, f: impl FnOnce(&mut Backend) -> R) -> R {
        let mut g = self.shared.inner.lock();
        f(&mut g)
    }
}

impl PauseControl for Member {
    fn request_pause(&self) -> bool {
        request_pause(&self.shared)
    }
    fn await_paused(&self, ms: u64) -> bool {
        await_paused(&self.shared, ms)
    }
    fn resume(&self) {
        resume_member(&self.shared)
    }
}

impl PauseControl for MemberShared {
    fn request_pause(&self) -> bool {
        request_pause(self)
    }
    fn await_paused(&self, ms: u64) -> bool {
        await_paused(self, ms)
    }
    fn resume(&self) {
        resume_member(self)
    }
}

fn request_pause(m: &MemberShared) -> bool {
    if !m.group.is_mixed() {
        return false;
    }
    // Java reads `inner.kvSequence()` without the device lock. Try-lock here (a pass holds the mutex for its duration);
    // during a pass the hint from the previous check / join is used.
    let suspendable = match m.inner.try_lock() {
        Some(g) => {
            let s = g.slot().kv_sequence().and_then(|s| s.as_paged()).is_some_and(|p| p.suspendable());
            m.suspendable_hint.store(s, Ordering::Release);
            s
        }
        None => m.suspendable_hint.load(Ordering::Acquire),
    };
    if !suspendable {
        return false;
    }
    m.pause_requested.store(true, Ordering::Release);
    true
}

fn await_paused(m: &MemberShared, millis: u64) -> bool {
    let end = Instant::now() + Duration::from_millis(millis);
    let mut st = m.group.state.lock();
    while !m.paused() && m.pause_requested() {
        let now = Instant::now();
        if now >= end {
            break;
        }
        let left = end - now;
        // Java waits Math.max(1, left / 1_000_000) ms; a tiny floor keeps a 0-ms timeout from spinning forever here.
        let wait = left.max(Duration::from_millis(1));
        m.group.cv.wait_for(&mut st, wait);
    }
    m.paused()
}

fn resume_member(m: &MemberShared) {
    let _st = m.group.state.lock();
    m.pause_requested.store(false, Ordering::Release);
    m.group.cv.notify_all();
}

/// The engine's backend: a plain [`Backend`] or a member of a [`BatchGroup`] (Java `new Engine(member, ...)` against
/// `new Engine(backend, ...)`).
pub enum SlotBackend {
    Plain(Backend),
    Member(Member),
}

impl From<Backend> for SlotBackend {
    fn from(b: Backend) -> Self {
        SlotBackend::Plain(b)
    }
}

impl From<Member> for SlotBackend {
    fn from(m: Member) -> Self {
        SlotBackend::Member(m)
    }
}

impl SlotBackend {
    pub fn model(&self) -> &Arc<dyn Model> {
        match self {
            SlotBackend::Plain(b) => b.model(),
            SlotBackend::Member(m) => &m.shared.model,
        }
    }

    pub fn name(&self) -> &str {
        self.model().name()
    }

    pub fn context_length(&self) -> usize {
        self.model().context_length()
    }

    pub fn max_batch(&self) -> usize {
        match self {
            SlotBackend::Plain(b) => b.max_batch(),
            SlotBackend::Member(m) => m.shared.member_batch(),
        }
    }

    pub fn is_member(&self) -> bool {
        matches!(self, SlotBackend::Member(_))
    }


    /// The pause protocol of a member, if this backend is one.
    pub fn pause_control(&self) -> Option<Arc<dyn PauseControl>> {
        match self {
            SlotBackend::Plain(_) => None,
            SlotBackend::Member(m) => Some(m.shared.clone()),
        }
    }

    pub fn with_slot_mut<R>(&mut self, f: impl FnOnce(&mut dyn SlotState) -> R) -> R {
        match self {
            SlotBackend::Plain(b) => f(b.slot_mut()),
            SlotBackend::Member(m) => {
                let mut g = m.shared.inner.lock();
                f(g.slot_mut())
            }
        }
    }

    pub fn with_slot<R>(&self, f: impl FnOnce(&dyn SlotState) -> R) -> R {
        match self {
            SlotBackend::Plain(b) => f(b.slot()),
            SlotBackend::Member(m) => {
                let g = m.shared.inner.lock();
                f(g.slot())
            }
        }
    }

    pub fn is_paged(&self) -> bool {
        match self {
            SlotBackend::Plain(b) => b.kv_sequence().is_some(),
            SlotBackend::Member(m) => {
                let g = m.shared.inner.lock();
                g.kv_sequence().is_some()
            }
        }
    }

    pub fn paged_pool(&self) -> Option<Arc<KvPool>> {
        match self {
            SlotBackend::Plain(b) => b.kv_sequence().and_then(|s| s.as_paged()).map(|p| p.pool().clone()),
            SlotBackend::Member(m) => {
                let g = m.shared.inner.lock();
                g.kv_sequence().and_then(|s| s.as_paged()).map(|p| p.pool().clone())
            }
        }
    }

    pub fn paged<R>(&mut self, f: impl FnOnce(Option<&mut PagedSequence>) -> R) -> R {
        match self {
            SlotBackend::Plain(b) => {
                let ps = b.slot_mut().kv_sequence_mut().and_then(|s| s.as_paged_mut());
                f(ps)
            }
            SlotBackend::Member(m) => {
                let mut g = m.shared.inner.lock();
                let ps = g.slot_mut().kv_sequence_mut().and_then(|s| s.as_paged_mut());
                f(ps)
            }
        }
    }

    pub fn paged_ref<R>(&self, f: impl FnOnce(Option<&PagedSequence>) -> R) -> R {
        match self {
            SlotBackend::Plain(b) => {
                let ps = b.kv_sequence().and_then(|s| s.as_paged());
                f(ps)
            }
            SlotBackend::Member(m) => {
                let g = m.shared.inner.lock();
                let ps = g.kv_sequence().and_then(|s| s.as_paged());
                f(ps)
            }
        }
    }

    pub fn forward(&mut self, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        match self {
            SlotBackend::Plain(b) => b.forward(tokens, pos, logits),
            SlotBackend::Member(m) => member_forward(&m.shared, tokens, pos, logits),
        }
    }

    pub fn forward_all(&mut self, tokens: &[u32], pos: usize, logits_out: &mut [f32], stride: usize) -> Result<()> {
        match self {
            SlotBackend::Plain(b) => b.forward_all(tokens, pos, logits_out, stride),
            SlotBackend::Member(m) => member_forward_all(&m.shared, tokens, pos, logits_out, stride),
        }
    }

    pub fn supports_embeds(&self) -> bool {
        self.model().supports_embeds()
    }

    pub fn forward_embeds(&mut self, embeds: &[f32], n: usize, pos: usize, deepstack: Option<&[&[f32]]>, logits: Option<&mut [f32]>) -> Result<()> {
        match self {
            SlotBackend::Plain(b) => b.forward_embeds(embeds, n, pos, deepstack, logits),
            SlotBackend::Member(m) => m.shared.with_device(|| {
                let mut g = m.shared.inner.lock();
                g.forward_embeds(embeds, n, pos, deepstack, logits)
            }),
        }
    }

    pub fn supports_bidirectional_span(&self) -> bool {
        self.model().supports_bidirectional_span()
    }

    pub fn forward_embeds_bidirectional(&mut self, embeds: &[f32], n: usize, pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        match self {
            SlotBackend::Plain(b) => {
                let model = b.model().clone();
                model.forward_embeds_bidirectional(b.slot_mut(), embeds, n, pos, logits)
            }
            SlotBackend::Member(m) => m.shared.with_device(|| {
                let mut g = m.shared.inner.lock();
                let model = g.model().clone();
                model.forward_embeds_bidirectional(g.slot_mut(), embeds, n, pos, logits)
            }),
        }
    }

    pub fn set_rope_positions(&mut self, from: usize, p: Option<&RopePositions>) -> Result<bool> {
        match self {
            SlotBackend::Plain(b) => b.set_rope_positions(from, p),
            SlotBackend::Member(m) => m.shared.with_device(|| {
                let mut g = m.shared.inner.lock();
                g.set_rope_positions(from, p)
            }),
        }
    }

    pub fn rope_positions_custom(&self) -> bool {
        match self {
            SlotBackend::Plain(b) => b.rope_positions_custom(),
            SlotBackend::Member(m) => {
                let g = m.shared.inner.lock();
                g.rope_positions_custom()
            }
        }
    }

    pub fn supports_prefix_reuse(&self) -> bool {
        self.model().supports_prefix_reuse()
    }

    pub fn has_mtp(&self) -> bool {
        self.model().has_mtp()
    }

    pub fn enable_mtp(&mut self, on: bool) -> Result<()> {
        match self {
            SlotBackend::Plain(b) => {
                let model = b.model().clone();
                model.enable_mtp(b.slot_mut(), on)
            }
            SlotBackend::Member(m) => m.shared.with_device(|| {
                let mut g = m.shared.inner.lock();
                let model = g.model().clone();
                model.enable_mtp(g.slot_mut(), on)
            }),
        }
    }

    pub fn mtp_ready(&self) -> bool {
        self.with_slot(|s| s.mtp_ready())
    }

    pub fn mtp_draft(&mut self, token: u32, logits: &mut [f32]) -> Result<()> {
        match self {
            SlotBackend::Plain(b) => {
                let model = b.model().clone();
                model.mtp_draft(b.slot_mut(), token, logits)
            }
            SlotBackend::Member(m) => m.shared.with_device(|| {
                let mut g = m.shared.inner.lock();
                let model = g.model().clone();
                model.mtp_draft(g.slot_mut(), token, logits)
            }),
        }
    }

    pub fn supports_rollback(&self) -> bool {
        self.model().supports_rollback()
    }

    pub fn checkpoint_state(&mut self) -> Result<()> {
        match self {
            SlotBackend::Plain(b) => {
                let model = b.model().clone();
                model.checkpoint_state(b.slot_mut())
            }
            SlotBackend::Member(m) => m.shared.with_device(|| {
                let mut g = m.shared.inner.lock();
                let model = g.model().clone();
                model.checkpoint_state(g.slot_mut())
            }),
        }
    }

    pub fn rollback_state(&mut self, keep: usize) -> Result<()> {
        match self {
            SlotBackend::Plain(b) => {
                let model = b.model().clone();
                model.rollback_state(b.slot_mut(), keep)
            }
            SlotBackend::Member(m) => m.shared.with_device(|| {
                let mut g = m.shared.inner.lock();
                let model = g.model().clone();
                model.rollback_state(g.slot_mut(), keep)
            }),
        }
    }

    pub fn thermal_state(&self) -> i32 {
        self.model().thermal_state()
    }

    pub fn state_format(&self) -> Option<String> {
        self.model().state_format()
    }

    pub fn checkpoint(&mut self, tokens: &dyn Fn() -> Vec<u32>, n: usize, cancelled: &dyn Fn() -> bool) -> Result<usize> {
        match self {
            SlotBackend::Plain(b) => {
                let model = b.model().clone();
                Ok(model.checkpoint(b.slot_mut(), tokens, n, cancelled)?)
            }
            SlotBackend::Member(m) => Ok(member_checkpoint(&m.shared, tokens, n, cancelled)?),
        }
    }

    pub fn save_state(&self, n: usize, out: &mut dyn Write) -> Result<()> {
        match self {
            SlotBackend::Plain(b) => b.save_state(n, out),
            SlotBackend::Member(m) => m.shared.with_device(|| {
                let g = m.shared.inner.lock();
                g.save_state(n, out)
            }),
        }
    }

    pub fn load_state(&mut self, n: usize, input: &mut dyn Read) -> Result<()> {
        match self {
            SlotBackend::Plain(b) => b.load_state(n, input),
            SlotBackend::Member(m) => m.shared.with_device(|| {
                let mut g = m.shared.inner.lock();
                g.load_state(n, input)
            }),
        }
    }

    pub fn load_state_prefix(&mut self, n: usize, stored: usize, input: &mut dyn Read) -> Result<()> {
        match self {
            SlotBackend::Plain(b) => {
                let model = b.model().clone();
                Ok(model.load_state_prefix(b.slot_mut(), n, stored, input)?)
            }
            SlotBackend::Member(m) => m.shared.with_device(|| {
                let mut g = m.shared.inner.lock();
                let model = g.model().clone();
                model.load_state_prefix(g.slot_mut(), n, stored, input)
            }),
        }
    }

    pub fn snapshot_state(&mut self, n: usize) -> Result<Option<Box<dyn StateSnapshot>>> {
        match self {
            SlotBackend::Plain(b) => {
                let model = b.model().clone();
                Ok(model.snapshot_state(b.slot_mut(), n)?)
            }
            SlotBackend::Member(m) => m.shared.with_device(|| {
                let mut g = m.shared.inner.lock();
                let model = g.model().clone();
                model.snapshot_state(g.slot_mut(), n)
            }),
        }
    }

    pub fn state_reader(&self) -> Option<Arc<dyn StateReader>> {
        self.with_slot(|s| s.state_reader())
    }

    pub fn copy_state_from(&mut self, other: &mut SlotBackend, n: usize) -> Result<()> {
        match (self, other) {
            (SlotBackend::Plain(a), SlotBackend::Plain(b)) => a.copy_state_from(b, n),
            (SlotBackend::Member(a), SlotBackend::Plain(b)) => {
                let mut ga = a.shared.inner.lock();
                ga.copy_state_from(b, n)
            }
            (SlotBackend::Plain(a), SlotBackend::Member(b)) => {
                let gb = b.shared.inner.lock();
                a.copy_state_from(&gb, n)
            }
            (SlotBackend::Member(a), SlotBackend::Member(b)) => {
                if Arc::ptr_eq(&a.shared, &b.shared) {
                    return Err(Error::invalid("copy_state_from: the same slot"));
                }
                // Lock the two member backends in address order so two concurrent prefix copies cannot deadlock.
                let a_low = (Arc::as_ptr(&a.shared) as usize) < (Arc::as_ptr(&b.shared) as usize);
                if a_low {
                    let mut ga = a.shared.inner.lock();
                    let gb = b.shared.inner.lock();
                    ga.copy_state_from(&gb, n)
                } else {
                    let gb = b.shared.inner.lock();
                    let mut ga = a.shared.inner.lock();
                    ga.copy_state_from(&gb, n)
                }
            }
        }
    }

    pub fn greedy_pipe<'a>(&'a mut self, vocab: usize) -> Option<Box<dyn GreedyPipe + 'a>> {
        match self {
            SlotBackend::Plain(b) => b.greedy_pipe(vocab),
            // Java `BatchGroup.Member.greedyPipe`: the inner pipe while the slot is alone in its group (other members
            // would need the device lock the pipe runs ahead without). The model-side pipe state is owned by
            // `MemberGreedyPipe` and the slot is lent from the member mutex on each `submit`.
            SlotBackend::Member(m) => {
                let st = m.shared.group.state.lock();
                if st.members.len() != 1 {
                    return None;
                }
                let state = m.shared.model.greedy_pipe_state(vocab)?;
                drop(st);
                Some(Box::new(MemberGreedyPipe { shared: m.shared.clone(), state }))
            }
        }
    }

    pub fn memory_report(&self) -> Option<Value> {
        match self {
            SlotBackend::Plain(b) => b.memory_report(),
            SlotBackend::Member(m) => {
                let g = m.shared.inner.lock();
                g.model().memory_report(g.slot())
            }
        }
    }
}

impl MemberShared {
    // (placed here so the SlotBackend methods above can use the private fields)
}

/// Java `BatchGroup.Member.greedyPipe`: delegates the model-side pipe calls to the member's inner backend while
/// the slot is alone in its group. The inner backend is behind a mutex; `submit` borrows the slot only for that call.
struct MemberGreedyPipe {
    shared: Arc<MemberShared>,
    state: Box<dyn Any>,
}

impl GreedyPipe for MemberGreedyPipe {
    fn submit(&mut self, token: Option<u32>, pos: usize) -> Result<()> {
        let model = self.shared.model.clone();
        let mut g = self.shared.inner.lock();
        model.greedy_pipe_submit(g.slot_mut(), &mut *self.state, token, pos)
    }

    fn next(&mut self) -> Result<u32> {
        self.shared.model.greedy_pipe_next(&mut *self.state)
    }

    fn pending(&self) -> usize {
        self.shared.model.greedy_pipe_pending(&*self.state)
    }

    fn drain(&mut self) -> Result<()> {
        self.shared.model.greedy_pipe_drain(&mut *self.state)
    }
}

/// `BatchGroup`: the group of one model's slots.
#[derive(Clone)]
pub struct BatchGroup {
    inner: Arc<GroupInner>,
}

impl Default for BatchGroup {
    fn default() -> Self {
        BatchGroup::new()
    }
}

impl BatchGroup {
    /// A group that honours `Priority` (Java `new BatchGroup()`).
    pub fn new() -> BatchGroup {
        BatchGroup::with_priority_order(true)
    }

    /// Java `new BatchGroup(priorityOrder)`.
    pub fn with_priority_order(priority_order: bool) -> BatchGroup {
        let window_us = env_long(
            "JLLM_ENGINE_BATCH_WINDOW_MICROS",
            "JLLM_ENGINE_BATCHWINDOWMICROS",
            2_000,
        );
        let bg_ms = env_long(
            "JLLM_ENGINE_BACKGROUND_MAX_WAIT_MS",
            "JLLM_ENGINE_BACKGROUNDMAXWAITMS",
            DEFAULT_BACKGROUND_MAX_WAIT_MS,
        );
        BatchGroup::with_timing(priority_order, window_us.saturating_mul(1_000), bg_ms)
    }

    /// Explicit timing (window nanoseconds, background wait milliseconds), for deterministic tests.
    pub fn with_timing(priority_order: bool, window_nanos: i64, background_max_wait_ms: i64) -> BatchGroup {
        BatchGroup {
            inner: Arc::new(GroupInner {
                device: ReentrantMutex::new(()),
                priority_order,
                interactive_waiting: AtomicUsize::new(0),
                window_nanos,
                background_max_wait_ms,
                state: Mutex::new(GroupState::default()),
                cv: Condvar::new(),
            }),
        }
    }

    /// `inner` as a member of this group (reserve 0).
    pub fn join(&self, inner: Backend) -> Member {
        self.join_with_reserve(inner, 0)
    }

    /// `inner` as a member whose backend holds `reserve` rows more than the engine may use for one chunk.
    pub fn join_with_reserve(&self, inner: Backend, reserve: usize) -> Member {
        let model = inner.model().clone();
        let suspendable = inner
            .slot()
            .kv_sequence()
            .and_then(|s| s.as_paged())
            .is_some_and(|p| p.suspendable());
        let shared = Arc::new(MemberShared {
            group: self.inner.clone(),
            inner: Mutex::new(inner),
            model,
            reserve,
            last_decode: AtomicI64::new(i64::MIN / 2),
            pause_requested: AtomicBool::new(false),
            paused: AtomicBool::new(false),
            suspendable_hint: AtomicBool::new(suspendable),
        });
        {
            let mut st = self.inner.state.lock();
            st.members.push(shared.clone());
            self.inner.cv.notify_all();
        }
        let registration = Arc::new(MemberRegistration { group: self.inner.clone(), shared: shared.clone() });
        Member { shared, _registration: registration }
    }

    /// Turns on mixed passes for this group's members (call before they run).
    pub fn enable_mixed(&self, cfg: MixedConfig) {
        let mut st = self.inner.state.lock();
        st.mixed = Some(cfg);
        self.inner.cv.notify_all();
    }

    /// Whether the group forms mixed passes.
    pub fn mixed(&self) -> bool {
        self.inner.state.lock().mixed.is_some()
    }

    /// Mixed-pass counters: passes with a chunk and riders, rows of riders, chunks run in parts, drafts verified in a
    /// shared pass (Java `mixedStats`).
    pub fn mixed_stats(&self) -> [i64; 4] {
        let st = self.inner.state.lock();
        [st.mixed_passes, st.rider_rows, st.trimmed_chunks, st.verify_runs]
    }

    /// Decode steps run, and how many shared a pass with another (Java `stats`).
    pub fn stats(&self) -> [i64; 2] {
        let st = self.inner.state.lock();
        [st.batches, st.batched_steps]
    }

    /// Members currently in the group (Java `members.size()` access).
    pub fn member_count(&self) -> usize {
        self.inner.state.lock().members.len()
    }
}

impl GroupInner {
    fn is_mixed(&self) -> bool {
        self.state.lock().mixed.is_some()
    }

    /// Takes the device lock; a background request first lets interactive ones that wait for the device go ahead.
    fn lock_device(self: &Arc<Self>) -> DeviceGuard<'_> {
        let key = group_key(self);
        if !self.priority_order || held_by_current(key) {
            let g = self.device.lock();
            return DeviceGuard::new(self, g);
        }
        match Priority::current() {
            Priority::Interactive => {
                self.interactive_waiting.fetch_add(1, Ordering::AcqRel);
                let g = self.device.lock();
                self.interactive_waiting.fetch_sub(1, Ordering::AcqRel);
                DeviceGuard::new(self, g)
            }
            Priority::Background => {
                // Polls instead of queueing on the lock: a background request already in the lock's queue could not be
                // overtaken by an interactive one that arrives later.
                let give = now_nanos().saturating_add(self.background_max_wait_ms.saturating_mul(1_000_000));
                while now_nanos() < give {
                    if self.interactive_waiting.load(Ordering::Acquire) == 0 {
                        if let Some(g) = self.device.try_lock() {
                            return DeviceGuard::new(self, g);
                        }
                    }
                    std::thread::sleep(Duration::from_micros(200));
                }
                let g = self.device.lock();
                DeviceGuard::new(self, g)
            }
        }
    }

    fn others_generating(&self, self_member: &Arc<MemberShared>, now: i64) -> usize {
        let st = self.state.lock();
        st.members
            .iter()
            .filter(|m| !Arc::ptr_eq(m, self_member) && now.saturating_sub(m.last_decode.load(Ordering::Acquire)) < ACTIVE_NANOS)
            .count()
    }

    /// Queues `mine` and returns when a pass has run it. An interactive request counts as waiting for the device
    /// meanwhile, so that background ones let it go first.
    fn submit(self: &Arc<Self>, mine: Arc<Step>) -> Result<()> {
        if self.priority_order && mine.priority == Priority::Interactive {
            self.interactive_waiting.fetch_add(1, Ordering::AcqRel);
            let r = self.submit_step(mine);
            self.interactive_waiting.fetch_sub(1, Ordering::AcqRel);
            r
        } else {
            self.submit_step(mine)
        }
    }

    /// Whichever thread takes the device lock first leads the pass.
    fn submit_step(self: &Arc<Self>, mine: Arc<Step>) -> Result<()> {
        let self_member = mine.member.clone();
        let now = now_nanos();
        let give = now.saturating_add(self.background_max_wait_ms.saturating_mul(1_000_000));
        self_member.last_decode.store(now, Ordering::Release);
        let others = self.others_generating(&self_member, now);
        {
            let mut st = self.state.lock();
            st.pending.push(mine.clone());
            self.cv.notify_all();
        }
        loop {
            // A background step does not lead a batch while an interactive one waits (it may still ride in that batch).
            let yield_now = self.priority_order
                && mine.priority == Priority::Background
                && self.interactive_waiting.load(Ordering::Acquire) > 0
                && now_nanos() < give;
            if !yield_now {
                if let Some(g) = self.device.try_lock() {
                    let dg = DeviceGuard::new(self, g);
                    let mut lead = false;
                    {
                        let st = self.state.lock();
                        if !mine.done() {
                            lead = true;
                        }
                        // (drop the state lock before waiting; reacquire in the inner loop)
                        drop(st);
                    }
                    if lead {
                        let want = (others + 1).min(self_member.raw_batch());
                        {
                            let mut st = self.state.lock();
                            let deadline = now_nanos().saturating_add(self.window_nanos);
                            // Wait for the others that are generating, up to the window (never for a slot alone).
                            while st.pending.len() < want {
                                let left = deadline.saturating_sub(now_nanos());
                                if left <= 0 {
                                    break;
                                }
                                self.cv.wait_for(&mut st, Duration::from_nanos(left as u64));
                            }
                        }
                        if self.is_mixed() {
                            self.run_mixed(&self_member);
                        } else {
                            self.run(&self_member);
                        }
                    }
                    drop(dg);
                } else {
                    let mut st = self.state.lock();
                    if !mine.done() {
                        self.cv.wait_for(&mut st, Duration::from_millis(1));
                    }
                }
            } else {
                let mut st = self.state.lock();
                if !mine.done() {
                    self.cv.wait_for(&mut st, Duration::from_millis(1));
                }
            }
            if mine.done() {
                break;
            }
        }
        let err = mine.progress.lock().error.clone();
        if let Some(e) = err {
            return Err(e.restore());
        }
        Ok(())
    }

    /// Runs the queued steps (the leader holds the device): one batched pass, or one by one where that cannot be.
    fn run(self: &Arc<Self>, leader: &Arc<MemberShared>) {
        let batch: Vec<Arc<Step>> = {
            let mut st = self.state.lock();
            let max = leader.raw_batch();
            // The leader's own step first; then the interactive steps before the background ones, if more are queued than
            // one pass takes. Ties keep insertion order (Java List.sort is stable).
            if self.priority_order {
                st.pending.sort_by_key(|s| (if Arc::ptr_eq(&s.member, leader) { 0 } else { 1 }, s.priority.rank()));
            } else {
                st.pending.sort_by_key(|s| if Arc::ptr_eq(&s.member, leader) { 0 } else { 1 });
            }
            let take = max.min(st.pending.len());
            st.pending.drain(..take).collect()
        };
        let mut batched = false;
        let mut error: Option<ErrorSnap> = None;
        if batch.len() > 1 && Arc::ptr_eq(&batch[0].member, leader) {
            match forward_batch_of(&leader.model, &batch) {
                Ok(true) => batched = true,
                Ok(false) => {}
                Err(e) => error = Some(ErrorSnap::from(&e)),
            }
        }
        if !batched && error.is_none() {
            for step in &batch {
                let res = {
                    let mut g = step.member.inner.lock();
                    let mut logits = step.logits.lock();
                    let tokens = &step.tokens[step.off..step.off + 1.min(step.n)];
                    let logits_opt = if step.has_logits { Some(&mut logits[..]) } else { None };
                    g.forward(tokens, step.pos, logits_opt)
                };
                if let Err(e) = res {
                    error = Some(ErrorSnap::from(&e));
                    break;
                }
            }
        }
        let mut st = self.state.lock();
        st.batches += 1;
        if batched {
            st.batched_steps += batch.len() as i64;
        }
        for step in &batch {
            let mut p = step.progress.lock();
            p.error = error.clone();
            p.done = true;
        }
        self.cv.notify_all();
    }

    /// `lender.forwardBatch` over single decode steps.
    fn run_mixed(self: &Arc<Self>, leader: &Arc<MemberShared>) {
        let cfg = {
            let st = self.state.lock();
            if st.pending.is_empty() {
                return;
            }
            st.mixed.expect("mixed was enabled")
        };
        let (steps, rows): (Vec<Arc<Step>>, Vec<i32>) = {
            let mut st = self.state.lock();
            if st.pending.is_empty() {
                return;
            }
            let capacity = leader.raw_batch().max(1) as i32;
            let budget = if cfg.budget > 0 { cfg.budget.min(capacity) } else { capacity };
            let items: Vec<planner::Item<Arc<Step>>> = st
                .pending
                .iter()
                .map(|s| {
                    let p = s.progress.lock();
                    planner::Item {
                        reference: s.clone(),
                        kind: s.kind(),
                        rows: (s.n - p.ran) as i32,
                        rank: s.rank,
                        enqueued: s.enqueued,
                    }
                })
                .collect();
            let pcfg = match planner::Config::new(budget, cfg.min_chunk, cfg.age_promote, cfg.background_cap) {
                Ok(c) => c,
                Err(_) => planner::Config::new(budget.max(1), cfg.min_chunk, cfg.age_promote, cfg.background_cap).expect("budget fixed"),
            };

            let picks = planner::plan(&items, now_nanos(), &pcfg);
            let mut steps = Vec::with_capacity(picks.len());
            let mut rows = Vec::with_capacity(picks.len());
            for p in picks {
                if let Some(i) = st.pending.iter().position(|s| Arc::ptr_eq(s, &p.reference)) {
                    let s = st.pending.remove(i);
                    steps.push(s);
                    rows.push(p.rows);
                }
            }
            (steps, rows)
        };
        let m = steps.len();
        if m == 0 {
            return;
        }
        let only_decodes = steps.iter().all(|s| s.kind() == PlanKind::Decode);
        let mut errors: Vec<Option<ErrorSnap>> = vec![None; m];
        let mut ran = false;
        if m > 1 && !only_decodes {
            // A lone step, or decode tokens only, take the paths of the slots scheduler (decode replay, forwardBatch).
            // on an error the segments are run one by one below, so that only the failing step reports it
            ran = forward_mixed_of(&leader.model, &steps, &rows).unwrap_or(false);
        }
        let batched_apart = if ran { 0 } else { run_apart(&steps, &rows, &mut errors) };
        let mut st = self.state.lock();
        st.batches += 1;
        let has_chunk = steps[0].kind() == PlanKind::Chunk;
        if has_chunk && m > 1 {
            st.mixed_passes += 1;
            for i in 1..m {
                st.rider_rows += i64::from(rows[i]);
            }
        }
        st.batched_steps += batched_apart as i64;
        if ran {
            for s in &steps {
                if s.kind() == PlanKind::Decode {
                    st.batched_steps += 1;
                }
                if s.kind() == PlanKind::Verify {
                    st.verify_runs += 1;
                }
            }
        }
        for i in 0..m {
            let s = &steps[i];
            {
                let mut p = s.progress.lock();
                p.error = errors[i].clone();
                let first = p.ran == 0;
                p.ran += rows[i] as usize;
                if p.ran < s.n && p.error.is_none() {
                    if first {
                        st.trimmed_chunks += 1;
                    }
                    // the rest of a trimmed chunk waits for the next pass, keeping its place in line
                    st.pending.push(s.clone());
                } else {
                    p.done = true;
                }
            }
        }
        self.cv.notify_all();
    }
}

/// Java `BatchGroup.forwardBatchOf`: the leader's model runs one decode row per step.
fn forward_batch_of(model: &Arc<dyn Model>, steps: &[Arc<Step>]) -> Result<bool> {
    let n = steps.len();
    // Owners must be distinct, idle backends; a duplicate cannot be borrowed twice in safe Rust.
    for i in 0..n {
        for j in (i + 1)..n {
            if Arc::ptr_eq(&steps[i].member, &steps[j].member) {
                return Ok(false);
            }
        }
        if !Arc::ptr_eq(&steps[i].member.model, model) {
            return Ok(false);
        }
    }
    let mut member_guards: Vec<MutexGuard<'_, Backend>> = steps.iter().map(|s| s.member.inner.lock()).collect();
    let mut logit_guards: Vec<MutexGuard<'_, Vec<f32>>> = steps.iter().map(|s| s.logits.lock()).collect();
    if member_guards.iter().any(|g| g.slot().rope_positions_custom()) {
        return Ok(false);
    }
    let slots: Vec<&mut dyn SlotState> = member_guards.iter_mut().map(|g| g.slot_mut()).collect();
    let logits: Vec<&mut [f32]> = logit_guards.iter_mut().map(|g| &mut g[..]).collect();
    let mut rows: Vec<BatchRow<'_>> = slots
        .into_iter()
        .zip(logits)
        .enumerate()
        .map(|(i, (slot, logits))| {
            let s = &steps[i];
            BatchRow { slot, token: s.tokens[s.off], pos: s.pos, logits }
        })
        .collect();
    model.forward_batch(&mut rows)
}

/// Java `BatchGroup.runMixed`'s segment construction and `leader.inner.forwardMixed(segs)`.
fn forward_mixed_of(model: &Arc<dyn Model>, steps: &[Arc<Step>], rows: &[i32]) -> Result<bool> {
    let m = steps.len();
    for i in 0..m {
        for j in (i + 1)..m {
            if Arc::ptr_eq(&steps[i].member, &steps[j].member) {
                return Ok(false);
            }
        }
        if !Arc::ptr_eq(&steps[i].member.model, model) {
            return Ok(false);
        }
    }
    let ran_before: Vec<usize> = steps.iter().map(|s| s.ran()).collect();
    let mut member_guards: Vec<MutexGuard<'_, Backend>> = steps.iter().map(|s| s.member.inner.lock()).collect();
    let mut logit_guards: Vec<MutexGuard<'_, Vec<f32>>> = steps.iter().map(|s| s.logits.lock()).collect();
    let slots: Vec<&mut dyn SlotState> = member_guards.iter_mut().map(|g| g.slot_mut()).collect();
    let logits: Vec<&mut [f32]> = logit_guards.iter_mut().map(|g| &mut g[..]).collect();
    let mut slots_iter = slots.into_iter();
    let mut logits_iter = logits.into_iter();
    let mut segs: Vec<Segment<'_>> = Vec::with_capacity(m);
    for i in 0..m {
        let s = &steps[i];
        let slot = slots_iter.next().expect("segment slot");
        let logits_buf = logits_iter.next().expect("segment logits");
        let r = rows[i] as usize;
        let start = s.off + ran_before[i];
        let last = ran_before[i] + r == s.n;
        let seg_logits = if s.stride > 0 {
            SegmentLogits::Rows { out: logits_buf, stride: s.stride }
        } else if last && s.has_logits {
            SegmentLogits::Last(logits_buf)
        } else {
            SegmentLogits::None
        };
        segs.push(Segment {
            slot,
            tokens: &s.tokens[start..start + r],
            pos: s.pos + ran_before[i],
            logits: seg_logits,
        });
    }
    model.forward_mixed(&mut segs)
}

/// Java `BatchGroup.runApart`: decode steps batched if possible, the rest alone.
fn run_apart(steps: &[Arc<Step>], rows: &[i32], errors: &mut [Option<ErrorSnap>]) -> usize {
    let mut decodes: Vec<usize> = Vec::new();
    for (i, s) in steps.iter().enumerate() {
        if s.kind() == PlanKind::Decode && rows[i] == 1 {
            decodes.push(i);
        }
    }
    let mut handled = vec![false; steps.len()];
    let mut batched = 0usize;
    if decodes.len() > 1 {
        let ds: Vec<Arc<Step>> = decodes.iter().map(|&i| steps[i].clone()).collect();
        if let Ok(true) = forward_batch_of(&ds[0].member.model, &ds) {
            for &i in &decodes {
                handled[i] = true;
            }
            batched = decodes.len();
        }
    }
    for i in 0..steps.len() {
        if handled[i] {
            continue;
        }
        let s = &steps[i];
        let r = rows[i] as usize;
        let ran = s.ran();
        let start = s.off + ran;
        let last = ran + r == s.n;
        let res = {
            let mut g = s.member.inner.lock();
            let mut logits = s.logits.lock();
            if s.stride > 0 {
                g.forward_all(&s.tokens[start..start + r], s.pos + ran, &mut logits[..], s.stride)
            } else {
                let logits_opt = if last && s.has_logits { Some(&mut logits[..]) } else { None };
                g.forward(&s.tokens[start..start + r], s.pos + ran, logits_opt)
            }
        };
        if let Err(e) = res {
            errors[i] = Some(ErrorSnap::from(&e));
        }
    }
    batched
}

// ------------------------------------------------------------------------ member forwarding

fn member_forward(shared: &Arc<MemberShared>, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
    let mixed = shared.group.is_mixed();
    if mixed {
        let has_logits = logits.is_some();
        return submit_forward(shared, tokens, pos, logits, 0, has_logits);
    }
    if tokens.len() == 1 && logits.is_some() {
        return submit_forward(shared, tokens, pos, logits, 0, true);
    }
    shared.with_device(|| {
        let mut g = shared.inner.lock();
        g.forward(tokens, pos, logits)
    })
}

fn submit_forward(
    shared: &Arc<MemberShared>,
    tokens: &[u32],
    pos: usize,
    logits: Option<&mut [f32]>,
    stride: usize,
    has_logits: bool,
) -> Result<()> {
    let logits_len = logits.as_ref().map_or(0, |l| l.len());
    let step = Arc::new(Step {
        member: shared.clone(),
        tokens: tokens.to_vec(),
        off: 0,
        n: tokens.len(),
        pos,
        stride,
        has_logits,
        logits: Mutex::new(vec![0f32; logits_len]),
        enqueued: now_nanos(),
        priority: Priority::current(),
        rank: Priority::current().rank(),
        progress: Mutex::new(StepProgress { ran: 0, done: false, error: None }),
    });
    shared.group.submit(step.clone())?;
    if let Some(out) = logits {
        let buf = step.logits.lock();
        let n = out.len().min(buf.len());
        out[..n].copy_from_slice(&buf[..n]);
    }
    Ok(())
}

fn member_forward_all(shared: &Arc<MemberShared>, tokens: &[u32], pos: usize, logits_out: &mut [f32], stride: usize) -> Result<()> {
    if shared.group.is_mixed() && !tokens.is_empty() && tokens.len() <= shared.raw_batch() {
        let logits_len = logits_out.len();
        let step = Arc::new(Step {
            member: shared.clone(),
            tokens: tokens.to_vec(),
            off: 0,
            n: tokens.len(),
            pos,
            stride,
            has_logits: true,
            logits: Mutex::new(vec![0f32; logits_len]),
            enqueued: now_nanos(),
            priority: Priority::current(),
            rank: Priority::current().rank(),
            progress: Mutex::new(StepProgress { ran: 0, done: false, error: None }),
        });
        shared.group.submit(step.clone())?;
        let buf = step.logits.lock();
        let n = logits_out.len().min(buf.len());
        logits_out[..n].copy_from_slice(&buf[..n]);
        return Ok(());
    }
    shared.with_device(|| {
        let mut g = shared.inner.lock();
        g.forward_all(tokens, pos, logits_out, stride)
    })
}

/// Java `Member.checkpoint`: pause at a checkpoint by suspending the paged sequence, wait until `resume` (or the client
/// goes away), then bring the rows back and report how many positions are valid.
fn member_checkpoint(
    shared: &Arc<MemberShared>,
    tokens: &dyn Fn() -> Vec<u32>,
    n: usize,
    cancelled: &dyn Fn() -> bool,
) -> jllm_base::Result<usize> {
    if !shared.pause_requested() {
        return Ok(n);
    }
    let suspendable = {
        let g = shared.inner.lock();
        g.slot().kv_sequence().and_then(|s| s.as_paged()).is_some_and(|p| p.suspendable())
    };
    if !suspendable || n == 0 {
        return Ok(n);
    }
    let toks: Vec<i32> = tokens().iter().map(|&t| t as i32).collect();
    let held = shared.with_device(|| -> jllm_base::Result<jllm_kv::sequence::Suspended> {
        let mut g = shared.inner.lock();
        let ps = g
            .slot_mut()
            .kv_sequence_mut()
            .and_then(|s| s.as_paged_mut())
            .ok_or_else(|| Error::invalid("the slot has no paged cache"))?;
        ps.suspend(&toks, n).map_err(Error::other)
    })?;
    {
        let mut st = shared.group.state.lock();
        shared.paused.store(true, Ordering::Release);
        shared.group.cv.notify_all();
        while shared.pause_requested() && !cancelled() {
            shared.group.cv.wait_for(&mut st, Duration::from_millis(50));
        }
        shared.paused.store(false, Ordering::Release);
        shared.pause_requested.store(false, Ordering::Release);
        shared.group.cv.notify_all();
    }
    shared.with_device(move || -> jllm_base::Result<usize> {
        let mut g = shared.inner.lock();
        let ps = g
            .slot_mut()
            .kv_sequence_mut()
            .and_then(|s| s.as_paged_mut())
            .ok_or_else(|| Error::invalid("the slot has no paged cache"))?;
        Ok(ps.resume(held, &toks))
    })
}

