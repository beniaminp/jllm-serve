//! Port of `engine/Admission.java`: the one queue of a model under `engine.scheduler=mixed` (docs/25).
//!
//! Requests wait here for a slot. When a slot and a place to run are free, the waiting request that gains most from the
//! cache goes first, on the slot that holds most of its prompt; priority classes, aging, per-session limits and pausing a
//! background generation for an interactive one are decided here too. A slot is `Idle`, `Running` or `Paused`.
//!
//! Who goes next, among the waiting requests whose session is under its limit and the paused slots: (1) the effective class
//! (class lowered by one per `age_promote` waited), (2) a paused slot before a request of the same class, (3) the score
//! `cache hit + 2000 per second waited`, (4) arrival.
//!
//! Differences from Java, all about waiting: `synchronized` + `wait(50)` + `notifyAll` become a `Mutex` + `Condvar` with a
//! 50 ms `wait_for` (still needed so aging and a client that left are noticed); `System.nanoTime()` becomes the injected
//! [`Clock`], and the non-blocking halves of `acquire` ([`Admission::enqueue`], [`Admission::poll`],
//! [`Admission::abandon`]) are public so a test can drive the policy as a script on a [`ManualClock`](super::clock::ManualClock).
#![forbid(unsafe_code)]

use super::clock::{Clock, SystemClock};
use super::error::EngineError;
use parking_lot::{Condvar, Mutex};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

/// What the queue needs from the slots.
pub trait Ops<S>: Send + Sync {
    /// Leading tokens of `prompt` the cache holds for a run on `slot`.
    fn match_len(&self, slot: &S, prompt: &[i32]) -> usize;
    /// Asks the generation on `slot` to pause; false when it cannot.
    fn pause(&self, slot: &S) -> bool;
    /// Lets a paused generation go on.
    fn resume(&self, slot: &S);

    /// Discards any pause still requested for a slot whose request has ended, before another request can be granted
    /// it. Called under the queue's lock on release; a pause asked for concurrently with the old request's teardown
    /// must not catch the next request (deadlock: the queue would believe that new request is running while it waits
    /// at its first checkpoint). The default does nothing (test doubles with no pause state).
    fn clear_pause(&self, _slot: &S) {}
}

/// `max_running`: slots that may take part in passes at once (0 or at least the slot count = all); `preempt`: pause a
/// running background slot for an interactive request when no place is free; `session_max`: most slots one session may hold
/// (0 = no limit); `age_promote`: nanoseconds of waiting that lift a request one class (0 = none).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub max_running: usize,
    pub preempt: bool,
    pub session_max: usize,
    pub age_promote: i64,
}

impl Config {
    /// The defaults `SlotPool` uses without settings: no limits, preemption on, aging after 10 s.
    pub fn defaults() -> Config {
        Config { max_running: 0, preempt: true, session_max: 0, age_promote: 10_000 * 1_000_000 }
    }
}

/// A waiting request whose client went away (Java `Admission.Abandoned`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Abandoned;

impl From<Abandoned> for EngineError {
    fn from(_: Abandoned) -> Self {
        EngineError::Abandoned
    }
}

/// A request waiting in the queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Ticket(u64);

/// A request waiting for a slot gains this many tokens of cache-hit score per second it waits.
pub const AGING_TOKENS_PER_SECOND: i64 = 2000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Idle,
    Running,
    Paused,
}

struct Entry<S> {
    slot: S,
    phase: Phase,
    rank: i32,
    session: Option<String>,
    granted: i64,
    enqueued: i64,
}

struct Waiter {
    id: u64,
    prompt: Vec<i32>,
    rank: i32,
    session: Option<String>,
    enqueued: i64,
}

struct State<S> {
    entries: Vec<Entry<S>>,
    waiting: Vec<Waiter>,
    /// Grants not collected yet: ticket -> entry index.
    granted: HashMap<u64, usize>,
    grants: u64,
    preemptions: u64,
    resumes: u64,
    abandoned: u64,
    serial: i64,
    next_ticket: u64,
}

pub struct Admission<S> {
    ops: Box<dyn Ops<S>>,
    cfg: Config,
    clock: Arc<dyn Clock>,
    state: Mutex<State<S>>,
    cv: Condvar,
}

impl<S: Clone + PartialEq + Send> Admission<S> {
    pub fn new(slots: Vec<S>, ops: Box<dyn Ops<S>>, cfg: Config) -> Self {
        Self::with_clock(slots, ops, cfg, Arc::new(SystemClock))
    }

    pub fn with_clock(slots: Vec<S>, ops: Box<dyn Ops<S>>, cfg: Config, clock: Arc<dyn Clock>) -> Self {
        let entries = slots
            .into_iter()
            .map(|slot| Entry { slot, phase: Phase::Idle, rank: 0, session: None, granted: 0, enqueued: 0 })
            .collect();
        Admission {
            ops,
            cfg,
            clock,
            state: Mutex::new(State {
                entries,
                waiting: Vec::new(),
                granted: HashMap::new(),
                grants: 0,
                preemptions: 0,
                resumes: 0,
                abandoned: 0,
                serial: 0,
                next_ticket: 0,
            }),
            cv: Condvar::new(),
        }
    }

    fn limit(&self, st: &State<S>) -> usize {
        if self.cfg.max_running == 0 { st.entries.len() } else { self.cfg.max_running.min(st.entries.len()) }
    }

    /// Adds a request to the queue and hands out places (Java: the first half of `acquire`).
    pub fn enqueue(&self, prompt: &[i32], rank: i32, session: Option<&str>) -> Ticket {
        let mut st = self.state.lock();
        let id = st.next_ticket;
        st.next_ticket += 1;
        let enqueued = self.clock.nanos();
        st.waiting.push(Waiter { id, prompt: prompt.to_vec(), rank, session: session.map(str::to_string), enqueued });
        self.dispatch(&mut st);
        Ticket(id)
    }

    /// The slot granted to `t`, if it has been (once: the grant is handed over).
    pub fn poll(&self, t: Ticket) -> Option<S> {
        let mut st = self.state.lock();
        let e = st.granted.remove(&t.0)?;
        Some(st.entries[e].slot.clone())
    }

    /// Takes `t` out of the queue because its client left. `Some(slot)` when it was granted just now (the caller owns the
    /// slot and finds the client gone at its first check), `None` when it was removed.
    pub fn abandon(&self, t: Ticket) -> Option<S> {
        let mut st = self.state.lock();
        if let Some(e) = st.granted.remove(&t.0) {
            return Some(st.entries[e].slot.clone());
        }
        st.waiting.retain(|w| w.id != t.0);
        st.abandoned += 1;
        self.cv.notify_all();
        None
    }

    /// Runs the dispatch again (aging may have changed the order); `acquire` does it every 50 ms.
    pub fn redispatch(&self) {
        let mut st = self.state.lock();
        self.dispatch(&mut st);
    }

    /// Waits for a slot to run `prompt` on. The slot is the caller's until [`release`](Self::release).
    ///
    /// `gone` is polled while waiting (about every 50 ms): true = the client left, the request is dropped from the queue.
    pub fn acquire(&self, prompt: &[i32], rank: i32, session: Option<&str>, gone: &dyn Fn() -> bool) -> Result<S, Abandoned> {
        let t = self.enqueue(prompt, rank, session);
        loop {
            {
                let mut st = self.state.lock();
                if let Some(e) = st.granted.remove(&t.0) {
                    return Ok(st.entries[e].slot.clone());
                }
                self.cv.wait_for(&mut st, Duration::from_millis(50));
                if let Some(e) = st.granted.remove(&t.0) {
                    return Ok(st.entries[e].slot.clone());
                }
            }
            if gone() {
                return match self.abandon(t) {
                    Some(s) => Ok(s),
                    None => Err(Abandoned),
                };
            }
            self.redispatch();
        }
    }

    /// Gives the slot back (the request is finished, failed or cancelled).
    pub fn release(&self, slot: &S) {
        let mut st = self.state.lock();
        let i = st.entries.iter().position(|e| &e.slot == slot).expect("not a slot of this queue");
        st.entries[i].phase = Phase::Idle;
        st.entries[i].session = None;
        self.ops.clear_pause(&st.entries[i].slot);
        self.dispatch(&mut st);
    }

    fn holding(entries: &[Entry<S>], session: &str) -> usize {
        entries.iter().filter(|e| e.phase != Phase::Idle && e.session.as_deref() == Some(session)).count()
    }

    fn effective(&self, rank: i32, enqueued: i64, now: i64) -> i32 {
        if self.cfg.age_promote <= 0 {
            return rank;
        }
        (i64::from(rank) - (now - enqueued).max(0) / self.cfg.age_promote).max(0) as i32
    }

    /// The idle slot with the longest cached prefix of `prompt` (the first when none has any) and that length.
    fn best_idle(&self, entries: &[Entry<S>], prompt: &[i32]) -> Option<(usize, i64)> {
        let mut best = None;
        let mut best_len = -1i64;
        for (i, e) in entries.iter().enumerate() {
            if e.phase != Phase::Idle {
                continue;
            }
            let len = self.ops.match_len(&e.slot, prompt) as i64;
            if len > best_len {
                best = Some(i);
                best_len = len;
            }
        }
        best.map(|i| (i, best_len))
    }

    /// Hands out places while there are requests that can have them; pauses a background slot for an interactive request.
    fn dispatch(&self, st: &mut State<S>) {
        let mut changed = false;
        loop {
            let now = self.clock.nanos();
            let mut best_w: Option<usize> = None;
            let mut best_score = 0f64;
            let mut best_eff = 0;
            for wi in 0..st.waiting.len() {
                let w = &st.waiting[wi];
                if self.cfg.session_max > 0
                    && let Some(s) = &w.session
                    && Self::holding(&st.entries, s) >= self.cfg.session_max
                {
                    continue;
                }
                let hit = self.best_idle(&st.entries, &w.prompt).map_or(0, |(_, l)| l);
                let score = hit as f64 + (AGING_TOKENS_PER_SECOND.wrapping_mul((now - w.enqueued).max(0)) as f64) / 1e9;
                let eff = self.effective(w.rank, w.enqueued, now);
                let better = match best_w {
                    None => true,
                    Some(b) => {
                        eff < best_eff
                            || (eff == best_eff && score > best_score)
                            || (eff == best_eff && score == best_score && w.enqueued < st.waiting[b].enqueued)
                    }
                };
                if better {
                    best_w = Some(wi);
                    best_score = score;
                    best_eff = eff;
                }
            }
            let mut paused_best: Option<usize> = None;
            let mut paused_eff = 0;
            for (i, e) in st.entries.iter().enumerate() {
                if e.phase == Phase::Paused {
                    let eff = self.effective(e.rank, e.enqueued, now);
                    let better = match paused_best {
                        None => true,
                        Some(p) => eff < paused_eff || (eff == paused_eff && e.granted < st.entries[p].granted),
                    };
                    if better {
                        paused_best = Some(i);
                        paused_eff = eff;
                    }
                }
            }
            let running = st.entries.iter().filter(|e| e.phase == Phase::Running).count();
            let room = running < self.limit(st);
            if let Some(p) = paused_best
                && room
                && (best_w.is_none() || paused_eff <= best_eff)
            {
                st.entries[p].phase = Phase::Running;
                st.resumes += 1;
                self.ops.resume(&st.entries[p].slot);
                changed = true;
                continue;
            }
            let Some(bw) = best_w else { break };
            let Some((idle, _)) = self.best_idle(&st.entries, &st.waiting[bw].prompt) else {
                break; // every slot holds a request: wait for a release
            };
            if !room {
                if !(self.cfg.preempt && best_eff == 0 && self.pause_background(st, now)) {
                    break;
                }
                changed = true;
                continue; // a place is free now
            }
            let w = st.waiting.remove(bw);
            st.serial += 1;
            let serial = st.serial;
            let e = &mut st.entries[idle];
            e.phase = Phase::Running;
            e.rank = w.rank;
            e.session = w.session;
            e.granted = serial;
            e.enqueued = w.enqueued;
            st.granted.insert(w.id, idle);
            st.grants += 1;
            changed = true;
        }
        if changed {
            self.cv.notify_all();
        }
    }

    /// Pauses the background slot that started last; false if there is none or it cannot pause.
    ///
    /// Deliberate fix of a Java livelock: Java tests the raw class (`e.rank > 0`), but a paused slot is resumed by its
    /// *effective* class, so a background slot that had aged to class 0 was paused for an interactive request, resumed in the
    /// same dispatch (effective class 0 <= 0), paused again, ... forever. A slot whose effective class is 0 is not preempted.
    fn pause_background(&self, st: &mut State<S>, now: i64) -> bool {
        let mut victim: Option<usize> = None;
        for (i, e) in st.entries.iter().enumerate() {
            if e.phase == Phase::Running && self.effective(e.rank, e.enqueued, now) > 0 && victim.is_none_or(|v| e.granted > st.entries[v].granted) {
                victim = Some(i);
            }
        }
        let Some(v) = victim else { return false };
        if !self.ops.pause(&st.entries[v].slot) {
            return false;
        }
        st.entries[v].phase = Phase::Paused;
        st.preemptions += 1;
        true
    }

    /// Counters: requests granted a slot, background slots paused, paused slots resumed, requests dropped while queued.
    pub fn stats(&self) -> [u64; 4] {
        let st = self.state.lock();
        [st.grants, st.preemptions, st.resumes, st.abandoned]
    }

    pub fn queued(&self) -> usize {
        self.state.lock().waiting.len()
    }

    pub fn paused_slots(&self) -> usize {
        self.state.lock().entries.iter().filter(|e| e.phase == Phase::Paused).count()
    }

    pub fn running_slots(&self) -> usize {
        self.state.lock().entries.iter().filter(|e| e.phase == Phase::Running).count()
    }
}
