//! Port of `engine/SlotPool.java`: the slots of one model, engines with their own KV cache on the same weights, so several
//! requests run at the same time. A request [`picks`](SlotPool::pick) the slot that serves it and drops the [`Lease`] when
//! done (Java `Slot.close()`).
//!
//! Slot choice (the "slots" scheduler), a fork-style prefix cache over the slots:
//! 1. an idle slot whose whole cache the prompt continues (the next turn of its conversation) runs it in place;
//! 2. otherwise the idle slot that matters least (empty, else least recently used), after copying the longest matching
//!    prefix from another idle slot into it when that saves at least [`MIN_COPY`] tokens;
//! 3. when every slot is busy, the one with the longest prefix is waited for (on its engine's queue).
//!
//! With a paged KV cache the pool's prefix tree shares blocks whichever slot runs the prompt, nothing is copied. Under the
//! mixed scheduler (`mixed = Some(config)`: the caller decides, Java checked `BatchGroup.group().mixed()`) every request
//! waits in the model's one [`Admission`] queue.
//!
//! Rust differences: the idle-release sweeper is a thread woken by a `Condvar` and stopped by a flag (Java interrupted it);
//! the pool's `Reclaimer` holds `Weak` references, so a pool that is dropped is freed.
#![forbid(unsafe_code)]

use super::admission::{self, Admission, Ops};
use super::clock::{Clock, SystemClock};
use super::engine::Engine;
use super::error::{EngineError, Result};
use super::priority::Priority;
use parking_lot::{Condvar, Mutex};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::thread::JoinHandle;
use std::time::Duration;

/// Copying a prefix from another slot must save at least this many tokens of prefill.
pub const MIN_COPY: usize = 256;

/// How long a request waits for a generation it pauses to reach its next checkpoint.
pub const PAUSE_WAIT_MS: u64 = 3000;

/// Loads a conversation saved elsewhere (the console's disk store) into the slot (engine, index) that is about to run `prompt`.
pub type Restorer = Box<dyn Fn(&Engine, usize, &[i32]) + Send + Sync>;

struct Slot {
    engine: Arc<Engine>,
    users: AtomicUsize,
    last_used: AtomicI64,
}

struct Inner {
    slots: Vec<Slot>,
    restorer: Option<Restorer>,
    admission: Option<Admission<usize>>,
    name: String,
    clock: Arc<dyn Clock>,
    closed: AtomicBool,
    choose_lock: Mutex<()>,
    stop: Mutex<bool>,
    stop_cv: Condvar,
}

/// A slot reserved for a request until dropped.
pub struct Lease {
    inner: Arc<Inner>,
    index: usize,
}

impl std::fmt::Debug for Lease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Lease(slot {})", self.index)
    }
}

impl Lease {
    pub fn engine(&self) -> &Arc<Engine> {
        &self.inner.slots[self.index].engine
    }

    pub fn index(&self) -> usize {
        self.index
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let s = &self.inner.slots[self.index];
        s.last_used.store(self.inner.clock.nanos(), Ordering::Release);
        s.users.fetch_sub(1, Ordering::AcqRel);
        if let Some(q) = &self.inner.admission {
            if let Some(pc) = s.engine.pause_control() {
                pc.resume(); // a pause asked for after the last checkpoint must not catch the next request
            }
            s.engine.release_cache(); // the conversation stays in the prefix tree, the slot stops pinning its blocks
            q.release(&self.index); // the next request in line gets the slot
        }
    }
}

struct PoolOps {
    engines: Vec<Arc<Engine>>,
}

impl Ops<usize> for PoolOps {
    fn match_len(&self, slot: &usize, prompt: &[i32]) -> usize {
        self.engines[*slot].cached_prefix(prompt)
    }

    fn pause(&self, slot: &usize) -> bool {
        let e = &self.engines[*slot];
        let Some(pc) = e.pause_control() else { return false };
        if !pc.request_pause() {
            return false;
        }
        // the blocks are back in the pool before the newcomer asks for its own (unless the request ends meanwhile)
        let end = std::time::Instant::now() + Duration::from_millis(PAUSE_WAIT_MS);
        while std::time::Instant::now() < end && e.busy() && !pc.await_paused(25) {
            // waiting for the generation to reach its next step boundary
        }
        true
    }

    fn clear_pause(&self, slot: &usize) {
        if let Some(pc) = self.engines[*slot].pause_control() {
            pc.resume();
        }
    }

    fn resume(&self, slot: &usize) {
        if let Some(pc) = self.engines[*slot].pause_control() {
            pc.resume();
        }
    }
}

pub struct SlotPool {
    inner: Arc<Inner>,
    sweeper: Mutex<Option<JoinHandle<()>>>,
}

impl SlotPool {
    /// `engines`: the slots' engines (the first owns the tokenizer and template for the others' use); `mixed`: the queue
    /// settings of `engine.scheduler=mixed`, `None` for the slots scheduler; `restorer`: called with the chosen slot before a
    /// request runs; `name`: for the log lines.
    pub fn new(engines: Vec<Arc<Engine>>, mixed: Option<admission::Config>, restorer: Option<Restorer>, name: &str) -> Result<SlotPool> {
        Self::with_clock(engines, mixed, restorer, name, Arc::new(SystemClock))
    }

    pub fn with_clock(engines: Vec<Arc<Engine>>, mixed: Option<admission::Config>, restorer: Option<Restorer>, name: &str, clock: Arc<dyn Clock>) -> Result<SlotPool> {
        if engines.is_empty() {
            return Err(EngineError::invalid("a slot pool needs at least one engine"));
        }
        let admission = mixed.map(|cfg| {
            let ops = PoolOps { engines: engines.clone() };
            Admission::with_clock((0..engines.len()).collect(), Box::new(ops), cfg, clock.clone())
        });
        let slots = engines.into_iter().map(|engine| Slot { engine, users: AtomicUsize::new(0), last_used: AtomicI64::new(0) }).collect();
        Ok(SlotPool {
            inner: Arc::new(Inner {
                slots,
                restorer,
                admission,
                name: name.to_string(),
                clock,
                closed: AtomicBool::new(false),
                choose_lock: Mutex::new(()),
                stop: Mutex::new(false),
                stop_cv: Condvar::new(),
            }),
            sweeper: Mutex::new(None),
        })
    }

    /// The queue of the mixed scheduler, or `None`.
    pub fn admission(&self) -> Option<&Admission<usize>> {
        self.inner.admission.as_ref()
    }

    /// The first slot's engine: tokenizer, template and context are the same for all slots.
    pub fn first(&self) -> &Arc<Engine> {
        &self.inner.slots[0].engine
    }

    pub fn engine(&self, i: usize) -> &Arc<Engine> {
        &self.inner.slots[i].engine
    }

    pub fn size(&self) -> usize {
        self.inner.slots.len()
    }

    /// Slots a request is running on or has reserved right now.
    pub fn busy(&self) -> usize {
        self.inner.slots.iter().filter(|s| s.users.load(Ordering::Acquire) > 0).count()
    }

    /// Reserves the slot to run `prompt` (prepared ids) on, for the request of `session` (the OpenAI `user`) whose client's
    /// presence is `gone`. Under the mixed scheduler the request waits in the pool's queue (the waiting request with the most
    /// cached tokens, in the highest class, gets a freed slot) and one whose client left is dropped with
    /// [`EngineError::Abandoned`]. `queue_timeout_ms`: under the mixed scheduler how long it may wait before
    /// [`EngineError::Overloaded`] (`server.queue-timeout-ms`; 0 = as long as the client stays). With the slots scheduler the
    /// slot's engine applies its own queue timeout.
    pub fn pick(&self, prompt: &[i32], session: Option<&str>, priority: Priority, gone: &dyn Fn() -> bool, queue_timeout_ms: u64) -> Result<Lease> {
        let inner = &self.inner;
        if let Some(adm) = &inner.admission {
            let t0 = inner.clock.nanos();
            let late = AtomicBool::new(false);
            let gone_or_late = || {
                if inner.closed.load(Ordering::Acquire) || gone() {
                    return true;
                }
                let l = queue_timeout_ms > 0 && inner.clock.nanos() - t0 > (queue_timeout_ms as i64) * 1_000_000;
                if l {
                    late.store(true, Ordering::Relaxed);
                }
                l
            };
            let i = match adm.acquire(prompt, priority.rank(), session, &gone_or_late) {
                Ok(i) => i,
                Err(_) if late.load(Ordering::Relaxed) => {
                    return Err(EngineError::Overloaded(format!(
                        "all {} slots of {} stayed busy for {queue_timeout_ms} ms (server.queue-timeout-ms)",
                        inner.slots.len(),
                        inner.name
                    )));
                }
                Err(a) => return Err(a.into()),
            };
            inner.slots[i].users.fetch_add(1, Ordering::AcqRel);
            let lease = Lease { inner: inner.clone(), index: i }; // before `restore`: a panic there still releases the slot
            self.restore(i, prompt);
            return Ok(lease);
        }
        let (i, donor) = self.choose(prompt);
        if let Some(d) = donor {
            let t0 = std::time::Instant::now();
            match inner.slots[i].engine.adopt_prefix(&inner.slots[d].engine, prompt) {
                Ok(got) if got > 0 => eprintln!(
                    "slots: copied a {}-token prefix of {} from slot {d} into slot {i} in {:.0} ms (slot {d} keeps its conversation)",
                    inner.slots[i].engine.cached_length(),
                    inner.name,
                    t0.elapsed().as_secs_f64() * 1e3
                ),
                Ok(_) => {}
                Err(e) => eprintln!("slots: prefix copy failed: {e}"),
            }
            inner.slots[d].users.fetch_sub(1, Ordering::AcqRel);
        }
        let lease = Lease { inner: inner.clone(), index: i };
        self.restore(i, prompt);
        Ok(lease)
    }

    fn restore(&self, i: usize, prompt: &[i32]) {
        if let Some(r) = &self.inner.restorer {
            r(&self.inner.slots[i].engine, i, prompt);
        }
    }

    /// The slot a request runs on, and the idle slot to copy its prompt's prefix from first. Both are reserved.
    fn choose(&self, prompt: &[i32]) -> (usize, Option<usize>) {
        let _g = self.inner.choose_lock.lock();
        let slots = &self.inner.slots;
        // a paged KV cache shares blocks through the pool's prefix tree, whichever slot runs the prompt: the engine takes over
        // what any slot or conversation computed, so no slot needs to be picked for its prefix and nothing is copied; the
        // slot whose own conversation the prompt continues still saves the table rebuild
        let paged = slots[0].engine.is_paged();
        let mut cont: Option<usize> = None;
        let mut cont_len = 0;
        let mut donor: Option<usize> = None;
        let mut donor_len = 0;
        let mut victim: Option<usize> = None;
        for (i, s) in slots.iter().enumerate() {
            if s.users.load(Ordering::Acquire) > 0 {
                continue;
            }
            let len = s.engine.cached_prefix(prompt);
            let all = s.engine.cached_length();
            if len > 0 && len >= all.min(prompt.len() - 1) && len > cont_len {
                cont = Some(i);
                cont_len = len;
            }
            if len > donor_len && !paged {
                donor = Some(i);
                donor_len = len;
            }
            if victim.is_none_or(|v| self.worth_less(i, v)) {
                victim = Some(i);
            }
        }
        let take = |i: usize| slots[i].users.fetch_add(1, Ordering::AcqRel);
        if let Some(c) = cont {
            if paged || cont_len >= donor_len {
                take(c);
                return (c, None);
            }
        }
        let Some(victim) = victim else {
            // all busy: wait for the one holding the longest prefix, else the least loaded
            let mut best = 0;
            let mut best_len: i64 = -1;
            for (i, s) in slots.iter().enumerate() {
                let len = s.engine.cached_prefix(prompt) as i64;
                if len > best_len || (len == best_len && s.users.load(Ordering::Acquire) < slots[best].users.load(Ordering::Acquire)) {
                    best = i;
                    best_len = len;
                }
            }
            take(best);
            return (best, None);
        };
        let Some(donor) = donor.filter(|&d| d != victim) else {
            take(victim);
            return (victim, None);
        };
        let victim_len = slots[victim].engine.cached_prefix(prompt);
        let donor_tail = slots[donor].engine.cached_length() - donor_len; // what the donor would lose if the prompt ran there
        if donor_len.saturating_sub(victim_len) < MIN_COPY || donor_tail < MIN_COPY {
            take(donor); // little to gain by copying, or little to lose: run on the donor itself
            return (donor, None);
        }
        take(victim);
        take(donor); // kept idle until the copy is done
        (victim, Some(donor))
    }

    /// Empty slots first, then the least recently used.
    fn worth_less(&self, a: usize, b: usize) -> bool {
        let s = &self.inner.slots;
        let la = s[a].engine.cached_length();
        let lb = s[b].engine.cached_length();
        if (la == 0) != (lb == 0) {
            return la == 0;
        }
        s[a].last_used.load(Ordering::Acquire) < s[b].last_used.load(Ordering::Acquire)
    }

    /// A paged model's slots keep their conversation's blocks referenced until they move on to another conversation. This
    /// gives the memory back (docs/24 §24.2.8): a slot idle for `idle_seconds` releases its blocks (the conversation stays in
    /// the pool's prefix tree), and when the pool runs out of blocks it asks every idle slot at once. Does nothing for a flat
    /// cache.
    pub fn enable_paged_housekeeping(&self, idle_seconds: u64) {
        let Some(pool) = self.first().kv_pool().cloned() else { return };
        let weak: Weak<Inner> = Arc::downgrade(&self.inner);
        pool.set_reclaimer(Some(Arc::new(move |g| {
            let Some(inner) = weak.upgrade() else { return false };
            let mut any = false;
            for s in &inner.slots {
                if s.users.load(Ordering::Acquire) == 0 && s.engine.reclaim(g) {
                    any = true;
                }
            }
            any
        })));
        if idle_seconds > 0 {
            let idle_ms = idle_seconds * 1000;
            let weak = Arc::downgrade(&self.inner);
            let period = Duration::from_millis((idle_ms / 4).clamp(100, 10_000));
            let h = std::thread::Builder::new()
                .name("kv-idle-release".into())
                .spawn(move || loop {
                    let Some(inner) = weak.upgrade() else { return };
                    {
                        let mut stopped = inner.stop.lock();
                        if !*stopped {
                            inner.stop_cv.wait_for(&mut stopped, period);
                        }
                        if *stopped {
                            return;
                        }
                    }
                    release_idle_of(&inner, idle_ms);
                })
                .expect("spawn the idle-release thread");
            *self.sweeper.lock() = Some(h);
        }
    }

    /// Releases the blocks of the slots no request holds and whose engine has been idle for `min_idle_ms`; true if any were freed.
    pub fn release_idle(&self, min_idle_ms: u64) -> bool {
        release_idle_of(&self.inner, min_idle_ms)
    }

    /// Stops the housekeeping and lets queued requests leave; the engines stay open (their owner closes them).
    pub fn stop(&self) {
        self.inner.closed.store(true, Ordering::Release);
        *self.inner.stop.lock() = true;
        self.inner.stop_cv.notify_all();
        if let Some(h) = self.sweeper.lock().take() {
            let _ = h.join();
        }
    }

    pub fn stopped(&self) -> bool {
        self.inner.closed.load(Ordering::Acquire)
    }
}

fn release_idle_of(inner: &Inner, min_idle_ms: u64) -> bool {
    let mut freed = 0;
    for s in &inner.slots {
        if s.users.load(Ordering::Acquire) == 0 {
            freed += s.engine.release_kv(min_idle_ms);
        }
    }
    freed > 0
}

impl Drop for SlotPool {
    fn drop(&mut self) {
        self.stop();
    }
}
