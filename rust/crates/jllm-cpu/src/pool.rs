//! Port of cpu/ThreadPool.java: low-latency fork/join for the forward pass.
//!
//! A decode step issues a few hundred small parallel loops, so workers spin briefly between jobs instead of
//! parking, and the calling thread takes part in every job. Jobs are not objects: the pool holds one set of job
//! fields (body, size, chunk) that the caller writes before publishing the job, and one atomic `next` packing the
//! job's epoch (high 32 bits), its task count (16 bits) and the next task index (low 16 bits). A claim
//! (`fetch_add`) is valid when its index is below its own task count, which the thread sees in the same atomic
//! value; only then does it read the job fields, and then that job is provably still running (its claimed task is
//! not done), so the fields are the job's own. A thread that lagged behind the end of one job and claims a task of
//! the next one therefore just reloads the fields and runs it. Nothing is allocated per call.
//!
//! The first panic a task throws is kept and resumed on the caller once every task has been claimed; tasks claimed
//! after it are skipped (they are counted as done without running).
//!
//! Not rayon (docs/30 §30.3): rayon's per-job overhead is too high for hundreds of tiny loops per token.
//!
//! One caller at a time: `for_range` takes a lock for the job fields, so two threads sharing a pool take turns, and
//! a body that calls `for_range` on its own pool deadlocks (it did in Java too: the job fields are single).

use std::any::Any;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle, Thread};
use std::time::{Duration, Instant};

/// How long an idle worker spins before it parks (Java: `SPIN_NANOS = 200_000`).
const SPIN: Duration = Duration::from_micros(200);

/// Tasks per job are capped so that the index can never carry into the task-count bits (at most one over-claim
/// per thread).
const MAX_TASKS: usize = 0xFFFF - 256;

/// The loop body of a job: `body(start, end)` over a contiguous range of items.
type Body<'a> = dyn Fn(usize, usize) + Sync + 'a;

struct Shared {
    /// `epoch << 32 | tasks << 16 | next task index`.
    next: AtomicU64,
    done: AtomicU32,
    closed: AtomicBool,
    has_error: AtomicBool,
    error: Mutex<Option<Box<dyn Any + Send>>>,
    // the current job; written by the caller before it publishes the epoch in `next`, read by the workers after
    // they have made a valid claim of that epoch (the atomic orders the two)
    /// Points at a `&Body` on the caller's stack (a thin pointer to a fat reference: nothing is allocated).
    body: AtomicPtr<()>,
    n: AtomicUsize,
    chunk: AtomicUsize,
    /// One flag per worker: set while it is about to park or parked, so the caller knows whom to unpark.
    parked: Vec<AtomicBool>,
    handles: OnceLock<Vec<Thread>>,
}

pub struct ThreadPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    threads: usize,
    /// The caller-side job state (the epoch counter), also serializes callers.
    epoch: Mutex<u64>,
}

impl ThreadPool {
    /// A pool of `threads` threads in total: `threads - 1` workers plus whoever calls [`ThreadPool::for_range`].
    pub fn new(threads: usize) -> ThreadPool {
        let threads = threads.max(1);
        let shared = Arc::new(Shared {
            next: AtomicU64::new(0),
            done: AtomicU32::new(0),
            closed: AtomicBool::new(false),
            has_error: AtomicBool::new(false),
            error: Mutex::new(None),
            body: AtomicPtr::new(std::ptr::null_mut()),
            n: AtomicUsize::new(0),
            chunk: AtomicUsize::new(0),
            parked: (0..threads - 1).map(|_| AtomicBool::new(false)).collect(),
            handles: OnceLock::new(),
        });
        let mut workers = Vec::with_capacity(threads - 1);
        if crate::pinning::enabled() {
            // slot 0 is the caller (which takes part in every job); workers take slots 1..
            crate::pinning::apply_current(0);
        }
        for i in 0..threads - 1 {
            let s = Arc::clone(&shared);
            let slot = i + 1;
            workers.push(
                thread::Builder::new()
                    .name(format!("jllm-cpu-{i}"))
                    .spawn(move || {
                        if crate::pinning::enabled() {
                            crate::pinning::apply_current(slot);
                        }
                        worker_main(&s, i)
                    })
                    .expect("cannot start a pool thread"),
            );
        }
        let _ = shared.handles.set(workers.iter().map(|w| w.thread().clone()).collect());
        ThreadPool { shared, workers, threads, epoch: Mutex::new(0) }
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Runs `body(start, end)` over `[0, n)` split into contiguous chunks of at least `grain` items (at most
    /// `4 * threads` tasks).
    pub fn for_range<F: Fn(usize, usize) + Sync>(&self, n: usize, grain: usize, body: F) {
        let tasks = (self.threads * 4).min((n / grain.max(1)).max(1));
        self.run(n, tasks, &body);
    }

    /// Runs `body` over `[0, n)` in chunks of exactly `chunk` items with no cap on the number of tasks (but
    /// 65 279). For loops whose items have very uneven cost (causal attention: later tokens see more keys) the fine
    /// grain keeps the tail short, since threads keep pulling small chunks until the last one is handed out.
    pub fn for_range_fine<F: Fn(usize, usize) + Sync>(&self, n: usize, chunk: usize, body: F) {
        let chunk = chunk.max(1);
        self.run(n, n.div_ceil(chunk).max(1), &body);
    }

    fn run(&self, n: usize, tasks: usize, body: &Body<'_>) {
        if tasks <= 1 || self.threads == 1 {
            body(0, n);
            return;
        }
        let tasks = tasks.min(MAX_TASKS);
        let sh = &*self.shared;
        let mut epoch = self.epoch.lock().unwrap_or_else(|e| e.into_inner());
        // The job fields: a pointer to this stack slot, which holds the fat reference to the body.
        let slot: &Body<'_> = body;
        sh.body.store(&slot as *const &Body<'_> as *mut (), Ordering::Relaxed);
        sh.n.store(n, Ordering::Relaxed);
        sh.chunk.store(n.div_ceil(tasks), Ordering::Relaxed);
        sh.has_error.store(false, Ordering::Relaxed);
        sh.done.store(0, Ordering::Relaxed);
        *epoch += 1;
        let e = *epoch & 0xFFFF_FFFF;
        // publishes the fields above (workers claim with Acquire); SeqCst pairs with the workers' parked flags
        sh.next.store(e << 32 | (tasks as u64) << 16, Ordering::SeqCst);
        if let Some(h) = sh.handles.get() {
            for (i, t) in h.iter().enumerate() {
                if sh.parked[i].load(Ordering::SeqCst) {
                    t.unpark();
                }
            }
        }
        work(sh, e);
        let mut spins = 0u32;
        while (sh.done.load(Ordering::Acquire) as usize) < tasks {
            std::hint::spin_loop();
            spins += 1;
            if spins > 1 << 16 {
                // a worker was preempted (an oversubscribed machine): let it run instead of burning its time slice
                thread::yield_now();
                spins = 0;
            }
        }
        // every task is done, so no thread touches the job fields until the next job is published
        if sh.has_error.load(Ordering::Acquire) {
            let err = sh.error.lock().unwrap_or_else(|e| e.into_inner()).take();
            drop(epoch);
            if let Some(p) = err {
                panic::resume_unwind(p);
            }
        }
    }
}

/// Claims and runs tasks until a claim comes back past the end of its job; moves on to a newer job if a claim
/// belongs to one (see the module comment). Returns the epoch of the last job it worked on.
fn work(sh: &Shared, mut e: u64) -> u64 {
    let mut body: Option<&Body<'_>> = None;
    let mut n = 0usize;
    let mut chunk = 0usize;
    loop {
        let v = sh.next.fetch_add(1, Ordering::AcqRel);
        let t = (v & 0xFFFF) as usize;
        if t >= ((v >> 16) & 0xFFFF) as usize {
            return e;
        }
        let ve = v >> 32;
        if ve != e || body.is_none() {
            // a valid claim of job `ve`: it is still running, so the fields are its own
            e = ve;
            let p = sh.body.load(Ordering::Relaxed) as *const &Body<'_>;
            // SAFETY: `p` points at the `slot` of the `run` call of job `ve`. That call does not return before
            // `done == tasks`, and this claimed task is not done yet, so the slot (and the body it refers to) is
            // alive. The lifetime of the body is erased here on purpose: it only lives as long as that `run`.
            body = Some(unsafe { *p });
            n = sh.n.load(Ordering::Relaxed);
            chunk = sh.chunk.load(Ordering::Relaxed);
        }
        if !sh.has_error.load(Ordering::Acquire) {
            let s = t * chunk;
            // the last tasks of a job can start past the end when chunk * tasks overshoots n (n = 896, 40 tasks)
            if s < n {
                let b = body.unwrap();
                if let Err(p) = panic::catch_unwind(AssertUnwindSafe(|| b(s, n.min(s + chunk)))) {
                    let mut slot = sh.error.lock().unwrap_or_else(|e| e.into_inner());
                    if slot.is_none() {
                        *slot = Some(p);
                    }
                    sh.has_error.store(true, Ordering::Release);
                }
            }
        }
        sh.done.fetch_add(1, Ordering::Release);
    }
}

fn worker_main(sh: &Shared, index: usize) {
    let mut last = 0u64;
    while !sh.closed.load(Ordering::Acquire) {
        let e = sh.next.load(Ordering::Acquire) >> 32;
        if e != last {
            last = work(sh, e);
            continue;
        }
        let deadline = Instant::now() + SPIN;
        while sh.next.load(Ordering::Acquire) >> 32 == last
            && !sh.closed.load(Ordering::Acquire)
            && Instant::now() < deadline
        {
            std::hint::spin_loop();
        }
        if sh.next.load(Ordering::Acquire) >> 32 == last && !sh.closed.load(Ordering::Acquire) {
            sh.parked[index].store(true, Ordering::SeqCst);
            // re-check after publishing `parked` (pairs with `run`); park() returns at once if an unpark came first
            if sh.next.load(Ordering::SeqCst) >> 32 == last && !sh.closed.load(Ordering::SeqCst) {
                thread::park();
            }
            sh.parked[index].store(false, Ordering::SeqCst);
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.closed.store(true, Ordering::SeqCst);
        for w in &self.workers {
            w.thread().unpark();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicI64;

    #[test]
    fn covers_every_item_once() {
        for threads in [1, 2, 3, 8] {
            let pool = ThreadPool::new(threads);
            for n in [0usize, 1, 5, 16, 17, 896, 10_000] {
                let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
                pool.for_range(n, 1, |s, e| {
                    for h in &hits[s..e] {
                        h.fetch_add(1, Ordering::Relaxed);
                    }
                });
                assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "threads {threads} n {n}");
                let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
                pool.for_range_fine(n, 7, |s, e| {
                    for h in &hits[s..e] {
                        h.fetch_add(1, Ordering::Relaxed);
                    }
                });
                assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "fine, threads {threads} n {n}");
            }
        }
    }

    #[test]
    fn many_small_jobs_back_to_back() {
        // the case the packed counter exists for: threads that lag behind the end of one job claim tasks of the next
        let pool = ThreadPool::new(4);
        let total = AtomicI64::new(0);
        let mut expect = 0i64;
        for round in 0..20_000i64 {
            let n = (round % 37 + 1) as usize;
            pool.for_range(n, 1, |s, e| {
                total.fetch_add((e - s) as i64 * (round + 1), Ordering::Relaxed);
            });
            expect += n as i64 * (round + 1);
        }
        assert_eq!(total.load(Ordering::Relaxed), expect);
    }

    #[test]
    fn parks_after_the_spin_and_wakes_again() {
        let pool = ThreadPool::new(3);
        let count = AtomicUsize::new(0);
        for _ in 0..3 {
            thread::sleep(Duration::from_millis(5)); // longer than the 200 us spin: the workers are parked
            pool.for_range(100, 1, |s, e| {
                count.fetch_add(e - s, Ordering::Relaxed);
            });
        }
        assert_eq!(count.load(Ordering::Relaxed), 300);
    }

    #[test]
    fn first_panic_is_rethrown_and_the_pool_survives() {
        let pool = ThreadPool::new(4);
        let r = panic::catch_unwind(AssertUnwindSafe(|| {
            pool.for_range(100, 1, |s, _| {
                if s >= 50 {
                    panic!("boom {s}");
                }
            });
        }));
        let msg = r.unwrap_err();
        let text = msg.downcast_ref::<String>().cloned().unwrap_or_default();
        assert!(text.starts_with("boom "), "{text}");
        // still usable
        let c = AtomicUsize::new(0);
        pool.for_range(64, 1, |s, e| {
            c.fetch_add(e - s, Ordering::Relaxed);
        });
        assert_eq!(c.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn uneven_chunks_do_not_overrun() {
        // n = 896 in 40 tasks: chunk 23, the last tasks start past the end
        let pool = ThreadPool::new(10);
        let c = AtomicUsize::new(0);
        pool.for_range_fine(896, 23, |s, e| {
            assert!(e <= 896 && s < e);
            c.fetch_add(e - s, Ordering::Relaxed);
        });
        assert_eq!(c.load(Ordering::Relaxed), 896);
    }
}
