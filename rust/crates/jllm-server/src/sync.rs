//! Small synchronisation helpers (std only): the connection semaphore and the bounded chunk queue of a stream.

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Locks, ignoring poisoning: a panicking handler must not take the whole server down with it.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// `java.util.concurrent.Semaphore` with the two operations the accept loop needs.
pub(crate) struct Semaphore {
    permits: Mutex<usize>,
    cv: Condvar,
}

impl Semaphore {
    pub(crate) fn new(n: usize) -> Self {
        Semaphore { permits: Mutex::new(n), cv: Condvar::new() }
    }

    /// `tryAcquire(timeout)`.
    pub(crate) fn try_acquire(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut p = lock(&self.permits);
        while *p == 0 {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            p = self.cv.wait_timeout(p, deadline - now).unwrap_or_else(|e| e.into_inner()).0;
        }
        *p -= 1;
        true
    }

    pub(crate) fn release(&self) {
        *lock(&self.permits) += 1;
        self.cv.notify_one();
    }

    #[cfg(test)]
    pub(crate) fn available(&self) -> usize {
        *lock(&self.permits)
    }
}

/// An item of a stream's queue: bytes for the socket, or the end marker.
pub(crate) enum Item {
    Bytes(Vec<u8>),
    End,
}

struct QueueState {
    items: VecDeque<Item>,
    /// Why the writer stopped (a socket write failed).
    failure: Option<String>,
    /// The writer thread has finished (normally or not) and no longer touches the output stream.
    done: bool,
}

/// The bounded queue between the producer (the engine thread) and the writer thread of a stream
/// (`ArrayBlockingQueue` of 256 chunks plus the thread's lifecycle in Java).
pub(crate) struct ChunkQueue {
    state: Mutex<QueueState>,
    not_empty: Condvar,
    not_full: Condvar,
    done_cv: Condvar,
    capacity: usize,
}

/// Outcome of [`ChunkQueue::offer`].
pub(crate) enum Offer {
    Queued,
    /// The writer failed (or the stream was dropped) while we waited or before.
    Failed(String),
    TimedOut,
}

impl ChunkQueue {
    pub(crate) fn new(capacity: usize) -> Self {
        ChunkQueue {
            state: Mutex::new(QueueState { items: VecDeque::new(), failure: None, done: false }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
            done_cv: Condvar::new(),
            capacity,
        }
    }

    pub(crate) fn failure(&self) -> Option<String> {
        lock(&self.state).failure.clone()
    }

    /// `offer(item, timeout)` / `put(item)` (timeout `None` = wait forever).
    pub(crate) fn offer(&self, item: Item, timeout: Option<Duration>) -> Offer {
        let deadline = timeout.map(|t| Instant::now() + t);
        let mut s = lock(&self.state);
        loop {
            if let Some(f) = &s.failure {
                return Offer::Failed(f.clone());
            }
            if s.items.len() < self.capacity {
                s.items.push_back(item);
                self.not_empty.notify_one();
                return Offer::Queued;
            }
            s = match deadline {
                None => self.not_full.wait(s).unwrap_or_else(|e| e.into_inner()),
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return Offer::TimedOut;
                    }
                    self.not_full.wait_timeout(s, d - now).unwrap_or_else(|e| e.into_inner()).0
                }
            };
        }
    }

    /// Writer side: blocks for the next item; also reports whether the queue is empty afterwards (flush point).
    pub(crate) fn take(&self) -> (Item, bool) {
        let mut s = lock(&self.state);
        loop {
            if let Some(i) = s.items.pop_front() {
                self.not_full.notify_one();
                return (i, s.items.is_empty());
            }
            s = self.not_empty.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// The writer's last act: records a failure (dropping what is queued so a blocked producer wakes up) and
    /// marks the writer finished.
    pub(crate) fn finish(&self, failure: Option<String>) {
        let mut s = lock(&self.state);
        if failure.is_some() {
            s.failure = failure;
            s.items.clear();
        }
        s.done = true;
        self.not_full.notify_all();
        self.done_cv.notify_all();
    }

    /// `writer.join(timeout)`; true when the writer finished in time.
    pub(crate) fn wait_done(&self, timeout: Option<Duration>) -> bool {
        let deadline = timeout.map(|t| Instant::now() + t);
        let mut s = lock(&self.state);
        while !s.done {
            s = match deadline {
                None => self.done_cv.wait(s).unwrap_or_else(|e| e.into_inner()),
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return false;
                    }
                    self.done_cv.wait_timeout(s, d - now).unwrap_or_else(|e| e.into_inner()).0
                }
            };
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semaphore_counts() {
        let s = Semaphore::new(1);
        assert!(s.try_acquire(Duration::from_millis(1)));
        assert!(!s.try_acquire(Duration::from_millis(5)));
        s.release();
        assert_eq!(s.available(), 1);
    }

    #[test]
    fn queue_times_out_when_full_and_wakes_on_failure() {
        let q = ChunkQueue::new(1);
        assert!(matches!(q.offer(Item::Bytes(vec![1]), Some(Duration::from_millis(5))), Offer::Queued));
        assert!(matches!(q.offer(Item::Bytes(vec![2]), Some(Duration::from_millis(5))), Offer::TimedOut));
        q.finish(Some("x".into()));
        assert!(matches!(q.offer(Item::Bytes(vec![3]), None), Offer::Failed(_)));
        assert!(q.wait_done(Some(Duration::from_millis(1))));
    }
}
