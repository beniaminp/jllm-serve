//! A clock the scheduler policy can be tested with (docs/30 §30.7.4: "build a deterministic-clock harness").
//!
//! Java reads `System.nanoTime()` inside `Admission` and `SlotPool`; here they ask a [`Clock`], so
//! `SchedulerPolicyTest` becomes a script of `advance` calls. Real waiting (`Condvar` timeouts) stays real time.
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

/// Monotonic nanoseconds from an arbitrary origin (Java `System.nanoTime()`).
pub trait Clock: Send + Sync {
    fn nanos(&self) -> i64;
}

/// The real clock.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn nanos(&self) -> i64 {
        static ORIGIN: OnceLock<Instant> = OnceLock::new();
        // an origin a little before the first call keeps early values away from 0 like a real nanoTime
        ORIGIN.get_or_init(Instant::now).elapsed().as_nanos() as i64 + 1_000_000_000
    }
}

/// A clock that moves only when told to.
#[derive(Debug, Default)]
pub struct ManualClock(AtomicI64);

impl ManualClock {
    pub fn new(start_nanos: i64) -> Self {
        ManualClock(AtomicI64::new(start_nanos))
    }

    pub fn advance_nanos(&self, d: i64) {
        self.0.fetch_add(d, Ordering::SeqCst);
    }

    pub fn advance_ms(&self, ms: i64) {
        self.advance_nanos(ms * 1_000_000);
    }

    pub fn set(&self, nanos: i64) {
        self.0.store(nanos, Ordering::SeqCst);
    }
}

impl Clock for ManualClock {
    fn nanos(&self) -> i64 {
        self.0.load(Ordering::SeqCst)
    }
}
