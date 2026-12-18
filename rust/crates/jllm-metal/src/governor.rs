//! The memory planner's running state for one model: when it last looked, how soon it may look again after a refusal,
//! the [`Hysteresis`] that keeps expert moves from flapping, and the last decisions for the console.
//!
//! Port of `metal/MemoryGovernor.java`. The Java class reads `-Djllm.metal.planCheckMs` and `planRetryMs`; here the
//! intervals are arguments ([`MemoryGovernor::with_intervals`]) so the settings layer can supply them.

use crate::planner::Hysteresis;
use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

/// Default `planCheckMs`: the pool is looked at most this often (nanoseconds).
pub const CHECK_NANOS: i64 = 2_000 * 1_000_000;
/// Default `planRetryMs`: after a refusal the same growth is not tried again for this long (nanoseconds).
pub const RETRY_NANOS: i64 = 30_000 * 1_000_000;
/// The hysteresis of expert moves: a 20 % gain, at most one change per 30 s.
pub const HYSTERESIS_MIN_GAIN: f64 = 0.2;
pub const HYSTERESIS_MIN_INTERVAL_NANOS: i64 = 30_000_000_000;
/// The history kept for the console.
pub const HISTORY_LIMIT: usize = 40;

/// One line of the plan history (Java: a `LinkedHashMap` with `atMillis`, `kind`, `detail`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryEntry {
    pub at_millis: i64,
    pub kind: String,
    pub detail: String,
}

#[derive(Debug, Default)]
struct State {
    last_check: i64,
    retry_at: i64,
    history: VecDeque<HistoryEntry>,
}

/// Shared by the slots of a model, or private to a streaming slot.
#[derive(Debug)]
pub struct MemoryGovernor {
    check_nanos: i64,
    retry_nanos: i64,
    state: Mutex<State>,
    hysteresis: Mutex<Hysteresis>,
    plan: Mutex<Vec<String>>,
}

impl Default for MemoryGovernor {
    fn default() -> Self {
        MemoryGovernor::new()
    }
}

impl MemoryGovernor {
    /// The Java defaults (2 s, 30 s, 20 % and 30 s hysteresis); `JLLM_METAL_PLAN_CHECK_MS` /
    /// `JLLM_METAL_PLAN_RETRY_MS` override the two intervals as Java's `jllm.metal.planCheckMs` / `planRetryMs` do.
    pub fn new() -> MemoryGovernor {
        let ms = |name: &str, def: i64| -> i64 {
            std::env::var(name)
                .ok()
                .and_then(|s| s.trim().parse::<i64>().ok())
                .map_or(def, |v| v.saturating_mul(1_000_000))
        };
        MemoryGovernor::with_intervals(
            ms("JLLM_METAL_PLAN_CHECK_MS", CHECK_NANOS / 1_000_000),
            ms("JLLM_METAL_PLAN_RETRY_MS", RETRY_NANOS / 1_000_000),
        )
    }

    pub fn with_intervals(check_nanos: i64, retry_nanos: i64) -> MemoryGovernor {
        MemoryGovernor {
            check_nanos,
            retry_nanos,
            state: Mutex::new(State::default()),
            hysteresis: Mutex::new(Hysteresis::new(HYSTERESIS_MIN_GAIN, HYSTERESIS_MIN_INTERVAL_NANOS)),
            plan: Mutex::new(Vec::new()),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Whether it is time to look at the pool again (and marks the look when it is).
    pub fn due(&self, now: i64) -> bool {
        let mut s = self.state();
        if now.wrapping_sub(s.last_check) < self.check_nanos || now < s.retry_at {
            return false;
        }
        s.last_check = now;
        true
    }

    /// Do not try the same growth again before the retry interval has passed.
    pub fn back_off(&self, now: i64) {
        self.state().retry_at = now.wrapping_add(self.retry_nanos);
    }

    /// Records a decision and prints it on stderr (`Metal memory plan: kind: detail`).
    pub fn record(&self, kind: &str, detail: &str) {
        let at_millis = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0);
        {
            let mut s = self.state();
            s.history.push_back(HistoryEntry { at_millis, kind: kind.to_string(), detail: detail.to_string() });
            while s.history.len() > HISTORY_LIMIT {
                s.history.pop_front();
            }
        }
        eprintln!("Metal memory plan: {kind}: {detail}");
    }

    /// The recorded decisions, oldest first.
    pub fn history(&self) -> Vec<HistoryEntry> {
        self.state().history.iter().cloned().collect()
    }

    /// Whether a new expert plan replaces the current one (see [`Hysteresis::accept`]).
    pub fn accept_plan(&self, current_fits: bool, current_cost_us: f64, new_cost_us: f64, now_nanos: i64) -> bool {
        let mut h = self.hysteresis.lock().unwrap_or_else(|p| p.into_inner());
        h.accept(current_fits, current_cost_us, new_cost_us, now_nanos)
    }

    /// The lines of the current plan, for the console.
    pub fn set_plan(&self, lines: &[String]) {
        *self.plan.lock().unwrap_or_else(|p| p.into_inner()) = lines.to_vec();
    }

    pub fn plan(&self) -> Vec<String> {
        self.plan.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }
}
