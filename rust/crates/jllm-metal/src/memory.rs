//! What the Metal device can hold, for the code that sizes things before a backend exists.
//!
//! Port of `metal/MetalMemory.java`: the default context length (`backend.ctx=auto`) needs the device's recommended
//! working set and what the open backends already keep resident.

use crate::metal::{Metal, OpenOptions};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};

static WORKING_SET: AtomicU64 = AtomicU64::new(u64::MAX); // MAX = not asked yet
static RESIDENT: AtomicI64 = AtomicI64::new(0);

const PROBE: &str = "kernel void jm_probe(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = 0.0f; }";

/// Metal's `recommendedMaxWorkingSetSize` (or the environment variable `JLLM_METAL_WORKING_SET_GB`, Java's
/// `-Djllm.metal.workingSetGb`), in bytes; 0 when it cannot be asked. Asked once per process with a context that
/// compiles one empty kernel, so it costs a few milliseconds.
pub fn working_set(opts: &OpenOptions) -> u64 {
    if let Ok(gb) = std::env::var("JLLM_METAL_WORKING_SET_GB")
        && let Ok(v) = gb.trim().parse::<f64>()
            && v > 0.0 {
                return (v * 1e9) as u64;
            }
    let cached = WORKING_SET.load(Ordering::Relaxed);
    if cached != u64::MAX {
        return cached;
    }
    let ws = match Metal::create_from_source(opts, PROBE) {
        Ok(m) => m.recommended_working_set(),
        Err(_) => 0,
    };
    WORKING_SET.store(ws, Ordering::Relaxed);
    ws
}

/// A backend reports the bytes it keeps resident on the GPU (`+n` when it allocates, `-n` when it frees).
///
/// Minimal stand-in for `DeviceLedger.java` (work package X5, which also needs `ModelWeights` to count shared weights
/// once): only a running total, no per-weights de-duplication.
pub fn ledger_add(bytes: i64) {
    RESIDENT.fetch_add(bytes, Ordering::Relaxed);
}

/// GPU-resident bytes of every open Metal backend of this process, as far as they reported them with [`ledger_add`].
pub fn resident_bytes() -> u64 {
    RESIDENT.load(Ordering::Relaxed).max(0) as u64
}
