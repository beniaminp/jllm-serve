//! What the Metal device can hold, for the code that sizes things before a backend exists.
//!
//! Port of `metal/MetalMemory.java`: the default context length (`backend.ctx=auto`) needs the device's recommended
//! working set. The live-backend accounting is [`crate::ledger::DeviceLedger`].

use crate::metal::{Metal, OpenOptions};
use std::sync::atomic::{AtomicU64, Ordering};

static WORKING_SET: AtomicU64 = AtomicU64::new(u64::MAX); // MAX = not asked yet

const PROBE: &str = "kernel void jm_probe(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = 0.0f; }";

/// Metal's `recommendedMaxWorkingSize` (or the environment variable `JLLM_METAL_WORKING_SET_GB`, Java's
/// `-Djllm.metal.workingSetGb`), in bytes; 0 when it cannot be asked. Asked once per process with a context that
/// compiles one empty kernel, so it costs a few milliseconds.
pub fn working_set(opts: &OpenOptions) -> u64 {
    if let Ok(gb) = std::env::var("JLLM_METAL_WORKING_SET_GB")
        && let Ok(v) = gb.trim().parse::<f64>()
        && v > 0.0
    {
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
