//! One budget for the GPU's share of memory: the weights (with the MoE experts that stay on the CPU), the KV blocks, and
//! everything else (activations, scratch, other models).
//!
//! Port of `metal/MemoryPlanner.java` (docs/26 §26.2.6). Two things can give the KV room, and the planner picks the
//! cheaper by cost per generated token:
//!
//! * **experts to the CPU** ([`crate::expert_placement::plan`]): the coldest experts first; the cost is independent of
//!   the context length;
//! * **streaming the KV** (the cache lives in host memory and one layer at a time is copied to the GPU): the GPU then
//!   needs only the two windows, but every token copies the whole cache, so the cost grows with the context.
//!
//! Experts are far cheaper per byte at long contexts, so the plan keeps the KV resident and moves experts until even the
//! last expert would cost more than streaming does. [`Hysteresis`] stops a plan from flapping, [`next_cap`] grows a
//! block pool's cap, and [`describe`] writes the two load-log lines.

use crate::expert_placement::{self as ep, Costs};
use crate::java::fixed;

/// Default host-to-GPU copy bandwidth of streamed KV, bytes per microsecond (30 GB/s; `-Djllm.metal.stageBytesPerUs`).
pub const STAGE_BYTES_PER_US: f64 = 30e3;

/// Resident on the GPU, or streamed from host memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Resident,
    Streamed,
}

impl Mode {
    /// The Java enum constant's name, as the load log prints it lower-cased.
    pub fn name(self) -> &'static str {
        match self {
            Mode::Resident => "RESIDENT",
            Mode::Streamed => "STREAMED",
        }
    }
}

/// What the planner decides from (Java `MemoryPlanner.Inputs`).
#[derive(Clone, Debug, PartialEq)]
pub struct Inputs {
    /// Bytes the GPU may hold (Metal's recommended working set).
    pub budget: i64,
    /// Bytes on the GPU that are neither experts nor KV: the other weights, activations and scratch, other models.
    pub fixed: i64,
    /// Bytes of one expert of layer l (0 for a dense layer).
    pub expert_bytes: Vec<i64>,
    /// Experts of layer l.
    pub experts: Vec<i32>,
    /// Experts per token of layer l.
    pub top_k: Vec<i32>,
    /// Picks per expert (`None` for none; a `None` row for a layer).
    pub usage: Option<Vec<Option<Vec<i64>>>>,
    /// KV bytes of one position, all layers.
    pub kv_per_position: i64,
    /// Positions the resident KV has to hold.
    pub kv_positions: i64,
    /// Whether a slot may stream its KV instead.
    pub can_stream: bool,
    /// GPU bytes the streaming windows take (all slots).
    pub window_bytes: i64,
    /// Decoder layers (one command buffer each when streaming).
    pub layers: i32,
    /// Context length the streaming cost is figured at.
    pub typical_positions: i64,
    /// Measured or estimated copy bandwidth of the streaming.
    pub stage_bytes_per_us: f64,
}

/// The decision (Java `MemoryPlanner.Plan`).
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub mode: Mode,
    /// The experts left on the CPU, `cold[l][e]`; `None` for a dense layer.
    pub cold: Vec<Option<Vec<bool>>>,
    /// Bytes of those experts.
    pub expert_bytes_on_cpu: i64,
    /// KV bytes on the GPU in this plan (the resident cache, or the windows).
    pub kv_gpu_bytes: i64,
    /// Everything the plan puts on the GPU.
    pub gpu_bytes: i64,
    /// Whether `gpu_bytes` is within the budget.
    pub fits: bool,
    /// The planner's cost per token of the CPU experts, microseconds.
    pub expert_cost_us: f64,
    /// The cost per token of streaming the KV at `typical_positions` (0 when resident).
    pub stream_cost_us: f64,
    /// Why the plan moves what it moves, for the log.
    pub why: String,
}

impl Plan {
    /// `expert_cost_us + stream_cost_us`.
    pub fn cost_us(&self) -> f64 {
        self.expert_cost_us + self.stream_cost_us
    }
}

/// Bytes of every expert of every layer (dense layers count 0).
pub fn total_expert_bytes(i: &Inputs) -> i64 {
    i.expert_bytes.iter().zip(&i.experts).map(|(b, e)| b * *e as i64).sum()
}

fn bytes_of(cold: &[Option<Vec<bool>>], expert_bytes: &[i64]) -> i64 {
    let mut b = 0;
    for (l, row) in cold.iter().enumerate() {
        if let Some(row) = row {
            for c in row {
                if *c {
                    b += expert_bytes[l];
                }
            }
        }
    }
    b
}

/// The cheaper of keeping `kv_positions` of KV resident and streaming it, under the budget.
pub fn plan(i: &Inputs, costs: &Costs) -> Plan {
    let expert_total = total_expert_bytes(i);
    let kv_resident = i.kv_per_position * i.kv_positions;
    let resident = candidate(i, costs, Mode::Resident, kv_resident, expert_total, 0.0);
    if !i.can_stream || i.kv_per_position == 0 {
        return resident;
    }
    let per_token = i.layers as f64 * costs.sync_us
        + (i.typical_positions as f64) * (i.kv_per_position as f64) / f64::max(1e-9, i.stage_bytes_per_us);
    let streamed = candidate(i, costs, Mode::Streamed, i.window_bytes, expert_total, per_token);
    if resident.fits && (!streamed.fits || resident.cost_us() <= streamed.cost_us()) {
        return resident;
    }
    if streamed.fits {
        return streamed;
    }
    // neither fits: the one that overshoots less
    if resident.gpu_bytes <= streamed.gpu_bytes {
        resident
    } else {
        streamed
    }
}

fn candidate(i: &Inputs, costs: &Costs, mode: Mode, kv_gpu: i64, expert_total: i64, stream_cost: f64) -> Plan {
    let need = i.fixed + expert_total + kv_gpu - i.budget;
    let usage = i.usage.as_deref();
    let cold = ep::plan(costs, need, &i.expert_bytes, &i.experts, &i.top_k, usage);
    let moved = bytes_of(&cold, &i.expert_bytes);
    let gpu = i.fixed + expert_total - moved + kv_gpu;
    let ec = ep::cost(costs, &cold, &i.expert_bytes, &i.experts, &i.top_k, usage);
    let why = if need <= 0 {
        "everything fits".to_string()
    } else {
        format!("{} GB over the budget: {} GB of experts to the CPU", fixed(need as f64 / 1e9, 1), fixed(moved as f64 / 1e9, 1))
    };
    Plan {
        mode,
        cold,
        expert_bytes_on_cpu: moved,
        kv_gpu_bytes: kv_gpu,
        gpu_bytes: gpu,
        fits: gpu <= i.budget,
        expert_cost_us: ec,
        stream_cost_us: stream_cost,
        why,
    }
}

/// Keeps the plan from changing back and forth: a new plan replaces the current one only when the current one no
/// longer fits, or when it is cheaper by at least `min_gain` (a fraction of the current cost) and `min_interval_nanos`
/// have passed since the last change.
#[derive(Clone, Debug)]
pub struct Hysteresis {
    min_gain: f64,
    min_interval_nanos: i64,
    last_change: i64,
    changed: bool,
}

impl Hysteresis {
    pub fn new(min_gain: f64, min_interval_nanos: i64) -> Hysteresis {
        Hysteresis { min_gain, min_interval_nanos, last_change: 0, changed: false }
    }

    /// Whether the new plan is accepted at time `now_nanos`; an accepted plan restarts the interval.
    pub fn accept(&mut self, current_fits: bool, current_cost_us: f64, new_cost_us: f64, now_nanos: i64) -> bool {
        let ok = !current_fits
            || ((!self.changed || now_nanos.wrapping_sub(self.last_change) >= self.min_interval_nanos)
                && new_cost_us < (1.0 - self.min_gain) * current_cost_us);
        if ok {
            self.last_change = now_nanos;
            self.changed = true;
        }
        ok
    }
}

/// The hot cap, in blocks, a pool should get next: it grows by `growth` (at least to hold what is committed with the
/// same headroom) once the committed blocks pass `high` of the cap, never beyond `full`; unchanged otherwise.
pub fn next_cap(cap: i32, committed: i32, full: i32, high: f64, growth: f64) -> i32 {
    if cap >= full || (committed as f64) < high * (cap as f64) {
        return cap;
    }
    let grown = f64::max(cap as f64 * growth, committed as f64 * growth).ceil() as i64;
    (((cap as i64) + 1).max(grown)).min(full as i64) as i32
}

/// One line per component, for the load log.
pub fn describe(i: &Inputs, p: &Plan) -> Vec<String> {
    vec![
        format!(
            "budget {} GB: fixed {} GB, experts {} GB ({} GB on the CPU), KV {} GB on the GPU ({})",
            fixed(i.budget as f64 / 1e9, 1),
            fixed(i.fixed as f64 / 1e9, 1),
            fixed(total_expert_bytes(i) as f64 / 1e9, 1),
            fixed(p.expert_bytes_on_cpu as f64 / 1e9, 1),
            fixed(p.kv_gpu_bytes as f64 / 1e9, 1),
            p.mode.name().to_lowercase()
        ),
        format!(
            "cost per token: experts {} us + streaming {} us; {}{}",
            fixed(p.expert_cost_us, 0),
            fixed(p.stream_cost_us, 0),
            p.why,
            if p.fits { "" } else { "; DOES NOT FIT" }
        ),
    ]
}
