//! Port of `engine/PassPlanner.java`: what one mixed forward pass carries (docs/25 §25.2.3). Pure bookkeeping, no backend,
//! no threads, no clock: the caller passes `now`.
//!
//! Riders (decode and verify steps) go in by effective class then arrival; one prefill chunk takes the rest of the budget.
//! Aging lifts an item one class per `age_promote` waited.
#![forbid(unsafe_code)]

use super::error::{EngineError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// One token of a generating conversation (1 row).
    Decode,
    /// A speculative draft's `k + 1` tokens, all logits wanted.
    Verify,
    /// A slice of a prompt being prefilled.
    Chunk,
}

/// One piece of pending work. `reference` is the caller's handle, returned in the [`Pick`] (Java `Object ref`).
#[derive(Clone, Debug)]
pub struct Item<R> {
    pub reference: R,
    pub kind: Kind,
    /// Rows the item still needs (a chunk may be run in parts).
    pub rows: i32,
    /// Priority class, 0 = interactive (first).
    pub rank: i32,
    /// Clock nanos when it started waiting.
    pub enqueued: i64,
}

/// `rows` of `reference` go into the pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pick<R> {
    pub reference: R,
    pub kind: Kind,
    pub rows: i32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    /// Most rows in a pass.
    pub budget: i32,
    /// A chunk is trimmed to the leftover budget only if that is at least this many rows (or the chunk's own size).
    pub min_chunk: i32,
    /// Nanoseconds of waiting that lift an item one class; 0 = no aging.
    pub age_promote: i64,
    /// With a class-0 rider in the pass, a chunk of a lower class runs at most this many rows (0 = no cap).
    pub background_cap: i32,
}

impl Config {
    pub fn new(budget: i32, min_chunk: i32, age_promote: i64, background_cap: i32) -> Result<Config> {
        if budget < 1 {
            return Err(EngineError::invalid("a pass needs a budget of at least one row"));
        }
        Ok(Config { budget, min_chunk, age_promote, background_cap })
    }
}

/// The class of `it` at `now`: its rank lowered by one per `age_promote` waited (not below 0).
pub fn effective_rank<R>(it: &Item<R>, now: i64, cfg: &Config) -> i32 {
    if cfg.age_promote <= 0 {
        return it.rank;
    }
    let periods = (now - it.enqueued).max(0) / cfg.age_promote;
    (i64::from(it.rank) - periods).max(0) as i32
}

/// The picks of the next pass, the chunk (if any) first, then the riders by class and arrival. Empty when nothing is pending.
pub fn plan<R: Clone>(pending: &[Item<R>], now: i64, cfg: &Config) -> Vec<Pick<R>> {
    let (mut chunks, mut riders): (Vec<&Item<R>>, Vec<&Item<R>>) = pending.iter().partition(|i| i.kind == Kind::Chunk);
    let key = |it: &&Item<R>| (effective_rank(it, now, cfg), it.enqueued);
    riders.sort_by_key(key); // stable, like List.sort
    chunks.sort_by_key(key);
    let mut rider_picks = Vec::new();
    let mut used = 0;
    let mut interactive_rider = false;
    for r in &riders {
        if used + r.rows <= cfg.budget {
            rider_picks.push(Pick { reference: r.reference.clone(), kind: r.kind, rows: r.rows });
            used += r.rows;
            interactive_rider |= effective_rank(r, now, cfg) == 0;
        }
    }
    let mut out = Vec::new();
    if let Some(c) = chunks.first() {
        let mut room = cfg.budget - used;
        if cfg.background_cap > 0 && interactive_rider && effective_rank(c, now, cfg) > 0 {
            room = room.min(cfg.background_cap);
        }
        let rows = c.rows.min(room);
        if rows >= cfg.min_chunk.min(c.rows) {
            out.push(Pick { reference: c.reference.clone(), kind: Kind::Chunk, rows });
        }
    }
    out.extend(rider_picks);
    if out.is_empty() && !pending.is_empty() {
        // nothing fits the budget as it is: the oldest item goes alone (never a stall)
        let first = pending.iter().min_by_key(|i| i.enqueued).expect("pending is not empty");
        let rows = if first.kind == Kind::Chunk { first.rows.min(cfg.budget) } else { first.rows };
        out.push(Pick { reference: first.reference.clone(), kind: first.kind, rows });
    }
    out
}
