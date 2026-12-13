//! Port of `kv/KvReports.java`: JSON-ready descriptions of a pool and its tiers for the console and the memory endpoint
//! (docs/26 §26.2.7). Key order is Java's `LinkedHashMap` insertion order.
#![forbid(unsafe_code)]

use crate::pool::KvPool;
use jllm_base::Value;

fn long(v: u64) -> Value {
    Value::Long(v as i64)
}

/// The pool's blocks by tier: hot (in the storage), warm (host memory), cold (files), and the traffic between them.
pub fn pool(pool: &KvPool) -> Value {
    let s = pool.stats();
    let block_bytes = pool.storage().resident_bytes();
    let hot = Value::obj([
        ("capBlocks", Value::from(s.hot_cap)),
        ("capBytes", long(s.hot_cap as u64 * block_bytes)),
        ("committedBlocks", Value::from(s.committed_blocks)),
        ("committedBytes", long(s.committed_bytes)),
        ("usedBlocks", Value::from(s.used_blocks)),
        ("cachedBlocks", Value::from(s.cached_blocks)),
        ("freeBlocks", Value::from(s.free_blocks)),
        ("maxBlocks", Value::from(s.max_blocks)),
    ]);
    let mut warm: Vec<(&str, Value)> = Vec::new();
    let mut cold: Vec<(&str, Value)> = Vec::new();
    let sp = pool.spill();
    if let Some(ts) = sp.as_ref().and_then(|s| s.tier_stats()) {
        warm.push(("blocks", Value::from(ts.ram_blocks)));
        warm.push(("bytes", long(ts.ram_bytes)));
        warm.push(("budgetBytes", long(ts.ram_budget)));
        warm.push(("hits", long(ts.ram_hits)));
        warm.push(("prefetches", long(ts.prefetches)));
        warm.push(("prefetchHits", long(ts.prefetch_hits)));
        cold.push(("demotions", long(ts.demotions)));
        cold.push(("dropped", long(ts.dropped)));
        cold.push(("hits", long(ts.lower_hits)));
        cold.push(("files", Value::from(s.spill_files.saturating_sub(ts.ram_blocks))));
        cold.push(("bytes", long(s.spill_bytes.saturating_sub(ts.ram_bytes))));
    } else if sp.is_some() {
        cold.push(("files", Value::from(s.spill_files)));
        cold.push(("bytes", long(s.spill_bytes)));
    }
    let traffic = Value::obj([
        ("evictions", long(s.evictions)),
        ("spills", long(s.spills)),
        ("reloads", long(s.reloads)),
        ("prefetchHints", long(s.prefetch_hints)),
        ("copiesOnWrite", long(s.copies_on_write)),
        ("dedups", long(s.dedups)),
    ]);
    let kv = Value::obj([
        ("mode", Value::from("paged")),
        ("blockTokens", Value::from(s.block_tokens)),
        ("blockBytes", long(block_bytes)),
        ("hot", hot),
        ("warm", Value::obj(warm)),
        ("cold", Value::obj(cold)),
        ("traffic", traffic),
    ]);
    Value::obj([("kv", kv)])
}
