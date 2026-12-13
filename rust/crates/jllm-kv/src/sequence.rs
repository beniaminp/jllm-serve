//! The part of `kv/KvSequence.java` that the `Backend` trait refers to (package K0; the pool and the real sequence are
//! package K1).
//!
//! In Java, `Backend.kvSequence()` returns the paged cache's block table of one conversation, and the default
//! `Backend.memoryReport()` asks it for its pool (`KvReports.pool(s.pool())`). Everything else the engine does with the
//! object (`adopt`, `publish`, `truncate`, `shareFrom`, `suspend` / `resume`, `snapshot`, ...) is K1's business and is
//! *not* declared here: K1 adds those methods to this trait (or to its own struct that implements it), so that the
//! model crate never has to change when the pool arrives.
#![forbid(unsafe_code)]

use jllm_base::Value;

/// One conversation's view of the paged KV cache: its block table and the pool behind it.
///
/// Implemented by the real sequence of K1 and by test doubles. `Send` because a slot (and so its sequence) moves between
/// the scheduler's threads.
pub trait KvSequence: Send {
    /// Tokens per block of the pool (`KvSequence.blockTokens()`).
    fn block_tokens(&self) -> usize;

    /// Positions that can be held at most (`KvSequence.maxPositions()`).
    fn max_positions(&self) -> usize;

    /// Positions written so far (`KvSequence.length()`).
    fn length(&self) -> usize;

    /// `KvReports.pool(pool())`: the JSON-ready description of the pool this sequence lives in (blocks, tiers,
    /// counters), the default content of `Backend.memoryReport()`.
    fn pool_report(&self) -> Value;
}
