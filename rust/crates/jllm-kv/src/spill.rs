//! Port of `kv/KvSpill.java`: where blocks go when the pool needs memory and nobody references them.
//!
//! A block is identified by the hash of its *path* (the tokens of every block from the root to it, see
//! [`path_hash`](crate::path_hash)), so the pool can find a spilled block while walking a prompt without keeping a node for
//! it, and a store that survives a restart serves the next run of the same model (docs/24 §24.6). Implementations must be
//! thread safe (the pool calls them under its own lock, the tier's I/O thread calls the lower store).
//!
//! Rust differences: payloads are byte slices (`put`: exactly the bytes to store; `get`: a buffer of exactly the stored
//! size); the three `instanceof TieredSpill` tests of Java (`flushSpill`, `close`, `KvReports`) became the provided methods
//! [`KvSpill::flush`], [`KvSpill::close`] and [`KvSpill::tier_stats`].
#![forbid(unsafe_code)]

/// Counters of the warm tier for the console and the tests (`TieredSpill.Stats`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TieredStats {
    pub ram_blocks: usize,
    pub ram_bytes: u64,
    pub ram_budget: u64,
    pub ram_hits: u64,
    pub lower_hits: u64,
    pub demotions: u64,
    pub prefetches: u64,
    pub prefetch_hits: u64,
    pub dropped: u64,
}

/// A block store behind a pool.
pub trait KvSpill: Send + Sync {
    /// Whether a block with this path hash is stored (a probable hit: [`KvSpill::get`] verifies the tokens).
    fn has(&self, path_hash: u64) -> bool;

    /// Stores the block `tokens` (the `block_tokens` tokens it holds) under `path_hash`. Returns false when the store
    /// refuses (budget, I/O error): the block is then simply dropped.
    fn put(&self, path_hash: u64, tokens: &[i32], payload: &[u8]) -> bool;

    /// Reads the block into `payload` (exactly the stored size) and marks it used. Returns false when it is absent,
    /// unreadable, or was stored for other tokens (a hash collision).
    fn get(&self, path_hash: u64, tokens: &[i32], payload: &mut [u8]) -> bool;

    /// Deletes the block, if stored.
    fn remove(&self, path_hash: u64);

    /// A hint that the block will be read soon (a prompt that will adopt it is being prepared): a store with several tiers
    /// may start moving it to its fastest one in the background. Never blocks, never fails; the default does nothing.
    /// `payload_bytes` is `KvStorage::spill_bytes()`.
    fn prefetch(&self, path_hash: u64, tokens: &[i32], payload_bytes: usize) {
        let _ = (path_hash, tokens, payload_bytes);
    }

    /// Number of stored blocks.
    fn files(&self) -> usize;

    /// Bytes stored.
    fn bytes(&self) -> u64;

    /// Moves everything held in host memory to the files so that it survives a restart (`KvPool.flushSpill`); the default
    /// does nothing.
    fn flush(&self) {}

    /// Flushes and stops background work (`AutoCloseable.close`); idempotent. The default does nothing.
    fn close(&self) {}

    /// The warm tier's counters, when this store is one (`KvReports` shows them).
    fn tier_stats(&self) -> Option<TieredStats> {
        None
    }
}
