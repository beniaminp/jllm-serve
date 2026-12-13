//! Port of `model/KvSparse.java`: sparse attention while decoding (docs/27).
//!
//! A decode step attends exactly over the blocks of the paged KV cache that a cheap upper bound of `q.k` ranks
//! highest, plus the first blocks (attention sinks) and the most recent ones. Set once from the settings by the model
//! loader (`backend.kv-sparse*`), read when a backend or a block pool is built, like [`crate::dtype::q8_rotate`]; off
//! by default, and off means nothing below is ever consulted.
#![forbid(unsafe_code)]

use jllm_base::{Error, Result};
use std::sync::RwLock;

/// The `backend.kv-sparse*` settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvSparse {
    /// `backend.kv-sparse`
    pub enabled: bool,
    /// `backend.kv-sparse-blocks`: the blocks chosen by their bound, besides the forced ones
    pub blocks: i32,
    /// `backend.kv-sparse-sink`: leading positions always attended (rounded up to whole blocks)
    pub sink_tokens: i32,
    /// `backend.kv-sparse-window`: trailing positions always attended (whole blocks, at least one)
    pub window_tokens: i32,
    /// `backend.kv-sparse-dense-layers`: the first layers keep dense attention
    pub dense_layers: i32,
}

/// A step of fewer than this many tokens (one decode step, or a speculative verification chunk, whose rows are
/// attended one by one) selects blocks; a chunk of this many or more is prefill and attends densely.
pub const MAX_ROWS: usize = 16;

static CURRENT: RwLock<KvSparse> = RwLock::new(KvSparse::OFF);

impl KvSparse {
    pub const OFF: KvSparse = KvSparse { enabled: false, blocks: 64, sink_tokens: 16, window_tokens: 256, dense_layers: 2 };

    /// The compact constructor of the Java record: validates like it does.
    pub fn new(enabled: bool, blocks: i32, sink_tokens: i32, window_tokens: i32, dense_layers: i32) -> Result<KvSparse> {
        if blocks < 1 {
            return Err(Error::invalid(format!("backend.kv-sparse-blocks must be at least 1, got {blocks}")));
        }
        if sink_tokens < 0 || window_tokens < 0 || dense_layers < 0 {
            return Err(Error::invalid("backend.kv-sparse-sink, -window and -dense-layers must not be negative"));
        }
        Ok(KvSparse { enabled, blocks, sink_tokens, window_tokens, dense_layers })
    }

    /// The configuration backends built from now on use (`KvSparse.get()`).
    pub fn get() -> KvSparse {
        *CURRENT.read().unwrap_or_else(|e| e.into_inner())
    }

    /// `KvSparse.set`.
    pub fn set(s: KvSparse) {
        *CURRENT.write().unwrap_or_else(|e| e.into_inner()) = s;
    }

    /// Blocks of the sink: `ceil(sinkTokens / B)`.
    pub fn sink_blocks(&self, block_tokens: i32) -> i32 {
        (self.sink_tokens + block_tokens - 1) / block_tokens
    }

    /// Blocks of the recent window, the one holding the current position included: `max(1, ceil(windowTokens / B))`.
    pub fn window_blocks(&self, block_tokens: i32) -> i32 {
        1.max((self.window_tokens + block_tokens - 1) / block_tokens)
    }

    /// Blocks one decode step attends when the context is longer than this: sinks + window + `blocks`.
    pub fn budget(&self, block_tokens: i32) -> i32 {
        self.sink_blocks(block_tokens) + self.window_blocks(block_tokens) + self.blocks
    }

    /// Whether attention layer `layer` (0-based among the attention layers) selects blocks.
    pub fn layer(&self, layer: i32) -> bool {
        self.enabled && layer >= self.dense_layers
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_of_the_defaults() {
        let s = KvSparse::OFF;
        // B = 16: sink 16 -> 1 block, window 256 -> 16 blocks, plus 64 chosen
        assert_eq!(s.sink_blocks(16), 1);
        assert_eq!(s.window_blocks(16), 16);
        assert_eq!(s.budget(16), 81);
        // a window of 0 still keeps the block of the current position
        let z = KvSparse::new(true, 4, 0, 0, 0).unwrap();
        assert_eq!((z.sink_blocks(16), z.window_blocks(16), z.budget(16)), (0, 1, 5));
        assert!(z.layer(0) && !s.layer(5));
        assert!(!KvSparse::new(true, 4, 0, 0, 2).unwrap().layer(1));
    }

    #[test]
    fn validation_messages() {
        assert_eq!(KvSparse::new(true, 0, 0, 0, 0).unwrap_err().to_string(), "backend.kv-sparse-blocks must be at least 1, got 0");
        assert_eq!(
            KvSparse::new(true, 1, -1, 0, 0).unwrap_err().to_string(),
            "backend.kv-sparse-sink, -window and -dense-layers must not be negative"
        );
    }

    #[test]
    fn global_default_is_off() {
        assert!(!KvSparse::get().enabled);
    }
}
