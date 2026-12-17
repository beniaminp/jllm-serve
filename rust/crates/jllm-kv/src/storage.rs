//! Port of `kv/KvStorage.java`: the data side of a pool.
//!
//! The pool decides which block id holds what; the storage only knows how to make ids addressable, copy a block, and move
//! a block's rows to and from the canonical layout used for spilling (docs/24 §24.3).
//!
//! One block is `block_tokens()` consecutive positions of *every* layer, keys and values. The storage chooses its own
//! physical layout (the CPU backend: slabs with the keys transposed; the Metal backend: one buffer per layer and kind,
//! indexed by `block * block_tokens + row`); the canonical layout ([`KvStorage::save`]) is backend independent: per layer,
//! per position of the block, the K row then the V row, exactly the rows `Backend.saveState` writes for a saved cache, so
//! spill files and saved conversations speak the same format.
//!
//! Rust differences: byte slices instead of `ByteBuffer`s (the slice length is exactly `spill_bytes()`), and `&self`
//! methods because the storage is shared (`Arc`) between the pool, which calls it under its lock, and the kernels, which
//! write rows of blocks they hold without any lock; an implementation keeps its memory in a
//! [`BlockStore`](crate::store::BlockStore) (or the Metal buffers) and so owns the unsafe part of that protocol.
#![forbid(unsafe_code)]

use crate::codec::{Format, KvBlockCodec};
use std::any::Any;

/// Where the keys and values of a pool's blocks live.
pub trait KvStorage: Send + Sync {
    /// A backend's own storage type (the CPU backend downcasts a pool's storage to `CpuKvStorage`), or `None`.
    fn as_any(&self) -> Option<&dyn Any> {
        None
    }

    /// Positions per block.
    fn block_tokens(&self) -> usize;

    /// Bytes of one block in the canonical layout ([`KvStorage::save`]).
    fn spill_bytes(&self) -> usize;

    /// Bytes of memory one resident block occupies on the device (for statistics and budgets).
    fn resident_bytes(&self) -> u64;

    /// Makes the block ids `[0, blocks)` addressable. The pool calls it before it hands out an id at or above the largest
    /// requested so far; a storage that reserves everything up front does nothing. The ids already addressable keep their
    /// contents.
    fn grow(&self, blocks: usize);

    /// The codec that stores this storage's blocks in the on-disk format `f` (docs/26 §26.2.4), or `None` when the storage
    /// cannot say (the block files then hold the canonical rows as they are).
    fn codec(&self, f: Format) -> Option<KvBlockCodec> {
        let _ = f;
        None
    }

    /// Copies the first `rows` positions of every layer of block `src` into block `dst`.
    fn copy(&self, src: u32, dst: u32, rows: usize);

    /// Writes `spill_bytes()` bytes of block `block` (canonical layout) into `dst`, which has exactly that length.
    fn save(&self, block: u32, dst: &mut [u8]);

    /// Reads what [`KvStorage::save`] wrote back into the block.
    fn load(&self, block: u32, src: &[u8]);

    /// The concrete storage, for a backend that needs its buffers (`MetalKvStorage`).
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// Releases the memory (idempotent). The default does nothing: dropping the storage frees it.
    fn close(&self) {}
}
