//! KV dtypes, paged block pool with a prefix tree, spill and tiers.
//!
//! Work package K0 (docs/30 §30.9.2, the model <-> kv cycle fix) holds what the model crate needs from the KV side:
//!
//! * [`dtype`]: port of `model/KvDtype.java` (element type of the cache, row sizes, the q8 arithmetic, the two
//!   settings the loader sets once: `backend.kv-q4-recent` and `backend.kv-q8-rotate`);
//! * [`q4`]: port of `model/KvQ4.java` (Walsh-Hadamard rotation and the 4-bit group arithmetic);
//! * [`sparse`]: port of `model/KvSparse.java` (`backend.kv-sparse*`);
//! * [`sequence`]: the [`KvSequence`] trait the `Backend` trait refers to, and (K1) the real [`PagedSequence`].
//!
//! Work package K1 (`kv/KvPool`, `KvSequence`, `KvStorage`, `KvPools`, `KvSummary`, `KvReports`):
//!
//! * [`pool`]: [`KvPool`], the fixed-size block pool with refcounts, the prefix tree (an arena with generational ids),
//!   LRU eviction toward the leaves with spill hooks, copy on write, match / adopt / publish;
//! * [`store`]: [`store::BlockStore`], the aligned (memory-mapped) block memory addressed by block id, the only `unsafe`
//!   part, with the protocol that makes it sound;
//! * [`storage`]: the [`KvStorage`] trait a backend implements; [`pools`]: [`KvPools`]; [`summary`]; [`reports`].
//!
//! Work package K2 (`KvBlockCodec`, `FileSpill`, `TieredSpill`, `CodecSpill`, `KvTierConfig`, `KvTier`):
//! [`codec`], [`file_spill`], [`tiered`], [`codec_spill`], [`tier_config`], [`tier`].
//!
//! The chapter is `rust/docs/09-kv-pool.md`.

pub(crate) mod arena;
pub mod codec;
pub mod codec_spill;
pub mod dtype;
pub mod error;
pub mod file_spill;
pub mod pool;
pub mod pools;
pub mod q4;
pub mod reports;
pub mod sequence;
pub mod spill;
pub mod sparse;
pub mod storage;
pub mod store;
pub mod summary;
pub(crate) mod sync;
pub mod testing;
pub mod tier;
pub mod tier_config;
pub mod tiered;

pub use codec::{Format, KvBlockCodec};
pub use codec_spill::CodecSpill;
pub use dtype::KvDtype;
pub use error::{KvError, KvPoolExhausted};
pub use file_spill::FileSpill;
pub use pool::{KvPool, Match, PoolGuard, Reclaimer, Stats, path_hash, root_hash};
pub use pools::KvPools;
pub use sequence::{KvSequence, PagedSequence, Suspended, TableSink};
pub use sparse::KvSparse;
pub use spill::{KvSpill, TieredStats};
pub use storage::KvStorage;
pub use tier_config::{KvTierConfig, Stream};
pub use tiered::TieredSpill;
