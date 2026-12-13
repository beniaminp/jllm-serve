//! KV dtypes, paged block pool with a prefix tree, spill and tiers.
//!
//! Work package K0 (docs/30 §30.9.2, the model <-> kv cycle fix) holds what the model crate needs from the KV side:
//!
//! * [`dtype`]: port of `model/KvDtype.java` (element type of the cache, row sizes, the q8 arithmetic, the two
//!   settings the loader sets once: `backend.kv-q4-recent` and `backend.kv-q8-rotate`);
//! * [`q4`]: port of `model/KvQ4.java` (Walsh-Hadamard rotation and the 4-bit group arithmetic);
//! * [`sparse`]: port of `model/KvSparse.java` (`backend.kv-sparse*`);
//! * [`sequence`]: the [`KvSequence`](sequence::KvSequence) trait the `Backend` trait refers to. It is a placeholder
//!   for package K1 (`kv/KvSequence.java`, the pool); only what the backend interface needs is defined here.
//!
//! The pool, the prefix tree, spill files and tiers (K1, K2) are not here yet. See `rust/docs/04-model-architecture.md`.

pub mod dtype;
pub mod q4;
pub mod sequence;
pub mod sparse;

pub use dtype::KvDtype;
pub use sequence::KvSequence;
pub use sparse::KvSparse;
