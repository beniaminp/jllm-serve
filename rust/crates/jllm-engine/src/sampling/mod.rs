//! Port of the Java package `org.robomiri.jllm.sampling` (work packages S1-S4 of docs/30 §30.9.4):
//!
//! | Java | Rust |
//! |---|---|
//! | `java.util.SplittableRandom` | [`rng`] |
//! | `SamplingParams` | [`params`] |
//! | `Sampler` | [`sampler`] |
//! | `TokenConstraint` | [`constraint`] |
//! | `TokenTrie` | [`trie`], with the vocabulary bytes in [`table`] |
//! | `ByteConstraint` | [`byte_constraint`] |
//! | `JsonConstraint` (`Schema`, automaton) | [`schema`], [`json_constraint`] |
//! | `ToolCallConstraint` | [`tool_call`] |
//!
//! See `rust/docs/06-sampling.md`.

#![forbid(unsafe_code)]

pub mod byte_constraint;
pub mod constraint;
pub mod json_constraint;
pub mod params;
pub mod rng;
pub mod sampler;
pub mod schema;
pub mod table;
pub mod tool_call;
pub mod trie;

pub use byte_constraint::{mask_stats, set_fast_masks, ByteAutomaton, ByteConstraint, MaskCache};
pub use constraint::TokenConstraint;
pub use json_constraint::{JsonConstraint, JsonState};
pub use params::SamplingParams;
pub use rng::SplittableRandom;
pub use sampler::{Sampler, CONSTRAINED_POOL};
pub use schema::Schema;
pub use table::TokenTable;
pub use tool_call::{Spec as ToolCallSpec, ToolCallConstraint, ToolCallSyntax, ToolState};
pub use trie::{ByteFeed, TokenTrie};

#[cfg(test)]
mod tests;
