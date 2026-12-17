//! Port of the Java package `org.robomiri.jllm.engine` (work packages E1–E5):
//!
//! | Java | Rust |
//! |---|---|
//! | `Engine`, `Engine.Result/Stats/Decoding/ChoiceSink/PendingSave` | [`engine`] |
//! | `TokenLogprob` | [`logprob`] |
//! | `Priority` | [`priority`] |
//! | `SlotPool` | [`slot_pool`] |
//! | `Admission` | [`admission`] |
//! | `PassPlanner` | [`planner`] |
//! | `CacheFile` | [`cache_file`] |
//! | `MediaPrompt` | [`media`] |
//! | `System.nanoTime()` in the scheduler | [`clock`] |
//! | `BatchGroup`, `BatchGroup.Member`, `MixedConfig` | [`batch_group`] |
//! | `Speculator`, `NgramIndex`, `DraftModel` | [`speculator`], [`ngram`], [`draft`] |
//! | `PauseControl` / `Speculation` seams | [`pause`], [`speculation`] |
//!
//! See `rust/docs/14-engine.md` and `rust/docs/19-batch-speculation.md`.
#![forbid(unsafe_code)]

pub mod admission;
pub mod batch_group;
pub mod cache_file;
pub mod clock;
pub mod draft;
#[allow(clippy::module_inception)]
pub mod engine;
pub mod error;
pub mod logprob;
pub mod media;
pub mod ngram;
pub mod pause;
pub mod planner;
pub mod priority;
pub mod slot_pool;
pub mod speculation;
pub mod speculator;

pub use admission::{Abandoned, Admission};
pub use clock::{Clock, ManualClock, SystemClock};
pub use engine::{ConstraintFactory, ChoiceSink, Completion, Decoding, Engine, EngineBuilder, FinishReason, PendingSave, Stats, TextSink};
pub use error::{EngineError, Result};
pub use logprob::TokenLogprob;
pub use media::{MediaPrompt, MediaVision, Span, VisionImage};
pub use pause::PauseControl;
pub use priority::Priority;
pub use slot_pool::{Lease, SlotPool};
pub use batch_group::{BatchGroup, Member, MixedConfig, SlotBackend};
pub use draft::DraftModel;
pub use ngram::NgramIndex;
pub use speculation::Speculation;
pub use speculator::{Config as SpeculatorConfig, CostModel, Mode as SpeculatorMode, Speculator, SpeculatorOptions};
