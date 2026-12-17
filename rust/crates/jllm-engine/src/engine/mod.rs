//! Port of the Java package `org.robomiri.jllm.engine` (work packages E1, E2, E4; E3 and E5 plug in through
//! [`PauseControl`] and [`Speculation`]):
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
//!
//! See `rust/docs/14-engine.md`.
#![forbid(unsafe_code)]

pub mod admission;
pub mod cache_file;
pub mod clock;
#[allow(clippy::module_inception)]
pub mod engine;
pub mod error;
pub mod logprob;
pub mod media;
pub mod pause;
pub mod planner;
pub mod priority;
pub mod slot_pool;
pub mod speculation;

pub use admission::{Abandoned, Admission};
pub use clock::{Clock, ManualClock, SystemClock};
pub use engine::{ConstraintFactory, ChoiceSink, Completion, Decoding, Engine, EngineBuilder, FinishReason, PendingSave, Stats, TextSink};
pub use error::{EngineError, Result};
pub use logprob::TokenLogprob;
pub use media::{MediaPrompt, MediaVision, Span, VisionImage};
pub use pause::PauseControl;
pub use priority::Priority;
pub use slot_pool::{Lease, SlotPool};
pub use speculation::Speculation;
