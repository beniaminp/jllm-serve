//! sampling, constraints, Engine, slots, scheduler, speculation, model loader.
//!
//! Done so far: [`sampling`] (work packages S1-S4, `rust/docs/06-sampling.md`) and [`engine`] (E1, E2, E3, E4, E5;
//! `rust/docs/14-engine.md` and `rust/docs/19-batch-speculation.md`).

// The ports keep the Java loops (`for i in 0..n`) and nested `if`s so that each line can be compared with its original.
#![allow(clippy::needless_range_loop, clippy::collapsible_if)]

pub mod sampling;

pub mod engine;

pub mod context_budget;
pub mod loader;
pub mod settings;
