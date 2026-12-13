//! sampling, constraints, Engine, slots, scheduler, speculation, model loader.
//!
//! Done so far: [`sampling`] (work packages S1-S4, `rust/docs/06-sampling.md`).

// The ports keep the Java loops (`for i in 0..n`) and nested `if`s so that each line can be compared with its original.
#![allow(clippy::needless_range_loop, clippy::collapsible_if)]

pub mod sampling;

