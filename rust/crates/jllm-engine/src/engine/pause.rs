//! The seam to the batch group's pause protocol (work package E3, `BatchGroup.Member.requestPause / awaitPaused / resume`).
//!
//! `SlotPool` pauses a running background generation for an interactive one through this trait; E3 implements it for the
//! slots of a mixed group and installs it with `Engine::set_pause_control`.
#![forbid(unsafe_code)]

pub trait PauseControl: Send + Sync {
    /// Asks the generation to pause at its next checkpoint; false when it cannot.
    fn request_pause(&self) -> bool;
    /// Waits up to `ms` for the generation to reach the checkpoint.
    fn await_paused(&self, ms: u64) -> bool;
    /// Lets a paused (or pause-requested) generation go on.
    fn resume(&self);
}
