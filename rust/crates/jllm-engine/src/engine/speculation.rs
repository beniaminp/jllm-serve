//! The seam to speculative decoding (work package E5: `Speculator`, `NgramIndex`, `DraftModel`).
//!
//! `Engine`'s decode loop calls these hooks exactly where `Engine.java` calls the `Speculator`; E5 implements the trait.
//! Rust difference: the speculator is handed the engine's [`SlotBackend`] in `step` instead of holding one, and it is never
//! combined with the pipelined greedy decoding (`GreedyPipe` borrows the slot for its whole life, so a verification pass
//! could not run in between; the engine uses the pipe only when no speculator is set). Java drains the pipe around a
//! verification pass; with a CPU backend (no pipe) nothing changes, and on Metal E5 must either drop this restriction
//! by recreating the pipe per step or accept plain steps while speculating.
#![forbid(unsafe_code)]

use super::batch_group::SlotBackend;
use crate::sampling::{Sampler, TokenConstraint};

pub trait Speculation: Send {
    /// A request starts: `prompt` is the sampler's history.
    fn begin(&mut self, prompt: &[i32]);
    /// Drafted and accepted tokens so far (the engine reports the difference per request).
    fn drafted(&self) -> u64;
    fn accepted(&self) -> u64;
    /// A token was appended to the output.
    fn on_token(&mut self, tok: i32);
    /// How long a plain single-token step took (the cost model of the drafter).
    fn plain_step(&mut self, nanos: i64);
    /// Tries a speculative step after `tok` (already emitted, to be fed at `pos`): drafts, verifies in one pass, and returns
    /// true when it decided tokens ([`ready`](Self::ready)). False: the engine runs a plain step. `remaining` is how many
    /// tokens may still be generated.
    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        backend: &mut SlotBackend,
        tok: i32,
        pos: usize,
        ctx: usize,
        remaining: usize,
        sampler: &mut Sampler,
        con: Option<&mut dyn TokenConstraint>,
    ) -> jllm_base::Result<bool>;
    /// The tokens the last verification decided.
    fn ready(&self) -> &[i32];
    /// How many of `ready()` (from the start) the sampler already saw.
    fn pre_accepted(&self) -> usize;
    /// The position to continue from after the decided tokens.
    fn new_pos(&self) -> usize;
    fn close(&mut self) {}
}
