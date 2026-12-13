//! `MetalTuner` as "use the established kernels" (work package X5 ports the real start-up self-check later).
//!
//! `MetalTuner.java` (679 lines) times each newer kernel form against the established one on the user's device and
//! keeps the faster one that agrees (docs/08 §8.14). **That is not ported.** [`MetalTuner::established`] returns the
//! decisions the Java tuner makes when a new kernel is rejected: the long-standing kernels everywhere (`attention_t`
//! for decode, no flash decoding, `attention_fa` for prefill chunks of at least `flash_prefill_min` tokens, the f32
//! `*_mma` prefill matmuls, `MM_THREADS` decode threads). They are correct on every device (just not always the
//! fastest), which is what a first Metal token needs.

use crate::constants::MM_THREADS;
use crate::kernels::MetalKernels;

/// The kernel choices the tuner would otherwise measure.
#[derive(Clone, Debug, PartialEq)]
pub struct TunerDecisions {
    /// `MetalTuner#decodeAttention`: use `attention_dec` for decode steps (else `attention_t`).
    pub decode_attention: bool,
    /// `MetalTuner` flash decoding (`attention_split` + `attention_combine`) for long contexts.
    pub flash_decode: bool,
    /// Flash-attention prefill (`attention_fa`) for chunks of at least `flash_prefill_min` tokens.
    pub flash_prefill: bool,
    /// `attention_fa` or its second form `attention_fb`.
    pub flash_prefill_kernel: &'static str,
    /// Threads per threadgroup of the plain single-token matmul.
    pub decode_threads: i32,
}

/// Stub of `MetalTuner`: no measuring, the established kernels.
pub struct MetalTuner;

impl MetalTuner {
    pub const STUB: &'static str = "MetalTuner is a stub (use established kernels); the self-check is work package X5";

    /// The decisions for a device nobody measured.
    pub fn established() -> TunerDecisions {
        TunerDecisions {
            decode_attention: false,
            flash_decode: false,
            flash_prefill: true,
            flash_prefill_kernel: "attention_fa",
            decode_threads: MM_THREADS,
        }
    }

    /// Applies the established decisions to `k` (what `MetalTuner.tune(k)` would write after measuring): clears the
    /// per-shape half-weight choices, so every MMA prefill matmul runs its f32 form.
    pub fn apply(k: &mut MetalKernels) {
        let d = MetalTuner::established();
        k.decode_threads = d.decode_threads;
        k.flash_prefill_kernel = d.flash_prefill_kernel.to_string();
        k.hmma_choice.clear();
        k.hmma_force = None;
    }
}
