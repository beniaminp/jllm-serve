//! Port of `model/MambaArch.java`: Mamba (v1): embedding, `layers` x (RMSNorm, selective-scan mixer, residual), final
//! RMSNorm, LM head; no attention, a fixed-size recurrent state per layer instead of a KV cache (docs/15).
#![forbid(unsafe_code)]

use crate::arch::Core;

/// `d_state`: `state_size` (SSM states per channel); `d_conv`: `conv_kernel` (taps of the depthwise causal conv);
/// `dt_rank`: `time_step_rank` ("auto" = ceil(dim / 16)); `d_inner`: `intermediate_size` (`expand * hidden_size`);
/// `conv_bias`: `use_conv_bias`.
#[derive(Clone, Debug, PartialEq)]
pub struct MambaArch {
    pub core: Core,
    pub d_state: usize,
    pub d_conv: usize,
    pub dt_rank: usize,
    pub d_inner: usize,
    pub conv_bias: bool,
}
