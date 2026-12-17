//! Rust mirror of the constants block of `kernels.metal` (tile sizes, thread counts, limits).
//!
//! Port of `metal/MetalConstants.java`. The dispatch code and the backends' checks depend on these values; the
//! integration test `params.rs` parses the shader and checks every value in [`mirrored`] against its `#define`
//! (the Rust twin of `MetalParamsTest`).

/// Weights per quantization block (Q4_0 / Q8_0).
pub const QK: i32 = 32;
/// Tokens per simdgroup of the single-row matmuls.
pub const TOK_TILE: i32 = 8;
/// Rows per simdgroup of matmul_pf / matmul3_pf.
pub const PF_ROWS: i32 = 2;
/// Gate/up units per simdgroup of matmul_swiglu_pf.
pub const PF_UNITS: i32 = 1;
/// Tokens per simdgroup of the prefill matmuls.
pub const PF_TOKS: i32 = 8;
/// Output rows per threadgroup of the MMA prefill matmuls.
pub const MMA_BR: i32 = 64;
/// Tokens per threadgroup of the MMA prefill matmuls.
pub const MMA_BT: i32 = 32;
/// Matmul threadgroup: 4 simdgroups = 4 rows.
pub const MM_THREADS: i32 = 128;
/// rmsnorm / router / attention_combine threadgroup (one row each).
pub const ROW_THREADS: i32 = 256;
/// Attention threadgroup (8 simdgroups).
pub const ATT_THREADS: i32 = 256;
/// Simdgroups per attention_dec threadgroup (decode attention: each an independent worker).
pub const DEC_SG: i32 = 4;
/// attention_dec threadgroup (decode attention, 4 simdgroups).
pub const DEC_THREADS: i32 = 128;
/// Tokens per attention dispatch: the scores scratch holds one row of ctx floats per (tile token, head).
pub const ATT_TILE: i32 = 32;
/// Widest absorbed MLA query / latent cache row in units of 32 lanes (`kv_lora_rank + rope <= 576`).
pub const MLA_MAX_PER: i32 = 18;
/// mla_lat_store / mamba_conv / mamba_scan threadgroup.
pub const CHANNEL_THREADS: i32 = 64;
/// Experts the router kernels can hold in threadgroup memory.
pub const MAX_EXPERTS: i32 = 1024;
/// DeepSeek expert groups the router can hold.
pub const MAX_GROUPS: i32 = 64;
/// Partials attention_combine can merge.
pub const FLASH_MAX_SPLITS: i32 = 64;
/// SSM state width the Mamba scan holds in registers.
pub const MAMBA_MAX_STATE: i32 = 64;
/// Conv kernel width the Mamba conv holds in registers.
pub const MAMBA_MAX_CONV: i32 = 8;
/// Query tokens per threadgroup of attention_fa.
pub const FA_ROWS: i32 = 32;
/// attention_fa threadgroup (4 simdgroups).
pub const FA_THREADS: i32 = 128;
/// |argument| bound of the kernels' fast-math tanh.
pub const TANH_CLAMP: f32 = 20.0;

// `audio.metal`: Whisper's kernels (work package A6). The shader's comments say "Whisper and the audio models", but
// these constants are the `WH_*` group at the top of the file; `kernels.metal` has none of them.

/// Weight rows (output features) per threadgroup of `wh_gemm`.
pub const WH_BR: i32 = 64;
/// Tokens per threadgroup of `wh_gemm`.
pub const WH_BT: i32 = 32;
/// `wh_gemm` threadgroup: 4 simdgroups, each owns a 32-row x 16-token quarter of the tile.
pub const WH_THREADS: i32 = 128;
/// `wh_layernorm` / `wh_softmax` threadgroup.
pub const WH_ROW_THREADS: i32 = 256;
/// `WhGemmParams.flags`: add the bias.
pub const WH_BIAS: i32 = 1;
/// `WhGemmParams.flags`: exact GELU on the epilogue value.
pub const WH_GELU: i32 = 2;
/// `WhGemmParams.flags`: add the result to the output instead of overwriting it.
pub const WH_ACC: i32 = 4;

/// Shader constant name -> the Rust value of the `audio.metal` constants, in declaration order.
pub fn audio_mirrored() -> Vec<(&'static str, f64)> {
    vec![
        ("WH_BR", WH_BR as f64),
        ("WH_BT", WH_BT as f64),
        ("WH_THREADS", WH_THREADS as f64),
        ("WH_ROW_THREADS", WH_ROW_THREADS as f64),
        ("WH_BIAS", WH_BIAS as f64),
        ("WH_GELU", WH_GELU as f64),
        ("WH_ACC", WH_ACC as f64),
    ]
}

/// Shader constant name -> the Rust value, in declaration order.
pub fn mirrored() -> Vec<(&'static str, f64)> {
    vec![
        ("QK", QK as f64),
        ("TOK_TILE", TOK_TILE as f64),
        ("PF_ROWS", PF_ROWS as f64),
        ("PF_UNITS", PF_UNITS as f64),
        ("PF_TOKS", PF_TOKS as f64),
        ("MMA_BR", MMA_BR as f64),
        ("MMA_BT", MMA_BT as f64),
        ("MM_THREADS", MM_THREADS as f64),
        ("ROW_THREADS", ROW_THREADS as f64),
        ("ATT_THREADS", ATT_THREADS as f64),
        ("DEC_SG", DEC_SG as f64),
        ("DEC_THREADS", DEC_THREADS as f64),
        ("ATT_TILE", ATT_TILE as f64),
        ("MLA_MAX_PER", MLA_MAX_PER as f64),
        ("CHANNEL_THREADS", CHANNEL_THREADS as f64),
        ("MAX_EXPERTS", MAX_EXPERTS as f64),
        ("MAX_GROUPS", MAX_GROUPS as f64),
        ("FLASH_MAX_SPLITS", FLASH_MAX_SPLITS as f64),
        ("MAMBA_MAX_STATE", MAMBA_MAX_STATE as f64),
        ("MAMBA_MAX_CONV", MAMBA_MAX_CONV as f64),
        ("FA_ROWS", FA_ROWS as f64),
        ("FA_THREADS", FA_THREADS as f64),
        ("TANH_CLAMP", TANH_CLAMP as f64),
    ]
}
