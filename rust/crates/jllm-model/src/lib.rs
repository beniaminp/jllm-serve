//! Architecture, model families, layer and weight descriptions, the `Backend` trait.
//!
//! Work packages M1 and M2 of docs/30 §30.9.4:
//!
//! * M1, what a checkpoint computes: [`arch`] (`Architecture`, `Core`), [`families`] (the 22 `model_type` parsers),
//!   [`hybrid`], [`mamba`], [`qwen3next`], [`layer_spec`], [`attention`], [`mlp`], [`scaling`], [`rope`],
//!   [`gemma_math`], [`cfg`] and [`jfmt`] (config reading and Java number formatting for the canonical description).
//! * M4, the converter: [`model_converter`] (`ModelConverter`), [`fp8_quant`], [`mlx_quant`] (rust/docs/13-converter.md).
//! * M3, where the weights come from: [`quant_file`] (the cache file), [`shard_provider`], [`model_weights`].
//! * G1 ([`gguf`]) and H1 ([`hub`]) are in `rust/docs/08-weights-gguf-hub.md`.
//! * M2, how the passes are shaped: [`weights`] (`LayerWeights` and the tensors of a layer), [`deepseek_router`],
//!   [`mtp_feeder`], [`backend`] (the `Model` / `SlotState` split of docs/30 §30.4).
//!
//! See `rust/docs/04-model-architecture.md`.
#![allow(clippy::too_many_arguments, clippy::type_complexity)]

pub mod arch;
pub mod attention;
pub mod backend;
pub mod cfg;
pub mod decoder;
pub mod deepseek_router;
pub mod families;
pub mod fp8_quant;
pub mod gemma_math;
pub mod gguf;
pub mod hub;
pub mod hybrid;
pub mod jfmt;
pub mod layer_spec;
pub mod mamba;
pub mod mlp;
pub mod mlx_quant;
pub mod model_converter;
pub mod model_weights;
pub mod mtp_feeder;
pub mod quant_file;
pub mod qwen3next;
pub mod rope;
pub mod scaling;
pub mod shard_provider;
pub mod weights;

pub use arch::{Architecture, Core};
pub use attention::{Attention, Gqa, Mla};
pub use decoder::Decoder;
pub use hybrid::HybridArch;
pub use layer_spec::{LayerSpec, Norms};
pub use mamba::MambaArch;
pub use mlp::{Activation, Dense, ExpertSpec, Mlp, Moe, Router};
pub use qwen3next::Qwen3NextArch;
pub use rope::{Pairing, Rope, RopePositions, RopeTable};
pub use scaling::Scaling;
