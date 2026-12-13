//! Package G1 of docs/30 §30.9.4: a model stored in a GGUF file, run without conversion.
//!
//! * [`architecture`] (`GgufArchitecture`) and [`families`] (`GgufFamilies`): GGUF metadata to a Hugging Face style config,
//!   then to an [`crate::Architecture`] by the parsers of `crate::families`.
//! * [`weights`] (`GgufWeights`) and [`qwen_next`] (`GgufQwenNext`): the canonical tensor names to llama.cpp's, with the
//!   tensors read in place from the file mapping.
//! * [`model`] (`GgufModel`): the three together, plus the tokenizer.
//!
//! See `rust/docs/08-weights-gguf-hub.md`.
pub mod architecture;
pub mod families;
pub mod meta;
pub mod model;
pub mod qwen_next;
pub mod weights;

pub use architecture::{Family, Resolved};
pub use model::GgufModel;
pub use weights::GgufWeights;
