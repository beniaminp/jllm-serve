//! safetensors, ggml block types, GGUF files, the quantized cache file.
//!
//! Package F1b/F2/F3 of docs/30 §30.9.4 (the quantized cache file `QuantFile` is package M3, not here yet):
//!
//! * [`halves`], [`javamath`], [`bytes`], [`mmap`]: small foundations (f16/bf16, Java's float rounding, shared byte
//!   ranges, the one `unsafe` file mapping).
//! * [`qtype`], [`ggml`], [`q2k`], [`q6k`], [`qtensor`]: port of `model/QType.java`, `Ggml.java`, `Q2K.java`, `Q6K.java`,
//!   `QTensor.java` (block layouts, dequantizers, the Q4_0 / Q8_0 / Q2_K / Q6_K quantizers).
//! * [`ggml_type`], [`codec`]: port of `gguf/GgmlType.java` and `gguf/GgmlCodec.java`.
//! * [`gguf`]: port of `gguf/GgufFile.java`; [`tensor_source`]: port of `model/TensorSource.java`.
//! * [`safetensors`]: port of `safetensors/SafeTensors.java`.
//!
//! See `rust/docs/02-formats.md`.

// The ports keep the Java loops (`for i in 0..16`) so that each line can be compared with its original.
#![allow(clippy::needless_range_loop)]

pub mod bytes;
pub mod codec;
pub mod ggml;
pub mod ggml_type;
pub mod gguf;
pub mod halves;
pub mod javamath;
pub mod mmap;
pub mod q2k;
pub mod q6k;
pub mod qtensor;
pub mod qtype;
pub mod safetensors;
pub mod tensor_source;

pub use bytes::{AlignedBuf, Bytes};
pub use ggml_type::GgmlType;
pub use gguf::{GgufFile, MetaValue};
pub use qtensor::{PAGE, QTensor, QTensorBuilder};
pub use qtype::QType;
pub use safetensors::SafeTensors;
pub use tensor_source::TensorSource;
