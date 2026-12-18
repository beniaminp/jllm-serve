//! CPU kernels, thread pool, KV caches and the CPU backends.
//!
//! Packages C1 - C3 of docs/30 §30.9.4 (see `rust/docs/05-cpu-kernels.md`):
//!
//! * [`pool`]: port of `cpu/ThreadPool.java`.
//! * [`level`], [`act`], [`int8`]: the int8-activation dot products of `src/main/native/jllm_cpu*.c` and of
//!   `Int8Kernels`, `GgufInt8Kernels`, `KQuantKernels` (scalar, AVX2, AVX-VNNI, AVX-512 VNNI, NEON, dotprod).
//! * [`vector`], [`gguf_float`], [`matmul`]: `VectorKernels`, `GgufKernels`, `Q2KKernels`, `Q6KKernels`, `CpuMatmul`.
//!
//! Package C4: [`kv`] (port of `KvCache`, `KvQ4Sim`, `CpuKvStorage`; chapter `rust/docs/10-cpu-kv-cache.md`).
//!
//! Package C6a: [`cpu_backend`] (the dense path of `CpuBackend`: [`CpuModel`] implements `jllm_model`'s `Model`,
//! [`CpuSlot`] its `SlotState`; chapter `rust/docs/16-cpu-backend.md`). The rest of the Java backend (MoE, MLA, the paged
//! cache `PagedKv` (C5), the batched passes) is WP C6b.

// The kernels keep the loops of the C / Java code (`for j in 0..16`) so each line can be compared with its original; the
// kernel entry points are `unsafe fn` only to share a function-pointer type, their contract is in `int8/mod.rs`.
#![allow(clippy::needless_range_loop, clippy::missing_safety_doc, clippy::too_many_arguments)]
#![allow(unsafe_op_in_unsafe_fn)]

pub mod act;
pub mod cpu_backend;
pub mod dense;
pub mod gguf_float;
pub mod int8;
pub mod hybrid;
pub mod kv;
pub mod mamba;
pub mod qwen3next;
pub mod level;
pub mod matmul;
pub mod mla;
pub mod moe;
pub mod pinning;
pub mod pool;
pub mod probe;
pub mod vector;

pub use act::Activation;
pub use cpu_backend::{CpuModel, CpuOptions, CpuSlot, DenseModel};
pub use level::Level;

pub use matmul::CpuMatmul;
pub use pool::ThreadPool;
