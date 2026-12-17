//! Diffusion stack (work packages D1-D3 and D7 of docs/30 §30.9.4): the float32 operations, the CLIP / UMT5 text
//! encoders and tokenizers, the schedulers, the UNet and the VAE, and the Metal / float16 device (`MetalOps`,
//! `Devices`).
//!
//! Port of the Java package `org.robomiri.jllm.diffusion`: `Ops`, `CpuOps`, `MetalOps`, `Devices`, `Tn`, `Rng`,
//! `Scheduler`, `ClipTokenizer`, `UnigramTokenizer`, `ClipText`, `Umt5Encoder`, `UNet`, `Vae`, `Checkpoint`, `Loader`
//! (the last two are internal helpers the networks share). The image pipeline is a later package (D4).

#![forbid(unsafe_code)]
// The ports keep the Java loops (`for i in 0..n`) and the Java float literals so each line can be compared with its
// original; clippy's style suggestions for them are noise here.
#![allow(clippy::needless_range_loop, clippy::excessive_precision)]

pub mod checkpoint;
pub mod clip_text;
pub mod clip_tokenizer;
pub mod cpu_ops;
pub mod devices;
pub mod metal_ops;
pub mod ops;
pub mod rng;
pub mod scheduler;
pub mod unet;
pub mod unigram_tokenizer;
pub mod umt5_encoder;
pub mod vae;

pub use checkpoint::{Checkpoint, Loader};
pub use clip_text::ClipText;
pub use clip_tokenizer::ClipTokenizer;
pub use cpu_ops::CpuOps;
pub use devices::Devices;
pub use metal_ops::{MetalOps, MetalOpsConfig};
pub use ops::{Act, Kind, Ops, Tensor};
pub use rng::Rng;
pub use scheduler::{Kind as SchedulerKind, Scheduler};
pub use unet::{Cond, UNet};
pub use unigram_tokenizer::UnigramTokenizer;
pub use umt5_encoder::Umt5Encoder;
pub use vae::{Posterior, Vae};
