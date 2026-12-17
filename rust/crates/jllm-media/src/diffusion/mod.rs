//! Diffusion stack (work packages D1-D3 and D5 of docs/30 §30.9.4): the float32 operations, the CLIP / UMT5 text
//! encoders and tokenizers, the schedulers, the UNet, the VAE and the Wan 2.1 diffusion transformer, causal 3-D VAE,
//! flow-matching scheduler and pipeline.
//!
//! Port of the Java package `org.robomiri.jllm.diffusion`: `Ops`, `CpuOps`, `Tn`, `Rng`, `Scheduler`, `ClipTokenizer`,
//! `UnigramTokenizer`, `ClipText`, `Umt5Encoder`, `UNet`, `Vae`, `Checkpoint`, `Loader`, `Devices`, `FlowScheduler`,
//! `WanTransformer`, `WanVae`, `WanPipeline` (the last two internal helpers are shared by the networks). The image
//! pipeline and the Metal device are later packages (D4, D7).

#![forbid(unsafe_code)]
// The ports keep the Java loops (`for i in 0..n`) and the Java float literals so each line can be compared with its
// original; clippy's style suggestions for them are noise here.
#![allow(clippy::needless_range_loop, clippy::excessive_precision)]

pub mod checkpoint;
pub mod clip_text;
pub mod clip_tokenizer;
pub mod cpu_ops;
pub mod devices;
pub mod flow_scheduler;
pub mod ops;
pub mod rng;
pub mod scheduler;
pub mod unet;
pub mod unigram_tokenizer;
pub mod umt5_encoder;
pub mod vae;
pub mod wan_pipeline;
pub mod wan_transformer;
pub mod wan_vae;

pub use checkpoint::{Checkpoint, Loader};
pub use clip_text::ClipText;
pub use clip_tokenizer::ClipTokenizer;
pub use cpu_ops::CpuOps;
pub use devices::Devices;
pub use flow_scheduler::{FlowScheduler, Kind as FlowSchedulerKind};
pub use ops::{Act, Kind, Ops, Tensor};
pub use rng::Rng;
pub use scheduler::{Kind as SchedulerKind, Scheduler};
pub use unet::{Cond, UNet};
pub use unigram_tokenizer::UnigramTokenizer;
pub use umt5_encoder::Umt5Encoder;
pub use vae::{Posterior, Vae};
pub use wan_pipeline::{
    Cancelled, Listener, MAX_TEXT, Request, WanPipeline, is_wan_folder, request_from_settings,
    wan_frames,
};
pub use wan_pipeline::is_cancelled;
pub use wan_transformer::WanTransformer;
pub use wan_vae::WanVae;
