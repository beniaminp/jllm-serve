//! Diffusion stack (work packages D1-D5 of docs/30 §30.9.4): the float32 operations, the CLIP / UMT5 text
//! encoders and tokenizers, the schedulers, the UNet and the VAE, the image pipeline (txt2img / img2img /
//! inpainting), the imaging helpers, the API layer, the image store, the VP8L WebP encoder and the Wan 2.1
//! diffusion transformer, causal 3-D VAE, flow-matching scheduler and pipeline.
//!
//! Port of the Java package `org.robomiri.jllm.diffusion`: `Ops`, `CpuOps`, `Tn`, `Rng`, `Scheduler`, `ClipTokenizer`,
//! `UnigramTokenizer`, `ClipText`, `Umt5Encoder`, `UNet`, `Vae`, `Checkpoint`, `Loader`, `Devices`, `LatentPreview`,
//! `DiffusionParams`, `DiffusersRepo`, `ImageModels`, `Multipart`, `ImagePipeline`, `Imaging`, `ImageApi`, `ImageCli`,
//! `ImageStore`, `Vp8l`, `FlowScheduler`, `WanTransformer`, `WanVae`, `WanPipeline`.

#![forbid(unsafe_code)]
// The ports keep the Java loops (`for i in 0..n`) and the Java float literals so each line can be compared with its
// original; clippy's style suggestions for them are noise here.
#![allow(clippy::needless_range_loop, clippy::excessive_precision)]

pub mod checkpoint;
pub mod clip_text;
pub mod clip_tokenizer;
pub mod cpu_ops;
pub mod devices;
//! Diffusion stack (work packages D1-D5 of docs/30 §30.9.4): the float32 operations, the CLIP / UMT5 text
//! encoders and tokenizers, the schedulers, the UNet and the VAE, the image pipeline (txt2img / img2img /
//! inpainting), the imaging helpers, the API layer, the image store, the VP8L WebP encoder and the Wan 2.1
//! diffusion transformer, causal 3-D VAE, flow-matching scheduler and pipeline.
//!
//! Port of the Java package `org.robomiri.jllm.diffusion`: `Ops`, `CpuOps`, `Tn`, `Rng`, `Scheduler`, `ClipTokenizer`,
//! `UnigramTokenizer`, `ClipText`, `Umt5Encoder`, `UNet`, `Vae`, `Checkpoint`, `Loader`, `Devices`, `LatentPreview`,
//! `DiffusionParams`, `DiffusersRepo`, `ImageModels`, `Multipart`, `ImagePipeline`, `Imaging`, `ImageApi`, `ImageCli`,
//! `ImageStore`, `Vp8l`, `FlowScheduler`, `WanTransformer`, `WanVae`, `WanPipeline`.
pub mod ops;
pub mod params;
pub mod rng;
pub mod scheduler;
pub mod unet;
pub mod unigram_tokenizer;
pub mod umt5_encoder;
pub mod vae;
//! Diffusion stack (work packages D1-D5 of docs/30 §30.9.4): the float32 operations, the CLIP / UMT5 text
//! encoders and tokenizers, the schedulers, the UNet and the VAE, the image pipeline (txt2img / img2img /
//! inpainting), the imaging helpers, the API layer, the image store, the VP8L WebP encoder and the Wan 2.1
//! diffusion transformer, causal 3-D VAE, flow-matching scheduler and pipeline.
//!
//! Port of the Java package `org.robomiri.jllm.diffusion`: `Ops`, `CpuOps`, `Tn`, `Rng`, `Scheduler`, `ClipTokenizer`,
//! `UnigramTokenizer`, `ClipText`, `Umt5Encoder`, `UNet`, `Vae`, `Checkpoint`, `Loader`, `Devices`, `LatentPreview`,
//! `DiffusionParams`, `DiffusersRepo`, `ImageModels`, `Multipart`, `ImagePipeline`, `Imaging`, `ImageApi`, `ImageCli`,
//! `ImageStore`, `Vp8l`, `FlowScheduler`, `WanTransformer`, `WanVae`, `WanPipeline`.

pub use checkpoint::{Checkpoint, Loader};
pub use clip_text::ClipText;
pub use clip_tokenizer::ClipTokenizer;
pub use cpu_ops::CpuOps;
pub use devices::Devices;
//! Diffusion stack (work packages D1-D5 of docs/30 §30.9.4): the float32 operations, the CLIP / UMT5 text
//! encoders and tokenizers, the schedulers, the UNet and the VAE, the image pipeline (txt2img / img2img /
//! inpainting), the imaging helpers, the API layer, the image store, the VP8L WebP encoder and the Wan 2.1
//! diffusion transformer, causal 3-D VAE, flow-matching scheduler and pipeline.
//!
//! Port of the Java package `org.robomiri.jllm.diffusion`: `Ops`, `CpuOps`, `Tn`, `Rng`, `Scheduler`, `ClipTokenizer`,
//! `UnigramTokenizer`, `ClipText`, `Umt5Encoder`, `UNet`, `Vae`, `Checkpoint`, `Loader`, `Devices`, `LatentPreview`,
//! `DiffusionParams`, `DiffusersRepo`, `ImageModels`, `Multipart`, `ImagePipeline`, `Imaging`, `ImageApi`, `ImageCli`,
//! `ImageStore`, `Vp8l`, `FlowScheduler`, `WanTransformer`, `WanVae`, `WanPipeline`.
pub use ops::{Act, Kind, Ops, Tensor};
pub use params::DiffusionParams;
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
