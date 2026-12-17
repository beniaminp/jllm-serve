//! Port of `diffusion/VideoPipeline.java`: text-to-video with AnimateDiff, a Stable Diffusion 1.x model whose UNet
//! got a motion adapter (a temporal transformer after every ResNet / attention pair, `UNet::attach_motion`).
//!
//! ```text
//!   text ──CLIP──▶ embeddings (repeated for every frame)
//!   noise [F frames × h × w × 4] ──▶ UNet (frames in the batch, temporal attention across them) ◀── repeated per
//!                                    step; guidance runs it on [negative, prompt] clips and combines
//!                                    ε = ε_neg + g (ε_prompt − ε_neg), then the scheduler updates the whole clip
//!   latents ──VAE decoder, one frame at a time──▶ F pictures
//! ```
//!
//! The random numbers are drawn in the order of diffusers' `AnimateDiffPipeline`: one tensor of shape
//! `[4, F, h, w]` (channels first, then frames) from the stream of `seed`, stored frames-major `[F, h·w, 4]`.
//! Like `ImagePipeline` (whose text encoder, UNet weights, VAE and device it owns) it serves one request at a time
//! (`&mut self` replaces Java's `synchronized generate`).
//!
//! Differences from Java: [`generate`](VideoPipeline::generate) returns D4's [`PipelineError`] (validation and
//! scheduler errors are `Invalid`, listener cancellation is `Cancelled`, model errors are `Image`); the `Defaults`
//! and `Request` records are plain structs; `unsafe` is forbidden. `-Djllm.video.nomotion=true` is read from the
//! environment variable `JLLM_VIDEO_NOMOTION` (value `true`, case-insensitive) in this build.

#![forbid(unsafe_code)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use indexmap::IndexMap;
use jllm_base::{Result, Value};

use super::devices::Devices;
use super::image_pipeline::{ImagePipeline, PipelineError};
use super::imaging::{self, Image};
use super::latent_preview;
use super::rng::Rng;
use super::scheduler::{Kind as SchedulerKind, Scheduler};
use super::unet::{Cond, UNet};
use crate::javamath::io_err;

/// One generation request (Java `VideoPipeline.Request`).
#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: String,
    pub negative_prompt: String,
    pub width: i32,
    pub height: i32,
    pub frames: i32,
    pub steps: i32,
    pub guidance: f64,
    pub seed: i64,
    pub scheduler: String,
    pub clip_skip: i32,
}

/// Called while a clip is generated (Java `VideoPipeline.Listener`).
pub trait Listener {
    /// `step`: steps done (`0..=steps`); `preview`: a cheap preview (first frame at latent resolution), or `None`
    /// if [`Listener::wants_preview`] is false.
    fn progress(&mut self, step: usize, steps: usize, preview: Option<&Image>);

    /// Called after each frame is decoded to pixels (`0 < frame <= frames`).
    fn decoded(&mut self, _frame: usize, _frames: usize) {}

    fn wants_preview(&self) -> bool {
        false
    }

    /// True to stop early (the client left).
    fn cancelled(&self) -> bool {
        false
    }
}

/// Recommended settings of this model (Java `VideoPipeline.Defaults`).
#[derive(Clone, Debug, PartialEq)]
pub struct Defaults {
    pub frames: i32,
    pub fps: i32,
    pub steps: i32,
    pub guidance: f64,
    pub size: i32,
    pub scheduler: String,
}

/// Debugging hook called with the latents `[F, h·w, 4]` after every sampler step (Java `stepHook`).
pub type VideoStepHook = Box<dyn FnMut(usize, &[f32]) + Send>;

/// The AnimateDiff video pipeline (Java `VideoPipeline`).
pub struct VideoPipeline {
    pub base_dir: PathBuf,
    pub adapter_dir: PathBuf,
    pub defaults: Defaults,
    /// The SD 1.x pipeline whose text encoder, UNet, VAE and device are used.
    base: ImagePipeline,
    scheduler_config: Value,
    /// Frames the VAE decodes at once.
    decode_chunk: usize,

    /// Time spent in the last `generate` call: text encoder, UNet evaluations, VAE decoding, everything.
    pub text_ns: u64,
    pub unet_ns: u64,
    pub vae_ns: u64,
    pub total_ns: u64,

    /// Diagnostics of the last clip: the final latents (frames-major `[F, h·w, 4]`) and decoded pixels before
    /// clamping.
    pub last_latents: Option<Vec<f32>>,
    pub last_pixels: Option<Vec<f32>>,

    /// Debugging: called with the latents (`[F, h·w, 4]`) after every sampler step.
    pub step_hook: Option<VideoStepHook>,
}

impl VideoPipeline {
    pub fn new(base_dir: &Path, adapter_dir: &Path, devices: Devices) -> Result<VideoPipeline> {
        let mut base = ImagePipeline::new(base_dir, devices, None)?;
        if base.xl {
            return Err(io_err(format!(
                "AnimateDiff motion adapters exist for Stable Diffusion 1.x models; {} is an SDXL model",
                base_dir.display()
            )));
        }
        if base.has_inpaint_unet() {
            return Err(io_err(format!(
                "{} is an inpainting model: use a plain text-to-image Stable Diffusion 1.x model as the base",
                base_dir.display()
            )));
        }
        base.unet_mut().attach_motion(adapter_dir)?;
        // AnimateDiff was trained with the "linear" beta schedule (not Stable Diffusion's scaled linear) and
        // linspace timesteps
        let mut c: IndexMap<String, Value> = match base.scheduler_config() {
            Value::Object(m) => m.clone(),
            _ => IndexMap::new(),
        };
        c.insert("beta_schedule".into(), Value::Str("linear".into()));
        c.insert("beta_start".into(), Value::Double(0.00085));
        c.insert("beta_end".into(), Value::Double(0.012));
        c.insert("clip_sample".into(), Value::Bool(false));
        c.insert("timestep_spacing".into(), Value::Str("linspace".into()));
        c.insert("steps_offset".into(), Value::Long(1));
        let max_frames = base.unet().motion_max_frames() as i32;
        let size = base.defaults.size.min(512) as i32;
        let defaults = Defaults {
            frames: 16.min(max_frames),
            fps: 8,
            steps: 25,
            guidance: 7.5,
            size,
            scheduler: "ddim".into(),
        };
        Ok(VideoPipeline {
            base_dir: base_dir.to_path_buf(),
            adapter_dir: adapter_dir.to_path_buf(),
            defaults,
            base,
            scheduler_config: Value::Object(c),
            decode_chunk: 1,
            text_ns: 0,
            unet_ns: 0,
            vae_ns: 0,
            total_ns: 0,
            last_latents: None,
            last_pixels: None,
            step_hook: None,
        })
    }

    /// The UNet with the motion adapter attached (tests compare single evaluations).
    pub fn unet(&self) -> &UNet<'static> {
        self.base.unet()
    }

    /// Mutable UNet access (tests run one video evaluation directly).
    pub fn unet_mut(&mut self) -> &mut UNet<'static> {
        self.base.unet_mut()
    }

    /// The SD 1.x pipeline underneath (access to its VAE and devices in tests).
    pub fn base(&self) -> &ImagePipeline {
        &self.base
    }

    /// Frames the VAE decodes in one call (memory against speed; 1 keeps the peak lowest).
    pub fn set_decode_chunk(&mut self, frames: i32) {
        self.decode_chunk = frames.max(1) as usize;
    }

    /// Pixel size must be a multiple of this.
    pub fn size_multiple(&self) -> i32 {
        self.base.size_multiple() as i32
    }

    /// The longest clip the motion adapter supports.
    pub fn max_frames(&self) -> i32 {
        self.base.unet().motion_max_frames() as i32
    }

    pub fn description(&self) -> String {
        let adapter = self
            .adapter_dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "null".to_string());
        format!(
            "AnimateDiff on {}, motion adapter {}, {}",
            self.base.class_name,
            adapter,
            self.base.devices().description()
        )
    }

    pub fn weight_bytes(&self) -> u64 {
        self.base.weight_bytes()
    }

    pub fn memory_bytes(&self) -> u64 {
        self.base.memory_bytes()
    }

    /// Images larger than `tile` latent pixels per side go through the VAE in tiles that overlap by `overlap`.
    pub fn set_vae_tiling(&mut self, tile: usize, overlap: usize) {
        self.base.set_vae_tiling(tile, overlap);
    }

    fn validate(&self, r: &Request) -> std::result::Result<(), String> {
        let m = self.size_multiple();
        if r.width < m || r.height < m || r.width % m != 0 || r.height % m != 0 {
            return Err(format!(
                "width and height must be multiples of {m} for this model, got {}x{}",
                r.width, r.height
            ));
        }
        if i64::from(r.width) * i64::from(r.height) > 1024 * 1024 {
            return Err("clips larger than 1024x1024 pixels are not supported".to_string());
        }
        if r.frames < 1 || r.frames > self.max_frames() {
            return Err(format!(
                "frames must be 1..{} for this motion adapter",
                self.max_frames()
            ));
        }
        if r.steps < 1 || r.steps > 200 {
            return Err("steps must be 1..200".to_string());
        }
        if r.guidance < 0.0 || r.guidance > 50.0 {
            return Err("guidance must be 0..50".to_string());
        }
        Ok(())
    }

    /// `[C, F, h, w]` (PyTorch's order) to the layout used here, `[F, h·w, C]`.
    pub fn to_frames(cfhw: &[f32], c: usize, f: usize, hw: usize) -> Vec<f32> {
        let mut out = vec![0f32; cfhw.len()];
        for ch in 0..c {
            for fr in 0..f {
                let src = (ch * f + fr) * hw;
                for p in 0..hw {
                    out[(fr * hw + p) * c + ch] = cfhw[src + p];
                }
            }
        }
        out
    }

    /// Generates one clip.
    pub fn generate(
        &mut self,
        r: &Request,
        listener: Option<&mut (dyn Listener + '_)>,
    ) -> std::result::Result<Vec<Image>, PipelineError> {
        self.validate(r).map_err(PipelineError::Invalid)?;
        let f = r.frames as usize;
        let lh = (r.height / self.base.vae().scale as i32) as usize;
        let lw = (r.width / self.base.vae().scale as i32) as usize;
        let lc = self.base.vae().latent_channels;
        let lp = lh * lw;
        let frame_len = lp * lc;
        let cfg = r.guidance > 1.0 + 1e-9;
        let t0 = Instant::now();
        self.unet_ns = 0;
        self.vae_ns = 0;
        let ops = self.base.devices().main_arc();
        // text: [bs, 77, C], then each row repeated for every frame of its clip (diffusers' repeat_interleave)
        let enc0 = self
            .base
            .text_embeddings(&r.prompt, &r.negative_prompt, cfg, r.clip_skip.max(0) as usize)
            .map_err(PipelineError::Image)?;
        let bs = if cfg { 2 } else { 1 };
        let d1 = enc0.dim(1);
        let d2 = enc0.dim(2);
        let te = ops.download(&enc0);
        drop(enc0);
        let per_clip = te.len() / bs;
        let mut rep = vec![0f32; te.len() * f];
        for b in 0..bs {
            for fr in 0..f {
                let dst = (b * f + fr) * per_clip;
                rep[dst..dst + per_clip].copy_from_slice(&te[b * per_clip..(b + 1) * per_clip]);
            }
        }
        let enc = ops
            .upload(rep, &[bs * f, d1, d2])
            .map_err(PipelineError::Image)?;
        ops.sync();
        self.text_ns = t0.elapsed().as_nanos() as u64;
        let res = self.generate_inner(
            r,
            &*ops,
            &enc,
            cfg,
            f,
            lh,
            lw,
            lc,
            lp,
            frame_len,
            t0,
            listener,
        );
        drop(enc);
        self.base.devices().main().trim(1u64 << 30);
        self.base.devices().vae().trim(1u64 << 30);
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_inner(
        &mut self,
        r: &Request,
        ops: &dyn super::ops::Ops,
        enc: &super::ops::Tensor,
        cfg: bool,
        f: usize,
        lh: usize,
        lw: usize,
        lc: usize,
        lp: usize,
        frame_len: usize,
        t0: Instant,
        mut listener: Option<&mut (dyn Listener + '_)>,
    ) -> std::result::Result<Vec<Image>, PipelineError> {
        let mut rng = Rng::new(r.seed);
        let kind = SchedulerKind::parse(&r.scheduler).map_err(|e| PipelineError::Invalid(e.to_string()))?;
        let mut sched =
            Scheduler::new(&self.scheduler_config, kind).map_err(|e| PipelineError::Invalid(e.to_string()))?;
        sched
            .set_timesteps(r.steps as usize)
            .map_err(|e| PipelineError::Invalid(e.to_string()))?;
        let mut x = Self::to_frames(&rng.normal(lc * f * lp), lc, f, lp);
        let init = sched.init_noise_sigma();
        for v in &mut x {
            *v *= init;
        }
        if let Some(l) = listener.as_deref_mut() {
            l.progress(0, sched.steps(), None);
        }
        let frames_arg = if no_motion() { 1 } else { f };
        for i in 0..sched.steps() {
            if let Some(l) = listener.as_deref()
                && l.cancelled()
            {
                return Err(PipelineError::Cancelled);
            }
            let input = sched.scale_input(&x, i);
            let batch = if cfg {
                let mut b = vec![0f32; 2 * input.len()];
                b[..input.len()].copy_from_slice(&input);
                b[input.len()..].copy_from_slice(&input);
                b
            } else {
                input
            };
            let u0 = Instant::now();
            let sample = ops
                .upload(batch, &[if cfg { 2 } else { 1 } * f, lh, lw, lc])
                .map_err(PipelineError::Image)?;
            let eps = self
                .base
                .unet_mut()
                .forward(
                    &sample,
                    sched.timestep(i),
                    &Cond { encoder: enc, pooled: None, time_ids: None },
                    frames_arg,
                )
                .map_err(PipelineError::Image)?;
            drop(sample);
            let e = ops.download(&eps);
            drop(eps);
            self.unet_ns += u0.elapsed().as_nanos() as u64;
            let mut guided = vec![0f32; x.len()];
            if cfg {
                let g = r.guidance as f32;
                for k in 0..guided.len() {
                    let eu = e[k];
                    let ec = e[x.len() + k];
                    guided[k] = eu + g * (ec - eu);
                }
            } else {
                let n = guided.len();
                guided.copy_from_slice(&e[..n]);
            }
            let wants = listener.as_ref().is_some_and(|l| l.wants_preview());
            let pv = if wants && i + 1 < sched.steps() {
                let x0 = sched.predict_original(&guided, i, &x);
                Some(
                    latent_preview::render(&x0[..frame_len], lh, lw, false)
                        .map_err(PipelineError::Image)?,
                )
            } else {
                None
            };
            x = sched.step(&guided, i, &x, || {
                Self::to_frames(&rng.normal(lc * f * lp), lc, f, lp)
            });
            if let Some(h) = self.step_hook.as_deref_mut() {
                h(i, &x);
            }
            if let Some(l) = listener.as_deref_mut() {
                l.progress(i + 1, sched.steps(), pv.as_ref());
            }
        }
        self.last_latents = Some(x.clone());
        self.decode(
            &x,
            f,
            lh,
            lw,
            r.width as usize,
            r.height as usize,
            listener,
            t0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode(
        &mut self,
        x: &[f32],
        f: usize,
        lh: usize,
        lw: usize,
        w: usize,
        h: usize,
        mut listener: Option<&mut (dyn Listener + '_)>,
        t0: Instant,
    ) -> std::result::Result<Vec<Image>, PipelineError> {
        let lc = self.base.vae().latent_channels;
        let frame_len = lh * lw * lc;
        let inv = 1f32 / self.base.vae().scaling_factor;
        let fl = w * h * 3;
        let mut out = Vec::new();
        let mut all_px = vec![0f32; f * fl];
        let v0 = Instant::now();
        let mut fr = 0usize;
        while fr < f {
            if let Some(l) = listener.as_deref()
                && l.cancelled()
            {
                return Err(PipelineError::Cancelled);
            }
            let n = self.decode_chunk.min(f - fr);
            let mut z = vec![0f32; n * frame_len];
            for (k, v) in z.iter_mut().enumerate() {
                *v = x[fr * frame_len + k] * inv;
            }
            let px = self
                .base
                .vae()
                .decode(&z, n, lh, lw)
                .map_err(PipelineError::Image)?;
            all_px[fr * fl..fr * fl + px.len()].copy_from_slice(&px);
            for k in 0..n {
                out.push(
                    imaging::from_unit(&px[k * fl..(k + 1) * fl], w, h)
                        .map_err(PipelineError::Image)?,
                );
            }
            fr += n;
            if let Some(l) = listener.as_deref_mut() {
                l.decoded(fr, f);
            }
        }
        self.vae_ns = v0.elapsed().as_nanos() as u64;
        self.last_pixels = Some(all_px);
        self.total_ns = t0.elapsed().as_nanos() as u64;
        Ok(out)
    }

    /// Describes the model for `/v1/models`-style listings.
    pub fn info(&self) -> Value {
        Value::obj([
            ("steps", Value::Long(i64::from(self.defaults.steps))),
            ("guidance", Value::Double(self.defaults.guidance)),
            ("size", Value::Long(i64::from(self.defaults.size))),
            ("frames", Value::Long(i64::from(self.defaults.frames))),
            ("fps", Value::Long(i64::from(self.defaults.fps))),
            ("scheduler", Value::Str(self.defaults.scheduler.clone())),
            ("max_frames", Value::Long(i64::from(self.max_frames()))),
        ])
    }
}

/// Reads the `jllm.video.nomotion` benchmark switch from the environment.
pub fn no_motion() -> bool {
    std::env::var("JLLM_VIDEO_NOMOTION")
        .map(|v| v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}
