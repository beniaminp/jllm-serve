//! Port of `diffusion/ImagePipeline.java`: text-to-image, image-to-image and inpainting with a Stable Diffusion
//! family model in the diffusers folder layout (SD 1.x, SD 2.x including SD-Turbo, SDXL including SDXL-Turbo).
//!
//! ```text
//!   text ──CLIP──▶ embeddings ─┐
//!   noise (or noised photo) ───▶ UNet ◀── repeated per step; classifier-free guidance runs it on [negative, prompt]
//!                               │   and combines ε = ε_neg + g (ε_prompt − ε_neg)
//!                               ▼   scheduler update
//!                            latents ──VAE decoder──▶ pixels
//! ```
//!
//! Each image uses the random stream of `seed + index` (`Rng`). A pipeline serves one request at a time (`&mut self`
//! serialises it, like Java's `synchronized generate`). The AnimateDiff motion adapter is attached to the UNet and
//! used by the video pipeline (D6) through the package-level accessors here; the single-frame pipeline passes
//! `frames = 1`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use indexmap::IndexMap;
use jllm_base::{Error, Result, Value, json};

use super::clip_text::ClipText;
use super::clip_tokenizer::ClipTokenizer;
use super::devices::Devices;
use super::imaging::{self, Image};
use super::latent_preview;
use super::ops::Tensor;
use super::rng::Rng;
use super::scheduler::{Kind as SchedulerKind, Scheduler};
use super::unet::{Cond, UNet};
use super::vae::{Posterior, Vae};
use crate::javamath::{io_err, round_f32};
use crate::javastr;

/// One generation request; every image of it shares prompt, size and settings.
#[derive(Clone, Debug)]
pub struct Request {
    pub prompt: String,
    pub negative_prompt: String,
    pub width: usize,
    pub height: usize,
    pub steps: i32,
    pub guidance: f64,
    pub seed: i64,
    pub scheduler: String,
    pub clip_skip: usize,
    pub init: Option<Image>,
    pub mask: Option<Vec<f32>>,
    pub mask_width: usize,
    pub mask_height: usize,
    pub strength: f64,
}

impl Request {
    /// Java `Request.withInit`: replaces the input picture, mask and strength.
    pub fn with_init(
        mut self,
        init: Option<Image>,
        mask: Option<Vec<f32>>,
        mask_width: usize,
        mask_height: usize,
        strength: f64,
    ) -> Request {
        self.init = init;
        self.mask = mask;
        self.mask_width = mask_width;
        self.mask_height = mask_height;
        self.strength = strength;
        self
    }
}

/// Called while an image is generated.
pub trait Listener {
    /// `image`: index of the image of the request; `step`: steps done (`0..=steps`); `preview`: a cheap preview at
    /// latent resolution when [`Listener::wants_preview`] is true.
    fn progress(&mut self, image: usize, step: usize, steps: usize, preview: Option<&Image>);

    fn wants_preview(&self) -> bool {
        false
    }

    /// True to stop early (the client left).
    fn cancelled(&self) -> bool {
        false
    }
}

/// Recommended settings of this model (Java `ImagePipeline.Defaults`).
#[derive(Clone, Debug, PartialEq)]
pub struct Defaults {
    pub steps: i32,
    pub guidance: f64,
    pub size: usize,
    pub scheduler: String,
    pub distilled: bool,
}

impl Defaults {
    pub fn size_i32(&self) -> i32 {
        self.size as i32
    }
}

/// Errors of [`ImagePipeline::generate`] (Java returns `IllegalArgumentException` / `CancellationException`).
#[derive(Debug)]
pub enum PipelineError {
    /// A bad request (`IllegalArgumentException`): the HTTP API turns this into a 400.
    Invalid(String),
    /// A listener asked to stop (`CancellationException`).
    Cancelled,
    /// Anything else (a model / IO error).
    Image(Error),
}

impl std::fmt::Display for PipelineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PipelineError::Invalid(m) => f.write_str(m),
            PipelineError::Cancelled => f.write_str("cancelled"),
            PipelineError::Image(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for PipelineError {}

impl From<Error> for PipelineError {
    fn from(e: Error) -> Self {
        PipelineError::Image(e)
    }
}

impl From<PipelineError> for Error {
    fn from(e: PipelineError) -> Self {
        match e {
            PipelineError::Invalid(m) => Error::InvalidArgument(m),
            PipelineError::Cancelled => Error::Io(std::io::Error::other("cancelled")),
            PipelineError::Image(e) => e,
        }
    }
}

fn jstr(m: &IndexMap<String, Value>, key: &str, def: &str) -> String {
    match m.get(key) {
        Some(Value::Str(s)) => s.clone(),
        _ => def.to_string(),
    }
}

fn jbool(m: &IndexMap<String, Value>, key: &str, def: bool) -> bool {
    match m.get(key) {
        Some(Value::Bool(b)) => *b,
        _ => def,
    }
}

struct Embeds {
    encoder: Tensor,
    pooled: Option<Vec<f32>>,
    time_ids: Option<Vec<f32>>,
}

/// Debug hook for a 9-channel inpainting run: `(latent mask, masked image latents)`.
pub type InpaintHook = Box<dyn FnMut(&[f32], &[f32]) + Send>;
/// Debug hook after every sampler step: `(step index relative to start, latents)`.
pub type StepHook = Box<dyn FnMut(usize, &[f32]) + Send>;

/// The Stable Diffusion pipeline (Java `ImagePipeline`).
pub struct ImagePipeline {
    pub dir: PathBuf,
    pub class_name: String,
    pub xl: bool,
    devices: Devices,
    tok1: ClipTokenizer,
    tok2: Option<ClipTokenizer>,
    clip1: ClipText<'static>,
    clip2: Option<ClipText<'static>>,
    unet: UNet<'static>,
    vae: Vae<'static>,
    scheduler_config: Value,
    force_zeros_for_empty: bool,
    pub defaults: Defaults,

    /// Time spent in the last `generate` call: text encoders, UNet evaluations, VAE (encode and decode), total.
    pub text_ns: u64,
    pub unet_ns: u64,
    pub vae_ns: u64,
    pub total_ns: u64,

    /// Debugging: called with the latent-resolution mask and the masked image's latents (NHWC) of a 9-channel
    /// inpainting run.
    pub inpaint_hook: Option<InpaintHook>,
    /// Debugging: called with the latents (NHWC) after every sampler step (step number relative to `start`).
    pub step_hook: Option<StepHook>,

    /// Diagnostics of the last image: the final latents (NHWC) and decoded pixels before clamping (-1..1).
    pub last_latents: Option<Vec<f32>>,
    pub last_pixels: Option<Vec<f32>>,
}

impl ImagePipeline {
    /// Loads the model and picks its defaults from the folder name and scheduler config.
    pub fn new(dir: &Path, devices: Devices, turbo_override: Option<bool>) -> Result<ImagePipeline> {
        let index_text = fs::read_to_string(dir.join("model_index.json"))?;
        let index = json::parse_object(&index_text)?;
        let class_name = jstr(&index, "_class_name", "");
        if !class_name.starts_with("StableDiffusion") {
            return Err(io_err(format!(
                "unsupported pipeline {class_name} in {} (Stable Diffusion 1.x / 2.x / XL are supported)",
                dir.display()
            )));
        }
        let xl = index.contains_key("text_encoder_2");
        let force_zeros_for_empty = jbool(&index, "force_zeros_for_empty_prompt", xl);
        let main = devices.main_arc();
        let tok1 = ClipTokenizer::new(&dir.join("tokenizer"))?;
        let clip1 = ClipText::new_owned(main.clone(), &dir.join("text_encoder"))?;
        let (tok2, clip2) = if xl {
            (
                Some(ClipTokenizer::new(&dir.join("tokenizer_2"))?),
                Some(ClipText::new_owned(main.clone(), &dir.join("text_encoder_2"))?),
            )
        } else {
            (None, None)
        };
        let unet = UNet::new_owned(main.clone(), &dir.join("unet"))?;
        let vae = Vae::new_owned(devices.vae_arc(), &dir.join("vae"))?;
        let sc = dir.join("scheduler").join("scheduler_config.json");
        let scheduler_config = if sc.is_file() {
            Value::Object(json::parse_object(&fs::read_to_string(&sc)?)?)
        } else {
            Value::Object(IndexMap::new())
        };
        let name = dir
            .file_name()
            .map(|n| n.to_string_lossy().to_lowercase())
            .unwrap_or_default();
        let turbo = turbo_override.unwrap_or_else(|| {
            name.contains("turbo")
                || (scheduler_config.str("timestep_spacing", "") == "trailing" && name.contains("lcm"))
        });
        let size = if xl {
            1024usize
        } else {
            let sample = unet.sample_size * vae.scale;
            if sample >= 96 { 768 } else { 512 }
        };
        let defaults = if turbo {
            Defaults { steps: 1, guidance: 0.0, size: 512, scheduler: "euler".into(), distilled: true }
        } else {
            Defaults { steps: 25, guidance: 7.5, size, scheduler: "dpmpp_2m_karras".into(), distilled: false }
        };
        Ok(ImagePipeline {
            dir: dir.to_path_buf(),
            class_name,
            xl,
            devices,
            tok1,
            tok2,
            clip1,
            clip2,
            unet,
            vae,
            scheduler_config,
            force_zeros_for_empty,
            defaults,
            text_ns: 0,
            unet_ns: 0,
            vae_ns: 0,
            total_ns: 0,
            inpaint_hook: None,
            step_hook: None,
            last_latents: None,
            last_pixels: None,
        })
    }

    /// Images larger than `tile` latent pixels per side go through the VAE in tiles that overlap by `overlap`.
    pub fn set_vae_tiling(&mut self, tile: usize, overlap: usize) {
        self.vae.tile_latents = tile;
        self.vae.tile_overlap = overlap;
    }

    /// Pixel size must be a multiple of this (the UNet halves the latent several times).
    pub fn size_multiple(&self) -> usize {
        self.vae.scale << (self.unet.block_count - 1)
    }

    /// Bytes of the checkpoint files the networks were read from (what is on disk).
    pub fn weight_bytes(&self) -> u64 {
        self.clip1.weight_bytes()
            + self.clip2.as_ref().map_or(0, |c| c.weight_bytes())
            + self.unet.weight_bytes()
            + self.vae.weight_bytes()
    }

    /// Bytes the networks and their activations occupy on the device.
    pub fn memory_bytes(&self) -> u64 {
        self.devices.memory_bytes()
    }

    pub fn description(&self) -> String {
        format!(
            "{}{}, unet in_channels={}, {}",
            self.class_name,
            if self.xl { " (XL)" } else { "" },
            self.unet.in_channels,
            self.devices.description()
        )
    }

    pub fn has_inpaint_unet(&self) -> bool {
        self.unet.in_channels == 9
    }

    // ------------------------------------------------------------------ parts, for the video pipeline built on the same networks

    /// The UNet (used by the video pipeline, D6).
    pub fn unet(&self) -> &UNet<'static> {
        &self.unet
    }

    /// Mutable UNet access, e.g. to attach an AnimateDiff motion adapter before generating video frames.
    pub fn unet_mut(&mut self) -> &mut UNet<'static> {
        &mut self.unet
    }

    pub fn vae(&self) -> &Vae<'static> {
        &self.vae
    }

    pub fn devices(&self) -> &Devices {
        &self.devices
    }

    pub fn scheduler_config(&self) -> &Value {
        &self.scheduler_config
    }

    /// The text embeddings `[B, 77, C]` of an SD 1.x / 2.x prompt (`B = 2` with guidance: negative, then
    /// positive); the caller drops them. Used by the video pipeline (D6).
    pub fn text_embeddings(
        &self,
        prompt: &str,
        negative: &str,
        cfg: bool,
        clip_skip: usize,
    ) -> Result<Tensor> {
        if self.xl {
            return Err(Error::invalid("video models are built on SD 1.x text encoders"));
        }
        let e = self.embed(prompt, negative, cfg, 0, 0, clip_skip)?;
        Ok(e.encoder)
    }

    // ------------------------------------------------------------------ text

    fn embed(
        &self,
        prompt: &str,
        negative: &str,
        cfg: bool,
        width: usize,
        height: usize,
        clip_skip: usize,
    ) -> Result<Embeds> {
        let ops = self.devices.main();
        let neg = negative;
        let zero_neg = self.xl && self.force_zeros_for_empty && javastr::is_blank(neg);
        let ids1: Vec<Vec<i32>> = if cfg {
            vec![self.tok1.encode_default(neg), self.tok1.encode_default(prompt)]
        } else {
            vec![self.tok1.encode_default(prompt)]
        };
        if !self.xl {
            let o = self.clip1.encode(&ids1, clip_skip, true, false)?;
            return Ok(Embeds { encoder: o.hidden, pooled: None, time_ids: None });
        }
        let tok2 = self.tok2.as_ref().ok_or_else(|| Error::invalid("missing tokenizer_2"))?;
        let clip2 = self.clip2.as_ref().ok_or_else(|| Error::invalid("missing text_encoder_2"))?;
        let ids2: Vec<Vec<i32>> = if cfg {
            vec![tok2.encode_default(neg), tok2.encode_default(prompt)]
        } else {
            vec![tok2.encode_default(prompt)]
        };
        let a = self.clip1.encode(&ids1, 1 + clip_skip, false, false)?;
        let b = clip2.encode(&ids2, 1 + clip_skip, false, true)?;
        let mut cat = ops.concat(&a.hidden, &b.hidden)?;
        let mut pooled = b
            .pooled
            .ok_or_else(|| Error::invalid("text_encoder_2 has no text projection"))?;
        if zero_neg && cfg {
            // the empty negative prompt of SDXL is all zeros rather than the embedding of ""
            let mut hc = ops.download(&cat);
            let per = hc.len() / 2;
            for v in &mut hc[..per] {
                *v = 0f32;
            }
            cat = ops.upload(hc, cat.shape())?;
            let half = pooled.len() / 2;
            for v in &mut pooled[..half] {
                *v = 0f32;
            }
        }
        let bs = if cfg { 2 } else { 1 };
        let mut t = vec![0f32; bs * 6];
        for i in 0..bs {
            let v = [height as f32, width as f32, 0f32, 0f32, height as f32, width as f32];
            t[i * 6..i * 6 + 6].copy_from_slice(&v);
        }
        Ok(Embeds { encoder: cat, pooled: Some(pooled), time_ids: Some(t) })
    }

    // ------------------------------------------------------------------ generation

    /// Generates `n` images (image `k` from the random stream of `seed + k`).
    pub fn generate(
        &mut self,
        r: &Request,
        n: usize,
        mut listener: Option<&mut (dyn Listener + '_)>,
    ) -> std::result::Result<Vec<Image>, PipelineError> {
        self.validate(r).map_err(PipelineError::Invalid)?;
        let cfg = r.guidance > 1.0 + 1e-9;
        let t0 = Instant::now();
        self.unet_ns = 0;
        self.vae_ns = 0;
        let emb = self.embed(
            &r.prompt,
            &r.negative_prompt,
            cfg,
            r.width,
            r.height,
            r.clip_skip,
        )?;
        self.devices.main().sync();
        self.text_ns = t0.elapsed().as_nanos() as u64;
        let mut out = Vec::new();
        for k in 0..n {
            let cancelled = match &listener {
                Some(l) => l.cancelled(),
                None => false,
            };
            if cancelled {
                break;
            }
            let reborrow: Option<&mut (dyn Listener + '_)> = match listener.as_mut() {
                Some(l) => Some(&mut **l),
                None => None,
            };
            let img = self.one(r, k, cfg, &emb, reborrow)?;
            out.push(img);
        }
        self.total_ns = t0.elapsed().as_nanos() as u64;
        self.devices.main().trim(1u64 << 30);
        self.devices.vae().trim(1u64 << 30);
        Ok(out)
    }

    fn validate(&self, r: &Request) -> std::result::Result<(), String> {
        let m = self.size_multiple();
        if r.width < m || r.height < m || !r.width.is_multiple_of(m) || !r.height.is_multiple_of(m) {
            return Err(format!(
                "width and height must be multiples of {m} for this model, got {}x{}",
                r.width, r.height
            ));
        }
        if (r.width as i64) * (r.height as i64) > 2048i64 * 2048i64 {
            return Err("images larger than 2048x2048 pixels are not supported".to_string());
        }
        if r.steps < 1 || r.steps > 200 {
            return Err("steps must be 1..200".to_string());
        }
        if r.guidance < 0.0 || r.guidance > 50.0 {
            return Err("guidance must be 0..50".to_string());
        }
        if r.init.is_none() && r.mask.is_some() {
            return Err("a mask needs an input image".to_string());
        }
        if r.strength < 0.0 || r.strength > 1.0 {
            return Err("strength must be 0..1".to_string());
        }
        Ok(())
    }

    fn one(
        &mut self,
        r: &Request,
        index: usize,
        cfg: bool,
        emb: &Embeds,
        listener: Option<&mut (dyn Listener + '_)>,
    ) -> std::result::Result<Image, PipelineError> {
        let mut listener = listener;
        let w = r.width;
        let h = r.height;
        let lh = h / self.vae.scale;
        let lw = w / self.vae.scale;
        let lc = self.vae.latent_channels;
        let lp = lh * lw;
        let mut rng = Rng::new(r.seed.wrapping_add(index as i64));
        let kind = SchedulerKind::parse(&r.scheduler).map_err(|e| PipelineError::Invalid(e.to_string()))?;
        let spacing = self.spacing_for(r);
        let mut sched =
            Scheduler::with_spacing(&self.scheduler_config, kind, spacing).map_err(|e| PipelineError::Invalid(e.to_string()))?;
        sched
            .set_timesteps(r.steps as usize)
            .map_err(|e| PipelineError::Invalid(e.to_string()))?;
        let nine = self.has_inpaint_unet();
        let inpaint = r.init.is_some() && r.mask.is_some();
        let x: Vec<f32>;
        let mut start = 0usize;
        let mut init_latents: Option<Vec<f32>> = None;
        let mut latent_mask: Option<Vec<f32>> = None;
        let mut masked_latents: Option<Vec<f32>> = None;
        let mut pixel_mask: Option<Vec<f32>> = None;
        let mut noise_for_blend: Option<Vec<f32>> = None;
        let mut init_image: Option<Image> = None;
        if let Some(init) = &r.init {
            let img = imaging::resize_image(init, w, h)?;
            let px = imaging::to_unit(&img);
            init_image = Some(img);
            if inpaint {
                let mask = r
                    .mask
                    .as_ref()
                    .ok_or_else(|| Error::invalid("a mask needs an input image"))?;
                let pm = if r.mask_width == w && r.mask_height == h {
                    mask.clone()
                } else {
                    imaging::resize(mask, r.mask_width, r.mask_height, 1, w, h)?
                };
                latent_mask = Some(imaging::area_resize(&pm, w, h, lw, lh)?);
                pixel_mask = Some(pm);
            }
            // the random numbers are drawn in the order of diffusers' pipelines: the encoded image's sample (when
            // its latents are needed), the noise, then the masked image's sample (inpainting)
            let need_image = !inpaint || !nine || r.strength < 1.0;
            if need_image {
                let e0 = Instant::now();
                let post0 = self.vae.encode(&px, 1, h, w)?;
                self.vae_ns += e0.elapsed().as_nanos() as u64;
                init_latents = Some(self.sample_latents(&post0, &mut rng, lc, lh, lw)?);
            }
            let init_steps = ((r.steps as f64 * r.strength) as i32).min(r.steps);
            start = (r.steps - init_steps).max(0) as usize;
            noise_for_blend = Some(to_nhwc(&rng.normal(lc * lp), lc, lh, lw));
            if nine {
                let mut masked = px.clone();
                if inpaint {
                    let pm = pixel_mask.as_ref().unwrap();
                    for i in 0..pm.len() {
                        if pm[i] >= 0.5f32 {
                            masked[i * 3] = 0f32;
                            masked[i * 3 + 1] = 0f32;
                            masked[i * 3 + 2] = 0f32;
                        }
                    }
                } else {
                    masked.fill(0f32);
                    latent_mask = Some(vec![1f32; lp]);
                }
                let e1 = Instant::now();
                let mp = self.vae.encode(&masked, 1, h, w)?;
                self.vae_ns += e1.elapsed().as_nanos() as u64;
                masked_latents = Some(self.sample_latents(&mp, &mut rng, lc, lh, lw)?);
            } else if inpaint {
                rng.normal(lc * lp); // the reference pipeline also samples the (unused) masked image here
            }
            if init_steps == 0 {
                let z = init_latents
                    .ok_or_else(|| Error::invalid("no latents for the initial image"))?;
                return Ok(self.finish(
                    z,
                    lh,
                    lw,
                    init_image.as_ref(),
                    pixel_mask.as_deref(),
                    w,
                    h,
                )?);
            }
            if inpaint && r.strength >= 1.0 {
                // the inpainting pipelines start from pure noise at full strength
                let mut xv = noise_for_blend.clone().unwrap();
                let s = sched.init_noise_sigma();
                for v in &mut xv {
                    *v *= s;
                }
                x = xv;
            } else {
                x = sched.add_noise(
                    init_latents.as_ref().unwrap(),
                    noise_for_blend.as_ref().unwrap(),
                    start,
                );
            }
        } else {
            let mut xv = to_nhwc(&rng.normal(lc * lp), lc, lh, lw);
            let s = sched.init_noise_sigma();
            for v in &mut xv {
                *v *= s;
            }
            x = xv;
            if nine {
                // an inpainting UNet used without an image: everything is "to be painted"
                latent_mask = Some(vec![1f32; lp]);
                let black = vec![0f32; w * h * 3];
                let e0 = Instant::now();
                let post = self.vae.encode(&black, 1, h, w)?;
                self.vae_ns += e0.elapsed().as_nanos() as u64;
                masked_latents = Some(self.sample_latents(&post, &mut rng, lc, lh, lw)?);
            }
        }
        if nine && self.inpaint_hook.is_some() {
            let lm = latent_mask.as_ref().unwrap();
            let ml = masked_latents.as_ref().unwrap();
            if let Some(hook) = &mut self.inpaint_hook {
                hook(lm, ml);
            }
        }
        let mut x = x;
        let total = sched.steps() - start;
        if let Some(l) = &mut listener {
            l.progress(index, 0, total, None);
        }
        for i in start..sched.steps() {
            let cancelled = match &listener {
                Some(l) => l.cancelled(),
                None => false,
            };
            if cancelled {
                return Err(PipelineError::Cancelled);
            }
            let input = sched.scale_input(&x, i);
            let (in_c, unet_in) = if nine {
                let in_c = lc + 1 + lc;
                let mut u = vec![0f32; lp * in_c];
                let lm = latent_mask.as_ref().unwrap();
                let ml = masked_latents.as_ref().unwrap();
                for p in 0..lp {
                    u[p * in_c..p * in_c + lc].copy_from_slice(&input[p * lc..p * lc + lc]);
                    u[p * in_c + lc] = lm[p];
                    u[p * in_c + lc + 1..p * in_c + lc + 1 + lc]
                        .copy_from_slice(&ml[p * lc..p * lc + lc]);
                }
                (in_c, u)
            } else {
                (lc, input)
            };
            let bs = if cfg { 2 } else { 1 };
            let mut batch = vec![0f32; bs * unet_in.len()];
            for b in 0..bs {
                batch[b * unet_in.len()..(b + 1) * unet_in.len()].copy_from_slice(&unet_in);
            }
            let u0 = Instant::now();
            let sample = self.devices.main().upload(batch, &[bs, lh, lw, in_c])?;
            let eps = self.unet.forward(
                &sample,
                sched.timestep(i),
                &Cond {
                    encoder: &emb.encoder,
                    pooled: emb.pooled.as_deref(),
                    time_ids: emb.time_ids.as_deref(),
                },
                1,
            )?;
            let e = self.devices.main().download(&eps);
            self.unet_ns += u0.elapsed().as_nanos() as u64;
            let oc = self.unet.out_channels;
            let mut guided = vec![0f32; lp * lc];
            let per = lp * oc;
            for p in 0..lp {
                for c in 0..lc {
                    if cfg {
                        let eu = e[p * oc + c];
                        let ec = e[per + p * oc + c];
                        guided[p * lc + c] = eu + (r.guidance as f32) * (ec - eu);
                    } else {
                        guided[p * lc + c] = e[p * oc + c];
                    }
                }
            }
            let mut prev = sched.step(&guided, i, &x, || {
                to_nhwc(&rng.normal(lc * lp), lc, lh, lw)
            });
            if inpaint && !nine {
                // blend the noised original back into the part that is to be kept
                let keep = if i + 1 < sched.steps() {
                    sched.add_noise(
                        init_latents.as_ref().unwrap(),
                        noise_for_blend.as_ref().unwrap(),
                        i + 1,
                    )
                } else {
                    init_latents.as_ref().unwrap().clone()
                };
                let lm = latent_mask.as_ref().unwrap();
                for p in 0..lp {
                    let m = lm[p];
                    for c in 0..lc {
                        prev[p * lc + c] =
                            (1f32 - m) * keep[p * lc + c] + m * prev[p * lc + c];
                    }
                }
            }
            let wants = match &listener {
                Some(l) => l.wants_preview(),
                None => false,
            };
            let pv = if wants && i + 1 < sched.steps() {
                Some(latent_preview::render(
                    &sched.predict_original(&guided, i, &x),
                    lh,
                    lw,
                    self.xl,
                )?)
            } else {
                None
            };
            x = prev;
            if let Some(hook) = &mut self.step_hook {
                hook(i - start, &x);
            }
            if let Some(l) = &mut listener {
                l.progress(index, i + 1 - start, total, pv.as_ref());
            }
        }
        Ok(self.finish(
            x,
            lh,
            lw,
            init_image.as_ref(),
            pixel_mask.as_deref(),
            w,
            h,
        )?)
    }

    /// `(mean + std · ε) · scaling_factor` with ε from the generator's stream.
    fn sample_latents(
        &self,
        post: &Posterior,
        rng: &mut Rng,
        lc: usize,
        lh: usize,
        lw: usize,
    ) -> Result<Vec<f32>> {
        let eps = to_nhwc(&rng.normal(lc * lh * lw), lc, lh, lw);
        let mut z = vec![0f32; eps.len()];
        let sf = self.vae.scaling_factor;
        for i in 0..z.len() {
            z[i] = (post.mean[i] + post.std[i] * eps[i]) * sf;
        }
        Ok(z)
    }

    fn spacing_for(&self, _r: &Request) -> Option<&'static str> {
        if self.defaults.distilled { Some("trailing") } else { None }
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        &mut self,
        x: Vec<f32>,
        lh: usize,
        lw: usize,
        init_image: Option<&Image>,
        pixel_mask: Option<&[f32]>,
        w: usize,
        h: usize,
    ) -> Result<Image> {
        self.last_latents = Some(x.clone());
        let inv = 1f32 / self.vae.scaling_factor;
        let z: Vec<f32> = x.iter().map(|&v| v * inv).collect();
        let v0 = Instant::now();
        let px = self.vae.decode(&z, 1, lh, lw)?;
        self.vae_ns += v0.elapsed().as_nanos() as u64;
        self.last_pixels = Some(px.clone());
        let mut img = imaging::from_unit(&px, w, h)?;
        if let (Some(init), Some(mask)) = (init_image, pixel_mask) {
            // keep the pixels outside the mask exactly as they were (the VAE round trip would change them slightly)
            let mut o = img.rgb.clone();
            for p in 0..w * h {
                let m = mask[p];
                if m < 1f32 {
                    for c in 0..3 {
                        let v = m * f32::from(o[p * 3 + c])
                            + (1f32 - m) * f32::from(init.rgb[p * 3 + c]);
                        o[p * 3 + c] = round_f32(v) as u8;
                    }
                }
            }
            img = Image::new(w, h, o)?;
        }
        Ok(img)
    }
}

/// NCHW noise of PyTorch's generators, as the NHWC layout used here.
fn to_nhwc(nchw: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; nchw.len()];
    for ch in 0..c {
        for p in 0..h * w {
            out[p * c + ch] = nchw[ch * h * w + p];
        }
    }
    out
}
