//! Port of `diffusion/WanPipeline.java`: text-to-video with Wan 2.1 (diffusers layout): UMT5 text encoder → diffusion
//! transformer over the video latent, flow matching with classifier-free guidance → causal 3-D VAE.
//!
//! ```text
//!   prompt ──UnigramTokenizer──▶ ids ──UMT5 (CPU, int8)──▶ [L, 4096] (zero-padded to 512 rows) ─┐
//!   seed ──▶ noise [F', h, w, 16] with F' = (frames − 1)/4 + 1, h = H/8, w = W/8                  │ cross-attention
//!   for each step:  v = v_neg + g (v_pos − v_neg)  with v = DiT(x, t, text)                       ◀┘   two network calls per step
//!                   x = FlowScheduler.step(v, i, x)
//!   x · std + mean ──VAE decode──▶ 1 + 4 (F' − 1) frames
//! ```
//!
//! The text encoder is large: it is read and quantized to int8 when a request arrives, used for the prompt and the
//! negative prompt, and released before the transformer runs, so its weights and the transformer's are never needed at
//! once. With `text_cache` on, the int8 copy is written next to the float32 files once and later requests read it
//! instead of reading and quantizing the float32 file again.
//!
//! Rust differences: the Java `Request` / `Listener` records are a plain [`Request`] struct and [`Listener`] trait,
//! the results replace Java's `Imaging.Image` with the already-ported [`crate::vision::Rgb`] (same width, height and
//! RGB bytes, built with the same `Imaging.fromUnit` rounding), and [`Devices::open`] returns
//! [`jllm_base::Error::Unsupported`] for the not-yet-ported Metal backend (WP D7). The Wan settings helpers of
//! `VideoCli` (`isWanFolder`, `wanFrames`) are exposed here so the video CLI (WP D6) can reuse them.

#![forbid(unsafe_code)]

use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use jllm_base::{Error, Result, Settings, Value, json};

use super::devices::Devices;
use super::flow_scheduler::{FlowScheduler, Kind as FlowSchedulerKind};
use super::rng::Rng;
use super::umt5_encoder::Umt5Encoder;
use super::unigram_tokenizer::UnigramTokenizer;
use super::wan_transformer::WanTransformer;
use super::wan_vae::WanVae;
use crate::javamath::{io_err, round_f32};
use crate::javastr;
use crate::vision::Rgb;

/// The largest number of text tokens the pipeline encodes (`WanPipeline.MAX_TEXT`).
pub const MAX_TEXT: usize = 512;

/// One generation request (Java `WanPipeline.Request`).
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
}

/// Called while a clip is generated (Java `WanPipeline.Listener`).
pub trait Listener {
    fn progress(&mut self, step: usize, steps: usize);

    fn cancelled(&self) -> bool {
        false
    }
}

/// The `VideoPipeline.CancellationException` of the listener hook; it travels as [`Error::Other`].
#[derive(Debug)]
pub struct Cancelled;

impl fmt::Display for Cancelled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("cancelled")
    }
}

impl std::error::Error for Cancelled {}

/// True when `e` is the listener cancellation of [`WanPipeline::generate`].
pub fn is_cancelled(e: &Error) -> bool {
    match e {
        Error::Other(b) => b.downcast_ref::<Cancelled>().is_some(),
        _ => false,
    }
}

/// `String.replaceAll("\\s+", " ").strip()`: Java's default regex `\s` is ASCII `[ \t\n\x0B\f\r]`, and `strip` is
/// `Character.isWhitespace`.
fn clean(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_space = false;
    for c in s.chars() {
        if matches!(c, ' ' | '\t' | '\n' | '\u{0B}' | '\u{0C}' | '\r') {
            if !in_space {
                out.push(' ');
                in_space = true;
            }
        } else {
            out.push(c);
            in_space = false;
        }
    }
    javastr::strip(&out).to_string()
}

/// `[tokens, d]` UMT5 rows zero-padded to [`MAX_TEXT`] rows (diffusers' `_get_t5_prompt_embeds`).
fn padded(emb: &[f32], tokens: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0f32; MAX_TEXT * d];
    let n = tokens * d;
    let n = n.min(emb.len());
    out[..n].copy_from_slice(&emb[..n]);
    out
}

/// `Imaging.fromUnit`: `f / 2 + 0.5`, times 255, Java `Math.round`, clamped to 0..255.
fn from_unit(f: &[f32], w: usize, h: usize) -> Result<Rgb> {
    let mut rgb = vec![0u8; w * h * 3];
    for i in 0..rgb.len() {
        let v = f[i] / 2f32 + 0.5f32;
        let q = round_f32(v * 255f32);
        rgb[i] = q.clamp(0, 255) as u8;
    }
    Rgb::new(w, h, rgb)
}

/// `VideoCli.isWanFolder`: true when `source` holds a `model_index.json` of class `WanPipeline`.
pub fn is_wan_folder(source: &Path) -> bool {
    let p = source.join("model_index.json");
    let Ok(text) = fs::read_to_string(&p) else {
        return false;
    };
    let Ok(v) = json::parse(&text) else {
        return false;
    };
    v.str("_class_name", "") == "WanPipeline"
}

/// `VideoCli.wanFrames`: Wan's frame count is 13 when `video.frames` is still its default, else `frames` rounded down
/// to `4k + 1` (with at least 1).
pub fn wan_frames(s: &Settings) -> Result<i32> {
    if s.source("video.frames")? == "default" {
        return Ok(13);
    }
    let frames = s.get_int("video.frames")?;
    Ok((frames.max(1) - 1) / 4 * 4 + 1)
}

/// The per-step debugging hook of [`WanPipeline`] (Java `WanPipeline.stepHook`).
pub type StepHook = Box<dyn FnMut(usize, &[f32])>;

/// The Wan 2.1 text-to-video pipeline (Java `WanPipeline`).
pub struct WanPipeline<'a> {
    pub dir: PathBuf,
    devices: &'a Devices,
    dit: WanTransformer<'a>,
    vae: WanVae<'a>,
    scheduler_config: Value,
    q8: bool,
    text_cache: bool,
    tokenizer: UnigramTokenizer,
    pub text_ns: u64,
    pub dit_ns: u64,
    pub vae_ns: u64,
    pub total_ns: u64,
    pub last_latents: Option<Vec<f32>>,
    pub last_pixels: Option<Vec<f32>>,
    /// Debugging hook called with the latents `[F', h, w, 16]` after every sampler step.
    pub step_hook: Option<StepHook>,
}

impl<'a> WanPipeline<'a> {
    /// `WanPipeline(dir, devices, q8)` (text cache off).
    pub fn new(dir: &Path, devices: &'a Devices, q8: bool) -> Result<WanPipeline<'a>> {
        WanPipeline::with_cache(dir, devices, q8, false)
    }

    /// `WanPipeline(dir, devices, q8, textCache)`: with `q8` and `text_cache`, keep the int8 text encoder on disk
    /// next to its float32 files and read it on later requests.
    pub fn with_cache(
        dir: &Path,
        devices: &'a Devices,
        q8: bool,
        text_cache: bool,
    ) -> Result<WanPipeline<'a>> {
        let index_text = fs::read_to_string(dir.join("model_index.json"))?;
        let index = json::parse(&index_text)?;
        let class = index.str("_class_name", "");
        if class != "WanPipeline" {
            return Err(io_err(format!(
                "unsupported pipeline {class} in {} (Wan 2.1 text-to-video: WanPipeline)",
                dir.display()
            )));
        }
        let tokenizer = UnigramTokenizer::new(&dir.join("tokenizer").join("tokenizer.json"))?;
        let dit = WanTransformer::new(devices.main(), &dir.join("transformer"))?;
        let vae = WanVae::new(devices.vae(), &dir.join("vae"))?;
        let sc = dir.join("scheduler").join("scheduler_config.json");
        let scheduler_config = if sc.is_file() {
            let text = fs::read_to_string(&sc)?;
            json::parse(&text)?
        } else {
            json::parse("{}")?
        };
        Ok(WanPipeline {
            dir: dir.to_path_buf(),
            devices,
            dit,
            vae,
            scheduler_config,
            q8,
            text_cache,
            tokenizer,
            text_ns: 0,
            dit_ns: 0,
            vae_ns: 0,
            total_ns: 0,
            last_latents: None,
            last_pixels: None,
            step_hook: None,
        })
    }

    pub fn size_multiple(&self) -> i32 {
        16
    }

    pub fn weight_bytes(&self) -> u64 {
        self.dit.weight_bytes() + self.vae.weight_bytes()
    }

    fn ids(&self, text: &str) -> Vec<i32> {
        let mut ids = self.tokenizer.encode(&clean(text));
        if ids.len() > MAX_TEXT {
            ids.truncate(MAX_TEXT);
            ids[MAX_TEXT - 1] = self.tokenizer.eos();
        }
        ids
    }

    /// `WanPipeline.generate`: returns the decoded frames, each `[H, W, 3]` in unit bytes, and leaves the last latents
    /// and unit-float pixels in [`last_latents`](Self::last_latents) / [`last_pixels`](Self::last_pixels).
    pub fn generate(
        &mut self,
        r: &Request,
        listener: Option<&mut dyn Listener>,
    ) -> Result<Vec<Rgb>> {
        let res = self.generate_inner(r, listener);
        self.devices.main().trim(1u64 << 30);
        res
    }

    fn generate_inner(
        &mut self,
        r: &Request,
        mut listener: Option<&mut dyn Listener>,
    ) -> Result<Vec<Rgb>> {
        let m = self.size_multiple();
        if r.width % m != 0 || r.height % m != 0 || r.width < m || r.height < m {
            return Err(Error::invalid(format!(
                "width and height must be multiples of {m}, got {}x{}",
                r.width, r.height
            )));
        }
        if r.frames < 1 || (r.frames - 1) % 4 != 0 {
            return Err(Error::invalid(format!(
                "frames must be 4k + 1 (1, 5, 9, ... 81), got {}",
                r.frames
            )));
        }
        if !(1..=200).contains(&r.steps) {
            return Err(Error::invalid("steps must be 1..200"));
        }
        let cfg = r.guidance > 1.0 + 1e-9;
        let t0 = Instant::now();
        // 1. text
        let pid = self.ids(&r.prompt);
        let nid = self.ids(&r.negative_prompt);
        let (pe, ne) = {
            let enc =
                Umt5Encoder::with_cache(&self.dir.join("text_encoder"), self.q8, self.text_cache)?;
            let pe = enc.encode(&pid)?;
            let ne = if cfg { Some(enc.encode(&nid)?) } else { None };
            (pe, ne)
        };
        let d = pe.len() / pid.len();
        let cond = self
            .dit
            .encode_text(&padded(&pe, pid.len(), d), MAX_TEXT)?;
        let uncond = if cfg {
            Some(self.dit.encode_text(
                &padded(ne.as_ref().unwrap(), nid.len(), d),
                MAX_TEXT,
            )?)
        } else {
            None
        };
        self.devices.main().sync();
        self.text_ns = t0.elapsed().as_nanos() as u64;
        self.dit_ns = 0;
        self.vae_ns = 0;

        let lf = ((r.frames - 1) / 4 + 1) as usize;
        let lh = (r.height / 8) as usize;
        let lw = (r.width / 8) as usize;
        let c = self.dit.in_channels;
        let mut rng = Rng::new(r.seed);
        let nchw = rng.normal(c * lf * lh * lw);
        let mut x = vec![0f32; nchw.len()];
        // PyTorch's [C, F, h, w] to [F, h, w, C]
        for ch in 0..c {
            for p in 0..lf * lh * lw {
                x[p * c + ch] = nchw[ch * lf * lh * lw + p];
            }
        }
        let kind = FlowSchedulerKind::parse(&r.scheduler)?;
        let mut sched = FlowScheduler::new(&self.scheduler_config, kind)?;
        sched.set_timesteps(r.steps as usize)?;
        if let Some(l) = listener.as_deref_mut() {
            l.progress(0, sched.steps());
        }
        for i in 0..sched.steps() {
            if listener.as_ref().is_some_and(|l| l.cancelled()) {
                return Err(Error::other(Cancelled));
            }
            let u0 = Instant::now();
            let ts = sched.timestep(i) as f32;
            let mut v = self.dit.forward(&x, lf, lh, lw, ts, &cond)?;
            if cfg {
                let vu = self
                    .dit
                    .forward(&x, lf, lh, lw, ts, uncond.as_ref().unwrap())?;
                let g = r.guidance as f32;
                for k in 0..v.len() {
                    v[k] = vu[k] + g * (v[k] - vu[k]);
                }
            }
            self.dit_ns += u0.elapsed().as_nanos() as u64;
            x = sched.step(&v, i, &x);
            if let Some(h) = self.step_hook.as_deref_mut() {
                h(i, &x);
            }
            if let Some(l) = listener.as_deref_mut() {
                l.progress(i + 1, sched.steps());
            }
        }
        self.last_latents = Some(x.clone());
        // 2. decode: x * std + mean per channel
        let mut z = vec![0f32; x.len()];
        for p in 0..x.len() / c {
            for ch in 0..c {
                z[p * c + ch] =
                    x[p * c + ch] * self.vae.latents_std[ch] + self.vae.latents_mean[ch];
            }
        }
        let v0 = Instant::now();
        let px = self.vae.decode(&z, lf, lh, lw)?;
        self.vae_ns = v0.elapsed().as_nanos() as u64;
        self.last_pixels = Some(px.clone());
        let of = 1 + 4 * (lf - 1);
        let w = lw * 8;
        let h = lh * 8;
        let mut out = Vec::with_capacity(of);
        for f in 0..of {
            let start = f * w * h * 3;
            let end = (f + 1) * w * h * 3;
            out.push(from_unit(&px[start..end], w, h)?);
        }
        self.total_ns = t0.elapsed().as_nanos() as u64;
        Ok(out)
    }
}

/// `VideoCli`'s command-line boundary for a Wan folder: the flags become a [`Request`] with the same defaults as
/// Java's `runWan` (steps 30, guidance 5, width 480 / height 272 / height=width for other widths, scheduler unipc).
/// The caller supplies the seed when `image.seed` / `video.seed` is unset (Java picks a random seed there). The video
/// file encoder itself is WP D6.
pub fn request_from_settings(
    s: &Settings,
    seed: i64,
) -> Result<Request> {
    fn pick(s: &Settings, image_key: &str, video_key: &str) -> Result<String> {
        if s.source(image_key)? != "default" {
            Ok(s.get(image_key)?.to_string())
        } else {
            Ok(s.get(video_key)?.to_string())
        }
    }
    let prompt = if s.has("prompt") {
        s.get("prompt")?.to_string()
    } else {
        "a red balloon floating over a green hill, white clouds moving, photo".to_string()
    };
    let frames = wan_frames(s)?;
    let steps_s = pick(s, "image.steps", "video.steps")?;
    let steps: i32 = steps_s
        .parse()
        .map_err(|_| Error::invalid(format!("For input string: \"{steps_s}\"")))?;
    let steps = if steps <= 0 { 30 } else { steps };
    let guidance_s = pick(s, "image.guidance", "video.guidance")?;
    let guidance: f64 = guidance_s
        .parse()
        .map_err(|_| Error::invalid(format!("For input string: \"{guidance_s}\"")))?;
    let guidance = if guidance < 0.0 { 5.0 } else { guidance };
    let w_s = pick(s, "image.width", "video.width")?;
    let mut w: i32 = w_s
        .parse()
        .map_err(|_| Error::invalid(format!("For input string: \"{w_s}\"")))?;
    let h_s = pick(s, "image.height", "video.height")?;
    let mut h: i32 = h_s
        .parse()
        .map_err(|_| Error::invalid(format!("For input string: \"{h_s}\"")))?;
    if w == 0 {
        w = 480;
    }
    if h == 0 {
        h = if w == 480 { 272 } else { w };
    }
    let scheduler = pick(s, "image.scheduler", "video.scheduler")?;
    let scheduler = if scheduler.is_empty() {
        "unipc".to_string()
    } else {
        scheduler
    };
    Ok(Request {
        prompt,
        negative_prompt: pick(s, "image.negative", "video.negative")?,
        width: w,
        height: h,
        frames,
        steps,
        guidance,
        seed,
        scheduler,
    })
}
