//! Port of `diffusion/VideoCli.java`: `jllm video` makes a clip from the command line with the `video.*` settings
//! (the shared flags `--steps`, `--guidance`, `--width`, `--height`, `--seed`, `--scheduler`, `--negative` and
//! `--out` count when given, else the `video.*` values do). A local folder holding a Wan 2.1 pipeline is handled by
//! [`run_wan`] through the settings boundary in `wan_pipeline`.
//!
//! The CLI's registration in `Main`/CL1 is later; this module is the same working `run` implementation as
//! `ImageCli`.

#![forbid(unsafe_code)]

use std::fs;
use std::io::Read;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use jllm_base::javafmt::{parse_double, parse_int, parse_long};
use jllm_base::{Error, Result, Settings};
use jllm_model::hub::HuggingFaceHub;

use super::imaging::Image;
use super::video_encoder::{self, Format};
use super::video_models;
use super::video_pipeline::{Listener, Request, VideoPipeline};
use super::wan_pipeline::{self, WanPipeline};
use crate::vision::Rgb;

fn random_seed() -> i64 {
    let mut b = [0u8; 8];
    let mut ok = false;
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        ok = f.read_exact(&mut b).is_ok();
    }
    if !ok {
        let t = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let mut s = t ^ (u64::from(std::process::id()) << 32);
        for byte in &mut b {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *byte = s as u8;
        }
    }
    (u64::from_le_bytes(b) & 0x7fff_ffff) as i64
}

/// The value of a flag shared with `jllm image` when it was given, else the `video.*` setting.
fn pick(s: &Settings, image_key: &str, video_key: &str) -> Result<String> {
    if s.source(image_key)? != "default" {
        Ok(s.get(image_key)?.to_string())
    } else {
        Ok(s.get(video_key)?.to_string())
    }
}

fn parse_i32(v: &str) -> Result<i32> {
    parse_int(v).ok_or_else(|| Error::invalid(format!("For input string: \"{v}\"")))
}

fn parse_f64(v: &str) -> Result<f64> {
    parse_double(v).ok_or_else(|| Error::invalid(format!("For input string: \"{v}\"")))
}

fn parse_i64(v: &str) -> Result<i64> {
    parse_long(v).ok_or_else(|| Error::invalid(format!("For input string: \"{v}\"")))
}

struct Progress;

impl Listener for Progress {
    fn progress(&mut self, step: usize, total: usize, _preview: Option<&Image>) {
        if step > 0 {
            eprint!("\rstep {step}/{total} ");
        }
    }

    fn decoded(&mut self, frame: usize, total: usize) {
        eprint!("\rdecoded frame {frame}/{total} ");
    }
}

struct WanProgress;

impl wan_pipeline::Listener for WanProgress {
    fn progress(&mut self, step: usize, steps: usize) {
        if step > 0 {
            eprint!("\rstep {step}/{steps} ");
        }
    }
}

/// Wan 2.1 text-to-video from a local folder (docs/23 section 23.12): frames must be 4k + 1 (rounded down), sizes
/// multiples of 16, the text encoder is quantized to int8 on the CPU while it is read (or its int8 copy mapped,
/// `video.text-encoder-cache`).
pub fn run_wan(s: &Settings, source: &str) -> Result<()> {
    let ffmpeg = video_encoder::resolve_ffmpeg(Some(s.get("video.ffmpeg")?));
    let prec = s.get("video.precision")?.to_string();
    let prec = if prec == "auto" { "f32".to_string() } else { prec };
    let seed = parse_i64(&pick(s, "image.seed", "video.seed")?)?;
    let seed = if seed < 0 { random_seed() } else { seed };
    let r = wan_pipeline::request_from_settings(s, seed)?;
    let dev = super::devices::Devices::open(s.get("video.backend")?, &prec, false)?;
    let mut pipe =
        WanPipeline::with_cache(Path::new(source), &dev, true, s.get_bool("video.text-encoder-cache")?)?;
    eprintln!(
        "Wan 2.1 text-to-video, {}, text encoder int8 on the CPU",
        dev.description()
    );
    let t0 = Instant::now();
    let mut progress = WanProgress;
    let clip = pipe.generate(&r, Some(&mut progress))?;
    eprintln!(
        "\n{} frames {}x{}, {} step(s), guidance {:.1}, seed {}: {:.1} s (text {:.1}, transformer {:.1} = {:.1} per step, vae {:.1})",
        clip.len(),
        r.width,
        r.height,
        r.steps,
        r.guidance,
        r.seed,
        t0.elapsed().as_secs_f64(),
        pipe.text_ns as f64 / 1e9,
        pipe.dit_ns as f64 / 1e9,
        pipe.dit_ns as f64 / 1e9 / f64::from(r.steps),
        pipe.vae_ns as f64 / 1e9,
    );
    let mut format = Format::parse(Some(s.get("video.format")?), ffmpeg.is_some())?;
    let mut out_name = if s.source("image.out")? != "default" {
        s.get("image.out")?.to_string()
    } else if !s.get("video.out")?.is_empty() {
        s.get("video.out")?.to_string()
    } else {
        format!("video.{}", format.ext())
    };
    let dot = out_name.rfind('.');
    match dot {
        Some(d) if d > 0 => {
            format = Format::parse(Some(&out_name[d + 1..]), ffmpeg.is_some())?;
        }
        _ => {
            out_name = format!("{out_name}.{}", format.ext());
        }
    }
    let fps = if s.source("video.fps")? == "default" {
        16.0
    } else {
        f64::from(s.get_float("video.fps")?)
    };
    let frames: Vec<Image> = clip
        .into_iter()
        .map(|Rgb { width, height, data }| Image::new(width, height, data))
        .collect::<Result<Vec<_>>>()?;
    fs::write(
        Path::new(&out_name),
        video_encoder::encode(&frames, fps, format, ffmpeg.as_deref())?,
    )?;
    println!("{out_name}");
    Ok(())
}

/// Generates a clip from the command line with the `video.*` settings.
pub fn run(s: &Settings, hub: &HuggingFaceHub, source: &str) -> Result<()> {
    if wan_pipeline::is_wan_folder(Path::new(source)) {
        return run_wan(s, source);
    }
    let prompt = if s.has("prompt") {
        s.get("prompt")?.to_string()
    } else {
        "a red balloon floating over a green hill, white clouds moving, photo".to_string()
    };
    let ffmpeg = video_encoder::resolve_ffmpeg(Some(s.get("video.ffmpeg")?));
    let mut pipe: VideoPipeline = video_models::load(s, hub, source)?;
    eprintln!("{}", pipe.description());
    let d = pipe.defaults.clone();
    let mut steps = parse_i32(&pick(s, "image.steps", "video.steps")?)?;
    if steps <= 0 {
        steps = d.steps;
    }
    let mut guidance = parse_f64(&pick(s, "image.guidance", "video.guidance")?)?;
    if guidance < 0.0 {
        guidance = d.guidance;
    }
    let mut seed = parse_i64(&pick(s, "image.seed", "video.seed")?)?;
    if seed < 0 {
        let sampling = s.get_long("sampling.seed")?;
        seed = if sampling >= 0 { sampling } else { random_seed() };
    }
    let mut scheduler = pick(s, "image.scheduler", "video.scheduler")?;
    if scheduler.is_empty() {
        scheduler = d.scheduler.clone();
    }
    let negative = pick(s, "image.negative", "video.negative")?;
    let mut w = parse_i32(&pick(s, "image.width", "video.width")?)?;
    let mut h = parse_i32(&pick(s, "image.height", "video.height")?)?;
    if w == 0 && h == 0 {
        w = d.size;
        h = d.size;
    } else if w == 0 || h == 0 {
        let m = w.max(h);
        w = m;
        h = m;
    }
    let frames = s.get_int("video.frames")?;
    let fps = f64::from(s.get_float("video.fps")?);
    let mut format = Format::parse(Some(s.get("video.format")?), ffmpeg.is_some())?;
    if format == Format::Mp4 && ffmpeg.is_none() {
        return Err(Error::invalid(format!(
            "video.format=mp4 needs ffmpeg (video.ffmpeg={} found none)",
            s.get("video.ffmpeg")?
        )));
    }
    let r = Request {
        prompt,
        negative_prompt: negative,
        width: w,
        height: h,
        frames,
        steps,
        guidance,
        seed,
        scheduler,
        clip_skip: 0,
    };
    let t0 = Instant::now();
    let clip = pipe.generate(&r, Some(&mut Progress))?;
    let elapsed_s = t0.elapsed().as_secs_f64();
    eprintln!(
        "\n{} frames {}x{}, {} step(s), guidance {:.1}, seed {}: {:.1} s (text {:.2}, unet {:.1} = {:.2} per step, vae {:.1})",
        clip.len(),
        w,
        h,
        steps,
        guidance,
        seed,
        elapsed_s,
        pipe.text_ns as f64 / 1e9,
        pipe.unet_ns as f64 / 1e9,
        pipe.unet_ns as f64 / 1e9 / f64::from(steps),
        pipe.vae_ns as f64 / 1e9,
    );
    let out_name = if s.source("image.out")? != "default" {
        s.get("image.out")?.to_string()
    } else if !s.get("video.out")?.is_empty() {
        s.get("video.out")?.to_string()
    } else {
        format!("video.{}", format.ext())
    };
    let mut target = std::path::PathBuf::from(&out_name);
    let dot = out_name.rfind('.');
    let slash = out_name.rfind('/');
    let has_ext = match dot {
        Some(d) => d > 0 && slash.is_none_or(|sl| d > sl),
        None => false,
    };
    if has_ext {
        let ext = out_name[dot.unwrap() + 1..].to_lowercase();
        if matches!(ext.as_str(), "mp4" | "webp" | "gif") {
            format = Format::parse(Some(&ext), ffmpeg.is_some())?;
        }
    } else {
        target = std::path::PathBuf::from(format!("{out_name}.{}", format.ext()));
    }
    if format == Format::Mp4 && ffmpeg.is_none() {
        return Err(Error::invalid(
            "mp4 output needs ffmpeg: choose a .webp or .gif file name",
        ));
    }
    fs::write(&target, video_encoder::encode(&clip, fps, format, ffmpeg.as_deref())?)?;
    println!("{}", target.display());
    Ok(())
}

// The Wan-folder settings helpers (Java's package-private `isWanFolder` / `wanFrames`; D5 exposes them).
pub use super::wan_pipeline::{is_wan_folder, request_from_settings, wan_frames};
