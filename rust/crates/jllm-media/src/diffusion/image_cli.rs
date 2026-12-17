//! Port of `diffusion/ImageCli.java`: `jllm image` generates pictures from the command line with the `image.*`
//! settings. (The command's registration in `Main`/CL1 is later.)

#![forbid(unsafe_code)]

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use jllm_base::{Result, Settings};
use jllm_model::hub::HuggingFaceHub;

use super::image_models;
use super::image_pipeline::{Listener, Request};
use super::imaging::{self, Image};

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
        b.copy_from_slice(&t.to_le_bytes());
    }
    (u64::from_le_bytes(b) & 0x7fff_ffff) as i64
}

struct Progress {
    n: usize,
}

impl Listener for Progress {
    fn progress(&mut self, image: usize, step: usize, total: usize, _preview: Option<&Image>) {
        if step > 0 {
            eprint!("\rimage {}/{}  step {}/{} ", image + 1, self.n, step, total);
        }
    }
}

fn numbered(p: &Path, i: usize) -> PathBuf {
    let name = p
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let (stem, ext) = match name.rfind('.') {
        Some(dot) => (&name[..dot], &name[dot..]),
        None => (name.as_str(), ".png"),
    };
    let name2 = format!("{stem}-{i}{ext}");
    match p.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(name2),
        _ => PathBuf::from(name2),
    }
}

/// Generates pictures from the command line with the `image.*` settings.
pub fn run(s: &Settings, hub: &HuggingFaceHub, source: &str) -> Result<()> {
    let prompt = if s.has("prompt") {
        s.get("prompt")?.to_string()
    } else {
        "a photo of an astronaut riding a horse on the moon".to_string()
    };
    let mut pipe = image_models::load(s, hub, source)?;
    eprintln!("{}", pipe.description());
    let d = pipe.defaults.clone();
    let steps = if s.get_int("image.steps")? > 0 {
        s.get_int("image.steps")?
    } else {
        d.steps
    };
    let guidance = if s.get_float("image.guidance")? >= 0.0 {
        f64::from(s.get_float("image.guidance")?)
    } else {
        d.guidance
    };
    // --seed (sampling.seed) works here too
    let seed = if s.get_long("image.seed")? >= 0 {
        s.get_long("image.seed")?
    } else if s.get_long("sampling.seed")? >= 0 {
        s.get_long("sampling.seed")?
    } else {
        random_seed()
    };
    let scheduler = if s.opt("image.scheduler")?.is_some() {
        s.get("image.scheduler")?.to_string()
    } else {
        d.scheduler.clone()
    };
    let mut init: Option<Image> = None;
    let mut mask: Option<Vec<f32>> = None;
    let mut msz = (0usize, 0usize);
    if let Some(path) = s.opt("image.init")? {
        init = Some(imaging::decode(&fs::read(path)?)?);
    }
    if let Some(path) = s.opt("image.mask")? {
        let (m, w, h) = imaging::decode_mask(&fs::read(path)?)?;
        mask = Some(m);
        msz = (w, h);
    }
    let mult = pipe.size_multiple() as i32;
    let mut w = s.get_int("image.width")?;
    let mut h = s.get_int("image.height")?;
    if w == 0 && h == 0 {
        w = d.size as i32;
        h = d.size as i32;
        if let Some(img) = &init {
            w = mult.max((img.width as i32 / mult) * mult);
            h = mult.max((img.height as i32 / mult) * mult);
        }
    } else if w == 0 || h == 0 {
        w = w.max(h);
        h = w;
    }
    let strength = if mask.is_some() && s.get_float("image.strength")? == 0.8f32 {
        1.0
    } else {
        f64::from(s.get_float("image.strength")?)
    };
    let n = s.get_int("image.count")? as usize;
    let r = Request {
        prompt,
        negative_prompt: s.get("image.negative")?.to_string(),
        width: w as usize,
        height: h as usize,
        steps,
        guidance,
        seed,
        scheduler,
        clip_skip: 0,
        init,
        mask,
        mask_width: msz.0,
        mask_height: msz.1,
        strength,
    };
    let t0 = std::time::Instant::now();
    let out = pipe.generate(&r, n, Some(&mut Progress { n }))?;
    eprintln!(
        "\n{} image(s) {}x{}, {} step(s), guidance {:.1}, seeds {}..{}: {:.2} s (text {:.2}, unet {:.2}, vae {:.2})",
        out.len(),
        w,
        h,
        steps,
        guidance,
        seed,
        seed + n as i64 - 1,
        t0.elapsed().as_secs_f64(),
        pipe.text_ns as f64 / 1e9,
        pipe.unet_ns as f64 / 1e9,
        pipe.vae_ns as f64 / 1e9,
    );
    let target = PathBuf::from(s.get("image.out")?);
    for (i, img) in out.iter().enumerate() {
        let p = if n == 1 { target.clone() } else { numbered(&target, i + 1) };
        fs::write(&p, imaging::png(img))?;
        println!("{}", p.display());
    }
    Ok(())
}
