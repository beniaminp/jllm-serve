//! Port of `diffusion/VideoCompare.java`: compares the video pipeline (AnimateDiff on Stable Diffusion 1.x) with
//! diffusers' `AnimateDiffPipeline` stage by stage (`scripts/diffusion/reference_video.py` writes the references):
//! text embeddings, initial noise, one UNet evaluation on a whole clip, latents after every step and at the end, and
//! the decoded frames.
//!
//! ```text
//! video_compare BASE_DIR ADAPTER_DIR REF_DIR [cpu|metal] [f16|f32]
//! ```
//!
//! `JLLM_COMPARE_TOL=stage=limit,...` sets limits on the largest difference relative to the largest reference value
//! (Java `-Dcompare.tol=...`); `JLLM_COMPARE_QUIET=true` prints no per-stage lines (`-Dcompare.quiet`).

mod common;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use common::{Comparator, bcfhw_to_bfhwc, has, psnr, read_f32, read_json};
use jllm_base::Result;
use jllm_media::diffusion::unet::Cond;
use jllm_media::diffusion::video_pipeline::{Request, VideoPipeline};
use jllm_media::diffusion::{Devices, Ops, Rng};

fn usage() -> ! {
    eprintln!("usage: video_compare BASE_DIR ADAPTER_DIR REF_DIR [cpu|metal] [f16|f32]");
    std::process::exit(1);
}

fn run(args: &[String]) -> Result<usize> {
    let base = PathBuf::from(&args[0]);
    let adapter = PathBuf::from(&args[1]);
    let refdir = PathBuf::from(&args[2]);
    let backend = args.get(3).map(String::as_str).unwrap_or("cpu");
    let precision = args.get(4).map(String::as_str).unwrap_or("f32");
    let mut cmp = Comparator::from_env()?;
    let meta = read_json(&refdir.join("ref.json"))?;
    let cfg = meta.bool("cfg", true);
    let w = meta.num("width", 64) as usize;
    let h = meta.num("height", 64) as usize;
    let nf = meta.num("frames", 4) as usize;
    let lh = h / 8;
    let lw = w / 8;
    let hw = lh * lw;
    let steps = meta.num("steps", 3) as i32;
    let guidance = meta.dbl("guidance", 5.0);
    let seed = meta.num("seed", 7);
    let prompt = meta.str("prompt", "").to_string();
    let negative = meta.str("negative", "").to_string();
    let scheduler = meta.str("scheduler", "ddim").to_string();
    let t0 = Instant::now();

    let dev = Devices::open(backend, precision, false)?;
    let mut pipe = VideoPipeline::new(&base, &adapter, dev)?;
    let ops_arc = pipe.base().devices().main_arc();
    let ops: &dyn Ops = ops_arc.as_ref();

    if has(&refdir, "noise.f32") {
        let got = Rng::new(seed).normal(4 * nf * hw);
        cmp.report("noise", &got, &read_f32(&refdir.join("noise.f32"))?)?;
    }
    if has(&refdir, "unet_out.f32") {
        let b = if cfg { 2 } else { 1 };
        let uin = bcfhw_to_bfhwc(&read_f32(&refdir.join("unet_in.f32"))?, b, 4, nf, hw);
        let want_out = bcfhw_to_bfhwc(&read_f32(&refdir.join("unet_out.f32"))?, b, 4, nf, hw);
        let text = read_f32(&refdir.join("text.f32"))?;
        let per = text.len() / b;
        let mut rep = vec![0f32; text.len() * nf];
        for i in 0..b {
            for fr in 0..nf {
                let dst = (i * nf + fr) * per;
                rep[dst..dst + per].copy_from_slice(&text[i * per..(i + 1) * per]);
            }
        }
        let enc = ops.upload(rep, &[b * nf, 77, per / 77])?;
        let xin = ops.upload(uin, &[b * nf, lh, lw, 4])?;
        let u0 = Instant::now();
        let out = pipe.unet_mut().forward(
            &xin,
            meta.dbl("t0", 0.0) as f32,
            &Cond { encoder: &enc, pooled: None, time_ids: None },
            nf,
        )?;
        let got = ops.download(&out);
        cmp.say(&format!("unet eval      {:.2} s", u0.elapsed().as_secs_f64()));
        cmp.report("unet", &got, &want_out)?;
    }

    type StepLog = Arc<Mutex<Vec<(usize, Vec<f32>)>>>;
    let steps_got: StepLog = Arc::new(Mutex::new(Vec::new()));
    if has(&refdir, "step_0.f32") {
        let shared = steps_got.clone();
        pipe.step_hook = Some(Box::new(move |i, xs| {
            shared.lock().unwrap_or_else(|e| e.into_inner()).push((i, xs.to_vec()));
        }));
    }
    let p0 = Instant::now();
    let req = Request {
        prompt: prompt.clone(),
        negative_prompt: negative.clone(),
        width: w as i32,
        height: h as i32,
        frames: nf as i32,
        steps,
        guidance,
        seed,
        scheduler: scheduler.clone(),
        clip_skip: 0,
    };
    let frames = pipe.generate(&req, None)?;
    cmp.say(&format!(
        "pipeline       {:.2} s (text {:.2}, unet {:.2}, vae {:.2})",
        p0.elapsed().as_secs_f64(),
        pipe.text_ns as f64 / 1e9,
        pipe.unet_ns as f64 / 1e9,
        pipe.vae_ns as f64 / 1e9
    ));
    if frames.len() != nf {
        return Err(jllm_base::Error::invalid(format!("{} frames, expected {nf}", frames.len())));
    }
    let lat_want = bcfhw_to_bfhwc(&read_f32(&refdir.join("latents.f32"))?, 1, 4, nf, hw);
    let lat = pipe
        .last_latents
        .as_ref()
        .ok_or_else(|| jllm_base::Error::invalid("pipeline produced no latents"))?;
    cmp.report("latents", lat, &lat_want)?;
    let want_frames = read_f32(&refdir.join("frames.f32"))?;
    let got_pixels = pipe
        .last_pixels
        .as_ref()
        .ok_or_else(|| jllm_base::Error::invalid("pipeline produced no pixels"))?;
    cmp.report("frames", got_pixels, &want_frames)?;
    let db = psnr(got_pixels, &want_frames);
    let fl = w * h * 3;
    let mut worst = f64::INFINITY;
    if want_frames.len() == nf * fl && got_pixels.len() == nf * fl {
        for f in 0..nf {
            let a = &got_pixels[f * fl..(f + 1) * fl];
            let b = &want_frames[f * fl..(f + 1) * fl];
            worst = worst.min(psnr(a, b));
        }
    }
    cmp.say(&format!("frames PSNR vs diffusers: {db:.2} dB (worst frame {worst:.2} dB)"));
    if has(&refdir, "step_0.f32") {
        let steps = steps_got.lock().unwrap_or_else(|e| e.into_inner());
        for (i, xs) in steps.iter() {
            let want_step = bcfhw_to_bfhwc(&read_f32(&refdir.join(format!("step_{i}.f32")))?, 1, 4, nf, hw);
            cmp.report(&format!("step {i}"), xs, &want_step)?;
        }
    }
    cmp.say(&format!("total {:.1} s", t0.elapsed().as_secs_f64()));
    Ok(cmp.failures)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        usage();
    }
    match run(&args) {
        Ok(0) => {}
        Ok(_) => std::process::exit(1),
        Err(e) => {
            eprintln!("video_compare: {e}");
            std::process::exit(1);
        }
    }
}
