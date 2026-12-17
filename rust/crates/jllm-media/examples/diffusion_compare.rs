//! Port of `diffusion/DiffusionCompare.java`: compares the diffusion stack with the outputs of Hugging Face
//! diffusers stage by stage (`scripts/diffusion/reference.py` writes them): token ids, text embeddings, one UNet
//! evaluation, the VAE decoder and encoder on fixed inputs, and the whole pipeline (text-to-image, image-to-image,
//! inpainting) from the same noise. A stage whose reference file is absent is skipped.
//!
//! ```text
//! diffusion_compare MODEL_DIR REF_DIR [cpu|metal] [f16|f32]
//! ```
//!
//! `JLLM_COMPARE_TOL=stage=limit,...` sets limits on the largest difference relative to the largest reference value
//! (Java `-Dcompare.tol=...`); `JLLM_COMPARE_QUIET=true` prints no per-stage lines (`-Dcompare.quiet`).

mod common;

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use common::{Comparator, has, nchw_to_nhwc, psnr, read_f32, read_i32, read_json};
use jllm_base::Result;
use jllm_media::diffusion::image_pipeline::Request;
use jllm_media::diffusion::{ClipText, ClipTokenizer, Cond, Devices, ImagePipeline, Rng, Tensor, UNet, Vae, imaging};

fn usage() -> ! {
    eprintln!("usage: diffusion_compare MODEL_DIR REF_DIR [cpu|metal] [f16|f32]");
    std::process::exit(1);
}

fn run(args: &[String]) -> Result<usize> {
    let model = PathBuf::from(&args[0]);
    let refdir = PathBuf::from(&args[1]);
    let backend = args.get(2).map(String::as_str).unwrap_or("cpu");
    let precision = args.get(3).map(String::as_str).unwrap_or("f32");
    let mut cmp = Comparator::from_env()?;
    let meta = read_json(&refdir.join("ref.json"))?;
    let xl = meta.bool("xl", false);
    let cfg = meta.bool("cfg", true);
    let w = meta.num("width", 64) as usize;
    let h = meta.num("height", 64) as usize;
    let lh = h / 8;
    let lw = w / 8;
    let steps = meta.num("steps", 3) as i32;
    let guidance = meta.dbl("guidance", 5.0);
    let seed = meta.num("seed", 7);
    let prompt = meta.str("prompt", "").to_string();
    let negative = meta.str("negative", "").to_string();
    let scheduler = meta.str("scheduler", "euler").to_string();
    let t0 = Instant::now();

    let dev = Devices::open(backend, precision, xl)?;
    let ops = dev.main();

    // ---- tokens
    if has(&refdir, "ids.i32") {
        let tok = ClipTokenizer::new(&model.join("tokenizer"))?;
        let ids = read_i32(&refdir.join("ids.i32"))?;
        let mine = if cfg {
            let mut m = tok.encode(&negative, tok.max_length);
            m.extend(tok.encode(&prompt, tok.max_length));
            m
        } else {
            tok.encode(&prompt, tok.max_length)
        };
        if ids == mine {
            cmp.say("tokens         identical");
        } else {
            cmp.say("tokens         DIFFERENT");
            println!("FAIL tokens differ");
            cmp.failures += 1;
        }
        if let Some(cases) = meta.list("tok_cases") {
            for o in cases {
                let text = o.str("text", "");
                let want: Vec<i32> = o
                    .list("ids")
                    .map(|v| v.iter().map(|x| x.as_i64().unwrap_or(0) as i32).collect())
                    .unwrap_or_default();
                let got = tok.encode(text, tok.max_length);
                if got != want {
                    let shown: String = text.chars().take(20).collect();
                    println!("FAIL tokens differ for case {shown}");
                    cmp.failures += 1;
                }
            }
        }
    }

    // ---- text embeddings
    let mut enc: Option<Tensor> = None;
    if has(&refdir, "text.f32") {
        let mut want_text = read_f32(&refdir.join("text.f32"))?;
        let tok = ClipTokenizer::new(&model.join("tokenizer"))?;
        let rows = if cfg {
            vec![
                tok.encode(&negative, tok.max_length),
                tok.encode(&prompt, tok.max_length),
            ]
        } else {
            vec![tok.encode(&prompt, tok.max_length)]
        };
        if !xl {
            let c1 = ClipText::new(ops, &model.join("text_encoder"))?;
            enc = Some(c1.encode(&rows, 0, true, false)?.hidden);
        } else {
            let tok2 = ClipTokenizer::new(&model.join("tokenizer_2"))?;
            let rows2 = if cfg {
                vec![
                    tok2.encode(&negative, tok2.max_length),
                    tok2.encode(&prompt, tok2.max_length),
                ]
            } else {
                vec![tok2.encode(&prompt, tok2.max_length)]
            };
            let c1 = ClipText::new(ops, &model.join("text_encoder"))?;
            let c2 = ClipText::new(ops, &model.join("text_encoder_2"))?;
            let a = c1.encode(&rows, 1, false, false)?;
            let b = c2.encode(&rows2, 1, false, true)?;
            enc = Some(ops.concat(&a.hidden, &b.hidden)?);
            let want_pooled = read_f32(&refdir.join("pooled.f32"))?;
            let gp = b.pooled.as_ref().ok_or_else(|| jllm_base::Error::invalid("SDXL text encoder has no pooled vector"))?;
            let half = want_pooled.len() / if cfg { 2 } else { 1 };
            let (got_p, want_p) = if cfg {
                (&gp[gp.len() / 2..], &want_pooled[half..])
            } else {
                (&gp[..], &want_pooled[..])
            };
            cmp.report("pooled", got_p, want_p)?;
        }
        let mut got_text = ops.download(enc.as_ref().unwrap());
        if xl && cfg && negative.trim().is_empty() {
            let per = got_text.len() / 2;
            got_text = got_text[per..].to_vec();
            want_text = want_text[per..].to_vec();
        }
        cmp.report("text", &got_text, &want_text)?;
    }

    // ---- initial noise
    if has(&refdir, "noise.f32") {
        let noise = Rng::new(seed).normal(4 * lh * lw);
        cmp.report("noise", &noise, &read_f32(&refdir.join("noise.f32"))?)?;
    }

    // ---- one UNet evaluation at the first timestep
    if has(&refdir, "unet_out.f32")
        && let Some(enc_ref) = enc.as_ref()
    {
        let mut unet = UNet::new(ops, &model.join("unet"))?;
            let b = if cfg { 2 } else { 1 };
            let mut uin = nchw_to_nhwc(&read_f32(&refdir.join("unet_in.f32"))?, b, 4, lh, lw);
            let want_out = nchw_to_nhwc(&read_f32(&refdir.join("unet_out.f32"))?, b, 4, lh, lw);
            let mut in_ch = 4usize;
            if has(&refdir, "unet_extra.f32") {
                let extra = nchw_to_nhwc(&read_f32(&refdir.join("unet_extra.f32"))?, 1, 5, lh, lw);
                let mut full = vec![0f32; b * lh * lw * 9];
                for n in 0..b {
                    for px in 0..lh * lw {
                        let s = (n * lh * lw + px) * 4;
                        let d = (n * lh * lw + px) * 9;
                        full[d..d + 4].copy_from_slice(&uin[s..s + 4]);
                        full[d + 4..d + 9].copy_from_slice(&extra[px * 5..px * 5 + 5]);
                    }
                }
                uin = full;
                in_ch = 9;
            }
            let x = ops.upload(uin, &[b, lh, lw, in_ch])?;
            let pooled = if xl { Some(read_f32(&refdir.join("pooled.f32"))?) } else { None };
            let time_ids = if xl {
                let mut v = vec![0f32; b * 6];
                for i in 0..b {
                    v[i * 6..i * 6 + 6].copy_from_slice(&[h as f32, w as f32, 0.0, 0.0, h as f32, w as f32]);
                }
                Some(v)
            } else {
                None
            };
            let alt;
            let enc_full = if xl && cfg && negative.trim().is_empty() {
                let e = read_f32(&refdir.join("text.f32"))?;
                let dim = e.len() / 154;
                alt = ops.upload(e, &[2, 77, dim])?;
                &alt
            } else {
                enc_ref
            };
            let u0 = Instant::now();
            let out = unet.forward(
                &x,
                meta.dbl("t0", 0.0) as f32,
                &Cond {
                    encoder: enc_full,
                    pooled: pooled.as_deref(),
                    time_ids: time_ids.as_deref(),
                },
                1,
            )?;
            let got = ops.download(&out);
            cmp.say(&format!("unet eval      {:.2} s", u0.elapsed().as_secs_f64()));
            cmp.report("unet", &got, &want_out)?;
    }

    // ---- VAE on fixed inputs
    if has(&refdir, "vae_dec.f32") {
        let vae = Vae::new(ops, &model.join("vae"))?;
        let mut z = nchw_to_nhwc(&read_f32(&refdir.join("vae_z.f32"))?, 1, 4, lh, lw);
        for v in &mut z {
            *v /= vae.scaling_factor;
        }
        let v0 = Instant::now();
        let dec = vae.decode(&z, 1, lh, lw)?;
        cmp.say(&format!("vae decode     {:.2} s", v0.elapsed().as_secs_f64()));
        cmp.report("vae_decode", &dec, &read_f32(&refdir.join("vae_dec.f32"))?)?;
        let img = read_f32(&refdir.join("vae_img.f32"))?;
        let p = vae.encode(&img, 1, h, w)?;
        cmp.report(
            "vae_mean",
            &p.mean,
            &nchw_to_nhwc(&read_f32(&refdir.join("vae_mean.f32"))?, 1, 4, lh, lw),
        )?;
        cmp.report(
            "vae_std",
            &p.std,
            &nchw_to_nhwc(&read_f32(&refdir.join("vae_std.f32"))?, 1, 4, lh, lw),
        )?;
    }

    // ---- the full pipeline
    if has(&refdir, "latents.f32") {
        let mode = meta.str("mode", "txt2img").to_string();
        let strength = if mode == "txt2img" { 1.0 } else { meta.dbl("strength", 0.6) };
        let init = if mode != "txt2img" {
            Some(imaging::decode(&fs::read(refdir.join("init.png"))?)?)
        } else {
            None
        };
        let (mask, mw, mh) = if mode == "inpaint" {
            let (m, w, h) = imaging::decode_mask(&fs::read(refdir.join("mask.png"))?)?;
            (Some(m), w, h)
        } else {
            (None, 0, 0)
        };
        let mut pipe = ImagePipeline::new(&model, dev.clone(), None)?;
        type Pair = (Vec<f32>, Vec<f32>);
        type StepLog = Arc<Mutex<Vec<(usize, Vec<f32>)>>>;
        let inp: Arc<Mutex<Vec<Pair>>> = Arc::new(Mutex::new(Vec::new()));
        let steps_seen: StepLog = Arc::new(Mutex::new(Vec::new()));
        if has(&refdir, "inp_mask.f32") {
            let store = inp.clone();
            pipe.inpaint_hook = Some(Box::new(move |m, ml| {
                store.lock().unwrap_or_else(|e| e.into_inner()).push((m.to_vec(), ml.to_vec()));
            }));
        }
        if has(&refdir, "step_0.f32") {
            let store = steps_seen.clone();
            pipe.step_hook = Some(Box::new(move |i, xs| {
                store.lock().unwrap_or_else(|e| e.into_inner()).push((i, xs.to_vec()));
            }));
        }
        let req = Request {
            prompt: prompt.clone(),
            negative_prompt: negative.clone(),
            width: w,
            height: h,
            steps,
            guidance,
            seed,
            scheduler: scheduler.clone(),
            clip_skip: 0,
            init,
            mask,
            mask_width: mw,
            mask_height: mh,
            strength,
        };
        let p0 = Instant::now();
        let _ = pipe.generate(&req, 1, None)?;
        cmp.say(&format!("pipeline {mode:<9} {:.2} s", p0.elapsed().as_secs_f64()));
        if has(&refdir, "inp_mask.f32") {
            let calls = inp.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((m, ml)) = calls.first() {
                let want_mask = read_f32(&refdir.join("inp_mask.f32"))?;
                let raw_ml = read_f32(&refdir.join("inp_masked_latents.f32"))?;
                let want_ml = nchw_to_nhwc(&raw_ml[..4 * lh * lw], 1, 4, lh, lw);
                cmp.report("inp_mask", m, &want_mask[..lh * lw])?;
                cmp.report("inp_masked", ml, &want_ml)?;
            }
        }
        if has(&refdir, "step_0.f32") {
            let seen = steps_seen.lock().unwrap_or_else(|e| e.into_inner());
            for (i, xs) in seen.iter() {
                let want = nchw_to_nhwc(&read_f32(&refdir.join(format!("step_{i}.f32")))?, 1, 4, lh, lw);
                cmp.report(&format!("step {i}"), xs, &want)?;
            }
        }
        let lat = pipe
            .last_latents
            .clone()
            .ok_or_else(|| jllm_base::Error::invalid("pipeline produced no latents"))?;
        let want_lat = nchw_to_nhwc(&read_f32(&refdir.join("latents.f32"))?, 1, 4, lh, lw);
        cmp.report("latents", &lat, &want_lat)?;
        let pixels = pipe
            .last_pixels
            .clone()
            .ok_or_else(|| jllm_base::Error::invalid("pipeline produced no pixels"))?;
        let want_img = read_f32(&refdir.join("image.f32"))?;
        cmp.report("image", &pixels, &want_img)?;
        let db = psnr(&pixels, &want_img);
        cmp.say(&format!("image PSNR vs diffusers: {db:.2} dB"));
    }
    cmp.say(&format!("total {:.1} s, {} failure(s)", t0.elapsed().as_secs_f64(), cmp.failures));
    Ok(cmp.failures)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        usage();
    }
    match run(&args) {
        Ok(0) => {}
        Ok(_) => std::process::exit(1),
        Err(e) => {
            eprintln!("diffusion_compare: {e}");
            std::process::exit(1);
        }
    }
}
