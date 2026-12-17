//! Port of `diffusion/WanCompare.java`: compares the Wan 2.1 components with Hugging Face diffusers' outputs
//! (`scripts/diffusion/reference_wan.py`).
//!
//! ```text
//! wan_compare dit|vae|t5|tok|pipe MODEL_DIR REF_DIR [cpu|metal] [f16|f32]
//! ```
//!
//! `dit`: the transformer on a seeded latent and seeded text embeddings; `vae`: the causal 3-D decoder on a seeded
//! latent; `t5`/`tok`: the Unigram tokenizer's cases and the UMT5 encoder (`precision = q8` selects the int8 weights);
//! `pipe`: the whole pipeline from the same noise.
//!
//! `JLLM_COMPARE_TOL=stage=limit,...` sets limits on the largest difference relative to the largest reference value
//! (Java `-Dcompare.tol=...`); `JLLM_COMPARE_QUIET=true` prints no per-stage lines (`-Dcompare.quiet`).

mod common;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use common::{Comparator, has, ncfhw_to_fhwc, psnr, read_f32, read_i32, read_json};
use jllm_base::Result;
use jllm_media::diffusion::{Devices, UnigramTokenizer, Umt5Encoder, WanPipeline, WanTransformer, WanVae};

fn usage() -> ! {
    eprintln!("usage: wan_compare dit|vae|t5|tok|pipe MODEL_DIR REF_DIR [cpu|metal] [f16|f32]");
    std::process::exit(1);
}

/// `String.replaceAll("\\s+", " ").strip()` with Java's ASCII `\s` and `strip`.
fn java_clean(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut space = false;
    for c in s.chars() {
        if matches!(c, ' ' | '\t' | '\n' | '\u{0B}' | '\u{0C}' | '\r') {
            if !space {
                out.push(' ');
                space = true;
            }
        } else {
            out.push(c);
            space = false;
        }
    }
    out.trim_matches(|c: char| c == ' ' || matches!(c, '\t' | '\n' | '\u{0B}' | '\u{0C}' | '\r')).to_string()
}

fn dit(cmp: &mut Comparator, model: &Path, refdir: &Path, dev: &Devices) -> Result<()> {
    let meta = read_json(&refdir.join("ref.json"))?;
    let f = meta.num("frames", 3) as usize;
    let h = meta.num("height", 4) as usize;
    let w = meta.num("width", 6) as usize;
    let c = meta.num("channels", 4) as usize;
    let tl = meta.num("text_len", 7) as usize;
    let t = meta.dbl("t", 700.0) as f32;
    let t0 = Instant::now();
    let dit = WanTransformer::new(dev.main(), &model.join("transformer"))?;
    let x = ncfhw_to_fhwc(&read_f32(&refdir.join("x.f32"))?, c, f, h, w);
    let text = read_f32(&refdir.join("text.f32"))?;
    let enc = dit.encode_text(&text, tl)?;
    let u0 = Instant::now();
    let got = dit.forward(&x, f, h, w, t, &enc)?;
    cmp.say(&format!("dit eval       {:.2} s ({} tokens)", u0.elapsed().as_secs_f64(), f * (h / 2) * (w / 2)));
    let want = ncfhw_to_fhwc(&read_f32(&refdir.join("out.f32"))?, dit.out_channels, f, h, w);
    cmp.report("dit", &got, &want)?;
    cmp.say(&format!("total {:.1} s", t0.elapsed().as_secs_f64()));
    Ok(())
}

fn vae(cmp: &mut Comparator, model: &Path, refdir: &Path, dev: &Devices) -> Result<()> {
    let meta = read_json(&refdir.join("ref.json"))?;
    let f = meta.num("frames", 3) as usize;
    let h = meta.num("height", 4) as usize;
    let w = meta.num("width", 6) as usize;
    let z = meta.num("z_dim", 4) as usize;
    let shape = meta
        .list("out_shape")
        .ok_or_else(|| jllm_base::Error::invalid("ref.json: out_shape missing"))?;
    let of = shape[2].as_i64().unwrap_or(0) as usize;
    let oh = shape[3].as_i64().unwrap_or(0) as usize;
    let ow = shape[4].as_i64().unwrap_or(0) as usize;
    let t0 = Instant::now();
    let vae = WanVae::new(dev.main(), &model.join("vae"))?;
    let zin = ncfhw_to_fhwc(&read_f32(&refdir.join("z.f32"))?, z, f, h, w);
    let u0 = Instant::now();
    let got = vae.decode(&zin, f, h, w)?;
    cmp.say(&format!("vae decode     {:.2} s ({of} frames of {ow}x{oh})", u0.elapsed().as_secs_f64()));
    let want = ncfhw_to_fhwc(&read_f32(&refdir.join("video.f32"))?, 3, of, oh, ow);
    cmp.report("vae", &got, &want)?;
    cmp.say(&format!("PSNR vs diffusers: {:.2} dB", psnr(&got, &want)));
    cmp.say(&format!("total {:.1} s", t0.elapsed().as_secs_f64()));
    Ok(())
}

fn t5(cmp: &mut Comparator, model: &Path, refdir: &Path, precision: &str) -> Result<usize> {
    let meta = read_json(&refdir.join("ref.json"))?;
    let tok = UnigramTokenizer::new(&model.join("tokenizer").join("tokenizer.json"))?;
    let mut bad = 0usize;
    if let Some(cases) = meta.list("cases") {
        for o in cases {
            let text = o.str("text", "");
            let want: Vec<i32> = o
                .list("ids")
                .map(|v| v.iter().map(|x| x.as_i64().unwrap_or(0) as i32).collect())
                .unwrap_or_default();
            let got = tok.encode(text);
            if got != want {
                println!("FAIL tokens differ for '{text}': {got:?} vs {want:?}");
                bad += 1;
            }
        }
    }
    if precision == "tok" {
        return Ok(bad);
    }
    let ids = read_i32(&refdir.join("ids.i32"))?;
    let want = read_f32(&refdir.join("emb.f32"))?;
    let u0 = Instant::now();
    let enc = Umt5Encoder::new(&model.join("text_encoder"), precision == "q8")?;
    let got = enc.encode(&ids)?;
    cmp.say(&format!(
        "umt5 encode    {:.2} s ({} tokens, {:.1} MB resident, {precision})",
        u0.elapsed().as_secs_f64(),
        ids.len(),
        enc.resident_bytes() as f64 / 1e6
    ));
    cmp.report("umt5", &got, &want)?;
    Ok(bad)
}

fn pipe(cmp: &mut Comparator, model: &Path, refdir: &Path, dev: &Devices) -> Result<()> {
    let meta = read_json(&refdir.join("ref.json"))?;
    let ls = meta
        .list("lat_shape")
        .ok_or_else(|| jllm_base::Error::invalid("ref.json: lat_shape missing"))?;
    let os = meta
        .list("out_shape")
        .ok_or_else(|| jllm_base::Error::invalid("ref.json: out_shape missing"))?;
    let c = ls[1].as_i64().unwrap_or(0) as usize;
    let lf = ls[2].as_i64().unwrap_or(0) as usize;
    let lh = ls[3].as_i64().unwrap_or(0) as usize;
    let lw = ls[4].as_i64().unwrap_or(0) as usize;
    let of = os[2].as_i64().unwrap_or(0) as usize;
    let oh = os[3].as_i64().unwrap_or(0) as usize;
    let ow = os[4].as_i64().unwrap_or(0) as usize;
    if has(refdir, "prompt_embeds.f32") {
        let tok = UnigramTokenizer::new(&model.join("tokenizer").join("tokenizer.json"))?;
        let enc = Umt5Encoder::new(&model.join("text_encoder"), false)?;
        for (text, file) in [
            (meta.str("prompt", "").to_string(), "prompt_embeds.f32"),
            (meta.str("negative", "").to_string(), "negative_embeds.f32"),
        ] {
            let ids = tok.encode(&java_clean(&text));
            let e = enc.encode(&ids)?;
            let want = read_f32(&refdir.join(file))?;
            let d = e.len() / ids.len().max(1);
            let mut padded = vec![0f32; want.len()];
            let n = e.len().min(padded.len());
            padded[..n].copy_from_slice(&e[..n]);
            let _ = d;
            cmp.report(&format!("text {file}"), &padded, &want)?;
        }
    }
    let mut p = WanPipeline::new(model, dev, false)?;
    type StepLog = Arc<Mutex<Vec<(usize, Vec<f32>)>>>;
    let steps_seen: StepLog = Arc::new(Mutex::new(Vec::new()));
    if has(refdir, "step_0.f32") {
        let store = steps_seen.clone();
        p.step_hook = Some(Box::new(move |i, xs| {
            store.lock().unwrap_or_else(|e| e.into_inner()).push((i, xs.to_vec()));
        }));
    }
    let req = jllm_media::diffusion::wan_pipeline::Request {
        prompt: meta.str("prompt", "").to_string(),
        negative_prompt: meta.str("negative", "").to_string(),
        width: ow as i32,
        height: oh as i32,
        frames: of as i32,
        steps: meta.num("steps", 3) as i32,
        guidance: meta.dbl("guidance", 5.0),
        seed: meta.num("seed", 7),
        scheduler: "unipc".to_string(),
    };
    let t0 = Instant::now();
    let frames = p.generate(&req, None)?;
    cmp.say(&format!(
        "pipeline       {:.2} s (text {:.2}, dit {:.2}, vae {:.2})",
        t0.elapsed().as_secs_f64(),
        p.text_ns as f64 / 1e9,
        p.dit_ns as f64 / 1e9,
        p.vae_ns as f64 / 1e9
    ));
    if frames.len() != of {
        return Err(jllm_base::Error::invalid(format!("{} frames, expected {of}", frames.len())));
    }
    if has(refdir, "step_0.f32") {
        let seen = steps_seen.lock().unwrap_or_else(|e| e.into_inner());
        for (i, xs) in seen.iter() {
            let want = ncfhw_to_fhwc(&read_f32(&refdir.join(format!("step_{i}.f32")))?, c, lf, lh, lw);
            cmp.report(&format!("step {i}"), xs, &want)?;
        }
    }
    let want_lat = ncfhw_to_fhwc(&read_f32(&refdir.join("latents.f32"))?, c, lf, lh, lw);
    let lat = p
        .last_latents
        .as_ref()
        .ok_or_else(|| jllm_base::Error::invalid("pipeline produced no latents"))?;
    cmp.report("latents", lat, &want_lat)?;
    let want = ncfhw_to_fhwc(&read_f32(&refdir.join("video.f32"))?, 3, of, oh, ow);
    let got = p
        .last_pixels
        .as_ref()
        .ok_or_else(|| jllm_base::Error::invalid("pipeline produced no pixels"))?;
    cmp.report("video", got, &want)?;
    cmp.say(&format!("video PSNR vs diffusers: {:.2} dB", psnr(got, &want)));
    Ok(())
}

fn run(args: &[String]) -> Result<usize> {
    let stage = args[0].as_str();
    let model = PathBuf::from(&args[1]);
    let refdir = PathBuf::from(&args[2]);
    let backend = args.get(3).map(String::as_str).unwrap_or("cpu");
    let precision = args.get(4).map(String::as_str).unwrap_or("f32");
    let mut cmp = Comparator::from_env()?;
    let failures = match stage {
        "dit" => {
            let dev = Devices::open(backend, precision, false)?;
            dit(&mut cmp, &model, &refdir, &dev)?;
            cmp.failures
        }
        "vae" => {
            let dev = Devices::open(backend, precision, false)?;
            vae(&mut cmp, &model, &refdir, &dev)?;
            cmp.failures
        }
        "t5" | "tok" => {
            let p = if stage == "tok" { "tok" } else { precision };
            t5(&mut cmp, &model, &refdir, p)? + cmp.failures
        }
        "pipe" => {
            let dev = Devices::open(backend, precision, false)?;
            pipe(&mut cmp, &model, &refdir, &dev)?;
            cmp.failures
        }
        other => {
            return Err(jllm_base::Error::invalid(format!("unknown stage {other} (dit|vae|t5|tok|pipe)")));
        }
    };
    Ok(failures)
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
            eprintln!("wan_compare: {e}");
            std::process::exit(1);
        }
    }
}
