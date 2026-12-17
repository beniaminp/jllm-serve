//! Port of `diffusion/WanBench.java`: times the Wan 2.1 transformer and VAE decoder on random inputs.
//!
//! `wan_bench MODEL_DIR backend precision latent-frames height width [reps [text-tokens]]`
//! `wan_bench MODEL_DIR t5 cache(true|false) [tokens]`
//!
//! The transformer sees `latentFrames · height/2 · width/2` tokens; the decoder turns the latent into
//! `1 + 4 (frames − 1)` frames of `8 height × 8 width` pixels. The first call includes shader compilation.
//! `t5` times the int8 UMT5 text encoder instead: two encoders one after the other, each read (quantized from the
//! float32 files, or mapped from `jllm-q8.bin` with the cache on) and run on `tokens` ids (default 64). With the
//! cache on, the first writes the int8 copy into the model's `text_encoder` folder and the second maps it.

use jllm_media::diffusion::{Devices, Rng, Umt5Encoder, WanTransformer, WanVae};
use std::path::Path;
use std::time::Instant;

fn usage() -> ! {
    eprintln!("usage: wan_bench MODEL_DIR backend precision latent-frames height width [reps [text-tokens]]");
    eprintln!("       wan_bench MODEL_DIR t5 cache(true|false) [tokens]");
    std::process::exit(1);
}

fn t5(model: &Path, cache: bool, tokens: usize) -> Result<(), String> {
    let ids: Vec<i32> = (0..tokens).map(|i| 2 + (i * 37) % 100).map(|v| v as i32).collect();
    for round in ["first", "warm "] {
        let t0 = Instant::now();
        let enc = Umt5Encoder::with_cache(&model.join("text_encoder"), true, cache).map_err(|e| e.to_string())?;
        let load = t0.elapsed().as_secs_f64();
        let t1 = Instant::now();
        enc.encode(&ids).map_err(|e| e.to_string())?;
        println!(
            "{} umt5 cache {}: read {:.1} s, encode {:.2} s ({} tokens, {:.1} GB of int8 weights{})",
            round,
            cache,
            load,
            t1.elapsed().as_secs_f64(),
            tokens,
            enc.resident_bytes() as f64 / 1e9,
            if enc.from_cache() { ", mapped from the copy" } else { "" }
        );
    }
    Ok(())
}

fn run(args: &[String]) -> Result<(), String> {
    if args.len() > 1 && args[1] == "t5" {
        let cache = args.get(2).is_some_and(|s| s.eq_ignore_ascii_case("true"));
        let tokens: usize = args.get(3).map(|s| s.parse().map_err(|_| format!("tokens: {s}"))).transpose()?.unwrap_or(64);
        return t5(Path::new(&args[0]), cache, tokens);
    }
    let model = Path::new(&args[0]);
    let backend = args.get(1).map(String::as_str).unwrap_or("metal");
    let precision = args.get(2).map(String::as_str).unwrap_or("f32");
    let f: usize = args.get(3).map(|s| s.parse().map_err(|_| format!("latent-frames: {s}"))).transpose()?.unwrap_or(5);
    let h: usize = args.get(4).map(|s| s.parse().map_err(|_| format!("height: {s}"))).transpose()?.unwrap_or(24);
    let w: usize = args.get(5).map(|s| s.parse().map_err(|_| format!("width: {s}"))).transpose()?.unwrap_or(40);
    let reps: usize = args.get(6).map(|s| s.parse().map_err(|_| format!("reps: {s}"))).transpose()?.unwrap_or(2);
    let tl: usize = args.get(7).map(|s| s.parse().map_err(|_| format!("text-tokens: {s}"))).transpose()?.unwrap_or(64);
    let dev = Devices::open(backend, precision, false).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let dit = WanTransformer::new(dev.main(), &model.join("transformer")).map_err(|e| e.to_string())?;
    let vae = WanVae::new(dev.vae(), &model.join("vae")).map_err(|e| e.to_string())?;
    println!(
        "loaded in {:.1} s ({}, {:.1} GB of weights on disk)",
        t0.elapsed().as_secs_f64(),
        dev.description(),
        (dit.weight_bytes() + vae.weight_bytes()) as f64 / 1e9
    );
    let mut rng = Rng::new(1);
    let x = rng.normal(f * h * w * dit.in_channels);
    let text = dit.encode_text(&rng.normal(tl * dit.text_dim), tl).map_err(|e| e.to_string())?;
    for i in 0..reps {
        let u0 = Instant::now();
        dit.forward(&x, f, h, w, 700.0, &text).map_err(|e| e.to_string())?;
        println!(
            "{} transformer {} x {} x {} latent = {} tokens: {:.2} s per evaluation",
            if i == 0 { "first " } else { "warm  " },
            f,
            h,
            w,
            f * (h / 2) * (w / 2),
            u0.elapsed().as_secs_f64()
        );
    }
    let z = rng.normal(f * h * w * vae.z_dim);
    for i in 0..reps {
        let v0 = Instant::now();
        vae.decode(&z, f, h, w).map_err(|e| e.to_string())?;
        println!(
            "{} vae decode {} frames of {}x{}: {:.2} s",
            if i == 0 { "first " } else { "warm  " },
            1 + 4 * (f - 1),
            8 * w,
            8 * h,
            v0.elapsed().as_secs_f64()
        );
    }
    println!(
        "heap used 0 MB (Rust), GPU buffers {:.0} MB (peak {:.0} MB)",
        dev.live_bytes() as f64 / 1e6,
        dev.peak_bytes() as f64 / 1e6
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    if let Err(e) = run(&args) {
        eprintln!("wan_bench: {e}");
        std::process::exit(1);
    }
}
