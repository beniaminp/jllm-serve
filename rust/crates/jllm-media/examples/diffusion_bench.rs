//! Port of `diffusion/DiffusionBench.java`: times image generation.
//!
//! `diffusion_bench MODEL_DIR [backend] [precision] [steps] [width] [height] [reps] [guidance]`
//!
//! The first generation includes shader compilation and warm-up and is reported apart. Run it under the machine's
//! heavy lock. `JLLM_DIFFUSION_PROFILE=true` (Java `-Djllm.diffusion.profile=true`) prints the GPU time of every
//! kernel (each dispatch waited for: slower overall).

use jllm_media::diffusion::image_pipeline::Request;
use jllm_media::diffusion::{Devices, ImagePipeline};
use std::path::Path;
use std::time::Instant;

fn usage() -> ! {
    eprintln!("usage: diffusion_bench MODEL_DIR [backend] [precision] [steps] [width] [height] [reps] [guidance]");
    std::process::exit(1);
}

fn run(args: &[String]) -> Result<(), String> {
    let model = Path::new(&args[0]);
    let backend = args.get(1).map(String::as_str).unwrap_or("metal");
    let precision = args.get(2).map(String::as_str).unwrap_or("f16");
    let steps: i32 = args.get(3).map(|s| s.parse().map_err(|_| format!("steps: {s}"))).transpose()?.unwrap_or(4);
    let w: usize = args.get(4).map(|s| s.parse().map_err(|_| format!("width: {s}"))).transpose()?.unwrap_or(512);
    let h: usize = args.get(5).map(|s| s.parse().map_err(|_| format!("height: {s}"))).transpose()?.unwrap_or(512);
    let reps: usize = args.get(6).map(|s| s.parse().map_err(|_| format!("reps: {s}"))).transpose()?.unwrap_or(2);
    let guidance: f64 = args.get(7).map(|s| s.parse().map_err(|_| format!("guidance: {s}"))).transpose()?.unwrap_or(0.0);
    let t0 = Instant::now();
    let xl = model.join("text_encoder_2").is_dir();
    let dev = Devices::open(backend, precision, xl).map_err(|e| e.to_string())?;
    let mut pipe = ImagePipeline::new(model, dev, None).map_err(|e| e.to_string())?;
    println!(
        "loaded {} in {:.1} s ({})",
        model.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(),
        t0.elapsed().as_secs_f64(),
        pipe.description()
    );
    for i in 0..reps {
        let r = Request {
            prompt: "a photo of an astronaut riding a horse on the moon".to_string(),
            negative_prompt: String::new(),
            width: w,
            height: h,
            steps,
            guidance,
            seed: 42 + i as i64,
            scheduler: "euler".to_string(),
            clip_skip: 0,
            init: None,
            mask: None,
            mask_width: 0,
            mask_height: 0,
            strength: 1.0,
        };
        pipe.devices().reset_profile();
        if pipe.devices().profile_enabled() {
            println!("(profiling: each dispatch is waited for)");
        }
        pipe.generate(&r, 1, None).map_err(|e| e.to_string())?;
        let total = pipe.total_ns as f64 / 1e9;
        let text = pipe.text_ns as f64 / 1e9;
        let unet = pipe.unet_ns as f64 / 1e9;
        let vae = pipe.vae_ns as f64 / 1e9;
        println!(
            "{} {}x{}, {} step(s), guidance {:.1}: {:.2} s total = text {:.2} + unet {:.2} ({:.2} s/eval) + vae {:.2} + other {:.2}",
            if i == 0 { "first " } else { "warm  " },
            w,
            h,
            steps,
            guidance,
            total,
            text,
            unet,
            unet / f64::from(steps),
            vae,
            (pipe.total_ns as i128 - pipe.text_ns as i128 - pipe.unet_ns as i128 - pipe.vae_ns as i128) as f64 / 1e9
        );
        let prof = pipe.devices().profile_report();
        if !prof.is_empty() {
            print!("{prof}");
        }
    }
    println!(
        "heap used 0 MB (Rust), GPU buffers {:.0} MB (peak {:.0} MB)",
        pipe.devices().live_bytes() as f64 / 1e6,
        pipe.devices().peak_bytes() as f64 / 1e6
    );
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    if let Err(e) = run(&args) {
        eprintln!("diffusion_bench: {e}");
        std::process::exit(1);
    }
}
