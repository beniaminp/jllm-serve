//! Port of `diffusion/VideoBench.java`: times video generation.
//!
//! `video_bench BASE_DIR ADAPTER_DIR backend precision steps width height frames reps [guidance [scheduler [outFile]]]`
//!
//! The first clip includes shader compilation and warm-up and is reported apart. Run it under the machine's heavy
//! lock. `JLLM_DIFFUSION_PROFILE=true` prints the GPU time of every kernel (each dispatch waited for: slower
//! overall). With `outFile` the last clip is written (format from the extension: webp, gif, mp4).
//! `JLLM_BENCH_PROGRESS=true` (Java `-Dbench.progress`) prints a step counter to stderr.

use jllm_media::diffusion::imaging::{self, Image};
use jllm_media::diffusion::video_encoder::{self, Format};
use jllm_media::diffusion::video_pipeline::{Listener, Request, VideoPipeline};
use jllm_media::diffusion::Devices;
use std::path::Path;
use std::time::Instant;

fn usage() -> ! {
    eprintln!("usage: video_bench BASE_DIR ADAPTER_DIR [backend] [precision] [steps] [width] [height] [frames] [reps] [guidance] [scheduler] [outFile]");
    std::process::exit(1);
}

struct Progress {
    on: bool,
}

impl Listener for Progress {
    fn progress(&mut self, step: usize, steps: usize, _preview: Option<&Image>) {
        if self.on {
            eprint!("\rstep {step}/{steps} ");
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let base = Path::new(&args[0]);
    let adapter = Path::new(&args[1]);
    let backend = args.get(2).map(String::as_str).unwrap_or("metal");
    let precision = args.get(3).map(String::as_str).unwrap_or("f16");
    let steps: i32 = args.get(4).map(|s| s.parse().map_err(|_| format!("steps: {s}"))).transpose()?.unwrap_or(10);
    let w: i32 = args.get(5).map(|s| s.parse().map_err(|_| format!("width: {s}"))).transpose()?.unwrap_or(512);
    let h: i32 = args.get(6).map(|s| s.parse().map_err(|_| format!("height: {s}"))).transpose()?.unwrap_or(512);
    let frames: i32 = args.get(7).map(|s| s.parse().map_err(|_| format!("frames: {s}"))).transpose()?.unwrap_or(16);
    let reps: usize = args.get(8).map(|s| s.parse().map_err(|_| format!("reps: {s}"))).transpose()?.unwrap_or(1);
    let guidance: f64 = args.get(9).map(|s| s.parse().map_err(|_| format!("guidance: {s}"))).transpose()?.unwrap_or(7.5);
    let scheduler = args.get(10).map(String::as_str).unwrap_or("ddim").to_string();
    let out = args.get(11).map(String::as_str);
    let progress = std::env::var("JLLM_BENCH_PROGRESS").is_ok_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"));
    let t0 = Instant::now();
    let dev = Devices::open(backend, precision, false).map_err(|e| e.to_string())?;
    let mut pipe = VideoPipeline::new(base, adapter, dev).map_err(|e| e.to_string())?;
    println!(
        "loaded {} + {} in {:.1} s ({})",
        base.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(),
        adapter.file_name().map(|n| n.to_string_lossy()).unwrap_or_default(),
        t0.elapsed().as_secs_f64(),
        pipe.description()
    );
    let mut clip: Option<Vec<Image>> = None;
    for i in 0..reps {
        let r = Request {
            prompt: "a red balloon floating over a green hill, white clouds moving, photo".to_string(),
            negative_prompt: "blurry, low quality".to_string(),
            width: w,
            height: h,
            frames,
            steps,
            guidance,
            seed: 42 + i as i64,
            scheduler: scheduler.clone(),
            clip_skip: 0,
        };
        pipe.base().devices().reset_profile();
        if pipe.base().devices().profile_enabled() {
            println!("(profiling: each dispatch is waited for)");
        }
        let mut listener = Progress { on: progress };
        let got = pipe.generate(&r, Some(&mut listener)).map_err(|e| e.to_string())?;
        clip = Some(got);
        let total = pipe.total_ns as f64 / 1e9;
        let text = pipe.text_ns as f64 / 1e9;
        let unet = pipe.unet_ns as f64 / 1e9;
        let vae = pipe.vae_ns as f64 / 1e9;
        println!(
            "{} {}x{}, {} frames, {} step(s), guidance {:.1}: {:.2} s total = text {:.2} + unet {:.2} ({:.2} s/step) + vae {:.2} ({:.2} s/frame) + other {:.2}",
            if i == 0 { "first " } else { "warm  " },
            w,
            h,
            frames,
            steps,
            guidance,
            total,
            text,
            unet,
            unet / f64::from(steps),
            vae,
            vae / f64::from(frames),
            (pipe.total_ns as i128 - pipe.text_ns as i128 - pipe.unet_ns as i128 - pipe.vae_ns as i128) as f64 / 1e9
        );
        let prof = pipe.base().devices().profile_report();
        if !prof.is_empty() {
            print!("{prof}");
        }
    }
    println!(
        "heap used 0 MB (Rust), GPU buffers {:.0} MB (peak {:.0} MB)",
        pipe.base().devices().live_bytes() as f64 / 1e6,
        pipe.base().devices().peak_bytes() as f64 / 1e6
    );
    if let Some(out) = out
        && let Some(clip) = clip
    {
        let ext = out.rsplit_once('.').map(|(_, e)| e).unwrap_or("");
        let format = Format::parse(Some(ext), true).map_err(|e| e.to_string())?;
        let ffmpeg = video_encoder::resolve_ffmpeg(Some("auto"));
        let bytes = video_encoder::encode(&clip, 8.0, format, ffmpeg.as_deref()).map_err(|e| e.to_string())?;
        std::fs::write(out, bytes).map_err(|e| format!("{out}: {e}"))?;
        let step = (clip.len() / 4).max(1);
        for i in (0..clip.len()).step_by(step) {
            std::fs::write(format!("{out}.f{i}.png"), imaging::png(&clip[i])).map_err(|e| e.to_string())?;
        }
        println!("wrote {out}");
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        usage();
    }
    if let Err(e) = run(&args) {
        eprintln!("video_bench: {e}");
        std::process::exit(1);
    }
}
