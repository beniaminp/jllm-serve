//! Port of `vision/VisionDump.java`: preprocesses and encodes an image and writes each chunk's embeddings as
//! little-endian f32 (`<out>.<i>.f32`, tiles first, the overview last, like mtmd's chunk order) for comparison with
//! the files llama.cpp's mtmd dump tool writes, plus the preprocessed pixels (`<out>.<i>.pix.f32`).
//!
//! ```text
//! vision_dump MMPROJ_GGUF IMAGE OUT_PREFIX [THREADS]
//! ```

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use jllm_base::{Error, Result};
use jllm_media::vision::clip_cpu::ClipCpu;
use jllm_media::vision::clip_metal::{self, ClipMetal};
use jllm_media::vision::clip_model::ClipModel;
use jllm_media::vision::image_decoder;
use jllm_media::vision::preprocess::{self, Limits, Pixels};
use jllm_media::vision::vision_encoder::VisionEncoder;

fn write_f32s(prefix: &str, suffix: &str, values: &[f32]) -> Result<()> {
    let path = format!("{prefix}.{suffix}.f32");
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut f = std::fs::File::create(&path)?;
    f.write_all(&bytes)?;
    Ok(())
}

fn usage() -> ! {
    eprintln!("usage: vision_dump MMPROJ_GGUF IMAGE OUT_PREFIX [THREADS]");
    std::process::exit(1);
}

fn run(args: &[String]) -> Result<()> {
    let mm = PathBuf::from(&args[0]);
    let img_path = PathBuf::from(&args[1]);
    let prefix = args[2].clone();
    let threads: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(0);
    let backend = std::env::var("JLLM_VISION_BACKEND").unwrap_or_else(|_| "cpu".to_string());
    let img = image_decoder::decode(&std::fs::read(&img_path)?)?;
    let m = Arc::new(ClipModel::open(&mm)?);
    let enc: Box<dyn VisionEncoder> = if backend == "metal" || backend == "auto" {
        let opts = clip_metal::open_options(None);
        let available = ClipMetal::available(&opts);
        let no_metal = std::env::var("JLLM_VISION_NO_METAL").is_ok_and(|v| v == "true");
        if available && !no_metal {
            match ClipMetal::new(m.clone(), &opts) {
                Ok(e) => Box::new(e),
                Err(e) if backend == "metal" => return Err(e),
                Err(e) => {
                    eprintln!("note: the vision encoder cannot use the GPU ({e}), using the CPU");
                    let t = if threads > 0 { threads } else { std::thread::available_parallelism().map_or(1, |n| n.get()) };
                    Box::new(ClipCpu::new(m.clone(), t)?)
                }
            }
        } else if backend == "metal" {
            return Err(Error::invalid("vision.backend=metal, but the Metal library is not available"));
        } else {
            let t = if threads > 0 { threads } else { std::thread::available_parallelism().map_or(1, |n| n.get()) };
            Box::new(ClipCpu::new(m.clone(), t)?)
        }
    } else {
        let t = if threads > 0 { threads } else { std::thread::available_parallelism().map_or(1, |n| n.get()) };
        Box::new(ClipCpu::new(m.clone(), t)?)
    };
    println!(
        "{} layers={} embd={} image {}x{} on {}",
        m.projector.id(),
        m.n_layer,
        m.n_embd,
        img.width,
        img.height,
        enc.name()
    );
    let t0 = Instant::now();
    let pp = preprocess::preprocess(&m.vision_params(), &img, Limits::NONE)?;
    println!(
        "preprocess {:.1} ms: {} tiles, grid {}x{}, overview {}",
        t0.elapsed().as_secs_f64() * 1000.0,
        pp.tiles.len(),
        pp.grid_x,
        pp.grid_y,
        pp.overview.is_some()
    );
    let mut all: Vec<Pixels> = pp.tiles.clone();
    if let Some(o) = pp.overview.clone() {
        all.push(o);
    }
    for (i, px) in all.iter().enumerate() {
        let t1 = Instant::now();
        let e = enc.encode(px)?;
        println!(
            "chunk {i}: {}x{} px -> {} tokens ({}x{}) in {:.0} ms",
            px.width,
            px.height,
            e.tokens,
            e.nx,
            e.ny,
            t1.elapsed().as_secs_f64() * 1000.0
        );
        let flat = if let Some(ds) = &e.deepstack {
            let d = e.embd.len().checked_div(e.tokens).unwrap_or(0);
            let k = ds.len() + 1;
            let mut flat = vec![0f32; e.tokens * d * k];
            for tk in 0..e.tokens {
                flat[tk * d * k..tk * d * k + d].copy_from_slice(&e.embd[tk * d..(tk + 1) * d]);
                for (j, lay) in ds.iter().enumerate() {
                    let dst = tk * d * k + (j + 1) * d;
                    flat[dst..dst + d].copy_from_slice(&lay[tk * d..(tk + 1) * d]);
                }
            }
            flat
        } else {
            e.embd
        };
        write_f32s(&prefix, &i.to_string(), &flat)?;
        write_f32s(&prefix, &format!("{i}.pix"), &px.hwc)?;
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 {
        usage();
    }
    if let Err(e) = run(&args) {
        eprintln!("vision_dump: {e}");
        std::process::exit(1);
    }
}
