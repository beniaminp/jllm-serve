//! V4: `ClipMetal` (`vision/ClipMetal.java`) on the tiny Qwen2.5-VL and Qwen3-VL fixtures, checked against the CPU
//! encoder with Java `VisionTest`'s tolerance (`< 0.02 * max(scale, 1)`): on the Metal emulator when its library is
//! present, and on the real macOS GPU when one is available; both skip with a message otherwise.

mod common;

use common::*;
use jllm_media::vision::clip_cpu::ClipCpu;
use jllm_media::vision::clip_metal::{self, ClipMetal};
use jllm_media::vision::clip_model::ClipModel;
use jllm_media::vision::preprocess::{self, Limits};
use jllm_media::vision::vision_context::{Options, VisionContext};
use jllm_media::vision::vision_encoder::{Encoded as ImageEncoded, VisionEncoder};
use jllm_metal::{OpenOptions, emu_lock, find_emulator_library};
use jllm_model::gguf::GgufModel;
use jllm_tokenizer::Tokenizer;
use std::path::PathBuf;
use std::sync::Arc;

fn tiny_dir() -> PathBuf {
    dir("vision").join("tiny")
}

fn image(name: &str) -> jllm_media::vision::rgb::Rgb {
    let b = std::fs::read(tiny_dir().join(name)).unwrap();
    jllm_media::vision::rgb::Rgb::new(20, 12, b).unwrap()
}

fn cpu_and_pixels(proj: &str, image_name: &str) -> (Arc<ClipModel>, ImageEncoded, jllm_media::vision::preprocess::Pixels) {
    let m = Arc::new(ClipModel::open(&tiny_dir().join(proj)).unwrap());
    let img = image(image_name);
    let pp = preprocess::preprocess(&m.vision_params(), &img, Limits::NONE).unwrap();
    let px = pp.tiles.first().unwrap().clone();
    let cpu = ClipCpu::new(m.clone(), 2).unwrap().encode(&px).unwrap();
    (m, cpu, px)
}

fn max_abs(a: &[f32]) -> f64 {
    a.iter().fold(0.0f64, |m, v| m.max(f64::from(*v).abs()))
}

fn check_qwen25vl(enc: &ClipMetal) {
    let (m, cpu, px) = cpu_and_pixels("mmproj-tiny-vl.gguf", "tiny-vl-image.rgb");
    assert_eq!(m.projector, jllm_media::vision::preprocess::Projector::Qwen25vl);
    let gpu = enc.encode(&px).unwrap();
    assert_eq!((gpu.tokens, gpu.nx, gpu.ny), (cpu.tokens, cpu.nx, cpu.ny));
    assert_eq!(gpu.embd.len(), gpu.tokens * 128);
    assert!(gpu.deepstack.is_none());
    let d = max_abs_diff(&gpu.embd, &cpu.embd);
    let scale = max_abs(&cpu.embd);
    eprintln!("ClipMetal {} tiny-vl max abs diff vs CPU: {d:.3e} (scale {scale:.3e})", enc.name());
    assert!((d as f32) < 0.02f32 * scale as f32, "Metal encoder agrees with the CPU one: max diff {d} of {scale}");
    // a second image through the same context (scratch and weights reused)
    let again = enc.encode(&px).unwrap();
    assert_eq!(again.embd.len(), gpu.embd.len());
    let d2 = max_abs_diff(&again.embd, &gpu.embd);
    assert!(d2 <= (1e-4 * scale).max(1e-5), "the Metal encoder repeats itself: max diff {d2}");
}

fn check_qwen3vl(enc: &ClipMetal) {
    let (m, cpu, px) = cpu_and_pixels("mmproj-tiny-q3vl.gguf", "q3vl-image.rgb");
    assert_eq!(m.projector, jllm_media::vision::preprocess::Projector::Qwen3vl);
    assert!(m.layers[0].has_deepstack() && !m.layers[1].has_deepstack());
    let gpu = enc.encode(&px).unwrap();
    assert_eq!((gpu.tokens, gpu.nx, gpu.ny), (cpu.tokens, cpu.nx, cpu.ny));
    assert_eq!(gpu.embd.len(), gpu.tokens * 128);
    let cpu_ds = cpu.deepstack.as_ref().expect("CPU deepstack feature");
    let gpu_ds = gpu.deepstack.as_ref().expect("Metal deepstack feature");
    assert_eq!(gpu_ds.len(), 1);
    assert_eq!(gpu_ds[0].len(), gpu.embd.len());
    let scale = max_abs(&cpu_ds[0]).max(1.0);
    let d = max_abs_diff(&gpu.embd, &cpu.embd);
    let dd = max_abs_diff(&gpu_ds[0], &cpu_ds[0]);
    eprintln!(
        "ClipMetal {} tiny-q3vl max abs diff vs CPU: embd {d:.3e}, deepstack {dd:.3e} (scale {scale:.3e})",
        enc.name()
    );
    assert!((d as f32) < 0.02f32 * scale as f32, "Metal Qwen3-VL embeddings agree with the CPU: {d} of {scale}");
    assert!((dd as f32) < 0.02f32 * scale as f32, "Metal Qwen3-VL deepstack agrees with the CPU: {dd} of {scale}");
}

fn check_emulator(proj: &str, qwen3vl: bool) {
    if find_emulator_library().is_none() {
        eprintln!("SKIP: libjllm_metal_emu not found (run scripts/build-metal-emu.sh, copy it to rust/fixtures/cache/metal-emu/)");
        return;
    }
    let _lock = emu_lock();
    let m = Arc::new(ClipModel::open(&tiny_dir().join(proj)).unwrap());
    let enc = match ClipMetal::new(m, &OpenOptions::emulator()) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("SKIP: Metal emulator unavailable: {e}");
            return;
        }
    };
    assert!(enc.name().starts_with("metal (") && enc.name().contains("emulator"), "{}", enc.name());
    if qwen3vl {
        check_qwen3vl(&enc);
    } else {
        check_qwen25vl(&enc);
    }
}

fn check_gpu(proj: &str, qwen3vl: bool) {
    let opts = OpenOptions { emulator: Some(false), lib: None };
    if !ClipMetal::available(&opts) {
        eprintln!("SKIP: no Metal GPU on this machine");
        return;
    }
    let m = Arc::new(ClipModel::open(&tiny_dir().join(proj)).unwrap());
    let enc = match ClipMetal::new(m, &opts) {
        Ok(e) => e,
        Err(e) => {
            let msg = e.to_string();
            if msg.contains("no Metal device") || msg.contains("not available") {
                eprintln!("SKIP: Metal GPU unavailable: {msg}");
                return;
            }
            panic!("Metal GPU encoder failed: {msg}");
        }
    };
    assert!(enc.name().starts_with("metal (") && !enc.name().contains("emulator"), "{}", enc.name());
    if qwen3vl {
        check_qwen3vl(&enc);
    } else {
        check_qwen25vl(&enc);
    }
}

#[test]
fn clip_metal_emulator_tiny_qwen25vl_like_vision_test() {
    check_emulator("mmproj-tiny-vl.gguf", false);
}

#[test]
fn clip_metal_emulator_tiny_qwen3vl_deepstack_like_vision_test() {
    check_emulator("mmproj-tiny-q3vl.gguf", true);
}

#[test]
fn clip_metal_gpu_tiny_qwen25vl_like_vision_test() {
    check_gpu("mmproj-tiny-vl.gguf", false);
}

#[test]
fn clip_metal_gpu_tiny_qwen3vl_deepstack_like_vision_test() {
    check_gpu("mmproj-tiny-q3vl.gguf", true);
}

#[test]
fn clip_metal_rejects_width_not_multiple_of_four() {
    let mut model = ClipModel::open(&tiny_dir().join("mmproj-tiny-vl.gguf")).unwrap();
    model.n_embd = 30;
    let e = match ClipMetal::new(Arc::new(model), &OpenOptions { emulator: Some(false), lib: None }) {
        Ok(_) => panic!("expected the encoder width to be refused"),
        Err(e) => e.to_string(),
    };
    assert_eq!(e, "the encoder width 30 is not a multiple of 4");
}

/// `VisionEncoders.create`'s backend rules through `VisionContext::open`: `metal` requires a device, `auto` takes
/// the GPU when available and falls back to the CPU otherwise, any other backend is the CPU.
#[test]
fn vision_backend_selection_like_vision_encoders() {
    let gm = GgufModel::open(&tiny_dir().join("tiny-vl.gguf")).unwrap();
    let arch = gm.architecture().clone();
    let tok: Arc<Tokenizer> = Arc::new(gm.tokenizer().unwrap());
    let proj = tiny_dir().join("mmproj-tiny-vl.gguf");
    let opts = clip_metal::open_options(None);
    let gpu = ClipMetal::available(&opts);
    let no_metal = std::env::var("JLLM_VISION_NO_METAL").map(|v| v == "true").unwrap_or(false);
    let auto = VisionContext::open(&proj, tok.clone(), &arch, Options::new("auto", 2, Limits::NONE, 16)).unwrap();
    if gpu && !no_metal {
        assert!(auto.encoder_name().starts_with("metal ("), "auto uses the GPU: {}", auto.encoder_name());
        let metal = VisionContext::open(&proj, tok.clone(), &arch, Options::new("metal", 2, Limits::NONE, 16)).unwrap();
        assert!(metal.encoder_name().starts_with("metal ("), "metal backend: {}", metal.encoder_name());
    } else {
        assert_eq!(auto.encoder_name(), "cpu (2 threads)", "auto falls back to the CPU");
        let e = match VisionContext::open(&proj, tok.clone(), &arch, Options::new("metal", 2, Limits::NONE, 16)) {
            Ok(_) => panic!("metal backend should fail without a device"),
            Err(e) => e.to_string(),
        };
        assert_eq!(e, "vision.backend=metal, but the Metal library is not available");
    }
    let cpu = VisionContext::open(&proj, tok.clone(), &arch, Options::new("cpu", 2, Limits::NONE, 16)).unwrap();
    assert_eq!(cpu.encoder_name(), "cpu (2 threads)");
    let unknown = VisionContext::open(&proj, tok, &arch, Options::new("other", 2, Limits::NONE, 16)).unwrap();
    assert_eq!(unknown.encoder_name(), "cpu (2 threads)");
}
