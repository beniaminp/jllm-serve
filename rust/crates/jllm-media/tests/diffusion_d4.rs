//! D4: `ImagePipeline`, `Imaging`, `ImageApi`, `ImageStore`, `Vp8l` (plus `Devices`, `ImageModels`, `DiffusersRepo`,
//! `Multipart`, `LatentPreview`) against the committed Java 21 fixtures and the CPU `DiffusionTest` /
//! `DiffusionCompare` checks (`rust/fixtures/media/diffusion/`).

#![allow(clippy::needless_range_loop, clippy::excessive_precision)]

mod common;

use std::cell::RefCell;
use std::rc::Rc;

use common::{dir, f32s, json_file};
use indexmap::IndexMap;
use jllm_base::json::{self, Value};
use jllm_base::Settings;
use jllm_media::diffusion::diffusers_repo;
use jllm_media::diffusion::image_api::{self, ApiException, Events};
use jllm_media::diffusion::image_models;
use jllm_media::diffusion::imaging::{self, Image};
use jllm_media::diffusion::multipart;
use jllm_media::diffusion::image_pipeline::{Listener, Request};
use jllm_media::diffusion::{
    DiffusionParams, Devices, ImagePipeline, ImageStore, PipelineError, vp8l,
};
use jllm_model::hub::{HuggingFaceHub, RepoFile};
use std::path::{Path, PathBuf};

fn fixture(rel: &str) -> PathBuf {
    dir("diffusion").join(rel)
}

fn repo_resource(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../src/test/resources/diffusion")
        .join(rel)
}

fn model_dir(name: &str) -> Option<PathBuf> {
    let f = fixture("repo").join(name);
    if f.is_dir() && f.join("unet").is_dir() {
        return Some(f);
    }
    // the over-1 MB tiny-sdxl/unet is not committed to fixtures; its parent is the repository test resource
    let r = repo_resource(name);
    if r.is_dir() { Some(r) } else { None }
}

fn read_ref_f32(rel: &str) -> Vec<f32> {
    let p = fixture("ref").join(rel);
    let b = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn nchw_to_nhwc(a: &[f32], b: usize, c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut o = vec![0f32; a.len()];
    for n in 0..b {
        for ch in 0..c {
            for p in 0..h * w {
                o[(n * h * w + p) * c + ch] = a[(n * c + ch) * h * w + p];
            }
        }
    }
    o
}

fn diff(got: &[f32], want: &[f32]) -> (f64, f64, f64) {
    assert_eq!(got.len(), want.len(), "lengths differ");
    let mut max = 0f64;
    let mut sum = 0f64;
    let mut rf = 0f64;
    for (&g, &w) in got.iter().zip(want) {
        let d = (f64::from(g) - f64::from(w)).abs();
        max = max.max(d);
        sum += d;
        rf = rf.max(f64::from(w).abs());
    }
    (max, sum / got.len() as f64, rf)
}

fn report(stage: &str, got: &[f32], want: &[f32], limit: f64) {
    let (max, mean, rf) = diff(got, want);
    let rel = max / rf.max(1e-12);
    eprintln!("{stage:<12} max {max:.3e} mean {mean:.3e} max|ref| {rf:.3e} rel {rel:.3e} (limit {limit:.0e})");
    assert!(rel <= limit, "{stage}: relative max difference {rel:.3e} exceeds {limit:.3e}");
}

fn psnr(a: &[f32], b: &[f32]) -> f64 {
    let mut mse = 0f64;
    for i in 0..a.len() {
        let x = f64::from((a[i] / 2.0 + 0.5).clamp(0.0, 1.0));
        let y = f64::from((b[i] / 2.0 + 0.5).clamp(0.0, 1.0));
        mse += (x - y) * (x - y);
    }
    mse /= a.len() as f64;
    if mse == 0.0 { 99.0 } else { 10.0 * (1.0 / mse).log10() }
}

// ------------------------------------------------------------------ Imaging

#[test]
fn imaging_matches_java_fixtures() {
    let base = fixture("imaging_java");
    let rd = |n: &str| std::fs::read(base.join(n)).unwrap();
    let img = imaging::decode(&rd("rgb.png")).unwrap();
    assert_eq!(img.rgb, rd("decode_rgb.rgb"), "RGB PNG decode");
    let rgba = imaging::decode(&rd("rgba.png")).unwrap();
    assert_eq!(rgba.rgb, rd("decode_rgba.rgb"), "RGBA PNG composited over white");

    let (m, w, h) = imaging::decode_mask(&rd("rgba.png")).unwrap();
    assert_eq!((w, h), (4, 2));
    assert_eq!(m, f32s(&rd("mask_rgba.f32")), "alpha mask");
    let (m, w, h) = imaging::decode_mask(&rd("rgb.png")).unwrap();
    assert_eq!((w, h), (4, 2));
    assert_eq!(m, f32s(&rd("mask_rgb.f32")), "luminance mask");
    let (m, _, _) = imaging::decode_mask(&rd("rgb.png")).unwrap();
    assert!((m[0] - 0.299f32).abs() < 1e-7);

    let flat = vec![0.37f32; 8 * 6];
    let up = imaging::resize(&flat, 8, 6, 1, 20, 17).unwrap();
    assert_eq!(up, f32s(&rd("resize_flat_up.f32")));
    for v in &up {
        assert!((v - 0.37).abs() < 1e-5);
    }
    let down = imaging::resize(&flat, 8, 6, 1, 3, 2).unwrap();
    assert_eq!(down, f32s(&rd("resize_flat_down.f32")));
    let mut pat = vec![0f32; 4 * 3 * 3];
    for (i, v) in pat.iter_mut().enumerate() {
        *v = ((i as i32 * 37) % 101) as f32 / 100.0 - 0.5;
    }
    let rp = imaging::resize(&pat, 4, 3, 3, 7, 5).unwrap();
    let want = f32s(&rd("resize_pat.f32"));
    let d = diff(&rp, &want).0;
    assert!(d < 1e-6, "resize pattern max diff {d}");
    let mask = [1f32, 1., 0., 0., 1., 1., 0., 0., 0., 0., 1., 1., 0., 0., 1., 1.];
    let ar = imaging::area_resize(&mask, 4, 4, 2, 2).unwrap();
    assert_eq!(ar, f32s(&rd("area_mask.f32")));
    let mut m2 = vec![0f32; 7 * 5];
    for (i, v) in m2.iter_mut().enumerate() {
        *v = ((i as i32 * 17) % 23) as f32 / 22.0;
    }
    let ao = imaging::area_resize(&m2, 7, 5, 3, 2).unwrap();
    assert_eq!(ao, f32s(&rd("area_odd.f32")));
    assert_eq!(imaging::to_unit(&img), f32s(&rd("to_unit.f32")));
    assert_eq!(imaging::from_unit(&pat, 4, 3).unwrap().rgb, rd("from_unit.rgb"));
    assert_eq!(imaging::resize_image(&img, 7, 5).unwrap().rgb, rd("resize_img.rgb"));

    // DiffusionTest.imaging: constant resampling, mask area resize, a white pixel means repaint
    let mask_img = Image::new(2, 1, vec![255, 255, 255, 0, 0, 0]).unwrap();
    let (m, _, _) = imaging::decode_mask(&imaging::png(&mask_img)).unwrap();
    assert!(m.len() == 2 && m[0] > 0.99 && m[1] < 0.01);
    assert!(imaging::decode(&imaging::png(&img)).unwrap().rgb == img.rgb);
    // JPEG write + read
    let j = imaging::jpeg(&img, 0.9).unwrap();
    assert!(j.starts_with(&[0xFF, 0xD8]));
    let back = imaging::decode(&j).unwrap();
    assert_eq!((back.width, back.height), (4, 2));

    let e = imaging::decode(b"not an image").unwrap_err().to_string();
    assert_eq!(e, "not a supported image (PNG, JPEG, GIF or BMP expected)");
}

#[test]
fn latent_preview_and_param_structs_match_java() {
    // small preview: latents of all zeros give grey 128 (v = (0 + 1)/2)
    let p = jllm_media::diffusion::latent_preview::render(&[0f32; 4 * 2 * 3], 2, 3, false).unwrap();
    assert_eq!((p.width, p.height), (3, 2));
    assert!(p.rgb.iter().all(|&x| x == 128));
    assert!(matches!(
        jllm_media::diffusion::latent_preview::render(&[0f32; 4 * 2 * 3], 2, 3, true).map(|i| i.width),
        Ok(3)
    ));

    let shader_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../src/main/resources/org/robomiri/jllm/metal/diffusion.metal");
    let Ok(src) = std::fs::read_to_string(&shader_path) else {
        eprintln!("skipped param structs: {} missing", shader_path.display());
        return;
    };
    // parse `struct Name { ... };` and collect int/float/long field kinds
    let mut shader: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut rest = src.as_str();
    while let Some(pos) = rest.find("struct ") {
        rest = &rest[pos + 7..];
        let Some(brace) = rest.find('{') else { break };
        let name = rest[..brace].split_whitespace().next().unwrap_or("").to_string();
        let Some(end) = rest[brace + 1..].find('}') else { break };
        let body = &rest[brace + 1..brace + 1 + end];
        let mut kinds = String::new();
        for line in body.lines() {
            let l = line.split("//").next().unwrap_or("").trim();
            for (ty, k) in [("int", 'i'), ("float", 'f'), ("long", 'l')] {
                if l.starts_with(ty) && l[ty.len()..].starts_with(char::is_whitespace) {
                    kinds.push(k);
                }
            }
        }
        shader.insert(name, kinds);
        rest = &rest[brace + 1 + end..];
    }
    for p in DiffusionParams::ALL {
        let want = shader.get(p.struct_name()).unwrap_or_else(|| panic!("{} not in shader", p.struct_name()));
        assert_eq!(want, p.kinds(), "{}", p.struct_name());
        assert_eq!(p.bytes(), p.kinds().chars().map(|c| if c == 'l' { 8 } else { 4 }).sum::<usize>());
    }
}

// ------------------------------------------------------------------ Vp8l

#[test]
fn webp_bytes_match_java_exactly() {
    let index = json_file("diffusion", "vp8l_java/index.json");
    let mut checked = 0;
    for c in index.as_array().unwrap() {
        let name = c.str("name", "");
        let w = c.num("w", 0) as usize;
        let h = c.num("h", 0) as usize;
        let kind = c.num("kind", 0);
        let mut rgb = vec![0u8; w * h * 3];
        let mut seed: i32 = 12345;
        for y in 0..h {
            for x in 0..w {
                let xi = x as i32;
                let yi = y as i32;
                let (r, g, b) = match kind {
                    0 => (xi * 7 + yi * 3, xi * 2 + yi * 11, (xi ^ yi) * 5),
                    1 => {
                        let v = if ((xi / 3 + yi / 2) & 1) == 0 { 250 } else { 5 };
                        (v, v, v)
                    }
                    2 => {
                        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                        let r = (seed >> 16) & 255;
                        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                        let g = (seed >> 16) & 255;
                        seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                        let b = (seed >> 16) & 255;
                        (r, g, b)
                    }
                    3 => {
                        let r = (xi * 31 + yi * 17) & 255;
                        (r, (r / 2 + 30) & 255, (r / 3 + 70) & 255)
                    }
                    _ => (
                        (x * 255 / (w - 1).max(1)) as i32,
                        (y * 255 / (h - 1).max(1)) as i32,
                        (xi + yi) & 255,
                    ),
                };
                let o = (y * w + x) * 3;
                rgb[o] = r as u8;
                rgb[o + 1] = g as u8;
                rgb[o + 2] = b as u8;
            }
        }
        let got = vp8l::encode(w, h, &rgb).unwrap();
        let want = std::fs::read(dir("diffusion").join("vp8l_java").join(name)).unwrap();
        assert_eq!(got.len(), want.len(), "{name}: length {} vs {}", got.len(), want.len());
        assert_eq!(got, want, "{name}: VP8L bytes differ from Java");
        checked += 1;
    }
    assert!(checked >= 9);
    let e = vp8l::encode(0, 1, &[]).unwrap_err();
    assert_eq!(e.to_string(), "WebP pictures are 1..16384 pixels on a side, got 0x1");
    assert_eq!(
        vp8l::encode(1, 1, &[1, 2]).unwrap_err().to_string(),
        "rgb has 2 bytes for 1x1"
    );
    // a single pixel round-trip through the bitstream header: signature 0x2f, w-1, h-1
    let p = vp8l::encode(1, 1, &[10, 20, 30]).unwrap();
    assert_eq!(p[0], 0x2f);
}

// ------------------------------------------------------------------ DiffusionTest.repoAndHttp / ImageStore

#[test]
fn diffusers_repo_multipart_and_store_match_diffusion_test() {
    let names = [
        "model_index.json", "sd_xl_turbo_1.0_fp16.safetensors", "scheduler/scheduler_config.json",
        "text_encoder/config.json", "text_encoder/model.safetensors", "text_encoder/model.fp16.safetensors",
        "text_encoder/model.onnx", "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors",
        "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer_2/vocab.json", "unet/config.json",
        "unet/diffusion_pytorch_model.safetensors", "unet/diffusion_pytorch_model.fp16.safetensors",
        "unet/diffusion_pytorch_model.fp16.bin", "unet/openvino/model.xml", "vae/config.json",
        "vae/diffusion_pytorch_model.fp16.safetensors", "safety_checker/model.safetensors",
        "safety_checker/config.json", "vae_decoder/config.json",
    ];
    let listing: Vec<RepoFile> = names.iter().map(|n| RepoFile::new(n, 100, None)).collect();
    let index = json::parse_object(
        r#"{"_class_name":"StableDiffusionXLPipeline","scheduler":["diffusers","EulerDiscreteScheduler"],"text_encoder":["transformers","CLIPTextModel"],"text_encoder_2":["transformers","CLIPTextModelWithProjection"],"tokenizer":["transformers","CLIPTokenizer"],"tokenizer_2":["transformers","CLIPTokenizer"],"unet":["diffusers","UNet2DConditionModel"],"vae":["diffusers","AutoencoderKL"],"safety_checker":[null,null],"force_zeros_for_empty_prompt":true}"#,
    )
    .unwrap();
    let chosen = diffusers_repo::select(&listing, &index);
    for k in [
        "unet/diffusion_pytorch_model.fp16.safetensors",
        "text_encoder/model.fp16.safetensors",
        "text_encoder_2/model.fp16.safetensors",
        "vae/diffusion_pytorch_model.fp16.safetensors",
        "model_index.json",
        "tokenizer_2/vocab.json",
        "scheduler/scheduler_config.json",
    ] {
        assert!(chosen.contains_key(k), "{k} should be selected");
    }
    for k in [
        "unet/diffusion_pytorch_model.safetensors",
        "text_encoder/model.safetensors",
        "sd_xl_turbo_1.0_fp16.safetensors",
        "unet/openvino/model.xml",
        "unet/diffusion_pytorch_model.fp16.bin",
        "text_encoder/model.onnx",
        "safety_checker/model.safetensors",
        "vae_decoder/config.json",
    ] {
        assert!(!chosen.contains_key(k), "{k} should not be selected");
    }
    assert!(diffusers_repo::is_diffusers(&listing));
    assert!(!diffusers_repo::is_diffusers(&[]));

    let boundary = "----jllmBoundary";
    let png: &[u8] = &[0x89, b'P', b'N', b'G', 13, 10, 26, 10, 0, 1, 2, b'\r', b'\n', 3];
    let mut body: Vec<u8> = Vec::new();
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\na cat\r\n\
             --{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"a.png\"\r\n\
             Content-Type: image/png\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(png);
    body.extend_from_slice(
        format!(
            "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"n\"\r\n\r\n2\r\n--{boundary}--\r\n"
        )
        .as_bytes(),
    );
    let bnd = multipart::boundary(Some(&format!("multipart/form-data; boundary=\"{boundary}\""))).unwrap();
    assert_eq!(bnd, boundary);
    assert!(multipart::boundary(Some("application/json")).is_none());
    let parts = multipart::parse(&body, &bnd);
    assert_eq!(parts.len(), 3);
    assert_eq!(parts.get("prompt").unwrap().text(), "a cat");
    assert_eq!(parts.get("n").unwrap().text(), "2");
    let file = parts.get("image").unwrap();
    assert_eq!(file.filename.as_deref(), Some("a.png"));
    assert_eq!(file.data, png);

    let mut store = ImageStore::new(2, 1000);
    let a = store.put(&[0u8; 400]);
    let b = store.put(&[1u8; 400]);
    let c = store.put(&[2u8; 400]);
    assert_eq!(a.len(), 24);
    assert!(store.get(&a).is_none());
    assert!(store.get(&b).is_some());
    assert!(store.get(&c).is_some());
    assert_eq!(store.size(), 2);
    // LRU access order: reading b then adding d evicts c
    let _ = store.get(&b);
    let d = store.put(&[3u8; 400]);
    assert!(store.get(&c).is_none());
    assert!(store.get(&b).is_some());
    assert!(store.get(&d).is_some());
    // bytes bound keeps the newest even if it alone is under the limit
    let mut s2 = ImageStore::new(10, 500);
    let x = s2.put(&[0u8; 400]);
    let y = s2.put(&[0u8; 200]);
    assert!(s2.get(&x).is_none());
    assert!(s2.get(&y).is_some());

    assert_eq!(image_models::default_id("stabilityai/sd-turbo"), "sd-turbo");
    assert_eq!(image_models::default_id("models/local/"), "local");
    let tmp = std::env::temp_dir().join(format!("jllm-d4-model-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::write(tmp.join("model_index.json"), "{}").unwrap();
    let s = Settings::defaults();
    let dir2 = image_models::folder(&s, tmp.to_str().unwrap()).unwrap();
    assert_eq!(dir2, tmp);
    assert!(image_models::is_local_image_model(&s, tmp.to_str().unwrap()).unwrap());
    let _ = std::fs::remove_dir_all(&tmp);
}

// ------------------------------------------------------------------ ImagePipeline: DiffusionCompare CPU cases

fn parse_ref(name: &str) -> Value {
    json::parse(&std::fs::read_to_string(fixture("ref").join(name).join("ref.json")).unwrap()).unwrap()
}

#[allow(clippy::too_many_arguments)]
fn run_pipeline_case(model: &str, refname: &str) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let Some(dir_path) = model_dir(model) else {
        eprintln!("skipped {refname}: model {model} missing");
        return None;
    };
    let meta = parse_ref(refname);
    let w = meta.num("width", 64) as usize;
    let h = meta.num("height", 64) as usize;
    let steps = meta.num("steps", 3) as i32;
    let guidance = meta.dbl("guidance", 5.0);
    let seed = meta.num("seed", 7);
    let prompt = meta.str("prompt", "");
    let negative = meta.str("negative", "");
    let scheduler = meta.str("scheduler", "euler");
    let mode = meta.str("mode", "txt2img");
    let strength = if mode == "txt2img" { 1.0 } else { meta.dbl("strength", 0.6) };
    let init = if mode == "txt2img" {
        None
    } else {
        Some(imaging::decode(&std::fs::read(fixture("ref").join(refname).join("init.png")).unwrap()).unwrap())
    };
    let (mask, mw, mh) = if mode == "inpaint" {
        let (m, w, h) = imaging::decode_mask(
            &std::fs::read(fixture("ref").join(refname).join("mask.png")).unwrap(),
        )
        .unwrap();
        (Some(m), w, h)
    } else {
        (None, 0, 0)
    };
    let dev = Devices::cpu_with_threads(2);
    let mut pipe = ImagePipeline::new(&dir_path, dev, None).unwrap();
    let req = Request {
        prompt: prompt.to_string(),
        negative_prompt: negative.to_string(),
        width: w,
        height: h,
        steps,
        guidance,
        seed,
        scheduler: scheduler.to_string(),
        clip_skip: 0,
        init,
        mask,
        mask_width: mw,
        mask_height: mh,
        strength,
    };
    let images = pipe.generate(&req, 1, None).unwrap();
    assert_eq!(images.len(), 1);
    assert_eq!((images[0].width, images[0].height), (w, h));
    let latents = pipe.last_latents.clone().unwrap();
    let pixels = pipe.last_pixels.clone().unwrap();
    let lh = h / 8;
    let lw = w / 8;
    let want_lat = nchw_to_nhwc(&read_ref_f32(&format!("{refname}/latents.f32")), 1, 4, lh, lw);
    let want_img = read_ref_f32(&format!("{refname}/image.f32"));
    report(&format!("{refname} latents"), &latents, &want_lat, 1e-5);
    report(&format!("{refname} image"), &pixels, &want_img, 1e-5);
    let psnr = psnr(&pixels, &want_img);
    assert!(psnr >= 90.0, "{refname}: image PSNR {psnr:.1} dB < 90");
    eprintln!("{refname}: image PSNR {psnr:.1} dB");
    Some((pixels, want_img, latents))
}

#[test]
fn pipeline_txt2img_sd_and_sdxl_match_diffusers() {
    // tiny-sd ref-txt2img-euler (CPU f32, 1e-5 per stage, PSNR >= 90)
    let case = run_pipeline_case("tiny-sd", "ref-txt2img-euler");
    assert!(case.is_some());
    // tiny-sdxl ref-txt2img-dpm (needs the over-1 MB tiny-sdxl/unet from src test resources)
    match model_dir("tiny-sdxl") {
        Some(dir) if dir.join("unet").is_dir() => {
            let _ = run_pipeline_case("tiny-sdxl", "ref-txt2img-dpm");
        }
        _ => eprintln!("skipped ref-txt2img-dpm: tiny-sdxl/unet is missing"),
    }
}

#[test]
fn pipeline_img2img_inpaint_and_inpaint9_match_diffusers() {
    assert!(run_pipeline_case("tiny-sd", "ref-img2img-eulera").is_some());
    assert!(run_pipeline_case("tiny-sd", "ref-inpaint-dpm").is_some());
    assert!(run_pipeline_case("tiny-inpaint", "ref-inpaint9").is_some());
}

#[test]
fn pipeline_validation_and_errors_match_java() {
    let Some(dir_path) = model_dir("tiny-sd") else {
        eprintln!("skipped: tiny-sd missing");
        return;
    };
    let dev = Devices::cpu_with_threads(1);
    let mut pipe = ImagePipeline::new(&dir_path, dev, None).unwrap();
    let mult = pipe.size_multiple() as i32;
    assert_eq!(mult, 32, "tiny-sd has three UNet levels: 8 · 2² = 32");
    assert!(!pipe.has_inpaint_unet());
    assert!(pipe.description().contains("StableDiffusionPipeline"));
    let base = Request {
        prompt: "a cat".into(),
        negative_prompt: String::new(),
        width: 64,
        height: 64,
        steps: 1,
        guidance: 0.0,
        seed: 1,
        scheduler: "euler".into(),
        clip_skip: 0,
        init: None,
        mask: None,
        mask_width: 0,
        mask_height: 0,
        strength: 1.0,
    };
    let check_invalid = |pipe: &mut ImagePipeline, r: &Request, want: &str| {
        match pipe.generate(r, 1, None) {
            Err(PipelineError::Invalid(m)) => assert_eq!(m, want),
            other => panic!("expected invalid {want:?}, got {other:?}"),
        }
    };
    let mut r = base.clone();
    r.width = 50;
    check_invalid(
        &mut pipe,
        &r,
        &format!("width and height must be multiples of {mult} for this model, got 50x64"),
    );
    let mut r = base.clone();
    r.width = 2048;
    r.height = 4096;
    check_invalid(&mut pipe, &r, "images larger than 2048x2048 pixels are not supported");
    let mut r = base.clone();
    r.steps = 0;
    check_invalid(&mut pipe, &r, "steps must be 1..200");
    let mut r = base.clone();
    r.guidance = 51.0;
    check_invalid(&mut pipe, &r, "guidance must be 0..50");
    let mut r = base.clone();
    r.mask = Some(vec![0f32; 64 * 64]);
    check_invalid(&mut pipe, &r, "a mask needs an input image");
    let mut r = base.clone();
    r.strength = 2.0;
    check_invalid(&mut pipe, &r, "strength must be 0..1");
    let mut r = base.clone();
    r.scheduler = "nope".into();
    assert!(matches!(pipe.generate(&r, 1, None), Err(PipelineError::Invalid(m)) if m.contains("unknown scheduler")));

    // a listener that cancels at the first step (after the step-0 progress event)
    struct Cancel {
        stop: bool,
    }
    impl Listener for Cancel {
        fn progress(&mut self, _i: usize, step: usize, _t: usize, _p: Option<&Image>) {
            if step == 0 {
                self.stop = true;
            }
        }
        fn cancelled(&self) -> bool {
            self.stop
        }
    }
    let mut r = base.clone();
    r.guidance = 1.0;
    let mut c = Cancel { stop: false };
    assert!(matches!(pipe.generate(&r, 1, Some(&mut c)), Err(PipelineError::Cancelled)));

    // D7: the Metal diffusers backend is available when a GPU/emulator exists, otherwise a clear message
    match Devices::open("metal", "f32", false) {
        Ok(mut d) => {
            assert!(d.description().to_lowercase().contains("metal"), "{}", d.description());
            d.close();
        }
        Err(e) => assert!(e.to_string().contains("the Metal backend is not available on this machine"), "{e}"),
    }
    assert!(Devices::open("cpu", "f32", false).is_ok());
    assert!(Devices::open("auto", "auto", false).is_ok());
}

// ------------------------------------------------------------------ ImageApi, streaming, previews

struct CaptureEvents {
    events: Rc<RefCell<Vec<Value>>>,
    cancelled: bool,
    cancel_on_send: bool,
}

impl Events for CaptureEvents {
    fn send(&mut self, event: &Value) -> jllm_base::Result<()> {
        self.events.borrow_mut().push(event.clone());
        if self.cancel_on_send {
            self.cancelled = true;
        }
        Ok(())
    }

    fn cancelled(&self) -> bool {
        self.cancelled
    }
}

#[test]
fn image_api_generation_edits_urls_and_streaming() {
    let Some(dir_path) = model_dir("tiny-sd") else {
        eprintln!("skipped: tiny-sd missing");
        return;
    };
    let dev = Devices::cpu_with_threads(2);
    let mut pipe = ImagePipeline::new(&dir_path, dev, None).unwrap();
    let mut store = ImageStore::new(64, 256 << 20);

    // n=2, response_format url
    let body = json::parse_object(
        r#"{"prompt":"a cat","size":"64x64","steps":2,"guidance":3,"seed":7,"n":2,"response_format":"url"}"#,
    )
    .unwrap();
    let out = image_api::run(&mut pipe, "tiny-sd", &body, None, None, false, &mut store, "http://127.0.0.1:8080", None).unwrap();
    let data = out.list("data").unwrap();
    assert_eq!(data.len(), 2);
    let url = data[0].str("url", "");
    assert!(url.starts_with("http://127.0.0.1:8080/v1/images/files/") && url.ends_with(".png"), "{url}");
    assert_eq!(data[1].num("seed", 0), 8);
    assert_eq!(data[0].num("width", 0), 64);
    assert_eq!(data[0].str("revised_prompt", ""), "a cat");
    let id = url.rsplit('/').next().unwrap().trim_end_matches(".png");
    let png = store.get(id).unwrap();
    let img = imaging::decode(&png).unwrap();
    assert_eq!(img.width, 64);
    assert_eq!(out.num("usage", 0), 0);
    assert_eq!(out.get("usage").unwrap().num("images", 0), 2);
    assert_eq!(out.get("usage").unwrap().num("steps", 0), 2);
    assert!(out.get("timing").is_some());

    // b64_json
    let body = json::parse_object(
        r#"{"prompt":"a cat","size":"64x64","steps":1,"guidance":0,"seed":1,"response_format":"b64_json"}"#,
    )
    .unwrap();
    let out = image_api::run(&mut pipe, "tiny-sd", &body, None, None, false, &mut store, "", None).unwrap();
    let b64 = out.list("data").unwrap()[0].str("b64_json", "").to_string();
    assert!(!b64.is_empty());
    let bytes = jllm_media::vision::image_decoder::data_url_bytes(&format!("data:image/png;base64,{b64}")).unwrap();
    assert_eq!(imaging::decode(&bytes).unwrap().width, 64);

    // errors
    let bad = json::parse_object(r#"{"prompt":"x","size":"50x50"}"#).unwrap();
    let e = image_api::run(&mut pipe, "tiny-sd", &bad, None, None, false, &mut store, "", None).unwrap_err();
    assert_eq!(e.status, 400);
    assert!(
        e.message.contains(&format!("multiple of {} on both sides", pipe.size_multiple())),
        "{}",
        e.message
    );
    let blank = json::parse_object(r#"{"prompt":"  "}"#).unwrap();
    assert_eq!(
        image_api::run(&mut pipe, "tiny-sd", &blank, None, None, false, &mut store, "", None).unwrap_err().message,
        "prompt is required"
    );
    let bad_n = json::parse_object(r#"{"prompt":"x","n":11}"#).unwrap();
    assert_eq!(
        image_api::run(&mut pipe, "tiny-sd", &bad_n, None, None, false, &mut store, "", None).unwrap_err().message,
        "n must be 1 to 10"
    );
    let bad_fmt = json::parse_object(r#"{"prompt":"x","response_format":"png"}"#).unwrap();
    assert_eq!(
        image_api::run(&mut pipe, "tiny-sd", &bad_fmt, None, None, false, &mut store, "", None).unwrap_err().message,
        "response_format must be b64_json or url"
    );
    let no_img = json::parse_object(r#"{"prompt":"x"}"#).unwrap();
    assert_eq!(
        image_api::run(&mut pipe, "tiny-sd", &no_img, None, None, true, &mut store, "", None).unwrap_err().message,
        "image is required"
    );
    let mask_png = imaging::png(&Image::new(64, 64, vec![0u8; 64 * 64 * 3]).unwrap());
    let mask_no_img = json::parse_object(r#"{"prompt":"x"}"#).unwrap();
    assert_eq!(
        image_api::run(&mut pipe, "tiny-sd", &mask_no_img, None, Some(&mask_png), false, &mut store, "", None)
            .unwrap_err()
            .message,
        "a mask needs an image"
    );
    let url_img = json::parse_object(r#"{"prompt":"x","image":"https://example.com/a.png"}"#).unwrap();
    assert!(image_api::run(&mut pipe, "tiny-sd", &url_img, None, None, false, &mut store, "", None).unwrap_err().message.contains("not supported"));
    let bad_b64 = json::parse_object(r#"{"prompt":"x","image":"A"}"#).unwrap();
    assert_eq!(
        image_api::run(&mut pipe, "tiny-sd", &bad_b64, None, None, false, &mut store, "", None).unwrap_err().message,
        "image is not valid base64"
    );
    // MIME base64 skips characters outside its alphabet: "!!!!" is empty bytes, which fails as a picture
    let skipped_b64 = json::parse_object(r#"{"prompt":"x","image":"!!!!"}"#).unwrap();
    assert_eq!(
        image_api::run(&mut pipe, "tiny-sd", &skipped_b64, None, None, false, &mut store, "", None).unwrap_err().message,
        "not a supported image (PNG, JPEG, GIF or BMP expected)"
    );
    let bad_sched = json::parse_object(r#"{"prompt":"x","size":"64x64","scheduler":"nope"}"#).unwrap();
    assert!(image_api::run(&mut pipe, "tiny-sd", &bad_sched, None, None, false, &mut store, "", None).unwrap_err().message.contains("unknown scheduler"));
    let bad_upscale = json::parse_object(r#"{"prompt":"x","size":"64x64","upscale":2}"#).unwrap();
    assert_eq!(
        image_api::run(&mut pipe, "tiny-sd", &bad_upscale, None, None, false, &mut store, "", None).unwrap_err().message,
        "upscale needs an image"
    );

    // edits with an uploaded image and mask (inpainting, strength defaults to 1.0)
    let small = Image::new(64, 64, vec![10u8; 64 * 64 * 3]).unwrap();
    let init_png = imaging::png(&small);
    let mask_img = Image::new(64, 64, {
        let mut v = vec![0u8; 64 * 64 * 3];
        for p in 0..64 * 64 / 2 {
            v[p * 3] = 255;
            v[p * 3 + 1] = 255;
            v[p * 3 + 2] = 255;
        }
        v
    })
    .unwrap();
    let mask_png = imaging::png(&mask_img);
    let edit = json::parse_object(r#"{"prompt":"a dog","size":"64x64","steps":1,"guidance":0,"seed":2}"#).unwrap();
    let out = image_api::run(&mut pipe, "tiny-sd", &edit, Some(&init_png), Some(&mask_png), true, &mut store, "", None).unwrap();
    assert_eq!(out.list("data").unwrap().len(), 1);

    // image-to-image from a data URL in the JSON body
    let b64_img = b"{image}";
    let _ = b64_img;
    let data_url = format!(
        "data:image/png;base64,{}",
        base64_for_test(&init_png)
    );
    let body_json = format!(r#"{{"prompt":"x","size":"64x64","image":"{}","steps":1,"guidance":0,"seed":3,"strength":0.5}}"#, data_url);
    let edit_body = json::parse_object(&body_json).unwrap();
    let out = image_api::run(&mut pipe, "tiny-sd", &edit_body, None, None, true, &mut store, "", None).unwrap();
    assert_eq!(out.list("data").unwrap().len(), 1);

    // streaming: progress, partial preview PNGs, completed events
    let captured = Rc::new(RefCell::new(Vec::new()));
    let mut events = CaptureEvents { events: captured.clone(), cancelled: false, cancel_on_send: false };
    let body = json::parse_object(r#"{"prompt":"a cat","size":"64x64","steps":3,"guidance":0,"seed":1,"stream":true}"#).unwrap();
    let out = image_api::run(&mut pipe, "tiny-sd", &body, None, None, false, &mut store, "", Some(&mut events)).unwrap();
    assert_eq!(out.list("data").unwrap().len(), 1);
    let evs = captured.borrow();
    assert!(evs.iter().any(|e| e.str("type", "") == "image_generation.progress"));
    assert!(evs.iter().any(|e| e.str("type", "") == "image_generation.partial_image"));
    let partial = evs.iter().find(|e| e.str("type", "") == "image_generation.partial_image").unwrap();
    let png = jllm_media::vision::image_decoder::data_url_bytes(&format!(
        "data:image/png;base64,{}",
        partial.str("b64_json", "")
    ))
    .unwrap();
    let prev = imaging::decode(&png).unwrap();
    assert!(prev.width <= 16 && prev.height <= 16);
    assert!(evs.iter().any(|e| e.str("type", "") == "image_generation.completed"));

    // cancelled at the first progress event during the step loop: the cancelled response has empty data
    let captured = Rc::new(RefCell::new(Vec::new()));
    let mut events = CaptureEvents { events: captured, cancelled: false, cancel_on_send: true };
    let body = json::parse_object(r#"{"prompt":"a cat","size":"64x64","steps":2,"guidance":0,"seed":1,"stream":true}"#).unwrap();
    let out = image_api::run(&mut pipe, "tiny-sd", &body, None, None, false, &mut store, "", Some(&mut events)).unwrap();
    assert!(out.bool("cancelled", false));
    assert_eq!(out.list("data").unwrap().len(), 0);

    // a bad multipart field for edits (the server layer turns text fields back into JSON values)
    let body = json::parse_object(r#"{"prompt":"x","size":"64x64","steps":1,"guidance":0,"seed":1,"upscale":9}"#).unwrap();
    let e: ApiException = image_api::run(&mut pipe, "tiny-sd", &body, Some(&init_png), None, false, &mut store, "", None).unwrap_err();
    assert_eq!(e.message, "upscale must be 1 to 4");
}

#[test]
fn image_models_load_and_image_cli_write_a_picture() {
    let Some(dir_path) = model_dir("tiny-sd") else {
        eprintln!("skipped: tiny-sd missing");
        return;
    };
    let out = std::env::temp_dir().join(format!("jllm-d4-cli-{}.png", std::process::id()));
    let _ = std::fs::remove_file(&out);
    let out_s = out.to_str().unwrap().to_string();
    let args: Vec<(&str, &str)> = vec![
        ("image.backend", "cpu"),
        ("image.precision", "f32"),
        ("image.vae-tile", "64"),
        ("image.vae-tile-overlap", "8"),
        ("prompt", "a cat"),
        ("image.steps", "1"),
        ("image.guidance", "0"),
        ("image.seed", "7"),
        ("image.scheduler", "euler"),
        ("image.width", "64"),
        ("image.height", "64"),
        ("image.count", "1"),
        ("image.out", &out_s),
        ("image.strength", "0.8"),
        ("image.negative", ""),
    ];
    let s = Settings::defaults().with(&args).unwrap();
    let hub = HuggingFaceHub::new().unwrap();
    let p = image_models::load(&s, &hub, dir_path.to_str().unwrap()).unwrap();
    assert_eq!(p.vae().tile_latents, 64);
    assert_eq!(p.vae().tile_overlap, 8);
    assert_eq!(p.defaults.steps, 25, "tiny-sd is not a turbo model");
    drop(p);
    jllm_media::diffusion::image_cli::run(&s, &hub, dir_path.to_str().unwrap()).unwrap();
    let img = imaging::decode(&std::fs::read(&out).unwrap()).unwrap();
    assert_eq!((img.width, img.height), (64, 64));
    let _ = std::fs::remove_file(&out);
    // an incomplete local folder is refused with the Java message (resolve only, no download)
    let tmp = std::env::temp_dir().join(format!("jllm-d4-incomplete-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let changed = Settings::defaults().with(&[("model.dir", tmp.to_str().unwrap())]).unwrap();
    let e = image_models::resolve(&changed, &hub, tmp.to_str().unwrap()).err().unwrap();
    assert!(e.to_string().contains("is not a complete diffusers folder"), "{e}");
    let _ = std::fs::remove_dir_all(&tmp);
}

fn base64_for_test(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in data.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        out.push(T[((n >> 18) & 63) as usize] as char);
        out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if c.len() > 1 { T[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if c.len() > 2 { T[(n & 63) as usize] as char } else { '=' });
    }
    out
}

// unused import guard (keeps Path/IndexMap available for future cases in this test file)
#[allow(dead_code)]
fn _types(_: &Path, _: &IndexMap<String, Value>) {}
