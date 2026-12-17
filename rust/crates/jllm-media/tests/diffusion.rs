//! D1-D3: Java / diffusers stage checks and ported `DiffusionTest` / `DiffusionCompare` / `VideoTest` CPU checks.
//!
//! Fixtures live in `rust/fixtures/media/diffusion/` (the tiny random pipelines and references of the Java tests,
//! copied from `src/test/resources/diffusion`). The `tiny-sdxl/unet` weights are 1,045,040 bytes (just over the 1 MB
//! commit guideline), so that one folder is read in place from the repository's test resources when present, like
//! `tests/whisper_cpu.rs` does for tiny Whisper; tests that need it skip when it is absent.

#![allow(clippy::needless_range_loop, clippy::excessive_precision)]

mod common;

use common::{dir, read};
use jllm_base::{json, json::Value};
use jllm_formats::Bytes;
use jllm_formats::safetensors::{DType, Tensor as StTensor};
use jllm_media::diffusion::{
    Act, ClipText, ClipTokenizer, Cond, CpuOps, Devices, Kind, MetalOpsConfig, Ops, Rng, Scheduler,
    SchedulerKind, UNet, UnigramTokenizer, Umt5Encoder, Vae,
};
use jllm_metal::OpenOptions;
use std::path::{Path, PathBuf};
use std::sync::MutexGuard;

fn repo_resource(rel: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../src/test/resources/diffusion")
        .join(rel)
}

fn fixture(rel: &str) -> PathBuf {
    dir("diffusion").join(rel)
}

fn repo_or_fixture(rel: &str) -> Option<PathBuf> {
    let f = fixture(rel);
    if f.is_dir() {
        return Some(f);
    }
    let r = repo_resource(rel);
    if r.is_dir() { Some(r) } else { None }
}

fn read_i32(name: &str) -> Vec<i32> {
    let b = read("diffusion", name);
    b.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_ref_f32(rel: &str) -> Vec<f32> {
    let p = fixture(rel);
    let b = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn ref_json(rel: &str) -> Value {
    let p = fixture(rel);
    json::parse(&std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).unwrap()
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

fn concat(a: &[i32], b: &[i32]) -> Vec<i32> {
    let mut o = a.to_vec();
    o.extend_from_slice(b);
    o
}

// ------------------------------------------------------------------ D2: tokenizers

#[test]
fn clip_tokenizer_equals_refs() {
    // SD 1.x / 2.x style tokenizer (pad = <|endoftext|>): ref-txt2img-euler
    let tok = ClipTokenizer::new(&fixture("repo/tiny-sd/tokenizer")).unwrap();
    let meta = ref_json("ref/ref-txt2img-euler/ref.json");
    let prompt = meta.str("prompt", "");
    let negative = meta.str("negative", "");
    let ids = read_i32("ref/ref-txt2img-euler/ids.i32");
    let mine = concat(&tok.encode(negative, tok.max_length), &tok.encode(prompt, tok.max_length));
    assert_eq!(mine, ids, "negative + prompt ids");
    for c in meta.list("tok_cases").unwrap() {
        let text = c.str("text", "");
        let want: Vec<i32> = c
            .list("ids")
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let got = tok.encode(text, tok.max_length);
        assert_eq!(got, want, "token case {:?}", text.chars().take(30).collect::<String>());
    }
    // SDXL tokenizer 2 (pad = "!") and OpenCLIP's non-normalised "!" token
    let tok2 = ClipTokenizer::new(&fixture("repo/tiny-sdxl/tokenizer_2")).unwrap();
    assert_eq!(tok2.pad, 33, "OpenCLIP pad token is !");
    let meta2 = ref_json("ref/ref-txt2img-dpm/ref.json");
    let prompt2 = meta2.str("prompt", "");
    let negative2 = meta2.str("negative", "");
    let ids2 = read_i32("ref/ref-txt2img-dpm/ids.i32");
    let mine2 = concat(&tok2.encode(negative2, tok2.max_length), &tok2.encode(prompt2, tok2.max_length));
    assert_eq!(mine2, ids2, "SDXL negative + prompt ids");
    for c in meta2.list("tok_cases").unwrap() {
        let text = c.str("text", "");
        let want: Vec<i32> = c
            .list("ids")
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let got = tok2.encode(text, tok2.max_length);
        assert_eq!(got, want, "SDXL token case {:?}", text.chars().take(30).collect::<String>());
    }
}

#[test]
fn unigram_tokenizer_equals_ref() {
    let p = fixture("repo/tiny-wan/tokenizer/tokenizer.json");
    if !p.is_file() {
        eprintln!("skipped: {} missing", p.display());
        return;
    }
    let tok = UnigramTokenizer::new(&p).unwrap();
    let meta = ref_json("ref/ref-wan-t5/ref.json");
    let mut checked = 0;
    for c in meta.list("cases").unwrap() {
        let text = c.str("text", "");
        let want: Vec<i32> = c
            .list("ids")
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        assert_eq!(tok.encode(text), want, "unigram case {text:?}");
        checked += 1;
    }
    assert!(checked >= 10);
    assert_eq!(tok.eos(), 1);
}

// ------------------------------------------------------------------ D2: text encoders

#[test]
fn clip_text_equals_diffusers() {
    let ops = CpuOps::with_threads(2);
    // SD 1.x style encoder (quick GELU), final norm
    let tok = ClipTokenizer::new(&fixture("repo/tiny-sd/tokenizer")).unwrap();
    let meta = ref_json("ref/ref-txt2img-euler/ref.json");
    let rows = vec![
        tok.encode(meta.str("negative", ""), tok.max_length),
        tok.encode(meta.str("prompt", ""), tok.max_length),
    ];
    let text = ClipText::new(&ops, &fixture("repo/tiny-sd/text_encoder")).unwrap();
    let out = text.encode(&rows, 0, true, false).unwrap();
    assert!(out.pooled.is_none());
    report("text", ops.download(&out.hidden).as_slice(), &read_ref_f32("ref/ref-txt2img-euler/text.f32"), 1e-5);

    // SDXL: two encoders, hidden_states[-2] without final norm, pooled EOS of the second
    let tok1 = ClipTokenizer::new(&fixture("repo/tiny-sdxl/tokenizer")).unwrap();
    let tok2 = ClipTokenizer::new(&fixture("repo/tiny-sdxl/tokenizer_2")).unwrap();
    let meta2 = ref_json("ref/ref-txt2img-dpm/ref.json");
    let rows1 = vec![
        tok1.encode(meta2.str("negative", ""), tok1.max_length),
        tok1.encode(meta2.str("prompt", ""), tok1.max_length),
    ];
    let rows2 = vec![
        tok2.encode(meta2.str("negative", ""), tok2.max_length),
        tok2.encode(meta2.str("prompt", ""), tok2.max_length),
    ];
    let t1 = ClipText::new(&ops, &fixture("repo/tiny-sdxl/text_encoder")).unwrap();
    let t2 = ClipText::new(&ops, &fixture("repo/tiny-sdxl/text_encoder_2")).unwrap();
    let a = t1.encode(&rows1, 1, false, false).unwrap();
    let b = t2.encode(&rows2, 1, false, true).unwrap();
    let enc = ops.concat(&a.hidden, &b.hidden).unwrap();
    report("text xl", ops.download(&enc).as_slice(), &read_ref_f32("ref/ref-txt2img-dpm/text.f32"), 1e-5);
    report("pooled", b.pooled.as_ref().unwrap(), &read_ref_f32("ref/ref-txt2img-dpm/pooled.f32"), 1e-5);
}

#[test]
fn umt5_equals_transformers() {
    let dir = fixture("repo/tiny-wan/text_encoder");
    if !dir.is_dir() {
        eprintln!("skipped: {} missing", dir.display());
        return;
    }
    let ids = read_i32("ref/ref-wan-t5/ids.i32");
    let want = read_ref_f32("ref/ref-wan-t5/emb.f32");
    let enc = Umt5Encoder::new(&dir, false).unwrap();
    let got = enc.encode(&ids).unwrap();
    report("umt5", &got, &want, 1e-5);
    // int8 weights: same shapes, within the Java WanTest 5e-2 limit
    let q8 = Umt5Encoder::new(&dir, true).unwrap();
    assert!(!q8.from_cache());
    let got_q = q8.encode(&ids).unwrap();
    report("umt5 q8", &got_q, &want, 5e-2);
}

// ------------------------------------------------------------------ D3: Rng and Scheduler

#[test]
fn rng_equals_numpy_twin_numbers() {
    use jllm_media::diffusion::Rng;
    let want = [1.3649922609329224f32, 0.14452122151851654, -0.39652398228645325, -0.22759631276130676, 0.0044985259883105755];
    let a = Rng::new(7).normal(5);
    for i in 0..5 {
        assert!((a[i] - want[i]).abs() < 1e-6, "first draw {i}: {} vs {}", a[i], want[i]);
    }
    let mut r = Rng::new(7);
    r.normal(5);
    let b = r.normal(4);
    let want2 = [1.2594330310821533f32, -0.5806130766868591, 1.0870434045791626, -1.7128889560699463];
    for i in 0..4 {
        assert!((b[i] - want2[i]).abs() < 1e-6, "after odd draw {i}: {} vs {}", b[i], want2[i]);
    }
    let c = Rng::new(-1).normal(3);
    let want3 = [0.4038981795310974f32, -0.24716992676258087, -1.5578114986419678];
    for i in 0..3 {
        assert!((c[i] - want3[i]).abs() < 1e-6, "negative seed {i}: {} vs {}", c[i], want3[i]);
    }
    let big = Rng::new(123).normal(200_000);
    let mean = big.iter().map(|&v| f64::from(v)).sum::<f64>() / big.len() as f64;
    let var = big.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / big.len() as f64;
    assert!(mean.abs() < 0.01 && (var - 1.0).abs() < 0.02, "mean {mean} var {var}");
}

#[test]
fn scheduler_ddim_and_names_match_video_test() {
    let cfg_text = r#"{"_class_name":"DDIMScheduler","beta_schedule":"linear","beta_start":0.00085,"beta_end":0.012,"timestep_spacing":"linspace","steps_offset":1,"clip_sample":false,"set_alpha_to_one":false}"#;
    let cfg = json::parse(cfg_text).unwrap();
    let mut s = Scheduler::new(&cfg, SchedulerKind::Ddim).unwrap();
    s.set_timesteps(4).unwrap();
    assert_eq!(s.steps(), 4);
    assert_eq!([s.timestep(0), s.timestep(1), s.timestep(2), s.timestep(3)], [999.0, 666.0, 333.0, 0.0]);
    s.set_timesteps(25).unwrap();
    assert_eq!([s.timestep(0), s.timestep(24), s.timestep(1), s.timestep(2)], [999.0, 0.0, 957.0, 916.0]);
    let mut lead = cfg.clone();
    if let Value::Object(m) = &mut lead {
        m.insert("timestep_spacing".into(), Value::Str("leading".into()));
    }
    let mut l = Scheduler::new(&lead, SchedulerKind::Ddim).unwrap();
    l.set_timesteps(4).unwrap();
    assert_eq!(l.timestep(0), 751.0);
    assert_eq!(l.timestep(3), 1.0);
    let x0 = [0.3f32, -0.7, 1.2];
    let noise = [0.5f32, 1.5, -0.2];
    s.set_timesteps(3).unwrap();
    let xt = s.add_noise(&x0, &noise, 0);
    let back = s.predict_original(&noise, 0, &xt);
    for i in 0..3 {
        assert!((back[i] - x0[i]).abs() < 1e-5, "DDIM roundtrip {i}: {} vs {}", back[i], x0[i]);
    }
    assert_eq!(SchedulerKind::parse("DDIM").unwrap(), SchedulerKind::Ddim);
}

#[test]
fn scheduler_euler_sigmas_match_sd_turbo() {
    let cfg = ref_json("repo/tiny-sd/scheduler/scheduler_config.json");
    let mut s = Scheduler::new(&cfg, SchedulerKind::Euler).unwrap();
    // 4 trailing steps of SD 1.x schedule: 999, 749, 499, 249
    let trailing = json::parse(r#"{"_class_name":"EulerDiscreteScheduler","beta_schedule":"scaled_linear","timestep_spacing":"trailing"}"#).unwrap();
    let mut t = Scheduler::new(&trailing, SchedulerKind::Euler).unwrap();
    t.set_timesteps(4).unwrap();
    assert_eq!([t.timestep(0), t.timestep(1), t.timestep(2), t.timestep(3)], [999.0, 749.0, 499.0, 249.0]);
    let want_sigmas = [14.6146f32, 4.0817, 1.6129, 0.6932, 0.0];
    for i in 0..5 {
        assert!((t.sigma(i) - want_sigmas[i]).abs() < 1e-3, "sigma {i}: {} vs {}", t.sigma(i), want_sigmas[i]);
    }
    // the real SD 1.x tiny config uses leading + steps_offset=1
    s.set_timesteps(3).unwrap();
    assert_eq!(s.steps(), 3);
    // midline sigma at t=499 from docs/22 §22.1: 1.6129
    let interp = Scheduler::new(
        &json::parse(r#"{"_class_name":"EulerDiscreteScheduler","beta_schedule":"scaled_linear","timestep_spacing":"linspace"}"#).unwrap(),
        SchedulerKind::Euler,
    )
    .unwrap();
    let mut l = interp;
    l.set_timesteps(1000).unwrap();
    // index 500 is timestep 499 (the timesteps run 999, 998, ... 0)
    assert_eq!(l.timestep(500), 499.0);
    assert!((l.sigma(500) - 1.6129).abs() < 1e-3, "sigma at 499 = {}", l.sigma(500));
}

// ------------------------------------------------------------------ D3: UNet and VAE

#[test]
fn unet_equals_diffusers() {
    let ops = CpuOps::with_threads(2);
    let meta = ref_json("ref/ref-txt2img-euler/ref.json");
    let lh = meta.num("height", 64) as usize / 8;
    let lw = meta.num("width", 64) as usize / 8;
    let t0 = meta.dbl("t0", 0.0) as f32;
    let text = read_ref_f32("ref/ref-txt2img-euler/text.f32");
    let enc = ops.upload(text, &[2, 77, 32]).unwrap();
    let unet_in = nchw_to_nhwc(&read_ref_f32("ref/ref-txt2img-euler/unet_in.f32"), 2, 4, lh, lw);
    let want = nchw_to_nhwc(&read_ref_f32("ref/ref-txt2img-euler/unet_out.f32"), 2, 4, lh, lw);
    let mut unet = UNet::new(&ops, &fixture("repo/tiny-sd/unet")).unwrap();
    let x = ops.upload(unet_in, &[2, lh, lw, 4]).unwrap();
    let out = unet.forward(&x, t0, &Cond { encoder: &enc, pooled: None, time_ids: None }, 1).unwrap();
    report("unet", ops.download(&out).as_slice(), &want, 1e-5);

    // SDXL text_time conditioning (the unet weights are read from the repository test resources)
    match repo_or_fixture("tiny-sdxl/unet") {
        Some(dir) => {
            let meta2 = ref_json("ref/ref-txt2img-dpm/ref.json");
            let h = meta2.num("height", 64) as usize / 8;
            let w = meta2.num("width", 64) as usize / 8;
            let t0 = meta2.dbl("t0", 0.0) as f32;
            let text2 = read_ref_f32("ref/ref-txt2img-dpm/text.f32");
            let enc2 = ops.upload(text2, &[2, 77, 80]).unwrap();
            let pooled = read_ref_f32("ref/ref-txt2img-dpm/pooled.f32");
            let time_ids = [64f32, 64.0, 0.0, 0.0, 64.0, 64.0, 64.0, 64.0, 0.0, 0.0, 64.0, 64.0];
            let uin = nchw_to_nhwc(&read_ref_f32("ref/ref-txt2img-dpm/unet_in.f32"), 2, 4, h, w);
            let want2 = nchw_to_nhwc(&read_ref_f32("ref/ref-txt2img-dpm/unet_out.f32"), 2, 4, h, w);
            let mut unet2 = UNet::new(&ops, &dir).unwrap();
            assert!(unet2.text_time);
            let x2 = ops.upload(uin, &[2, h, w, 4]).unwrap();
            let out2 = unet2
                .forward(&x2, t0, &Cond { encoder: &enc2, pooled: Some(&pooled), time_ids: Some(&time_ids) }, 1)
                .unwrap();
            report("unet xl", ops.download(&out2).as_slice(), &want2, 1e-5);
        }
        None => eprintln!("skipped SDXL UNet: tiny-sdxl/unet is missing"),
    }
}

#[test]
fn vae_decode_encode_equals_diffusers() {
    let ops = CpuOps::with_threads(2);
    let meta = ref_json("ref/ref-txt2img-euler/ref.json");
    let h = meta.num("height", 64) as usize;
    let w = meta.num("width", 64) as usize;
    let lh = h / 8;
    let lw = w / 8;
    let vae = Vae::new(&ops, &fixture("repo/tiny-sd/vae")).unwrap();
    assert_eq!(vae.scale, 8);
    assert_eq!(vae.latent_channels, 4);
    let mut z = nchw_to_nhwc(&read_ref_f32("ref/ref-txt2img-euler/vae_z.f32"), 1, 4, lh, lw);
    for v in &mut z {
        *v /= vae.scaling_factor;
    }
    let dec = vae.decode(&z, 1, lh, lw).unwrap();
    report("vae_decode", &dec, &read_ref_f32("ref/ref-txt2img-euler/vae_dec.f32"), 1e-5);
    let img = read_ref_f32("ref/ref-txt2img-euler/vae_img.f32");
    let p = vae.encode(&img, 1, h, w).unwrap();
    assert_eq!((p.h, p.w), (lh, lw));
    report("vae_mean", &p.mean, &nchw_to_nhwc(&read_ref_f32("ref/ref-txt2img-euler/vae_mean.f32"), 1, 4, lh, lw), 1e-5);
    report("vae_std", &p.std, &nchw_to_nhwc(&read_ref_f32("ref/ref-txt2img-euler/vae_std.f32"), 1, 4, lh, lw), 1e-5);
}

// ------------------------------------------------------------------ D3: DiffusionTest tiling check

#[test]
fn tiled_vae_decode_is_exact_for_a_per_pixel_function() {
    use jllm_media::diffusion::Rng;
    let ops = CpuOps::with_threads(2);
    let dir = fixture("repo/tiny-sd/vae");
    if !dir.is_dir() {
        eprintln!("skipped: {} missing", dir.display());
        return;
    }
    let mut vae = Vae::new(&ops, &dir).unwrap();
    vae.tile_latents = 6;
    vae.tile_overlap = 2;
    let pure = |tile: &[f32], b: usize, th: usize, tw: usize| -> jllm_base::Result<Vec<f32>> {
        let f = 8usize;
        let mut o = vec![0f32; b * th * f * tw * f * 3];
        for y in 0..th * f {
            for x in 0..tw * f {
                for k in 0..3 {
                    let src = ((y / f) * tw + x / f) * 4 + k;
                    let dst = ((y * tw * f + x) * 3) + k;
                    o[dst] = tile[src] * (1 + k) as f32 + (x % f) as f32 * 0.01f32;
                }
            }
        }
        Ok(o)
    };
    for (lh, lw) in [(12usize, 10usize), (9, 17), (6, 6), (30, 7)] {
        let z = Rng::new(5).normal(lh * lw * 4);
        let tiled = vae.decode_tiled(&z, 1, lh, lw, pure).unwrap();
        let whole = pure(&z, 1, lh, lw).unwrap();
        let d = diff(&tiled, &whole).0;
        assert!(d < 1e-5, "tiled {lh}x{lw}: max diff {d}");
    }
    // tiled encode: shape and finite values
    let lh = 12usize;
    let lw = 10usize;
    let mut img = Rng::new(6).normal(lh * 8 * lw * 8 * 3);
    for v in &mut img {
        *v = (-1f32).max(1f32.min(*v * 0.4f32));
    }
    let p = vae.encode(&img, 1, lh * 8, lw * 8).unwrap();
    assert_eq!(p.mean.len(), lh * lw * 4);
    assert_eq!(p.std.len(), lh * lw * 4);
    assert!(p.mean.iter().all(|v| v.is_finite()));
}

// ------------------------------------------------------------------ small unit checks of D1

#[test]
fn cpu_ops_scalar_references() {
    let ops = CpuOps::with_threads(2);
    // group norm worked example from docs/22 §22.3: 1 pixel? use 2 pixels, 4 channels, 2 groups
    let x = ops
        .upload(
            vec![1.0, 3.0, 10.0, 14.0, 3.0, 5.0, 12.0, 18.0],
            &[1, 2, 1, 4],
        )
        .unwrap();
    let g = ops.vector(vec![1.0; 4], &[4]).unwrap();
    let b = ops.vector(vec![0.0; 4], &[4]).unwrap();
    let y = ops.group_norm(&x, &g, &b, 2, 1e-5, false).unwrap();
    let r0 = 1f32 / (2f32 + 1e-5).sqrt();
    let want = [-2.0f32 * r0, 0.0, -1.1832153, 0.16903075, 0.0, 2.0 * r0, -0.50709224, 1.5212768];
    for (i, &w) in want.iter().enumerate() {
        assert!((y.data()[i] - w).abs() < 1e-5, "group norm {i}: {} vs {w}", y.data()[i]);
    }
    // conv2d as im2col + gemm against the direct formula
    let b = 1usize;
    let h = 4usize;
    let wd = 4usize;
    let ci = 3usize;
    let co = 5usize;
    let xin: Vec<f32> = (0..b * h * wd * ci).map(|i| ((i * 37 + 11) % 23) as f32 * 0.1 - 1.0).collect();
    let win: Vec<f32> = (0..co * ci * 3 * 3).map(|i| ((i * 19 + 3) % 29) as f32 * 0.05 - 0.7).collect();
    let bin: Vec<f32> = (0..co).map(|i| i as f32 * 0.1).collect();
    let chan: Vec<f32> = (0..b * co).map(|i| i as f32 * 0.01).collect();
    let x = ops.upload(xin.clone(), &[b, h, wd, ci]).unwrap();
    // checkpoint layout [Co, Ci, kh, kw]
    let wt = ops.matrix(win.clone(), Kind::Conv, &[co, ci, 3, 3]).unwrap();
    // weight()/matrix() does not transpose matrix(): CONV matrix expects final layout [Co,kh,kw,Ci]
    let mut final_w = vec![0f32; win.len()];
    for c in 0..co {
        for k in 0..ci {
            for y in 0..3 {
                for xx in 0..3 {
                    final_w[c * 9 * ci + (y * 3 + xx) * ci + k] = win[((c * ci + k) * 3 + y) * 3 + xx];
                }
            }
        }
    }
    let wt2 = ops.matrix(final_w, Kind::Conv, &[co, 3, 3, ci]).unwrap();
    let _ = wt;
    let bt = ops.vector(bin.clone(), &[co]).unwrap();
    let ct = ops.upload(chan.clone(), &[b, co]).unwrap();
    let y = ops
        .conv2d(&x, &wt2, Some(&bt), 2, 1, 1, 1, 1, Some(&ct), None)
        .unwrap();
    let (ho, wo) = ((h + 2 - 3) / 2 + 1, (wd + 2 - 3) / 2 + 1);
    assert_eq!(y.shape(), &[b, ho, wo, co]);
    for oy in 0..ho {
        for ox in 0..wo {
            for c in 0..co {
                let mut want = bin[c] + chan[c];
                for ky in 0..3 {
                    for kx in 0..3 {
                        let iy = oy as isize * 2 - 1 + ky as isize;
                        let ix = ox as isize * 2 - 1 + kx as isize;
                        if iy >= 0 && iy < h as isize && ix >= 0 && ix < wd as isize {
                            for k in 0..ci {
                                let xv = xin[((iy as usize) * wd + ix as usize) * ci + k];
                                let wv = win[((c * ci + k) * 3 + ky as usize) * 3 + kx as usize];
                                want += xv * wv;
                            }
                        }
                    }
                }
                let got = y.data()[((oy * wo + ox) * co) + c];
                assert!((got - want).abs() < 1e-4, "conv {oy},{ox},{c}: {got} vs {want}");
            }
        }
    }
    // linear + gelu + residual; geglu; attention causal vs scalar softmax
    let xl: Vec<f32> = (0..7 * 5).map(|i| ((i * 13 + 5) % 17) as f32 * 0.1 - 0.8).collect();
    let wl: Vec<f32> = (0..6 * 5).map(|i| ((i * 11 + 2) % 19) as f32 * 0.05 - 0.4).collect();
    let bl: Vec<f32> = (0..6).map(|i| i as f32 * 0.1).collect();
    let rl: Vec<f32> = (0..7 * 6).map(|i| i as f32 * 0.01).collect();
    let xt = ops.upload(xl.clone(), &[7, 5]).unwrap();
    let wt = ops.matrix(wl.clone(), Kind::Linear, &[6, 5]).unwrap();
    let btv = ops.vector(bl.clone(), &[6]).unwrap();
    let rt = ops.upload(rl.clone(), &[7, 6]).unwrap();
    let yl = ops.linear(&xt, &wt, Some(&btv), Some(&rt), Act::Gelu).unwrap();
    for r in 0..7 {
        for c in 0..6 {
            let mut s = 0f32;
            for k in 0..5 {
                s += xl[r * 5 + k] * wl[c * 5 + k];
            }
            let v = s + bl[c];
            let gelu = 0.5f32 * v * (1f32 + jllm_media::diffusion::cpu_ops::erf(v * std::f32::consts::FRAC_1_SQRT_2));
            let want = gelu + rl[r * 6 + c];
            let got = yl.data()[r * 6 + c];
            assert!((got - want).abs() < 1e-4, "linear {r},{c}: {got} vs {want}");
        }
    }
}

// ------------------------------------------------------------------ D1: every op against the Java 21 dump

fn val(seed: i64, i: usize, scale: f64) -> f32 {
    let x = ((i as i64).wrapping_mul(1_103_515_245).wrapping_add(seed * 12_345)) & 0x7fff_ffff;
    (((x % 2001) - 1000) as f64 / 1000.0 * scale) as f32
}

fn noise(seed: i64, n: usize, scale: f64) -> Vec<f32> {
    (0..n).map(|i| val(seed, i, scale)).collect()
}

fn st_tensor(data: &[f32], shape: &[usize]) -> StTensor {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StTensor::new(
        "t",
        DType::F32,
        shape.iter().map(|&d| d as i64).collect(),
        Bytes::from_vec(bytes),
    )
}

fn check_op(fix: &Value, name: &str, got: &[f32]) {
    let want: Vec<f32> = fix
        .get(name)
        .unwrap_or_else(|| panic!("ops_java.json has no case {name}"))
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect();
    assert_eq!(got.len(), want.len(), "{name}: length");
    let (max, mean, rf) = diff(got, &want);
    let rel = max / rf.max(1e-12);
    eprintln!("{name:<20} max {max:.3e} mean {mean:.3e} max|ref| {rf:.3e} rel {rel:.3e}");
    assert!(rel <= 1e-5, "{name}: relative max difference {rel:.3e} exceeds 1e-5");
}

#[test]
fn cpu_ops_match_the_java_dumps() {
    let p = fixture("ops_java.json");
    if !p.is_file() {
        eprintln!("skipped: {} missing", p.display());
        return;
    }
    let fix = json::parse(&std::fs::read_to_string(&p).unwrap()).unwrap();
    let ops = CpuOps::with_threads(2);
    let vweight = |seed: i64, n: usize, scale: f64| -> jllm_media::diffusion::Tensor {
        let d = noise(seed, n, scale);
        ops.weight(&st_tensor(&d, &[n]), Kind::Vector).unwrap()
    };
    // scalar activations
    {
        let xs = noise(100, 41, 2.0);
        let mut g = vec![0f32; 41];
        let mut r = vec![0f32; 41];
        let mut s = vec![0f32; 41];
        let mut q = vec![0f32; 41];
        let mut gt = vec![0f32; 41];
        for (i, &x) in xs.iter().enumerate() {
            g[i] = jllm_media::diffusion::cpu_ops::gelu(x);
            r[i] = jllm_media::diffusion::cpu_ops::erf(x);
            s[i] = jllm_media::diffusion::cpu_ops::silu(x);
            q[i] = x / (1f32 + (f64::from(-1.702f32 * x)).exp() as f32);
            let v = x;
            let v3 = v * v * v;
            let inner = 0.7978845608028654f32 * (v + 0.044715f32 * v3);
            gt[i] = 0.5f32 * v * (1f32 + f64::from(inner).tanh() as f32);
        }
        check_op(&fix, "gelu", &g);
        check_op(&fix, "erf", &r);
        check_op(&fix, "silu", &s);
        check_op(&fix, "quick_gelu", &q);
        check_op(&fix, "gelu_tanh", &gt);
    }
    // linear with bias, residual and every activation
    {
        let (m, k, n) = (5usize, 7usize, 6usize);
        let xin = noise(1, m * k, 1.0);
        let win = noise(2, n * k, 0.5);
        let bin = noise(3, n, 0.5);
        let rin = noise(4, m * n, 0.5);
        let x = ops.upload(xin, &[m, k]).unwrap();
        let w = ops.weight(&st_tensor(&win, &[n, k]), Kind::Linear).unwrap();
        let b = ops.weight(&st_tensor(&bin, &[n]), Kind::Vector).unwrap();
        let r = ops.upload(rin, &[m, n]).unwrap();
        for (name, act) in [
            ("linear_none", Act::None),
            ("linear_silu", Act::Silu),
            ("linear_gelu", Act::Gelu),
            ("linear_quick_gelu", Act::QuickGelu),
            ("linear_gelu_tanh", Act::GeluTanh),
        ] {
            let y = ops.linear(&x, &w, Some(&b), Some(&r), act).unwrap();
            check_op(&fix, name, &ops.download(&y));
        }
    }
    // convolutions: plain, strided/asymmetric, 1x1
    {
        let convs: [[usize; 11]; 3] = [
            [1, 4, 5, 3, 5, 3, 1, 1, 1, 1, 1],
            [2, 6, 5, 2, 4, 3, 2, 0, 1, 1, 0],
            [1, 3, 4, 5, 7, 1, 1, 0, 0, 0, 0],
        ];
        for (case, c) in convs.iter().enumerate() {
            let [b, h, wd, ci, co, ks, st, pt, pl, pb, pr] = *c;
            let xin = noise(10 + case as i64, b * h * wd * ci, 1.0);
            let win = noise(20 + case as i64, co * ci * ks * ks, 0.2);
            let bin = noise(30 + case as i64, co, 0.5);
            let ho = (h + pt + pb - ks) / st + 1;
            let wo = (wd + pl + pr - ks) / st + 1;
            let chan = noise(40 + case as i64, b * co, 0.5);
            let res = noise(50 + case as i64, b * ho * wo * co, 0.5);
            let x = ops.upload(xin, &[b, h, wd, ci]).unwrap();
            let wt = ops.weight(&st_tensor(&win, &[co, ci, ks, ks]), Kind::Conv).unwrap();
            let bt = ops.weight(&st_tensor(&bin, &[co]), Kind::Vector).unwrap();
            let ct = ops.upload(chan, &[b, co]).unwrap();
            let rt = ops.upload(res, &[b, ho, wo, co]).unwrap();
            let y = ops.conv2d(&x, &wt, Some(&bt), st, pt, pl, pb, pr, Some(&ct), Some(&rt)).unwrap();
            check_op(&fix, &format!("conv_{case}"), &ops.download(&y));
            if case == 0 {
                let y = ops.conv2d(&x, &wt, None, st, pt, pl, pb, pr, None, None).unwrap();
                check_op(&fix, "conv_nobias", &ops.download(&y));
            }
        }
    }
    // upsampleConv
    {
        let (b, h, wd, ci, co) = (1usize, 3usize, 4usize, 5usize, 6usize);
        let x = ops.upload(noise(60, b * h * wd * ci, 1.0), &[b, h, wd, ci]).unwrap();
        let w = ops.weight(&st_tensor(&noise(61, co * ci * 9, 0.2), &[co, ci, 3, 3]), Kind::Conv).unwrap();
        let bv = vweight(62, co, 0.5);
        let y = ops.upsample_conv(&x, &w, Some(&bv)).unwrap();
        check_op(&fix, "upsample_conv", &ops.download(&y));
    }
    // normalisation
    {
        let (b, h, wd, ch, gr) = (2usize, 3usize, 4usize, 8usize, 2usize);
        let x = ops.upload(noise(70, b * h * wd * ch, 1.5), &[b, h, wd, ch]).unwrap();
        let g = vweight(71, ch, 0.5);
        let be = vweight(72, ch, 0.5);
        let y = ops.group_norm(&x, &g, &be, gr, 1e-5, true).unwrap();
        check_op(&fix, "group_norm", &ops.download(&y));
        let y = ops.group_norm(&x, &g, &be, gr, 1e-5, false).unwrap();
        check_op(&fix, "group_norm_nosilu", &ops.download(&y));
        let xs = ops.upload(noise(73, 4 * 3 * 2 * 6, 1.5), &[4, 3, 2, 6]).unwrap();
        let gs = vweight(74, 6, 0.5);
        let bs = vweight(75, 6, 0.5);
        let y = ops.group_norm_samples(&xs, &gs, &bs, 3, 1e-5, false, 2).unwrap();
        check_op(&fix, "group_norm_samples", &ops.download(&y));
    }
    {
        let (rows, ch) = (6usize, 9usize);
        let x = ops.upload(noise(80, rows * ch, 2.0), &[rows, ch]).unwrap();
        let g = vweight(81, ch, 0.5);
        let be = vweight(82, ch, 0.5);
        let y = ops.layer_norm(&x, Some(&g), Some(&be), 1e-5).unwrap();
        check_op(&fix, "layer_norm", &ops.download(&y));
        let y = ops.layer_norm(&x, None, None, 1e-5).unwrap();
        check_op(&fix, "layer_norm_none", &ops.download(&y));
    }
    // attention
    {
        let (b, lq, lk, hs, hd) = (2usize, 5usize, 7usize, 2usize, 4usize);
        let dm = hs * hd;
        let q = ops.upload(noise(90, b * lq * dm, 1.0), &[b, lq, dm]).unwrap();
        let k = ops.upload(noise(91, b * lk * dm, 1.0), &[b, lk, dm]).unwrap();
        let v = ops.upload(noise(92, b * lk * dm, 1.0), &[b, lk, dm]).unwrap();
        let y = ops.attention(&q, &k, &v, hs, false).unwrap();
        check_op(&fix, "attention", &ops.download(&y));
        let cq = 6usize;
        let q2 = ops.upload(noise(93, cq * 15, 1.0), &[1, cq, 15]).unwrap();
        let k2 = ops.upload(noise(94, cq * 15, 1.0), &[1, cq, 15]).unwrap();
        let v2 = ops.upload(noise(95, cq * 15, 1.0), &[1, cq, 15]).unwrap();
        let y = ops.attention(&q2, &k2, &v2, 3, true).unwrap();
        check_op(&fix, "attention_causal", &ops.download(&y));
    }
    // elementwise and layout
    {
        let x = ops.upload(noise(110, 4 * 12, 1.5), &[4, 12]).unwrap();
        check_op(&fix, "geglu", &ops.download(&ops.geglu(&x).unwrap()));
        let a = ops.upload(noise(111, 4 * 12, 1.0), &[4, 12]).unwrap();
        let bb = ops.upload(noise(112, 4 * 12, 1.0), &[4, 12]).unwrap();
        check_op(&fix, "add", &ops.download(&ops.add(&a, &bb).unwrap()));
        check_op(&fix, "tensor_silu", &ops.download(&ops.silu(&a).unwrap()));
        let u = ops.upload(noise(113, 2 * 2 * 3 * 4, 1.5), &[2, 2, 3, 4]).unwrap();
        check_op(&fix, "upsample2x", &ops.download(&ops.upsample2x(&u).unwrap()));
        let ca = ops.upload(noise(114, 2 * 2 * 3 * 4, 1.0), &[2, 2, 3, 4]).unwrap();
        let cb = ops.upload(noise(115, 2 * 2 * 3 * 5, 1.0), &[2, 2, 3, 5]).unwrap();
        check_op(&fix, "concat", &ops.download(&ops.concat(&ca, &cb).unwrap()));
        let sw = ops.upload(noise(116, 2 * 5 * 7 * 3, 1.0), &[2, 5, 7, 3]).unwrap();
        check_op(&fix, "swap_axes", &ops.download(&ops.swap_axes(&sw, 2, 5, 7, &[2, 7, 5, 3]).unwrap()));
    }
    // transformer layers
    {
        let x = ops.upload(noise(120, 4 * 8, 2.0), &[4, 8]).unwrap();
        let g = vweight(121, 8, 0.5);
        check_op(&fix, "rms_norm", &ops.download(&ops.rms_norm(&x, Some(&g), 1e-6).unwrap()));
        check_op(&fix, "rms_norm_none", &ops.download(&ops.rms_norm(&x, None, 1e-6).unwrap()));
        let xr = ops.upload(noise(122, 4 * 8, 2.0), &[4, 8]).unwrap();
        let cos = vweight(123, 2 * 2, 1.0);
        let sin = vweight(124, 2 * 2, 1.0);
        check_op(&fix, "rope", &ops.download(&ops.rope(&xr, &cos, &sin, 2, 2).unwrap()));
        let xm = ops.upload(noise(125, 2 * 3 * 6, 1.5), &[2, 3, 6]).unwrap();
        let tp = ops.upload(noise(126, 2 * 20, 1.0), &[2, 20]).unwrap();
        let tab = vweight(127, 30, 1.0);
        check_op(&fix, "modulate", &ops.download(&ops.modulate(&xm, &tp, &tab, &[20, 0, 6, 12, 18], 2).unwrap()));
        let res = ops.upload(noise(128, 2 * 3 * 6, 1.0), &[2, 3, 6]).unwrap();
        let y = ops.upload(noise(129, 2 * 3 * 6, 1.0), &[2, 3, 6]).unwrap();
        check_op(&fix, "gated_add", &ops.download(&ops.gated_add(&res, &y, &tp, &tab, 24, 6, 10, 2).unwrap()));
        let fs = ops.upload(noise(130, 5 * 3, 1.0), &[5, 3]).unwrap();
        check_op(&fix, "frame_shift", &ops.download(&ops.frame_shift(&fs, 2).unwrap()));
        check_op(&fix, "frame_shift0", &ops.download(&ops.frame_shift(&fs, 0).unwrap()));
        check_op(&fix, "rows", &ops.download(&ops.rows(&fs, 1, 3).unwrap()));
        let sa = ops.upload(noise(131, 2 * 4, 1.0), &[2, 4]).unwrap();
        let sb = ops.upload(noise(132, 3 * 4, 1.0), &[3, 4]).unwrap();
        check_op(&fix, "stack", &ops.download(&ops.stack(&sa, &sb).unwrap()));
        let xa = ops.upload(noise(133, 5 * 4, 1.0), &[5, 4]).unwrap();
        let tbl = vweight(134, 3 * 4, 1.0);
        check_op(&fix, "add_rows", &ops.download(&ops.add_rows(&xa, &tbl, 3).unwrap()));
    }
    {
        let w = ops.matrix(noise(140, 6 * 5, 0.5), Kind::Linear, &[6, 5]).unwrap();
        let x = ops.upload(noise(141, 3 * 5, 1.0), &[3, 5]).unwrap();
        check_op(&fix, "matrix_linear", &ops.download(&ops.linear(&x, &w, None, None, Act::None).unwrap()));
    }
}

// ------------------------------------------------------------------ D2: UMT5 int8 cache (WanTest.textCache)

#[test]
fn umt5_cache_roundtrip() {
    let src = fixture("repo/tiny-wan/text_encoder");
    if !src.is_dir() {
        eprintln!("skipped: {} missing", src.display());
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    for f in ["config.json", "model.safetensors"] {
        std::fs::copy(src.join(f), dir.join(f)).unwrap();
    }
    let ids = [5i32, 17, 3, 99, 42, 1];
    let fresh = Umt5Encoder::new(dir, true).unwrap().encode(&ids).unwrap();
    assert!(!dir.join("jllm-q8.bin").exists() && !dir.join("jllm-q8.json").exists());
    {
        let e = Umt5Encoder::with_cache(dir, true, true).unwrap();
        assert!(!e.from_cache(), "first encoder quantizes and writes the cache");
        assert!(dir.join("jllm-q8.bin").is_file() && dir.join("jllm-q8.json").is_file());
        assert_eq!(e.encode(&ids).unwrap(), fresh);
    }
    {
        let e = Umt5Encoder::with_cache(dir, true, true).unwrap();
        assert!(e.from_cache(), "next encoder maps the int8 copy");
        assert_eq!(e.encode(&ids).unwrap(), fresh);
    }
    // a changed float file makes it quantize (and write) again
    let weights = dir.join("model.safetensors");
    let file = std::fs::File::options().write(true).open(&weights).unwrap();
    let t = std::time::SystemTime::now() + std::time::Duration::from_secs(5);
    file.set_modified(t).unwrap();
    drop(file);
    {
        let e = Umt5Encoder::with_cache(dir, true, true).unwrap();
        assert!(!e.from_cache(), "changed source mtime invalidates the cache");
        assert_eq!(e.encode(&ids).unwrap(), fresh);
    }
    {
        let e = Umt5Encoder::with_cache(dir, true, true).unwrap();
        assert!(e.from_cache());
    }
    // a truncated copy is not read
    let bin = dir.join("jllm-q8.bin");
    let len = std::fs::metadata(&bin).unwrap().len();
    let f = std::fs::OpenOptions::new().write(true).open(&bin).unwrap();
    f.set_len(len / 2).unwrap();
    drop(f);
    {
        let e = Umt5Encoder::with_cache(dir, true, true).unwrap();
        assert!(!e.from_cache(), "truncated cache is rejected");
        assert_eq!(e.encode(&ids).unwrap(), fresh);
    }
    // another index version
    std::fs::write(dir.join("jllm-q8.json"), "{\"version\": 0}").unwrap();
    assert!(!Umt5Encoder::with_cache(dir, true, true).unwrap().from_cache());
    assert!(!Umt5Encoder::with_cache(dir, false, true).unwrap().from_cache());
}

// ------------------------------------------------------------------ D3: UNet motion adapter (AnimateDiff)

fn bcfhw_to_bfhwc(a: &[f32], b: usize, c: usize, f: usize, hw: usize) -> Vec<f32> {
    let mut o = vec![0f32; a.len()];
    for n in 0..b {
        for ch in 0..c {
            for fr in 0..f {
                for p in 0..hw {
                    o[((n * f + fr) * hw + p) * c + ch] = a[((n * c + ch) * f + fr) * hw + p];
                }
            }
        }
    }
    o
}

#[test]
fn unet_motion_equals_diffusers() {
    let base = fixture("repo/tiny-sd/unet");
    let adapter = fixture("repo/tiny-motion-adapter");
    if !base.is_dir() || !adapter.is_dir() {
        eprintln!("skipped motion UNet: fixtures missing");
        return;
    }
    let ops = CpuOps::with_threads(2);
    let meta = ref_json("ref/ref-video-euler/ref.json");
    let w = meta.num("width", 64) as usize;
    let h = meta.num("height", 64) as usize;
    let nf = meta.num("frames", 4) as usize;
    let lh = h / 8;
    let lw = w / 8;
    let hw = lh * lw;
    let t0 = meta.dbl("t0", 0.0) as f32;
    let text = read_ref_f32("ref/ref-video-euler/text.f32");
    let cfg = meta.bool("cfg", true);
    let b = if cfg { 2 } else { 1 };
    let per = text.len() / b;
    let mut rep = vec![0f32; text.len() * nf];
    for i in 0..b {
        for f in 0..nf {
            rep[(i * nf + f) * per..(i * nf + f + 1) * per]
                .copy_from_slice(&text[i * per..(i + 1) * per]);
        }
    }
    let enc = ops.upload(rep, &[b * nf, 77, per / 77]).unwrap();
    let uin = bcfhw_to_bfhwc(&read_ref_f32("ref/ref-video-euler/unet_in.f32"), b, 4, nf, hw);
    let want = bcfhw_to_bfhwc(&read_ref_f32("ref/ref-video-euler/unet_out.f32"), b, 4, nf, hw);
    let x = ops.upload(uin, &[b * nf, lh, lw, 4]).unwrap();
    let mut unet = UNet::new(&ops, &base).unwrap();
    assert!(!unet.has_motion());
    let cond = Cond { encoder: &enc, pooled: None, time_ids: None };
    assert!(unet.forward(&x, t0, &cond, nf).is_err(), "frames > 1 needs a motion adapter");
    unet.attach_motion(&adapter).unwrap();
    assert!(unet.has_motion());
    assert_eq!(unet.motion_max_frames(), 8);
    assert!(unet.attach_motion(&adapter).is_err(), "a second adapter is refused");
    assert!(unet.forward(&x, t0, &cond, 9).is_err(), "too many frames is refused");
    let out = unet.forward(&x, t0, &cond, nf).unwrap();
    report("unet motion", ops.download(&out).as_slice(), &want, 1e-5);
}

#[test]
fn noise_refs_match_rng() {
    use jllm_media::diffusion::Rng;
    for (rel, seed) in [("ref/ref-txt2img-euler", 7i64), ("ref/ref-txt2img-dpm", 7)] {
        let meta = ref_json(&format!("{rel}/ref.json"));
        let lh = meta.num("height", 64) as usize / 8;
        let lw = meta.num("width", 64) as usize / 8;
        let got = Rng::new(seed).normal(4 * lh * lw);
        report("noise", &got, &read_ref_f32(&format!("{rel}/noise.f32")), 1e-6);
    }
}

// ------------------------------------------------------------------ D3: Java 21 RNG and scheduler dump

fn f32_list(v: &Value) -> Vec<f32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap() as f32)
        .collect()
}

#[test]
fn rng_and_scheduler_match_java_dump() {
    use jllm_media::diffusion::Rng;
    let p = fixture("java_misc.json");
    if !p.is_file() {
        eprintln!("skipped: {} missing", p.display());
        return;
    }
    let fix = json::parse(&std::fs::read_to_string(&p).unwrap()).unwrap();
    let rngf = fix.map("rng").unwrap();
    let cases = fix.list("scheduler").unwrap();
    assert!(cases.len() >= 15);
    // RNG cases
    let mut r = Rng::new(7);
    let a = r.normal(5);
    let want_a = f32_list(&rngf["seed7_first5"]);
    for i in 0..5 {
        assert!((a[i] - want_a[i]).abs() < 1e-6, "seed7 first {i}: {} vs {}", a[i], want_a[i]);
    }
    let b = r.normal(4);
    let want_b = f32_list(&rngf["seed7_next4"]);
    assert_eq!(b, want_b);
    assert_eq!(Rng::new(-1).normal(3), f32_list(&rngf["seed_neg1_3"]));
    assert_eq!(Rng::new(42).normal(8), f32_list(&rngf["seed42_8"]));
    let mut odd = Rng::new(13);
    let mut e = Vec::new();
    e.extend(odd.normal(1));
    e.extend(odd.normal(2));
    e.extend(odd.normal(3));
    assert_eq!(e, f32_list(&rngf["seed13_1_2_3"]));

    // Scheduler cases
    for c in cases {
        let name = c.str("name", "");
        let kind = SchedulerKind::parse(c.str("kind", "")).unwrap();
        let steps = c.num("steps", 0) as usize;
        let cfg = c.get("config").unwrap();
        let mut s = Scheduler::new(cfg, kind).unwrap();
        s.set_timesteps(steps).unwrap();
        let want_ts = f32_list(c.get("timesteps").unwrap());
        let want_sg = f32_list(c.get("sigmas").unwrap());
        let got_ts: Vec<f32> = (0..steps).map(|i| s.timestep(i)).collect();
        let got_sg: Vec<f32> = (0..=steps).map(|i| s.sigma(i)).collect();
        let close = |got: &[f32], want: &[f32], what: &str| {
            assert_eq!(got.len(), want.len(), "{name} {what}: length");
            let (max, _, rf) = diff(got, want);
            let rel = max / rf.max(1e-12);
            assert!(rel <= 1e-6, "{name} {what}: max {max:.3e} max|ref| {rf:.3e} rel {rel:.3e}");
        };
        close(&got_ts, &want_ts, "timesteps");
        close(&got_sg, &want_sg, "sigmas");
        let want_init = c.dbl("initNoiseSigma", 0.0) as f32;
        assert!((s.init_noise_sigma() - want_init).abs() <= 1e-6, "{name}: initNoiseSigma {} vs {want_init}", s.init_noise_sigma());
        let x = noise(200, 5, 1.0);
        let net = noise(201, 5, 1.0);
        let add_noise = noise(202, 5, 1.0);
        let scaled = s.scale_input(&x, 0);
        close(&scaled, &f32_list(c.get("scaleInput").unwrap()), "scaleInput");
        let noisy = s.add_noise(&x, &add_noise, 1.min(steps - 1));
        close(&noisy, &f32_list(c.get("addNoise").unwrap()), "addNoise");
        let x0 = s.predict_original(&net, 0, &x);
        close(&x0, &f32_list(c.get("predictOriginal").unwrap()), "predictOriginal");
        let want_steps = c.list("stepsOut").unwrap();
        let mut state = x.clone();
        for i in 0..steps {
            let out = noise(300 + i as i64, 5, 1.0);
            let noise_i = noise(400 + i as i64, 5, 1.0);
            state = s.step(&out, i, &state, || noise_i.clone());
            close(&state, &f32_list(&want_steps[i]), &format!("step {i}"));
        }
    }
}

#[test]
fn umt5_cache_matches_java_files() {
    let src = fixture("repo/tiny-wan/text_encoder");
    let jbin = fixture("umt5_java/jllm-q8.bin");
    let jidx = fixture("umt5_java/jllm-q8.json");
    if !src.is_dir() || !jbin.is_file() || !jidx.is_file() {
        eprintln!("skipped: UMT5 Java cache fixtures missing");
        return;
    }
    let index = json::parse(&std::fs::read_to_string(&jidx).unwrap()).unwrap();
    let modified = index.list("sources").unwrap()[0].num("modified", 0);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    for f in ["config.json", "model.safetensors"] {
        std::fs::copy(src.join(f), dir.join(f)).unwrap();
    }
    let mtime = std::time::UNIX_EPOCH + std::time::Duration::from_millis(modified as u64);
    std::fs::File::options()
        .write(true)
        .open(dir.join("model.safetensors"))
        .unwrap()
        .set_modified(mtime)
        .unwrap();
    let ids = [5i32, 17, 3, 99, 42, 1];
    let fresh = Umt5Encoder::new(dir, true).unwrap().encode(&ids).unwrap();
    // the Java-written cache opens on Rust and gives the same bits as fresh quantization
    std::fs::copy(&jbin, dir.join("jllm-q8.bin")).unwrap();
    std::fs::copy(&jidx, dir.join("jllm-q8.json")).unwrap();
    {
        let e = Umt5Encoder::with_cache(dir, true, true).unwrap();
        assert!(e.from_cache(), "Java-written int8 cache is accepted");
        assert_eq!(e.encode(&ids).unwrap(), fresh);
    }
    // Rust rewrites the same bytes
    std::fs::remove_file(dir.join("jllm-q8.bin")).unwrap();
    std::fs::remove_file(dir.join("jllm-q8.json")).unwrap();
    {
        let e = Umt5Encoder::with_cache(dir, true, true).unwrap();
        assert!(!e.from_cache());
        assert_eq!(e.encode(&ids).unwrap(), fresh);
    }
    assert_eq!(std::fs::read(dir.join("jllm-q8.bin")).unwrap(), std::fs::read(&jbin).unwrap(), "jllm-q8.bin bytes");
    assert_eq!(
        String::from_utf8(std::fs::read(dir.join("jllm-q8.json")).unwrap()).unwrap(),
        String::from_utf8(std::fs::read(&jidx).unwrap()).unwrap(),
        "jllm-q8.json bytes"
    );
}

// ------------------------------------------------------------------ D7: MetalOps and diffusion.metal

struct MetalDev {
    dev: Devices,
    _emu: Option<MutexGuard<'static, ()>>,
}

/// Opens a Metal device for the tests: the emulator when `JLLM_METAL_EMULATOR` selects it, else the real GPU on
/// macOS, falling back to the emulator library when present. Returns `None` (test skips) when neither is available.
fn open_metal(precision: &str, xl: bool) -> Option<MetalDev> {
    open_metal_with(precision, xl, MetalOpsConfig::from_env())
}

fn open_metal_with(precision: &str, xl: bool, cfg: MetalOpsConfig) -> Option<MetalDev> {
    let env_emu = std::env::var("JLLM_METAL_EMULATOR")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true"));
    if env_emu {
        let Some(lib) = jllm_metal::find_emulator_library() else {
            eprintln!("SKIP Metal checks: JLLM_METAL_EMULATOR is set but libjllm_metal_emu was not found \
                       (run scripts/build-metal-emu.sh and copy it to rust/fixtures/cache/metal-emu/)");
            return None;
        };
        let guard = jllm_metal::emu_lock();
        let opts = OpenOptions { emulator: Some(true), lib: Some(lib) };
        match Devices::open_with(&opts, &cfg, Some("metal"), Some(precision), xl) {
            Ok(dev) => {
                eprintln!("Metal device: {} (emulator)", dev.description());
                return Some(MetalDev { dev, _emu: Some(guard) });
            }
            Err(e) => {
                eprintln!("SKIP Metal checks: emulator failed to open: {e}");
                return None;
            }
        }
    }
    let hw = OpenOptions { emulator: Some(false), lib: None };
    if cfg!(target_os = "macos") || jllm_metal::metal::available(&hw) {
        match Devices::open_with(&hw, &cfg, Some("metal"), Some(precision), xl) {
            Ok(dev) => {
                eprintln!("Metal device: {}", dev.description());
                return Some(MetalDev { dev, _emu: None });
            }
            Err(e) => eprintln!("hardware Metal unavailable: {e}"),
        }
    }
    if let Some(lib) = jllm_metal::find_emulator_library() {
        let guard = jllm_metal::emu_lock();
        let opts = OpenOptions { emulator: Some(true), lib: Some(lib) };
        match Devices::open_with(&opts, &cfg, Some("metal"), Some(precision), xl) {
            Ok(dev) => {
                eprintln!("Metal device: {} (emulator)", dev.description());
                return Some(MetalDev { dev, _emu: Some(guard) });
            }
            Err(e) => {
                eprintln!("SKIP Metal checks: emulator failed to open: {e}");
                return None;
            }
        }
    }
    eprintln!("SKIP Metal checks: no Metal GPU and no libjllm_metal_emu (run scripts/build-metal-emu.sh)");
    None
}

fn rng_noise(seed: i64, n: usize, scale: f32) -> Vec<f32> {
    let mut v = Rng::new(seed).normal(n);
    for x in &mut v {
        *x *= scale;
    }
    v
}

fn check_ops_parity(name: &str, cpu: &[f32], gpu: &[f32], rel_tol: f64) {
    assert_eq!(cpu.len(), gpu.len(), "{name}: lengths differ");
    let (max, _mean, rf) = diff(gpu, cpu);
    let bound = rel_tol * rf.max(1.0);
    assert!(max <= bound, "{name}: max diff {max:.3e} exceeds {bound:.3e} (max|cpu| {rf:.3e}, tol {rel_tol:.1e})");
    eprintln!("{name:<46} max {max:.3e}  max|ref| {rf:.3e}  rel {:.3e} (limit {rel_tol:.1e})", max / rf.max(1e-12));
}

#[test]
fn diffusion_metal_params_match_shader() {
    // DiffusionTest.paramStructs / DiffusionParamsTest: every `struct ... Params` of diffusion.metal has the
    // layout list of DiffusionParams (`i`/`f`/`l` fields in order), and no struct is orphaned.
    let src = jllm_metal::shader::DIFFUSION;
    let mut shader: Vec<(String, String)> = Vec::new();
    let mut rest = src;
    while let Some(pos) = rest.find("struct ") {
        let after = &rest[pos + 7..];
        let Some(brace) = after.find('{') else { break };
        let name = after[..brace].trim();
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            rest = &after[brace + 1..];
            continue;
        }
        let body_start = pos + 7 + brace + 1;
        let Some(end) = rest[body_start..].find("};") else { break };
        let body = &rest[body_start..body_start + end];
        let mut kinds = String::new();
        for line in body.lines() {
            let code = line.split("//").next().unwrap_or("").trim().trim_end_matches(';').trim();
            let mut it = code.split_whitespace();
            if let (Some(ty), Some(_field)) = (it.next(), it.next()) {
                match ty {
                    "int" => kinds.push('i'),
                    "float" => kinds.push('f'),
                    "long" => kinds.push('l'),
                    _ => {}
                }
            }
        }
        shader.push((name.to_string(), kinds));
        rest = &rest[body_start + end + 2..];
    }
    let layouts = jllm_media::diffusion::metal_ops::diffusion_param_layouts();
    let mut bad = Vec::new();
    for p in &layouts {
        match shader.iter().find(|(n, _)| n == p.struct_name) {
            None => bad.push(format!("{} is not in diffusion.metal", p.struct_name)),
            Some((_, k)) if k != p.kinds => {
                bad.push(format!("{}: Java {} vs shader {k}", p.struct_name, p.kinds))
            }
            Some(_) => {}
        }
    }
    for (n, _) in &shader {
        if !layouts.iter().any(|p| p.struct_name == n) {
            bad.push(format!("struct {n} has no DiffusionParams layout"));
        }
    }
    assert!(bad.is_empty(), "diffusion.metal parameter structs match the layouts: {bad:?}");
    assert_eq!(layouts.len(), 8);
}

/// Port of `DiffusionTest.opsParity` and `VideoTest.opsParity`: every operation at the Java test shapes, CPU vs
/// Metal float32 (3e-5 relative, or absolute below 1) and float16 (1.5e-2).
#[test]
fn metal_ops_match_cpu() {
    for (precision, rel_tol) in [("f32", 3e-5), ("f16", 1.5e-2)] {
        let Some(mut mdev) = open_metal(precision, false) else { return };
        let g = mdev.dev.main();
        let cpu = CpuOps::with_threads(2);
        let tag = |name: &str| format!("{name} [{precision}]");

        // convolutions: plain, strided, asymmetric padding, 4 -> 8 channels (direct), 16 -> 3 (direct), 1x1
        let convs: [[usize; 9]; 6] = [
            [1, 20, 18, 32, 40, 3, 1, 1, 1],
            [2, 16, 16, 24, 70, 3, 2, 1, 1],
            [1, 16, 16, 16, 16, 3, 2, 0, 1],
            [1, 9, 11, 4, 8, 3, 1, 1, 1],
            [1, 12, 12, 16, 3, 3, 1, 1, 1],
            [1, 3, 4, 8, 7, 1, 1, 0, 0],
        ];
        for (ci_case, k) in convs.iter().enumerate() {
            let [b, h, w, ci, co, ks, st, pt, pb] = *k;
            let xin = rng_noise(1 + ci_case as i64, b * h * w * ci, 1.0);
            let win = rng_noise(11 + ci_case as i64, co * ci * ks * ks, 0.2);
            let bin = rng_noise(21 + ci_case as i64, co, 0.5);
            let ho = (h + pt + pb - ks) / st + 1;
            let wo = (w + pt + pb - ks) / st + 1;
            let chan = rng_noise(31 + ci_case as i64, b * co, 0.5);
            let res = rng_noise(41 + ci_case as i64, b * ho * wo * co, 0.5);
            let run = |ops: &dyn Ops| -> Vec<f32> {
                let x = ops.upload(xin.clone(), &[b, h, w, ci]).unwrap();
                let wt = ops.weight(&st_tensor(&win, &[co, ci, ks, ks]), Kind::Conv).unwrap();
                let bt = ops.weight(&st_tensor(&bin, &[co]), Kind::Vector).unwrap();
                let ct = ops.upload(chan.clone(), &[b, co]).unwrap();
                let rt = ops.upload(res.clone(), &[b, ho, wo, co]).unwrap();
                let y = ops.conv2d(&x, &wt, Some(&bt), st, pt, pt, pb, pb, Some(&ct), Some(&rt)).unwrap();
                ops.download(&y)
            };
            let c = run(&cpu);
            let d = run(g);
            check_ops_parity(
                &tag(&format!("conv b={b} {h}x{w} {ci}->{co} k={ks} s={st} pad={pt}/{pb}")),
                &c,
                &d,
                rel_tol,
            );
        }

        // linear with every activation + bias + residual, and geglu
        for (act_i, act) in [Act::None, Act::Silu, Act::Gelu, Act::QuickGelu, Act::GeluTanh].into_iter().enumerate() {
            let (m, k, n) = (37usize, 48usize, 70usize);
            let xin = rng_noise(50 + act_i as i64, m * k, 1.0);
            let win = rng_noise(60 + act_i as i64, n * k, 0.3);
            let bin = rng_noise(70 + act_i as i64, n, 0.3);
            let res = rng_noise(80 + act_i as i64, m * n, 1.0);
            let run = |ops: &dyn Ops| -> (Vec<f32>, Vec<f32>) {
                let x = ops.upload(xin.clone(), &[m, k]).unwrap();
                let w = ops.weight(&st_tensor(&win, &[n, k]), Kind::Linear).unwrap();
                let b = ops.weight(&st_tensor(&bin, &[n]), Kind::Vector).unwrap();
                let r = ops.upload(res.clone(), &[m, n]).unwrap();
                let y = ops.linear(&x, &w, Some(&b), Some(&r), act).unwrap();
                let lin = ops.download(&y);
                let ge = ops.download(&ops.geglu(&y).unwrap());
                (lin, ge)
            };
            let (c, cg) = run(&cpu);
            let (d, dg) = run(g);
            check_ops_parity(&tag(&format!("linear gelu+res act={act:?}")), &c, &d, rel_tol);
            check_ops_parity(&tag(&format!("geglu act={act:?}")), &cg, &dg, rel_tol);
        }

        // group norm: small (one threadgroup per group), large (three kernels, chunked), and over clip samples
        for (case, k) in [[2usize, 6, 6, 32, 8], [2, 48, 40, 64, 16], [1, 128, 100, 32, 32], [1, 1, 4097, 16, 2]].into_iter().enumerate() {
            let [b, h, w, ch, gr] = k;
            let xin = rng_noise(100 + case as i64, b * h * w * ch, 1.5);
            let gam = rng_noise(110 + case as i64, ch, 0.5);
            let bet = rng_noise(120 + case as i64, ch, 0.5);
            let run = |ops: &dyn Ops| -> Vec<f32> {
                let x = ops.upload(xin.clone(), &[b, h, w, ch]).unwrap();
                let g = ops.weight(&st_tensor(&gam, &[ch]), Kind::Vector).unwrap();
                let be = ops.weight(&st_tensor(&bet, &[ch]), Kind::Vector).unwrap();
                let y = ops.group_norm(&x, &g, &be, gr, 1e-5, true).unwrap();
                ops.download(&y)
            };
            let c = run(&cpu);
            let d = run(g);
            check_ops_parity(&tag(&format!("groupnorm {b}x{h}x{w} c={ch} g={gr}")), &c, &d, rel_tol);
        }
        for (case, k) in [[2usize, 3, 6, 6, 32, 8], [2, 8, 24, 20, 64, 16]].into_iter().enumerate() {
            let [b, f, h, w, ch, gr] = k;
            let xin = rng_noise(130 + case as i64, b * f * h * w * ch, 1.5);
            let gam = rng_noise(140 + case as i64, ch, 0.5);
            let bet = rng_noise(150 + case as i64, ch, 0.5);
            let run = |ops: &dyn Ops| -> Vec<f32> {
                let x = ops.upload(xin.clone(), &[b * f, h, w, ch]).unwrap();
                let g = ops.weight(&st_tensor(&gam, &[ch]), Kind::Vector).unwrap();
                let be = ops.weight(&st_tensor(&bet, &[ch]), Kind::Vector).unwrap();
                let y = ops.group_norm_samples(&x, &g, &be, gr, 1e-6, false, b).unwrap();
                ops.download(&y)
            };
            let c = run(&cpu);
            let d = run(g);
            check_ops_parity(&tag(&format!("groupnorm samples f={f} {h}x{w} c={ch} b={b}")), &c, &d, rel_tol);
        }

        // layer norm
        {
            let (rows, ch) = (21usize, 77usize);
            let xin = rng_noise(160, rows * ch, 2.0);
            let gam = rng_noise(161, ch, 0.5);
            let bet = rng_noise(162, ch, 0.5);
            let run = |ops: &dyn Ops| -> Vec<f32> {
                let x = ops.upload(xin.clone(), &[rows, ch]).unwrap();
                let g = ops.weight(&st_tensor(&gam, &[ch]), Kind::Vector).unwrap();
                let be = ops.weight(&st_tensor(&bet, &[ch]), Kind::Vector).unwrap();
                ops.download(&ops.layer_norm(&x, Some(&g), Some(&be), 1e-5).unwrap())
            };
            let c = run(&cpu);
            let d = run(g);
            check_ops_parity(&tag("layernorm"), &c, &d, rel_tol);
        }

        // attention: flash widths (64, 40, 32 causal, partial tiles) and the scores + softmax path (hd=100 and hd=104)
        let atts: [[usize; 6]; 5] = [
            [2, 5, 64, 100, 100, 0],
            [1, 8, 40, 64, 77, 0],
            [2, 4, 32, 77, 77, 1],
            [1, 2, 100, 30, 50, 0],
            [1, 2, 104, 7, 16, 0],
        ];
        for (case, k) in atts.into_iter().enumerate() {
            let [b, hs, hd, lq, lk, causal] = k;
            let dm = hs * hd;
            let qin = rng_noise(170 + case as i64, b * lq * dm, 1.0);
            let kin = rng_noise(180 + case as i64, b * lk * dm, 1.0);
            let vin = rng_noise(190 + case as i64, b * lk * dm, 1.0);
            let run = |ops: &dyn Ops| -> Vec<f32> {
                let q = ops.upload(qin.clone(), &[b, lq, dm]).unwrap();
                let kk = ops.upload(kin.clone(), &[b, lk, dm]).unwrap();
                let v = ops.upload(vin.clone(), &[b, lk, dm]).unwrap();
                let y = ops.attention(&q, &kk, &v, hs, causal != 0).unwrap();
                ops.download(&y)
            };
            let c = run(&cpu);
            let d = run(g);
            check_ops_parity(
                &tag(&format!("attention b={b} h={hs} hd={hd} lq={lq} lk={lk} causal={causal}")),
                &c,
                &d,
                rel_tol,
            );
        }

        // layout: upsample + convolution, concat, add + silu, swapAxes, addRows, frameShift, rows, stack
        {
            let xin = rng_noise(210, 2 * 7 * 9 * 16, 1.0);
            let win = rng_noise(211, 24 * 16 * 9, 0.2);
            let bin = rng_noise(212, 24, 0.5);
            let other = rng_noise(213, 2 * 7 * 9 * 8, 1.0);
            let run = |ops: &dyn Ops| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
                let x = ops.upload(xin.clone(), &[2, 7, 9, 16]).unwrap();
                let w = ops.weight(&st_tensor(&win, &[24, 16, 3, 3]), Kind::Conv).unwrap();
                let b = ops.weight(&st_tensor(&bin, &[24]), Kind::Vector).unwrap();
                let up = ops.download(&ops.upsample_conv(&x, &w, Some(&b)).unwrap());
                let ct = ops.concat(&x, &ops.upload(other.clone(), &[2, 7, 9, 8]).unwrap()).unwrap();
                let cat = ops.download(&ct);
                let mix = ops.download(&ops.silu(&ops.add(&ct, &ct).unwrap()).unwrap());
                (up, cat, mix)
            };
            let (cu, cc, cm) = run(&cpu);
            let (du, dc, dm) = run(g);
            check_ops_parity(&tag("upsample+conv"), &cu, &du, rel_tol);
            check_ops_parity(&tag("concat"), &cc, &dc, rel_tol);
            check_ops_parity(&tag("add+silu"), &cm, &dm, rel_tol);
        }
        for (case, (o, d1, d2, ch)) in [(2usize, 5usize, 7usize, 12usize), (1, 16, 64, 40), (3, 1, 9, 8)]
            .into_iter()
            .enumerate()
        {
            let xin = rng_noise(220 + case as i64, o * d1 * d2 * ch, 1.0);
            let run = |ops: &dyn Ops| -> Vec<f32> {
                let x = ops.upload(xin.clone(), &[o, d1, d2, ch]).unwrap();
                let y = ops.swap_axes(&x, o, d1, d2, &[o, d2, d1, ch]).unwrap();
                ops.download(&y)
            };
            check_ops_parity(&tag(&format!("swapAxes {o}x{d1}x{d2}x{ch}")), &run(&cpu), &run(g), rel_tol);
        }
        {
            let (rows, ch, period) = (70usize, 48usize, 16usize);
            let xin = rng_noise(230, rows * ch, 1.0);
            let tab = rng_noise(231, 32 * ch, 1.0);
            let run = |ops: &dyn Ops| -> Vec<f32> {
                let x = ops.upload(xin.clone(), &[rows, ch]).unwrap();
                let t = ops.vector(tab.clone(), &[32, ch]).unwrap();
                ops.download(&ops.add_rows(&x, &t, period).unwrap())
            };
            check_ops_parity(&tag("addRows"), &run(&cpu), &run(g), rel_tol);
        }
        {
            let xin = rng_noise(240, 4 * 8, 2.0);
            let gam = rng_noise(241, 8, 0.5);
            let run = |ops: &dyn Ops| -> (Vec<f32>, Vec<f32>) {
                let x = ops.upload(xin.clone(), &[4, 8]).unwrap();
                let gg = ops.weight(&st_tensor(&gam, &[8]), Kind::Vector).unwrap();
                let a = ops.download(&ops.rms_norm(&x, Some(&gg), 1e-6).unwrap());
                let b = ops.download(&ops.rms_norm(&x, None, 1e-6).unwrap());
                (a, b)
            };
            let (ca, cb) = run(&cpu);
            let (da, db) = run(g);
            check_ops_parity(&tag("rmsNorm"), &ca, &da, rel_tol);
            check_ops_parity(&tag("rmsNorm none"), &cb, &db, rel_tol);
        }
        {
            let xin = rng_noise(250, 4 * 8, 2.0);
            let cos = rng_noise(251, 2 * 2, 1.0);
            let sin = rng_noise(252, 2 * 2, 1.0);
            let run = |ops: &dyn Ops| -> Vec<f32> {
                let x = ops.upload(xin.clone(), &[4, 8]).unwrap();
                let c = ops.vector(cos.clone(), &[2, 2]).unwrap();
                let s = ops.vector(sin.clone(), &[2, 2]).unwrap();
                ops.download(&ops.rope(&x, &c, &s, 2, 2).unwrap())
            };
            check_ops_parity(&tag("rope"), &run(&cpu), &run(g), rel_tol);
        }
        {
            let xin = rng_noise(260, 2 * 3 * 6, 1.5);
            let tp = rng_noise(261, 2 * 20, 1.0);
            let tab = rng_noise(262, 30, 1.0);
            let xr = rng_noise(263, 2 * 3 * 6, 1.0);
            let yr = rng_noise(264, 2 * 3 * 6, 1.0);
            let run = |ops: &dyn Ops| -> (Vec<f32>, Vec<f32>) {
                let x = ops.upload(xin.clone(), &[2, 3, 6]).unwrap();
                let t = ops.upload(tp.clone(), &[2, 20]).unwrap();
                let tab = ops.vector(tab.clone(), &[30]).unwrap();
                let m = ops.download(&ops.modulate(&x, &t, &tab, &[20, 0, 6, 12, 18], 2).unwrap());
                let res = ops.upload(xr.clone(), &[2, 3, 6]).unwrap();
                let y = ops.upload(yr.clone(), &[2, 3, 6]).unwrap();
                let gadd = ops.download(&ops.gated_add(&res, &y, &t, &tab, 24, 6, 10, 2).unwrap());
                (m, gadd)
            };
            let (cm, cg) = run(&cpu);
            let (dm, dg) = run(g);
            check_ops_parity(&tag("modulate"), &cm, &dm, rel_tol);
            check_ops_parity(&tag("gatedAdd"), &cg, &dg, rel_tol);
        }
        {
            let xin = rng_noise(270, 5 * 3, 1.0);
            let run = |ops: &dyn Ops| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
                let x = ops.upload(xin.clone(), &[5, 3]).unwrap();
                let s2 = ops.download(&ops.frame_shift(&x, 2).unwrap());
                let s0 = ops.download(&ops.frame_shift(&x, 0).unwrap());
                let r = ops.download(&ops.rows(&x, 1, 3).unwrap());
                (s2, s0, r)
            };
            let (c2, c0, cr) = run(&cpu);
            let (d2, d0, dr) = run(g);
            check_ops_parity(&tag("frameShift 2"), &c2, &d2, rel_tol);
            check_ops_parity(&tag("frameShift 0"), &c0, &d0, rel_tol);
            check_ops_parity(&tag("rows"), &cr, &dr, rel_tol);
        }
        {
            let a = rng_noise(280, 2 * 4, 1.0);
            let b = rng_noise(281, 3 * 4, 1.0);
            let run = |ops: &dyn Ops| -> Vec<f32> {
                let x = ops.upload(a.clone(), &[2, 4]).unwrap();
                let y = ops.upload(b.clone(), &[3, 4]).unwrap();
                ops.download(&ops.stack(&x, &y).unwrap())
            };
            check_ops_parity(&tag("stack"), &run(&cpu), &run(g), rel_tol);
            let xa = rng_noise(282, 5 * 4, 1.0);
            let tab = rng_noise(283, 3 * 4, 1.0);
            let run = |ops: &dyn Ops| -> Vec<f32> {
                let x = ops.upload(xa.clone(), &[5, 4]).unwrap();
                let t = ops.vector(tab.clone(), &[3, 4]).unwrap();
                ops.download(&ops.add_rows(&x, &t, 3).unwrap())
            };
            check_ops_parity(&tag("addRows 3x4"), &run(&cpu), &run(g), rel_tol);
        }
        {
            let data = rng_noise(290, 6 * 5, 0.5);
            let xin = rng_noise(291, 3 * 5, 1.0);
            let run = |ops: &dyn Ops| -> Vec<f32> {
                let w = ops.matrix(data.clone(), Kind::Linear, &[6, 5]).unwrap();
                let x = ops.upload(xin.clone(), &[3, 5]).unwrap();
                ops.download(&ops.linear(&x, &w, None, None, Act::None).unwrap())
            };
            check_ops_parity(&tag("matrix linear"), &run(&cpu), &run(g), rel_tol);
        }
        mdev.dev.close();
    }
}

/// CPU = Metal images and stages on the committed tiny fixtures: text encoder, UNet, VAE decode (the decoded
/// picture) and encode. The limits are the Java `DiffusionTest` ones (`1e-5` relative in float32, `700x` that in
/// float16: `7e-3`), compared both to the diffusers reference files and to the CPU run.
#[test]
fn metal_images_match_cpu_on_tiny_fixtures() {
    for (precision, xl, limit) in [("f32", false, 1e-5), ("f16", false, 7e-3)] {
        let Some(mut mdev) = open_metal(precision, xl) else { return };
        let g = mdev.dev.main();
        let gv = mdev.dev.vae();
        let cpu = CpuOps::with_threads(2);
        let meta = ref_json("ref/ref-txt2img-euler/ref.json");
        let lh = meta.num("height", 64) as usize / 8;
        let lw = meta.num("width", 64) as usize / 8;
        let t0 = meta.dbl("t0", 0.0) as f32;

        // --- text encoder (SD 1.x style, final norm)
        let tok = ClipTokenizer::new(&fixture("repo/tiny-sd/tokenizer")).unwrap();
        let rows = vec![
            tok.encode(meta.str("negative", ""), tok.max_length),
            tok.encode(meta.str("prompt", ""), tok.max_length),
        ];
        let cpu_text = ClipText::new(&cpu, &fixture("repo/tiny-sd/text_encoder"))
            .unwrap()
            .encode(&rows, 0, true, false)
            .unwrap();
        let gpu_text = ClipText::new(g, &fixture("repo/tiny-sd/text_encoder"))
            .unwrap()
            .encode(&rows, 0, true, false)
            .unwrap();
        let cpu_text_v = cpu.download(&cpu_text.hidden);
        let gpu_text_v = g.download(&gpu_text.hidden);
        report(&format!("metal text {precision} vs cpu"), &gpu_text_v, &cpu_text_v, limit);
        report(
            &format!("metal text {precision} vs ref"),
            &gpu_text_v,
            &read_ref_f32("ref/ref-txt2img-euler/text.f32"),
            limit,
        );

        // --- UNet
        let mut cpu_unet = UNet::new(&cpu, &fixture("repo/tiny-sd/unet")).unwrap();
        let uin = nchw_to_nhwc(&read_ref_f32("ref/ref-txt2img-euler/unet_in.f32"), 2, 4, lh, lw);
        let want_unet = nchw_to_nhwc(&read_ref_f32("ref/ref-txt2img-euler/unet_out.f32"), 2, 4, lh, lw);
        let cpu_in = cpu.upload(uin.clone(), &[2, lh, lw, 4]).unwrap();
        let cpu_unet_v = cpu.download(
            &cpu_unet
                .forward(
                    &cpu_in,
                    t0,
                    &Cond { encoder: &cpu_text.hidden, pooled: None, time_ids: None },
                    1,
                )
                .unwrap(),
        );
        let mut gpu_unet = UNet::new(g, &fixture("repo/tiny-sd/unet")).unwrap();
        let gpu_in = g.upload(uin.clone(), &[2, lh, lw, 4]).unwrap();
        let gpu_unet_v = g.download(
            &gpu_unet
                .forward(
                    &gpu_in,
                    t0,
                    &Cond { encoder: &gpu_text.hidden, pooled: None, time_ids: None },
                    1,
                )
                .unwrap(),
        );
        report(&format!("metal unet {precision} vs cpu"), &gpu_unet_v, &cpu_unet_v, limit);
        report(&format!("metal unet {precision} vs ref"), &gpu_unet_v, &want_unet, limit);

        // --- VAE decode (a picture) and encode
        let cpu_vae = Vae::new(&cpu, &fixture("repo/tiny-sd/vae")).unwrap();
        let gpu_vae = Vae::new(gv, &fixture("repo/tiny-sd/vae")).unwrap();
        let mut z = nchw_to_nhwc(&read_ref_f32("ref/ref-txt2img-euler/vae_z.f32"), 1, 4, lh, lw);
        for v in &mut z {
            *v /= cpu_vae.scaling_factor;
        }
        let cpu_dec = cpu_vae.decode(&z, 1, lh, lw).unwrap();
        let gpu_dec = gpu_vae.decode(&z, 1, lh, lw).unwrap();
        let want_dec = read_ref_f32("ref/ref-txt2img-euler/vae_dec.f32");
        report(&format!("metal vae decode {precision} vs cpu"), &gpu_dec, &cpu_dec, limit);
        report(&format!("metal vae decode {precision} vs ref"), &gpu_dec, &want_dec, limit);
        if precision == "f16" {
            // DiffusionCompare's image PSNR (clamped [-1, 1] -> [0, 1]); float16 needs >= 55 dB on the picture.
            let mse = gpu_dec
                .iter()
                .zip(&want_dec)
                .map(|(&a, &b)| {
                    let x = (f64::from(a) / 2.0 + 0.5).clamp(0.0, 1.0);
                    let y = (f64::from(b) / 2.0 + 0.5).clamp(0.0, 1.0);
                    (x - y).powi(2)
                })
                .sum::<f64>()
                / gpu_dec.len() as f64;
            let psnr = if mse == 0.0 { 99.0 } else { 10.0 * (1.0 / mse).log10() };
            eprintln!("metal vae decode f16 image PSNR vs ref {psnr:.2} dB (need 55)");
            assert!(psnr >= 55.0, "metal vae decode f16 image PSNR {psnr:.2} dB < 55");
        }
        let img = read_ref_f32("ref/ref-txt2img-euler/vae_img.f32");
        let cpu_post = cpu_vae.encode(&img, 1, lh * 8, lw * 8).unwrap();
        let gpu_post = gpu_vae.encode(&img, 1, lh * 8, lw * 8).unwrap();
        let want_mean = nchw_to_nhwc(&read_ref_f32("ref/ref-txt2img-euler/vae_mean.f32"), 1, 4, lh, lw);
        let want_std = nchw_to_nhwc(&read_ref_f32("ref/ref-txt2img-euler/vae_std.f32"), 1, 4, lh, lw);
        report(&format!("metal vae mean {precision} vs cpu"), &gpu_post.mean, &cpu_post.mean, limit);
        report(&format!("metal vae mean {precision} vs ref"), &gpu_post.mean, &want_mean, limit);
        report(&format!("metal vae std {precision} vs cpu"), &gpu_post.std, &cpu_post.std, limit);
        report(&format!("metal vae std {precision} vs ref"), &gpu_post.std, &want_std, limit);
        // end the borrowed lifetimes of the Metal Ops before closing the device
        drop(gpu_vae);
        drop(gpu_unet);
        drop(gpu_text);
        mdev.dev.close();
    }
    // tiny-sdxl UNet (weights read in place from src/test/resources when present, as in the CPU test)
    if let Some(dir) = repo_or_fixture("tiny-sdxl/unet") {
        let meta = ref_json("ref/ref-txt2img-dpm/ref.json");
        let h = meta.num("height", 64) as usize;
        let w = meta.num("width", 64) as usize;
        let lh = h / 8;
        let lw = w / 8;
        let t0 = meta.dbl("t0", 0.0) as f32;
        let text = read_ref_f32("ref/ref-txt2img-dpm/text.f32");
        let pooled = read_ref_f32("ref/ref-txt2img-dpm/pooled.f32");
        let time_ids: Vec<f32> = [
            h as f32, w as f32, 0.0, 0.0, h as f32, w as f32,
            h as f32, w as f32, 0.0, 0.0, h as f32, w as f32,
        ]
        .to_vec();
        let uin = nchw_to_nhwc(&read_ref_f32("ref/ref-txt2img-dpm/unet_in.f32"), 2, 4, lh, lw);
        let want = nchw_to_nhwc(&read_ref_f32("ref/ref-txt2img-dpm/unet_out.f32"), 2, 4, lh, lw);
        let cpu = CpuOps::with_threads(2);
        let mut cpu_unet = UNet::new(&cpu, &dir).unwrap();
        let cpu_enc = cpu.upload(text.clone(), &[2, 77, 80]).unwrap();
        let cpu_in = cpu.upload(uin.clone(), &[2, lh, lw, 4]).unwrap();
        let cpu_out = cpu.download(
            &cpu_unet
                .forward(
                    &cpu_in,
                    t0,
                    &Cond { encoder: &cpu_enc, pooled: Some(&pooled), time_ids: Some(&time_ids) },
                    1,
                )
                .unwrap(),
        );
        for (precision, limit) in [("f32", 1e-5), ("f16", 7e-3)] {
            let Some(mut mdev) = open_metal(precision, true) else { return };
            let g = mdev.dev.main();
            let mut gpu_unet = UNet::new(g, &dir).unwrap();
            assert!(gpu_unet.text_time);
            let gpu_enc = g.upload(text.clone(), &[2, 77, 80]).unwrap();
            let gpu_in = g.upload(uin.clone(), &[2, lh, lw, 4]).unwrap();
            let gpu_out = g.download(
                &gpu_unet
                    .forward(
                        &gpu_in,
                        t0,
                        &Cond { encoder: &gpu_enc, pooled: Some(&pooled), time_ids: Some(&time_ids) },
                        1,
                    )
                    .unwrap(),
            );
            report(&format!("metal sdxl unet {precision} vs cpu"), &gpu_out, &cpu_out, limit);
            report(&format!("metal sdxl unet {precision} vs ref"), &gpu_out, &want, limit);
            // end the borrowed lifetime of the Metal Ops before closing the device
            drop(gpu_unet);
            mdev.dev.close();
        }
    } else {
        eprintln!("skipped Metal SDXL UNet: tiny-sdxl/unet is missing");
    }
}

/// Configuration switches (flash off, simple group norm, profiling) plus the F16 weight fast path and clear errors
/// for invalid shapes.
#[test]
fn metal_config_weights_and_errors() {
    use jllm_formats::halves::f32_to_f16;

    fn f16_tensor(data: &[f32], shape: &[usize]) -> StTensor {
        let mut bytes = Vec::with_capacity(data.len() * 2);
        for &v in data {
            bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        StTensor::new(
            "f16",
            DType::F16,
            shape.iter().map(|&d| d as i64).collect(),
            Bytes::from_vec(bytes),
        )
    }

    // CPU device selection checks
    let cpu_dev = Devices::open("cpu", "f32", false).unwrap();
    assert_eq!(cpu_dev.description(), "cpu float32");
    assert_eq!(cpu_dev.memory_bytes(), 0);

    // F16 weights (the raw-half linear fast path and conv transpose) on both storage types
    for (precision, rel_tol) in [("f32", 3e-5), ("f16", 1.5e-2)] {
        let Some(mut mdev) = open_metal(precision, false) else { return };
        let g = mdev.dev.main();
        let cpu = CpuOps::with_threads(2);
        // linear F16 weight
        let (m, k, n) = (3usize, 8usize, 5usize);
        let xin = rng_noise(301, m * k, 1.0);
        let win = rng_noise(302, n * k, 0.4);
        let run = |ops: &dyn Ops| -> Vec<f32> {
            let x = ops.upload(xin.clone(), &[m, k]).unwrap();
            let w = ops.weight(&f16_tensor(&win, &[n, k]), Kind::Linear).unwrap();
            ops.download(&ops.linear(&x, &w, None, None, Act::None).unwrap())
        };
        check_ops_parity(&format!("f16 linear weight [{precision}]"), &run(&cpu), &run(g), rel_tol);
        // conv F16 weight
        let (b, h, wd, ci, co) = (1usize, 5usize, 6usize, 8usize, 4usize);
        let xin = rng_noise(303, b * h * wd * ci, 1.0);
        let win = rng_noise(304, co * ci * 9, 0.3);
        let run = |ops: &dyn Ops| -> Vec<f32> {
            let x = ops.upload(xin.clone(), &[b, h, wd, ci]).unwrap();
            let w = ops.weight(&f16_tensor(&win, &[co, ci, 3, 3]), Kind::Conv).unwrap();
            ops.download(&ops.conv2d(&x, &w, None, 1, 1, 1, 1, 1, None, None).unwrap())
        };
        check_ops_parity(&format!("f16 conv weight [{precision}]"), &run(&cpu), &run(g), rel_tol);
        // vector weight from an F16 tensor is still stored as float32
        let rows = 6usize;
        let ch = 4usize;
        let period = 2usize;
        let xin = rng_noise(305, rows * ch, 1.0);
        let tab = rng_noise(306, period * ch, 1.0);
        let run = |ops: &dyn Ops| -> Vec<f32> {
            let x = ops.upload(xin.clone(), &[rows, ch]).unwrap();
            let t = ops.weight(&f16_tensor(&tab, &[period, ch]), Kind::Vector).unwrap();
            ops.download(&ops.add_rows(&x, &t, period).unwrap())
        };
        check_ops_parity(&format!("f16 vector weight [{precision}]"), &run(&cpu), &run(g), rel_tol);

        // invalid inputs return errors, never panic or launch an out-of-bounds kernel
        let x = g.upload(vec![0.0; 2 * 3], &[2, 3]).unwrap();
        let w42 = g.matrix(vec![0.0; 4 * 2], Kind::Linear, &[4, 2]).unwrap();
        assert!(g.linear(&x, &w42, None, None, Act::None).is_err(), "linear width mismatch");
        let wc = g.matrix(vec![0.0; 4 * 3 * 9], Kind::Conv, &[4, 3, 3, 3]).unwrap();
        assert!(
            g.conv2d(&x, &wc, None, 0, 1, 1, 1, 1, None, None).is_err(),
            "conv stride 0"
        );
        let xa = g.upload(vec![0.0; 4], &[2, 2]).unwrap();
        let xb = g.upload(vec![0.0; 6], &[2, 3]).unwrap();
        assert!(g.add(&xa, &xb).is_err(), "add shape mismatch");
        let g1 = g.weight(&st_tensor(&[1.0, 1.0], &[2]), Kind::Vector).unwrap();
        assert!(
            g.layer_norm(&x, Some(&g1), None, 1e-5).is_err(),
            "layerNorm needs both gamma and beta"
        );
        let g2 = g.weight(&st_tensor(&[1.0, 1.0, 1.0], &[3]), Kind::Vector).unwrap();
        let tp = g.upload(vec![0.0; 4], &[2, 2]).unwrap();
        assert!(
            g.modulate(&x, &tp, &g2, &[2, 0, 0, 0, 0], 2).is_err(),
            "modulate needs 5 spec entries and a fitting table"
        );
        let rows = g.rows(&x, 2, 1).err();
        assert!(rows.is_some(), "rows past the first dimension are rejected");
        let x1d_a = g.upload(vec![0.0; 2], &[2]).unwrap();
        let x1d_b = g.upload(vec![0.0; 3], &[3]).unwrap();
        assert!(g.stack(&x1d_a, &x1d_b).is_err(), "stack needs at least two dimensions");
        mdev.dev.close();
    }

    // flash = false forces the scores + softmax path; simple_norm = true forces one threadgroup per group; profile
    // reports per-kernel times and resets.
    let cfg = MetalOpsConfig {
        flash: false,
        profile: true,
        simple_norm: true,
        defines: String::new(),
    };
    let Some(mut mdev) = open_metal_with("f32", false, cfg) else { return };
    assert!(mdev.dev.profile_enabled());
    let g = mdev.dev.main();
    let cpu = CpuOps::with_threads(2);
    let (b, hs, hd, lq, lk) = (1usize, 2usize, 16usize, 5usize, 7usize);
    let dm = hs * hd;
    let qin = rng_noise(310, b * lq * dm, 1.0);
    let kin = rng_noise(311, b * lk * dm, 1.0);
    let vin = rng_noise(312, b * lk * dm, 1.0);
    let run = |ops: &dyn Ops| -> Vec<f32> {
        let q = ops.upload(qin.clone(), &[b, lq, dm]).unwrap();
        let k = ops.upload(kin.clone(), &[b, lk, dm]).unwrap();
        let v = ops.upload(vin.clone(), &[b, lk, dm]).unwrap();
        ops.download(&ops.attention(&q, &k, &v, hs, true).unwrap())
    };
    check_ops_parity("attention flash=false", &run(&cpu), &run(g), 3e-5);
    let rep = mdev.dev.profile_report();
    eprintln!("profile report:\n{rep}");
    assert!(rep.contains("df_softmax"), "profile report has the naive attention kernels: {rep}");
    assert!(rep.contains("calls"), "profile report format");
    mdev.dev.reset_profile();
    assert_eq!(mdev.dev.profile_report(), "");
    let (ch, rows) = (32usize, 4usize);
    let xin = rng_noise(313, rows * ch, 1.0);
    let gam = rng_noise(314, ch, 0.5);
    let bet = rng_noise(315, ch, 0.5);
    let run = |ops: &dyn Ops| -> Vec<f32> {
        let x = ops.upload(xin.clone(), &[rows, ch]).unwrap();
        let g = ops.weight(&st_tensor(&gam, &[ch]), Kind::Vector).unwrap();
        let b = ops.weight(&st_tensor(&bet, &[ch]), Kind::Vector).unwrap();
        ops.download(&ops.group_norm(&x, &g, &b, 4, 1e-5, true).unwrap())
    };
    check_ops_parity("groupnorm simpleNorm", &run(&cpu), &run(g), 3e-5);
    assert!(mdev.dev.memory_bytes() > 0);
    mdev.dev.close();
}
