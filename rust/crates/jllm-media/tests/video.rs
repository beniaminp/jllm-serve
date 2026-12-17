//! D6: `VideoPipeline`, `VideoEncoder` (GIF, WebP, MP4), `VideoApi`, `VideoStore`, `VideoModels`, `VideoCli` against
//! the Java 21 fixtures, the diffusers video references (`VideoTest` / `VideoCompare`) and the file-writer checks.

#![allow(clippy::needless_range_loop, clippy::excessive_precision)]

mod common;

use std::cell::{Cell, RefCell};
use std::io::{BufRead, BufReader, Cursor, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use common::video_webp;
use common::dir;
use indexmap::IndexMap;
use jllm_base::json::{self, Value};
use jllm_base::{Error, Settings};
use jllm_media::diffusion::image_api::Events;
use jllm_media::diffusion::imaging::{self, Image};
use jllm_media::diffusion::scheduler::{Kind as SchedulerKind, Scheduler};
use jllm_media::diffusion::unet::Cond;
use jllm_media::diffusion::video_api;
use jllm_media::diffusion::video_encoder::{self, Format};
use jllm_media::diffusion::video_models;
use jllm_media::diffusion::video_pipeline::{Listener, Request, VideoPipeline};
use jllm_media::diffusion::video_store::VideoStore;
use jllm_media::diffusion::{Devices, PipelineError, Rng};
use jllm_model::hub::{HuggingFaceHub, ProxyMode, RepoFile};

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
    let r = repo_resource(name);
    if r.is_dir() { Some(r) } else { None }
}

fn adapter_dir() -> Option<PathBuf> {
    let d = fixture("repo/tiny-motion-adapter");
    if d.join("diffusion_pytorch_model.safetensors").is_file() { Some(d) } else { None }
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

fn jround(x: f64) -> i64 {
    if x.is_nan() {
        return 0;
    }
    let f = x.floor();
    if x - f >= 0.5 { (f + 1.0) as i64 } else { f as i64 }
}

/// `VideoTest.sampleFrames`: a moving red disc over smooth gradients, optionally with `Rng(11)` noise.
fn sample_frames(w: usize, h: usize, n: usize, noisy: bool) -> Vec<Image> {
    let mut frames = Vec::new();
    let mut rng = Rng::new(11);
    for f in 0..n {
        let mut rgb = vec![0u8; w * h * 3];
        let nz = if noisy { Some(rng.normal(w * h)) } else { None };
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 3;
                let cx = w as f64 * (0.2 + 0.6 * f as f64 / n.saturating_sub(1).max(1) as f64);
                let disc = (x as f64 - cx) * (x as f64 - cx)
                    + (y as f64 - h as f64 * 0.5) * (y as f64 - h as f64 * 0.5)
                    < (h as f64 * 0.2) * (h as f64 * 0.2);
                let mut r = 0.5 + 0.5 * (x as f64 / w as f64 * 6.0 + f as f64 * 0.3).sin();
                let mut g = 0.5 + 0.5 * (y as f64 / h as f64 * 5.0).cos();
                let mut b = (x + y) as f64 / (w + h) as f64;
                if disc {
                    r = 0.9;
                    g = 0.2;
                    b = 0.1;
                }
                let nv = nz.as_ref().map_or(0.0, |v| f64::from(v[y * w + x]) * 0.04);
                rgb[o] = jround((r + nv) * 255.0).clamp(0, 255) as u8;
                rgb[o + 1] = jround((g + nv) * 255.0).clamp(0, 255) as u8;
                rgb[o + 2] = jround((b + nv) * 255.0).clamp(0, 255) as u8;
            }
        }
        frames.push(Image::new(w, h, rgb).unwrap());
    }
    frames
}

fn psnr_bytes(a: &[u8], b: &[u8]) -> f64 {
    let mut mse = 0f64;
    for i in 0..a.len() {
        let d = f64::from(a[i]) - f64::from(b[i]);
        mse += d * d;
    }
    mse /= a.len() as f64;
    if mse == 0.0 { 99.0 } else { 10.0 * (255.0 * 255.0 / mse).log10() }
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

fn report(stage: &str, got: &[f32], want: &[f32], limit: f64) -> f64 {
    let (max, mean, rf) = diff(got, want);
    let rel = max / rf.max(1e-12);
    eprintln!("{stage:<14} max {max:.3e} mean {mean:.3e} max|ref| {rf:.3e} rel {rel:.3e} (limit {limit:.0e})");
    assert!(rel <= limit, "{stage}: relative max difference {rel:.3e} exceeds {limit:.3e}");
    rel
}

fn psnr(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut mse = 0f64;
    for i in 0..got.len() {
        let x = f64::from((got[i] / 2.0 + 0.5).clamp(0.0, 1.0));
        let y = f64::from((want[i] / 2.0 + 0.5).clamp(0.0, 1.0));
        mse += (x - y) * (x - y);
    }
    mse /= got.len() as f64;
    if mse == 0.0 { 99.0 } else { 10.0 * (1.0 / mse).log10() }
}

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

fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in data.chunks(3) {
        let n = (u32::from(chunk[0]) << 16)
            | (u32::from(*chunk.get(1).unwrap_or(&0)) << 8)
            | u32::from(*chunk.get(2).unwrap_or(&0));
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { TABLE[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { TABLE[(n & 63) as usize] as char } else { '=' });
    }
    out
}

fn decode_data_url(url: &str) -> Vec<u8> {
    jllm_media::vision::image_decoder::data_url_bytes(url).unwrap()
}

// ------------------------------------------------------------------ scheduler (VideoTest.scheduler)

#[test]
fn scheduler_video_test() {
    let cfg = json::parse(
        r#"{"_class_name":"DDIMScheduler","beta_schedule":"linear","beta_start":0.00085,"beta_end":0.012,"timestep_spacing":"linspace","steps_offset":1,"clip_sample":false,"set_alpha_to_one":false}"#,
    )
    .unwrap();
    let mut s = Scheduler::new(&cfg, SchedulerKind::Ddim).unwrap();
    s.set_timesteps(4).unwrap();
    assert_eq!(s.steps(), 4);
    assert_eq!([s.timestep(0), s.timestep(1), s.timestep(2), s.timestep(3)], [999.0, 666.0, 333.0, 0.0]);
    s.set_timesteps(25).unwrap();
    assert_eq!(s.steps(), 25);
    assert_eq!([s.timestep(0), s.timestep(1), s.timestep(2), s.timestep(24)], [999.0, 957.0, 916.0, 0.0]);
    let mut lead: IndexMap<String, Value> = match &cfg {
        Value::Object(m) => m.clone(),
        _ => unreachable!(),
    };
    lead.insert("timestep_spacing".into(), Value::Str("leading".into()));
    let mut l = Scheduler::new(&Value::Object(lead), SchedulerKind::Ddim).unwrap();
    l.set_timesteps(4).unwrap();
    assert_eq!(l.timestep(0), 751.0);
    assert_eq!(l.timestep(3), 1.0);
    let x0 = [0.3f32, -0.7, 1.2];
    let noise = [0.5f32, 1.5, -0.2];
    let mut s3 = Scheduler::new(&cfg, SchedulerKind::Ddim).unwrap();
    s3.set_timesteps(3).unwrap();
    let xt = s3.add_noise(&x0, &noise, 0);
    let back = s3.predict_original(&noise, 0, &xt);
    for i in 0..3 {
        assert!((back[i] - x0[i]).abs() < 1e-5);
    }
    assert_eq!(SchedulerKind::parse("DDIM").unwrap(), SchedulerKind::Ddim);
}

// ------------------------------------------------------------------ encoders (VideoTest.encoders)

#[test]
fn encoders_match_java_bytes_and_roundtrip() {
    let index = common::json_file("diffusion", "video_java/index.json");
    let cases = index.as_array().unwrap();
    assert!(cases.len() >= 18);
    let mut checked_webp = 0;
    let mut checked_gif = 0;
    for c in cases {
        let name = c.str("name", "");
        let fmt = c.str("format", "");
        let w = c.num("w", 0) as usize;
        let h = c.num("h", 0) as usize;
        let n = c.num("frames", 0) as usize;
        let fps = c.dbl("fps", 8.0);
        let noisy = c.bool("noisy", false);
        let frames = sample_frames(w, h, n, noisy);
        let want = std::fs::read(fixture("video_java").join(name)).unwrap();
        if fmt == "webp" {
            let bytes = video_encoder::webp(&frames, fps).unwrap();
            assert_eq!(bytes.len(), want.len(), "{name}: length {} vs {}", bytes.len(), want.len());
            assert_eq!(bytes, want, "{name}: WebP bytes differ from Java");
            let back = video_webp::parse_webp(&bytes).unwrap();
            assert_eq!(back.len(), frames.len(), "{name}: frame count");
            let mut total = 0i64;
            for (i, fr) in back.iter().enumerate() {
                assert_eq!((fr.width, fr.height), (w, h), "{name}: size");
                assert_eq!(fr.rgb, frames[i].rgb, "{name}: frame {i} pixels");
                if frames.len() == 1 {
                    assert_eq!(fr.duration_ms, 0);
                } else {
                    let want_d = i64::from(video_encoder::delay(i, fps, 1000).max(1));
                    assert_eq!(fr.duration_ms, want_d, "{name}: frame {i} duration");
                }
                total += fr.duration_ms;
            }
            if frames.len() > 1 {
                let want_total: i64 = (0..frames.len())
                    .map(|i| i64::from(video_encoder::delay(i, fps, 1000).max(1)))
                    .sum();
                assert_eq!(total, want_total, "{name}: durations add up");
            }
            if frames.len() == 4 && fps == 8.0 {
                assert_eq!(total, 500, "{name}: 4 frames at 8 fps = 500 ms");
            }
            checked_webp += 1;
        } else {
            let bytes = video_encoder::gif(&frames, fps).unwrap();
            assert_eq!(bytes.len(), want.len(), "{name}: length {} vs {}", bytes.len(), want.len());
            assert_eq!(bytes, want, "{name}: GIF bytes differ from Java");
            assert_eq!(&bytes[..6], b"GIF89a");
            assert_eq!(*bytes.last().unwrap(), 0x3B);
            let mut opts = gif::DecodeOptions::new();
            opts.set_color_output(gif::ColorOutput::RGBA);
            let mut dec = opts.read_info(Cursor::new(&bytes)).unwrap();
            let kept = video_encoder::gif_timing(n, fps);
            let mut decoded = Vec::new();
            let mut delays = Vec::new();
            while let Some(frame) = dec.read_next_frame().unwrap() {
                delays.push(i64::from(frame.delay));
                let mut rgb = Vec::with_capacity(w * h * 3);
                for p in frame.buffer.chunks_exact(4) {
                    rgb.extend_from_slice(&p[..3]);
                }
                decoded.push(rgb);
            }
            assert_eq!(decoded.len(), kept.len(), "{name}: decoded frame count");
            assert_eq!(delays, kept.iter().map(|&(_, d)| i64::from(d)).collect::<Vec<_>>(), "{name}: delays");
            let mut worst = 99.0f64;
            for (j, (idx, _)) in kept.iter().enumerate() {
                worst = worst.min(psnr_bytes(&decoded[j], &frames[*idx].rgb));
            }
            if name == "gif_64x48_smooth_5f_8fps.gif" {
                assert!(worst > 25.0, "GIF frames close to originals: worst PSNR {worst:.1} dB");
            }
            checked_gif += 1;
        }
    }
    assert!(checked_webp >= 11, "checked {checked_webp} WebP fixtures");
    assert!(checked_gif >= 8, "checked {checked_gif} GIF fixtures");

    // VideoTest's standalone checks
    let one = sample_frames(40, 30, 1, true);
    let still = video_webp::parse_webp(&video_encoder::webp(&one, 8.0).unwrap()).unwrap();
    assert_eq!(still.len(), 1);
    assert_eq!(still[0].rgb, one[0].rgb);
    let big = sample_frames(256, 192, 2, false);
    let big_webp = video_encoder::webp(&big, 8.0).unwrap();
    let big_back = video_webp::parse_webp(&big_webp).unwrap();
    assert_eq!(big_back[1].rgb, big[1].rgb);
    assert!(
        big_webp.len() < 256 * 192 * 3 * 2 / 4,
        "smooth 256x192 under a quarter raw: {} of {}",
        big_webp.len(),
        256 * 192 * 3 * 2
    );

    // delays up to 50 fps keep every frame with exact-total delays
    for fps in [1.0, 7.5, 8.0, 12.0, 16.0, 24.0, 25.0, 30.0, 33.3, 49.9, 50.0] {
        let t = video_encoder::gif_timing(40, fps);
        assert_eq!(t.len(), 40, "fps {fps}");
        for (i, &(idx, d)) in t.iter().enumerate() {
            assert_eq!((idx, d), (i, video_encoder::delay(i, fps, 100)), "fps {fps} frame {i}");
        }
    }
    // above 50 fps: delays at least 2 cs, frames in order, total = the clip's length
    for fps in [50.1, 55.0, 60.0, 75.0, 99.0, 100.0, 144.0, 240.0] {
        for n in [1usize, 2, 3, 7, 16, 61] {
            let t = video_encoder::gif_timing(n, fps);
            let mut total = 0i64;
            for (j, &(idx, d)) in t.iter().enumerate() {
                assert!(d >= 2, "fps {fps} n {n}: delay {d}");
                assert!(if j == 0 { idx == 0 } else { idx > t[j - 1].0 }, "fps {fps} n {n}: order");
                assert!(idx < n);
                total += i64::from(d);
            }
            let want_total = 2i64.max(jround(n as f64 * 100.0 / fps));
            assert_eq!(total, want_total, "fps {fps} n {n}");
        }
    }
    let quick = sample_frames(32, 24, 12, false);
    let quick_gif = video_encoder::gif(&quick, 60.0).unwrap();
    let mut opts = gif::DecodeOptions::new();
    opts.set_color_output(gif::ColorOutput::RGBA);
    let mut dec = opts.read_info(Cursor::new(&quick_gif)).unwrap();
    let mut d = Vec::new();
    while let Some(fr) = dec.read_next_frame().unwrap() {
        d.push(fr.delay);
    }
    assert_eq!(d, vec![2, 3, 2, 3, 2, 3, 2, 3], "12 frames at 60 fps keep 8");

    // format names and MP4 error
    assert_eq!(Format::parse(Some("auto"), true).unwrap(), Format::Mp4);
    assert_eq!(Format::parse(Some("auto"), false).unwrap(), Format::Webp);
    assert_eq!(Format::parse(None, false).unwrap(), Format::Webp);
    assert_eq!(Format::parse(Some("GIF"), false).unwrap(), Format::Gif);
    assert_eq!(Format::parse(Some(" h264 "), false).unwrap(), Format::Mp4);
    assert_eq!(Format::parse(Some("awebp"), true).unwrap(), Format::Webp);
    assert_eq!(
        Format::parse(Some("avi"), true).unwrap_err().to_string(),
        "unknown video format 'avi' (mp4, webp, gif, auto)"
    );
    assert_eq!(Format::Mp4.ext(), "mp4");
    assert_eq!(Format::Mp4.mime(), "video/mp4");
    assert_eq!(Format::Gif.mime(), "image/gif");
    let e = video_encoder::mp4(&quick, 8.0, None).unwrap_err();
    assert_eq!(
        e.to_string(),
        "MP4 output needs ffmpeg: install it (video.ffmpeg=auto finds it on the PATH) or use webp / gif"
    );
    let e = video_encoder::encode(&[], 8.0, Format::Gif, None).unwrap_err();
    assert_eq!(e.to_string(), "no frames");
    let e = video_encoder::encode(&quick, 0.0, Format::Gif, None).unwrap_err();
    assert_eq!(e.to_string(), "fps must be above 0 and at most 240");
    let e = video_encoder::encode(&quick, 241.0, Format::Gif, None).unwrap_err();
    assert_eq!(e.to_string(), "fps must be above 0 and at most 240");
    let e = video_encoder::encode(&quick, f64::NAN, Format::Gif, None).unwrap_err();
    assert_eq!(e.to_string(), "fps must be above 0 and at most 240");
    let mixed = vec![
        Image::new(2, 2, vec![0; 12]).unwrap(),
        Image::new(3, 2, vec![0; 18]).unwrap(),
    ];
    let e = video_encoder::encode(&mixed, 8.0, Format::Webp, None).unwrap_err();
    assert_eq!(e.to_string(), "all frames must have the same size");
    assert_eq!(video_encoder::resolve_ffmpeg(Some("off")), None);
    assert_eq!(video_encoder::resolve_ffmpeg(Some("  off ")), None);
    assert_eq!(video_encoder::resolve_ffmpeg(Some("/no/such/ffmpeg-binary")), None);
    if let Some(ff) = video_encoder::resolve_ffmpeg(Some("auto")) {
        let clip = sample_frames(64, 48, 6, false);
        let mp4 = video_encoder::mp4(&clip, 8.0, Some(&ff)).unwrap();
        assert!(mp4.len() > 100 && &mp4[4..8] == b"ftyp", "MP4 starts with an ftyp box ({} bytes)", mp4.len());
        let same = video_encoder::encode(&clip, 8.0, Format::Mp4, Some(&ff)).unwrap();
        assert_eq!(same.len(), mp4.len());
        // a bad executable is an IOException (not "ffmpeg missing")
        let e = video_encoder::mp4(&clip, 8.0, Some("/no/such/ffmpeg-binary")).unwrap_err();
        assert!(matches!(e, Error::Io(_)), "{e}");
    } else {
        eprintln!("skip MP4 check: no ffmpeg");
    }
}

// ------------------------------------------------------------------ VideoCompare (CPU f32)

#[test]
fn video_pipeline_equals_diffusers_stages() {
    let Some(base) = model_dir("tiny-sd") else {
        eprintln!("skipped: tiny-sd missing");
        return;
    };
    let Some(adapter) = adapter_dir() else {
        eprintln!("skipped: tiny-motion-adapter missing");
        return;
    };
    let dev = Devices::cpu();
    let mut pipe = VideoPipeline::new(&base, &adapter, dev).unwrap();
    let ops_arc = pipe.base().devices().main_arc();
    assert_eq!(pipe.size_multiple(), 32);
    assert_eq!(pipe.max_frames(), 8);
    assert_eq!(
        pipe.description(),
        "AnimateDiff on StableDiffusionPipeline, motion adapter tiny-motion-adapter, cpu float32"
    );
    assert_eq!(
        json::write(&pipe.info()),
        r#"{"steps":25,"guidance":7.5,"size":512,"frames":8,"fps":8,"scheduler":"ddim","max_frames":8}"#
    );
    assert_eq!(
        pipe.defaults,
        jllm_media::diffusion::VideoDefaults {
            frames: 8,
            fps: 8,
            steps: 25,
            guidance: 7.5,
            size: 512,
            scheduler: "ddim".into()
        }
    );
    assert!(pipe.weight_bytes() > 500_000);
    assert_eq!(pipe.memory_bytes(), 0);
    // D7: the Metal diffusers backend is available when a GPU/emulator exists, otherwise a clear message
    match Devices::open("metal", "f32", false) {
        Ok(mut d) => {
            assert!(d.description().to_lowercase().contains("metal"), "{}", d.description());
            d.close();
        }
        Err(e) => assert!(e.to_string().contains("the Metal backend is not available on this machine"), "{e}"),
    }

    for name in ["ref-video-ddim", "ref-video-euler", "ref-video-dpmpp_2m"] {
        let refdir = format!("ref/{name}");
        if !fixture(&refdir).is_dir() {
            eprintln!("skipped: {refdir} missing");
            continue;
        }
        let meta = ref_json(&format!("{refdir}/ref.json"));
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
        let t0 = meta.dbl("t0", 0.0) as f32;

        if fixture(&format!("{refdir}/noise.f32")).is_file() {
            let got = Rng::new(seed).normal(4 * nf * hw);
            let want = read_ref_f32(&format!("{refdir}/noise.f32"));
            report("noise", &got, &want, 1e-6);
        }
        if fixture(&format!("{refdir}/unet_out.f32")).is_file() {
            let b = if cfg { 2 } else { 1 };
            let uin = bcfhw_to_bfhwc(&read_ref_f32(&format!("{refdir}/unet_in.f32")), b, 4, nf, hw);
            let want_out = bcfhw_to_bfhwc(&read_ref_f32(&format!("{refdir}/unet_out.f32")), b, 4, nf, hw);
            let text = read_ref_f32(&format!("{refdir}/text.f32"));
            let per = text.len() / b;
            let mut rep = vec![0f32; text.len() * nf];
            for i in 0..b {
                for fr in 0..nf {
                    let dst = (i * nf + fr) * per;
                    rep[dst..dst + per].copy_from_slice(&text[i * per..(i + 1) * per]);
                }
            }
            let ops: &dyn jllm_media::diffusion::Ops = ops_arc.as_ref();
            let enc = ops.upload(rep, &[b * nf, 77, per / 77]).unwrap();
            let xin = ops.upload(uin, &[b * nf, lh, lw, 4]).unwrap();
            let got = pipe
                .unet_mut()
                .forward(&xin, t0, &Cond { encoder: &enc, pooled: None, time_ids: None }, nf)
                .unwrap();
            let got = ops.download(&got);
            report(&format!("{name} unet"), &got, &want_out, 1e-5);
        }
        type StepLog = Arc<Mutex<Vec<(usize, Vec<f32>)>>>;
        let steps_got: StepLog = Arc::new(Mutex::new(Vec::new()));
        if fixture(&format!("{refdir}/step_0.f32")).is_file() {
            let shared = steps_got.clone();
            pipe.step_hook = Some(Box::new(move |i, xs| {
                shared.lock().unwrap_or_else(|e| e.into_inner()).push((i, xs.to_vec()))
            }));
        } else {
            pipe.step_hook = None;
        }
        let r = Request {
            prompt,
            negative_prompt: negative,
            width: w as i32,
            height: h as i32,
            frames: nf as i32,
            steps,
            guidance,
            seed,
            scheduler,
            clip_skip: 0,
        };
        let frames = pipe.generate(&r, None).unwrap();
        pipe.step_hook = None;
        assert_eq!(frames.len(), nf);
        for f in &frames {
            assert_eq!((f.width, f.height), (w, h));
        }
        let lat = bcfhw_to_bfhwc(&read_ref_f32(&format!("{refdir}/latents.f32")), 1, 4, nf, hw);
        report(&format!("{name} lat"), pipe.last_latents.as_ref().unwrap(), &lat, 1e-5);
        let want_frames = read_ref_f32(&format!("{refdir}/frames.f32"));
        let got_pixels = pipe.last_pixels.as_ref().unwrap();
        report(&format!("{name} frames"), got_pixels, &want_frames, 1e-5);
        let db = psnr(got_pixels, &want_frames);
        eprintln!("{name} PSNR {db:.1} dB (need > 90)");
        assert!(db > 90.0, "{name}: PSNR {db:.1} dB");
        if fixture(&format!("{refdir}/step_0.f32")).is_file() {
            let steps = steps_got.lock().unwrap_or_else(|e| e.into_inner());
            let step_files = (0..steps.len())
                .take_while(|i| fixture(&format!("{refdir}/step_{i}.f32")).is_file())
                .count();
            assert_eq!(steps.len(), step_files, "step hook called once per step");
            for (i, xs) in steps.iter() {
                let want_step = bcfhw_to_bfhwc(&read_ref_f32(&format!("{refdir}/step_{i}.f32")), 1, 4, nf, hw);
                report(&format!("{name} step {i}"), xs, &want_step, 1e-5);
            }
        }
    }
}

// ------------------------------------------------------------------ validation, listening, cancellation, CLI

type ProgressEvent = (usize, usize, Option<(usize, usize)>);

struct RecordListener {
    progress: Vec<ProgressEvent>,
    decoded: Vec<(usize, usize)>,
    wants_preview: bool,
    cancel: bool,
}

impl Listener for RecordListener {
    fn progress(&mut self, step: usize, steps: usize, preview: Option<&Image>) {
        self.progress.push((step, steps, preview.map(|p| (p.width, p.height))));
    }
    fn decoded(&mut self, frame: usize, frames: usize) {
        self.decoded.push((frame, frames));
    }
    fn wants_preview(&self) -> bool {
        self.wants_preview
    }
    fn cancelled(&self) -> bool {
        self.cancel
    }
}

#[test]
fn video_pipeline_validation_cancellation_preview_and_cli() {
    let Some(base) = model_dir("tiny-sd") else {
        eprintln!("skipped: tiny-sd missing");
        return;
    };
    let Some(adapter) = adapter_dir() else {
        eprintln!("skipped: tiny-motion-adapter missing");
        return;
    };
    // the inpaint model is refused before attaching the adapter
    let inpaint = fixture("repo/tiny-inpaint");
    if inpaint.join("unet").is_dir() {
        let e = VideoPipeline::new(&inpaint, &adapter, Devices::cpu()).err().unwrap();
        assert_eq!(
            e.to_string(),
            format!(
                "{} is an inpainting model: use a plain text-to-image Stable Diffusion 1.x model as the base",
                inpaint.display()
            )
        );
    }
    if let Some(sdxl) = model_dir("tiny-sdxl")
        && sdxl.join("unet").is_dir()
    {
        let e = VideoPipeline::new(&sdxl, &adapter, Devices::cpu()).err().unwrap();
        assert_eq!(
            e.to_string(),
            format!("AnimateDiff motion adapters exist for Stable Diffusion 1.x models; {} is an SDXL model", sdxl.display())
        );
    }

    let mut pipe = VideoPipeline::new(&base, &adapter, Devices::cpu_with_threads(2)).unwrap();
    pipe.set_vae_tiling(64, 8);
    assert_eq!(pipe.base().vae().tile_latents, 64);
    assert_eq!(pipe.base().vae().tile_overlap, 8);
    let base_req = |w: i32, h: i32, frames: i32, steps: i32, guidance: f64| Request {
        prompt: "a cat".into(),
        negative_prompt: "blurry".into(),
        width: w,
        height: h,
        frames,
        steps,
        guidance,
        seed: 7,
        scheduler: "ddim".into(),
        clip_skip: 0,
    };
    let msg = |e: PipelineError| match e {
        PipelineError::Invalid(m) => m,
        other => panic!("expected Invalid, got {other}"),
    };
    assert_eq!(
        msg(pipe.generate(&base_req(50, 64, 1, 1, 0.0), None).err().unwrap()),
        "width and height must be multiples of 32 for this model, got 50x64"
    );
    assert_eq!(
        msg(pipe.generate(&base_req(64, 33, 1, 1, 0.0), None).err().unwrap()),
        "width and height must be multiples of 32 for this model, got 64x33"
    );
    assert_eq!(
        msg(pipe.generate(&base_req(1056, 1024, 1, 1, 0.0), None).err().unwrap()),
        "clips larger than 1024x1024 pixels are not supported"
    );
    assert_eq!(
        msg(pipe.generate(&base_req(64, 64, 0, 1, 0.0), None).err().unwrap()),
        "frames must be 1..8 for this motion adapter"
    );
    assert_eq!(
        msg(pipe.generate(&base_req(64, 64, 9, 1, 0.0), None).err().unwrap()),
        "frames must be 1..8 for this motion adapter"
    );
    assert_eq!(
        msg(pipe.generate(&base_req(64, 64, 1, 0, 0.0), None).err().unwrap()),
        "steps must be 1..200"
    );
    assert_eq!(
        msg(pipe.generate(&base_req(64, 64, 1, 201, 0.0), None).err().unwrap()),
        "steps must be 1..200"
    );
    assert_eq!(
        msg(pipe.generate(&base_req(64, 64, 1, 1, -0.1), None).err().unwrap()),
        "guidance must be 0..50"
    );
    assert_eq!(
        msg(pipe.generate(&base_req(64, 64, 1, 1, 50.1), None).err().unwrap()),
        "guidance must be 0..50"
    );
    let mut bad_sched = base_req(64, 64, 1, 1, 0.0);
    bad_sched.scheduler = "nope".into();
    assert_eq!(
        msg(pipe.generate(&bad_sched, None).err().unwrap()),
        "unknown scheduler 'nope' (euler, euler_a, dpmpp_2m, dpmpp_2m_karras, ddim)"
    );
    // cancellation at the first step
    let e = pipe
        .generate(
            &base_req(64, 64, 1, 2, 0.0),
            Some(&mut RecordListener {
                progress: Vec::new(),
                decoded: Vec::new(),
                wants_preview: false,
                cancel: true,
            }),
        )
        .err()
        .unwrap();
    assert!(matches!(e, PipelineError::Cancelled));
    assert_eq!(e.to_string(), "cancelled");

    // progress, preview at latent resolution, decoded chunking
    let mut listener = RecordListener {
        progress: Vec::new(),
        decoded: Vec::new(),
        wants_preview: true,
        cancel: false,
    };
    let clip = pipe.generate(&base_req(32, 32, 2, 2, 0.0), Some(&mut listener)).unwrap();
    assert_eq!(clip.len(), 2);
    assert_eq!(listener.progress, vec![
        (0, 2, None),
        (1, 2, Some((4, 4))),
        (2, 2, None),
    ]);
    assert_eq!(listener.decoded, vec![(1, 2), (2, 2)]);
    assert_eq!(pipe.last_latents.as_ref().unwrap().len(), 2 * 4 * 4 * 4);
    assert_eq!(pipe.last_pixels.as_ref().unwrap().len(), 2 * 32 * 32 * 3);
    assert!(pipe.total_ns > 0);
    pipe.set_decode_chunk(2);
    let mut listener = RecordListener {
        progress: Vec::new(),
        decoded: Vec::new(),
        wants_preview: false,
        cancel: false,
    };
    pipe.generate(&base_req(32, 32, 2, 1, 0.0), Some(&mut listener)).unwrap();
    assert_eq!(listener.progress, vec![(0, 1, None), (1, 1, None)]);
    assert_eq!(listener.decoded, vec![(2, 2)]);

    // VideoCli.run writes a GIF (and a WebP by extension) from the local tiny model
    let hub = {
        let mut h = HuggingFaceHub::with(Some("http://127.0.0.1:1"), None, 5000).unwrap();
        h.set_proxy_mode(ProxyMode::None);
        h.set_quiet(true);
        h
    };
    let out_gif = std::env::temp_dir().join(format!("jllm-d6-cli-{}.gif", std::process::id()));
    let _ = std::fs::remove_file(&out_gif);
    let out_gif_s = out_gif.to_str().unwrap().to_string();
    let base_s = base.to_str().unwrap().to_string();
    let args: Vec<(&str, &str)> = vec![
        ("video.backend", "cpu"),
        ("video.precision", "f32"),
        ("video.base-model", &base_s),
        ("video.ffmpeg", "off"),
        ("video.format", "gif"),
        ("video.frames", "1"),
        ("video.fps", "8"),
        ("video.steps", "1"),
        ("video.guidance", "0"),
        ("video.width", "64"),
        ("video.height", "64"),
        ("video.seed", "7"),
        ("video.scheduler", "ddim"),
        ("video.negative", "blurry"),
        ("video.decode-chunk", "1"),
        ("image.vae-tile", "64"),
        ("image.vae-tile-overlap", "8"),
        ("image.out", &out_gif_s),
        ("prompt", "a cat"),
        ("sampling.seed", "-1"),
    ];
    let s = Settings::defaults().with(&args).unwrap();
    jllm_media::diffusion::video_cli::run(&s, &hub, adapter.to_str().unwrap()).unwrap();
    let gif_bytes = std::fs::read(&out_gif).unwrap();
    assert_eq!(&gif_bytes[..6], b"GIF89a");
    assert_eq!(*gif_bytes.last().unwrap(), 0x3B);
    let _ = std::fs::remove_file(&out_gif);

    // --out extension wins over video.format
    let out_webp = std::env::temp_dir().join(format!("jllm-d6-cli-{}.webp", std::process::id()));
    let _ = std::fs::remove_file(&out_webp);
    let out_webp_s = out_webp.to_str().unwrap().to_string();
    let mut args2 = args.clone();
    args2.retain(|(k, _)| *k != "image.out");
    args2.push(("image.out", &out_webp_s));
    let s2 = Settings::defaults().with(&args2).unwrap();
    jllm_media::diffusion::video_cli::run(&s2, &hub, adapter.to_str().unwrap()).unwrap();
    let webp_bytes = std::fs::read(&out_webp).unwrap();
    let back = video_webp::parse_webp(&webp_bytes).unwrap();
    assert_eq!(back.len(), 1);
    assert_eq!((back[0].width, back[0].height), (64, 64));
    let _ = std::fs::remove_file(&out_webp);

    // VideoModels adapter recognition and local folder
    assert!(video_models::is_adapter_dir(&adapter));
    assert!(!video_models::is_adapter_dir(&base));
    let cfg_text = std::fs::read_to_string(adapter.join("config.json")).unwrap();
    let files = vec![RepoFile::new("config.json", cfg_text.len() as i64, None)];
    assert!(video_models::is_adapter_repo(&files, Some(&cfg_text)));
    assert!(!video_models::is_adapter_repo(&[], Some("{}")));
    assert!(!video_models::is_adapter_repo(&files, None));
    assert_eq!(
        video_models::default_id("guoyww/animatediff-motion-adapter-v1-5-2"),
        "animatediff-motion-adapter-v1-5-2"
    );
    let tmp = std::env::temp_dir().join(format!("jllm-d6-models-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let s3 = Settings::defaults()
        .with(&[
            ("model.dir", tmp.to_str().unwrap()),
            ("video.base-model", &base_s),
            ("video.backend", "cpu"),
            ("video.precision", "f32"),
            ("image.vae-tile", "64"),
            ("image.vae-tile-overlap", "8"),
            ("video.decode-chunk", "1"),
        ])
        .unwrap();
    let p = video_models::load(&s3, &hub, adapter.to_str().unwrap()).unwrap();
    assert_eq!(p.description(), "AnimateDiff on StableDiffusionPipeline, motion adapter tiny-motion-adapter, cpu float32");
    drop(p);
    // an incomplete local folder is refused
    let incomplete = tmp.join("not-an-adapter");
    std::fs::create_dir_all(&incomplete).unwrap();
    let e = video_models::resolve_adapter(&s3, &hub, incomplete.to_str().unwrap()).err().unwrap();
    assert!(
        e.to_string().contains("is not a motion adapter folder (config.json of class MotionAdapter and diffusion_pytorch_model[.fp16].safetensors)"),
        "{e}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

// ------------------------------------------------------------------ VideoStore + VideoApi (VideoTest.engineServer)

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
fn video_store_and_api_generation_encode_streaming() {
    // VideoStore: oldest evicted beyond limits, 24-hex ids, LRU access order, file type kept
    let mut store = VideoStore::new(2, 1000);
    let a = store.put(&[0u8; 400], Format::Gif);
    let b = store.put(&[0u8; 400], Format::Webp);
    let c = store.put(&[0u8; 400], Format::Mp4);
    assert_eq!(a.len(), 24);
    assert!(a.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    assert!(store.get(&a).is_none());
    let cb = store.get(&b).unwrap();
    assert_eq!((cb.ext.as_str(), cb.mime.as_str()), ("webp", "image/webp"));
    let cc = store.get(&c).unwrap();
    assert_eq!((cc.ext.as_str(), cc.mime.as_str()), ("mp4", "video/mp4"));
    assert_eq!(store.size(), 2);
    // get(b) above moved b to the recent end; the next put evicts c (now the oldest)
    let _ = store.get(&b);
    let d = store.put(&[0u8; 400], Format::Gif);
    assert!(store.get(&c).is_none());
    assert!(store.get(&b).is_some());
    assert!(store.get(&d).is_some());

    let Some(base) = model_dir("tiny-sd") else {
        eprintln!("skipped: tiny-sd missing");
        return;
    };
    let Some(adapter) = adapter_dir() else {
        eprintln!("skipped: tiny-motion-adapter missing");
        return;
    };
    let mut pipe = VideoPipeline::new(&base, &adapter, Devices::cpu_with_threads(2)).unwrap();
    let mut store = VideoStore::new(16, 256 << 20);
    let cfg = video_api::Config { ffmpeg: None, default_format: "auto".into() };
    assert!(!cfg.ffmpeg_available());
    // n=2, response_format url, default format -> webp without ffmpeg
    let body = json::parse_object(
        r#"{"prompt":"a cat","size":"64x64","num_frames":1,"steps":2,"guidance":3,"seed":7,"n":2,"response_format":"url"}"#,
    )
    .unwrap();
    let out = video_api::generate(&mut pipe, "tiny-video", &body, &mut store, "http://127.0.0.1:8080", None, &cfg).unwrap();
    let data = out.list("data").unwrap();
    assert_eq!(data.len(), 2);
    let url = data[0].str("url", "");
    assert!(url.starts_with("http://127.0.0.1:8080/v1/videos/files/") && url.ends_with(".webp"), "{url}");
    assert_eq!(data[1].num("seed", 0), 8);
    assert_eq!(data[0].num("width", 0), 64);
    assert_eq!(data[0].num("height", 0), 64);
    assert_eq!(data[0].num("frames", 0), 1);
    assert_eq!(data[0].str("format", ""), "webp");
    assert_eq!(data[0].str("mime_type", ""), "image/webp");
    assert_eq!(data[0].str("revised_prompt", ""), "a cat");
    assert_eq!(out.get("usage").unwrap().num("videos", 0), 2);
    assert_eq!(out.get("usage").unwrap().num("frames", 0), 2);
    assert_eq!(out.get("usage").unwrap().num("steps", 0), 2);
    let timing = out.get("timing").unwrap();
    assert!(timing.get("seconds").is_some() && timing.get("text_s").is_some());
    assert!(timing.get("unet_s").is_some() && timing.get("vae_s").is_some() && timing.get("encode_s").is_some());
    let id = url.rsplit('/').next().unwrap().trim_end_matches(".webp").to_string();
    let clip = store.get(&id).unwrap();
    assert_eq!((clip.ext.as_str(), clip.mime.as_str()), ("webp", "image/webp"));
    let frames = video_webp::parse_webp(&clip.data).unwrap();
    assert_eq!(frames.len(), 1);
    assert_eq!((frames[0].width, frames[0].height), (64, 64));

    // b64_json + include_frames png (and true = jpeg)
    let body = json::parse_object(
        r#"{"prompt":"a cat","size":"64x64","frames":1,"steps":1,"guidance":0,"seed":1,"response_format":"b64_json","output_format":"gif","include_frames":"png"}"#,
    )
    .unwrap();
    let out = video_api::generate(&mut pipe, "tiny-video", &body, &mut store, "", None, &cfg).unwrap();
    let item = &out.list("data").unwrap()[0];
    let b64 = item.str("b64_json", "");
    let bytes = decode_data_url(&format!("data:image/gif;base64,{b64}"));
    assert_eq!(&bytes[..6], b"GIF89a");
    assert_eq!(item.str("format", ""), "gif");
    assert_eq!(item.str("mime_type", ""), "image/gif");
    assert_eq!(item.dbl("duration", 0.0), 0.125);
    let fi = item.list("frame_images").unwrap();
    assert_eq!(fi.len(), 1);
    let png = decode_data_url(&format!("data:image/png;base64,{}", fi[0].as_str().unwrap()));
    assert_eq!(imaging::decode(&png).unwrap().width, 64);
    let body = json::parse_object(
        r#"{"prompt":"a cat","size":"64x64","frames":1,"steps":1,"guidance":0,"seed":1,"output_format":"webp","include_frames":true}"#,
    )
    .unwrap();
    let out = video_api::generate(&mut pipe, "tiny-video", &body, &mut store, "", None, &cfg).unwrap();
    let fi = out.list("data").unwrap()[0].list("frame_images").unwrap();
    let jpg = decode_data_url(&format!("data:image/jpeg;base64,{}", fi[0].as_str().unwrap()));
    assert!(jpg.starts_with(&[0xFF, 0xD8]));
    let body = json::parse_object(
        r#"{"prompt":"a cat","size":"64x64","frames":1,"steps":1,"guidance":0,"seed":1,"output_format":"webp","include_frames":false}"#,
    )
    .unwrap();
    let out = video_api::generate(&mut pipe, "tiny-video", &body, &mut store, "", None, &cfg).unwrap();
    assert!(out.list("data").unwrap()[0].get("frame_images").is_none());

    // streaming: progress, partial image at latent size, decoding, completed
    let captured = Rc::new(RefCell::new(Vec::new()));
    let mut events = CaptureEvents { events: captured.clone(), cancelled: false, cancel_on_send: false };
    let body = json::parse_object(
        r#"{"prompt":"a cat","size":"64x64","frames":1,"steps":2,"guidance":0,"seed":1,"output_format":"gif","stream":true}"#,
    )
    .unwrap();
    let out = video_api::generate(&mut pipe, "tiny-video", &body, &mut store, "", Some(&mut events), &cfg).unwrap();
    assert_eq!(out.list("data").unwrap().len(), 1);
    let evs = captured.borrow();
    assert!(evs.iter().any(|e| e.str("type", "") == "video_generation.progress"));
    assert_eq!(evs.iter().filter(|e| e.str("type", "") == "video_generation.progress").count(), 3);
    let partial = evs.iter().find(|e| e.str("type", "") == "video_generation.partial_image").unwrap();
    assert_eq!((partial.num("step", -1), partial.num("steps", -1)), (1, 2));
    assert_eq!(partial.num("width", 0), 8);
    assert_eq!(partial.num("height", 0), 8);
    let prev = imaging::decode(&decode_data_url(&format!("data:image/png;base64,{}", partial.str("b64_json", "")))).unwrap();
    assert_eq!((prev.width, prev.height), (8, 8));
    assert!(evs.iter().any(|e| e.str("type", "") == "video_generation.decoding" && e.num("frame", 0) == 1 && e.num("frames", 0) == 1));
    let comp = evs.iter().find(|e| e.str("type", "") == "video_generation.completed").unwrap();
    assert_eq!(comp.num("video", -1), 0);
    assert_eq!(comp.str("format", ""), "gif");
    assert_eq!(comp.str("revised_prompt", ""), "a cat");
    // preview: false turns previews off
    let captured = Rc::new(RefCell::new(Vec::new()));
    let mut events = CaptureEvents { events: captured.clone(), cancelled: false, cancel_on_send: false };
    let body = json::parse_object(
        r#"{"prompt":"a cat","size":"64x64","frames":1,"steps":2,"guidance":0,"seed":1,"output_format":"gif","stream":true,"preview":false}"#,
    )
    .unwrap();
    video_api::generate(&mut pipe, "tiny-video", &body, &mut store, "", Some(&mut events), &cfg).unwrap();
    assert!(!captured.borrow().iter().any(|e| e.str("type", "") == "video_generation.partial_image"));
    // cancelled during streaming: partial response with cancelled true and empty data
    let captured = Rc::new(RefCell::new(Vec::new()));
    let mut events = CaptureEvents { events: captured, cancelled: false, cancel_on_send: true };
    let body = json::parse_object(
        r#"{"prompt":"a cat","size":"64x64","frames":1,"steps":2,"guidance":0,"seed":1,"output_format":"gif","stream":true}"#,
    )
    .unwrap();
    let out = video_api::generate(&mut pipe, "tiny-video", &body, &mut store, "", Some(&mut events), &cfg).unwrap();
    assert!(out.bool("cancelled", false));
    assert_eq!(out.list("data").unwrap().len(), 0);

    // validation errors
    let mut bad = |json_text: &str, msg: &str| {
        let b = json::parse_object(json_text).unwrap();
        let e = video_api::generate(&mut pipe, "tiny-video", &b, &mut store, "", None, &cfg).unwrap_err();
        assert_eq!(e.status, 400);
        assert_eq!(e.message, msg, "{json_text}");
    };
    bad(r#"{"prompt":""}"#, "prompt is required");
    bad(r#"{"prompt":"x","n":5}"#, "n must be 1 to 4");
    bad(r#"{"prompt":"x","response_format":"png"}"#, "response_format must be b64_json or url");
    bad(r#"{"prompt":"x","size":"abc"}"#, "size must look like 512x512");
    bad(
        r#"{"prompt":"x","size":"65x64"}"#,
        "size must be a multiple of 32 on both sides for this model, got 65x64",
    );
    bad(r#"{"prompt":"x","frames":9}"#, "num_frames must be 1 to 8 for this model");
    bad(r#"{"prompt":"x","fps":0}"#, "fps must be above 0 and at most 60");
    bad(r#"{"prompt":"x","fps":61}"#, "fps must be above 0 and at most 60");
    bad(r#"{"prompt":"x","output_format":"avi"}"#, "unknown video format 'avi' (mp4, webp, gif, auto)");
    bad(
        r#"{"prompt":"x","output_format":"mp4"}"#,
        "mp4 output needs ffmpeg on the server (video.ffmpeg); use webp or gif",
    );
    bad(r#"{"prompt":"x","steps":0}"#, "steps must be 1..200");
    bad(r#"{"prompt":"x","guidance":51}"#, "guidance must be 0..50");
    bad(
        r#"{"prompt":"x","size":"1024x1056"}"#,
        "clips larger than 1024x1024 pixels are not supported",
    );
    bad(r#"{"prompt":"x","include_frames":"bmp"}"#, "include_frames must be png, jpeg or false");
    bad(
        r#"{"prompt":"x","scheduler":"nope"}"#,
        "unknown scheduler 'nope' (euler, euler_a, dpmpp_2m, dpmpp_2m_karras, ddim)",
    );
    bad(r#"{"prompt":"x","n":"abc"}"#, "n must be a number");

    // POST /v1/videos/encode: two 32x24 pictures in, a GIF out
    let frame = sample_frames(32, 24, 1, false).remove(0);
    let png = imaging::png(&frame);
    let b64 = base64_encode(&png);
    let enc_body = json::parse_object(&format!(
        r#"{{"frames":["{b64}","{b64}"],"fps":4,"output_format":"gif","response_format":"b64_json"}}"#
    ))
    .unwrap();
    let mut enc_store = VideoStore::new(16, 1 << 20);
    let out = video_api::encode("tiny-video", &enc_body, &mut enc_store, "", &cfg).unwrap();
    assert_eq!(out.str("model", ""), "tiny-video");
    let item = &out.list("data").unwrap()[0];
    assert_eq!(item.str("format", ""), "gif");
    assert_eq!(item.str("mime_type", ""), "image/gif");
    assert_eq!(item.num("width", 0), 32);
    assert_eq!(item.num("height", 0), 24);
    assert_eq!(item.num("frames", 0), 2);
    assert_eq!(item.dbl("fps", 0.0), 4.0);
    assert_eq!(item.dbl("duration", 0.0), 0.5);
    assert!(item.get("seed").is_none() && item.get("revised_prompt").is_none());
    let bytes = decode_data_url(&format!("data:image/gif;base64,{}", item.str("b64_json", "")));
    assert_eq!(&bytes[..6], b"GIF89a");
    assert!(out.get("usage").is_none());
    assert!(out.get("timing").unwrap().get("seconds").is_some());

    // encode with url format, mismatched frame sizes resized to the first
    let other = sample_frames(64, 48, 1, false).remove(0);
    let b64b = base64_encode(&imaging::png(&other));
    let enc_body = json::parse_object(&format!(
        r#"{{"frames":["{b64}","{b64b}"],"fps":8,"output_format":"webp","response_format":"url"}}"#
    ))
    .unwrap();
    let out = video_api::encode("tiny-video", &enc_body, &mut enc_store, "http://localhost", &cfg).unwrap();
    let item = &out.list("data").unwrap()[0];
    let url = item.str("url", "");
    assert!(url.starts_with("http://localhost/v1/videos/files/") && url.ends_with(".webp"), "{url}");
    assert_eq!(item.num("width", 0), 32);
    assert_eq!(item.num("height", 0), 24);
    let id = url.rsplit('/').next().unwrap().trim_end_matches(".webp");
    let clip = enc_store.get(id).unwrap();
    let back = video_webp::parse_webp(&clip.data).unwrap();
    assert_eq!(back.len(), 2);
    assert_eq!((back[0].width, back[1].width), (32, 32));

    // encode validation
    let mut enc_bad = |json_text: &str, msg: &str| {
        let b = json::parse_object(json_text).unwrap();
        let e = video_api::encode("tiny-video", &b, &mut enc_store, "", &cfg).unwrap_err();
        assert_eq!(e.status, 400);
        assert_eq!(e.message, msg, "{json_text}");
    };
    enc_bad(r#"{}"#, "frames must be a non-empty list of base64 pictures");
    enc_bad(r#"{"frames":[]}"#, "frames must be a non-empty list of base64 pictures");
    enc_bad(r#"{"frames":[""]}"#, "frames contains an empty entry");
    enc_bad(
        r#"{"frames":["http://example.com/a.png"]}"#,
        "frames as a URL is not supported: send the pictures as base64 or data URLs",
    );
    enc_bad(r#"{"frames":["A"]}"#, "frames is not valid base64");
    enc_bad(
        r#"{"frames":["aGk="]}"#,
        "not a supported image (PNG, JPEG, GIF or BMP expected)",
    );
    enc_bad(&format!(r#"{{"frames":["{b64}"],"fps":0}}"#), "fps must be above 0 and at most 60");
    enc_bad(&format!(r#"{{"frames":["{b64}"],"response_format":"png"}}"#), "response_format must be b64_json or url");
    enc_bad(
        &format!(r#"{{"frames":["{b64}"],"output_format":"mp4"}}"#),
        "mp4 output needs ffmpeg on the server (video.ffmpeg); use webp or gif",
    );
    let many: Vec<String> = std::iter::repeat_n(format!("\"{b64}\""), 257).collect();
    enc_bad(
        &format!(r#"{{"frames":[{}]}}"#, many.join(",")),
        "at most 256 frames",
    );
    let huge = Image::new(4097, 1, vec![0u8; 4097 * 3]).unwrap();
    let huge_b64 = base64_encode(&imaging::png(&huge));
    enc_bad(
        &format!(r#"{{"frames":["{huge_b64}"]}}"#),
        "frames larger than 4096 pixels on a side are not supported",
    );
}

// ------------------------------------------------------------------ motion adapter download from a fake Hub (VideoTest.modelDownload)

#[test]
fn video_cli_wan_writes_a_clip() {
    let model = fixture("repo/tiny-wan");
    if !model.join("transformer").is_dir() || !model.join("vae").is_dir() || !model.join("text_encoder").is_dir() {
        eprintln!("skipped: tiny-wan missing");
        return;
    }
    assert!(jllm_media::diffusion::video_cli::is_wan_folder(&model));
    let out = std::env::temp_dir().join(format!("jllm-d6-wan-{}.webp", std::process::id()));
    let _ = std::fs::remove_file(&out);
    let out_s = out.to_str().unwrap().to_string();
    let args: Vec<(&str, &str)> = vec![
        ("video.backend", "cpu"),
        ("video.precision", "f32"),
        ("video.frames", "1"),
        ("video.fps", "16"),
        ("video.steps", "1"),
        ("video.guidance", "0"),
        ("video.width", "32"),
        ("video.height", "32"),
        ("video.seed", "7"),
        ("video.scheduler", "euler"),
        ("video.negative", ""),
        ("video.format", "webp"),
        ("video.ffmpeg", "off"),
        ("video.text-encoder-cache", "false"),
        ("video.out", &out_s),
        ("prompt", "a cat"),
    ];
    let s = Settings::defaults().with(&args).unwrap();
    jllm_media::diffusion::video_cli::run_wan(&s, model.to_str().unwrap()).unwrap();
    let bytes = std::fs::read(&out).unwrap();
    let back = video_webp::parse_webp(&bytes).unwrap();
    assert_eq!(back.len(), 1);
    assert_eq!((back[0].width, back[0].height), (32, 32));
    let _ = std::fs::remove_file(&out);
}

#[test]
fn video_models_fake_hub_download() {
    let Some(adapter) = adapter_dir() else {
        eprintln!("skipped: tiny-motion-adapter missing");
        return;
    };
    let cfg = std::fs::read(adapter.join("config.json")).unwrap();
    let weights = std::fs::read(adapter.join("diffusion_pytorch_model.safetensors")).unwrap();
    let port_cell = Rc::new(Cell::new(0u16));
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    port_cell.set(listener.local_addr().unwrap().port());
    let weights_req = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let cfg_c = cfg.clone();
    let weights_c = weights.clone();
    let weights_req_c = weights_req.clone();
    std::thread::spawn(move || {
        for s in listener.incoming() {
            let Ok(mut s) = s else { continue };
            let cfg_c = cfg_c.clone();
            let weights_c = weights_c.clone();
            let weights_req_c = weights_req_c.clone();
            std::thread::spawn(move || {
                let mut r = BufReader::new(s.try_clone().unwrap());
                let mut line = String::new();
                if r.read_line(&mut line).unwrap_or(0) == 0 {
                    return;
                }
                let path = line.split_whitespace().nth(1).unwrap_or("").to_string();
                let body: Option<Vec<u8>> = if path.starts_with("/api/models/test/adapter/revision/main") {
                    Some(format!(
                        "{{\"sha\":\"abc\",\"siblings\":[{{\"rfilename\":\"README.md\",\"size\":3}},{{\"rfilename\":\"config.json\",\"size\":{}}},{{\"rfilename\":\"diffusion_pytorch_model.fp16.safetensors\",\"size\":{}}},{{\"rfilename\":\"diffusion_pytorch_model.safetensors\",\"size\":{}}}]}}",
                        cfg_c.len(), weights_c.len(), weights_c.len()
                    ).into_bytes())
                } else if path.starts_with("/test/adapter/resolve/main/config.json") {
                    Some(cfg_c.clone())
                } else if path.starts_with("/test/adapter/resolve/main/diffusion_pytorch_model.fp16.safetensors") {
                    weights_req_c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    Some(weights_c.clone())
                } else {
                    None
                };
                let (status, body) = match body {
                    Some(b) => ("200 OK", b),
                    None => ("404 Not Found", Vec::new()),
                };
                let head = format!(
                    "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                    body.len()
                );
                let _ = s.write_all(head.as_bytes());
                let _ = s.write_all(&body);
                let _ = s.flush();
            });
        }
    });
    let tmp = std::env::temp_dir().join(format!("jllm-d6-hub-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let args: Vec<(&str, &str)> = vec![("model.dir", tmp.to_str().unwrap())];
    let s = Settings::defaults().with(&args).unwrap();
    let mut hub = HuggingFaceHub::with(Some(&format!("http://127.0.0.1:{}", port_cell.get())), None, 5000).unwrap();
    hub.set_proxy_mode(ProxyMode::None);
    hub.set_quiet(true);
    hub.set_backoff_millis(10);
    let dir_p = video_models::resolve_adapter(&s, &hub, "test/adapter").unwrap();
    assert_eq!(dir_p, tmp.join("test_adapter"));
    assert!(video_models::is_adapter_dir(&dir_p));
    assert_eq!(
        std::fs::metadata(dir_p.join("diffusion_pytorch_model.fp16.safetensors")).unwrap().len(),
        weights.len() as u64
    );
    assert!(!dir_p.join("diffusion_pytorch_model.safetensors").exists());
    assert!(!dir_p.join("README.md").exists());
    video_models::resolve_adapter(&s, &hub, "test/adapter").unwrap();
    assert_eq!(weights_req.load(std::sync::atomic::Ordering::SeqCst), 1, "already on disk is not downloaded again");
    let listing = hub.list_files("test/adapter", "main").unwrap();
    assert!(video_models::is_adapter_repo(&listing, Some(std::str::from_utf8(&cfg).unwrap())));
    assert!(!video_models::is_adapter_repo(&[], Some("{}")));
    let _ = std::fs::remove_dir_all(&tmp);
}
