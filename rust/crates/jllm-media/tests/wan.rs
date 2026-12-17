//! D5: Wan 2.1 checks ported from `WanTest` and `WanCompare` (CPU float32 stages).
//!
//! Fixtures live in `rust/fixtures/media/diffusion/` (the tiny random Wan pipeline and `ref-wan-*` outputs copied from
//! `src/test/resources/diffusion`). Tests skip with a message when their fixture folder is absent.

#![allow(clippy::needless_range_loop, clippy::excessive_precision)]

mod common;

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;

use common::{dir, read};
use jllm_base::{Settings, Value, json};
use jllm_media::diffusion::{
    CpuOps, Devices, FlowScheduler, FlowSchedulerKind, Listener, Ops, Request, Umt5Encoder,
    UnigramTokenizer, WanPipeline, WanTransformer, WanVae, is_cancelled, request_from_settings,
    wan_frames,
};

fn fixture(rel: &str) -> PathBuf {
    dir("diffusion").join(rel)
}

fn read_ref_f32(rel: &str) -> Vec<f32> {
    let p = fixture(rel);
    let b = std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_i32(rel: &str) -> Vec<i32> {
    let b = read("diffusion", rel);
    b.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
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

fn report(stage: &str, got: &[f32], want: &[f32], limit: f64) -> f64 {
    let (max, mean, rf) = diff(got, want);
    let rel = max / rf.max(1e-12);
    eprintln!("{stage:<20} max {max:.3e} mean {mean:.3e} max|ref| {rf:.3e} rel {rel:.3e} (limit {limit:.0e})");
    assert!(rel <= limit, "{stage}: relative max difference {rel:.3e} exceeds {limit:.3e}");
    rel
}

fn psnr(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut mse = 0f64;
    for i in 0..a.len() {
        let x = f64::from((a[i] / 2.0 + 0.5).clamp(0.0, 1.0));
        let y = f64::from((b[i] / 2.0 + 0.5).clamp(0.0, 1.0));
        mse += (x - y) * (x - y);
    }
    mse /= a.len() as f64;
    if mse == 0.0 { 99.0 } else { 10.0 * (1.0 / mse).log10() }
}

/// `WanCompare.ncfhwToFhwc`: `[B=1, C, F, H, W]` (PyTorch) to `[F, H, W, C]`.
fn ncfhw_to_fhwc(a: &[f32], c: usize, f: usize, h: usize, w: usize) -> Vec<f32> {
    let mut o = vec![0f32; a.len()];
    for ch in 0..c {
        for fr in 0..f {
            for p in 0..h * w {
                o[(fr * h * w + p) * c + ch] = a[(ch * f + fr) * h * w + p];
            }
        }
    }
    o
}

fn skip_if_missing(rel: &str) -> bool {
    if fixture(rel).is_dir() {
        return false;
    }
    eprintln!("skipped: {} missing", fixture(rel).display());
    true
}

#[test]
fn flow_scheduler_sigmas_and_timesteps_match_diffusers() {
    // WanTest.scheduler: diffusers' UniPCMultistepScheduler(use_flow_sigmas, flow_shift 3).set_timesteps(5)
    let cfg = json::parse(r#"{"flow_shift":3.0,"solver_order":2,"num_train_timesteps":1000}"#).unwrap();
    let mut s = FlowScheduler::new(&cfg, FlowSchedulerKind::Unipc).unwrap();
    s.set_timesteps(5).unwrap();
    let ts = [999, 923, 818, 667, 429];
    let sg = [
        0.9999989867210388,
        0.9231656789779663,
        0.8184296488761902,
        0.6672218441963196,
        0.4297945201396942,
        0.0,
    ];
    assert_eq!(s.steps(), 5);
    for i in 0..5 {
        assert_eq!(s.timestep(i), ts[i], "timestep {i}");
    }
    for i in 0..6 {
        assert!((s.sigma(i) - sg[i]).abs() < 1e-7, "sigma {i}: {} vs {}", s.sigma(i), sg[i]);
    }
    // aliases and the error text
    assert_eq!(FlowSchedulerKind::parse("").unwrap(), FlowSchedulerKind::Unipc);
    assert_eq!(FlowSchedulerKind::parse("UNI_PC").unwrap(), FlowSchedulerKind::Unipc);
    assert_eq!(FlowSchedulerKind::parse("flow-euler").unwrap(), FlowSchedulerKind::Euler);
    let e = FlowSchedulerKind::parse("ddpm").unwrap_err();
    assert_eq!(e.to_string(), "unknown scheduler 'ddpm' for a flow-matching model (unipc, euler)");
    let e = FlowScheduler::new(&json::parse(r#"{"solver_order":3}"#).unwrap(), FlowSchedulerKind::Unipc)
        .err()
        .unwrap();
    assert_eq!(e.to_string(), "only solver_order 1 and 2 are supported");
    // Euler on the worked line: v is constant, sigma 1 -> 0 moves x by -v
    let mut e = FlowScheduler::new(&json::parse(r#"{"flow_shift":3.0,"solver_order":2,"num_train_timesteps":1000}"#).unwrap(), FlowSchedulerKind::Euler).unwrap();
    e.set_timesteps(1).unwrap();
    let x = [0.5f32, -1.0];
    let v = [0.2f32, 0.4];
    let out = e.step(&v, 0, &x);
    let dt = (e.sigma(1) - e.sigma(0)) as f32;
    for k in 0..2 {
        assert!((out[k] - (x[k] + dt * v[k])).abs() < 1e-7);
    }
}

#[test]
fn wan_t5_tokenizer_and_encoder_equal_reference() {
    let model = fixture("repo/tiny-wan");
    if skip_if_missing("repo/tiny-wan/text_encoder") {
        return;
    }
    let meta = ref_json("ref/ref-wan-t5/ref.json");
    let tok = UnigramTokenizer::new(&model.join("tokenizer/tokenizer.json")).unwrap();
    let mut checked = 0;
    for c in meta.list("cases").unwrap() {
        let text = c.str("text", "");
        let want: Vec<i32> = c
            .list("ids")
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        assert_eq!(tok.encode(text), want, "token case {text:?}");
        checked += 1;
    }
    assert!(checked >= 14);
    let ids = read_i32("ref/ref-wan-t5/ids.i32");
    let want = read_ref_f32("ref/ref-wan-t5/emb.f32");
    let enc = Umt5Encoder::new(&model.join("text_encoder"), false).unwrap();
    report("umt5", &enc.encode(&ids).unwrap(), &want, 1e-5);
    let q = Umt5Encoder::new(&model.join("text_encoder"), true).unwrap();
    report("umt5 q8", &q.encode(&ids).unwrap(), &want, 5e-2);
}

#[test]
fn wan_real_vocabulary_tokenizer_when_present() {
    // WanTest's real 256 000-piece vocabulary check; skipped when the model folder is not on disk.
    let dir = std::env::var("JLLM_WAN_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("models/Wan-AI_Wan2.1-T2V-1.3B-Diffusers"));
    let tok_file = dir.join("tokenizer").join("tokenizer.json");
    if !tok_file.is_file() {
        eprintln!("skip real-vocabulary tokenizer check ({} not downloaded)", tok_file.display());
        return;
    }
    let tok = UnigramTokenizer::new(&tok_file).unwrap();
    let meta = ref_json("ref/ref-wan-realtok/ref.json");
    let mut checked = 0;
    for c in meta.list("cases").unwrap() {
        let text = c.str("text", "");
        let want: Vec<i32> = c
            .list("ids")
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        assert_eq!(tok.encode(text), want, "real-vocabulary token case {text:?}");
        checked += 1;
    }
    assert!(checked >= 14);
}

#[test]
fn wan_transformer_equals_diffusers() {
    let model = fixture("repo/tiny-wan");
    if skip_if_missing("repo/tiny-wan/transformer") {
        return;
    }
    let ops = CpuOps::with_threads(2);
    let dit = WanTransformer::new(&ops, &model.join("transformer")).unwrap();
    assert_eq!(dit.in_channels, 4);
    assert_eq!(dit.out_channels, 4);
    for name in ["ref-wan-dit", "ref-wan-dit2"] {
        let refdir = format!("ref/{name}");
        let meta = ref_json(&format!("{refdir}/ref.json"));
        let f = meta.num("frames", 3) as usize;
        let h = meta.num("height", 4) as usize;
        let w = meta.num("width", 6) as usize;
        let c = meta.num("channels", 4) as usize;
        let tl = meta.num("text_len", 7) as usize;
        let t = meta.dbl("t", 700.0) as f32;
        let x = ncfhw_to_fhwc(&read_ref_f32(&format!("{refdir}/x.f32")), c, f, h, w);
        let text = read_ref_f32(&format!("{refdir}/text.f32"));
        let enc = dit.encode_text(&text, tl).unwrap();
        let got = dit.forward(&x, f, h, w, t, &enc).unwrap();
        let want = ncfhw_to_fhwc(&read_ref_f32(&format!("{refdir}/out.f32")), dit.out_channels, f, h, w);
        report(name, &got, &want, 1e-5);
    }
    // frames that do not fit the patch are refused with the Java message
    let enc_zero = dit.encode_text(&vec![0f32; dit.text_dim], 1).unwrap();
    let e = dit.forward(&vec![0f32; 3 * 3 * 6 * 4], 3, 3, 6, 0.0, &enc_zero).unwrap_err();
    assert_eq!(e.to_string(), "latent 3x3x6 does not fit the patch [1, 2, 2]");
}

#[test]
fn wan_vae_decoder_equals_diffusers() {
    let model = fixture("repo/tiny-wan");
    if skip_if_missing("repo/tiny-wan/vae") {
        return;
    }
    let ops = CpuOps::with_threads(2);
    let vae = WanVae::new(&ops, &model.join("vae")).unwrap();
    assert_eq!(vae.z_dim, 4);
    assert_eq!(vae.latents_mean, vec![0.1, -0.2, 0.3, -0.1]);
    assert_eq!(vae.latents_std, vec![1.1, 0.9, 1.2, 0.8]);
    for name in ["ref-wan-vae", "ref-wan-vae2"] {
        let refdir = format!("ref/{name}");
        let meta = ref_json(&format!("{refdir}/ref.json"));
        let f = meta.num("frames", 3) as usize;
        let h = meta.num("height", 4) as usize;
        let w = meta.num("width", 6) as usize;
        let z = meta.num("z_dim", 4) as usize;
        let shape = meta.list("out_shape").unwrap();
        let of = shape[2].as_i64().unwrap() as usize;
        let oh = shape[3].as_i64().unwrap() as usize;
        let ow = shape[4].as_i64().unwrap() as usize;
        let zin = ncfhw_to_fhwc(&read_ref_f32(&format!("{refdir}/z.f32")), z, f, h, w);
        let got = vae.decode(&zin, f, h, w).unwrap();
        let want = ncfhw_to_fhwc(&read_ref_f32(&format!("{refdir}/video.f32")), 3, of, oh, ow);
        report(name, &got, &want, 1e-4);
        eprintln!("{name} PSNR {:.1} dB", psnr(&got, &want));
    }
}

struct CountListener {
    progress: Vec<(usize, usize)>,
    cancel_at: Option<usize>,
}
impl Listener for CountListener {
    fn progress(&mut self, step: usize, steps: usize) {
        self.progress.push((step, steps));
    }
    fn cancelled(&self) -> bool {
        self.cancel_at.is_some_and(|s| self.progress.last().is_some_and(|&(p, _)| p >= s))
    }
}

fn java_clean(s: &str) -> String {
    let mut out = String::new();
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
    out.trim_matches(|c: char| c == ' ').to_string()
}

#[test]
fn wan_pipeline_equals_diffusers() {
    let model = fixture("repo/tiny-wan");
    if skip_if_missing("repo/tiny-wan/transformer") || skip_if_missing("repo/tiny-wan/vae") {
        return;
    }
    let devices = Devices::cpu();
    assert_eq!(devices.description(), "cpu float32");
    // D7: the Metal diffusers backend is available when a GPU/emulator exists, otherwise a clear message
    match Devices::open("metal", "f32", false) {
        Ok(mut d) => {
            assert!(d.description().to_lowercase().contains("metal"), "{}", d.description());
            d.close();
        }
        Err(e) => assert!(e.to_string().contains("the Metal backend is not available on this machine"), "{e}"),
    }
    assert_eq!(devices.memory_bytes(), 0);
    assert!(jllm_media::diffusion::is_wan_folder(&model));
    assert!(!jllm_media::diffusion::is_wan_folder(&fixture("repo/tiny-sd")));
    // VideoCli's Wan settings boundary: default frames 13, requested frames rounded down to 4k + 1
    let defaults = Settings::defaults();
    assert_eq!(wan_frames(&defaults).unwrap(), 13);
    let explicit = defaults.with(&[("video.frames", "18")]).unwrap();
    assert_eq!(wan_frames(&explicit).unwrap(), 17);
    let req = request_from_settings(&defaults, 7).unwrap();
    assert_eq!((req.width, req.height, req.frames), (480, 272, 13));
    assert_eq!((req.steps, req.guidance), (30, 5.0));
    assert_eq!(req.scheduler, "unipc");
    assert_eq!(req.negative_prompt, "");

    let tok = UnigramTokenizer::new(&model.join("tokenizer/tokenizer.json")).unwrap();
    let mut p = WanPipeline::new(&model, &devices, false).unwrap();
    assert_eq!(p.size_multiple(), 16);
    assert_eq!(p.dir, model);
    assert!(p.weight_bytes() > 500_000);

    for name in ["ref-wan-pipe", "ref-wan-pipe2"] {
        let refdir = format!("ref/{name}");
        let meta = ref_json(&format!("{refdir}/ref.json"));
        let ls = meta.list("lat_shape").unwrap();
        let os = meta.list("out_shape").unwrap();
        let c = ls[1].as_i64().unwrap() as usize;
        let lf = ls[2].as_i64().unwrap() as usize;
        let lh = ls[3].as_i64().unwrap() as usize;
        let lw = ls[4].as_i64().unwrap() as usize;
        let of = os[2].as_i64().unwrap() as usize;
        let oh = os[3].as_i64().unwrap() as usize;
        let ow = os[4].as_i64().unwrap() as usize;
        // text embeddings with the pipeline's padding, when the reference has them
        if fixture(&format!("{refdir}/prompt_embeds.f32")).is_file() {
            let enc = Umt5Encoder::new(&model.join("text_encoder"), false).unwrap();
            for (text, file) in [
                (meta.str("prompt", "").to_string(), "prompt_embeds.f32"),
                (meta.str("negative", "").to_string(), "negative_embeds.f32"),
            ] {
                let ids = tok.encode(&java_clean(&text));
                let e = enc.encode(&ids).unwrap();
                let want = read_ref_f32(&format!("{refdir}/{file}"));
                let mut padded = vec![0f32; want.len()];
                padded[..e.len()].copy_from_slice(&e);
                report(&format!("text {file}"), &padded, &want, 1e-5);
            }
        }
        let steps: Vec<(usize, Vec<f32>)> = Vec::new();
        let shared = Rc::new(RefCell::new(steps));
        let shared_step = Rc::clone(&shared);
        if fixture(&format!("{refdir}/step_0.f32")).is_file() {
            p.step_hook = Some(Box::new(move |i, xs| {
                shared_step.borrow_mut().push((i, xs.to_vec()));
            }));
        } else {
            p.step_hook = None;
        }
        let req = Request {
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
        let mut listener = CountListener { progress: Vec::new(), cancel_at: None };
        let frames = p.generate(&req, Some(&mut listener)).unwrap();
        p.step_hook = None;
        assert_eq!(frames.len(), of);
        for frame in &frames {
            assert_eq!((frame.width, frame.height), (ow, oh));
        }
        let steps_expected = req.steps as usize;
        assert_eq!(listener.progress, (0..=steps_expected).map(|i| (i, steps_expected)).collect::<Vec<_>>());
        let lat = ncfhw_to_fhwc(&read_ref_f32(&format!("{refdir}/latents.f32")), c, lf, lh, lw);
        assert!(p.last_latents.is_some());
        report(&format!("{name} latents"), p.last_latents.as_ref().unwrap(), &lat, 1e-4);
        let want = ncfhw_to_fhwc(&read_ref_f32(&format!("{refdir}/video.f32")), 3, of, oh, ow);
        let got = p.last_pixels.as_ref().unwrap();
        report(&format!("{name} video"), got, &want, 1e-4);
        let p_db = psnr(got, &want);
        eprintln!("{name} PSNR {p_db:.1} dB (need > 100)");
        assert!(p_db > 100.0, "{name}: PSNR {p_db:.1} dB");
        if fixture(&format!("{refdir}/step_0.f32")).is_file() {
            let steps = shared.borrow();
            assert_eq!(steps.len(), steps_expected, "step hook called once per step");
            for (i, xs) in steps.iter() {
                let want_step = ncfhw_to_fhwc(&read_ref_f32(&format!("{refdir}/step_{i}.f32")), c, lf, lh, lw);
                report(&format!("{name} step {i}"), xs, &want_step, 1e-4);
            }
        }
    }
}

#[test]
fn wan_pipeline_validation_cancellation_and_euler() {
    let model = fixture("repo/tiny-wan");
    if skip_if_missing("repo/tiny-wan/transformer") || skip_if_missing("repo/tiny-wan/vae") {
        return;
    }
    let devices = Devices::cpu();
    let mut p = WanPipeline::new(&model, &devices, false).unwrap();
    let base = |w, h, frames, steps| Request {
        prompt: "a cat".to_string(),
        negative_prompt: "blurry".to_string(),
        width: w,
        height: h,
        frames,
        steps,
        guidance: 1.0,
        seed: 3,
        scheduler: "euler".to_string(),
    };
    let e = p.generate(&base(24, 32, 5, 2), None).unwrap_err();
    assert_eq!(e.to_string(), "width and height must be multiples of 16, got 24x32");
    let e = p.generate(&base(32, 32, 4, 2), None).unwrap_err();
    assert_eq!(e.to_string(), "frames must be 4k + 1 (1, 5, 9, ... 81), got 4");
    let e = p.generate(&base(32, 32, 5, 0), None).unwrap_err();
    assert_eq!(e.to_string(), "steps must be 1..200");
    let e = p.generate(&base(32, 32, 5, 201), None).unwrap_err();
    assert_eq!(e.to_string(), "steps must be 1..200");
    // listener cancellation is reported as Cancelled (Java's VideoPipeline.CancellationException)
    let mut cancel = CountListener { progress: Vec::new(), cancel_at: Some(0) };
    let e = p.generate(&base(32, 32, 5, 2), Some(&mut cancel)).unwrap_err();
    assert!(is_cancelled(&e));
    assert_eq!(e.to_string(), "cancelled");
    // one Euler step on a 1-frame latent runs the whole CPU path
    let mut one = base(32, 32, 1, 1);
    one.scheduler = "euler".to_string();
    let frames = p.generate(&one, None).unwrap();
    assert_eq!(frames.len(), 1);
    assert_eq!((frames[0].width, frames[0].height), (32, 32));
    assert!(p.last_pixels.as_ref().unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn gelu_tanh_preactivations_in_the_hundreds_are_finite() {
    // The CPU part of WanTest.geluTanhHuge: the real text projection has pre-activations in the hundreds, where
    // tanh must saturate to 1 instead of producing inf / inf = NaN.
    let ops = CpuOps::with_threads(1);
    let (m, k, n) = (24usize, 64usize, 72usize);
    let seed = |i: usize, scale: f32| -> f32 {
        let v = ((i as i64 * 48_271 + 7) % 2001 - 1000) as f32 / 500.0;
        v * scale
    };
    let a: Vec<f32> = (0..m * k).map(|i| seed(i, 12.0)).collect();
    let w: Vec<f32> = (0..n * k).map(|i| seed(i + 100, 0.5)).collect();
    let b: Vec<f32> = (0..n).map(|i| seed(i + 200, 2.0)).collect();
    let xt = ops.upload(a.clone(), &[1, m, k]).unwrap();
    let wt = ops.matrix(w.clone(), jllm_media::diffusion::Kind::Linear, &[n, k]).unwrap();
    let bt = ops.vector(b.clone(), &[n]).unwrap();
    let y = ops
        .linear(&xt, &wt, Some(&bt), None, jllm_media::diffusion::Act::GeluTanh)
        .unwrap();
    let out = ops.download(&y);
    assert!(out.iter().all(|v| v.is_finite()), "tanh GELU produced a non-finite value");
    for r in 0..m {
        for c in 0..n {
            let mut s = b[c];
            for j in 0..k {
                s += a[r * k + j] * w[c * k + j];
            }
            let inner = 0.7978845608028654f32 * (s + 0.044715f32 * s * s * s);
            let want = 0.5f32 * s * (1f32 + f64::from(inner).tanh() as f32);
            let got = out[r * n + c];
            assert!((got - want).abs() <= 1e-4 * want.abs().max(1.0), "r {r} c {c}: {got} vs {want}");
        }
    }
}
