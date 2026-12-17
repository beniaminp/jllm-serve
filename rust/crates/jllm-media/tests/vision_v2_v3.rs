//! V2/V3: the CPU vision encoder (`ClipModel`, `Mat`, `Mmproj`, `VMath`, `ClipCpu`), `VisionContext` and
//! `MediaChat.render`, checked against Java 21 fixtures in `rust/fixtures/media/vision/` (`tiny/` for the tiny
//! Qwen2.5-VL and Qwen3-VL projectors, `vmath.json` for the float kernels) and the engine's existing mock backend.

mod common;

use common::*;
use jllm_base::{json, Error, Result, Value};
use jllm_cpu::ThreadPool;
use jllm_engine::engine::{Decoding, Engine, MediaVision};
use jllm_engine::sampling::SamplingParams;
use jllm_media::vision::clip_cpu::ClipCpu;
use jllm_media::vision::clip_metal::{self, ClipMetal};
use jllm_media::vision::clip_model::{ClipModel, Projector};
use jllm_media::vision::media_chat::{self, MARK};
use jllm_media::vision::mmproj;
use jllm_media::vision::preprocess::{self, Limits, Pixels};
use jllm_media::vision::rgb::Rgb;
use jllm_media::vision::vision_context::{Options, VisionContext};
use jllm_media::vision::vision_encoder::VisionEncoder;
use jllm_media::vision::vmath;
use jllm_model::arch::Architecture;
use jllm_model::backend::{Backend, Model, SlotState};
use jllm_model::gguf::GgufModel;
use jllm_model::rope::{Pairing, Rope, RopePositions, RopeTable};
use jllm_model::scaling::Scaling;
use jllm_tokenizer::chat_template::Message;
use jllm_tokenizer::{Tokenizer, IMAGE_MARK};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

fn tiny_dir() -> PathBuf {
    dir("vision").join("tiny")
}

fn tiny_read(name: &str) -> Vec<u8> {
    let p = tiny_dir().join(name);
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

fn tiny_f32(name: &str) -> Vec<f32> {
    let b = tiny_read(name);
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn oracles() -> Value {
    json::parse(std::str::from_utf8(&tiny_read("oracles.json")).unwrap()).unwrap()
}

fn image(name: &str) -> Rgb {
    Rgb::new(20, 12, tiny_read(name)).unwrap()
}

fn f32_list(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect()
}

fn i32_list(v: &Value) -> Vec<i32> {
    v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect()
}

fn max_abs(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "lengths differ");
    a.iter().zip(b).map(|(x, y)| f64::from(*x - *y).abs()).fold(0.0, f64::max)
}

fn max_abs_ref(a: &[f32], _b: &[f32]) -> f64 {
    a.iter().fold(0.0f64, |m, v| m.max(f64::from(*v).abs())).max(1.0)
}

fn err_msg<T, E: std::fmt::Display>(r: std::result::Result<T, E>) -> String {
    match r {
        Ok(_) => panic!("expected an error"),
        Err(e) => e.to_string(),
    }
}

fn assert_close_abs(a: &[f32], b: &[f32], tol: f64, what: &str) {
    let d = max_abs(a, b);
    let rel = d / max_abs_ref(a, a).max(max_abs_ref(b, b));
    assert!(d <= tol * max_abs_ref(a, a).max(max_abs_ref(b, b)), "{what}: max abs diff {d} (relative {rel})");
}

// ------------------------------------------------------------------ VisionTest.ropePositions

#[test]
fn rope_positions_like_vision_test() {
    let plain = RopeTable::simple(16, 10000.0, Scaling::None, Pairing::Half).unwrap();
    let base = Rope::new(&plain, 12);
    let mut c = vec![0f32; 12 * 8];
    let mut s = vec![0f32; 12 * 8];
    Rope::rows(&plain, 12, 0, None, &mut c, &mut s);
    assert_eq!(c, base.cos);
    assert_eq!(s, base.sin);
    // sections 2 / 3 / 3 over 8 pairs: t = pairs 0-1, h = 2-4, w = 5-7
    let p = RopePositions::new(vec![0, 5], vec![0, 6], vec![0, 7], None, [2, 3, 3], false, 0).unwrap();
    assert_eq!([p.axis_of(0), p.axis_of(1), p.axis_of(2), p.axis_of(4), p.axis_of(5), p.axis_of(7)], [0, 0, 1, 1, 2, 2]);
    assert_eq!((p.position(1, 0), p.position(1, 3), p.position(1, 6), p.position(0, 6)), (5, 6, 7, 0));
    let inter = RopePositions::new(vec![0], vec![0], vec![0], None, [3, 2, 2], true, 0).unwrap();
    assert_eq!(
        [inter.axis_of(0), inter.axis_of(1), inter.axis_of(2), inter.axis_of(3), inter.axis_of(4), inter.axis_of(5), inter.axis_of(6)],
        [0, 1, 2, 0, 1, 2, 0]
    );
    let tail = RopePositions::new(vec![0, 1], vec![0, 1], vec![0, 1], None, [2, 3, 3], false, 3).unwrap();
    assert_eq!(tail.position(7, 4), 4);
    let tail2 = RopePositions::new(vec![], vec![], vec![], None, [2, 3, 3], false, 2).unwrap();
    let mut c2 = vec![0f32; 6 * 8];
    let mut s2 = vec![0f32; 6 * 8];
    Rope::rows(&plain, 12, 6, Some(&tail2), &mut c2, &mut s2);
    assert!((c2[0] - (4.0f64).cos() as f32).abs() < 1e-6, "rows past the known slots are shifted by tailShift");
}

// ------------------------------------------------------------------ VMath against Java 21

#[test]
fn vmath_equals_java() {
    let root = json_file("vision", "vmath.json");
    let get = |k: &str| f32_list(root.get(k).unwrap());
    let pool = ThreadPool::new(2);
    let n = 16usize;
    let rows = 3usize;
    let x = get("ln_x");
    let w = get("ln_w");
    let b = get("ln_b");
    let mut out = vec![0f32; rows * n];
    vmath::layer_norm(&pool, &x, rows, n, Some(&w), Some(&b), 1e-5, &mut out);
    assert_close_abs(&out, &get("ln_out"), 1e-5, "layer_norm");
    let mut out = vec![0f32; rows * n];
    vmath::rms_norm(&pool, &x, rows, n, Some(&w), 1e-5, &mut out);
    assert_close_abs(&out, &get("rms_out"), 1e-5, "rms_norm");
    let ax = get("act_x");
    for kind in 0..4usize {
        let mut a = ax.clone();
        vmath::activate(&pool, &mut a, kind);
        assert_close_abs(&a, &get(&format!("act_{kind}")), 1e-5, &format!("activate kind {kind}"));
    }
    let g = get("gate_g");
    let u = get("gate_u");
    let mut gate = g.clone();
    vmath::gated(&pool, &mut gate, &u, 1);
    assert_close_abs(&gate, &get("gate_out"), 1e-5, "gated");
    let mut d = get("add_d");
    vmath::add_to(&pool, &mut d, &get("add_s"));
    assert_close_abs(&d, &get("add_out"), 1e-6, "add_to");

    let q = get("att_q");
    let k = get("att_k");
    let v = get("att_v");
    let scale = root.get("att_scale").unwrap().as_f64().unwrap() as f32;
    let mut att = vec![0f32; 4 * 16];
    vmath::attention(&pool, &q, &k, &v, 4, 2, 8, scale, &[0, 4], 1, &mut att);
    assert_close_abs(&att, &get("att_out"), 1e-4, "attention full");
    let mut attw = vec![0f32; 4 * 16];
    vmath::attention(&pool, &q, &k, &v, 4, 2, 8, scale, &[0, 2, 4], 2, &mut attw);
    assert_close_abs(&attw, &get("attw_out"), 1e-4, "attention windows");

    let mut rope = get("rope_in");
    let pa = [0i32, 1, 0, 2];
    let pb = [0i32, 0, 2, 1];
    vmath::rope2d(&pool, &mut rope, 4, 2, 16, &pa, &pb, 10000.0);
    assert_close_abs(&rope, &get("rope_out"), 1e-5, "rope2d");

    let gw = get("gemm_w");
    let gx = get("gemm_x");
    let gb = get("gemm_b");
    let mut gy = vec![123.0f32; 5 * 8];
    let wc = |r0: usize, nn: usize, dst: &mut [f32]| {
        dst[..nn * 16].copy_from_slice(&gw[r0 * 16..(r0 + nn) * 16]);
    };
    vmath::gemm(&pool, &wc, 6, 16, Some(&gb), &gx, 5, &mut gy, 8);
    assert_close_abs(&gy, &get("gemm_out"), 1e-5, "gemm");
}

// ------------------------------------------------------------------ V2: ClipModel, Mmproj, ClipCpu

#[test]
fn projector_choice_like_vision_test() {
    assert!(mmproj::is_mmproj("mmproj-SmolVLM-256M-Instruct-f16.gguf"));
    assert!(mmproj::is_mmproj("sub/MMPROJ-F16.gguf"));
    assert!(!mmproj::is_mmproj("SmolVLM-256M-Instruct-Q8_0.gguf"));
    let files: Vec<String> = ["SmolVLM-256M-Instruct-Q8_0.gguf", "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf", "mmproj-SmolVLM-256M-Instruct-f16.gguf", "mmproj-Other-f16.gguf"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(mmproj::choose(&files, Some("SmolVLM-256M-Instruct-Q8_0.gguf")).as_deref(), Some("mmproj-SmolVLM-256M-Instruct-f16.gguf"));
    assert_eq!(mmproj::choose(&["gemma-3-4b-it-Q4_K_M.gguf".into(), "mmproj-model-f16.gguf".into()], Some("gemma-3-4b-it-Q4_K_M.gguf")).as_deref(), Some("mmproj-model-f16.gguf"));
    assert_eq!(mmproj::choose(&["model.gguf".into()], Some("model.gguf")), None);
    assert_eq!(mmproj::choose(&["mmproj-X-Q8_0.gguf".into(), "mmproj-X-Q8_0.gguf.incomplete".into()], Some("x.gguf")).as_deref(), Some("mmproj-X-Q8_0.gguf"));
}

#[test]
fn clip_model_errors_are_clear() {
    let text = tiny_dir().join("tiny-vl.gguf");
    let e = err_msg(ClipModel::open(&text));
    assert!(e.contains("is not a multimodal projector") && e.contains("qwen2vl") && e.contains("expected 'clip'"), "{e}");
    assert_eq!(Projector::of("not_a_projector"), None);
    assert_eq!(Projector::of("qwen3vl_merger"), Some(Projector::Qwen3vl));
}


/// Minimal GGUF v3 metadata-only writer for the unsupported-architecture error tests.
fn gguf_metadata(kvs: &[(&str, &str)]) -> Vec<u8> {
    let mut o = Vec::new();
    o.extend_from_slice(&0x4655_4747u32.to_le_bytes());
    o.extend_from_slice(&3i32.to_le_bytes());
    o.extend_from_slice(&0u64.to_le_bytes());
    o.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (k, v) in kvs {
        o.extend_from_slice(&(k.len() as u64).to_le_bytes());
        o.extend_from_slice(k.as_bytes());
        if *v == "true" || *v == "false" {
            o.extend_from_slice(&7i32.to_le_bytes());
            o.push(u8::from(*v == "true"));
        } else {
            o.extend_from_slice(&8i32.to_le_bytes());
            o.extend_from_slice(&(v.len() as u64).to_le_bytes());
            o.extend_from_slice(v.as_bytes());
        }
    }
    o
}

#[test]
fn unsupported_projector_and_audio_projector_have_clear_errors() {
    let d = tempfile::tempdir().unwrap();
    let unsupported = d.path().join("mmproj-unknown.gguf");
    std::fs::write(&unsupported, gguf_metadata(&[
        ("general.architecture", "clip"),
        ("clip.has_vision_encoder", "true"),
        ("clip.projector_type", "not_a_projector"),
    ]))
    .unwrap();
    let e = err_msg(ClipModel::open(&unsupported));
    assert_eq!(
        e,
        "mmproj-unknown.gguf: projector type 'not_a_projector' is not supported (supported: [idefics3, gemma3, qwen2vl_merger, qwen2.5vl_merger, qwen3vl_merger])"
    );
    let audio = d.path().join("mmproj-audio.gguf");
    std::fs::write(&audio, gguf_metadata(&[("general.architecture", "clip"), ("clip.has_vision_encoder", "false")])).unwrap();
    let e = err_msg(ClipModel::open(&audio));
    assert_eq!(e, "mmproj-audio.gguf has no vision encoder (an audio projector?)");
}

#[test]
fn mmproj_locate_finds_a_local_projector() {
    let d = tempfile::tempdir().unwrap();
    let text = d.path().join("model.gguf");
    std::fs::write(&text, b"x").unwrap();
    let proj = d.path().join("mmproj-model-f16.gguf");
    std::fs::write(&proj, b"x").unwrap();
    let s = jllm_base::Settings::defaults();
    let got = mmproj::locate(&s, None, "model.gguf", &text).unwrap();
    assert_eq!(got, Some(proj));
    let off = jllm_base::Settings::defaults().with(&[("vision.enabled", "false")]).unwrap();
    assert_eq!(mmproj::locate(&off, None, "model.gguf", &text).unwrap(), None);
    let explicit = jllm_base::Settings::defaults().with(&[("model.mmproj", "nope.gguf")]).unwrap();
    let e = err_msg(mmproj::locate(&explicit, None, "model.gguf", &text));
    assert!(e.starts_with("model.mmproj=nope.gguf is not a file (looked in the working directory and "), "{e}");
}

#[test]
fn clip_cpu_tiny_qwen25vl_like_vision_test() {
    let or = oracles();
    let te = or.get("tiny_encoder").unwrap();
    let proj = tiny_dir().join("mmproj-tiny-vl.gguf");
    let m = Arc::new(ClipModel::open(&proj).unwrap());
    assert_eq!(m.projector, Projector::Qwen25vl);
    assert_eq!((m.n_layer, m.n_merge, m.n_wa_pattern), (2, 2, 2));
    assert!(m.layers.iter().all(|l| !l.has_deepstack()));
    let img = image("tiny-vl-image.rgb");
    let pp = preprocess::preprocess(&m.vision_params(), &img, Limits::NONE).unwrap();
    let px: &Pixels = pp.tiles.first().unwrap();
    assert_eq!((px.width, px.height), (te.num("pxW", 0) as usize, te.num("pxH", 0) as usize));
    assert_eq!(px.width % (m.patch_size as usize * m.n_merge as usize), 0);
    let enc = ClipCpu::new(m.clone(), 2).unwrap();
    assert_eq!(enc.name(), "cpu (2 threads)");
    let e = enc.encode(px).unwrap();
    let tokens = te.num("tokens", 0) as usize;
    assert_eq!((e.tokens, e.nx, e.ny), (tokens, te.num("nx", 0) as i32, te.num("ny", 0) as i32));
    assert_eq!(e.tokens, (e.nx * e.ny) as usize);
    assert_eq!(e.embd.len(), e.tokens * 128);
    assert!(e.deepstack.is_none());
    let java = tiny_f32(te.str("embdFile", ""));
    eprintln!("tiny-vl encoder max abs diff vs Java: {:.3e}", max_abs(&e.embd, &java));
    assert_close_abs(&e.embd, &java, 2e-3, "tiny-vl encoder embeddings vs Java 21");
    let again = enc.encode(px).unwrap();
    assert!(max_abs(&e.embd, &again.embd) < 1e-4, "CPU encoder repeats itself to float rounding");
    let norm = e.embd.iter().fold(0f32, |a, v| a.max(v.abs()));
    assert!(norm > 0.01 && norm.is_finite(), "embeddings are not degenerate: {norm}");
}

#[test]
fn clip_cpu_tiny_qwen3vl_deepstack_like_vision_test() {
    let or = oracles();
    let te = or.get("q3vl_encoder").unwrap();
    let proj = tiny_dir().join("mmproj-tiny-q3vl.gguf");
    let m = Arc::new(ClipModel::open(&proj).unwrap());
    assert_eq!(m.projector, Projector::Qwen3vl);
    assert!(m.layers[0].has_deepstack() && !m.layers[1].has_deepstack());
    let img = image("q3vl-image.rgb");
    let pp = preprocess::preprocess(&m.vision_params(), &img, Limits::NONE).unwrap();
    let px = pp.tiles.first().unwrap();
    let enc = ClipCpu::new(m, 2).unwrap();
    let e = enc.encode(px).unwrap();
    let tokens = te.num("tokens", 0) as usize;
    assert_eq!((e.tokens, e.nx, e.ny), (tokens, te.num("nx", 0) as i32, te.num("ny", 0) as i32));
    assert_eq!(e.embd.len(), e.tokens * 128);
    let ds = e.deepstack.as_ref().expect("one deepstack feature");
    assert_eq!(ds.len(), 1);
    assert_eq!(ds[0].len(), e.embd.len());
    let java_emb = tiny_f32(te.str("embdFile", ""));
    let java_ds = tiny_f32(te.str("deepstackFile", ""));
    eprintln!("q3vl encoder max abs diff vs Java: embd {:.3e}, deepstack {:.3e}", max_abs(&e.embd, &java_emb), max_abs(&ds[0], &java_ds));
    assert_close_abs(&e.embd, &java_emb, 2e-3, "q3vl embeddings vs Java 21");
    assert_close_abs(&ds[0], &java_ds, 2e-3, "q3vl deepstack vs Java 21");
    let scale = ds[0].iter().fold(0f32, |a, v| a.max(v.abs()));
    assert!(scale > 0.01 && scale.is_finite(), "deepstack features are not degenerate: {scale}");
}

// ------------------------------------------------------------------ V3: VisionContext, MediaChat

fn open_vc(text: &str, proj: &str) -> (Arc<Tokenizer>, Architecture, VisionContext) {
    let gm = GgufModel::open(&tiny_dir().join(text)).unwrap();
    let arch = gm.architecture().clone();
    let tok = Arc::new(gm.tokenizer().unwrap());
    let vc = VisionContext::open(&tiny_dir().join(proj), tok.clone(), &arch, Options::new("cpu", 2, Limits::NONE, 16)).unwrap();
    (tok, arch, vc)
}

fn check_rope(rp: &RopePositions, v: &Value) {
    assert_eq!(rp.t, i32_list(v.get("t").unwrap()));
    assert_eq!(rp.h, i32_list(v.get("h").unwrap()));
    assert_eq!(rp.w, i32_list(v.get("w").unwrap()));
    match v.get("e") {
        Some(Value::Array(_)) => assert_eq!(rp.e.as_ref().unwrap(), &i32_list(v.get("e").unwrap())),
        _ => assert!(rp.e.is_none()),
    }
    assert_eq!(rp.sections.to_vec(), i32_list(v.get("sections").unwrap()));
    assert_eq!(rp.interleaved, v.bool("interleaved", false));
    assert_eq!(rp.tail_shift as i64, v.num("tailShift", 0));
}

#[test]
fn vision_context_tiny_qwen25vl_equals_java() {
    let or = oracles();
    let po = or.get("tiny_prompt").unwrap();
    let (tok, _arch, vc) = open_vc("tiny-vl.gguf", "mmproj-tiny-vl.gguf");
    assert_eq!(tok.token_id("<|image_pad|>"), 260);
    assert_eq!(tok.token_id("<|vision_start|>"), 258);
    assert_eq!(tok.token_id("<|vision_end|>"), 259);
    assert_eq!(vc.describe(), po.str("describe", ""));
    let img = image("tiny-vl-image.rgb");
    let ids = [5, 6, IMAGE_MARK, 7, 8];
    let mp = vc.build(&ids, std::slice::from_ref(&img)).unwrap();
    assert_eq!(mp.tokens(), i32_list(po.get("tokens").unwrap()));
    assert_eq!(mp.identity(), i32_list(po.get("identity").unwrap()));
    assert_eq!(mp.spans().len(), 1);
    let sp = &mp.spans()[0];
    let so = po.get("span").unwrap();
    assert_eq!(sp.start as i64, so.num("start", 0));
    assert_eq!(sp.length as i64, so.num("length", 0));
    assert_eq!(sp.hash, so.str("hash", ""));
    assert_eq!(sp.embeds.len() as i64, so.num("embdLen", 0));
    assert!(sp.deepstack.is_none());
    check_rope(mp.rope().unwrap(), po.get("rope").unwrap());
    assert_eq!(mp.non_causal(), po.bool("nonCausal", false));
    assert_eq!(vc.last_encoded_images(), po.num("lastEncodedImages", 0) as usize);
    let mp2 = vc.build(&ids, std::slice::from_ref(&img)).unwrap();
    assert_eq!(mp2.tokens(), mp.tokens());
    assert_eq!(vc.last_encoded_images(), po.num("secondLastEncodedImages", 0) as usize);
    assert_eq!(vc.last_encode_ms(), 0.0);
    // the placeholders are framed by <|vision_start|> ... <|vision_end|>
    let pad = tok.token_id("<|image_pad|>");
    assert!(mp.spans()[0].start > 0 && mp.tokens()[mp.spans()[0].start - 1] == tok.token_id("<|vision_start|>"));
    assert_eq!(mp.tokens()[mp.spans()[0].end()], tok.token_id("<|vision_end|>"));
    assert!((mp.spans()[0].start..mp.spans()[0].end()).all(|i| mp.tokens()[i] == pad && mp.identity()[i] >= (1 << 30)));
    // wrong number of pictures
    let e = err_msg(vc.build(&ids, &[]));
    assert!(e.contains("placeholders"), "{e}");
    let e = err_msg(vc.build(&[5, 6, 7], std::slice::from_ref(&img)));
    assert!(e.contains("0 image placeholders and 1 images"), "{e}");
}

#[test]
fn vision_context_errors_are_clear() {
    let gm = GgufModel::open(&tiny_dir().join("tiny-vl.gguf")).unwrap();
    let arch = gm.architecture().clone();
    let tok = Arc::new(gm.tokenizer().unwrap());
    let proj = tiny_dir().join("mmproj-tiny-vl.gguf");
    let gpu = ClipMetal::available(&clip_metal::open_options(None));
    let no_metal = std::env::var("JLLM_VISION_NO_METAL").map(|v| v == "true").unwrap_or(false);
    if gpu && !no_metal {
        let metal = VisionContext::open(&proj, tok.clone(), &arch, Options::new("metal", 2, Limits::NONE, 16)).unwrap();
        assert!(metal.encoder_name().starts_with("metal ("), "metal backend: {}", metal.encoder_name());
        let auto = VisionContext::open(&proj, tok.clone(), &arch, Options::new("auto", 2, Limits::NONE, 16)).unwrap();
        assert!(auto.encoder_name().starts_with("metal ("), "auto backend takes the GPU: {}", auto.encoder_name());
    } else {
        let metal = err_msg(VisionContext::open(&proj, tok.clone(), &arch, Options::new("metal", 2, Limits::NONE, 16)));
        assert_eq!(metal, "vision.backend=metal, but the Metal library is not available");
        let auto = VisionContext::open(&proj, tok.clone(), &arch, Options::new("auto", 2, Limits::NONE, 16)).unwrap();
        assert_eq!(auto.encoder_name(), "cpu (2 threads)", "auto backend falls back to the CPU");
    }
    let other = VisionContext::open(&proj, tok.clone(), &arch, Options::new("not-a-device", 2, Limits::NONE, 16)).unwrap();
    assert_eq!(other.encoder_name(), "cpu (2 threads)", "an unknown backend uses the CPU");
    let mut wrong = arch.clone();
    if let Architecture::Decoder(d) = &mut wrong {
        d.core.dim = 64;
    }
    let e = err_msg(VisionContext::open(&proj, tok.clone(), &wrong, Options::new("cpu", 2, Limits::NONE, 16)));
    assert_eq!(e, "the projector mmproj-tiny-vl.gguf produces 128-wide embeddings, the text model is 64 wide: it is the wrong mmproj file for this model");
    let mut no_mrope = arch;
    if let Architecture::Decoder(d) = &mut no_mrope {
        d.rope_tables[0].mrope.clear();
        d.rope_tables[0].mrope_interleaved = false;
    }
    let e = err_msg(VisionContext::open(&proj, tok, &no_mrope, Options::new("cpu", 2, Limits::NONE, 16)));
    assert!(e.contains("no multimodal rotary sections") && e.contains("qwen2.5vl_merger"), "{e}");
}

#[test]
fn vision_context_qwen3vl_interleaved_and_deepstack_equals_java() {
    let or = oracles();
    let po = or.get("q3vl_prompt").unwrap();
    let (tok, _arch, vc) = open_vc("tiny-q3vl.gguf", "mmproj-tiny-q3vl.gguf");
    let img = image("q3vl-image.rgb");
    let ids = [5, 6, IMAGE_MARK, 7, 8];
    let mp = vc.build(&ids, std::slice::from_ref(&img)).unwrap();
    assert_eq!(mp.tokens(), i32_list(po.get("tokens").unwrap()));
    assert_eq!(mp.identity(), i32_list(po.get("identity").unwrap()));
    let sp = &mp.spans()[0];
    let so = po.get("span").unwrap();
    assert_eq!((sp.start as i64, sp.length as i64), (so.num("start", 0), so.num("length", 0)));
    assert_eq!(sp.hash, so.str("hash", ""));
    let ds = sp.deepstack.as_ref().expect("deepstack span");
    assert_eq!(ds.len() as i64, so.num("deepstack", 0));
    assert_eq!(ds[0].len(), sp.embeds.len());
    let rp = mp.rope().unwrap();
    check_rope(rp, po.get("rope").unwrap());
    let e = rp.e.as_ref().expect("interleaved extra axis");
    assert!(rp.interleaved && rp.sections == [6, 5, 5]);
    for j in 0..sp.length {
        assert_eq!(e[sp.start + j], 0, "extra axis is 0 inside a picture");
    }
    for (i, &v) in e.iter().enumerate().take(sp.start) {
        assert_eq!(v as usize, i, "extra axis is the text position");
    }
    assert_eq!(tok.token_id("<|image_pad|>"), 260);
}

// ------------------------------------------------------------------ V3 engine: mock backend end to end

#[derive(Clone, Debug)]
struct RecCall {
    kind: &'static str,
    pos: usize,
    n: usize,
    wants_logits: bool,
    deepstack: bool,
    deepstack_first: Option<f32>,
    embeds: Vec<f32>,
}

#[derive(Default)]
struct Rec {
    calls: Vec<RecCall>,
    ropes: Vec<Option<RopePositions>>,
}

struct MockVisionModel {
    dim: usize,
    vocab: usize,
    ctx: usize,
    batch: usize,
    rec: Mutex<Rec>,
}

struct MockVisionSlot {
    rows: Vec<u64>,
}

const SEED: u64 = 1469598103934665603;

fn mix(prev: u64, v: u64, pos: usize) -> u64 {
    (prev ^ v.wrapping_add(1)).wrapping_mul(1099511628211).wrapping_add(pos as u64)
}

fn logits(row: u64, vocab: usize, out: &mut [f32]) {
    let mut x = row;
    for slot in out.iter_mut().take(vocab) {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *slot = ((x >> 40) as f32) / 1000.0;
    }
    if vocab > 257 {
        out[257] = -1000.0;
    }
}

impl MockVisionModel {
    fn new(arch: &Architecture) -> Arc<MockVisionModel> {
        let c = arch.core();
        Arc::new(MockVisionModel { dim: c.dim, vocab: c.vocab_size, ctx: 256, batch: 16, rec: Mutex::new(Rec::default()) })
    }
}

impl Model for MockVisionModel {
    fn name(&self) -> &str {
        "mock-vision"
    }
    fn context_length(&self) -> usize {
        self.ctx
    }
    fn max_batch(&self) -> usize {
        self.batch
    }
    fn new_slot(&self) -> Result<Box<dyn SlotState>> {
        Ok(Box::new(MockVisionSlot { rows: Vec::new() }))
    }
    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits_out: Option<&mut [f32]>) -> Result<()> {
        let s = slot.as_any_mut().downcast_mut::<MockVisionSlot>().ok_or_else(|| Error::invalid("not a mock slot"))?;
        s.rows.truncate(pos);
        for (i, &t) in tokens.iter().enumerate() {
            let prev = if pos + i == 0 { SEED } else { s.rows[pos + i - 1] };
            s.rows.push(mix(prev, u64::from(t), pos + i));
        }
        self.rec.lock().unwrap().calls.push(RecCall {
            kind: "forward",
            pos,
            n: tokens.len(),
            wants_logits: logits_out.is_some(),
            deepstack: false,
            deepstack_first: None,
            embeds: Vec::new(),
        });
        if let Some(out) = logits_out {
            logits(*s.rows.last().unwrap(), self.vocab, out);
        }
        Ok(())
    }
    fn supports_embeds(&self) -> bool {
        true
    }
    fn forward_embeds(&self, slot: &mut dyn SlotState, embeds: &[f32], n: usize, pos: usize, deepstack: Option<&[&[f32]]>, logits_out: Option<&mut [f32]>) -> Result<()> {
        let s = slot.as_any_mut().downcast_mut::<MockVisionSlot>().ok_or_else(|| Error::invalid("not a mock slot"))?;
        s.rows.truncate(pos);
        let dim = self.dim;
        for i in 0..n {
            let mut bits = 0u64;
            for j in 0..dim {
                bits = bits.wrapping_mul(1099511628211).wrapping_add(u64::from(embeds[i * dim + j].to_bits()));
            }
            let prev = if pos + i == 0 { SEED } else { s.rows[pos + i - 1] };
            s.rows.push(mix(prev, bits, pos + i));
        }
        self.rec.lock().unwrap().calls.push(RecCall {
            kind: "embeds",
            pos,
            n,
            wants_logits: logits_out.is_some(),
            deepstack: deepstack.is_some(),
            deepstack_first: deepstack.and_then(|d| d.first()).and_then(|d| d.first()).copied(),
            embeds: embeds[..n * dim].to_vec(),
        });
        if let Some(out) = logits_out {
            logits(*s.rows.last().unwrap(), self.vocab, out);
        }
        Ok(())
    }
    fn set_rope_positions(&self, _slot: &mut dyn SlotState, _from: usize, p: Option<&RopePositions>) -> Result<bool> {
        self.rec.lock().unwrap().ropes.push(p.cloned());
        Ok(true)
    }
}

impl SlotState for MockVisionSlot {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

fn greedy(max_tokens: i32) -> SamplingParams {
    SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, max_tokens, vec![]).unwrap()
}

const NEVER: &dyn Fn() -> bool = &|| false;

fn engine_with(arch: &Architecture, tok: Arc<Tokenizer>, model: Arc<MockVisionModel>) -> Engine {
    let backend = Backend::new(model as Arc<dyn Model>).unwrap();
    let tmpl = jllm_tokenizer::chat_template::ChatTemplate::for_model_type_with(&arch.core().model_type, Some(&tok)).unwrap();
    Engine::builder(backend, tok, arch.core(), &[257]).template(tmpl).build().unwrap()
}

#[test]
fn media_chat_and_engine_tiny_qwen25vl_end_to_end() {
    let (tok, arch, vc) = open_vc("tiny-vl.gguf", "mmproj-tiny-vl.gguf");
    let vc = Arc::new(vc);
    let model = MockVisionModel::new(&arch);
    let engine = engine_with(&arch, tok.clone(), model.clone());
    let img = image("tiny-vl-image.rgb");
    let messages = [Message::new("user", format!("{MARK}ab"))];

    // no projector loaded yet
    let e = err_msg(media_chat::render(&engine, &messages, false, std::slice::from_ref(&img)));
    assert!(e.contains("cannot see images"), "{e}");
    engine.set_vision(Some(vc.clone() as Arc<dyn MediaVision>), false);

    // MediaChat.render == VisionContext.build over engine.render_chat + prepare_prompt
    let mp = media_chat::render(&engine, &messages, false, std::slice::from_ref(&img)).unwrap();
    let ids = engine.prepare_prompt(&engine.render_chat(&messages, false, None).unwrap()).unwrap();
    let direct = vc.build(&ids, std::slice::from_ref(&img)).unwrap();
    assert_eq!(mp.tokens(), direct.tokens());
    assert_eq!(mp.identity(), direct.identity());
    assert_eq!(mp.non_causal(), direct.non_causal());
    assert_eq!(mp.rope().unwrap(), direct.rope().unwrap());
    assert_eq!(mp.spans().len(), 1);
    let sp = &mp.spans()[0];
    assert_eq!(sp.length, 12);
    assert_eq!(mp.tokens()[sp.start - 1], tok.token_id("<|vision_start|>"));
    assert_eq!(mp.tokens()[sp.end()], tok.token_id("<|vision_end|>"));
    let pad = tok.token_id("<|image_pad|>");
    assert!((sp.start..sp.end()).all(|i| mp.tokens()[i] == pad && mp.identity()[i] >= (1 << 30)));
    // M-RoPE of the picture and the text after it
    let rp = mp.rope().expect("M-RoPE prompt");
    let s0 = sp.start as i32;
    for j in 0..sp.length {
        assert_eq!(rp.t[sp.start + j], s0);
        assert_eq!(rp.h[sp.start + j], s0 + (j as i32) / 4);
        assert_eq!(rp.w[sp.start + j], s0 + (j as i32) % 4);
    }
    let after = sp.end();
    let next = s0 + 4;
    assert_eq!((rp.t[after], rp.h[after]), (next, next));
    assert_eq!(rp.tail_shift as i64, mp.len() as i64 - (next as i64 + (mp.len() - after) as i64));

    // wrong number of pictures
    let e = err_msg(media_chat::render(&engine, &messages, false, &[]));
    assert!(e.contains("placeholders"), "{e}");

    // generation: deterministic, picture cached by hash, another picture differs
    let r1 = engine.generate_media(&mp, &greedy(8), &Decoding::none(), 1, None, NEVER).unwrap().remove(0);
    let r1b = engine.generate_media(&mp, &greedy(8), &Decoding::none(), 1, None, NEVER).unwrap().remove(0);
    assert_eq!(r1.tokens.len(), 8);
    assert_eq!(r1.tokens, r1b.tokens);
    assert_eq!(r1b.stats.cached_tokens, mp.len() - 1, "the picture is cached by its hash");
    let rec = model.rec.lock().unwrap();
    assert!(rec.calls.iter().any(|c| c.wants_logits), "the last prefill pass asks for logits");
    let emb = rec.calls.iter().filter(|c| c.kind == "embeds").collect::<Vec<_>>();
    assert!(!emb.is_empty(), "the picture was fed as embeddings");
    // the first embed call of the request fed the span's rows
    assert_eq!(emb.first().unwrap().pos, sp.start);
    assert_eq!(emb.first().unwrap().n, sp.length);
    assert_eq!(emb.first().unwrap().embeds, sp.embeds);
    assert!(rec.ropes.iter().any(|r| r.as_ref() == mp.rope()), "M-RoPE positions reached the backend");
    drop(rec);

    let img2 = image("tiny-vl-image2.rgb");
    let other = media_chat::render(&engine, &messages, false, std::slice::from_ref(&img2)).unwrap();
    let r2 = engine.generate_media(&other, &greedy(8), &Decoding::none(), 1, None, NEVER).unwrap().remove(0);
    assert_eq!(r2.stats.cached_tokens, other.spans()[0].start, "another picture reuses only the text before it");
    let lp = Decoding { logprobs: true, ..Decoding::none() };
    let one = greedy(1);
    let la = engine.generate_media(&mp, &one, &lp, 1, None, NEVER).unwrap()[0].logprobs.as_ref().unwrap()[0].logprob;
    let lb = engine.generate_media(&other, &one, &lp, 1, None, NEVER).unwrap()[0].logprobs.as_ref().unwrap()[0].logprob;
    assert!((la - lb).abs() > 1e-6, "another picture changes the next-token distribution: {la} vs {lb}");

    // text after an M-RoPE request equals a fresh engine; rotary rows are restored
    let text_ids = [5, 6, 7, 8];
    let t1 = engine.generate(&text_ids, &greedy(4), &mut |_| Ok(()), NEVER).unwrap();
    let fresh_model = MockVisionModel::new(&arch);
    let fresh = engine_with(&arch, tok, fresh_model.clone());
    let t2 = fresh.generate(&text_ids, &greedy(4), &mut |_| Ok(()), NEVER).unwrap();
    assert_eq!(t1.tokens, t2.tokens);
    assert_eq!(t1.text, t2.text);
    let rec = model.rec.lock().unwrap();
    assert_eq!(rec.ropes.last().unwrap(), &None, "the rotary rows were restored to the plain table");
}

#[test]
fn media_chat_and_engine_qwen3vl_deepstack_end_to_end() {
    let or = oracles();
    let po = or.get("q3vl_prompt").unwrap();
    let (tok, arch, vc) = open_vc("tiny-q3vl.gguf", "mmproj-tiny-q3vl.gguf");
    let vc = Arc::new(vc);
    let model = MockVisionModel::new(&arch);
    let engine = engine_with(&arch, tok, model.clone());
    engine.set_vision(Some(vc as Arc<dyn MediaVision>), false);
    let img = image("q3vl-image.rgb");
    let messages = [Message::new("user", format!("{MARK}ab"))];
    let mp = media_chat::render(&engine, &messages, false, std::slice::from_ref(&img)).unwrap();
    let sp = &mp.spans()[0];
    assert_eq!(sp.hash, po.get("span").unwrap().str("hash", ""));
    let ds = sp.deepstack.as_ref().expect("deepstack span");
    assert_eq!(ds.len(), 1);
    assert_eq!(ds[0].len(), sp.embeds.len());
    let rp = mp.rope().unwrap();
    assert!(rp.interleaved && rp.e.is_some());
    let e = rp.e.as_ref().unwrap();
    assert!((sp.start..sp.end()).all(|j| e[j] == 0));
    assert!((0..sp.start).all(|i| e[i] as usize == i));
    let r = engine.generate_media(&mp, &greedy(8), &Decoding::none(), 1, None, NEVER).unwrap().remove(0);
    let rb = engine.generate_media(&mp, &greedy(8), &Decoding::none(), 1, None, NEVER).unwrap().remove(0);
    assert_eq!(r.tokens.len(), 8);
    assert_eq!(r.tokens, rb.tokens);
    assert_eq!(rb.stats.cached_tokens, mp.len() - 1);
    let rec = model.rec.lock().unwrap();
    let emb = rec.calls.iter().find(|c| c.kind == "embeds" && c.deepstack).expect("deepstack embeddings fed");
    assert_eq!(emb.deepstack_first, Some(ds[0][0]), "deepstack features are passed with the picture rows");
    assert!(rec.ropes.iter().any(|x| x.as_ref() == mp.rope()));
}

