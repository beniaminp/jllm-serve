//! D8: the media parity checks of `VisionTest` that need the real CPU backend instead of the mock backend used by
//! `tests/vision_v2_v3.rs`: `VisionTest.bidirectional`'s set oracle, `forwardEmbeds` == `forward(ids)`, explicit
//! identity and shifted M-RoPE positions, the Qwen3-VL deepstack's effect on the logits and the tiny Qwen2.5-VL model
//! end to end (prompt layout, deterministic generation, picture cache key, another picture changes the distribution,
//! and text after a picture request equals a fresh engine).
//!
//! The committed `tiny-vl.gguf` / `tiny-q3vl.gguf` files hold only the embedding tensor and tokenizer metadata (the Java
//! VisionTest oracle did not need the transformer weights). As `VisionTest.writeText` does at runtime, this test builds
//! random Q8_0 weights for the architecture parsed from those files, so the checks exercise the real `CpuModel`,
//! `VisionContext` and `MediaChat` paths without a large checkpoint.

mod common;

use common::*;
use jllm_cpu::{CpuModel, CpuOptions};
use jllm_engine::engine::{Decoding, Engine, MediaVision};
use jllm_engine::sampling::SamplingParams;
use jllm_formats::{QTensor, QTensorBuilder, QType, TensorSource};
use jllm_kv::KvDtype;
use jllm_media::diffusion::Rng;
use jllm_media::vision::media_chat::{self, MARK};
use jllm_media::vision::preprocess::Limits;
use jllm_media::vision::rgb::Rgb;
use jllm_media::vision::vision_context::{Options, VisionContext};
use jllm_metal::{MetalBackend, MetalOptions, OpenOptions, emu_lock, find_emulator_library};
use jllm_model::backend::{Backend, Model};
use jllm_model::gguf::GgufModel;
use jllm_model::model_weights::ModelWeights;
use jllm_model::rope::RopePositions;
use jllm_model::{Architecture, Attention, Mlp};
use jllm_tokenizer::chat_template::Message;
use jllm_tokenizer::Tokenizer;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

fn tiny_dir() -> PathBuf {
    dir("vision").join("tiny")
}

fn image(name: &str) -> Rgb {
    let b = std::fs::read(tiny_dir().join(name)).unwrap();
    Rgb::new(20, 12, b).unwrap()
}

fn cpu_options() -> CpuOptions {
    CpuOptions { ctx: 256, max_batch: 16, threads: 2, kv_dtype: KvDtype::F32, int8: false, deterministic: false }
}

// ------------------------------------------------------------------ synthetic tiny text checkpoints

struct Rng64(u64);

impl Rng64 {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn gauss(&mut self) -> f32 {
        (0..4).map(|_| self.unit() - 0.5).sum::<f32>() * 1.7
    }
}

fn q8_mat(rng: &mut Rng64, rows: usize, cols: usize) -> QTensor {
    assert!(cols.is_multiple_of(32), "cols {cols}");
    let bpr = cols / 32;
    let mut b = QTensorBuilder::new(QType::Q8_0, rows, cols);
    for r in 0..rows {
        let o = b.row_offset(r);
        for i in 0..bpr * 16 {
            b.data_mut()[o + i] = rng.next() as u8;
        }
        let so = b.scale_offset(r);
        for k in 0..bpr {
            let v = 0.0005 + rng.unit() * 0.002;
            b.data_mut()[so + 4 * k..so + 4 * k + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    b.finish()
}

fn vecf(rng: &mut Rng64, n: usize, base: f32, std: f32) -> Vec<f32> {
    (0..n).map(|_| base + std * rng.gauss()).collect()
}

struct MapSource {
    mats: HashMap<String, QTensor>,
    vecs: HashMap<String, Vec<f32>>,
}

impl MapSource {
    fn m(&mut self, name: &str, t: QTensor) {
        self.mats.insert(name.to_string(), t);
    }
    fn v(&mut self, name: &str, v: Vec<f32>) {
        self.vecs.insert(name.to_string(), v);
    }
}

impl TensorSource for MapSource {
    fn has(&self, name: &str) -> bool {
        self.mats.contains_key(name) || self.vecs.contains_key(name)
    }
    fn tensor(&self, name: &str) -> jllm_base::Result<QTensor> {
        self.mats.get(name).cloned().ok_or_else(|| jllm_base::Error::invalid(format!("no tensor {name}")))
    }
    fn floats(&self, name: &str) -> jllm_base::Result<Vec<f32>> {
        self.vecs.get(name).cloned().ok_or_else(|| jllm_base::Error::invalid(format!("no vector {name}")))
    }
}

/// The dense GQA checkpoint `VisionTest.writeText` / `writeText3` writes (Q8_0 random weights).
fn synthetic_weights(arch: &Architecture, seed: u64) -> Arc<ModelWeights> {
    let c = arch.core().clone();
    let dec = arch.as_decoder().expect("decoder architecture");
    let mut rng = Rng64(seed | 1);
    let mut src = MapSource { mats: HashMap::new(), vecs: HashMap::new() };
    src.m("model.embed_tokens.weight", q8_mat(&mut rng, c.vocab_size, c.dim));
    if !c.tied_embeddings {
        src.m("lm_head.weight", q8_mat(&mut rng, c.vocab_size, c.dim));
    }
    src.v("model.norm.weight", vecf(&mut rng, c.dim, 1.0, 0.1));
    for (l, s) in dec.layers.iter().enumerate() {
        let p = format!("model.layers.{l}.");
        src.v(&format!("{p}input_layernorm.weight"), vecf(&mut rng, c.dim, 1.0, 0.1));
        src.v(&format!("{p}{}.weight", s.norms.ffn_norm()), vecf(&mut rng, c.dim, 1.0, 0.1));
        if let Some(n) = s.norms.post_attn_norm() {
            src.v(&format!("{p}{n}.weight"), vecf(&mut rng, c.dim, 1.0, 0.1));
        }
        if let Some(n) = s.norms.post_mlp_norm() {
            src.v(&format!("{p}{n}.weight"), vecf(&mut rng, c.dim, 1.0, 0.1));
        }
        let a = format!("{p}self_attn.");
        match &s.attn {
            Attention::Gqa(g) => {
                src.m(&format!("{a}q_proj.weight"), q8_mat(&mut rng, g.q_dim(), c.dim));
                src.m(&format!("{a}k_proj.weight"), q8_mat(&mut rng, g.kv_dim(), c.dim));
                if !g.k_eq_v {
                    src.m(&format!("{a}v_proj.weight"), q8_mat(&mut rng, g.kv_dim(), c.dim));
                }
                if g.bias {
                    src.v(&format!("{a}q_proj.bias"), vecf(&mut rng, g.q_dim(), 0.0, 0.1));
                    src.v(&format!("{a}k_proj.bias"), vecf(&mut rng, g.kv_dim(), 0.0, 0.1));
                    if !g.k_eq_v {
                        src.v(&format!("{a}v_proj.bias"), vecf(&mut rng, g.kv_dim(), 0.0, 0.1));
                    }
                }
                if g.qk_norm {
                    src.v(&format!("{a}q_norm.weight"), vecf(&mut rng, g.head_dim, 1.0, 0.1));
                    src.v(&format!("{a}k_norm.weight"), vecf(&mut rng, g.head_dim, 1.0, 0.1));
                }
                if g.sinks {
                    src.v(&format!("{a}sinks"), vecf(&mut rng, g.heads, -0.5, 0.4));
                }
                src.m(&format!("{a}o_proj.weight"), q8_mat(&mut rng, c.dim, g.out_dim()));
                if g.out_bias {
                    src.v(&format!("{a}o_proj.bias"), vecf(&mut rng, c.dim, 0.0, 0.1));
                }
            }
            Attention::Mla(_) => panic!("synthetic_weights handles GQA only"),
        }
        match &s.mlp {
            Mlp::Dense(d) => {
                let rows = if d.act.gated() { 2 * d.hidden } else { d.hidden };
                src.m(&format!("{p}mlp.gate_up"), q8_mat(&mut rng, rows, c.dim));
                src.m(&format!("{p}mlp.down_proj.weight"), q8_mat(&mut rng, c.dim, d.hidden));
            }
            Mlp::Moe(_) => panic!("synthetic_weights handles dense MLPs only"),
        }
    }
    let w = ModelWeights::of(arch.clone(), QType::Q8_0, &src, Box::new(()), 0)
        .unwrap_or_else(|e| panic!("synthetic weights: {e}"));
    Arc::new(w)
}

fn tiny_text(text_gguf: &str, seed: u64) -> (GgufModel, Architecture, Arc<ModelWeights>, Arc<CpuModel>, Arc<Tokenizer>) {
    let gm = GgufModel::open(&tiny_dir().join(text_gguf)).unwrap();
    let arch = gm.architecture().clone();
    let tok = Arc::new(gm.tokenizer().unwrap());
    let weights = synthetic_weights(&arch, seed);
    let model = Arc::new(CpuModel::new(weights.clone(), cpu_options()).unwrap());
    (gm, arch, weights, model, tok)
}

fn max_abs(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "lengths differ");
    a.iter().zip(b).map(|(x, y)| f64::from(*x - *y).abs()).fold(0.0, f64::max)
}

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

/// The logits of one text token after `[two ids, the picture rows at one shared position]`, both ways (Java
/// `VisionTest.after`).
fn after(model: &Arc<CpuModel>, rp: &RopePositions, rows: &[f32], n: usize, bidir: bool) -> Vec<f32> {
    let mut backend = Backend::new(model.clone() as Arc<dyn Model>).unwrap();
    let vocab = model.weights().arch.core().vocab_size;
    backend.set_rope_positions(0, Some(rp)).unwrap();
    backend.forward(&[3, 4], 0, None).unwrap();
    if bidir {
        let m = backend.model().clone();
        let slot = backend.slot_mut();
        m.forward_embeds_bidirectional(slot, rows, n, 2, None).unwrap();
    } else {
        backend.forward_embeds(rows, n, 2, None, None).unwrap();
    }
    let mut out = vec![0f32; vocab];
    backend.forward(&[9], 2 + n, Some(&mut out)).unwrap();
    backend.set_rope_positions(0, None).unwrap();
    out
}

/// `VisionTest.bidirectional`: the 'set' oracle. Give the n rows of a picture the same rotary position; with
/// attention that runs both ways inside the picture, permuting the rows cannot change what the text after it sees,
/// while with causal attention it does.
#[test]
fn vision_test_bidirectional_real_cpu_backend() {
    let (gm, _arch, _weights, model, _tok) = tiny_text("tiny-vl.gguf", 3);
    let c = gm.architecture().core();
    let (dim, vocab) = (c.dim, c.vocab_size);
    let n = 6usize;
    let ctx = 256usize;
    let mut rows = Rng::new(3).normal(n * dim);
    for v in &mut rows {
        *v *= 0.5;
    }
    let mut reversed = vec![0f32; rows.len()];
    for i in 0..n {
        reversed[i * dim..(i + 1) * dim].copy_from_slice(&rows[(n - 1 - i) * dim..(n - i) * dim]);
    }
    let mut pos = vec![0i32; ctx];
    for (i, p) in pos.iter_mut().enumerate() {
        *p = if i < 2 { i as i32 } else if i < 2 + n { 2 } else { (i - n + 1) as i32 };
    }
    let rp = RopePositions::new(pos.clone(), pos.clone(), pos, None, [4, 6, 6], false, 0).unwrap();
    assert!(model_supports_bidir(&model));
    let c0 = after(&model, &rp, &rows, n, true);
    let c1 = after(&model, &rp, &reversed, n, true);
    let u0 = after(&model, &rp, &rows, n, false);
    let u1 = after(&model, &rp, &reversed, n, false);
    assert_eq!(c0.len(), vocab);
    let both = max_abs(&c0, &c1);
    let causal = max_abs(&u0, &u1);
    let different = max_abs(&c0, &u0);
    eprintln!("VisionTest.bidirectional CPU: both-ways order diff {both:.3e}, causal {causal:.3e}, both vs causal {different:.3e}");
    assert!(both < 1e-4, "both ways, the order of a picture's rows does not matter: max diff {both}");
    assert!(causal > 1e-3, "causal attention depends on the order: max diff {causal}");
    assert!(different > 1e-3, "both ways is not causal attention: max diff {different}");
}

fn model_supports_bidir(model: &Arc<CpuModel>) -> bool {
    model.supports_bidirectional_span()
}

/// `VisionTest.tinyModel`: `forwardEmbeds` with the embedding rows of some ids equals `forward(ids)`, and explicit
/// identity rotary positions give the same plain logits bit for bit; shifted positions change the logits, are reported
/// as custom, and restoring the plain table brings the plain logits back.
#[test]
fn vision_test_forward_embeds_and_rope_positions_real_cpu_backend() {
    let (gm, _arch, weights, model, _tok) = tiny_text("tiny-vl.gguf", 5);
    let c = gm.architecture().core();
    let (dim, vocab) = (c.dim, c.vocab_size);
    let seq = [10u32, 20, 30, 40];
    let mut b = Backend::new(model.clone() as Arc<dyn Model>).unwrap();
    assert!(b.supports_embeds(), "CpuModel accepts embeddings");
    let mut want = vec![0f32; vocab];
    b.forward(&seq, 0, Some(&mut want)).unwrap();
    let mut rows = vec![0f32; seq.len() * dim];
    for (i, &id) in seq.iter().enumerate() {
        weights.embed.dequantize_row(id as usize, &mut rows[i * dim..(i + 1) * dim]);
    }
    let mut got = vec![0f32; vocab];
    b.forward_embeds(&rows, seq.len(), 0, None, Some(&mut got)).unwrap();
    assert_eq!(want, got, "forwardEmbeds with the embedding rows of some ids equals forward(ids)");

    // explicit identity positions: bit for bit the plain logits
    let mut b = Backend::new(model.clone() as Arc<dyn Model>).unwrap();
    let seq6 = [3u32, 4, 5, 6, 7, 8];
    let mut base = vec![0f32; vocab];
    b.forward(&seq6, 0, Some(&mut base)).unwrap();
    let ident: Vec<i32> = (0..300).collect();
    let rp = RopePositions::new(ident.clone(), ident.clone(), ident, None, [4, 6, 6], false, 0).unwrap();
    b.set_rope_positions(0, Some(&rp)).unwrap();
    let mut same = vec![0f32; vocab];
    b.forward(&seq6, 0, Some(&mut same)).unwrap();
    assert_eq!(base, same, "explicit identity positions give the plain logits, bit for bit");

    let shifted: Vec<i32> = (0..300).map(|i| if i < 3 { i } else { i + 5 }).collect();
    let rp = RopePositions::new(shifted.clone(), shifted.clone(), shifted, None, [4, 6, 6], false, -5).unwrap();
    b.set_rope_positions(0, Some(&rp)).unwrap();
    let mut moved = vec![0f32; vocab];
    b.forward(&seq6, 0, Some(&mut moved)).unwrap();
    assert_ne!(base, moved, "shifted positions change the logits");
    assert!(b.rope_positions_custom(), "shifted positions are reported as custom");
    b.set_rope_positions(0, None).unwrap();
    let mut restored = vec![0f32; vocab];
    b.forward(&seq6, 0, Some(&mut restored)).unwrap();
    assert_eq!(base, restored, "plain positions restored: the plain logits again");
    assert!(!b.rope_positions_custom());
}

/// `VisionTest.qwen3Vl`'s CPU assertion: the Qwen3-VL deepstack features change the logits. The tiny Qwen3-VL text
/// architecture has one deepstack layer; the random synthetic weights are enough for the backend check.
#[test]
fn vision_test_qwen3vl_deepstack_changes_logits_real_cpu_backend() {
    let (_gm, arch, _weights, model, tok) = tiny_text("tiny-q3vl.gguf", 15);
    let vc = VisionContext::open(
        &tiny_dir().join("mmproj-tiny-q3vl.gguf"),
        tok,
        &arch,
        Options::new("cpu", 2, Limits::NONE, 16),
    )
    .unwrap();
    let img = image("q3vl-image.rgb");
    let ids = [5, 6, jllm_tokenizer::IMAGE_MARK, 7, 8];
    let mp = vc.build(&ids, &[img]).unwrap();
    let sp = &mp.spans()[0];
    let ds = sp.deepstack.as_ref().expect("deepstack span");
    let ds_refs: Vec<&[f32]> = ds.iter().map(|v| v.as_slice()).collect();
    let mut plain = vec![0f32; arch.core().vocab_size];
    let mut with = vec![0f32; arch.core().vocab_size];
    let mut b = Backend::new(model.clone() as Arc<dyn Model>).unwrap();
    b.forward_embeds(&sp.embeds, sp.length, 0, None, Some(&mut plain)).unwrap();
    let mut b = Backend::new(model.clone() as Arc<dyn Model>).unwrap();
    b.forward_embeds(&sp.embeds, sp.length, 0, Some(&ds_refs), Some(&mut with)).unwrap();
    assert_ne!(plain, with, "deepstack features change the logits");
    eprintln!(
        "qwen3vl deepstack CPU: max |plain| {:.3e}, max |with| {:.3e}, argmax {} vs {}",
        plain.iter().fold(0f32, |m, v| m.max(v.abs())),
        with.iter().fold(0f32, |m, v| m.max(v.abs())),
        argmax(&plain),
        argmax(&with)
    );
}

/// The same Qwen3-VL deepstack check on the Metal text backend (`MetalBackend::forwardEmbeds`): image embeddings and
/// deepstack features from the CPU projector run through the emulator and match the CPU backend's logits.
fn qwen3vl_deepstack_metal(open: OpenOptions, label: &str) {
    let (_gm, arch, weights, cpu_model, tok) = tiny_text("tiny-q3vl.gguf", 15);
    let vc = VisionContext::open(
        &tiny_dir().join("mmproj-tiny-q3vl.gguf"),
        tok,
        &arch,
        Options::new("cpu", 2, Limits::NONE, 16),
    )
    .unwrap();
    let img = image("q3vl-image.rgb");
    let ids = [5, 6, jllm_tokenizer::IMAGE_MARK, 7, 8];
    let mp = vc.build(&ids, &[img]).unwrap();
    let sp = &mp.spans()[0];
    let ds = sp.deepstack.as_ref().expect("deepstack span");
    let ds_refs: Vec<&[f32]> = ds.iter().map(|v| v.as_slice()).collect();
    let vocab = arch.core().vocab_size;

    let run = |model: Arc<dyn Model>, with_ds: bool| -> Vec<f32> {
        let mut b = Backend::new(model).unwrap();
        let mut logits = vec![0f32; vocab];
        let d = if with_ds { Some(ds_refs.as_slice()) } else { None };
        b.forward_embeds(&sp.embeds, sp.length, 0, d, Some(&mut logits)).unwrap();
        logits
    };
    let cpu_plain = run(cpu_model.clone() as Arc<dyn Model>, false);
    let cpu_with = run(cpu_model.clone() as Arc<dyn Model>, true);

    let dir = tempfile::tempdir().unwrap();
    let mut opts = MetalOptions::new(256, 16, KvDtype::F32);
    opts.open = open;
    opts.tuner_cache = Some(dir.path().join("metal-tuning.properties"));
    let metal = Arc::new(MetalBackend::new(weights, opts).unwrap());
    let m_plain = run(metal.clone() as Arc<dyn Model>, false);
    let m_with = run(metal.clone() as Arc<dyn Model>, true);
    assert_ne!(m_plain, m_with, "{label}: deepstack features change the Metal logits");
    let scale = cpu_with
        .iter()
        .chain(cpu_plain.iter())
        .fold(1.0f64, |m, &v| m.max(f64::from(v.abs())));
    let d_plain = max_abs(&cpu_plain, &m_plain);
    let d_with = max_abs(&cpu_with, &m_with);
    eprintln!(
        "{label} qwen3vl deepstack Metal vs CPU: plain {d_plain:.3e}, with deepstack {d_with:.3e} (scale {scale:.3e}), argmax {} vs {}",
        argmax(&cpu_with),
        argmax(&m_with)
    );
    assert!(d_plain <= 1e-3 * scale + 2e-4, "{label}: Metal plain logits differ from CPU: {d_plain} of {scale}");
    assert!(d_with <= 1e-3 * scale + 2e-4, "{label}: Metal deepstack logits differ from CPU: {d_with} of {scale}");
    assert_eq!(argmax(&cpu_with), argmax(&m_with), "{label}: same argmax with deepstack");

    // the Metal backend validates the deepstack row length like the CPU
    let mut b = Backend::new(metal as Arc<dyn Model>).unwrap();
    let e = b.forward_embeds(&sp.embeds[..sp.length * 128], sp.length, 0, Some(&[&[0f32; 1]]), None).unwrap_err().to_string();
    let expected_len = sp.length * arch.core().dim;
    assert_eq!(e, format!("deepstack row has 1 values, expected {expected_len}"));
}

/// The same Qwen3-VL deepstack check on the Metal text backend (`MetalBackend::forwardEmbeds`): image embeddings and
/// deepstack features from the CPU projector run through the emulator and match the CPU backend's logits.
#[test]
fn vision_test_qwen3vl_deepstack_metal_matches_cpu() {
    if find_emulator_library().is_none() {
        eprintln!("SKIP: libjllm_metal_emu not found (run scripts/build-metal-emu.sh, copy it to rust/fixtures/cache/metal-emu/)");
        return;
    }
    let _g = emu_lock();
    qwen3vl_deepstack_metal(OpenOptions::emulator(), "emulator");
}

#[test]
fn vision_test_qwen3vl_deepstack_metal_hardware_matches_cpu() {
    let open = OpenOptions { emulator: Some(false), lib: None };
    if !jllm_metal::metal::available(&open) {
        eprintln!("SKIP: no Metal GPU on this machine");
        return;
    }
    if let Err(e) = jllm_metal::Metal::create_kernels(&open) {
        eprintln!("SKIP: Metal GPU unavailable: {e}");
        return;
    }
    qwen3vl_deepstack_metal(open, "hardware");
}

fn greedy(max_tokens: i32) -> SamplingParams {
    SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, max_tokens, vec![]).unwrap()
}

const NEVER: &dyn Fn() -> bool = &|| false;

/// `VisionTest.tinyModel` end to end on the real CPU backend (not the mock): the prompt renders through
/// `MediaChat`, generation is deterministic, the picture is cached by its hash, another picture changes the next-token
/// distribution, and a text request after an M-RoPE request equals a fresh engine.
#[test]
fn vision_test_tiny_model_real_cpu_backend_end_to_end() {
    let (gm, arch, weights, model, tok) = tiny_text("tiny-vl.gguf", 5);
    let vc = Arc::new(
        VisionContext::open(
            &tiny_dir().join("mmproj-tiny-vl.gguf"),
            tok.clone(),
            &arch,
            Options::new("cpu", 2, Limits::NONE, 16),
        )
        .unwrap(),
    );
    let backend = Backend::new(model.clone() as Arc<dyn Model>).unwrap();
    let engine = Engine::builder(backend, tok.clone(), arch.core(), &[257]).build().unwrap();
    engine.set_vision(Some(vc as Arc<dyn MediaVision>), false);
    let img = image("tiny-vl-image.rgb");
    let messages = [Message::new("user", format!("{MARK}ab"))];
    let mp = media_chat::render(&engine, &messages, false, std::slice::from_ref(&img)).unwrap();
    let sp = &mp.spans()[0];
    assert_eq!(sp.length, 12);
    assert_eq!(mp.tokens()[sp.start - 1], tok.token_id("<|vision_start|>"));
    assert_eq!(mp.tokens()[sp.end()], tok.token_id("<|vision_end|>"));
    assert!(mp.rope().is_some());
    assert!(mp.tokens()[..].len() > sp.end());
    let _ = gm;

    let r1 = engine.generate_media(&mp, &greedy(8), &Decoding::none(), 1, None, NEVER).unwrap().remove(0);
    let r1b = engine.generate_media(&mp, &greedy(8), &Decoding::none(), 1, None, NEVER).unwrap().remove(0);
    assert_eq!(r1.tokens.len(), 8);
    assert_eq!(r1.tokens, r1b.tokens, "the same picture twice gives the same answer");
    assert_eq!(r1b.stats.cached_tokens, mp.len() - 1, "the second request reuses the prompt but its last token");

    let img2 = image("tiny-vl-image2.rgb");
    let other = media_chat::render(&engine, &messages, false, &[img2]).unwrap();
    let r2 = engine.generate_media(&other, &greedy(8), &Decoding::none(), 1, None, NEVER).unwrap().remove(0);
    assert_eq!(r2.stats.cached_tokens, other.spans()[0].start, "another picture reuses the text before it only");
    let lp = Decoding { logprobs: true, ..Decoding::none() };
    let one = greedy(1);
    let la = engine.generate_media(&mp, &one, &lp, 1, None, NEVER).unwrap()[0].logprobs.as_ref().unwrap()[0].logprob;
    let lb = engine.generate_media(&other, &one, &lp, 1, None, NEVER).unwrap()[0].logprobs.as_ref().unwrap()[0].logprob;
    assert!((la - lb).abs() > 1e-6, "another picture changes the next-token distribution: {la} vs {lb}");

    // text after the M-RoPE request: rotary rows restored, same answer as a fresh engine
    let text_ids = [5i32, 6, 7, 8];
    let t1 = engine.generate(&text_ids, &greedy(4), &mut |_| Ok(()), NEVER).unwrap();
    let fresh_model = Arc::new(CpuModel::new(weights.clone(), cpu_options()).unwrap());
    let fresh_backend = Backend::new(fresh_model as Arc<dyn Model>).unwrap();
    let fresh = Engine::builder(fresh_backend, tok, arch.core(), &[257]).build().unwrap();
    let t2 = fresh.generate(&text_ids, &greedy(4), &mut |_| Ok(()), NEVER).unwrap();
    assert_eq!(t1.tokens, t2.tokens);
    assert_eq!(t1.text, t2.text);
}
