//! C6b acceptance tests: synthetic tiny models of the special decoder families built in memory (the configs of
//! `fixtures/model/arch/tiny-*.json`): mixture-of-experts layers and the three routers, DeepSeek latent attention,
//! attention sinks / chunked attention / temperature, Gemma 4's per-layer head shapes, K = V, value norm, layer scalar
//! and soft cap; the batched passes, embeddings and deepstack, custom rope positions, rollback, the greedy pipe, saved /
//! copied / while-serving state; the paged backend (C5) through `CpuModel` and the real `deepseek-v3.gguf` tiny fixture
//! (graceful skip if missing).
#![allow(clippy::needless_range_loop)]

mod common;
use common::{Rng, bits};
use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
use jllm_formats::{QTensor, QTensorBuilder, QType, TensorSource};
use jllm_kv::KvDtype;
use jllm_model::backend::{Backend, Model, SegmentLogits};
use jllm_model::model_weights::ModelWeights;
use jllm_model::rope::RopePositions;
use jllm_model::weights::has_router_bias;
use jllm_model::{Architecture, Attention};
use jllm_model::mlp::Mlp;
use std::collections::HashMap;
use std::sync::Arc;

fn fixture_arch(name: &str) -> Option<Architecture> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/model/arch").join(format!("{name}.json"));
    if !p.is_file() {
        eprintln!("SKIP: {} missing", p.display());
        return None;
    }
    Some(Architecture::parse_text(&std::fs::read_to_string(&p).unwrap()).unwrap())
}

fn mat(rng: &mut Rng, rows: usize, cols: usize) -> QTensor {
    assert!(cols.is_multiple_of(32));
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

fn vecf(rng: &mut Rng, n: usize, base: f32, std: f32) -> Vec<f32> {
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

fn build_weights(name: &str, scalar: Option<f32>) -> Option<Arc<ModelWeights>> {
    let arch = fixture_arch(name)?;
    let c = arch.core().clone();
    let dec = arch.as_decoder().expect("decoder config");
    let mut rng = Rng(0x1234_abcd_0000_0001u64 ^ (name.bytes().fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(b as u64))));
    let mut src = MapSource { mats: HashMap::new(), vecs: HashMap::new() };
    src.m("model.embed_tokens.weight", mat(&mut rng, c.vocab_size, c.dim));
    if !c.tied_embeddings {
        src.m("lm_head.weight", mat(&mut rng, c.vocab_size, c.dim));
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
                src.m(&format!("{a}q_proj.weight"), mat(&mut rng, g.q_dim(), c.dim));
                src.m(&format!("{a}k_proj.weight"), mat(&mut rng, g.kv_dim(), c.dim));
                if !g.k_eq_v {
                    src.m(&format!("{a}v_proj.weight"), mat(&mut rng, g.kv_dim(), c.dim));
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
                src.m(&format!("{a}o_proj.weight"), mat(&mut rng, c.dim, g.out_dim()));
                if g.out_bias {
                    src.v(&format!("{a}o_proj.bias"), vecf(&mut rng, c.dim, 0.0, 0.1));
                }
            }
            Attention::Mla(m) => {
                let qk = m.qk_dim();
                if m.q_lora_rank > 0 {
                    src.m(&format!("{a}q_a_proj.weight"), mat(&mut rng, m.q_lora_rank, c.dim));
                    src.v(&format!("{a}q_a_layernorm.weight"), vecf(&mut rng, m.q_lora_rank, 1.0, 0.1));
                    src.m(&format!("{a}q_b_proj.weight"), mat(&mut rng, m.heads * qk, m.q_lora_rank));
                } else {
                    src.m(&format!("{a}q_proj.weight"), mat(&mut rng, m.heads * qk, c.dim));
                }
                src.m(&format!("{a}kv_a_latent.weight"), mat(&mut rng, m.kv_lora_rank, c.dim));
                src.m(&format!("{a}k_pe_proj.weight"), mat(&mut rng, m.rope, c.dim));
                src.v(&format!("{a}kv_a_layernorm.weight"), vecf(&mut rng, m.kv_lora_rank, 1.0, 0.1));
                src.m(
                    &format!("{a}kv_b_proj.weight"),
                    mat(&mut rng, m.heads * (m.nope + m.v_dim), m.kv_lora_rank),
                );
                src.m(&format!("{a}o_proj.weight"), mat(&mut rng, c.dim, m.heads * m.v_dim));
            }
        }
        match &s.mlp {
            Mlp::Dense(d) => {
                let rows = if d.act.gated() { 2 * d.hidden } else { d.hidden };
                src.m(&format!("{p}mlp.gate_up"), mat(&mut rng, rows, c.dim));
                src.m(&format!("{p}mlp.down_proj.weight"), mat(&mut rng, c.dim, d.hidden));
            }
            Mlp::Moe(m) => {
                src.v(&format!("{p}mlp.router"), vecf(&mut rng, m.experts * c.dim, 0.0, 0.08));
                if has_router_bias(m) {
                    src.v(&format!("{p}mlp.router_bias"), vecf(&mut rng, m.experts, 0.0, 0.1));
                }
                src.m(&format!("{p}mlp.experts.gate_up"), mat(&mut rng, m.experts * 2 * m.moe_dim, c.dim));
                src.m(&format!("{p}mlp.experts.down"), mat(&mut rng, m.experts * c.dim, m.moe_dim));
                if let Some(sh) = m.shared {
                    src.m(&format!("{p}mlp.shared.gate_up"), mat(&mut rng, 2 * sh.hidden, c.dim));
                    src.m(&format!("{p}mlp.shared.down"), mat(&mut rng, c.dim, sh.hidden));
                }
                if m.spec.bias {
                    src.v(&format!("{p}mlp.experts.gate_up_bias"), vecf(&mut rng, m.experts * 2 * m.moe_dim, 0.0, 0.05));
                    src.v(&format!("{p}mlp.experts.down_bias"), vecf(&mut rng, m.experts * c.dim, 0.0, 0.05));
                }
            }
        }
        if let Some(sc) = scalar {
            src.v(&format!("{p}layer_scalar"), vec![sc * (1.0 + 0.03 * l as f32)]);
        }
    }
    let w = ModelWeights::of(arch, QType::Q8_0, &src, Box::new(()), 0).unwrap_or_else(|e| panic!("{name}: {e}"));
    Some(Arc::new(w))
}

fn opts(ctx: usize, max_batch: usize, dtype: KvDtype, int8: bool, deterministic: bool) -> CpuOptions {
    CpuOptions { ctx, max_batch, threads: 3, kv_dtype: dtype, int8, deterministic }
}

fn model_of(name: &str, scalar: Option<f32>, o: CpuOptions) -> Option<CpuModel> {
    let w = build_weights(name, scalar)?;
    Some(CpuModel::new(w, o).unwrap_or_else(|e| panic!("{name}: {e}")))
}

fn run_prompt(model: &CpuModel, prompt: &[u32], chunk: usize) -> Vec<f32> {
    let vocab = model.weights().arch.core().vocab_size;
    let mut slot = model.new_slot().unwrap();
    let mut logits = vec![0f32; vocab];
    let mut pos = 0;
    while pos < prompt.len() {
        let n = chunk.min(prompt.len() - pos);
        let last = pos + n == prompt.len();
        model.forward(&mut *slot, &prompt[pos..pos + n], pos, last.then_some(&mut logits[..])).unwrap();
        pos += n;
    }
    logits
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

fn max_abs(a: &[f32]) -> f32 {
    a.iter().fold(0f32, |m, v| m.max(v.abs()))
}

fn argmax(a: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..a.len() {
        if a[i] > a[best] {
            best = i;
        }
    }
    best as u32
}

#[test]
fn synthetic_special_families_run_and_agree_across_paths() {
    for name in [
        "tiny-gptoss",
        "tiny-llama4",
        "tiny-gemma4",
        "tiny-qwen3moe",
        "tiny-deepseek_v3",
        "tiny-gemma2",
        "tiny-gemma3",
        "tiny-qwen2",
        "tiny-llama",
        "tiny-glm4",
    ] {
        let Some(plain) = model_of(name, Some(0.75), opts(128, 16, KvDtype::F32, false, false)) else { continue };
        let det = model_of(name, Some(0.75), opts(128, 16, KvDtype::F32, false, true)).unwrap();
        let vocab = plain.weights().arch.core().vocab_size;
        let prompt: Vec<u32> = (0..11).map(|i| (1 + i * 17) as u32 % vocab as u32).collect();
        let l1 = run_prompt(&plain, &prompt, 16);
        let l2 = run_prompt(&plain, &prompt, 4);
        let ld = run_prompt(&det, &prompt, 16);
        assert!(l1.iter().all(|v| v.is_finite()), "{name}: non-finite logits");
        let scale = max_abs(&l1).max(1.0);
        assert!(max_diff(&l1, &l2) < 1e-2 * scale, "{name}: prefill cut differs {} (scale {scale})", max_diff(&l1, &l2));
        assert!(max_diff(&l1, &ld) < 1e-2 * scale, "{name}: deterministic differs {} (scale {scale})", max_diff(&l1, &ld));
        assert_eq!(argmax(&l1), argmax(&l2), "{name}: argmax changed by prefill cut");
        // int8 activations against the float path (the acceptance bound of GgufBackendsTest: 5% of the logit magnitude)
        let int8m = model_of(name, Some(0.75), opts(128, 16, KvDtype::F32, true, false)).unwrap();
        let l8 = run_prompt(&int8m, &prompt, 16);
        let d8 = max_diff(&l1, &l8);
        assert!(d8 < 0.05 * scale.max(1.0), "{name}: int8 activations vs float differ {d8} (scale {scale})");
        assert!(l8.iter().all(|v| v.is_finite()), "{name}: non-finite int8 logits");
        let dec = plain.weights().decoder().unwrap();
        let expect_batch = dec.uniform_shape() && matches!(dec.layers[0].attn, Attention::Gqa(_));
        let _ = dec;

        // batched pass over three slots equals three sequential decodes (bit for bit or float rounding)
        let o = opts(128, 16, KvDtype::F32, false, false);
        let shared: Arc<dyn Model> = Arc::new(model_of(name, Some(0.75), o).unwrap());
        let mut slots: Vec<Backend> = (0..3).map(|_| Backend::new(shared.clone()).unwrap()).collect();
        let tokens: Vec<u32> = (0..3).map(|i| (5 + i as u32 * 3) % vocab as u32).collect();
        let positions = [8usize, 9, 10];
        let mut sequential = vec![vec![0f32; vocab]; 3];
        {
            let mut tmp: Vec<Backend> = (0..3).map(|_| Backend::new(shared.clone()).unwrap()).collect();
            for i in 0..3 {
                tmp[i].forward(&prompt[..8 + i], 0, None).unwrap();
                tmp[i].forward(&[tokens[i]], positions[i], Some(&mut sequential[i])).unwrap();
            }
        }
        let mut logits = vec![vec![0f32; vocab]; 3];
        {
            for i in 0..3 {
                slots[i].forward(&prompt[..8 + i], 0, None).unwrap();
            }
            let mut refs: Vec<&mut Backend> = slots.iter_mut().collect();
            let mut lrefs: Vec<&mut [f32]> = logits.iter_mut().map(|v| v.as_mut_slice()).collect();
            let ok = Backend::forward_batch(&mut refs, &tokens, &positions, &mut lrefs).unwrap();
            assert_eq!(ok, expect_batch, "{name}: forward_batch verdict");
            if ok {
                let md = (0..3).map(|i| max_diff(&sequential[i], &logits[i])).fold(0f32, f32::max);
                assert!(md < 1e-2 * scale, "{name}: forward_batch differs {md}");
            }
        }
        // mixed pass
        let shared2: Arc<dyn Model> = Arc::new(model_of(name, Some(0.75), opts(128, 16, KvDtype::F32, false, false)).unwrap());
        let mut bout: Vec<Backend> = (0..3).map(|_| Backend::new(shared2.clone()).unwrap()).collect();
        let mut alone: Vec<Vec<f32>> = vec![vec![0f32; vocab]; 3];
        for i in 0..3 {
            bout[i].forward(&prompt[..8 + i], 0, None).unwrap();
            bout[i].forward(&[tokens[i]], positions[i], Some(&mut alone[i])).unwrap();
        }
        // fresh slots for the mixed pass
        let mut mix0 = Backend::new(shared2.clone()).unwrap();
        let mut mix1 = Backend::new(shared2.clone()).unwrap();
        let mut mix2 = Backend::new(shared2.clone()).unwrap();
        mix0.forward(&prompt[..8], 0, None).unwrap();
        mix1.forward(&prompt[..9], 0, None).unwrap();
        mix2.forward(&prompt[..10], 0, None).unwrap();
        let mut o0 = vec![0f32; vocab];
        let mut o1 = vec![0f32; vocab];
        let mut o2 = vec![0f32; vocab];
        {
            let mut segs = [
                mix0.segment(&tokens[0..1], positions[0], SegmentLogits::Last(&mut o0)),
                mix1.segment(&tokens[1..2], positions[1], SegmentLogits::Last(&mut o1)),
                mix2.segment(&tokens[2..3], positions[2], SegmentLogits::Last(&mut o2)),
            ];
            let ok = shared2.forward_mixed(&mut segs).unwrap();
            assert_eq!(ok, expect_batch, "{name}: forward_mixed verdict");
            let special = plain.weights().decoder().is_ok_and(|d| jllm_cpu::cpu_backend::any_special(d, 128));
            if ok && !special {
                let outs = [o0, o1, o2];
                let md = (0..3).map(|i| max_diff(&alone[i], &outs[i])).fold(0f32, f32::max);
                assert!(md < 1e-2 * scale, "{name}: forward_mixed differs {md}");
            } else if ok {
                let outs = [o0, o1, o2];
                assert!(outs.iter().all(|row| row.iter().all(|v| v.is_finite())), "{name}: mixed logits finite");
            }
        }
    }
}

#[test]
fn embeddings_deepstack_custom_rope_rollback_greedy_pipe_and_state() {
    let name = "tiny-qwen3moe"; // GQA + MoE (also exercises batched MoE) with a small config
    let Some(model) = model_of(name, Some(0.75), opts(128, 16, KvDtype::F32, false, false)) else {
        // fall back to a real tiny file if the arch fixture is gone
        return;
    };
    let vocab = model.weights().arch.core().vocab_size;
    let dim = model.weights().arch.core().dim;
    let prompt = [3u32, 9, 27, 81];
    let logits = run_prompt(&model, &prompt, 16);

    // embeddings: dequantize the embedding rows and feed them; the logits equal feeding the ids
    let mut emb = vec![0f32; prompt.len() * dim];
    for (t, &tok) in prompt.iter().enumerate() {
        model.weights().embed.dequantize_row(tok as usize, &mut emb[t * dim..(t + 1) * dim]);
    }
    let mut slot = model.new_slot().unwrap();
    let mut l_emb = vec![0f32; vocab];
    model.forward_embeds(&mut *slot, &emb, prompt.len(), 0, None, Some(&mut l_emb)).unwrap();
    assert_eq!(bits(&logits), bits(&l_emb), "forward_embeds equals token forward");
    let ds: Vec<Vec<f32>> = (0..model.weights().layers.len()).map(|_| vec![0f32; prompt.len() * dim]).collect();
    let dsr: Vec<&[f32]> = ds.iter().map(|v| v.as_slice()).collect();
    let mut slot = model.new_slot().unwrap();
    let mut l_ds = vec![0f32; vocab];
    model.forward_embeds(&mut *slot, &emb, prompt.len(), 0, Some(&dsr), Some(&mut l_ds)).unwrap();
    assert_eq!(bits(&l_ds), bits(&l_emb), "zero deepstack features change nothing");
    // non-zero deepstack features change the hidden state: the logits move
    let mut ds2 = ds.clone();
    ds2[0][..dim].fill(0.1);
    let dsr2: Vec<&[f32]> = ds2.iter().map(|v| v.as_slice()).collect();
    let mut slot = model.new_slot().unwrap();
    let mut l_ds2 = vec![0f32; vocab];
    model.forward_embeds(&mut *slot, &emb, prompt.len(), 0, Some(&dsr2), Some(&mut l_ds2)).unwrap();
    assert!(max_diff(&l_emb, &l_ds2) > 0.0, "deepstack features must affect the hidden state");

    // custom rope positions: batch refuses a custom slot, resetting to plain makes it batch again
    let mut s = model.new_slot().unwrap();
    let v = model.weights().arch.core().vocab_size;
    assert!(model.set_rope_positions(&mut *s, 0, Some(&RopePositions::new(vec![1, 2, 3, 4, 5], vec![1, 2, 3, 4, 5], vec![1, 2, 3, 4, 5], None, [16, 0, 0], false, 0).unwrap())).unwrap());
    assert!(s.rope_positions_custom());
    let mut l = vec![0f32; v];
    model.forward(&mut *s, &[1u32], 0, Some(&mut l)).unwrap();
    assert!(model.set_rope_positions(&mut *s, 0, None).unwrap());
    assert!(!s.rope_positions_custom());

    // rollback: a verification pass of two tokens then rollback to the first, then the same continuation
    let mut a = model.new_slot().unwrap();
    let mut b = model.new_slot().unwrap();
    model.forward(&mut *a, &[4u32, 8], 0, None).unwrap();
    model.checkpoint_state(&mut *b).unwrap();
    model.forward_all(&mut *b, &[4u32, 8], 0, &mut vec![0f32; 2 * vocab], vocab).unwrap();
    model.rollback_state(&mut *b, 1).unwrap();
    model.forward(&mut *b, &[12u32], 1, Some(&mut l)).unwrap();
    let mut la = vec![0f32; vocab];
    model.forward(&mut *a, &[12u32], 1, Some(&mut la)).unwrap();
    assert_eq!(bits(&l), bits(&la), "rollback leaves the prefix intact");

    // greedy pipe equals the unpipelined greedy decode
    let shared: Arc<dyn Model> = Arc::new(CpuModel::new(model.weights().clone(), opts(128, 16, KvDtype::F32, false, false)).unwrap());
    let mut plain = Backend::new(shared.clone()).unwrap();
    let mut piped = Backend::new(shared.clone()).unwrap();
    let mut lp = vec![0f32; vocab];
    plain.forward(&prompt, 0, Some(&mut lp)).unwrap();
    piped.forward(&prompt, 0, Some(&mut lp)).unwrap();
    let mut want = Vec::new();
    let mut next = argmax(&lp);
    for i in 0..5 {
        want.push(next);
        plain.forward(&[next], prompt.len() + i, Some(&mut lp)).unwrap();
        next = argmax(&lp);
    }
    let mut piped = Backend::new(shared.clone()).unwrap();
    let mut lp2 = vec![0f32; vocab];
    piped.forward(&prompt, 0, Some(&mut lp2)).unwrap();
    let first = argmax(&lp2);
    let mut got = vec![first];
    {
        let mut pipe = piped.greedy_pipe(vocab).unwrap();
        pipe.submit(Some(first), prompt.len()).unwrap();
        for i in 1..5 {
            pipe.submit(None, prompt.len() + i).unwrap();
        }
        assert_eq!(pipe.pending(), 5);
        for _ in 0..4 {
            got.push(pipe.next().unwrap());
        }
        pipe.drain().unwrap();
        assert_eq!(pipe.pending(), 0);
    }
    assert_eq!(got, want, "greedy pipe equals plain decode");

    // state: save/load, prefix load, copy between slots, state_reader from another thread
    let mut s1 = model.new_slot().unwrap();
    let mut lsave = vec![0f32; vocab];
    model.forward(&mut *s1, &prompt, 0, Some(&mut lsave)).unwrap();
    assert!(model.can_save_while_serving());
    let format = model.state_format().unwrap();
    let mut bytes = Vec::new();
    model.save_state(&*s1, prompt.len(), &mut bytes).unwrap();
    let mut s2 = model.new_slot().unwrap();
    model.load_state(&mut *s2, prompt.len(), &mut std::io::Cursor::new(&bytes)).unwrap();
    let mut l2 = vec![0f32; vocab];
    model.forward(&mut *s2, &[7u32], prompt.len(), Some(&mut l2)).unwrap();
    let mut l1 = vec![0f32; vocab];
    model.forward(&mut *s1, &[7u32], prompt.len(), Some(&mut l1)).unwrap();
    assert_eq!(bits(&l1), bits(&l2), "loaded state continues identically");
    // prefix load of the first 2 positions
    let mut s3 = model.new_slot().unwrap();
    model.load_state_prefix(&mut *s3, 2, prompt.len(), &mut std::io::Cursor::new(&bytes)).unwrap();
    let mut l3 = vec![0f32; vocab];
    model.forward(&mut *s3, &prompt[2..], 2, Some(&mut l3)).unwrap();
    let mut s4 = model.new_slot().unwrap();
    let mut l4 = vec![0f32; vocab];
    model.forward(&mut *s4, &prompt, 0, Some(&mut l4)).unwrap();
    assert_eq!(bits(&l3), bits(&l4), "prefix load continues identically");
    // copy state
    let mut s5 = model.new_slot().unwrap();
    model.copy_state_from(&mut *s5, &*s1, prompt.len()).unwrap();
    let mut l5 = vec![0f32; vocab];
    model.forward(&mut *s5, &[7u32], prompt.len(), Some(&mut l5)).unwrap();
    assert_eq!(bits(&l1), bits(&l5), "copied state continues identically");
    // state reader on another thread
    let reader = s1.state_reader().unwrap();
    let handle = std::thread::spawn(move || {
        let mut out = Vec::new();
        reader.write(prompt.len(), &mut out).unwrap();
        out
    });
    let rbytes = handle.join().unwrap();
    let mut s6 = model.new_slot().unwrap();
    model.load_state(&mut *s6, prompt.len(), &mut std::io::Cursor::new(&rbytes)).unwrap();
    let mut l6 = vec![0f32; vocab];
    model.forward(&mut *s6, &[7u32], prompt.len(), Some(&mut l6)).unwrap();
    assert_eq!(bits(&l1), bits(&l6), "reader bytes load into another slot");
    assert!(model.state_format().as_deref() == Some(format.as_str()));
    let _ = lsave;
}

#[test]
fn paged_backend_through_cpu_model_matches_flat() {
    let Some(model) = model_of("tiny-qwen3moe", Some(0.75), opts(128, 32, KvDtype::F32, false, false)) else { return };
    let Some(weights) = build_weights("tiny-qwen3moe", Some(0.75)) else { return };
    let pool = CpuModel::new_kv_pool(&weights, 128, 3, KvDtype::F32, 16, 0, false).unwrap().expect("paged pool");
    let paged = CpuModel::new_paged(weights.clone(), opts(128, 32, KvDtype::F32, false, false), pool.clone()).unwrap();
    assert_eq!(model.state_format(), paged.state_format(), "flat and paged formats match");
    let vocab = model.weights().arch.core().vocab_size;
    let tokens: Vec<u32> = (0..48).map(|i| (i * 37 + 11) as u32 % vocab as u32).collect();
    let ops: [(usize, usize, bool); 8] = [
        (0, 20, false),
        (20, 13, true),
        (33, 1, true),
        (34, 1, true),
        (30, 4, false),
        (34, 6, true),
        (16, 17, false),
        (33, 4, true),
    ];
    let mut fslot = model.new_slot().unwrap();
    let mut pslot = paged.new_slot().unwrap();
    for &(pos, n, all) in &ops {
        let mut a = vec![0f32; if all { n * vocab } else { vocab }];
        let mut b = vec![0f32; if all { n * vocab } else { vocab }];
        if all {
            model.forward_all(&mut *fslot, &tokens[pos..pos + n], pos, &mut a, vocab).unwrap();
            paged.forward_all(&mut *pslot, &tokens[pos..pos + n], pos, &mut b, vocab).unwrap();
        } else {
            model.forward(&mut *fslot, &tokens[pos..pos + n], pos, Some(&mut a)).unwrap();
            paged.forward(&mut *pslot, &tokens[pos..pos + n], pos, Some(&mut b)).unwrap();
        }
        assert_eq!(bits(&a), bits(&b), "paged vs flat logits differ at ({pos},{n})");
    }
    // saved bytes equal; flat saved loads into paged and continues identically
    let end = 37;
    let mut fb = Vec::new();
    model.save_state(&*fslot, end, &mut fb).unwrap();
    let mut pb = Vec::new();
    paged.save_state(&*pslot, end, &mut pb).unwrap();
    assert_eq!(fb, pb, "paged saved bytes equal the flat cache's");
    // a paged snapshot has the same bytes
    let snap = paged.snapshot_state(&mut *pslot, end).unwrap().expect("paged snapshot");
    let mut sb = Vec::new();
    snap.write(&mut sb).unwrap();
    assert_eq!(sb, fb, "paged snapshot writes the same bytes");
    // load flat bytes into a paged slot and continue
    let mut ps2 = paged.new_slot().unwrap();
    paged.load_state(&mut *ps2, end, &mut std::io::Cursor::new(&fb)).unwrap();
    let mut lf = vec![0f32; vocab];
    let mut lp = vec![0f32; vocab];
    model.forward(&mut *fslot, &[tokens[37]], end, Some(&mut lf)).unwrap();
    paged.forward(&mut *ps2, &[tokens[37]], end, Some(&mut lp)).unwrap();
    assert_eq!(bits(&lf), bits(&lp), "a flat saved cache loaded into a paged slot continues identically");
    // snapshot survives further writes: write a new position into the slot, then read the snapshot bytes
    let mut lnext = vec![0f32; vocab];
    paged.forward(&mut *pslot, &[tokens[37]], end, Some(&mut lnext)).unwrap();
    let mut sb2 = Vec::new();
    snap.write(&mut sb2).unwrap();
    assert_eq!(sb2, fb, "the snapshot still holds the first 37 positions after the slot moved on");
}

#[test]
fn deepseek_gguf_fixture_runs_with_all_paths() {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden/gguf-families/deepseek-v3.gguf");
    if !p.is_file() {
        eprintln!("SKIP: deepseek-v3.gguf is missing");
        return;
    }
    let policy = jllm_formats::codec::RequantizePolicy::from_property(Some("none")).unwrap();
    let gm = jllm_model::gguf::GgufModel::open_with(&p, policy).unwrap();
    let weights = Arc::new(gm.weights().unwrap());
    let vocab = weights.arch.core().vocab_size;
    let prompt: Vec<u32> = (0..12).map(|i| (i * 23 + 5) as u32 % vocab as u32).collect();
    let mut logits_by_cache = Vec::new();
    for &dt in &[KvDtype::F32, KvDtype::F16, KvDtype::Q8] {
        let model = CpuModel::new(weights.clone(), opts(64, 16, dt, false, false)).unwrap();
        let l = run_prompt(&model, &prompt, 16);
        assert!(l.iter().all(|v| v.is_finite()), "deepseek {dt}: non-finite");
        let det = CpuModel::new(weights.clone(), opts(64, 16, dt, false, true)).unwrap();
        let ld = run_prompt(&det, &prompt, 16);
        let scale = max_abs(&l).max(1.0);
        assert!(max_diff(&l, &ld) < 1e-2 * scale, "deepseek {dt}: deterministic differs {}", max_diff(&l, &ld));
        // batched passes are refused for latent attention, exactly like Java (kv == null)
        let mut seg_slot = model.new_slot().unwrap();
        let mut out = vec![0f32; vocab];
        let mut segs = [jllm_model::backend::Segment {
            slot: &mut *seg_slot,
            tokens: &prompt[..3],
            pos: 0,
            logits: SegmentLogits::Last(&mut out),
        }];
        assert!(!model.forward_mixed(&mut segs).unwrap(), "MLA refuses mixed passes");
        logits_by_cache.push(l);
    }
    // f32 and f16 caches agree very closely; q8 within a few percent
    let scale = max_abs(&logits_by_cache[0]).max(1.0);
    let d_f16 = max_diff(&logits_by_cache[0], &logits_by_cache[1]);
    let d_q8 = max_diff(&logits_by_cache[0], &logits_by_cache[2]);
    eprintln!("deepseek cache logits: f32 vs f16 diff {d_f16:e}, vs q8 {d_q8:e}, scale {scale:e}");
    assert!(d_f16 < 2e-2 * scale, "deepseek f32 vs f16 logits differ {d_f16:e} (scale {scale:e})");
    assert!(d_q8 < 2e-1 * scale, "deepseek f32 vs q8 logits differ {d_q8:e} (scale {scale:e})");
    // MLA state: f32 save/load, prefix copy, copy_state_from, state_reader; q8 has no state format
    let model = CpuModel::new(weights.clone(), opts(64, 16, KvDtype::F32, false, false)).unwrap();
    let mut s1 = model.new_slot().unwrap();
    let mut l1 = vec![0f32; vocab];
    model.forward(&mut *s1, &prompt, 0, Some(&mut l1)).unwrap();
    assert!(model.state_format().unwrap().starts_with("mla f32 "));
    let mut bytes = Vec::new();
    model.save_state(&*s1, prompt.len(), &mut bytes).unwrap();
    let mut s2 = model.new_slot().unwrap();
    model.load_state(&mut *s2, prompt.len(), &mut std::io::Cursor::new(&bytes)).unwrap();
    let mut l2 = vec![0f32; vocab];
    model.forward(&mut *s2, &[7u32], prompt.len(), Some(&mut l2)).unwrap();
    let mut l1b = vec![0f32; vocab];
    model.forward(&mut *s1, &[7u32], prompt.len(), Some(&mut l1b)).unwrap();
    assert_eq!(bits(&l1b), bits(&l2), "MLA loaded state continues identically");
    let mut s3 = model.new_slot().unwrap();
    model.copy_state_from(&mut *s3, &*s1, prompt.len()).unwrap();
    let mut l3 = vec![0f32; vocab];
    model.forward(&mut *s3, &[7u32], prompt.len(), Some(&mut l3)).unwrap();
    assert_eq!(bits(&l1b), bits(&l3), "MLA copied state continues identically");
    let reader = s1.state_reader().unwrap();
    let mut rb = Vec::new();
    reader.write(prompt.len(), &mut rb).unwrap();
    assert_eq!(rb, bytes);
    let q8 = CpuModel::new(weights.clone(), opts(64, 16, KvDtype::Q8, false, false)).unwrap();
    assert!(q8.state_format().is_none());
    assert!(!q8.can_save_while_serving());
    // paged pool refused for MLA, like Java
    assert!(CpuModel::new_kv_pool(&weights, 64, 1, KvDtype::F32, 16, 0, false).unwrap().is_none());
    // greedy pipe
    let shared2: Arc<dyn Model> = Arc::new(CpuModel::new(weights.clone(), opts(64, 16, KvDtype::F32, false, false)).unwrap());
    let mut plain = Backend::new(shared2.clone()).unwrap();
    let mut pslot = Backend::new(shared2.clone()).unwrap();
    let mut lp = vec![0f32; vocab];
    plain.forward(&prompt[..5], 0, Some(&mut lp)).unwrap();
    let mut got = Vec::new();
    let mut next = argmax(&lp);
    for i in 0..4 {
        got.push(next);
        plain.forward(&[next], 5 + i, Some(&mut lp)).unwrap();
        next = argmax(&lp);
    }
    let mut lp2 = vec![0f32; vocab];
    pslot.forward(&prompt[..5], 0, Some(&mut lp2)).unwrap();
    let first = argmax(&lp2);
    let mut piped_got = vec![first];
    {
        let mut pipe = pslot.greedy_pipe(vocab).unwrap();
        pipe.submit(Some(first), 5).unwrap();
        for i in 1..4 {
            pipe.submit(None, 5 + i).unwrap();
        }
        for _ in 0..3 {
            piped_got.push(pipe.next().unwrap());
        }
        pipe.drain().unwrap();
    }
    assert_eq!(piped_got, got, "MLA greedy pipe equals plain decode");
    let _ = l1;
}

#[test]
fn special_math_helpers() {
    use jllm_cpu::moe::activate;
    use jllm_model::mlp::ExpertSpec;
    // clamped gpt-oss activation: gate = min(g, limit), up clamped, (up + 1) * g / (1 + exp(-alpha g))
    let es = ExpertSpec { clamp_limit: 7.0, alpha: 1.702, bias: true, weight_input: false, interleaved: false };
    let bias = vec![0.5, -0.5, 0.25, 0.75]; // expert 0 gate [2], up [2]
    let gu = [8.0f32, -2.0, 0.0, 10.0];
    let mut out = [0f32; 2];
    activate(&es, Some(&bias), 0, 1.5, &gu, 0, &mut out, 0, 2);
    for j in 0..2 {
        let g = (gu[j] + bias[j]).min(7.0);
        let u = (gu[2 + j] + bias[2 + j]).clamp(-7.0, 7.0);
        let want = (u + 1.0) * (g / (1.0 + (-1.702f32 * g).exp()));
        assert!((out[j] - want).abs() < 1e-5, "clamped activate {j}: {} vs {want}", out[j]);
    }
    // weight on the input (Llama 4): gate/up multiplied by the routing weight before activation
    let es2 = ExpertSpec { clamp_limit: 0.0, alpha: 0.0, bias: false, weight_input: true, interleaved: false };
    let mut out2 = [0f32; 2];
    activate(&es2, None, 0, 2.0, &[1.0, 0.0, 1.0, 2.0], 0, &mut out2, 0, 2);
    let want0 = 2.0 / (1.0 + (-2.0f32).exp()) * 2.0;
    let want1 = 0.0 / 1.0 * 4.0;
    assert!((out2[0] - want0).abs() < 1e-5 && out2[1] == want1);
    // skipped slot is zero
    let mut out3 = [9f32; 2];
    activate(&es, Some(&bias), -1, 1.0, &gu, 0, &mut out3, 0, 2);
    assert_eq!(out3, [0.0, 0.0]);
}

// ------------------------------------------------------------------------------------------------ MixedPassChecks (Java)

fn load_tiny_qwen3() -> Option<Arc<ModelWeights>> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden/tiny/tiny-qwen3-q8_0.gguf");
    if !p.is_file() {
        eprintln!("SKIP: {} missing", p.display());
        return None;
    }
    let policy = jllm_formats::codec::RequantizePolicy::from_property(Some("none")).unwrap();
    let gm = jllm_model::gguf::GgufModel::open_with(&p, policy).unwrap();
    Some(Arc::new(gm.weights().unwrap()))
}

#[derive(Clone, Copy)]
struct MixOp {
    pos: usize,
    n: usize,
    logits: bool,
    all: bool,
}

fn mix_script() -> (Vec<Vec<MixOp>>, Vec<Vec<MixOp>>) {
    let script = vec![
        vec![
            MixOp { pos: 0, n: 32, logits: false, all: false },
            MixOp { pos: 32, n: 18, logits: true, all: false },
            MixOp { pos: 50, n: 1, logits: true, all: false },
            MixOp { pos: 51, n: 1, logits: true, all: false },
            MixOp { pos: 52, n: 1, logits: true, all: false },
            MixOp { pos: 53, n: 1, logits: true, all: false },
            MixOp { pos: 54, n: 1, logits: true, all: false },
            MixOp { pos: 55, n: 1, logits: true, all: false },
        ],
        vec![
            MixOp { pos: 0, n: 12, logits: true, all: false },
            MixOp { pos: 12, n: 1, logits: true, all: false },
            MixOp { pos: 13, n: 1, logits: true, all: false },
            MixOp { pos: 14, n: 1, logits: true, all: false },
            MixOp { pos: 15, n: 1, logits: true, all: false },
            MixOp { pos: 16, n: 1, logits: true, all: false },
            MixOp { pos: 17, n: 1, logits: true, all: false },
            MixOp { pos: 18, n: 1, logits: true, all: false },
        ],
        vec![
            MixOp { pos: 0, n: 9, logits: true, all: false },
            MixOp { pos: 9, n: 3, logits: true, all: true },
            MixOp { pos: 12, n: 1, logits: true, all: false },
            MixOp { pos: 13, n: 1, logits: true, all: false },
            MixOp { pos: 14, n: 1, logits: true, all: false },
            MixOp { pos: 15, n: 1, logits: true, all: false },
            MixOp { pos: 16, n: 1, logits: true, all: false },
            MixOp { pos: 17, n: 1, logits: true, all: false },
        ],
    ];
    let alt = vec![
        vec![
            MixOp { pos: 0, n: 50, logits: true, all: false },
            MixOp { pos: 50, n: 1, logits: true, all: false },
            MixOp { pos: 51, n: 1, logits: true, all: false },
            MixOp { pos: 52, n: 1, logits: true, all: false },
            MixOp { pos: 53, n: 1, logits: true, all: false },
            MixOp { pos: 54, n: 1, logits: true, all: false },
            MixOp { pos: 56, n: 1, logits: false, all: false },
        ],
        script[1].clone(),
        vec![
            MixOp { pos: 0, n: 9, logits: true, all: false },
            MixOp { pos: 9, n: 1, logits: true, all: false },
            MixOp { pos: 10, n: 1, logits: true, all: false },
            MixOp { pos: 11, n: 1, logits: true, all: false },
            MixOp { pos: 12, n: 1, logits: true, all: false },
            MixOp { pos: 13, n: 1, logits: true, all: false },
            MixOp { pos: 14, n: 1, logits: true, all: false },
            MixOp { pos: 15, n: 1, logits: true, all: false },
            MixOp { pos: 16, n: 1, logits: true, all: false },
            MixOp { pos: 17, n: 1, logits: true, all: false },
        ],
    ];
    (script, alt)
}

fn mixed_script_run(
    weights: &Arc<ModelWeights>,
    tokens: &[Vec<u32>],
    script: &[Vec<MixOp>],
    vocab: usize,
    paged: bool,
) -> Vec<std::collections::HashMap<usize, Vec<f32>>> {
    let mut out = Vec::new();
    for (i, ops) in script.iter().enumerate() {
        let mut m = std::collections::HashMap::new();
        let model = if paged {
            let p = CpuModel::new_kv_pool(weights, 128, 1, KvDtype::F32, 16, 0, false).unwrap().unwrap();
            CpuModel::new_paged(weights.clone(), opts(128, 96, KvDtype::F32, false, false), p).unwrap()
        } else {
            CpuModel::new(weights.clone(), opts(128, 96, KvDtype::F32, false, false)).unwrap()
        };
        let mut slot = model.new_slot().unwrap();
        for op in ops {
            let mut logits = vec![0f32; if op.all { op.n * vocab } else { vocab }];
            if op.all {
                model.forward_all(&mut *slot, &tokens[i][op.pos..op.pos + op.n], op.pos, &mut logits, vocab).unwrap();
            } else {
                model.forward(&mut *slot, &tokens[i][op.pos..op.pos + op.n], op.pos, op.logits.then_some(&mut logits[..])).unwrap();
            }
            if op.logits {
                if op.all {
                    for t in 0..op.n {
                        m.insert(i * 1000 + op.pos + t, logits[t * vocab..(t + 1) * vocab].to_vec());
                    }
                } else {
                    m.insert(i * 1000 + op.pos + op.n - 1, logits);
                }
            }
        }
        out.push(m);
    }
    out
}

#[test]
fn mixed_pass_checks_on_tiny_qwen3() {
    let Some(weights) = load_tiny_qwen3() else { return };
    let vocab = weights.arch.core().vocab_size;
    let cap = vocab.min(600);
    let tokens: Vec<Vec<u32>> = (0..3)
        .map(|i| (0..80).map(|j| ((j * 37 + 11 * (i + 1) + i * j * 5) % cap) as u32).collect())
        .collect();
    let (script, alt) = mix_script();
    let alone = mixed_script_run(&weights, &tokens, &script, vocab, false);
    let alt_out = mixed_script_run(&weights, &tokens, &alt, vocab, false);
    let steps = script[0].len();
    for &paged in &[false, true] {
        let model_arc: Arc<dyn Model> = if paged {
            let p = CpuModel::new_kv_pool(&weights, 128, 5, KvDtype::F32, 16, 0, false).unwrap().unwrap();
            Arc::new(CpuModel::new_paged(weights.clone(), opts(128, 96, KvDtype::F32, false, false), p).unwrap())
        } else {
            Arc::new(CpuModel::new(weights.clone(), opts(128, 96, KvDtype::F32, false, false)).unwrap())
        };
        let mut b0 = Backend::new(model_arc.clone()).unwrap();
        let mut b1 = Backend::new(model_arc.clone()).unwrap();
        let mut b2 = Backend::new(model_arc.clone()).unwrap();
        let mut together: Vec<std::collections::HashMap<usize, Vec<f32>>> = (0..3).map(|_| std::collections::HashMap::new()).collect();
        let mut mixed_passes = 0;
        for s in 0..steps {
            let mut order = vec![0usize, 1, 2];
            order.sort_by_key(|&i| std::cmp::Reverse(script[i][s].n));
            let ops = [script[0][s], script[1][s], script[2][s]];
            let mut o0 = vec![0f32; if ops[0].all { ops[0].n * vocab } else { vocab }];
            let mut o1 = vec![0f32; if ops[1].all { ops[1].n * vocab } else { vocab }];
            let mut o2 = vec![0f32; if ops[2].all { ops[2].n * vocab } else { vocab }];
            let l0 = if ops[0].all {
                SegmentLogits::Rows { out: &mut o0[..ops[0].n * vocab], stride: vocab }
            } else if ops[0].logits {
                SegmentLogits::Last(&mut o0[..vocab])
            } else {
                SegmentLogits::None
            };
            let l1 = if ops[1].all {
                SegmentLogits::Rows { out: &mut o1[..ops[1].n * vocab], stride: vocab }
            } else if ops[1].logits {
                SegmentLogits::Last(&mut o1[..vocab])
            } else {
                SegmentLogits::None
            };
            let l2 = if ops[2].all {
                SegmentLogits::Rows { out: &mut o2[..ops[2].n * vocab], stride: vocab }
            } else if ops[2].logits {
                SegmentLogits::Last(&mut o2[..vocab])
            } else {
                SegmentLogits::None
            };
            let mut segs = [
                jllm_model::backend::Segment { slot: b0.slot_mut(), tokens: &tokens[0][ops[0].pos..ops[0].pos + ops[0].n], pos: ops[0].pos, logits: l0 },
                jllm_model::backend::Segment { slot: b1.slot_mut(), tokens: &tokens[1][ops[1].pos..ops[1].pos + ops[1].n], pos: ops[1].pos, logits: l1 },
                jllm_model::backend::Segment { slot: b2.slot_mut(), tokens: &tokens[2][ops[2].pos..ops[2].pos + ops[2].n], pos: ops[2].pos, logits: l2 },
            ];
            // order by longest segment first, as Java MixedPassChecks sorts the segment list (the results are per owner)
            segs.sort_by_key(|sg| std::cmp::Reverse(sg.tokens.len()));
            assert!(model_arc.forward_mixed(&mut segs).unwrap(), "mixed pass refused at step {s}");
            mixed_passes += 1;
            for (i, buf) in [(0usize, &o0), (1, &o1), (2, &o2)] {
                let op = ops[i];
                if !op.logits {
                    continue;
                }
                if op.all {
                    for t in 0..op.n {
                        together[i].insert(i * 1000 + op.pos + t, buf[t * vocab..(t + 1) * vocab].to_vec());
                    }
                } else {
                    together[i].insert(i * 1000 + op.pos + op.n - 1, buf[..vocab].to_vec());
                }
            }
            let _ = &order;
        }
        let mut diff = 0f32;
        let mut scale = 0f32;
        let mut base = 0f32;
        let mut exact = 0usize;
        let mut total = 0usize;
        let mut argmax_ok = true;
        for i in 0..3 {
            for (k, x) in &alone[i] {
                let y = &together[i][k];
                total += 1;
                exact += usize::from(bits(x) == bits(y));
                diff = diff.max(max_diff(x, y));
                scale = scale.max(max_abs(x));
                argmax_ok &= argmax(x) == argmax(y);
                if let Some(z) = alt_out[i].get(k) {
                    base = base.max(max_diff(x, z));
                }
            }
        }
        let bound = 1e-4 * scale + 1e-5;
        let label = if paged { "paged" } else { "flat" };
        eprintln!("mixed {label}: {mixed_passes} passes, argmax_ok {argmax_ok}, max diff {diff:e} (bound {bound:e}), alt cut {base:e}, {exact}/{total} rows bit-identical");
        assert!(argmax_ok, "{label}: mixed argmax differs");
        assert!(diff <= bound, "{label}: mixed differs {diff:e} > {bound:e} (alt cut {base:e})");
    }
}

#[test]
fn deepseek_ref_if_a_model_with_reference_logits_is_present() {
    // Port of DeepSeekRef.java: all model directories given by JLLM_DEEPSEEK_REF_DIRS (or fixtures/cache/models, when
    // present) that hold ref-logits.json are checked on the 12-token ArchSmoke prompt against the independent float64
    // reference (max |ref-engine| / max |ref| <= 2e-3). The large fixtures are absent in the normal checkout: skip.
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(v) = std::env::var("JLLM_DEEPSEEK_REF_DIRS") {
        dirs.extend(v.split(':').filter(|s| !s.is_empty()).map(std::path::PathBuf::from));
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/cache/models");
    if let Ok(rd) = std::fs::read_dir(&root) {
        for e in rd.flatten() {
            dirs.push(e.path());
        }
    }
    let dirs: Vec<_> = dirs.into_iter().filter(|d| d.join("ref-logits.json").is_file() && d.join("config.json").is_file()).collect();
    if dirs.is_empty() {
        eprintln!("SKIP: no model directory with ref-logits.json (large fixtures absent)");
        return;
    }
    let prompt = [1i64, 7, 42, 99, 13, 5, 250, 8, 77, 31, 600, 9];
    for dir in dirs {
        let arch = Architecture::load(&dir).unwrap();
        let shards = jllm_model::shard_provider::LocalShards::new(&dir);
        let weights = match jllm_model::model_weights::ModelWeights::load(&dir, &arch, QType::Q8_0, &shards, &jllm_model::model_converter::ModelConverter) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                eprintln!("SKIP {}: cannot load weights: {e}", dir.display());
                continue;
            }
        };
        let v = jllm_base::json::parse(&std::fs::read_to_string(dir.join("ref-logits.json")).unwrap()).unwrap();
        let expect: Vec<f32> = v.get("logits").unwrap().as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect();
        let vocab = arch.core().vocab_size;
        let model = CpuModel::new(weights, opts(64, 16, KvDtype::F32, false, false)).unwrap();
        let mut slot = model.new_slot().unwrap();
        let mut got = vec![0f32; vocab];
        let toks: Vec<u32> = prompt.iter().map(|&x| x.min(vocab as i64 - 1) as u32).collect();
        model.forward(&mut *slot, &toks, 0, Some(&mut got)).unwrap();
        let scale = expect.iter().fold(0f32, |m, v| m.max(v.abs()));
        let diff = max_diff(&expect, &got);
        let rel = diff / scale.max(1e-12);
        eprintln!("{}: max|ref-engine| / max|ref| = {rel:e}", dir.display());
        assert!(rel <= 2e-3, "{}: deepseek reference mismatch {rel:e}", dir.display());
    }
}

#[test]
fn paged_model_sharing_adoption_fork_and_rewind() {
    let Some(weights) = build_weights("tiny-qwen3moe", Some(0.75)) else { return };
    let vocab = weights.arch.core().vocab_size;
    let pool = CpuModel::new_kv_pool(&weights, 128, 3, KvDtype::F32, 16, 0, false).unwrap().unwrap();
    let paged = CpuModel::new_paged(weights.clone(), opts(128, 32, KvDtype::F32, false, false), pool.clone()).unwrap();
    let flat = CpuModel::new(weights.clone(), opts(128, 32, KvDtype::F32, false, false)).unwrap();
    let tokens: Vec<u32> = (0..60).map(|i| ((i * 37 + 11) as u32) % (vocab.min(600) as u32)).collect();
    let tokens_i: Vec<i32> = tokens.iter().map(|&x| x as i32).collect();
    let mut a = paged.new_slot().unwrap();
    let mut b = paged.new_slot().unwrap();
    let mut fa = flat.new_slot().unwrap();
    let mut fb = flat.new_slot().unwrap();
    let mut la = vec![0f32; vocab];
    let mut lfa = vec![0f32; vocab];
    paged.forward(&mut *a, &tokens[..20], 0, None).unwrap();
    paged.forward(&mut *a, &tokens[20..46], 20, Some(&mut la)).unwrap();
    flat.forward(&mut *fa, &tokens[..20], 0, None).unwrap();
    flat.forward(&mut *fa, &tokens[20..46], 20, Some(&mut lfa)).unwrap();
    assert_eq!(bits(&la), bits(&lfa), "paged prefill equals flat");
    a.kv_sequence_mut().unwrap().as_paged_mut().unwrap().publish(&tokens_i, 46);
    let adopted = {
        let ps = b.kv_sequence_mut().unwrap().as_paged_mut().unwrap();
        let found = ps.match_prefix(&tokens_i, 45);
        let got = ps.adopt(&tokens_i, found);
        (found, got)
    };
    assert_eq!(adopted, (32, 32), "the second slot adopts the two published blocks");
    let mut lb = vec![0f32; vocab];
    let mut lfb = vec![0f32; vocab];
    flat.forward(&mut *fb, &tokens[..20], 0, None).unwrap();
    flat.forward(&mut *fb, &tokens[20..46], 20, None).unwrap();
    paged.forward(&mut *b, &tokens[32..46], 32, Some(&mut lb)).unwrap();
    flat.forward(&mut *fb, &tokens[32..46], 32, Some(&mut lfb)).unwrap();
    assert_eq!(bits(&lb), bits(&lfb), "adopted rows give the flat logits");
    // fork at 21 with other tokens (copy on write)
    let mut other = tokens.clone();
    for t in 21..60 {
        other[t] = (tokens[t] + 101) % (vocab.min(600) as u32);
    }
    let mut c = paged.new_slot().unwrap();
    let other_i: Vec<i32> = other.iter().map(|&x| x as i32).collect();
    {
        let ps = c.kv_sequence_mut().unwrap().as_paged_mut().unwrap();
        let fm = ps.match_prefix(&other_i, 40);
        let fg = ps.adopt(&other_i, fm);
        assert_eq!((fm, fg), (21, 21), "fork shares up to divergence");
    }
    let mut lc = vec![0f32; vocab];
    let mut lfc = vec![0f32; vocab];
    paged.forward(&mut *c, &other[21..31], 21, Some(&mut lc)).unwrap();
    let mut fc = flat.new_slot().unwrap();
    flat.forward(&mut *fc, &tokens[..21], 0, None).unwrap();
    flat.forward(&mut *fc, &other[21..31], 21, Some(&mut lfc)).unwrap();
    assert_eq!(bits(&lc), bits(&lfc), "fork (copy on write) gives flat logits");
    // rewind of a into shared block does not disturb b
    let mut lr = vec![0f32; vocab];
    let mut lfr = vec![0f32; vocab];
    paged.forward(&mut *a, &other[25..31], 25, Some(&mut lr)).unwrap();
    flat.forward(&mut *fa, &other[25..31], 25, Some(&mut lfr)).unwrap();
    assert_eq!(bits(&lr), bits(&lfr), "rewind into a shared block equals flat");
    let mut lb2 = vec![0f32; vocab];
    let mut lfb2 = vec![0f32; vocab];
    paged.forward(&mut *b, &[tokens[46]], 46, Some(&mut lb2)).unwrap();
    flat.forward(&mut *fb, &[tokens[46]], 46, Some(&mut lfb2)).unwrap();
    assert_eq!(bits(&lb2), bits(&lfb2), "other sequence reads its rows undisturbed");
}
