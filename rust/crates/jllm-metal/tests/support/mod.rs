//! Shared synthetic-weight builder for the Metal acceptance tests: the same tiny configs as the CPU C6b tests
//! (`fixtures/model/arch/tiny-*.json`), built in memory with random Q8_0 weights.
#![allow(dead_code)]

use jllm_formats::{QTensor, QTensorBuilder, QType, TensorSource};
use jllm_model::model_weights::ModelWeights;
use jllm_model::weights::has_router_bias;
use jllm_model::{Architecture, Attention, Mlp};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn gauss(&mut self) -> f32 {
        (0..4).map(|_| self.unit() - 0.5).sum::<f32>() * 1.7
    }
}

pub fn fixture_arch(name: &str) -> Option<Architecture> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../fixtures/model/arch")
        .join(format!("{name}.json"));
    if !p.is_file() {
        eprintln!("SKIP: {} missing", p.display());
        return None;
    }
    Some(Architecture::parse_text(&std::fs::read_to_string(&p).unwrap()).unwrap())
}

pub fn mat(rng: &mut Rng, rows: usize, cols: usize) -> QTensor {
    assert!(cols.is_multiple_of(32), "cols {cols} must be a multiple of 32");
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

pub fn vecf(rng: &mut Rng, n: usize, base: f32, std: f32) -> Vec<f32> {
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

pub fn weights_from_arch(arch: Architecture, scalar: Option<f32>, seed: u64) -> Arc<ModelWeights> {
    let c = arch.core().clone();
    let dec = arch.as_decoder().expect("decoder config");
    let mut rng = Rng(seed | 1);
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
                src.m(&format!("{a}kv_b_proj.weight"), mat(&mut rng, m.heads * (m.nope + m.v_dim), m.kv_lora_rank));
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
    let mut bytes = 0u64;
    for t in src.mats.values() {
        bytes += t.data().len() as u64;
        if let Some(sec) = t.second() {
            bytes += sec.data().len() as u64;
        }
    }
    for v in src.vecs.values() {
        bytes += 4 * v.len() as u64;
    }
    let w = ModelWeights::of(arch, QType::Q8_0, &src, Box::new(()), bytes)
        .unwrap_or_else(|e| panic!("synthetic weights: {e}"));
    Arc::new(w)
}

pub fn build_weights(name: &str, scalar: Option<f32>) -> Option<Arc<ModelWeights>> {
    let arch = fixture_arch(name)?;
    Some(weights_from_arch(arch, scalar, 0x1234_abcd_0000_0001))
}

pub fn max_abs(a: &[f32]) -> f32 {
    a.iter().fold(0f32, |m, v| m.max(v.abs()))
}

pub fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

pub fn argmax(a: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..a.len() {
        if a[i] > a[best] {
            best = i;
        }
    }
    best as u32
}

