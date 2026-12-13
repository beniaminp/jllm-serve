//! The weight records against a map-backed `TensorSource`: loading by the converter's tensor names, the shape checks
//! (`matches`) of every record, the stale-cache message, and the MLA `kv_b` halves from the fused and from the split
//! (GGUF) form, which must give the same matrices in both layouts.

use jllm_base::{Error, Result};
use jllm_formats::{QTensor, QType, TensorSource};
use jllm_model::attention::Attention;
use jllm_model::mlp::{Dense, Mlp};
use jllm_model::weights::*;
use jllm_model::{Architecture, LayerSpec};
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Default)]
struct MapSource {
    mats: HashMap<String, QTensor>,
    vecs: HashMap<String, Vec<f32>>,
}

impl TensorSource for MapSource {
    fn has(&self, name: &str) -> bool {
        self.mats.contains_key(name) || self.vecs.contains_key(name)
    }
    fn tensor(&self, name: &str) -> Result<QTensor> {
        self.mats.get(name).cloned().ok_or_else(|| Error::invalid(format!("no tensor {name}")))
    }
    fn floats(&self, name: &str) -> Result<Vec<f32>> {
        self.vecs.get(name).cloned().ok_or_else(|| Error::invalid(format!("no tensor {name}")))
    }
}

impl MapSource {
    fn mat(&mut self, name: &str, rows: usize, cols: usize) {
        let seed = name.len() as f32;
        let t = QTensor::quantize(QType::Q8_0, rows, cols, &move |r, dst| {
            for (j, d) in dst.iter_mut().enumerate() {
                *d = (((r * 31 + j * 7) % 17) as f32 - 8.0) / 8.0 + seed * 0.001;
            }
        })
        .unwrap();
        self.mats.insert(name.to_string(), t);
    }
    fn vec(&mut self, name: &str, n: usize) {
        self.vecs.insert(name.to_string(), (0..n).map(|i| 1.0 + i as f32 * 0.01).collect());
    }

    /// Everything one decoder layer of `spec` needs, under the names `DecoderLayer::load` reads.
    fn decoder_layer(&mut self, p: &str, s: &LayerSpec, dim: usize) {
        self.vec(&format!("{p}input_layernorm.weight"), dim);
        self.vec(&format!("{p}{}.weight", s.norms.ffn_norm()), dim);
        if s.norms.post() {
            self.vec(&format!("{p}{}.weight", s.norms.post_attn_norm().unwrap()), dim);
            self.vec(&format!("{p}{}.weight", s.norms.post_mlp_norm().unwrap()), dim);
        }
        let a = format!("{p}self_attn.");
        match &s.attn {
            Attention::Gqa(g) => {
                self.mat(&format!("{a}q_proj.weight"), g.q_dim(), dim);
                self.mat(&format!("{a}k_proj.weight"), g.kv_dim(), dim);
                if !g.k_eq_v {
                    self.mat(&format!("{a}v_proj.weight"), g.kv_dim(), dim);
                }
                if g.bias {
                    self.vec(&format!("{a}q_proj.bias"), g.q_dim());
                    self.vec(&format!("{a}k_proj.bias"), g.kv_dim());
                    self.vec(&format!("{a}v_proj.bias"), g.kv_dim());
                }
                if g.qk_norm {
                    self.vec(&format!("{a}q_norm.weight"), g.head_dim);
                    self.vec(&format!("{a}k_norm.weight"), g.head_dim);
                }
                if g.sinks {
                    self.vec(&format!("{a}sinks"), g.heads);
                }
            }
            Attention::Mla(m) => {
                if m.q_lora_rank > 0 {
                    self.mat(&format!("{a}q_a_proj.weight"), m.q_lora_rank, dim);
                    self.vec(&format!("{a}q_a_layernorm.weight"), m.q_lora_rank);
                    self.mat(&format!("{a}q_b_proj.weight"), m.heads * m.qk_dim(), m.q_lora_rank);
                } else {
                    self.mat(&format!("{a}q_proj.weight"), m.heads * m.qk_dim(), dim);
                }
                self.mat(&format!("{a}kv_a_latent.weight"), m.kv_lora_rank, dim);
                self.mat(&format!("{a}k_pe_proj.weight"), m.rope, dim);
                self.vec(&format!("{a}kv_a_layernorm.weight"), m.kv_lora_rank);
                self.mat(&format!("{a}kv_b_proj.weight"), m.heads * (m.nope + m.v_dim), m.kv_lora_rank);
            }
        }
        self.mat(&format!("{a}o_proj.weight"), dim, s.attn.out_dim());
        if s.attn.out_bias() {
            self.vec(&format!("{a}o_proj.bias"), dim);
        }
        match &s.mlp {
            Mlp::Dense(Dense { hidden, act }) => {
                self.mat(&format!("{p}mlp.gate_up"), if act.gated() { 2 } else { 1 } * hidden, dim);
                self.mat(&format!("{p}mlp.down_proj.weight"), dim, *hidden);
            }
            Mlp::Moe(m) => {
                self.vec(&format!("{p}mlp.router"), m.experts * dim);
                if jllm_model::weights::has_router_bias(m) {
                    self.vec(&format!("{p}mlp.router_bias"), m.experts);
                }
                self.mat(&format!("{p}mlp.experts.gate_up"), m.experts * 2 * m.moe_dim, dim);
                self.mat(&format!("{p}mlp.experts.down"), m.experts * dim, m.moe_dim);
                if let Some(s) = m.shared {
                    self.mat(&format!("{p}mlp.shared.gate_up"), 2 * s.hidden, dim);
                    self.mat(&format!("{p}mlp.shared.down"), dim, s.hidden);
                }
                if m.spec.bias {
                    self.vec(&format!("{p}mlp.experts.gate_up_bias"), m.experts * 2 * m.moe_dim);
                    self.vec(&format!("{p}mlp.experts.down_bias"), m.experts * dim);
                }
            }
        }
    }
}

fn arch(name: &str) -> Architecture {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/model/arch").join(format!("{name}.json"));
    Architecture::parse_text(&std::fs::read_to_string(p).unwrap()).unwrap()
}

#[test]
fn every_decoder_family_loads_and_matches_its_spec() {
    for name in ["tiny-llama", "tiny-qwen2", "tiny-glm4", "tiny-gemma2", "tiny-gemma4", "tiny-qwen3moe", "tiny-gptoss", "tiny-llama4", "tiny-deepseek_v3", "tiny-deepseek_v2"] {
        let a = arch(name);
        let d = a.as_decoder().unwrap();
        let mut src = MapSource::default();
        for (l, s) in d.layers.iter().enumerate() {
            let p = format!("model.layers.{l}.");
            src.decoder_layer(&p, s, d.core.dim);
            if matches!(s.norms, jllm_model::Norms::SandwichGemma) && d.core.model_type == "gemma4_text" {
                src.vec(&format!("{p}layer_scalar"), 1);
            }
        }
        for (l, s) in d.layers.iter().enumerate() {
            let w = DecoderLayer::load(&src, &format!("model.layers.{l}."), s).unwrap_or_else(|e| panic!("{name} layer {l}: {e}"));
            assert!(w.matches(s, d.core.dim), "{name} layer {l}");
            assert!(w.max_cols() >= d.core.dim.min(w.wo.cols()));
            assert_eq!(w.gqa().is_some(), s.attn.as_gqa().is_some());
            // a spec of another width must not match
            let mut other = s.clone();
            if let Mlp::Dense(x) = &mut other.mlp {
                x.hidden += 32;
                assert!(!w.matches(&other, d.core.dim), "{name} layer {l}: a wider MLP");
            }
            assert!(!w.matches(s, d.core.dim + 32));
            // loading the layer as a differently shaped spec fails or mismatches
            assert!(LayerWeights::Decoder(w).max_cols() > 0);
        }
    }
}

#[test]
fn layer_scalar_is_read_when_present_and_defaults_to_one() {
    let a = arch("tiny-llama");
    let d = a.as_decoder().unwrap();
    let mut src = MapSource::default();
    src.decoder_layer("model.layers.0.", &d.layers[0], d.core.dim);
    assert_eq!(DecoderLayer::load(&src, "model.layers.0.", &d.layers[0]).unwrap().layer_scalar, 1.0);
    src.vecs.insert("model.layers.0.layer_scalar".into(), vec![0.5]);
    assert_eq!(DecoderLayer::load(&src, "model.layers.0.", &d.layers[0]).unwrap().layer_scalar, 0.5);
    // a missing tensor is the source's error
    src.vecs.remove("model.layers.0.input_layernorm.weight");
    assert!(DecoderLayer::load(&src, "model.layers.0.", &d.layers[0]).unwrap_err().to_string().contains("input_layernorm"));
}

/// Transposes every `rows x cols` block of `v` (a stack of `n` blocks).
fn transpose_blocks(v: &[f32], n: usize, rows: usize, cols: usize) -> Vec<f32> {
    let mut o = vec![0f32; v.len()];
    for b in 0..n {
        for r in 0..rows {
            for c in 0..cols {
                o[b * rows * cols + c * rows + r] = v[b * rows * cols + r * cols + c];
            }
        }
    }
    o
}

#[test]
fn mla_halves_agree_between_the_fused_and_the_split_form() {
    let a = arch("tiny-deepseek_v3");
    let d = a.as_decoder().unwrap();
    let Attention::Mla(m) = d.attention() else { panic!() };
    let mut src = MapSource::default();
    src.decoder_layer("model.layers.0.", &d.layers[0], d.core.dim);
    let fused = DecoderLayer::load(&src, "model.layers.0.", &d.layers[0]).unwrap();
    let fw = fused.mla().unwrap();
    let keys = fw.kv_b_keys(m, false); // [heads][nope][kvl]
    let keys_t = fw.kv_b_keys(m, true); // [heads][kvl][nope]
    let vals = fw.kv_b_values(m, false); // [heads][v][kvl]
    let vals_t = fw.kv_b_values(m, true);
    assert_eq!(keys_t, transpose_blocks(&keys, m.heads, m.nope, m.kv_lora_rank));
    assert_eq!(vals_t, transpose_blocks(&vals, m.heads, m.v_dim, m.kv_lora_rank));

    // the GGUF form: k_b is [heads * kvl, nope] (the transposed key layout), v_b is [heads * v, kvl], without kv_b
    let kv_b = src.mats.remove("model.layers.0.self_attn.kv_b_proj.weight").unwrap();
    let mut rows = vec![0f32; m.kv_lora_rank];
    let (mut kb, mut vb) = (vec![0f32; m.heads * m.kv_lora_rank * m.nope], vec![0f32; m.heads * m.v_dim * m.kv_lora_rank]);
    for h in 0..m.heads {
        for r in 0..m.nope + m.v_dim {
            kv_b.dequantize_row(h * (m.nope + m.v_dim) + r, &mut rows);
            if r < m.nope {
                for j in 0..m.kv_lora_rank {
                    kb[(h * m.kv_lora_rank + j) * m.nope + r] = rows[j];
                }
            } else {
                let o = (h * m.v_dim + r - m.nope) * m.kv_lora_rank;
                vb[o..o + m.kv_lora_rank].copy_from_slice(&rows);
            }
        }
    }
    let requant = |v: &[f32], rows: usize, cols: usize| {
        // Q8_0 of values that came out of Q8_0 rows is not exactly idempotent; compare with the tolerance of one step
        let v = v.to_vec();
        QTensor::quantize(QType::Q8_0, rows, cols, &move |r, dst| dst.copy_from_slice(&v[r * cols..(r + 1) * cols])).unwrap()
    };
    // nope = 32 is a multiple of the block, so k_b can be a tensor
    src.mats.insert("model.layers.0.self_attn.k_b_proj.weight".into(), requant(&kb, m.heads * m.kv_lora_rank, m.nope));
    src.mats.insert("model.layers.0.self_attn.v_b_proj.weight".into(), requant(&vb, m.heads * m.v_dim, m.kv_lora_rank));
    let split = DecoderLayer::load(&src, "model.layers.0.", &d.layers[0]).unwrap();
    assert!(split.matches(&d.layers[0], d.core.dim));
    let sw = split.mla().unwrap();
    assert!(sw.kv_b.is_none() && sw.k_b.is_some());
    for (got, want) in [(sw.kv_b_keys(m, false), &keys), (sw.kv_b_keys(m, true), &keys_t), (sw.kv_b_values(m, false), &vals), (sw.kv_b_values(m, true), &vals_t)] {
        assert_eq!(got.len(), want.len());
        let worst = got.iter().zip(want.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst < 0.02, "worst {worst}");
    }
}

#[test]
fn stale_cache_message_and_mismatch_detection() {
    // a Mamba block whose in_proj has the wrong width reports the hint of the converter's remedy
    let Architecture::Mamba(m) = arch("tiny-mamba") else { panic!() };
    let mut src = MapSource::default();
    let q = "backbone.layers.0.mixer.";
    src.vec("backbone.layers.0.norm.weight", m.core.dim);
    src.mat(&format!("{q}in_proj.weight"), 2 * m.d_inner + 32, m.core.dim);
    src.vec(&format!("{q}conv1d.weight"), m.d_inner * m.d_conv);
    src.mat(&format!("{q}x_proj.weight"), m.dt_rank + 2 * m.d_state, m.d_inner);
    src.vec(&format!("{q}dt_proj.weight"), m.d_inner * m.dt_rank);
    src.vec(&format!("{q}dt_proj.bias"), m.d_inner);
    src.vec(&format!("{q}A"), m.d_inner * m.d_state);
    src.vec(&format!("{q}D"), m.d_inner);
    src.mat(&format!("{q}out_proj.weight"), m.core.dim, m.d_inner);
    let e = MambaLayer::load(&src, "backbone.layers.0.", &m).unwrap_err().to_string();
    assert!(e.starts_with("backbone.layers.0. weight shapes do not match config Mamba") && e.ends_with(" (stale cache)"), "{e}");
    src.mat(&format!("{q}in_proj.weight"), 2 * m.d_inner, m.core.dim);
    let ok = MambaLayer::load(&src, "backbone.layers.0.", &m).unwrap();
    assert_eq!(ok.conv_bias, vec![0.0; m.d_inner], "a missing conv bias is zeros");
    assert_eq!(LayerWeights::Mamba(ok).max_cols(), m.d_inner.max(m.core.dim));
}
