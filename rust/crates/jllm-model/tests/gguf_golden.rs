//! G1 against Java 21: for 47 GGUF files (9 tiny golden Qwen3 files in every float / legacy format, the 4 real
//! Qwen3-0.6B files, 31 tiny models of every family `HfToGguf` writes the way llama.cpp's converter does, and the
//! Qwen3-Next / Qwen3.5 hybrids) `fixtures/model/gguf/<name>.full.dump` holds what the Java classes (`GgufArchitecture`,
//! `GgufWeights`, `Dump`, compiled with Java 21, harness kept out of the repo) produced:
//!
//! * `family`, `config` (the Hugging Face config the metadata maps to, as compact JSON text: key order, number
//!   formats and types must be equal), `toString` and the `Architecture` dump of `tests/common`;
//! * for every canonical tensor name the loader can ask for (`MODEL_SUFFIXES` per layer, plus the `backbone.` names of
//!   Mamba) that the file has: `tensor` (format, shape, whether it is a split pair, byte size, a hash of the first and last
//!   4 KiB) and `floats` (length and hash of the values, or the error text).
//!
//! The GGUF inputs are in `fixtures/golden/tiny`, `fixtures/golden/gguf-families` (10 small ones) and the git-ignored
//! `fixtures/cache/gguf-families` (all 35, regenerable with the recipe of rust/docs/08) and `fixtures/cache/models`
//! (the real Qwen3 files); a case whose file is absent is skipped with a message.

mod common;

use jllm_base::{Value, json};
use jllm_formats::codec::RequantizePolicy;
use jllm_formats::{GgufFile, TensorSource};
use jllm_model::gguf::architecture::{self, Family};
use jllm_model::gguf::GgufWeights;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const MODEL_SUFFIXES: &[&str] = &[
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight",
    "post_mlp_layernorm.weight",
    "post_self_attn_layernorm.weight",
    "self_attn.o_proj.bias",
    "self_attn.q_a_proj.weight",
    "self_attn.q_a_layernorm.weight",
    "self_attn.q_b_proj.weight",
    "self_attn.kv_a_layernorm.weight",
    "self_attn.kv_b_proj.weight",
    "self_attn.k_b_proj.weight",
    "self_attn.v_b_proj.weight",
    "self_attn.kv_a_latent.weight",
    "self_attn.k_pe_proj.weight",
    "mlp.router_bias",
    "self_attn.sinks",
    "mlp.experts.gate_up_bias",
    "mlp.experts.down_bias",
    "mixer.in_proj.weight",
    "mixer.conv1d.weight",
    "mixer.conv1d.bias",
    "mixer.dt_bias",
    "mixer.dt_proj.bias",
    "mixer.A",
    "mixer.D",
    "mixer.norm.weight",
    "mixer.out_proj.weight",
    "mixer.x_proj.weight",
    "mixer.dt_proj.weight",
    "mixer.dt_norm.weight",
    "mixer.b_norm.weight",
    "mixer.c_norm.weight",
    "nextn.eh_proj",
    "nextn.enorm",
    "nextn.hnorm",
    "nextn.embed_tokens",
    "nextn.shared_head_head",
    "nextn.shared_head_norm",
    "mlp.shared.gate_up",
    "mlp.shared.down",
    "mlp.shared_gate",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
    "self_attn.q_proj.weight",
    "self_attn.k_proj.weight",
    "self_attn.v_proj.weight",
    "self_attn.q_proj.bias",
    "self_attn.k_proj.bias",
    "self_attn.v_proj.bias",
    "self_attn.o_proj.weight",
    "layer_scalar",
    "mlp.gate_up",
    "mlp.down_proj.weight",
    "mlp.router",
    "mlp.experts.gate_up",
    "mlp.experts.down",
    "self_attn.q_gate",
    "linear_attn.in_proj",
    "linear_attn.in_proj_z",
    "linear_attn.in_proj_ba",
    "linear_attn.conv1d.weight",
    "linear_attn.A",
    "linear_attn.dt_bias",
    "linear_attn.norm.weight",
    "linear_attn.out_proj.weight",
];
const MAMBA_SUFFIXES: &[&str] = &[
    "norm.weight",
    "mixer.in_proj.weight",
    "mixer.conv1d.weight",
    "mixer.conv1d.bias",
    "mixer.x_proj.weight",
    "mixer.dt_proj.weight",
    "mixer.dt_proj.bias",
    "mixer.A",
    "mixer.D",
    "mixer.out_proj.weight",
];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn find_gguf(stem: &str) -> Option<PathBuf> {
    for d in ["golden/tiny", "golden/gguf-families", "cache/gguf-families", "cache/models"] {
        let p = root().join(d).join(format!("{stem}.gguf"));
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

fn java_family(f: Family) -> &'static str {
    match f {
        Family::Llama => "LLAMA",
        Family::Qwen2 => "QWEN2",
        Family::Qwen2Vl => "QWEN2VL",
        Family::Qwen3 => "QWEN3",
        Family::Qwen3Vl => "QWEN3VL",
        Family::Qwen3Moe => "QWEN3MOE",
        Family::Qwen35 => "QWEN35",
        Family::Qwen3Next => "QWEN3NEXT",
        Family::Qwen35Moe => "QWEN35MOE",
        Family::Gemma2 => "GEMMA2",
        Family::Gemma3 => "GEMMA3",
        Family::Gemma4 => "GEMMA4",
        Family::Gemma4Unified => "GEMMA4_UNIFIED",
        Family::Phi3 => "PHI3",
        Family::ChatGlm => "CHATGLM",
        Family::Glm4 => "GLM4",
        Family::Mamba => "MAMBA",
        Family::DeepSeek2 => "DEEPSEEK2",
        Family::Mistral3 => "MISTRAL3",
        Family::GptOss => "GPT_OSS",
        Family::Llama4 => "LLAMA4",
        Family::GraniteHybrid => "GRANITE_HYBRID",
        Family::NemotronH => "NEMOTRON_H",
        Family::Jamba => "JAMBA",
    }
}

/// The hash of the Java harness: the length, then the first and last 4 KiB, `h = h * 31 + byte` in a wrapping `long`.
fn hash_bytes(b: &[u8]) -> i64 {
    let n = b.len();
    let mut h = n as i64;
    for &x in &b[..n.min(4096)] {
        h = h.wrapping_mul(31).wrapping_add(i64::from(x));
    }
    for &x in &b[n.saturating_sub(4096).max(4096).min(n)..] {
        h = h.wrapping_mul(31).wrapping_add(i64::from(x));
    }
    h
}

fn probe(w: &GgufWeights, name: &str, out: &mut Vec<String>) {
    if !w.has(name) {
        return;
    }
    match w.tensor(name) {
        Ok(t) => {
            let mut l = format!(
                "tensor {name} {} {}x{} split={} il={} bytes={} h={:x}",
                t.qtype(),
                t.rows(),
                t.cols(),
                t.is_split(),
                t.interleave(),
                t.data().len(),
                hash_bytes(t.data())
            );
            if let Some(s) = t.second() {
                l += &format!(" second={}/{}x{}/{:x}", s.qtype(), s.rows(), s.cols(), hash_bytes(s.data()));
            }
            out.push(l);
        }
        Err(e) => out.push(format!("tensor {name} ERROR {e}")),
    }
    match w.floats(name) {
        Ok(f) => {
            let mut h = f.len() as i64;
            for x in &f {
                h = h.wrapping_mul(1_000_003).wrapping_add(i64::from(x.to_bits() as i32));
            }
            out.push(format!("floats {name} {} {h:x}", f.len()));
        }
        Err(e) => out.push(format!("floats {name} ERROR {e}")),
    }
}

fn dump_file(path: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let g = match GgufFile::open(path) {
        Ok(g) => Arc::new(g),
        Err(e) => return vec![format!("ERROR {e}")],
    };
    let r = match architecture::parse(&g) {
        Ok(r) => r,
        Err(e) => return vec![format!("ERROR IOException: {e}")],
    };
    out.push(format!("family {}", java_family(r.family)));
    out.push(format!("config {}", json::write(&Value::Object(r.config.clone()))));
    out.push(format!("toString {}", r.arch));
    for l in common::dump(&r.arch) {
        if !l.starts_with("  cossin") && !l.starts_with("  invfreq") && !l.starts_with("toString ") {
            out.push(format!("arch {l}"));
        }
    }
    let w = GgufWeights::new(g.clone(), RequantizePolicy::default());
    let layers = r.arch.core().layers;
    for n in ["model.embed_tokens.weight", "lm_head.weight", "model.norm.weight", "backbone.embeddings.weight", "backbone.norm_f.weight"] {
        probe(&w, n, &mut out);
    }
    for l in 0..=layers {
        for s in MODEL_SUFFIXES {
            probe(&w, &format!("model.layers.{l}.{s}"), &mut out);
        }
        for s in MAMBA_SUFFIXES {
            probe(&w, &format!("backbone.layers.{l}.{s}"), &mut out);
        }
    }
    out
}

#[test]
fn every_gguf_matches_java() {
    let mut dumps: Vec<PathBuf> = std::fs::read_dir(root().join("model/gguf")).unwrap().map(|e| e.unwrap().path()).filter(|p| p.to_string_lossy().ends_with(".full.dump")).collect();
    dumps.sort();
    assert!(dumps.len() >= 45, "fixtures missing: {}", dumps.len());
    let (mut ran, mut skipped, mut lines) = (0, 0, 0);
    let mut failures = Vec::new();
    for d in &dumps {
        let stem = d.file_name().unwrap().to_string_lossy().trim_end_matches(".full.dump").to_string();
        let Some(gguf) = find_gguf(&stem) else {
            eprintln!("skipping {stem}: its GGUF is not here (fixtures/cache/gguf-families, fixtures/cache/models)");
            skipped += 1;
            continue;
        };
        let want: Vec<String> = std::fs::read_to_string(d).unwrap().lines().map(str::to_string).collect();
        let got = dump_file(&gguf);
        ran += 1;
        lines += want.len();
        if want != got {
            let i = want.iter().zip(&got).position(|(a, b)| a != b).unwrap_or(want.len().min(got.len()));
            failures.push(format!(
                "{stem}: {} lines in Java, {} in Rust; first difference at line {}\n  java: {}\n  rust: {}",
                want.len(),
                got.len(),
                i + 1,
                want.get(i).map(|s| s.chars().take(400).collect::<String>()).unwrap_or_default(),
                got.get(i).map(|s| s.chars().take(400).collect::<String>()).unwrap_or_default()
            ));
        }
    }
    eprintln!("{ran} files equal to Java ({lines} lines), {skipped} skipped");
    assert!(failures.is_empty(), "{} of {ran} differ:\n{}", failures.len(), failures.join("\n"));
    assert!(ran >= 13, "too few GGUF inputs were available ({ran})");
}
