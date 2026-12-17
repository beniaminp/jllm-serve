//! The models of `fixtures/golden/gguf-families` that have no Java golden logits in this test: the dense families (GLM
//! with its post-norms and interleaved rotary pairs, Phi-3 with LongRoPE, Mistral, Llama), DeepSeek's MoE + MLA decoder,
//! and the C7 recurrent families (Qwen3-Next / Qwen3.5 and Mamba) now selected by `CpuModel`. Only that each model loads,
//! the prefill and the greedy steps run, and the logits are finite (golden comparisons are in `tests/c7.rs` and
//! `tests/c6b.rs`; rust/docs/16 §16.8).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use jllm_cpu::cpu_backend::{CpuModel, CpuOptions};
use jllm_formats::codec::RequantizePolicy;
use jllm_kv::KvDtype;
use jllm_model::backend::Model;
use jllm_model::gguf::GgufModel;

fn family(name: &str) -> Option<PathBuf> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden/gguf-families").join(name);
    if p.is_file() {
        Some(p)
    } else {
        eprintln!("SKIP: {} is missing", p.display());
        None
    }
}

fn options(ctx: usize) -> CpuOptions {
    CpuOptions { ctx, max_batch: 8, threads: 2, kv_dtype: KvDtype::F32, int8: false, deterministic: false }
}

/// The model of `path`, or the error that refused it (loading errors are reported the same way).
fn build(path: &Path) -> Result<CpuModel, String> {
    let policy = RequantizePolicy::from_property(Some("none")).map_err(|e| e.to_string())?;
    let gm = GgufModel::open_with(path, policy).map_err(|e| e.to_string())?;
    let weights = gm.weights().map_err(|e| e.to_string())?;
    CpuModel::new(Arc::new(weights), options(32)).map_err(|e| e.to_string())
}

#[test]
fn runs_deepseek_moe_mla_qwen3next_and_mamba_fixtures() {
    // C6b: DeepSeek's latent attention + mixture-of-experts decoder (see c6b.rs for logits checks)
    if let Some(path) = family("deepseek-v3.gguf") {
        let model = build(&path).unwrap_or_else(|e| panic!("deepseek-v3.gguf: {e}"));
        let vocab = model.weights().arch.core().vocab_size;
        let mut slot = model.new_slot().unwrap();
        let mut logits = vec![0f32; vocab];
        model.forward(&mut *slot, &[1, 7, 42], 0, Some(&mut logits[..])).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()), "deepseek-v3 non-finite logits");
        eprintln!("deepseek-v3.gguf: {} (vocab {vocab}) ran a MoE + MLA prefill", model.name());
    }
    // C7: the Qwen3-Next / Qwen3.5 and Mamba families are selected by CpuModel (golden checks in c7.rs)
    for name in ["qwen35moe.gguf", "qwen3nextmoe.gguf", "mamba.gguf"] {
        let Some(path) = family(name) else { continue };
        let model = build(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        let vocab = model.weights().arch.core().vocab_size;
        let mut slot = model.new_slot().unwrap();
        let mut logits = vec![0f32; vocab];
        model.forward(&mut *slot, &[1, 5, 17, 33], 0, Some(&mut logits[..])).unwrap();
        assert!(logits.iter().all(|v| v.is_finite()), "{name} non-finite logits");
        eprintln!("{name}: {} (vocab {vocab}) ran a C7 prefill", model.name());
    }
}

#[test]
fn dense_families_run_and_stay_finite() {
    for name in ["llama.gguf", "llama-fused-qkv.gguf", "glm.gguf", "mistral3.gguf", "phi3-short.gguf", "phi3-long.gguf"] {
        let Some(path) = family(name) else { continue };
        let model = build(&path).unwrap_or_else(|e| panic!("{name}: {e}"));
        let vocab = model.weights().arch.core().vocab_size;
        let mut slot = model.new_slot().unwrap();
        let prompt = [1u32, 2, 3, 4, 5];
        let mut logits = vec![0f32; vocab];
        model.forward(&mut *slot, &prompt, 0, Some(&mut logits[..])).unwrap();
        let mut pos = prompt.len();
        for _ in 0..4 {
            assert!(logits.iter().all(|v| v.is_finite()), "{name}: non-finite logits at position {pos}");
            let next = (0..vocab).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap() as u32;
            model.forward(&mut *slot, &[next], pos, Some(&mut logits[..])).unwrap();
            pos += 1;
        }
        assert!(logits.iter().all(|v| v.is_finite()), "{name}: non-finite logits after the decode steps");
        eprintln!("{name}: {} (vocab {vocab}) ran {} positions", model.name(), pos);
    }
}
