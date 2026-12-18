//! Real Gemma 4 12B (Q4_K_M GGUF) on the CPU NEON backend: maps the 7.1 GB checkpoint when `JLLM_GEMMA4_GGUF`
//! points at it (skips otherwise), runs the per-layer 256/512-wide attention, K = V, V-norm, proportional RoPE,
//! layer scalar and softcap, and checks greedy ids and the text.
#![allow(clippy::needless_range_loop)]

use jllm_base::settings::BUNDLED;
use jllm_base::Settings;
use jllm_engine::loader::ModelLoader;
use jllm_engine::sampling::SamplingParams;
use jllm_model::hub::HuggingFaceHub;
use jllm_tokenizer::chat_template::Message;
use std::path::{Path, PathBuf};

#[test]
fn gemma4_12b_q4_k_m_runs_on_cpu_neon() {
    let Some(path) = std::env::var_os("JLLM_GEMMA4_GGUF").map(PathBuf::from).filter(|p| p.is_file()) else {
        eprintln!("SKIPPED: set JLLM_GEMMA4_GGUF to gemma-4-12b-it-Q4_K_M.gguf (7.1 GB) to run the real Gemma 4 check");
        return;
    };
    let dir = path.parent().unwrap();
    let args = vec![
        "run".to_string(),
        "--model".into(),
        path.display().to_string(),
        "--model.dir".into(),
        dir.display().to_string(),
        "--backend".into(),
        "cpu".into(),
        "--backend.ctx".into(),
        "512".into(),
        "--backend.batch".into(),
        "32".into(),
        "--backend.cpu.int8-activations".into(),
        "true".into(),
        "--engine.speculative".into(),
        "off".into(),
    ];
    let s: Settings = Settings::load_from(BUNDLED, &args, None, Path::new("/nonexistent/jllm.properties")).expect("settings");
    let hub = HuggingFaceHub::new().expect("hub");
    let loaded = ModelLoader::load(&s, &hub, path.to_str().unwrap()).expect("Gemma 4 load");
    let e = loaded.engine();
    let tok = e.tokenizer();
    let prompt = e.render_chat(&[Message::new("user", "What is the capital of France?")], false, None).expect("Gemma 4 chat render");
    assert!(!prompt.is_empty());
    let p = SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, 8, Vec::new()).unwrap();
    let r = e.generate(&prompt, &p, &mut |_| Ok(()), &|| false).expect("Gemma 4 generate");
    let text = tok.decode(&r.tokens);
    eprintln!("gemma4 greedy ids: {:?}\ngemma4 text: {text:?}", r.tokens);
    // The same greedy continuation Java 26 prints on the NEON CPU backend: "The capital of France is **Paris**."
    assert_eq!(text, "The capital of France is **Paris**.");
    assert_eq!(r.tokens.len(), 8);
}
