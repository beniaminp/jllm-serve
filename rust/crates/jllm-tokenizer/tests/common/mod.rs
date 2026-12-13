//! Helpers shared by the integration tests: fixture paths, JSON accessors, the Qwen3 GGUF tokenizer.
#![allow(dead_code)]

use jllm_base::{json, Value};
use jllm_tokenizer::gguf_tokenizer;
use jllm_tokenizer::Tokenizer;
use std::path::PathBuf;
use std::sync::OnceLock;

/// `rust/fixtures`.
pub fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

pub fn tokenizer_fixture(name: &str) -> Value {
    let p = fixtures().join("tokenizer").join(name);
    let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    json::parse(&text).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

pub fn corpus() -> Vec<String> {
    tokenizer_fixture("corpus.json")
        .list("strings")
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

pub fn ints(v: &Value) -> Vec<i32> {
    v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect()
}

pub fn strings(v: &Value) -> Vec<String> {
    v.as_array().unwrap().iter().map(|x| x.as_str().unwrap().to_string()).collect()
}

/// A message that a test skipped, printed so that a skipped run says why (AGENTS.md: tests skip when a download is absent).
pub fn skip(why: &str) {
    eprintln!("SKIPPED: {why}");
}

/// The tokenizer of `Qwen3-0.6B-Q8_0.gguf`, built from its metadata; `None` when the model file is not downloaded.
pub fn qwen3_gguf() -> Option<&'static Tokenizer> {
    static T: OnceLock<Option<Tokenizer>> = OnceLock::new();
    T.get_or_init(|| {
        let p = fixtures().join("cache/models/Qwen3-0.6B-Q8_0.gguf");
        if !p.is_file() {
            return None;
        }
        let f = jllm_formats::GgufFile::open(&p).expect("open the GGUF file");
        Some(gguf_tokenizer::from_gguf(&f).expect("build the tokenizer"))
    })
    .as_ref()
}

/// The Hugging Face `tokenizer.json` (+ `tokenizer_config.json`) of a family in `fixtures/cache/tokenizers/<name>/`.
pub fn hf_tokenizer(name: &str) -> Option<Tokenizer> {
    let p = fixtures().join("cache/tokenizers").join(name).join("tokenizer.json");
    if !p.is_file() {
        return None;
    }
    Some(Tokenizer::load(&p).unwrap_or_else(|e| panic!("{name}: {e}")))
}
