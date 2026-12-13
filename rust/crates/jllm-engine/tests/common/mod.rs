//! Helpers shared by the integration tests: fixture paths, JSON accessors, the Qwen3 GGUF vocabulary.
#![allow(dead_code)]

use jllm_base::{json, Value};
use jllm_engine::sampling::TokenTable;
use jllm_tokenizer::{gguf_tokenizer, Tokenizer};
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

/// `rust/fixtures`.
pub fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

pub fn sampling_fixture(name: &str) -> Value {
    let p = fixtures().join("sampling").join(name);
    let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    json::parse(&text).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
}

pub fn ints(v: &Value) -> Vec<i64> {
    v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect()
}

pub fn i32s(v: &Value) -> Vec<i32> {
    ints(v).into_iter().map(|x| x as i32).collect()
}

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

/// The byte table of the Qwen3 vocabulary, built once.
pub fn qwen3_table() -> Option<Arc<TokenTable>> {
    static T: OnceLock<Option<Arc<TokenTable>>> = OnceLock::new();
    T.get_or_init(|| qwen3_gguf().map(TokenTable::for_tokenizer)).clone()
}

/// A tokenizer of a family in `fixtures/cache/tokenizers/<name>/`.
pub fn hf_tokenizer(name: &str) -> Option<Tokenizer> {
    let p = fixtures().join("cache/tokenizers").join(name).join("tokenizer.json");
    if !p.is_file() {
        return None;
    }
    Some(Tokenizer::load(&p).unwrap_or_else(|e| panic!("{name}: {e}")))
}

/// FNV-1a over bytes, as the Java generator hashes.
pub struct Fnv(pub u64);

impl Fnv {
    pub fn new() -> Fnv {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    pub fn byte(&mut self, b: u8) {
        self.0 = (self.0 ^ b as u64).wrapping_mul(0x100_0000_01b3);
    }
    pub fn int(&mut self, v: i32) {
        for b in v.to_le_bytes() {
            self.byte(b);
        }
    }
    pub fn long(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.byte(b);
        }
    }
    pub fn hex(&self) -> String {
        format!("{:016x}", self.0)
    }
}

/// The bytes of a JSON `null` / string token list entry.
pub fn synth_table(tokens: &Value) -> Arc<TokenTable> {
    let v: Vec<Option<Vec<u8>>> = tokens
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().map(|s| s.as_bytes().to_vec()))
        .collect();
    TokenTable::from_tokens(&v)
}
