//! Differential test against the Java classes (compiled with Java 21, `fixtures/tokenizer/java/<name>.json`): 400 of the
//! 1100 corpus strings for every family, with special tokens on and off, `decode`, `StreamDecoder`, random id sequences,
//! and the metadata (vocabulary size, BOS / EOS / unknown ids, `add_bos`, strip). Also the GGUF `llama` (SentencePiece
//! greedy) and `t5` (unigram + precompiled charsmap) paths, rebuilt from the Mistral and T5 `tokenizer.json`.
//!
//! The tokenizer files come from `fixtures/cache/tokenizers/<name>/`; a family whose files are absent is skipped.

mod common;

use jllm_base::Value;
use jllm_tokenizer::gguf_tokenizer::{self, GgufTokenizerSpec, BYTE, CONTROL, NORMAL, UNKNOWN, USER_DEFINED};
use jllm_tokenizer::{StreamDecoder, Tokenizer};

fn describe(text: &str) -> String {
    format!("{:?}", text.chars().take(50).collect::<String>())
}

/// Compares the cases and id sequences of `fx` against `tok`; returns the failures.
fn compare(label: &str, tok: &Tokenizer, fx: &Value, corpus: &[String]) -> Vec<String> {
    let mut bad = Vec::new();
    let idx = fx.list("idx").unwrap();
    for (k, c) in fx.list("cases").unwrap().iter().enumerate() {
        let text = &corpus[idx[k].as_i64().unwrap() as usize];
        if c.get("err").is_some() {
            bad.push(format!("{label} {}: Java failed: {}", describe(text), c.str("err", "")));
            continue;
        }
        let ids = common::ints(c.get("ids").unwrap());
        let ns = c.get("ns").map(common::ints).unwrap_or_else(|| ids.clone());
        let got = tok.encode(text);
        if got != ids {
            bad.push(format!("{label} encode {}: want {:?} got {:?}", describe(text), &ids[..ids.len().min(20)], &got[..got.len().min(20)]));
            continue;
        }
        let got_ns = tok.encode_with(text, false);
        if got_ns != ns {
            bad.push(format!("{label} encode(special=false) {}: want {ns:?} got {got_ns:?}", describe(text)));
            continue;
        }
        let dec = tok.decode(&got);
        if dec != c.str("dec", "") {
            bad.push(format!("{label} decode {}: want {:?} got {dec:?}", describe(text), c.str("dec", "")));
        }
    }
    if let Some(seqs) = fx.list("idseqs") {
        for q in seqs {
            let ids = common::ints(q.get("ids").unwrap());
            if tok.decode(&ids) != q.str("dec", "") {
                bad.push(format!("{label} decode of {ids:?}: want {:?} got {:?}", q.str("dec", ""), tok.decode(&ids)));
                continue;
            }
            let mut d = StreamDecoder::with_tokenizer(tok);
            let mut got: Vec<String> = ids.iter().map(|&id| d.push(id)).collect();
            got.push(d.flush());
            if got != common::strings(q.get("pieces").unwrap()) {
                bad.push(format!("{label} stream of {ids:?}: want {:?} got {got:?}", q.get("pieces")));
            }
        }
    }
    if fx.get("vocab_size").is_some() {
        let want = (fx.num("vocab_size", -1) as usize, fx.get("bos").map(|_| fx.num("bos", 0) as i32), fx.num("eos", -9) as i32, fx.num("unk", -9) as i32);
        let got = (tok.vocab_size(), fx.get("bos").map(|_| tok.bos_id()), tok.eos_id(), tok.unk_id());
        if want != got {
            bad.push(format!("{label} vocab/bos/eos/unk: want {want:?} got {got:?}"));
        }
        if fx.get("add_bos").is_some() && fx.bool("add_bos", false) != tok.add_bos_by_default() {
            bad.push(format!("{label} add_bos"));
        }
        if fx.get("prompt_bos").is_some() && fx.num("prompt_bos", 0) as i32 != tok.prompt_bos() {
            bad.push(format!("{label} prompt_bos"));
        }
        if fx.get("byte_level").is_some() && fx.bool("byte_level", false) != tok.is_byte_level() {
            bad.push(format!("{label} is_byte_level"));
        }
        if fx.get("strip").is_some() && fx.num("strip", 0) as usize != tok.decode_strip_leading() {
            bad.push(format!("{label} decode_strip_leading"));
        }
    }
    bad
}

fn report(label: &str, bad: &[String]) {
    assert!(bad.is_empty(), "{label}: {} differences from Java, first:\n{}", bad.len(), bad[..bad.len().min(8)].join("\n"));
}

macro_rules! java_family {
    ($test:ident, $name:expr) => {
        #[test]
        fn $test() {
            let Some(tok) = common::hf_tokenizer($name) else {
                return common::skip(concat!("fixtures/cache/tokenizers/", $name, " not downloaded"));
            };
            let fx = common::tokenizer_fixture(concat!("java/", $name, ".json"));
            report($name, &compare($name, &tok, &fx, &common::corpus()));
        }
    };
}

java_family!(qwen3, "qwen3");
java_family!(qwen2, "qwen2");
java_family!(llama3, "llama3");
java_family!(mistral, "mistral");
java_family!(gemma3, "gemma3");
java_family!(gemma2, "gemma2");
java_family!(phi3, "phi3");
java_family!(phi4, "phi4");
java_family!(glmedge, "glmedge");
java_family!(glm4, "glm4");
java_family!(dsr1, "dsr1");
java_family!(mamba, "mamba");
java_family!(dsv2, "dsv2");
java_family!(phi4_14b, "phi4_14b");
java_family!(gptoss, "gptoss");
java_family!(llama4, "llama4");
java_family!(granite, "granite");
java_family!(t5, "t5");
java_family!(albert, "albert");
java_family!(xlmr, "xlmr");
java_family!(bert, "bert");
java_family!(mbert, "mbert");

/// llama.cpp's SentencePiece (`tokenizer.ggml.model = llama`): a vocabulary made of Mistral's pieces with score `-id`,
/// byte tokens of type BYTE, special tokens CONTROL, with and without `add_space_prefix`.
#[test]
fn gguf_llama_spm_matches_java() {
    let p = common::fixtures().join("cache/tokenizers/mistral/tokenizer.json");
    let Ok(text) = std::fs::read_to_string(&p) else { return common::skip("mistral tokenizer.json not downloaded") };
    let json = jllm_base::json::parse(&text).unwrap();
    let Some(Value::Object(vocab)) = json.get("model").and_then(|m| m.get("vocab")) else { panic!("no vocab") };
    let mut tokens = vec![String::new(); vocab.len()];
    let mut types = vec![NORMAL; vocab.len()];
    let mut scores = vec![0.0; vocab.len()];
    for (k, v) in vocab {
        let id = v.as_i64().unwrap() as usize;
        tokens[id] = k.clone();
        scores[id] = -(id as f64);
        let is_byte = k.len() == 6 && k.starts_with("<0x") && k.ends_with('>') && k[3..5].chars().all(|c| c.is_ascii_digit() || ('A'..='F').contains(&c));
        if is_byte {
            types[id] = BYTE;
        }
    }
    for a in json.list("added_tokens").unwrap() {
        let id = a.num("id", -1);
        if a.bool("special", false) {
            types[id as usize] = if tokens[id as usize] == "<unk>" { UNKNOWN } else { CONTROL };
        } else if id >= 0 {
            types[id as usize] = USER_DEFINED;
        }
    }
    let corpus = common::corpus();
    for (variant, prefix) in [("spm_prefix", true), ("spm_noprefix", false)] {
        let spec = GgufTokenizerSpec {
            model: Some("llama".into()),
            tokens: tokens.clone(),
            types: Some(types.clone()),
            scores: Some(scores.clone()),
            bos_id: 1,
            eos_id: 2,
            unk_id: 0,
            add_space_prefix: prefix,
            general_name: Some("mistral-synthetic".into()),
            ..GgufTokenizerSpec::default()
        };
        let tok = gguf_tokenizer::build(&spec).unwrap();
        let fx = common::tokenizer_fixture(&format!("java/{variant}.json"));
        report(variant, &compare(variant, &tok, &fx, &corpus));
    }
}

/// The GGUF `t5` tokenizer (unigram from `tokenizer.ggml.*` with the SentencePiece charsmap) rebuilt from the T5
/// `tokenizer.json`: the same ids as Java's, and, through the Hugging Face fixture, as the Python reference.
#[test]
fn gguf_t5_matches_java_and_the_reference() {
    let p = common::fixtures().join("cache/tokenizers/t5/tokenizer.json");
    let Ok(text) = std::fs::read_to_string(&p) else { return common::skip("t5 tokenizer.json not downloaded") };
    let json = jllm_base::json::parse(&text).unwrap();
    let vocab = json.get("model").unwrap().list("vocab").unwrap();
    let tokens: Vec<String> = vocab.iter().map(|p| p.as_array().unwrap()[0].as_str().unwrap().to_string()).collect();
    let scores: Vec<f64> = vocab.iter().map(|p| p.as_array().unwrap()[1].as_f64().unwrap()).collect();
    let mut types = vec![NORMAL; tokens.len()];
    for a in json.list("added_tokens").unwrap() {
        let id = a.num("id", -1) as usize;
        types[id] = if a.str("content", "") == "<unk>" { UNKNOWN } else { CONTROL };
    }
    use base64::Engine;
    let charsmap = base64::engine::general_purpose::STANDARD
        .decode(json.get("normalizer").unwrap().str("precompiled_charsmap", ""))
        .unwrap();
    let spec = GgufTokenizerSpec {
        model: Some("t5".into()),
        tokens,
        types: Some(types),
        scores: Some(scores),
        eos_id: 1,
        unk_id: 2,
        add_bos: Some(false),
        precompiled_charsmap: Some(charsmap),
        remove_extra_whitespaces: true,
        ..GgufTokenizerSpec::default()
    };
    let tok = gguf_tokenizer::build(&spec).unwrap();
    let corpus = common::corpus();
    report("gguf t5 (Java)", &compare("gguf t5", &tok, &common::tokenizer_fixture("java/gguf_t5.json"), &corpus));
    // and the Python reference's ids of the Hugging Face fixture
    let hf = common::tokenizer_fixture("hf/t5.json");
    let mut ok = 0;
    for c in hf.list("cases").unwrap() {
        let text = c.str("text", "");
        let want = common::ints(c.get("ids").unwrap());
        let got = tok.encode(text);
        assert_eq!(got, want, "gguf t5 {text:?}");
        assert_eq!(tok.decode(&got), c.str("decoded", ""), "gguf t5 decode {text:?}");
        ok += 1;
    }
    assert!(ok > 100);
}
