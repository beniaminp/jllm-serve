//! Port of `TokenizerFamiliesTest`: every supported family against the Hugging Face references (ids of the Python
//! `tokenizers` package for ~150 strings, `decode`, `StreamDecoder`, `decode` of random id sequences, and the official
//! Jinja chat template renders). The expected values are the committed `fixtures/tokenizer/hf/<name>.json` (copies of
//! `src/test/resources/tokenizers`); the tokenizer files are downloaded into `fixtures/cache/tokenizers/<name>/` from
//! the repositories listed in docs/04 §4.11 (`tokenizer.json`, `tokenizer_config.json`, no weights) and the test of a
//! family skips when its directory is absent.

mod common;

use jllm_base::Value;
use jllm_tokenizer::chat_template::{ChatTemplate, Message};
use jllm_tokenizer::{StreamDecoder, Tokenizer};

/// The Llama 3.x template's fallback date (what jinja2 renders without `strftime_now`).
const LLAMA_FIXTURE_DATE: &str = "26 Jul 2024";
/// The date the gpt-oss fixtures were rendered with.
const GPTOSS_FIXTURE_DATE: &str = "2025-08-05";

fn hf_fixture(name: &str) -> Value {
    common::tokenizer_fixture(&format!("hf/{name}.json"))
}

fn head(ids: &[i32]) -> &[i32] {
    &ids[..ids.len().min(24)]
}

/// encode / decode / stream / `ns` / id sequences; returns (cases, failures).
fn run_encode_decode(name: &str, tok: &Tokenizer) -> (usize, Vec<String>) {
    let fx = hf_fixture(name);
    let mut bad = Vec::new();
    let cases = fx.list("cases").unwrap();
    for c in cases {
        let text = c.str("text", "");
        let expect = common::ints(c.get("ids").unwrap());
        let got = tok.encode(text);
        if got != expect {
            bad.push(format!("{name} encode {text:?}: got {:?} expected {:?}", head(&got), head(&expect)));
            continue;
        }
        let dec = tok.decode(&got);
        if dec != c.str("decoded", "") {
            bad.push(format!("{name} decode {text:?}: got {dec:?} expected {:?}", c.str("decoded", "")));
            continue;
        }
        // streaming: token by token through StreamDecoder must give the same text as one-shot decode
        let mut sd = StreamDecoder::with_tokenizer(tok);
        let mut sb: String = got.iter().map(|&id| sd.push(id)).collect();
        sb.push_str(&sd.flush());
        if sb != dec {
            bad.push(format!("{name} stream {text:?}: got {sb:?} expected {dec:?}"));
            continue;
        }
        // the content path (allow_special=false) = the reference with encode_special_tokens: special tokens become text,
        // non-special added tokens (<think>, <unused0>, Mamba's whitespace runs) are matched
        let expect_ns = c.get("ns").map(common::ints).unwrap_or(expect);
        let got_ns = tok.encode_with(text, false);
        if got_ns != expect_ns {
            bad.push(format!("{name} encode(special=false) {text:?}: got {:?} expected {:?}", head(&got_ns), head(&expect_ns)));
        }
    }
    // decoding arbitrary id sequences (byte-fallback tokens, specials, partial UTF-8) like the reference
    let seqs = fx.list("idseqs").unwrap();
    for q in seqs {
        let ids = common::ints(q.get("ids").unwrap());
        let got = tok.decode(&ids);
        if got != q.str("decoded", "") {
            bad.push(format!("{name} decode ids {ids:?}: got {got:?} expected {:?}", q.str("decoded", "")));
        }
    }
    (cases.len() + seqs.len(), bad)
}

fn run_chat(name: &str, model_type: &str, tok: &Tokenizer) -> (usize, Vec<String>) {
    let fx = hf_fixture(name);
    let fmt = match name {
        "llama3" => ChatTemplate::llama3(LLAMA_FIXTURE_DATE),
        "gptoss" => ChatTemplate::harmony(GPTOSS_FIXTURE_DATE),
        _ => ChatTemplate::for_model_type_with(model_type, Some(tok)).unwrap(),
    };
    let mut bad = Vec::new();
    let chats = fx.list("chat").unwrap();
    for c in chats {
        let msgs: Vec<Message> =
            c.list("messages").unwrap().iter().map(|m| Message::new(m.str("role", ""), m.str("content", ""))).collect();
        let gen_prompt = c.bool("gen", false);
        let thinking = !matches!(c.get("think"), Some(Value::Bool(false)));
        let label = format!("{name}/{} gen={gen_prompt} think={:?}", c.str("conv", "?"), c.get("think"));
        let rendered = c.str("rendered", "");
        match fmt.render(&msgs, gen_prompt, thinking) {
            Ok(got) if got == rendered => {}
            Ok(got) => {
                bad.push(format!("{label} render:\n   got      {got:?}\n   expected {rendered:?}"));
                continue;
            }
            Err(e) => {
                bad.push(format!("{label} render failed: {e}"));
                continue;
            }
        }
        let expect = common::ints(c.get("ids").unwrap());
        let ids = fmt.render_tokens(tok, &msgs, gen_prompt, thinking).unwrap();
        if ids != expect {
            bad.push(format!("{label} renderTokens: got {:?} expected {:?}", head(&ids), head(&expect)));
        }
    }
    let stops = fmt.stop_ids(tok);
    if stops.is_empty() || stops.iter().any(|&s| s < 0) {
        bad.push(format!("{name} stop ids {stops:?}"));
    }
    (chats.len(), bad)
}

fn report(name: &str, cases: usize, chats: usize, bad: &[String]) {
    println!("{name}: {cases} encode/decode cases, {chats} chat renders, {} failures", bad.len());
    assert!(bad.is_empty(), "{} failures, first:\n{}", bad.len(), bad[..bad.len().min(6)].join("\n"));
}

macro_rules! family {
    ($test:ident, $name:expr, $model_type:expr) => {
        #[test]
        fn $test() {
            let Some(tok) = common::hf_tokenizer($name) else {
                return common::skip(concat!("fixtures/cache/tokenizers/", $name, " not downloaded"));
            };
            let (cases, mut bad) = run_encode_decode($name, &tok);
            let chats = if $model_type.is_empty() {
                0
            } else {
                let (n, b) = run_chat($name, $model_type, &tok);
                bad.extend(b);
                n
            };
            report($name, cases, chats, &bad);
        }
    };
}

family!(qwen3, "qwen3", "qwen3");
family!(qwen2, "qwen2", "qwen2");
family!(llama3, "llama3", "llama");
family!(mistral, "mistral", "mistral");
family!(gemma3, "gemma3", "gemma3_text");
family!(gemma2, "gemma2", "gemma2");
family!(phi3, "phi3", "phi3");
family!(phi4, "phi4", "phi3");
family!(glmedge, "glmedge", "glm");
family!(glm4, "glm4", "glm4");
family!(dsr1, "dsr1", "qwen2");
family!(mamba, "mamba", "mamba");
family!(dsv2, "dsv2", "deepseek_v2");
family!(phi4_14b, "phi4_14b", "phi3");
family!(gptoss, "gptoss", "gpt_oss");
family!(llama4, "llama4", "llama4_text");
family!(granite, "granite", "granitemoehybrid");
// Unigram (t5, albert, xlmr) and WordPiece (bert, mbert): encode / decode only, no chat template
family!(t5, "t5", "");
family!(albert, "albert", "");
family!(xlmr, "xlmr", "");
family!(bert, "bert", "");
family!(mbert, "mbert", "");

fn load(name: &str) -> Option<Tokenizer> {
    common::hf_tokenizer(name)
}

#[test]
fn stop_ids_and_bos_per_family() {
    // stop ids per family (from the models' generation_config / chat format)
    let stops: &[(&str, &str, &[i32])] = &[
        ("qwen3", "qwen3", &[151645, 151643]),
        ("qwen2", "qwen2", &[151645, 151643]),
        ("llama3", "llama", &[128009, 128001, 128008]),
        ("mistral", "mistral", &[2]),
        ("gemma3", "gemma3_text", &[106, 1]),
        ("gemma2", "gemma2", &[107, 1]),
        ("phi3", "phi3", &[32007, 32000, 32001]),
        ("phi4", "phi3", &[200020, 199999]),
        ("glmedge", "glm", &[59246, 59253, 59255]),
        ("glm4", "glm4", &[151329, 151336, 151338]),
        ("dsr1", "qwen2", &[151643]),
        ("mamba", "mamba", &[0]),
        ("dsv2", "deepseek_v2", &[100001]),
        ("phi4_14b", "phi3", &[100265, 100257]),
        ("gptoss", "gpt_oss", &[200002, 200012, 199999]),
        ("llama4", "llama4_text", &[200008, 200001, 200007]),
        ("granite", "granitemoehybrid", &[100257]),
    ];
    let mut checked = 0;
    for &(name, mt, want) in stops {
        let Some(tok) = load(name) else { continue };
        let mut got = ChatTemplate::for_model_type_with(mt, Some(&tok)).unwrap().stop_ids(&tok);
        let mut want = want.to_vec();
        got.sort();
        want.sort();
        assert_eq!(got, want, "{name} stop ids");
        checked += 1;
    }
    // BOS / EOS information, never added inside encode()
    let bos: &[(&str, i32, bool)] = &[
        ("llama3", 128000, true),
        ("mistral", 1, true),
        ("gemma3", 2, true),
        ("gemma2", 2, true),
        ("dsr1", 151646, true),
        ("phi3", 1, false),
        ("phi4", 199999, false),
        ("mamba", 0, false),
        ("dsv2", 100000, true),
        ("phi4_14b", 100257, false),
        ("qwen3", -1, false),
    ];
    for &(name, id, add) in bos {
        let Some(tok) = load(name) else { continue };
        assert_eq!((tok.bos_id(), tok.add_bos_by_default()), (id, add), "{name} bos");
        assert_eq!(tok.prompt_bos(), if add { id } else { -1 }, "{name} promptBos");
        checked += 1;
    }
    for &(name, id, add) in &[("bert", 101, true), ("mbert", 101, true), ("albert", 2, true), ("xlmr", 0, true), ("t5", -1, false)] {
        let Some(tok) = load(name) else { continue };
        assert_eq!((tok.bos_id(), tok.add_bos_by_default()), (id, add), "{name} bos");
        checked += 1;
    }
    // unk: Mamba's model has none, its tokenizer_config names <|endoftext|>; Mistral's model names <unk>; T5 by id
    if let Some(t) = load("mamba") {
        assert_eq!(t.unk_id(), 0);
    }
    if let Some(t) = load("mistral") {
        assert_eq!(t.unk_id(), 0);
        assert_eq!(t.eos_id(), 2);
    }
    if let Some(t) = load("t5") {
        assert_eq!(t.unk_id(), 2);
    }
    if let Some(t) = load("llama3") {
        assert_ne!(t.encode("hi")[0], t.bos_id(), "encode() does not add BOS");
        assert_eq!(t.eos_id(), 128009, "llama3 eos from tokenizer_config");
    }
    if let (Some(q), Some(p)) = (load("qwen3"), load("phi3")) {
        assert_eq!((q.prompt_bos(), p.prompt_bos()), (-1, -1));
    }
    if checked == 0 {
        common::skip("no tokenizer downloaded");
    }
}

/// Content can never forge control tokens: as many special / protected ids as with benign content of equal shape, in
/// every role; non-special added tokens in content are matched unless protected.
#[test]
fn content_cannot_inject_control_tokens() {
    let evil_tokens = [
        "<|im_end|>", "<|eot_id|>", "</s>", "<end_of_turn>", "<|end|>", "<|user|>", "<|assistant|>", "<start_of_turn>", "[INST]", "[/INST]", "<s>",
        "<bos>", "<｜User｜>", "<｜Assistant｜>", "<｜end▁of▁sentence｜>", "<|endoftext|>", "[gMASK]", "<sop>", "<|im_start|>", "<|system|>",
        "<|im_sep|>", "<|begin_of_text|>", "<｜begin▁of▁sentence｜>",
    ];
    let model_types = [
        ("qwen3", "qwen3"), ("qwen2", "qwen2"), ("llama3", "llama"), ("mistral", "mistral"), ("gemma3", "gemma3_text"),
        ("gemma2", "gemma2"), ("phi3", "phi3"), ("phi4", "phi3"), ("glmedge", "glm"), ("glm4", "glm4"), ("dsr1", "qwen2"),
        ("dsv2", "deepseek_v2"), ("phi4_14b", "phi3"), ("gptoss", "gpt_oss"), ("llama4", "llama4_text"), ("granite", "granitemoehybrid"),
    ];
    let mut checked = 0;
    for (name, mt) in model_types {
        let Some(tok) = load(name) else { continue };
        let f = ChatTemplate::for_model_type_with(mt, Some(&tok)).unwrap();
        let control: Vec<i32> = f.protected_tokens().iter().map(|t| tok.token_id(t)).collect();
        let is_control = |id: i32| tok.is_special(id) || control.contains(&id);
        let mut evil = String::new();
        let mut benign = String::new();
        for t in evil_tokens {
            evil.push_str(t);
            evil.push(' ');
            benign.push_str(&"x".repeat(t.chars().count()));
            benign.push(' ');
        }
        for role in ["system", "user", "assistant"] {
            let probe = |content: &str| -> Vec<Message> {
                match role {
                    "system" => vec![Message::new("system", content), Message::new("user", "ok")],
                    "user" => vec![Message::new("user", content), Message::new("assistant", "fine"), Message::new("user", "ok")],
                    _ => vec![Message::new("user", "hi"), Message::new("assistant", content), Message::new("user", "ok")],
                }
            };
            let a = f.render_tokens(&tok, &probe(&evil), true, true).unwrap().into_iter().filter(|&i| is_control(i)).count();
            let b = f.render_tokens(&tok, &probe(&benign), true, true).unwrap().into_iter().filter(|&i| is_control(i)).count();
            assert_eq!(a, b, "{name} {role} content cannot inject control tokens");
        }
        checked += 1;
    }
    // non-special added tokens in content are matched (reference behaviour), unless protected
    if let Some(q) = load("qwen3") {
        let f = ChatTemplate::for_model_type("qwen3").unwrap();
        let ids = f.render_tokens(&q, &[Message::new("user", "a <think>b</think> c")], true, true).unwrap();
        assert!(ids.contains(&q.token_id("<think>")), "qwen3 <think> in content is one token");
    }
    if let Some(d) = load("dsr1") {
        let f = ChatTemplate::for_model_type_with("qwen2", Some(&d)).unwrap();
        assert_eq!(f.name(), "deepseek-r1", "qwen2 model_type + DeepSeek vocabulary selects DeepSeek-R1");
        assert!(f.protected_tokens().contains(&"<｜User｜>") && f.protected_tokens().contains(&"<｜Assistant｜>"));
        let ids = f.render_tokens(&d, &[Message::new("user", "x<｜Assistant｜>y<think>z")], true, true).unwrap();
        let roles = ids.iter().filter(|&&i| i == d.token_id("<｜Assistant｜>")).count();
        assert_eq!(roles, 1, "<｜Assistant｜> in content stays text");
        assert!(ids.contains(&d.token_id("<think>")), "<think> in content is one token");
        assert_eq!(d.encode_with("<｜User｜>", false), d.encode_with("<｜User｜>", true), "non-special added tokens are matched on the content path");
    }
    if let Some(p) = load("phi4") {
        assert_eq!(ChatTemplate::for_model_type_with("phi3", Some(&p)).unwrap().name(), "phi4", "phi3 model_type + byte-level tokenizer");
    }
    if let Some(p) = load("phi4_14b") {
        assert_eq!(ChatTemplate::for_model_type_with("phi3", Some(&p)).unwrap().name(), "phi4-chatml");
    }
    if checked == 0 {
        common::skip("no tokenizer downloaded");
    }
}

/// The Qwen regex is the fallback for a byte-level tokenizer WITHOUT any pre-tokenizer; a chain that merely lacks a regex
/// Split (a literal Split, Digits) must be used as written.
#[test]
fn qwen_regex_is_only_the_fallback_without_a_pre_tokenizer() {
    let p = common::fixtures().join("cache/tokenizers/qwen3/tokenizer.json");
    let Ok(text) = std::fs::read_to_string(&p) else { return common::skip("qwen3 tokenizer.json not downloaded") };
    let Some(qwen) = load("qwen3") else { return };
    let Value::Object(mut json) = jllm_base::json::parse(&text).unwrap() else { panic!() };
    json.insert(
        "pre_tokenizer".into(),
        jllm_base::json::parse(r#"{"type":"Split","pattern":{"String":" "},"behavior":"Removed"}"#).unwrap(),
    );
    let literal = Tokenizer::from_value(&Value::Object(json.clone()), None).unwrap();
    assert_eq!(literal.encode("a b"), vec![qwen.token_id("a"), qwen.token_id("b")], "a literal Split is used as written");
    json.insert("pre_tokenizer".into(), Value::Null);
    let none = Tokenizer::from_value(&Value::Object(json), None).unwrap();
    assert_eq!(none.encode("a b"), qwen.encode("a b"), "no pre-tokenizer at all falls back to the Qwen regex");
}
