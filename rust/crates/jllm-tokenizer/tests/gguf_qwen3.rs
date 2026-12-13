//! The tokenizer built from the metadata of `Qwen3-0.6B-Q8_0.gguf` against Java 21's `GgufTokenizer` + `Tokenizer`
//! (fixtures `qwen3_gguf_*.json`, generated from the Java classes compiled on Java 21; see rust/docs/03-tokenizer.md):
//! ids of 1100 tricky strings with special tokens on and off, `decode`, the `StreamDecoder` pieces, random id sequences
//! (partial UTF-8, special tokens, ids out of range), and the golden prompt ids of the Qwen3 reference run.

mod common;

use jllm_base::Value;
use jllm_tokenizer::StreamDecoder;

fn describe(text: &str) -> String {
    let t: String = text.chars().take(60).collect();
    format!("{t:?}")
}

#[test]
fn encode_and_decode_match_java() {
    let Some(tok) = common::qwen3_gguf() else { return common::skip("Qwen3-0.6B-Q8_0.gguf not downloaded") };
    let corpus = common::corpus();
    let mut checked = 0;
    let mut bad: Vec<String> = Vec::new();
    for part in 0..2 {
        let fx = common::tokenizer_fixture(&format!("qwen3_gguf_encode_{part}.json"));
        let from = fx.num("from", 0) as usize;
        for (k, c) in fx.list("cases").unwrap().iter().enumerate() {
            let text = &corpus[from + k];
            let ids = common::ints(c.get("ids").unwrap());
            let ns = c.get("ns").map(common::ints).unwrap_or_else(|| ids.clone());
            let dec = c.str("dec", "");
            let got = tok.encode(text);
            let got_ns = tok.encode_with(text, false);
            checked += 1;
            if got != ids {
                bad.push(format!("encode #{} {}: want {ids:?} got {got:?}", from + k, describe(text)));
            } else if got_ns != ns {
                bad.push(format!("encode(special=false) #{} {}: want {ns:?} got {got_ns:?}", from + k, describe(text)));
            } else if tok.decode(&got) != dec {
                bad.push(format!("decode #{} {}: want {dec:?} got {:?}", from + k, describe(text), tok.decode(&got)));
            }
        }
    }
    assert_eq!(checked, corpus.len());
    assert!(bad.is_empty(), "{} of {checked} differ:\n{}", bad.len(), bad[..bad.len().min(10)].join("\n"));
}

#[test]
fn stream_decoder_and_id_sequences_match_java() {
    let Some(tok) = common::qwen3_gguf() else { return common::skip("Qwen3-0.6B-Q8_0.gguf not downloaded") };
    let corpus = common::corpus();
    let fx = common::tokenizer_fixture("qwen3_gguf_decode.json");
    assert_eq!(fx.num("vocab_size", 0) as usize, tok.vocab_size());
    assert_eq!(fx.num("bos", 0) as i32, tok.bos_id());
    assert_eq!(fx.num("eos", 0) as i32, tok.eos_id());
    assert_eq!(fx.num("unk", 0) as i32, tok.unk_id());
    assert_eq!(fx.bool("add_bos", true), tok.add_bos_by_default());
    assert_eq!(fx.num("prompt_bos", 0) as i32, tok.prompt_bos());
    assert_eq!(fx.bool("byte_level", false), tok.is_byte_level());
    assert_eq!(fx.num("strip", 9) as usize, tok.decode_strip_leading());

    for s in fx.list("stream").unwrap() {
        let text = &corpus[s.num("i", 0) as usize];
        let want = common::strings(s.get("pieces").unwrap());
        let ids = tok.encode(text);
        let mut d = StreamDecoder::with_tokenizer(tok);
        let mut got: Vec<String> = ids.iter().map(|&id| d.push(id)).collect();
        got.push(d.flush());
        assert_eq!(got, want, "stream of {}", describe(text));
        assert_eq!(got.concat(), tok.decode(&ids));
    }
    let mut partial = 0;
    for q in fx.list("idseqs").unwrap() {
        let ids = common::ints(q.get("ids").unwrap());
        assert_eq!(tok.decode(&ids), q.str("dec", ""), "decode of {ids:?}");
        let mut d = StreamDecoder::with_tokenizer(tok);
        let mut got: Vec<String> = ids.iter().map(|&id| d.push(id)).collect();
        got.push(d.flush());
        let want = common::strings(q.get("pieces").unwrap());
        assert_eq!(got, want, "stream of {ids:?}");
        partial += want.iter().filter(|p| p.is_empty()).count();
    }
    assert!(partial > 20, "the sequences must exercise held-back partial characters ({partial})");
}

/// The prompts of `fixtures/golden/qwen3-0.6b-q8_0-greedy.json` (made by the numpy reference from token ids looked up in
/// the vocabulary): decoding the ids gives the text the prompt names, and encoding that text gives the ids back.
#[test]
fn golden_prompt_ids_decode_and_round_trip() {
    let Some(tok) = common::qwen3_gguf() else { return common::skip("Qwen3-0.6B-Q8_0.gguf not downloaded") };
    let text = std::fs::read_to_string(common::fixtures().join("golden/qwen3-0.6b-q8_0-greedy.json")).unwrap();
    let g = jllm_base::json::parse(&text).unwrap();
    let Some(Value::Object(prompts)) = g.get("prompts") else { panic!("no prompts") };
    let mut n = 0;
    for (name, p) in prompts {
        let prompt = common::ints(p.get("prompt_ids").unwrap());
        let generated = common::ints(p.get("generated_ids").unwrap());
        // the token strings the reference printed are the byte-level surface forms of the ids
        for (ids, key) in [(&prompt, "token_strings"), (&generated, "generated_strings")] {
            let strings = common::strings(p.get(key).unwrap());
            assert_eq!(strings.len(), ids.len());
            for (id, s) in ids.iter().zip(&strings) {
                assert_eq!(tok.token_string(*id), Some(s.as_str()), "{name}: surface form of {id}");
            }
        }
        let decoded = tok.decode(&prompt);
        assert_eq!(tok.encode(&decoded), prompt, "{name}: {decoded:?} encodes back to the prompt ids");
        // the generated text reads back as text
        let all: Vec<i32> = prompt.iter().chain(&generated).copied().collect();
        let full = tok.decode(&all);
        assert!(full.starts_with(&decoded), "{name}: {full:?}");
        n += 1;
    }
    assert!(n >= 2);
    // the first prompt of the golden README: "The capital of France is"
    assert_eq!(tok.decode(&[785, 6722, 315, 9625, 374]), "The capital of France is");
    assert_eq!(tok.encode("The capital of France is"), vec![785, 6722, 315, 9625, 374]);
}
