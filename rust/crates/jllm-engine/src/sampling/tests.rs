//! Unit tests that need no fixture: small worked examples of docs/09 and of the trie.

use super::*;
use std::sync::Arc;

fn table(tokens: &[&str]) -> Arc<TokenTable> {
    TokenTable::from_tokens(&tokens.iter().map(|t| if t.is_empty() { None } else { Some(t.as_bytes()) }).collect::<Vec<_>>())
}

#[test]
fn params_validation_and_messages() {
    let ok = SamplingParams::new(0.6, 20, 0.95, 0.0, 1.0, 0.0, 0.0, -1, 10, vec![]).unwrap();
    assert_eq!(ok, SamplingParams { max_tokens: 10, ..SamplingParams::defaults() });
    assert_eq!(ok.with_seed(5).seed, 5);
    assert_eq!(ok.with_max_tokens(7).max_tokens, 7);
    let e = SamplingParams::new(f32::NAN, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 0, 1, vec![]).unwrap_err();
    assert_eq!(
        e.to_string(),
        "sampling parameters must be finite numbers: temperature=NaN, top_k=0, top_p=1.0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0"
    );
    let e = SamplingParams::new(1.0, 0, 0.0, 0.0, 1.0, 0.0, 0.0, 0, 1, vec![]).unwrap_err();
    assert!(e.to_string().starts_with("invalid sampling parameters (temperature >= 0, top_k >= 0, 0 < top_p <= 1,"), "{e}");
    assert!(SamplingParams::new(1.0, -1, 1.0, 0.0, 1.0, 0.0, 0.0, 0, 1, vec![]).is_err());
    assert!(SamplingParams::new(1.0, 0, 1.0, 1.5, 1.0, 0.0, 0.0, 0, 1, vec![]).is_err());
    assert!(SamplingParams::new(1.0, 0, 1.0, 0.0, 0.0, 0.0, 0.0, 0, 1, vec![]).is_err());
}

/// The worked example of docs/09 §9.3: top-3 of [1.2, 4.0, 0.5, 3.1, 2.2, 3.7] are ids 1, 5, 3.
#[test]
fn top_k_worked_example_is_greedy_under_k1_and_ordered_otherwise() {
    let logits = [1.2f32, 4.0, 0.5, 3.1, 2.2, 3.7];
    let p = SamplingParams::new(1.0, 3, 1.0, 0.0, 1.0, 0.0, 0.0, 42, 1, vec![]).unwrap();
    let mut s = Sampler::new(p, 6, &[], None);
    let mut l = logits;
    s.sample(&mut l);
    assert_eq!(s.distribution().0, &[1, 5, 3]);
    let g = SamplingParams::new(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0, 1, 1, vec![]).unwrap();
    let mut s = Sampler::new(g, 6, &[], None);
    assert!(s.greedy_plain());
    assert_eq!(s.sample(&mut logits.clone()), 1);
}

#[test]
fn penalties_follow_the_java_formulas() {
    // repetition 2: positive logits are divided, negative multiplied; presence + frequency only for generated tokens
    let p = SamplingParams::new(0.0, 0, 1.0, 0.0, 2.0, 0.5, 0.25, 1, 1, vec![]).unwrap();
    let mut s = Sampler::new(p, 4, &[0, 1], None);
    s.accept(2);
    s.accept(2);
    let mut l = [4.0f32, -2.0, 3.0, 1.0];
    s.sample(&mut l);
    assert_eq!(l, [2.0, -4.0, 3.0 / 2.0 - (0.5 + 0.25 * 2.0), 1.0]);
}

#[test]
fn trie_mask_and_extendable() {
    let t = table(&["a", "ab", "abc", "b", "", "ba", "ab"]);
    let trie = t.trie();
    assert!(trie.extendable(b"a") && trie.extendable(b"ab") && !trie.extendable(b"abc") && !trie.extendable(b"x"));
    // an automaton that accepts bytes only in non-decreasing order
    #[derive(Clone)]
    struct Alpha(u8);
    impl ByteFeed for Alpha {
        fn feed(&mut self, b: u8) -> bool {
            if b >= self.0 {
                self.0 = b;
                true
            } else {
                false
            }
        }
    }
    let mut mask = vec![0u64; 1];
    let visited = trie.allowed(Alpha(b'a'), &mut mask);
    // ids 0 a, 1 ab, 2 abc, 3 b and 6 (a second "ab") are allowed; "ba" (id 5) is not (a after b); id 4 is absent
    assert_eq!(mask[0], 0b100_1111);
    assert_eq!(visited, 5); // the nodes a, ab, abc, b and ba (the last one refused)
}

#[test]
fn budget_stops_the_walk() {
    let t = table(&["a", "b", "c", "d"]);
    #[derive(Clone)]
    struct Any;
    impl ByteFeed for Any {
        fn feed(&mut self, _: u8) -> bool {
            true
        }
    }
    let mut mask = vec![0u64; 1];
    assert_eq!(t.trie().allowed_within(Any, &mut mask, 2), -1);
    let mut mask = vec![0u64; 1];
    assert_eq!(t.trie().allowed_within(Any, &mut mask, 4), 4);
    assert_eq!(mask[0], 0b1111);
}

#[test]
fn json_constraint_small_cases() {
    let schema = Schema::compile(&jllm_base::json::parse(r#"{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}"#).unwrap()).unwrap();
    let c = JsonConstraint::new(&schema, TokenTable::empty(), None);
    assert!(c.completes_with("{\"n\": 12}") && c.completes_with("{ \"n\" :\n 1 , \"x\": [1.5e3] }"));
    assert!(!c.allows_text("{\"n\": 1.5") && !c.allows_text("{}") && !c.allows_text("[") && !c.allows_text("{\"n\": 1}x"));
    // at most one newline and 64 blanks in a row
    assert!(!c.allows_text("{\n\n") && c.allows_text(&format!("{{{}", " ".repeat(64))) && !c.allows_text(&format!("{{{}", " ".repeat(65))));
}

#[test]
fn tool_call_syntax_is_hermes_for_every_family() {
    use jllm_tokenizer::chat_template::ChatTemplate;
    for t in ["qwen3", "llama", "mistral", "gemma3", "glm4", "gpt_oss"] {
        if let Ok(f) = ChatTemplate::for_model_type(t) {
            assert_eq!(ToolCallSyntax::for_format(&f), ToolCallSyntax::Hermes, "{t}");
        }
    }
}

/// The worked example of rust/docs/06-sampling.md §6.3 (logits 3, 2, 1, 0 at T = 0.6, top-p 0.95, seed 42).
#[test]
fn doc_worked_example() {
    let mut r = SplittableRandom::new(42);
    assert_eq!(r.next_double(), 0.7415648787718233);
    let p = SamplingParams::new(0.6, 0, 0.95, 0.0, 1.0, 0.0, 0.0, 42, 1, vec![]).unwrap();
    let mut s = Sampler::new(p, 4, &[], None);
    let mut l = [3.0f32, 2.0, 1.0, 0.0];
    assert_eq!(s.sample(&mut l), 0);
    let (idx, val, total) = s.distribution();
    assert_eq!(idx, &[0, 1]); // the nucleus: 0.812 + 0.153 = 0.965 >= 0.95
    assert_eq!(val[0], 1.0);
    assert!((val[1] - 0.188_875_62).abs() < 1e-7);
    assert!((total - 1.188_875_615_596_771_3).abs() < 1e-12);
}
