//! `engine.constraint-masks=false`: the per-token path of the constraints chooses the same tokens as the masks
//! (the "masks off" check of `ToolCallTest.fakeEngine`). One test in its own binary because the switch is global.

mod common;

use common::*;
use jllm_engine::sampling::{set_fast_masks, JsonConstraint, Sampler, SamplingParams, Schema, SplittableRandom, TokenConstraint};

fn walk(table: &std::sync::Arc<jllm_engine::sampling::TokenTable>, schema: &Schema, vocab: usize, seed: i64) -> Vec<i32> {
    let p = SamplingParams::new(0.8, 20, 0.95, 0.0, 1.0, 0.0, 0.0, seed, 100, vec![]).unwrap();
    let mut s = Sampler::new(p, vocab, &[], None);
    let mut c = JsonConstraint::new(schema, table.clone(), None);
    let mut out = Vec::new();
    for st in 0..60 {
        let mut r = SplittableRandom::new(seed * 1000 + st);
        let mut logits: Vec<f32> = (0..vocab).map(|_| ((r.next_double() - 0.5) * 8.0) as f32).collect();
        let t = s.sample_constrained(&mut logits, &mut c, &|_| false);
        if t < 0 {
            break;
        }
        out.push(t);
        c.accept(t).unwrap();
        s.accept(t);
        if c.must_end() {
            break;
        }
    }
    out
}

#[test]
fn masks_off_choose_the_same_tokens() {
    let (Some(tok), Some(table)) = (qwen3_gguf(), qwen3_table()) else { return skip("Qwen3-0.6B-Q8_0.gguf not downloaded") };
    let text = r#"{"type":"object","properties":{"path":{"type":"string"},"mode":{"enum":["append","replace"]},"line":{"type":"integer"}},"required":["path","mode"],"additionalProperties":false}"#;
    let schema = Schema::compile(&jllm_base::json::parse(text).unwrap()).unwrap();
    let vocab = tok.vocab_size();
    for seed in 1..=3 {
        set_fast_masks(true);
        let with = walk(&table, &schema, vocab, seed);
        set_fast_masks(false);
        let without = walk(&table, &schema, vocab, seed);
        set_fast_masks(true);
        assert!(with.len() > 10);
        assert_eq!(with, without, "seed {seed}: masks off: identical tokens");
    }
}
