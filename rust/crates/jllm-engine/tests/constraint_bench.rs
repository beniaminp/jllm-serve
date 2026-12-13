//! The assertions of `src/test/java/org/robomiri/jllm/ConstraintBench.java` (its `--quick` mode, run by the Maven
//! build): constrained sampling with the real Qwen3 vocabulary and synthetic logits, teacher-forced along a
//! reference tool-call argument object. Every sampled token is allowed by the automaton, a greedy token is the most
//! likely allowed token (found by brute force over the vocabulary, independent of the masks), the reference text
//! completes the constraint, and a mask costs a few hundred trie nodes, not the vocabulary. The timing mode of the
//! Java class is not ported (it prints numbers and asserts nothing).
//!
//! This binary holds exactly one test: it reads the global mask statistics.

#![allow(clippy::collapsible_if)]

mod common;

use common::*;
use jllm_engine::sampling::{mask_stats, JsonConstraint, Sampler, SamplingParams, Schema, SplittableRandom, TokenConstraint};

const SCHEMA: &str = r#"{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"line":{"type":"integer"},"overwrite":{"type":"boolean"},"mode":{"enum":["append","replace"]}},"required":["path","content"],"additionalProperties":false}"#;
const TEXT: &str = "{\"path\": \"src/main/java/org/example/Foo.java\", \"content\": \"public class Foo {\\n    private final int x = 1;\\n\\n    int x() {\\n        return x;\\n    }\\n}\\n\", \"line\": 42, \"overwrite\": true, \"mode\": \"replace\"}";

/// A standard normal from two uniform draws (Box-Muller); the Java bench used `nextGaussian`, whose exact values
/// do not matter here.
fn gaussian(r: &mut SplittableRandom) -> f32 {
    let u1 = 1.0 - r.next_double();
    let u2 = r.next_double();
    ((-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()) as f32
}

#[allow(clippy::too_many_arguments)]
fn run(shape: &str, temp: f32, schema: &Schema, table: &std::sync::Arc<jllm_engine::sampling::TokenTable>, reference: &[i32], vocab: usize, round: i64) {
    let mut rnd = SplittableRandom::new(round * 31 + 7);
    let p = SamplingParams::new(temp, 0, if temp == 0.0 { 1.0 } else { 0.95 }, 0.0, 1.0, 0.0, 0.0, 1, 1000, vec![]).unwrap();
    let mut s = Sampler::new(p, vocab, &[], None);
    let constrained = shape != "unconstrained";
    let mut c = JsonConstraint::new(schema, table.clone(), None);
    let mut logits = vec![0f32; vocab];
    for (step, &t) in reference.iter().enumerate() {
        for l in logits.iter_mut() {
            *l = gaussian(&mut rnd) * 2.0;
        }
        match shape {
            "distracted" => {
                for _ in 0..40 {
                    let at = rnd.next_int_bounded(vocab as i32) as usize;
                    logits[at] = 15.0 + rnd.next_double() as f32 * 4.0;
                }
                logits[t as usize] = 14.0;
            }
            "disagree" => logits[t as usize] += 3.0,
            _ => logits[t as usize] = 20.0, // agree (and the unconstrained floor)
        }
        let original = logits.clone();
        let got = if constrained { s.sample_constrained(&mut logits, &mut c, &|_| false) } else { s.sample(&mut logits) };
        assert!(got >= 0, "nothing allowed");
        if constrained {
            assert!(c.allows_bytes(table.bytes(got).unwrap()), "step {step}: sampled token {got} is not allowed");
            if temp == 0.0 && step % 4 == 0 {
                // greedy: the most likely allowed token, by brute force
                let mut best = -1i32;
                for id in 0..vocab as i32 {
                    if let Some(b) = table.bytes(id) {
                        if (best < 0 || original[id as usize] > original[best as usize]) && c.allows_bytes(b) {
                            best = id;
                        }
                    }
                }
                assert_eq!(
                    original[got as usize], original[best as usize],
                    "step {step} ({shape}): greedy picked {got}, the most likely allowed token is {best}"
                );
            }
        }
        c.accept(t).unwrap();
    }
    assert!(c.can_end(), "the reference text does not complete the constraint");
}

#[test]
fn constraint_bench_quick() {
    let (Some(tok), Some(table)) = (qwen3_gguf(), qwen3_table()) else { return skip("Qwen3-0.6B-Q8_0.gguf not downloaded") };
    let schema = Schema::compile(&jllm_base::json::parse(SCHEMA).unwrap()).unwrap();
    let reference = tok.encode(TEXT);
    let vocab = tok.vocab_size();
    let (m0, n0) = mask_stats();
    for shape in ["unconstrained", "agree", "distracted", "disagree"] {
        for temp in [0f32, 0.7] {
            for round in 0..2 {
                run(shape, temp, &schema, &table, &reference, vocab, round);
            }
        }
    }
    let (m1, n1) = mask_stats();
    let (masks, nodes) = (m1 - m0, n1 - n0);
    assert!(masks > 0, "the disagreeing logits never needed a trie mask");
    assert!(nodes / masks <= 5000, "a trie mask visits {} nodes on average, expected a few hundred", nodes / masks);
    eprintln!("constraint bench passed ({masks} trie masks, {} nodes each)", nodes / masks);
}
