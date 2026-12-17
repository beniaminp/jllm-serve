//! Port of `ConstraintBench.java`: cost of constrained sampling (the JSON mask) with a real vocabulary and synthetic
//! logits, teacher-forced along a reference tool-call argument object.
//!
//! `constraint_bench [--quick] [model-dir] [rounds]` (`-Dwarm=true` is `JLLM_CONSTRAINT_WARM=true` here).
#![allow(clippy::too_many_arguments, clippy::explicit_counter_loop, clippy::needless_range_loop, clippy::collapsible_if, clippy::manual_is_multiple_of)]
use jllm_base::json;
use jllm_engine::sampling::{
    mask_stats, JsonConstraint, MaskCache, Sampler, SamplingParams, Schema, SplittableRandom, TokenConstraint, TokenTable,
};
use jllm_tokenizer::Tokenizer;
use std::path::Path;
use std::sync::Arc;

const SCHEMA: &str = r#"{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"},"line":{"type":"integer"},"overwrite":{"type":"boolean"},"mode":{"enum":["append","replace"]}},"required":["path","content"],"additionalProperties":false}"#;
const TEXT: &str = "{\"path\": \"src/main/java/org/example/Foo.java\", \"content\": \"public class Foo {\\n    private final int x = 1;\\n\\n    int x() {\\n        return x;\\n    }\\n}\\n\", \"line\": 42, \"overwrite\": true, \"mode\": \"replace\"}";

fn gaussian(r: &mut SplittableRandom) -> f64 {
    // A standard normal from two uniform draws (Box-Muller); Java's SplittableRandom.nextGaussian is the same
    // distribution and the masks asserted in --quick do not depend on the exact stream.
    let u1 = 1.0 - r.next_double();
    let u2 = r.next_double();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn run(
    shape: &str,
    temp: f32,
    schema: &Schema,
    table: &Arc<TokenTable>,
    reference: &[i32],
    vocab: usize,
    round: i64,
    cache: Option<MaskCache>,
    check: bool,
) -> Result<u64, String> {
    let mut rnd = SplittableRandom::new(round * 31 + 7);
    let p = SamplingParams::new(temp, 0, if temp == 0.0 { 1.0 } else { 0.95 }, 0.0, 1.0, 0.0, 0.0, 1, 1000, vec![])
        .map_err(|e| e.to_string())?;
    let mut s = Sampler::new(p, vocab, &[], None);
    let constrained = shape != "unconstrained";
    let mut c = JsonConstraint::new(schema, table.clone(), cache);
    let mut logits = vec![0f32; vocab];
    let mut original = if check { vec![0f32; vocab] } else { Vec::new() };
    let mut ns = 0u128;
    let mut step = 0usize;
    for &t in reference {
        for i in 0..vocab {
            logits[i] = gaussian(&mut rnd) as f32 * 2.0;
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
            _ => logits[t as usize] = 20.0,
        }
        if check {
            original.copy_from_slice(&logits);
        }
        let t0 = std::time::Instant::now();
        let got = if constrained {
            s.sample_constrained(&mut logits, &mut c, &|_| false)
        } else {
            s.sample(&mut logits)
        };
        ns += t0.elapsed().as_nanos();
        if got < 0 {
            return Err("nothing allowed".to_string());
        }
        if check && constrained {
            if !c.allows_bytes(table.bytes(got).unwrap_or(&[])) {
                return Err(format!("step {step}: sampled token {got} is not allowed"));
            }
            if temp == 0.0 && step % 4 == 0 {
                let mut best = -1i32;
                for id in 0..vocab as i32 {
                    if let Some(b) = table.bytes(id) {
                        if (best < 0 || original[id as usize] > original[best as usize]) && c.allows_bytes(b) {
                            best = id;
                        }
                    }
                }
                if best < 0 || original[got as usize] != original[best as usize] {
                    return Err(format!(
                        "step {step} ({shape}): greedy picked {got} ({}), the most likely allowed token is {best} ({} )",
                        original[got as usize],
                        if best >= 0 { original[best as usize] } else { f32::NAN }
                    ));
                }
            }
        }
        c.accept(t).map_err(|e| e.to_string())?;
        step += 1;
    }
    if check && !c.can_end() {
        return Err("the reference text does not complete the constraint".to_string());
    }
    Ok(ns as u64)
}

fn main() {
    if let Err(e) = main_result() {
        eprintln!("constraint_bench: {e}");
        std::process::exit(1);
    }
}

fn main_result() -> Result<(), String> {
    let mut quick = false;
    let mut model = "models/Qwen_Qwen3-0.6B".to_string();
    let mut rounds = 20i64;
    let mut positional = 0;
    for a in std::env::args().skip(1) {
        if a == "--quick" {
            quick = true;
        } else if positional == 0 {
            model = a;
            positional += 1;
        } else {
            rounds = a.parse().map_err(|_| format!("rounds: {a}"))?;
        }
    }
    if quick {
        rounds = rounds.min(2);
    }
    let tok = Tokenizer::load(&Path::new(&model).join("tokenizer.json")).map_err(|e| e.to_string())?;
    let schema = Schema::compile(&json::parse(SCHEMA).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let table = TokenTable::for_tokenizer(&tok);
    let reference = tok.encode(TEXT);
    let vocab = tok.vocab_size();
    println!(
        "reference: {} tokens, vocabulary {}{}",
        reference.len(),
        vocab,
        if quick { " (quick: answers checked)" } else { "" }
    );
    let (masks0, nodes0) = mask_stats();
    let warm = std::env::var("JLLM_CONSTRAINT_WARM").is_ok_and(|v| v.eq_ignore_ascii_case("true"));
    for shape in ["unconstrained", "agree", "distracted", "disagree"] {
        for temp in [0f32, 0.7] {
            let mut best = u64::MAX;
            let cache = if warm { Some(MaskCache::new()) } else { None };
            for r in 0..rounds {
                let ns = run(shape, temp, &schema, &table, &reference, vocab, r, cache.clone(), quick)?;
                best = best.min(ns);
            }
            let (m, n) = mask_stats();
            println!(
                "{:<13} {}: {:>7.1} us/token (best of {}; {} trie masks so far, {} nodes)",
                shape,
                if temp == 0.0 { "greedy " } else { "T=0.7  " },
                best as f64 / 1000.0 / reference.len() as f64,
                rounds,
                m,
                n
            );
        }
    }
    if quick {
        let (m1, n1) = mask_stats();
        let masks = m1 - masks0;
        let nodes = n1 - nodes0;
        if masks == 0 {
            return Err("the disagreeing logits never needed a trie mask".to_string());
        }
        if nodes / masks > 5000 {
            return Err(format!("a trie mask visits {} nodes on average, expected a few hundred", nodes / masks));
        }
        println!("constraint bench passed ({masks} trie masks, {} nodes each)", nodes / masks);
    }
    Ok(())
}
