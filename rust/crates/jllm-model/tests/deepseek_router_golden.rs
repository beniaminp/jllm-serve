//! `deepseek_router::select` against Java's `DeepSeekRouter.select` on 240 random cases (all three `topk_method`s, softmax
//! and sigmoid scores, group counts, ties, renormalization and the V2 / V3 scaling rule):
//! `fixtures/model/deepseek_router_cases.txt`. Indices exactly; weights bit for bit (the only transcendental is `exp`,
//! rounded to f32 afterwards; a last-bit difference of the f64 `exp` would show here).

use jllm_model::deepseek_router::select;
use jllm_model::mlp::{DeepSeek, TopK};
use std::path::PathBuf;

fn floats(s: &str) -> Vec<f32> {
    s.split_whitespace().map(|x| f32::from_bits(u32::from_str_radix(x, 16).unwrap())).collect()
}

#[test]
fn matches_java() {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/model/deepseek_router_cases.txt");
    let text = std::fs::read_to_string(p).unwrap();
    let mut n = 0;
    for line in text.lines() {
        let parts: Vec<&str> = line.split('|').collect();
        let h: Vec<&str> = parts[0].trim_start_matches("DS ").split_whitespace().collect();
        let d = DeepSeek {
            sigmoid: h[0] == "true",
            top_k: TopK::ALL[h[1].parse::<usize>().unwrap()],
            n_group: h[2].parse().unwrap(),
            topk_group: h[3].parse().unwrap(),
            routed_scale: h[4].parse().unwrap(),
            scale_always: h[5] == "true",
        };
        let top_k: usize = h[6].parse().unwrap();
        let norm = h[7] == "true";
        let mut logits = floats(parts[1]);
        let bias = floats(parts[2]);
        let want_idx: Vec<usize> = parts[3].split_whitespace().map(|x| x.parse().unwrap()).collect();
        let want_w = floats(parts[4]);
        let (mut idx, mut w, mut scratch) = (vec![0usize; top_k], vec![0f32; top_k], vec![0f32; logits.len()]);
        select(&mut logits, Some(&bias), &d, top_k, norm, &mut idx, &mut w, &mut scratch);
        assert_eq!(idx, want_idx, "{line}");
        assert!(w.iter().zip(&want_w).all(|(a, b)| a.to_bits() == b.to_bits()), "{line}\n{w:?} vs {want_w:?}");
        n += 1;
    }
    assert_eq!(n, 240);
}
