//! Port of `engine/TokenLogprob.java`: the log-probability of one token and its most likely alternatives, from the raw
//! logits (log-softmax, before penalties, bias, temperature or constraints).
//!
//! The arithmetic is Java's: the differences `z - max` are `f32`, `exp` and `ln` are `f64` (`Math.exp`, `Math.log`), the
//! results are rounded to `f32`. `Math.exp` can differ from Rust's `exp` in the last bit of the `f64`; after the rounding to
//! `f32` the value is the same except in the rare case of a result within 2^-29 of a rounding boundary.
#![forbid(unsafe_code)]

/// One generated (or prompt) token's log-probability.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub token: i32,
    /// Natural log, at most 0.
    pub logprob: f32,
    /// The most likely token ids at this position, most likely first (may be empty).
    pub top_tokens: Vec<i32>,
    pub top_logprobs: Vec<f32>,
}

/// `Math.max(float, float)`: NaN wins.
fn jmax(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return a;
    }
    if b.is_nan() {
        return b;
    }
    if a == 0.0 && b == 0.0 {
        return if a.is_sign_negative() { b } else { a };
    }
    if a >= b { a } else { b }
}

impl TokenLogprob {
    /// `logits`: raw logits (only the first `vocab` count); `top`: how many alternatives (0 = none).
    pub fn of(logits: &[f32], vocab: usize, token: i32, top: usize) -> TokenLogprob {
        let mut max = f32::NEG_INFINITY;
        for &x in &logits[..vocab] {
            max = jmax(max, x);
        }
        let mut sum = 0f64;
        for &x in &logits[..vocab] {
            sum += f64::from(x - max).exp();
        }
        let lse = f64::from(max) + sum.ln();
        let top = top.min(vocab);
        let mut ids = vec![0i32; top];
        let mut vals = vec![0f32; top];
        let mut n = 0usize;
        if top > 0 {
            for (i, &x) in logits[..vocab].iter().enumerate() {
                // insertion into a short sorted list; most tokens fail the first test
                if n == top && x <= vals[n - 1] {
                    continue;
                }
                let mut j = if n < top {
                    n += 1;
                    n - 1
                } else {
                    n - 1
                };
                while j > 0 && vals[j - 1] < x {
                    vals[j] = vals[j - 1];
                    ids[j] = ids[j - 1];
                    j -= 1;
                }
                vals[j] = x;
                ids[j] = i as i32;
            }
        }
        let lp: Vec<f32> = vals.iter().map(|&v| (f64::from(v) - lse) as f32).collect();
        TokenLogprob { token, logprob: (f64::from(logits[token as usize]) - lse) as f32, top_tokens: ids, top_logprobs: lp }
    }
}
