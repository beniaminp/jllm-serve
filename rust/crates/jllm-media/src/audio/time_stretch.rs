//! Port of `audio/TimeStretch.java`: pitch-preserving time stretching by waveform-similarity overlap-add (WSOLA).
//! The output is built from 20 ms Hann-windowed frames placed every 10 ms; frame k is cut from the input near position
//! `k * 10 ms * speed`, at the offset (within +-5 ms) whose first half best continues the samples that would naturally
//! have followed the previous frame (normalised cross-correlation), so periodic structure such as voiced speech stays
//! in phase.

#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop)]

use std::f64::consts::PI;

use crate::javamath::round_f64;

/// `TimeStretch.stretch`: `speed` 0.25 .. 4; 2 plays twice as fast (half as long) and 1 returns the input unchanged.
pub fn stretch(input: &[f32], rate: i32, speed: f64) -> Vec<f32> {
    if (speed - 1.0).abs() < 1e-3 || input.len() < 4 {
        return input.to_vec();
    }
    let hs = (rate / 100).max(8) as usize; // synthesis hop (10 ms)
    let n = 2 * hs; // frame length (20 ms)
    let tol = (hs / 2) as isize; // search range
    let out_len = round_f64(input.len() as f64 / speed).max(0) as usize;
    let mut out = vec![0f32; out_len + n];
    let mut win = vec![0f32; n];
    for i in 0..n {
        win[i] = (0.5 - 0.5 * (2.0 * PI * (i as f64 + 0.5) / n as f64).cos()) as f32;
    }
    let frames = out_len.div_ceil(hs);
    let mut prev: isize = 0; // input position of the previous frame
    for k in 0..frames {
        let target = round_f64(k as f64 * hs as f64 * speed) as isize;
        let pos: isize = if k == 0 {
            0
        } else {
            let natural = prev + hs as isize; // what followed the previous frame in the input
            let mut best = target.clamp(0, input.len() as isize - 1);
            let mut best_score = f64::NEG_INFINITY;
            for d in -tol..=tol {
                let c = target + d;
                if c < 0 || c + hs as isize > input.len() as isize || natural + hs as isize > input.len() as isize {
                    continue;
                }
                let mut dot = 0f64;
                let mut e = 1e-9f64;
                for i in 0..hs {
                    let a = input[(c as usize) + i];
                    let b = input[(natural as usize) + i];
                    // Java `float a = ...; double dot = 0; dot += a * b`: the product is rounded to float first
                    dot += f64::from(a * b);
                    e += f64::from(a * a);
                }
                let score = dot / e.sqrt();
                if score > best_score {
                    best_score = score;
                    best = c;
                }
            }
            best
        };
        let o = k * hs;
        for i in 0..n {
            let src = pos + i as isize;
            if src >= 0 && (src as usize) < input.len() && o + i < out.len() {
                out[o + i] += win[i] * input[src as usize];
            }
        }
        prev = pos;
    }
    out.truncate(out_len);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_one_is_the_input() {
        let x: Vec<f32> = (0..100).map(|i| (i as f32 * 0.1).sin()).collect();
        assert_eq!(stretch(&x, 24000, 1.0), x);
    }

    #[test]
    fn a_tone_stays_at_its_pitch_and_changes_length() {
        let rate = 24000i32;
        let input: Vec<f32> = (0..rate as usize * 2)
            .map(|i| (0.5 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / rate as f64).sin()) as f32)
            .collect();
        for speed in [0.5, 1.5, 2.0] {
            let out = stretch(&input, rate, speed);
            let mut crossings = 0;
            for i in 2000..out.len() - 2000 {
                if out[i - 1] < 0.0 && out[i] >= 0.0 {
                    crossings += 1;
                }
            }
            let hz = crossings as f64 / ((out.len() - 4000) as f64 / rate as f64);
            assert!((out.len() as isize - (input.len() as f64 / speed) as isize).abs() < 2, "length at {speed}");
            assert!((hz - 440.0).abs() < 12.0, "pitch {hz} at {speed}");
        }
    }
}
