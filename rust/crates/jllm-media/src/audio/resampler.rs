//! Port of `audio/Resampler.java`: sample-rate conversion by a polyphase windowed-sinc filter.
//!
//! A Kaiser window (beta 8.6), 24 zero crossings per side at the lower of the two rates. The rates are reduced by
//! their gcd to L/M; output sample j is the input convolved with the filter's phase `(j * M) mod L` around input
//! position `j * M / L`, so each phase is a short pre-computed FIR (no sine evaluated per sample). Downsampling
//! low-passes at 0.95 of the output Nyquist frequency first, so nothing above it folds back.
//!
//! Hand-ported rather than `rubato`: the output has to equal the Java engine's (and so the decoded text of the
//! Whisper tests), and rubato's sinc resamplers differ in window family (no Kaiser), phase quantisation, cutoff
//! convention, normalisation and edge handling, so it is not a drop-in for these numbers; not tried further (docs chapter 12,
//! "Decisions"). The `f32` accumulation order is the Java one, so the results are bit-equal up to the last digit of
//! `sin` / `sqrt` evaluated in `f64`.

const ZERO_CROSSINGS: i32 = 24;
const BETA: f64 = 8.6;
const CUTOFF: f64 = 0.95;

/// Converts `input` from `from_rate` to `to_rate` Hz. Equal rates (or an empty input) return a copy; a non-positive
/// rate is treated as "nothing to convert" too (Java divides by zero there).
pub fn resample(input: &[f32], from_rate: i32, to_rate: i32) -> Vec<f32> {
    if from_rate == to_rate || input.is_empty() || from_rate <= 0 || to_rate <= 0 {
        return input.to_vec();
    }
    let g = gcd(from_rate, to_rate);
    let l = i64::from(to_rate / g);
    let m = i64::from(from_rate / g);
    let exact = l <= 4096; // an odd ratio such as 44100 -> 16001 uses the nearest of 4096 phases instead
    let phases: i64 = if exact { l } else { 4096 };
    let step = m;
    let ratio = f64::from(to_rate) / f64::from(from_rate);
    let cutoff = ratio.min(1.0) * CUTOFF; // in cycles per input sample * 2 (relative to Nyquist)
    let half = (f64::from(ZERO_CROSSINGS) / cutoff).ceil() as i32;
    let taps = (2 * half) as usize;
    let i0 = bessel0(BETA);
    let mut table = vec![0f32; phases as usize * taps];
    let mut t = vec![0f64; taps];
    for p in 0..phases as usize {
        let frac = p as f64 / phases as f64; // sub-sample position of the output inside the input grid
        let mut sum = 0f64;
        for (k, tk) in t.iter_mut().enumerate() {
            let x = f64::from(k as i32 - half + 1) - frac; // distance from the output instant, in input samples
            let w = if x.abs() >= f64::from(half) {
                0.0
            } else {
                let r = x / f64::from(half);
                bessel0(BETA * (1.0 - r * r).sqrt()) / i0
            };
            let s = if x == 0.0 { cutoff } else { (std::f64::consts::PI * cutoff * x).sin() / (std::f64::consts::PI * x) };
            *tk = s * w;
            sum += *tk;
        }
        for k in 0..taps {
            table[p * taps + k] = (t[k] / sum) as f32; // unity gain at DC
        }
    }
    let out_len = (input.len() as i64 * l / m) as usize;
    let mut out = vec![0f32; out_len];
    let n = input.len() as i64;
    for (j, o) in out.iter_mut().enumerate() {
        let (base, ph) = if exact {
            let num = j as i64 * step;
            (num / phases, (num % phases) as usize)
        } else {
            let pos = (j as f64 * m as f64) / l as f64;
            let base = pos.floor() as i64;
            let ph = crate::javamath::round_f64((pos - base as f64) * phases as f64);
            if ph == phases { (base + 1, 0) } else { (base, ph as usize) }
        };
        let f = &table[ph * taps..(ph + 1) * taps];
        let start = base - i64::from(half) + 1;
        let mut acc = 0f32;
        if start >= 0 && start + taps as i64 <= n {
            let src = &input[start as usize..start as usize + taps];
            for (fk, sk) in f.iter().zip(src) {
                acc += fk * sk;
            }
        } else {
            for (k, fk) in f.iter().enumerate() {
                let idx = start + k as i64;
                if idx >= 0 && idx < n {
                    acc += fk * input[idx as usize];
                }
            }
        }
        *o = acc;
    }
    out
}

fn gcd(a: i32, b: i32) -> i32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

fn bessel0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let q = x * x / 4.0;
    for k in 1..60 {
        term *= q / (f64::from(k) * f64::from(k));
        sum += term;
        if term < 1e-14 * sum {
            break;
        }
    }
    sum
}
