//! Port of `model/GemmaMath.java`: the scalar math specific to Gemma 2 / 3, in one place so the CPU backend, the
//! Metal kernels' reference and the unit tests agree on the formulas (transformers' `modeling_gemma2.py` / `3.py`).
#![forbid(unsafe_code)]

/// `gelu_pytorch_tanh`: `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`.
#[allow(clippy::excessive_precision)] // the literal of the Java source, kept to compare
pub fn gelu_tanh(x: f32) -> f32 {
    let u = 0.797_884_560_802_865_4_f32 * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + f64::from(u).tanh() as f32)
}

/// Logit soft-capping `tanh(x / cap) * cap`; `cap <= 0` means off.
pub fn softcap(x: f32, cap: f32) -> f32 {
    if cap > 0.0 { f64::from(x / cap).tanh() as f32 * cap } else { x }
}

/// The gain Gemma's RMSNorm multiplies with: the checkpoint stores `w` and the layer computes
/// `x * rsqrt(mean(x^2) + eps) * (1 + w)`. The converter stores `1 + w`, so the shared norm kernels apply unchanged.
pub fn fold_norm_gain(w: &[f32]) -> Vec<f32> {
    w.iter().map(|&x| 1.0 + x).collect()
}

/// Reference RMSNorm with gain: `x * rsqrt(mean(x^2) + eps) * gain`.
pub fn rmsnorm(x: &[f32], gain: &[f32], eps: f32) -> Vec<f32> {
    let mut ss = 0f64;
    for &v in x {
        ss += f64::from(v) * f64::from(v);
    }
    let scale = (1.0 / (ss / x.len() as f64 + f64::from(eps)).sqrt()) as f32;
    x.iter().zip(gain).map(|(&v, &g)| v * scale * g).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gelu_and_softcap_by_hand() {
        assert!((gelu_tanh(1.0) - 0.8411919).abs() < 1e-5);
        assert!((gelu_tanh(-1.0) + 0.1588081).abs() < 1e-5);
        assert!((gelu_tanh(3.0) - 2.9963627).abs() < 1e-5);
        assert!(gelu_tanh(0.0) == 0.0 && (gelu_tanh(10.0) - 10.0).abs() < 1e-6);
        assert!((softcap(100.0, 50.0) - 48.201379).abs() < 1e-4);
        assert!((softcap(0.5, 50.0) - 0.49998333).abs() < 1e-6 && softcap(7.0, 0.0) == 7.0);
    }

    #[test]
    fn rmsnorm_with_folded_gain() {
        // x = [1 2 3 4], w = [0 0.5 -0.5 1], eps 0: mean(x^2) = 7.5, rsqrt = 0.36514837, gain = [1 1.5 0.5 2]
        let y = rmsnorm(&[1.0, 2.0, 3.0, 4.0], &fold_norm_gain(&[0.0, 0.5, -0.5, 1.0]), 0.0);
        let expect = [0.36514837, 1.0954451, 0.5477226, 2.921187];
        for (a, b) in y.iter().zip(expect) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
        assert_eq!(fold_norm_gain(&[0.0, -1.0, 0.25])[1], 0.0);
    }
}
