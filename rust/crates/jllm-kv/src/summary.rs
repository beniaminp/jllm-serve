//! Port of `kv/KvSummary.java`: the arithmetic of block summaries for sparse decode attention (docs/27), shared by the CPU
//! and Metal backends and by the tests: the per-channel minimum and maximum of a block's keys, stored as IEEE halves
//! rounded *outwards* (the minimum down, the maximum up) so that the stored box always contains the real keys, the upper
//! bound of `q.k` built on it, and the total order in which blocks are ranked.
#![forbid(unsafe_code)]

use jllm_formats::halves::{f16_to_f32, f32_to_f16};

/// The largest finite half; summary values are clamped to `[-HALF_MAX, HALF_MAX]` (a key beyond it is not a real key).
pub const HALF_MAX: f32 = 65504.0;

fn clamp(x: f32) -> f32 {
    if x.is_nan() { 0.0 } else { x.clamp(-HALF_MAX, HALF_MAX) }
}

/// The largest half that is `<= x` (x clamped to the finite halves; NaN counts as 0).
pub fn down(x: f32) -> u16 {
    let x = clamp(x);
    let h = f32_to_f16(x);
    if f16_to_f32(h) > x {
        // rounded up to the nearest half: one step towards -infinity
        let b = h as u32;
        return if b == 0 {
            0x8001
        } else if b & 0x8000 == 0 {
            (b - 1) as u16
        } else {
            (b + 1) as u16
        };
    }
    h
}

/// The smallest half that is `>= x` (x clamped to the finite halves; NaN counts as 0).
pub fn up(x: f32) -> u16 {
    let x = clamp(x);
    let h = f32_to_f16(x);
    if f16_to_f32(h) < x {
        // rounded down: one step towards +infinity
        let b = h as u32;
        return if b == 0x8000 || b == 0 {
            1
        } else if b & 0x8000 == 0 {
            (b + 1) as u16
        } else {
            (b - 1) as u16
        };
    }
    h
}

/// The bound of Quest (Tang et al. 2024): for every key `k` of a block with per-channel minima `lo` and maxima `hi`,
/// `q.k = sum q_i k_i <= sum max(q_i lo_i, q_i hi_i)`, because each `k_i` lies in `[lo_i, hi_i]` and `q_i k_i` is linear in
/// it, so its largest value is at one of the two ends.
pub fn bound(q: &[f32], qo: usize, lo: &[f32], hi: &[f32], o: usize, n: usize) -> f32 {
    let mut s = 0f32;
    for i in 0..n {
        let a = q[qo + i] * lo[o + i];
        let b = q[qo + i] * hi[o + i];
        s += jllm_formats::javamath::max(a, b);
    }
    s
}

/// A total order on (score, block) pairs that agrees with the float order of the scores and prefers the lower block on a
/// tie.
pub fn rank(score: f32, block: u32) -> i64 {
    let bits = score.to_bits() as i32;
    let key = if bits >= 0 { bits } else { bits ^ 0x7FFF_FFFF }; // monotone in the float value (-0 sorts just below +0)
    (i64::from(key) << 32) | (0xFFFF_FFFFu64 - u64::from(block)) as i64
}

/// The `k` best of the `m` candidates by [`rank`] (candidate `i` is block `base + i`), as ascending block numbers: the
/// blocks a decode step attends besides the sinks and the window. When `m <= k` all of them.
pub fn top(scores: &[f32], base: u32, m: usize, k: usize) -> Vec<u32> {
    let take = k.min(m);
    let mut r: Vec<i64> = (0..m).map(|i| rank(scores[i], base + i as u32)).collect();
    if take < m {
        r.select_nth_unstable(m - take); // r[m - take ..] are the `take` largest (the ranks are distinct)
    }
    let mut out: Vec<u32> = (0..take).map(|i| (0xFFFF_FFFFu64 - (r[m - take + i] as u64 & 0xFFFF_FFFF)) as u32).collect();
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outward_rounding_contains_the_value() {
        for &x in &[0.0f32, -0.0, 1.0, 0.1, -0.1, 1e-8, -1e-8, 65504.0, 70000.0, -70000.0, 3.25, -2.5, f32::NAN] {
            let c = clamp(x);
            assert!(f16_to_f32(down(x)) <= c, "down({x})");
            assert!(f16_to_f32(up(x)) >= c, "up({x})");
        }
    }

    #[test]
    fn rank_is_monotone_and_prefers_the_lower_block() {
        assert!(rank(1.0, 5) > rank(0.5, 1));
        assert!(rank(-1.0, 5) < rank(-0.5, 1));
        assert!(rank(2.0, 1) > rank(2.0, 2));
        assert!(rank(-0.0, 3) < rank(0.0, 3));
    }

    #[test]
    fn top_picks_best_ascending() {
        let s = [0.1, 0.9, 0.5, 0.9, -1.0, 0.7];
        assert_eq!(top(&s, 10, 6, 3), vec![11, 13, 15]);
        assert_eq!(top(&s, 0, 6, 10), vec![0, 1, 2, 3, 4, 5]);
    }
}
