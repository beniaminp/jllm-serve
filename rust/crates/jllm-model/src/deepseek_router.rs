//! Port of `model/DeepSeekRouter.java`: the DeepSeek-V2 / V3 expert router (`MoEGate` of `modeling_deepseek.py`), for one
//! token.
//!
//! 1. `scores = softmax(logits)` (V2) or `sigmoid(logits)` (V3);
//! 2. selection, by `topk_method`: `greedy`: the `top_k` highest scores; `group_limited_greedy`: the experts are split
//!    into `n_group` consecutive groups, a group's score is the maximum in it, the `topk_group` best groups are kept and
//!    the `top_k` highest scores inside them win; `noaux_tc`: like the above on `scores + e_score_correction_bias`, with
//!    the group score being the sum of its two best corrected scores; the weights are still the uncorrected scores;
//! 3. if `top_k > 1 && norm_topk_prob`: weights /= (sum + 1e-20);
//! 4. times `routed_scaling_factor` (V3: always; V2: only when not renormalized).
//!
//! Ties go to the lower index. The Metal kernel `router_ds` implements the same rule.
#![forbid(unsafe_code)]

use crate::mlp::DeepSeek;
use jllm_formats::javamath;

/// `logits`: router logits `[n_experts]`, overwritten with the scores; `bias`: `e_score_correction_bias`
/// `[n_experts]`, only read for `noaux_tc`; `idx` receives the `top_k` selected experts; `weight` their routing weights
/// (scaling factor already applied); `scratch`: `[n_experts]` floats of working space.
pub fn select(logits: &mut [f32], bias: Option<&[f32]>, d: &DeepSeek, top_k: usize, norm_top_k: bool, idx: &mut [usize], weight: &mut [f32], scratch: &mut [f32]) {
    let e = logits.len();
    if d.sigmoid {
        for x in logits.iter_mut() {
            *x = 1.0 / (1.0 + f64::from(-*x).exp() as f32);
        }
    } else {
        let mut max = f32::NEG_INFINITY;
        for &x in logits.iter() {
            max = javamath::max(max, x);
        }
        let mut sum = 0f32;
        for x in logits.iter_mut() {
            *x = f64::from(*x - max).exp() as f32;
            sum += *x;
        }
        for x in logits.iter_mut() {
            *x /= sum;
        }
    }
    let scores: &[f32] = logits;
    let choice = scratch; // what the selection looks at
    let noaux = d.has_bias();
    for i in 0..e {
        choice[i] = if noaux { scores[i] + bias.expect("noaux_tc needs the correction bias")[i] } else { scores[i] };
    }
    if d.has_groups() {
        let n_group = d.n_group as usize;
        let gs = e / n_group;
        // group scores, then keep the topk_group best groups
        let mut gscore = vec![0f32; n_group];
        for (g, gsc) in gscore.iter_mut().enumerate() {
            let o = g * gs;
            if noaux {
                let (mut b1, mut b2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
                for &v in &choice[o..o + gs] {
                    if v > b1 {
                        b2 = b1;
                        b1 = v;
                    } else if v > b2 {
                        b2 = v;
                    }
                }
                *gsc = if gs > 1 { b1 + b2 } else { b1 };
            } else {
                let mut b1 = f32::NEG_INFINITY;
                for &v in &choice[o..o + gs] {
                    b1 = javamath::max(b1, v);
                }
                *gsc = b1;
            }
        }
        let mut keep = vec![false; n_group];
        for _ in 0..d.topk_group {
            let mut best: Option<usize> = None;
            for g in 0..n_group {
                if !keep[g] && best.is_none_or(|b| gscore[g] > gscore[b]) {
                    best = Some(g);
                }
            }
            keep[best.expect("topk_group <= n_group")] = true;
        }
        for i in 0..e {
            if !keep[i / gs] {
                choice[i] = f32::NEG_INFINITY;
            }
        }
    }
    let mut selected = 0f32;
    for k in 0..top_k {
        let mut best = usize::MAX;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in choice.iter().enumerate().take(e) {
            if v > bv {
                bv = v;
                best = i;
            }
        }
        idx[k] = best;
        weight[k] = scores[best];
        selected += weight[k];
        choice[best] = f32::NEG_INFINITY;
    }
    let renorm = top_k > 1 && norm_top_k;
    if renorm {
        let denom = selected + 1e-20;
        for w in &mut weight[..top_k] {
            *w /= denom;
        }
    }
    if !renorm || d.scale_always {
        for w in &mut weight[..top_k] {
            *w *= d.routed_scale as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mlp::TopK;

    fn ds(top_k: TopK, sigmoid: bool, scale_always: bool) -> DeepSeek {
        DeepSeek { sigmoid, top_k, n_group: 2, topk_group: 1, routed_scale: 2.0, scale_always }
    }

    #[test]
    fn greedy_softmax_v2_scales_only_when_not_renormalized() {
        // logits ln(1), ln(2), ln(3), ln(4): softmax = 0.1 .. 0.4; top 2 = experts 3 and 2
        let l: Vec<f32> = [1f32, 2.0, 3.0, 4.0].iter().map(|x| x.ln()).collect();
        let (mut idx, mut w, mut scratch) = ([0usize; 2], [0f32; 2], [0f32; 4]);
        let mut a = l.clone();
        select(&mut a, None, &ds(TopK::Greedy, false, false), 2, false, &mut idx, &mut w, &mut scratch);
        assert_eq!(idx, [3, 2]);
        assert!((w[0] - 0.8).abs() < 1e-6 && (w[1] - 0.6).abs() < 1e-6, "{w:?}"); // scores 0.4, 0.3 times 2
        // renormalized: 4/7, 3/7 and, since V2 does not scale then, no factor 2
        let mut a = l.clone();
        select(&mut a, None, &ds(TopK::Greedy, false, false), 2, true, &mut idx, &mut w, &mut scratch);
        assert!((w[0] - 4.0 / 7.0).abs() < 1e-6 && (w[1] - 3.0 / 7.0).abs() < 1e-6);
        // V3 scales after renormalizing too
        let mut a = l.clone();
        select(&mut a, None, &ds(TopK::Greedy, false, true), 2, true, &mut idx, &mut w, &mut scratch);
        assert!((w[0] - 8.0 / 7.0).abs() < 1e-6);
    }

    #[test]
    fn noaux_groups_use_the_bias_for_selection_only() {
        // sigmoid(0) = 0.5 for all; the bias makes group 1 (experts 2, 3) win and expert 2 inside it
        let mut l = [0f32; 4];
        let bias = [0.0, 0.0, 0.3, 0.1];
        let (mut idx, mut w, mut scratch) = ([0usize; 1], [0f32; 1], [0f32; 4]);
        select(&mut l, Some(&bias), &ds(TopK::NoauxTc, true, true), 1, false, &mut idx, &mut w, &mut scratch);
        assert_eq!(idx[0], 2);
        assert_eq!(w[0], 0.5 * 2.0); // the weight is the uncorrected score
    }

    #[test]
    fn ties_go_to_the_lower_index() {
        let mut l = [1f32; 4];
        let (mut idx, mut w, mut scratch) = ([0usize; 2], [0f32; 2], [0f32; 4]);
        select(&mut l, None, &ds(TopK::Greedy, false, false), 2, false, &mut idx, &mut w, &mut scratch);
        assert_eq!(idx, [0, 1]);
    }
}
