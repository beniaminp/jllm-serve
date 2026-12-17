//! Port of `cpu/MoeExperts.java` and the routers / `MoeFfn` of `cpu/CpuBackend.java` (docs/12, C6b).
//!
//! The routed experts of a mixture-of-experts layer on the CPU, after the router chose them:
//! `x[t] += sum_k routeWeight[t*topK+k] * down_e(silu(gate_e(xb[t])) * up_e(xb[t]))` with `e = assign[...]`.
//! A slot whose `assign` is -1 is skipped (a `MoeSplit` experiment). The plain experts use the single-token int8 / float
//! kernels for one token and Java's float prefill rows for a chunk; the special gpt-oss / Llama 4 arithmetic is in
//! [`activate`].
#![forbid(unsafe_code)]

use jllm_formats::javamath;
use jllm_model::mlp::{ExpertSpec, Moe, Router};
use jllm_model::weights::MoeWeights;

use crate::matmul::CpuMatmul;
use crate::vector;

/// Scratch shared by a backend / batch for router logits, expert assignment and the MoE per-slot buffers.
pub struct MoeScratch {
    pub assign: Vec<i32>,
    pub route_weight: Vec<f32>,
    gate_up: Vec<f32>,
    hidden: Vec<f32>,
    down: Vec<f32>,
    expert_start: Vec<usize>,
    expert_fill: Vec<usize>,
    used_experts: Vec<usize>,
    slot_order: Vec<usize>,
    logits: Vec<f32>,
    work: Vec<f32>,
    idx: Vec<usize>,
    weight: Vec<f32>,
}

impl MoeScratch {
    /// Sized for chunks of up to `max_batch` tokens, layers of up to `max_experts` experts of width `max_moe_dim`,
    /// `max_top_k` experts per token, and a model of width `dim`.
    pub fn new(max_batch: usize, max_top_k: usize, max_experts: usize, max_moe_dim: usize, dim: usize) -> MoeScratch {
        let slots = max_batch * max_top_k;
        let experts = max_experts.max(1);
        let top_k = max_top_k.max(1);
        MoeScratch {
            assign: vec![-1; slots],
            route_weight: vec![0.0; slots],
            gate_up: vec![0.0; slots * 2 * max_moe_dim],
            hidden: vec![0.0; slots * max_moe_dim],
            down: vec![0.0; slots * dim],
            expert_start: vec![0; max_experts + 1],
            expert_fill: vec![0; max_experts],
            used_experts: vec![0; max_experts],
            slot_order: vec![0; slots],
            logits: vec![0.0; experts],
            work: vec![0.0; experts],
            idx: vec![0; top_k],
            weight: vec![0.0; top_k],
        }
    }

    pub fn slots(&self) -> usize {
        self.assign.len()
    }

    pub fn ensure_experts(&mut self, experts: usize, top_k: usize) {
        if self.logits.len() < experts {
            self.logits.resize(experts, 0.0);
            self.work.resize(experts, 0.0);
        }
        if self.idx.len() < top_k {
            self.idx.resize(top_k, 0);
            self.weight.resize(top_k, 0.0);
        }
    }
}

/// Gate/up activation of one expert slot (Java `MoeExperts.activate`). A skipped slot (`expert < 0`) gets zeros.
#[allow(clippy::too_many_arguments)]
pub fn activate(es: &ExpertSpec, bias: Option<&[f32]>, expert: i32, rw: f32, gu: &[f32], go: usize, out: &mut [f32], oo: usize, m: usize) {
    if expert < 0 {
        out[oo..oo + m].fill(0.0);
        return;
    }
    let bo = expert as usize * 2 * m;
    let limit = es.clamp_limit;
    let alpha = es.alpha;
    for j in 0..m {
        let mut g = gu[go + j];
        let mut u = gu[go + m + j];
        if let Some(b) = bias {
            g += b[bo + j];
            u += b[bo + m + j];
        }
        if es.weight_input {
            g *= rw;
            u *= rw;
        }
        if es.clamped() {
            g = javamath::min(g, limit);
            u = javamath::max(-limit, javamath::min(limit, u));
            let e = ((-(alpha * g)) as f64).exp() as f32;
            out[oo + j] = (u + 1.0) * (g / (1.0 + e));
        } else {
            let e = ((-g) as f64).exp() as f32;
            out[oo + j] = g / (1.0 + e) * u;
        }
    }
}

/// Token `t`: `x[t*dim..] += sum_k w_k * expert_k(xb[t*dim..])` with the choices at `t*top_k` (Java `MoeExperts.token`).
#[allow(clippy::too_many_arguments)]
pub fn token(
    mm: &mut CpuMatmul,
    scratch: &mut MoeScratch,
    w: &MoeWeights,
    es: &ExpertSpec,
    top_k: usize,
    m: usize,
    t: usize,
    dim: usize,
    xb: &[f32],
    x: &mut [f32],
) {
    let gu = 2 * m;
    let xo = t * dim;
    let ao = t * top_k;
    assert!(dim.is_multiple_of(32) && m.is_multiple_of(32), "MoE widths must be multiples of 32");
    let MoeScratch { assign, route_weight, gate_up, hidden, down, .. } = scratch;
    // all selected experts' gate/up rows
    for k in 0..top_k {
        let e = assign[ao + k];
        let out = &mut gate_up[k * gu..(k + 1) * gu];
        if e < 0 {
            out.fill(0.0);
        } else {
            let r0 = e as usize * gu;
            mm.dot_range(&w.exp_gate_up, r0, r0 + gu, &xb[xo..xo + dim], out, false);
        }
    }
    for k in 0..top_k {
        let e = assign[ao + k];
        if es.special() {
            activate(es, w.gate_up_bias.as_deref(), e, route_weight[ao + k], gate_up.as_slice(), k * gu, hidden.as_mut_slice(), k * m, m);
        } else {
            let (g, u) = (&gate_up[k * gu..k * gu + m], &gate_up[k * gu + m..(k + 1) * gu]);
            vector::silu_mul(g, u, &mut hidden[k * m..(k + 1) * m]);
        }
    }
    let db = w.down_bias.as_deref();
    let w_in = es.weight_input;
    for k in 0..top_k {
        let e = assign[ao + k];
        if e >= 0 {
            let r0 = e as usize * dim;
            mm.dot_range(
                &w.exp_down,
                r0,
                r0 + dim,
                &hidden[k * m..(k + 1) * m],
                &mut down[k * dim..(k + 1) * dim],
                false,
            );
        }
    }
    for r in 0..dim {
        let mut sum = 0f32;
        for k in 0..top_k {
            let e = assign[ao + k];
            if e >= 0 {
                let e = e as usize;
                let d = down[k * dim + r] + db.map_or(0.0, |b| b[e * dim + r]);
                let fac = if w_in { 1.0 } else { route_weight[ao + k] };
                sum += fac * d;
            }
        }
        x[xo + r] += sum;
    }
}

/// Java `MoeExperts.expertMatmul`: for every slot of every used expert, `out[slot * out_stride + r] = dot(W[expert * rows + r], in[src(slot)])`,
/// with the dense prefill kernel: four weight rows dequantized once and shared by every token (`dot4x4` / `dot4` in the
/// same lane order as Java), and the row dot for a remainder. `in_by_slot`: the input row is `slot` itself (the down
/// projection over the per-slot hidden states); else it is its token `slot / top_k`.
#[allow(clippy::too_many_arguments)]
fn expert_matmul(
    wt: &jllm_formats::QTensor,
    rows: usize,
    used: usize,
    top_k: usize,
    input: &[f32],
    in_stride: usize,
    in_by_slot: bool,
    out: &mut [f32],
    out_stride: usize,
    used_experts: &[usize],
    expert_start: &[usize],
    slot_order: &[usize],
) {
    let cols = wt.cols();
    let groups = rows.div_ceil(4);
    let mut tmp = vec![0f32; 4 * cols];
    let mut row_scratch = Vec::new();
    for g in 0..used * groups {
        let ex = used_experts[g / groups];
        let r = (g % groups) * 4;
        let row_base = ex * rows;
        let s_beg = expert_start[ex];
        let s_end = expert_start[ex + 1];
        if r + 4 <= rows {
            for k in 0..4 {
                crate::gguf_float::dequant_row(wt, row_base + r + k, &mut tmp[k * cols..(k + 1) * cols]);
            }
            let w = &tmp[..4 * cols];
            let mut s = s_beg;
            while s + 4 <= s_end {
                let slots = [slot_order[s], slot_order[s + 1], slot_order[s + 2], slot_order[s + 3]];
                let io = slots.map(|sl| if in_by_slot { sl } else { sl / top_k } * in_stride);
                let xs = [0, 1, 2, 3].map(|v| &input[io[v]..io[v] + in_stride]);
                let mut tile = [[0f32; 4]; 4];
                vector::dot4x4(w, cols, xs, &mut tile, false);
                for v in 0..4 {
                    let sl = slots[v];
                    out[sl * out_stride + r..sl * out_stride + r + 4].copy_from_slice(&tile[v]);
                }
                s += 4;
            }
            while s < s_end {
                let sl = slot_order[s];
                let io = if in_by_slot { sl } else { sl / top_k } * in_stride;
                let mut four = [0f32; 4];
                vector::dot4(w, cols, &input[io..io + in_stride], &mut four, false);
                out[sl * out_stride + r..sl * out_stride + r + 4].copy_from_slice(&four);
                s += 1;
            }
        } else {
            for rr in r..rows {
                for s in s_beg..s_end {
                    let sl = slot_order[s];
                    let io = if in_by_slot { sl } else { sl / top_k } * in_stride;
                    let v = crate::gguf_float::dot_row(wt, row_base + rr, &input[io..io + in_stride], &mut row_scratch);
                    out[sl * out_stride + rr] = v;
                }
            }
        }
    }
}

/// A chunk of `n` routed tokens: group the `n * top_k` slots by expert (counting sort), then run each expert's rows
/// with the float prefill row dots and combine in slot order (Java `MoeExperts.batched`).
#[allow(clippy::too_many_arguments)]
pub fn batched(
    _mm: &mut CpuMatmul,
    scratch: &mut MoeScratch,
    w: &MoeWeights,
    es: &ExpertSpec,
    experts: usize,
    top_k: usize,
    m: usize,
    n: usize,
    dim: usize,
    xb: &[f32],
    x: &mut [f32],
) {
    let gu = 2 * m;
    let slots = n * top_k;
    assert!(slots <= scratch.assign.len());
    let MoeScratch { assign, route_weight, gate_up, hidden, down, expert_start, expert_fill, used_experts, slot_order, .. } = scratch;
    expert_start[..experts + 1].fill(0);
    for s in 0..slots {
        let e = assign[s];
        if e >= 0 {
            expert_start[e as usize + 1] += 1;
        } else {
            down[s * dim..(s + 1) * dim].fill(0.0);
        }
    }
    let mut used = 0;
    for i in 0..experts {
        if expert_start[i + 1] > 0 {
            used_experts[used] = i;
            used += 1;
        }
        expert_start[i + 1] += expert_start[i];
        expert_fill[i] = expert_start[i];
    }
    for s in 0..slots {
        let e = assign[s];
        if e >= 0 {
            let at = expert_fill[e as usize];
            slot_order[at] = s;
            expert_fill[e as usize] += 1;
        }
    }
    let _ = used;
    // gate/up of every slot (the float prefill kernel: no int8 activations, like Java's expertMatmul)
    let mut used2 = 0;
    for i in 0..experts {
        if expert_start[i + 1] > expert_start[i] {
            used_experts[used2] = i;
            used2 += 1;
        }
    }
    let slots_gate = slots;
    for s in 0..slots_gate {
        if assign[s] < 0 {
            gate_up[s * gu..(s + 1) * gu].fill(0.0);
        }
    }
    expert_matmul(
        &w.exp_gate_up,
        gu,
        used2,
        top_k,
        xb,
        dim,
        false,
        gate_up,
        gu,
        used_experts,
        expert_start,
        slot_order,
    );

    for s in 0..slots {
        let e = assign[s];
        if es.special() {
            activate(es, w.gate_up_bias.as_deref(), e, route_weight[s], gate_up.as_slice(), s * gu, hidden.as_mut_slice(), s * m, m);
        } else {
            let (g, u) = (&gate_up[s * gu..s * gu + m], &gate_up[s * gu + m..(s + 1) * gu]);
            vector::silu_mul(g, u, &mut hidden[s * m..(s + 1) * m]);
        }
    }
    expert_matmul(
        &w.exp_down,
        dim,
        used2,
        top_k,
        hidden,
        m,
        true,
        down,
        dim,
        used_experts,
        expert_start,
        slot_order,
    );
    if es.weight_input || w.down_bias.is_some() {
        let db = w.down_bias.as_deref();
        let w_in = es.weight_input;
        for t in 0..n {
            let s0 = t * top_k;
            for r in 0..dim {
                let mut sum = 0f32;
                for k in 0..top_k {
                    let e = assign[s0 + k];
                    if e >= 0 {
                        let e = e as usize;
                        let d = down[(s0 + k) * dim + r] + db.map_or(0.0, |b| b[e * dim + r]);
                        let fac = if w_in { 1.0 } else { route_weight[s0 + k] };
                        sum += fac * d;
                    }
                }
                x[t * dim + r] += sum;
            }
        }
        return;
    }
    for t in 0..n {
        let s0 = t * top_k;
        vector::combine(
            &route_weight[s0..s0 + top_k],
            &down[s0 * dim..(s0 + top_k) * dim],
            dim,
            &mut x[t * dim..(t + 1) * dim],
        );
    }
}

/// Router logits and top-k selection for token `t` (Java `MoeFfn.run` + the three `route*` methods). Writes
/// `scratch.assign[ao .. ao+top_k]` and `scratch.route_weight[ao ..]`.
#[allow(clippy::too_many_arguments)]
pub fn route(
    router: &Router,
    spec: &Moe,
    w: &MoeWeights,
    scratch: &mut MoeScratch,
    xb: &[f32],
    xo: usize,
    ao: usize,
    dim: usize,
) {
    let e = spec.experts;
    let top_k = spec.top_k;
    scratch.ensure_experts(e, top_k);
    let MoeScratch { assign, route_weight, logits, work, idx, weight, .. } = scratch;
    // logits[i] = dot(router[i], xb[t])
    for i in 0..e {
        logits[i] = vector::dot(&w.router[i * dim..(i + 1) * dim], &xb[xo..xo + dim]);
    }
    match router {
        Router::Softmax => {
            let logits = &mut logits[..e];
            let mut max = f32::NEG_INFINITY;
            for &x in logits.iter() {
                max = javamath::max(max, x);
            }
            let mut sum = 0f32;
            for x in logits.iter_mut() {
                let p = ((*x - max) as f64).exp() as f32;
                *x = p;
                sum += p;
            }
            let mut selected = 0f32;
            for k in 0..top_k {
                let mut best = 0usize;
                let mut bv = f32::NEG_INFINITY;
                for (i, &v) in logits.iter().enumerate() {
                    if v > bv {
                        bv = v;
                        best = i;
                    }
                }
                assign[ao + k] = best as i32;
                let wt = bv / sum;
                route_weight[ao + k] = wt;
                selected += wt;
                logits[best] = f32::NEG_INFINITY;
            }
            if spec.norm_top_k && selected > 0.0 {
                for k in 0..top_k {
                    route_weight[ao + k] /= selected;
                }
            }
        }
        Router::TopLogits { sigmoid, .. } => {
            let logits = &mut logits[..e];
            if let Some(b) = w.router_bias.as_deref() {
                for i in 0..e {
                    logits[i] += b[i];
                }
            }
            for k in 0..top_k {
                let mut best = 0usize;
                let mut bv = f32::NEG_INFINITY;
                for (i, &v) in logits.iter().enumerate() {
                    if v > bv {
                        bv = v;
                        best = i;
                    }
                }
                assign[ao + k] = best as i32;
                route_weight[ao + k] = bv;
                logits[best] = f32::NEG_INFINITY;
            }
            if *sigmoid {
                for k in 0..top_k {
                    let r = route_weight[ao + k];
                    route_weight[ao + k] = 1.0 / (1.0 + ((-r) as f64).exp() as f32);
                }
                return;
            }
            let max = route_weight[ao];
            let mut sum = 0f32;
            for k in 0..top_k {
                let p = ((route_weight[ao + k] - max) as f64).exp() as f32;
                route_weight[ao + k] = p;
                sum += p;
            }
            for k in 0..top_k {
                route_weight[ao + k] /= sum;
            }
        }
        Router::DeepSeek(r) => {
            jllm_model::deepseek_router::select(
                &mut logits[..e],
                w.router_bias.as_deref(),
                r,
                top_k,
                spec.norm_top_k,
                &mut idx[..top_k],
                &mut weight[..top_k],
                &mut work[..e],
            );
            for k in 0..top_k {
                assign[ao + k] = idx[k] as i32;
                route_weight[ao + k] = weight[k];
            }
        }
    }
}

/// One MoE layer over `n` rows of `xb`: route, experts (batched for a chunk unless deterministic), then the dense
/// shared SwiGLU when the layer has shared experts (Java `CpuBackend.MoeFfn.run`). `gate_up` / `hidden` belong to the
/// workspace and are sized for `max_mlp_dim`.
#[allow(clippy::too_many_arguments)]
pub fn moe_layer(
    mm: &mut CpuMatmul,
    scratch: &mut MoeScratch,
    spec: &Moe,
    w: &MoeWeights,
    deterministic: bool,
    n: usize,
    dim: usize,
    xb: &[f32],
    x: &mut [f32],
    gate_up: &mut [f32],
    hidden: &mut [f32],
) {
    let top_k = spec.top_k;
    if n > 1 && !deterministic {
        for t in 0..n {
            route(&spec.router, spec, w, scratch, xb, t * dim, t * top_k, dim);
        }
        batched(mm, scratch, w, &spec.spec, spec.experts, top_k, spec.moe_dim, n, dim, xb, x);
    } else {
        for t in 0..n {
            route(&spec.router, spec, w, scratch, xb, t * dim, t * top_k, dim);
            token(mm, scratch, w, &spec.spec, top_k, spec.moe_dim, t, dim, xb, x);
        }
    }
    if let (Some(shared_spec), Some(shared_w)) = (spec.shared, w.shared.as_ref()) {
        let sd = shared_spec.hidden;
        mm.mul(&shared_w.gate_up, xb, gate_up, n, false);
        for t in 0..n {
            let (g, u) = (&gate_up[t * 2 * sd..t * 2 * sd + sd], &gate_up[t * 2 * sd + sd..(t + 1) * 2 * sd]);
            vector::silu_mul(g, u, &mut hidden[t * sd..(t + 1) * sd]);
        }
        mm.mul(&shared_w.down, &hidden[..n * sd], x, n, true);
    }
}
