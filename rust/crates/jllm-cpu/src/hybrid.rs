//! Port of `cpu/HybridCpuBackend.java`: Granite 4, Nemotron-H and Jamba (attention / state-space hybrids) on the
//! CPU. Each layer is `x += residual * mixer(norm1(x))`, then `x += residual * ffn(norm2(x))`; the mixer is grouped
//! query attention (only those layers keep a KV cache), Mamba-2 or Mamba-1 state-space block, or absent (Nemotron-H's
//! feed-forward-only layers); the feed-forward block is a dense SwiGLU / ReLU-squared MLP, a MoE with optional shared
//! MLP, or absent. See `rust/docs/35-hybrid-cpu.md`.
#![forbid(unsafe_code)]

use std::sync::Arc;

use jllm_base::{Error, Result};
use jllm_formats::QTensor;
use jllm_formats::javamath;
use jllm_model::backend::{Model, SlotState};
use jllm_model::hybrid::{HybridArch, Mixer};
use jllm_model::mlp::Mlp;
use jllm_model::model_weights::ModelWeights;
use jllm_model::rope::Rope;
use jllm_model::scaling::Scaling;
use jllm_model::weights::{GqaWeights, HybridMixer, MlpWeights, MoeWeights};

use crate::cpu_backend::CpuOptions;
use crate::kv::{AttnOpts, HeadShape, KvCache};
use crate::level::Level;
use crate::mamba::{conv_step, scan_step, softplus};
use crate::matmul::CpuMatmul;
use crate::moe::{self, MoeScratch};
use crate::pool::ThreadPool;
use crate::vector;

/// Scalar `silu(gate) * up` over the stacked `[n, 2 * hdim]` rows (Java `HybridCpuBackend.siluMul`, which uses the
/// scalar `VectorKernels.silu`, not the fast-math vector SwiGLU of the dense backend).
fn silu_mul_scalar(gate_up: &[f32], hidden: &mut [f32], n: usize, hdim: usize) {
    for t in 0..n {
        for j in 0..hdim {
            let gi = t * 2 * hdim + j;
            hidden[t * hdim + j] = vector::silu(gate_up[gi]) * gate_up[gi + hdim];
        }
    }
}

pub struct HybridModel {
    weights: Arc<ModelWeights>,
    opts: CpuOptions,
    pool: Arc<ThreadPool>,
    arch: HybridArch,
    name: String,
}

pub struct HybridSlot {
    kv: Option<KvCache>,
    rope: Option<Rope>,
    conv_state: Vec<Vec<f32>>,
    ssm_state: Vec<Vec<f32>>,
    state_pos: i64,
    mm: CpuMatmul,
    x: Vec<f32>,
    xb: Vec<f32>,
    mix_out: Vec<f32>,
    ffn_out: Vec<f32>,
    proj: Vec<f32>,
    conv: Vec<f32>,
    dbc: Vec<f32>,
    y: Vec<f32>,
    q: Vec<f32>,
    att: Vec<f32>,
    k_stage: Vec<f32>,
    v_stage: Vec<f32>,
    gate_up: Vec<f32>,
    hidden: Vec<f32>,
    moe: Option<MoeScratch>,
}

impl HybridModel {
    pub fn new(weights: Arc<ModelWeights>, opts: CpuOptions) -> Result<HybridModel> {
        if opts.ctx == 0 || opts.max_batch == 0 || opts.threads == 0 {
            return Err(Error::invalid(format!(
                "ctx, max_batch and threads must be positive (got {}, {}, {})",
                opts.ctx, opts.max_batch, opts.threads
            )));
        }
        let arch = weights.hybrid()?.clone();
        let c = &arch.core;
        if c.max_positions > 0 && opts.ctx > c.max_positions as usize {
            eprintln!(
                "warning: context {} exceeds the model's max_position_embeddings ({}); RoPE positions beyond the training length are extrapolated",
                opts.ctx, c.max_positions
            );
        }
        // Java creates the KV cache only when there is an attention layer (or a rope-using attention shape).
        if arch.attention_layers() > 0 && arch.attention.is_none() {
            return Err(Error::invalid("hybrid model has attention layers but no attention shape"));
        }
        let mut name = format!("cpu hybrid ({}", Level::active().name());
        if opts.int8 {
            name.push_str(", int8 activations");
        }
        if opts.deterministic {
            name.push_str(", deterministic");
        }
        name.push_str(&format!(", {} threads)", opts.threads));
        let pool = Arc::new(ThreadPool::new(opts.threads));
        Ok(HybridModel { weights, opts, pool, arch, name })
    }

    pub fn weights(&self) -> &Arc<ModelWeights> {
        &self.weights
    }

    pub fn options(&self) -> &CpuOptions {
        &self.opts
    }

    fn make_slot(&self) -> HybridSlot {
        let a = &self.arch;
        let c = &a.core;
        let mb = self.opts.max_batch;
        let dim = c.dim;
        let layers = c.layers;
        let kv = a.attention.as_ref().map(|g| {
            KvCache::create(self.opts.kv_dtype, a.attention_layers(), HeadShape::new(g.heads, g.kv_heads, g.head_dim), self.opts.ctx)
        });
        let rope = match &a.rope {
            Some(t) if !matches!(t.scaling, Scaling::Identity) => Some(Rope::new(t, self.opts.ctx)),
            _ => None,
        };
        let m2 = a.mamba2.as_ref();
        let m1 = a.mamba1.as_ref();
        let mut conv_state = Vec::with_capacity(layers);
        let mut ssm_state = Vec::with_capacity(layers);
        for l in 0..layers {
            match a.layers[l].mixer {
                Mixer::Mamba2 => {
                    let m = m2.expect("mamba2 shape");
                    conv_state.push(vec![0.0; m.conv_state_size()]);
                    ssm_state.push(vec![0.0; m.ssm_state_size()]);
                }
                Mixer::Mamba1 => {
                    let m = m1.expect("mamba1 shape");
                    conv_state.push(vec![0.0; m.conv_state_size()]);
                    ssm_state.push(vec![0.0; m.ssm_state_size()]);
                }
                _ => {
                    conv_state.push(Vec::new());
                    ssm_state.push(Vec::new());
                }
            }
        }
        let proj_width = m2.map_or(0, |m| m.proj_dim()).max(m1.map_or(0, |m| 2 * m.d_inner));
        let conv_width = m2.map_or(0, |m| m.conv_dim()).max(m1.map_or(0, |m| m.d_inner));
        let dbc_width = m1.map_or(0, |m| m.dt_rank + 2 * m.state);
        let max_mlp = a.max_mlp_dim();
        let max_mixer = a.max_mixer_width();
        let moe = if a.any_moe() {
            Some(MoeScratch::new(
                mb,
                a.max_top_k().max(1),
                a.max_experts().max(1),
                a.max_moe_dim().max(1),
                dim,
            ))
        } else {
            None
        };
        let (q_dim, kv_dim) = a.attention.as_ref().map_or((0, 0), |g| (g.q_dim(), g.kv_dim()));
        HybridSlot {
            kv,
            rope,
            conv_state,
            ssm_state,
            state_pos: 0,
            mm: CpuMatmul::new(self.pool.clone(), self.opts.int8, self.opts.deterministic),
            x: vec![0.0; mb * dim],
            xb: vec![0.0; mb * dim],
            mix_out: vec![0.0; mb * dim],
            ffn_out: vec![0.0; mb * dim],
            proj: vec![0.0; mb * proj_width.max(1)],
            conv: vec![0.0; mb * conv_width.max(1)],
            dbc: vec![0.0; mb * dbc_width.max(1)],
            y: vec![0.0; mb * max_mixer.max(1)],
            q: vec![0.0; mb * q_dim.max(1)],
            att: vec![0.0; mb * q_dim.max(1)],
            k_stage: vec![0.0; mb * kv_dim.max(1)],
            v_stage: vec![0.0; mb * kv_dim.max(1)],
            gate_up: vec![0.0; mb * 2 * max_mlp.max(1)],
            hidden: vec![0.0; mb * max_mlp.max(1)],
            moe,
        }
    }

    fn run(&self, s: &mut HybridSlot, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>, stride: usize) -> Result<()> {
        let n = tokens.len();
        if n < 1 || n > self.opts.max_batch || pos + n > self.opts.ctx {
            return Err(Error::invalid(format!("bad forward(n={n}, pos={pos})")));
        }
        if pos == 0 {
            for st in &mut s.conv_state {
                st.fill(0.0);
            }
            for st in &mut s.ssm_state {
                st.fill(0.0);
            }
        } else if pos as i64 != s.state_pos {
            return Err(Error::invalid(format!(
                "the hybrid state holds {} tokens, cannot continue at {pos}",
                s.state_pos
            )));
        }
        s.state_pos = -1;
        let c = &self.arch.core;
        let dim = c.dim;
        for (t, &tok) in tokens.iter().enumerate() {
            if tok as usize >= c.vocab_size {
                return Err(Error::invalid(format!("token {tok} is outside the vocabulary of {}", c.vocab_size)));
            }
            let row = &mut s.x[t * dim..(t + 1) * dim];
            self.weights.embed.dequantize_row(tok as usize, row);
        }
        if c.embed_scale != 1.0 {
            let es = c.embed_scale;
            for v in &mut s.x[..n * dim] {
                *v *= es;
            }
        }
        for l in 0..c.layers {
            let spec = &self.arch.layers[l];
            let layer_w = self.weights.hybrid_layer(l);
            if let Some(mixer) = &layer_w.mixer {
                for t in 0..n {
                    let (xin, xout) = (&s.x[t * dim..(t + 1) * dim], &mut s.xb[t * dim..(t + 1) * dim]);
                    vector::rmsnorm_row(xin, xout, &layer_w.norm1, c.norm_eps);
                }
                match mixer {
                    HybridMixer::Attn { gqa, wo } => {
                        let ai = self.arch.kind_index(l);
                        self.attention(s, ai, gqa, wo, n, pos)?
                    }
                    HybridMixer::M2 { in_proj, conv, conv_bias, dt_bias, a, d, norm, out_proj } => {
                        self.mamba2(s, l, in_proj, conv, conv_bias, dt_bias, a, d, norm, out_proj, n)?;
                    }
                    HybridMixer::M1 { in_proj, conv, conv_bias, x_proj, dt_proj, dt_bias, a, d, out_proj, dt_norm, b_norm, c_norm } => {
                        self.mamba1(s, l, in_proj, conv, conv_bias, x_proj, dt_proj, dt_bias, a, d, out_proj, dt_norm, b_norm, c_norm, n)?;
                    }
                }
                add_scaled(&mut s.x[..n * dim], &s.mix_out[..n * dim], spec.residual);
            }
            if let (Some(mlp_spec), Some(mlp_w)) = (&spec.ffn, &layer_w.mlp) {
                let norm = if layer_w.mixer.is_some() { layer_w.norm2.as_ref().ok_or_else(|| Error::invalid(format!("layer {l}: missing post attention norm")))? } else { &layer_w.norm1 };
                for t in 0..n {
                    let (xin, xout) = (&s.x[t * dim..(t + 1) * dim], &mut s.xb[t * dim..(t + 1) * dim]);
                    vector::rmsnorm_row(xin, xout, norm, c.norm_eps);
                }
                s.ffn_out[..n * dim].fill(0.0);
                self.ffn(s, mlp_spec, mlp_w, n)?;
                add_scaled(&mut s.x[..n * dim], &s.ffn_out[..n * dim], spec.residual);
            }
        }
        if let Some(logits) = logits {
            let dim = c.dim;
            let head = &self.weights.lm_head;
            let head_rows = head.rows();
            if stride == 0 {
                let rows = head_rows.min(logits.len());
                let (xin, xout) = (&s.x[(n - 1) * dim..n * dim], &mut s.xb[..dim]);
                vector::rmsnorm_row(xin, xout, &self.weights.final_norm, c.norm_eps);
                s.mm.mul_rows(head, rows, &s.xb[..dim], logits, 1, false);
                self.divide(&mut logits[..rows]);
            } else {
                if logits.len() < n * stride {
                    return Err(Error::invalid(format!(
                        "forward_all needs {} logits for {n} rows of stride {stride}, got {}",
                        n * stride,
                        logits.len()
                    )));
                }
                let rows = head_rows.min(stride);
                for t in 0..n {
                    let (xin, xout) = (&s.x[t * dim..(t + 1) * dim], &mut s.xb[t * dim..(t + 1) * dim]);
                    vector::rmsnorm_row(xin, xout, &self.weights.final_norm, c.norm_eps);
                }
                if head_rows == stride {
                    s.mm.mul_rows(head, rows, &s.xb[..n * dim], &mut logits[..n * stride], n, false);
                } else {
                    let mut tmp = vec![0.0f32; n * head_rows];
                    s.mm.mul_rows(head, rows, &s.xb[..n * dim], &mut tmp, n, false);
                    for t in 0..n {
                        logits[t * stride..t * stride + rows].copy_from_slice(&tmp[t * head_rows..t * head_rows + rows]);
                    }
                }
                for t in 0..n {
                    self.divide(&mut logits[t * stride..t * stride + rows]);
                }
            }
        }
        s.state_pos = (pos + n) as i64;
        Ok(())
    }

    fn divide(&self, logits: &mut [f32]) {
        let d = self.arch.logits_divisor;
        if d != 1.0 {
            for v in logits {
                *v /= d;
            }
        }
    }

    fn attention(&self, s: &mut HybridSlot, ai: usize, gqa: &GqaWeights, wo: &QTensor, n: usize, pos: usize) -> Result<()> {
        let g = self.arch.attention.as_ref().ok_or_else(|| Error::invalid("hybrid attention layer without attention shape"))?;
        let c = &self.arch.core;
        let dim = c.dim;
        let qd = g.q_dim();
        let kvd = g.kv_dim();
        s.mm.mul(&gqa.wq, &s.xb[..n * dim], &mut s.q[..n * qd], n, false);
        s.mm.mul(&gqa.wk, &s.xb[..n * dim], &mut s.k_stage[..n * kvd], n, false);
        let wv = gqa.wv.as_ref().ok_or_else(|| Error::invalid("hybrid attention layer without v_proj"))?;
        s.mm.mul(wv, &s.xb[..n * dim], &mut s.v_stage[..n * kvd], n, false);
        if let Some(rope) = &s.rope {
            let table = self.arch.rope.as_ref().ok_or_else(|| Error::invalid("rope table missing"))?;
            let half = table.rotary_dim / 2;
            let hd = g.head_dim;
            for t in 0..n {
                let co = (pos + t) * half;
                for h in 0..g.heads {
                    let off = t * qd + h * hd;
                    vector::rope(&mut s.q[off..off + hd], half, &rope.cos[co..co + half], &rope.sin[co..co + half]);
                }
                for h in 0..g.kv_heads {
                    let off = t * kvd + h * hd;
                    vector::rope(&mut s.k_stage[off..off + hd], half, &rope.cos[co..co + half], &rope.sin[co..co + half]);
                }
            }
        }
        let kv = s.kv.as_mut().ok_or_else(|| Error::invalid("hybrid attention layer without a KV cache"))?;
        kv.store(ai, pos, &s.k_stage[..n * kvd], &s.v_stage[..n * kvd], n);
        let opts = AttnOpts::new(0, g.scale, 0.0);
        kv.attention(&self.pool, ai, n, pos, &s.q[..n * qd], &mut s.att[..n * qd], &opts);
        s.mm.mul(wo, &s.att[..n * qd], &mut s.mix_out[..n * dim], n, false);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mamba2(
        &self,
        s: &mut HybridSlot,
        layer: usize,
        in_proj: &QTensor,
        conv_w: &[f32],
        conv_bias: &[f32],
        dt_bias: &[f32],
        a: &[f32],
        d: &[f32],
        norm: &[f32],
        out_proj: &QTensor,
        n: usize,
    ) -> Result<()> {
        let m = self.arch.mamba2.as_ref().ok_or_else(|| Error::invalid("mamba2 layer without shape"))?;
        let c = &self.arch.core;
        let dim = c.dim;
        let di = m.d_inner();
        let cd = m.conv_dim();
        let pw = m.proj_dim();
        let k = m.conv_kernel;
        let heads = m.heads;
        let hp = m.head_dim;
        let ns = m.state;
        let groups = m.groups;
        let per_group = heads / groups;
        s.mm.mul(in_proj, &s.xb[..n * dim], &mut s.proj[..n * pw], n, false);
        {
            let proj = &s.proj[..n * pw];
            let conv = &mut s.conv[..n * cd];
            let st = &mut s.conv_state[layer];
            for ch in 0..cd {
                let so = ch * (k - 1);
                let wo = ch * k;
                for t in 0..n {
                    conv[t * cd + ch] = conv_step(&conv_w[wo..wo + k], conv_bias[ch], &mut st[so..so + (k - 1)], k, proj[t * pw + di + ch]);
                }
            }
        }
        {
            let conv = &s.conv[..n * cd];
            let proj = &s.proj[..n * pw];
            let ss = &mut s.ssm_state[layer];
            let y = &mut s.y[..n * di];
            for h in 0..heads {
                let g_off = h / per_group;
                for t in 0..n {
                    let mut dt = softplus(proj[t * pw + di + cd + h] + dt_bias[h]);
                    dt = javamath::min(javamath::max(dt, m.dt_min), m.dt_max);
                    let decay_exp = dt * a[h];
                    let d_a = (decay_exp as f64).exp() as f32;
                    let bo = t * cd + di + g_off * ns;
                    let co = t * cd + di + groups * ns + g_off * ns;
                    for p in 0..hp {
                        let xv = conv[t * cd + h * hp + p];
                        let dtx = dt * xv;
                        let so = (h * hp + p) * ns;
                        let mut acc = 0.0f32;
                        for si in 0..ns {
                            let sv = ss[so + si] * d_a + dtx * conv[bo + si];
                            ss[so + si] = sv;
                            acc += sv * conv[co + si];
                        }
                        y[t * di + h * hp + p] = acc + d[h] * xv;
                    }
                }
            }
        }
        {
            let y = &mut s.y[..n * di];
            let proj = &s.proj[..n * pw];
            let ng = m.norm_groups;
            let gs = di / ng;
            for t in 0..n {
                for gi in 0..ng {
                    let base = t * di + gi * gs;
                    let mut ssq = 0.0f32;
                    for j in 0..gs {
                        let v = y[base + j] * vector::silu(proj[t * pw + gi * gs + j]);
                        y[base + j] = v;
                        ssq += v * v;
                    }
                    let inv = (1.0 / ((ssq / gs as f32 + m.norm_eps) as f64).sqrt()) as f32;
                    for j in 0..gs {
                        y[base + j] = norm[gi * gs + j] * (y[base + j] * inv);
                    }
                }
            }
        }
        s.mm.mul(out_proj, &s.y[..n * di], &mut s.mix_out[..n * dim], n, false);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mamba1(
        &self,
        s: &mut HybridSlot,
        layer: usize,
        in_proj: &QTensor,
        conv_w: &[f32],
        conv_bias: &[f32],
        x_proj: &QTensor,
        dt_proj: &[f32],
        dt_bias: &[f32],
        a: &[f32],
        d: &[f32],
        out_proj: &QTensor,
        dt_norm: &[f32],
        b_norm: &[f32],
        c_norm: &[f32],
        n: usize,
    ) -> Result<()> {
        let m = self.arch.mamba1.as_ref().ok_or_else(|| Error::invalid("mamba1 layer without shape"))?;
        let c = &self.arch.core;
        let dim = c.dim;
        let di = m.d_inner;
        let dc = m.conv_kernel;
        let ds = m.state;
        let rank = m.dt_rank;
        let stride = rank + 2 * ds;
        s.mm.mul(in_proj, &s.xb[..n * dim], &mut s.proj[..n * 2 * di], n, false);
        {
            let proj = &s.proj[..n * 2 * di];
            let conv = &mut s.conv[..n * di];
            let st = &mut s.conv_state[layer];
            for i in 0..di {
                let so = i * (dc - 1);
                let wo = i * dc;
                for t in 0..n {
                    conv[t * di + i] = conv_step(&conv_w[wo..wo + dc], conv_bias[i], &mut st[so..so + (dc - 1)], dc, proj[t * 2 * di + i]);
                }
            }
        }
        s.mm.mul(x_proj, &s.conv[..n * di], &mut s.dbc[..n * stride], n, false);
        {
            let dbc = &mut s.dbc[..n * stride];
            let eps = m.norm_eps;
            for t in 0..n {
                let b = t * stride;
                vector::rmsnorm_row_in_place(&mut dbc[b..b + rank], dt_norm, eps);
                vector::rmsnorm_row_in_place(&mut dbc[b + rank..b + rank + ds], b_norm, eps);
                vector::rmsnorm_row_in_place(&mut dbc[b + rank + ds..b + stride], c_norm, eps);
            }
        }
        {
            let conv = &s.conv[..n * di];
            let dbc = &s.dbc[..n * stride];
            let proj = &s.proj[..n * 2 * di];
            let st = &mut s.ssm_state[layer];
            let y = &mut s.y[..n * di];
            for i in 0..di {
                let so = i * ds;
                let ao = i * ds;
                for t in 0..n {
                    let bo = t * stride + rank;
                    let raw = vector::dot(&dt_proj[i * rank..(i + 1) * rank], &dbc[t * stride..t * stride + rank]) + dt_bias[i];
                    let dt = softplus(raw);
                    let u = conv[t * di + i];
                    let acc = scan_step(dt, u, &a[ao..ao + ds], &mut st[so..so + ds], &dbc[bo..bo + 2 * ds], ds);
                    let z = proj[t * 2 * di + di + i];
                    y[t * di + i] = (acc + d[i] * u) * vector::silu(z);
                }
            }
        }
        s.mm.mul(out_proj, &s.y[..n * di], &mut s.mix_out[..n * dim], n, false);
        Ok(())
    }

    fn ffn(&self, s: &mut HybridSlot, spec: &Mlp, w: &MlpWeights, n: usize) -> Result<()> {
        match (spec, w) {
            (Mlp::Dense(d), MlpWeights::Dense(dw)) => {
                let dim = self.arch.core.dim;
                let hdim = d.hidden;
                let rows = dw.gate_up.rows();
                s.mm.mul(&dw.gate_up, &s.xb[..n * dim], &mut s.gate_up[..n * rows], n, false);
                if d.act == jllm_model::mlp::Activation::Relu2 {
                    for i in 0..n * hdim {
                        let v = javamath::max(s.gate_up[i], 0.0);
                        s.hidden[i] = v * v;
                    }
                } else {
                    silu_mul_scalar(&s.gate_up[..n * rows.max(hdim * 2)], &mut s.hidden[..n * hdim], n, hdim);
                }
                s.mm.mul(&dw.down, &s.hidden[..n * hdim], &mut s.ffn_out[..n * dim], n, true);
                Ok(())
            }
            (Mlp::Moe(m), MlpWeights::Moe(mw)) => self.moe(s, m, mw, n),
            _ => Err(Error::invalid("hybrid layer MLP spec and weights disagree")),
        }
    }

    fn moe(&self, s: &mut HybridSlot, spec: &jllm_model::mlp::Moe, mw: &MoeWeights, n: usize) -> Result<()> {
        let dim = self.arch.core.dim;
        let top_k = spec.top_k;
        let xb = &s.xb[..n * dim];
        let sc = s.moe.as_mut().ok_or_else(|| Error::invalid("hybrid MoE layer without scratch"))?;
        if n > 1 && !self.opts.deterministic {
            for t in 0..n {
                moe::route(&spec.router, spec, mw, sc, xb, t * dim, t * top_k, dim);
            }
            moe::batched(&mut s.mm, sc, mw, &spec.spec, spec.experts, top_k, spec.moe_dim, n, dim, xb, &mut s.ffn_out[..n * dim]);
        } else {
            for t in 0..n {
                moe::route(&spec.router, spec, mw, sc, xb, t * dim, t * top_k, dim);
                moe::token(&mut s.mm, sc, mw, &spec.spec, top_k, spec.moe_dim, t, dim, xb, &mut s.ffn_out[..n * dim]);
            }
        }
        if let (Some(shared_spec), Some(shared_w)) = (spec.shared, mw.shared.as_ref()) {
            let sd = shared_spec.hidden;
            s.mm.mul(&shared_w.gate_up, xb, &mut s.gate_up[..n * 2 * sd], n, false);
            silu_mul_scalar(&s.gate_up[..n * 2 * sd], &mut s.hidden[..n * sd], n, sd);
            s.mm.mul(&shared_w.down, &s.hidden[..n * sd], &mut s.ffn_out[..n * dim], n, true);
        }
        Ok(())
    }
}

fn add_scaled(x: &mut [f32], src: &[f32], r: f32) {
    if r == 1.0 {
        for i in 0..x.len() {
            x[i] += src[i];
        }
    } else {
        for i in 0..x.len() {
            x[i] += r * src[i];
        }
    }
}

impl Model for HybridModel {
    fn name(&self) -> &str {
        &self.name
    }
    fn context_length(&self) -> usize {
        self.opts.ctx
    }
    fn max_batch(&self) -> usize {
        self.opts.max_batch
    }
    fn new_slot(&self) -> Result<Box<dyn SlotState>> {
        Ok(Box::new(self.make_slot()))
    }
    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        let s = slot
            .as_any_mut()
            .downcast_mut::<HybridSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a hybrid CPU slot"))?;
        self.run(s, tokens, pos, logits, 0)
    }
    fn forward_all(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits_out: &mut [f32], stride: usize) -> Result<()> {
        if stride == 0 {
            return Err(Error::invalid("forward_all needs a stride of at least one value"));
        }
        let s = slot
            .as_any_mut()
            .downcast_mut::<HybridSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a hybrid CPU slot"))?;
        self.run(s, tokens, pos, Some(logits_out), stride)
    }
    fn supports_prefix_reuse(&self) -> bool {
        false
    }
}

impl SlotState for HybridSlot {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}
