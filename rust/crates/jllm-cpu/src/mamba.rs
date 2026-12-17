//! Port of `cpu/MambaCpuBackend.java`: Mamba v1 (`MambaForCausalLM`) on the CPU: RMSNorm, `in_proj`, depthwise
//! causal conv + SiLU, `x_proj`, the selective scan, `out_proj`; no attention and no KV cache, a fixed-size recurrent
//! state per layer in [`MambaSlot`] (the Java backend's per-conversation fields).
#![forbid(unsafe_code)]

use std::sync::Arc;

use jllm_base::{Error, Result};
use jllm_model::backend::{Model, SlotState};
use jllm_model::mamba::MambaArch;
use jllm_model::model_weights::ModelWeights;

use crate::cpu_backend::CpuOptions;
use crate::level::Level;
use crate::matmul::CpuMatmul;
use crate::pool::ThreadPool;
use crate::vector;

/// Port of `MambaCpuBackend.softplus`: `log(1 + exp(x))`, linear above 20 like torch.
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (x as f64).exp().ln_1p() as f32
    }
}

/// Port of `MambaCpuBackend.convStep`: one token of one channel of the depthwise causal conv. `weight` has the
/// `dc` taps, `state` the previous `dc - 1` inputs (oldest first). Returns `silu(sum)` and shifts `u` into the state.
pub fn conv_step(weight: &[f32], bias: f32, state: &mut [f32], dc: usize, u: f32) -> f32 {
    let mut sum = bias;
    for k in 0..dc - 1 {
        sum += weight[k] * state[k];
    }
    sum += weight[dc - 1] * u;
    for k in 0..dc.saturating_sub(2) {
        state[k] = state[k + 1];
    }
    if dc > 1 {
        state[dc - 2] = u;
    }
    vector::silu(sum)
}

/// Port of `MambaCpuBackend.scanStep`: one token of one channel of the selective scan over `ds` states,
/// `s[k] = exp(dt * a[k]) * s[k] + dt * B[k] * u`, returning `sum_k s[k] * C[k]`. `bc` holds `B` then `C`.
pub fn scan_step(dt: f32, u: f32, a: &[f32], s: &mut [f32], bc: &[f32], ds: usize) -> f32 {
    let du = dt * u;
    let mut acc = 0.0f32;
    for k in 0..ds {
        let sk = ((dt * a[k]) as f64).exp() as f32 * s[k] + du * bc[k];
        s[k] = sk;
        acc += sk * bc[ds + k];
    }
    acc
}

/// A Mamba model shared by its slots. The thread pool and weights stay shared; every conversation's recurrent state
/// and activation scratch live in its [`MambaSlot`].
pub struct MambaModel {
    weights: Arc<ModelWeights>,
    opts: CpuOptions,
    pool: Arc<ThreadPool>,
    arch: MambaArch,
    name: String,
}

impl MambaModel {
    pub fn new(weights: Arc<ModelWeights>, opts: CpuOptions) -> Result<MambaModel> {
        if opts.ctx == 0 || opts.max_batch == 0 || opts.threads == 0 {
            return Err(Error::invalid(format!(
                "ctx, max_batch and threads must be positive (got {}, {}, {})",
                opts.ctx, opts.max_batch, opts.threads
            )));
        }
        let arch = weights.mamba_arch()?.clone();
        let mut name = format!("cpu mamba ({}", Level::active().name());
        if opts.int8 {
            name.push_str(", int8 activations");
        }
        if opts.deterministic {
            name.push_str(", deterministic");
        }
        name.push_str(&format!(", {} threads)", opts.threads));
        let pool = Arc::new(ThreadPool::new(opts.threads));
        Ok(MambaModel { weights, opts, pool, arch, name })
    }

    pub fn weights(&self) -> &Arc<ModelWeights> {
        &self.weights
    }

    pub fn options(&self) -> &CpuOptions {
        &self.opts
    }

    fn run(&self, s: &mut MambaSlot, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        let n = tokens.len();
        if n < 1 || n > self.opts.max_batch || pos + n > self.opts.ctx {
            return Err(Error::invalid(format!("bad forward(n={n}, pos={pos})")));
        }
        let c = &self.arch.core;
        let dim = c.dim;
        if pos == 0 {
            for st in &mut s.conv_state {
                st.fill(0.0);
            }
            for st in &mut s.ssm_state {
                st.fill(0.0);
            }
        } else if pos as i64 != s.state_pos {
            return Err(Error::invalid(format!(
                "Mamba state holds {} tokens, cannot continue at {pos}",
                s.state_pos
            )));
        }
        s.state_pos = -1;
        let di = self.arch.d_inner;
        let ds = self.arch.d_state;
        let dc = self.arch.d_conv;
        let rank = self.arch.dt_rank;
        let stride = rank + 2 * ds;

        for (t, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.weights.embed.rows() {
                return Err(Error::invalid(format!(
                    "token {tok} is outside the vocabulary of {}",
                    self.weights.embed.rows()
                )));
            }
            s.x[t * dim..(t + 1) * dim].fill(0.0);
            self.weights.embed.dequantize_row(tok as usize, &mut s.x[t * dim..(t + 1) * dim]);
        }
        for l in 0..c.layers {
            let layer_w = self.weights.mamba_layer(l);
            for t in 0..n {
                let (xin, xout) = (&s.x[t * dim..(t + 1) * dim], &mut s.xb[t * dim..(t + 1) * dim]);
                vector::rmsnorm_row(xin, xout, &layer_w.norm, c.norm_eps);
            }
            s.mm.mul(&layer_w.in_proj, &s.xb[..n * dim], &mut s.xz[..n * 2 * di], n, false);
            {
                // conv: one channel at a time over the chunk
                let xz = &s.xz[..n * 2 * di];
                let xc = &mut s.xc[..n * di];
                let state = &mut s.conv_state[l];
                let conv = &layer_w.conv;
                let bias = &layer_w.conv_bias;
                for i in 0..di {
                    let so = i * (dc - 1);
                    let wo = i * dc;
                    for t in 0..n {
                        xc[t * di + i] = conv_step(&conv[wo..wo + dc], bias[i], &mut state[so..so + (dc - 1)], dc, xz[t * 2 * di + i]);
                    }
                }
            }
            s.mm.mul(&layer_w.x_proj, &s.xc[..n * di], &mut s.dbc[..n * stride], n, false);
            {
                let xc = &s.xc[..n * di];
                let dbc = &s.dbc[..n * stride];
                let xz = &s.xz[..n * 2 * di];
                let y = &mut s.y[..n * di];
                let state = &mut s.ssm_state[l];
                for i in 0..di {
                    let so = i * ds;
                    let ao = i * ds;
                    for t in 0..n {
                        let bo = t * stride + rank;
                        let raw = vector::dot(&layer_w.dt_proj[i * rank..(i + 1) * rank], &dbc[t * stride..t * stride + rank]) + layer_w.dt_bias[i];
                        let dt = softplus(raw);
                        let u = xc[t * di + i];
                        let acc = scan_step(dt, u, &layer_w.a[ao..ao + ds], &mut state[so..so + ds], &dbc[bo..bo + 2 * ds], ds);
                        let z = xz[t * 2 * di + di + i];
                        y[t * di + i] = (acc + layer_w.d[i] * u) * vector::silu(z);
                    }
                }
            }
            s.mm.mul(&layer_w.out_proj, &s.y[..n * di], &mut s.x[..n * dim], n, true);
        }
        if let Some(logits) = logits {
            let (xin, xout) = (&s.x[(n - 1) * dim..n * dim], &mut s.xb[..dim]);
            vector::rmsnorm_row(xin, xout, &self.weights.final_norm, c.norm_eps);
            let rows = self.weights.lm_head.rows().min(logits.len());
            s.mm.mul_rows(&self.weights.lm_head, rows, &s.xb[..dim], logits, 1, false);
        }
        s.state_pos = (pos + n) as i64;
        Ok(())
    }
}

/// One conversation's mutable Mamba state (Java `MambaCpuBackend`'s per-instance fields).
pub struct MambaSlot {
    conv_state: Vec<Vec<f32>>,
    ssm_state: Vec<Vec<f32>>,
    state_pos: i64,
    mm: CpuMatmul,
    x: Vec<f32>,
    xb: Vec<f32>,
    xz: Vec<f32>,
    xc: Vec<f32>,
    dbc: Vec<f32>,
    y: Vec<f32>,
}

impl MambaSlot {
    fn new(model: &MambaModel) -> MambaSlot {
        let c = &model.arch.core;
        let mb = model.opts.max_batch;
        let di = model.arch.d_inner;
        let dc = model.arch.d_conv;
        let ds = model.arch.d_state;
        let rank = model.arch.dt_rank;
        let conv_state = (0..c.layers).map(|_| vec![0.0; di * (dc - 1)]).collect();
        let ssm_state = (0..c.layers).map(|_| vec![0.0; di * ds]).collect();
        MambaSlot {
            conv_state,
            ssm_state,
            state_pos: 0,
            mm: CpuMatmul::new(model.pool.clone(), model.opts.int8, model.opts.deterministic),
            x: vec![0.0; mb * c.dim],
            xb: vec![0.0; mb * c.dim],
            xz: vec![0.0; mb * 2 * di],
            xc: vec![0.0; mb * di],
            dbc: vec![0.0; mb * (rank + 2 * ds)],
            y: vec![0.0; mb * di],
        }
    }
}

impl Model for MambaModel {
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
        Ok(Box::new(MambaSlot::new(self)))
    }
    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        let s = slot
            .as_any_mut()
            .downcast_mut::<MambaSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Mamba CPU slot"))?;
        self.run(s, tokens, pos, logits)
    }
    fn supports_prefix_reuse(&self) -> bool {
        false
    }
}

impl SlotState for MambaSlot {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

