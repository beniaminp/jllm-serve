//! Port of `cpu/Qwen3NextCpuBackend.java`: Qwen3-Next / Qwen3.5 hybrids (Gated DeltaNet + gated full attention +
//! dense or gated-shared-expert MoE, plus the optional multi-token-prediction head). See `rust/docs/35-hybrid-cpu.md`.
//!
//! The recurrent state and the saved-state bytes match the Java backend: per DeltaNet layer the conv state
//! `[convDim, convKernel - 1]` then the recurrent state `[valueHeads, valueDim, keyDim]` as little-endian f32, after
//! the KV rows of the full-attention layers (`KvCache::write`).
#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use jllm_base::{Error, Result};
use jllm_formats::QTensor;
use jllm_kv::KvDtype;
use jllm_model::backend::{Model, SlotState};
use jllm_model::model_weights::ModelWeights;
use jllm_model::qwen3next::Qwen3NextArch;
use jllm_model::rope::Rope;
use jllm_model::weights::{DeltaNetWeights, Qwen3NextLayer, Qwen3NextMixer, Qwen3NextMtp};

use crate::cpu_backend::CpuOptions;
use crate::kv::{AttnOpts, HeadShape, KvCache};
use crate::level::Level;
use crate::mamba::{conv_step, softplus};
use crate::matmul::CpuMatmul;
use crate::moe::{self, MoeScratch};
use crate::pool::ThreadPool;
use crate::vector;

/// `eps` of the q / k L2 normalization (`Qwen3NextCpuBackend.L2_EPS`).
pub const L2_EPS: f32 = 1e-6;

/// Java `Qwen3NextCpuBackend.sigmoid`: `1 / (1 + exp(-v))`.
pub fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + ((-v) as f64).exp() as f32)
}

/// Java `Qwen3NextCpuBackend.l2norm`: `v *= 1 / sqrt(sum(v^2) + eps) * scale` with the eps inside the root.
pub fn l2norm(v: &mut [f32], scale: f32) {
    let ss = vector::sum_squares(v);
    let inv = (1.0 / ((ss + L2_EPS) as f64).sqrt()) as f32;
    for x in v.iter_mut() {
        *x = *x * inv * scale;
    }
}

/// Java `Qwen3NextCpuBackend.recurrentStep`: one token of one state column `s` (`keyDim` floats):
/// `s *= gamma; d = (v - s.k) * beta; s += d * k; return s.q`.
pub fn recurrent_step(s: &mut [f32], k: &[f32], q: &[f32], v: f32, gamma: f32, beta: f32) -> f32 {
    vector::scale(s, gamma);
    let kv_mem = vector::dot(s, k);
    let delta = (v - kv_mem) * beta;
    vector::axpy(delta, k, s);
    vector::dot(s, q)
}

fn silu_mul_scalar(gate_up: &[f32], hidden: &mut [f32], n: usize, hdim: usize) {
    for t in 0..n {
        for j in 0..hdim {
            let gi = t * 2 * hdim + j;
            hidden[t * hdim + j] = vector::silu(gate_up[gi]) * gate_up[gi + hdim];
        }
    }
}

/// Port of `MtpFeeder.java` (inside the Qwen3-Next backend): which head rows have been computed, their pending hidden
/// state, and the checkpoint used by a verification pass.
struct MtpFeeder {
    enabled: bool,
    valid: bool,
    pending: Vec<f32>,
    pending_pos: i64,
    done_token: i64,
    rows_h: Vec<f32>,
    rows_t: Vec<u32>,
    saved_pending: Vec<f32>,
    saved_pending_pos: i64,
    saved_done_token: i64,
    saved_valid: bool,
}

impl MtpFeeder {
    fn new(dim: usize) -> MtpFeeder {
        MtpFeeder {
            enabled: false,
            valid: false,
            pending: vec![0.0; dim],
            pending_pos: -1,
            done_token: -1,
            rows_h: Vec::new(),
            rows_t: Vec::new(),
            saved_pending: vec![0.0; dim],
            saved_pending_pos: -1,
            saved_done_token: -1,
            saved_valid: false,
        }
    }
    fn enable(&mut self, on: bool) {
        self.enabled = on;
        if !on {
            self.valid = false;
        }
    }
    fn enabled(&self) -> bool {
        self.enabled
    }
    fn ready(&self, state_pos: i64) -> bool {
        self.enabled && self.valid && self.pending_pos >= 0 && self.pending_pos == state_pos - 1
    }
    fn invalidate(&mut self) {
        self.valid = false;
    }
    fn snapshot(&mut self) {
        self.saved_pending.copy_from_slice(&self.pending);
        self.saved_pending_pos = self.pending_pos;
        self.saved_done_token = self.done_token;
        self.saved_valid = self.valid;
    }
    fn restore(&mut self) {
        self.pending.copy_from_slice(&self.saved_pending);
        self.pending_pos = self.saved_pending_pos;
        self.done_token = self.saved_done_token;
        self.valid = self.saved_valid;
    }
}

/// The shared, immutable half of the Qwen3-Next CPU backend.
pub struct Qwen3NextModel {
    weights: Arc<ModelWeights>,
    opts: CpuOptions,
    pool: Arc<ThreadPool>,
    arch: Qwen3NextArch,
    name: String,
    state_format: String,
    chunked: AtomicBool,
    chunk: AtomicUsize,
}

struct ChunkBuf {
    chunk: usize,
    cum: Vec<f32>,
    ws: Vec<f32>,
    qs: Vec<f32>,
    kk: Vec<f32>,
    qk: Vec<f32>,
    delta: Vec<f32>,
}

impl ChunkBuf {
    fn new(chunk: usize, dv: usize) -> ChunkBuf {
        ChunkBuf {
            chunk,
            cum: vec![0.0; chunk],
            ws: vec![0.0; chunk * dv],
            qs: vec![0.0; chunk * dv],
            kk: vec![0.0; chunk * chunk],
            qk: vec![0.0; chunk * chunk],
            delta: vec![0.0; chunk * dv],
        }
    }
}

/// One conversation's mutable Qwen3-Next state (Java backend fields).
pub struct Qwen3NextSlot {
    kv: Option<KvCache>,
    conv_state: Vec<Vec<f32>>,
    state: Vec<Vec<f32>>,
    state_pos: i64,
    ck_conv: Option<Vec<Vec<f32>>>,
    ck_state: Option<Vec<Vec<f32>>>,
    ck_pos: i64,
    armed: bool,
    armed_tokens: Vec<u32>,
    armed_pos: usize,
    rope: Rope,
    rope_custom_from: Option<usize>,
    mm: CpuMatmul,
    x: Vec<f32>,
    xb: Vec<f32>,
    proj: Vec<f32>,
    proj_z: Vec<f32>,
    proj_ba: Vec<f32>,
    qkv: Vec<f32>,
    o: Vec<f32>,
    decay: Vec<f32>,
    beta: Vec<f32>,
    q: Vec<f32>,
    gate: Vec<f32>,
    k_stage: Vec<f32>,
    v_stage: Vec<f32>,
    att: Vec<f32>,
    gate_up: Vec<f32>,
    hidden: Vec<f32>,
    shared: Vec<f32>,
    moe: Option<MoeScratch>,
    mtp_in: Vec<f32>,
    hid: Vec<f32>,
    feeder: Option<MtpFeeder>,
    chunk_buf: Option<ChunkBuf>,
}

impl Qwen3NextModel {
    pub fn new(weights: Arc<ModelWeights>, opts: CpuOptions) -> Result<Qwen3NextModel> {
        if opts.ctx == 0 || opts.max_batch == 0 || opts.threads == 0 {
            return Err(Error::invalid(format!(
                "ctx, max_batch and threads must be positive (got {}, {}, {})",
                opts.ctx, opts.max_batch, opts.threads
            )));
        }
        let arch = weights.qwen3_next()?.clone();
        let c = &arch.core;
        if c.max_positions > 0 && opts.ctx > c.max_positions as usize {
            eprintln!(
                "warning: context {} exceeds the model's max_position_embeddings ({}); RoPE positions beyond the training length are extrapolated",
                opts.ctx, c.max_positions
            );
        }
        let kv_layers = arch.full_layers() + usize::from(weights.mtp.is_some());
        let kv_format = if arch.full_layers() > 0 || weights.mtp.is_some() {
            let g = &arch.attention;
            let mut dt = opts.kv_dtype;
            if dt == KvDtype::Q4 && !jllm_kv::q4::supports(g.head_dim) {
                eprintln!(
                    "note: backend.kv-dtype=q4 needs a head size that is a multiple of {} (this model: {}), using q8",
                    jllm_kv::q4::GROUP,
                    g.head_dim
                );
                dt = KvDtype::Q8;
            }
            let mut f = dt.to_string();
            if dt == KvDtype::Q4 {
                let recent = (jllm_kv::dtype::q4_recent().max(0) as usize).min(opts.ctx);
                if recent > 0 {
                    f.push_str(&format!(" recent={recent}"));
                }
            }
            format!("{f} layers={kv_layers} kvDim={} headDim={}", g.kv_dim(), g.head_dim)
        } else {
            "none".to_string()
        };
        let d = &arch.delta_net;
        let state_format = format!(
            "qwen3next kv[{kv_format}] gdn layers={} conv={}x{} state={}x{}x{} f32",
            arch.linear_layers(),
            d.conv_dim(),
            d.conv_kernel - 1,
            d.value_heads,
            d.value_dim,
            d.key_dim
        );
        let mut name = format!("cpu qwen3-next ({}", Level::active().name());
        if opts.int8 {
            name.push_str(", int8 activations");
        }
        if opts.deterministic {
            name.push_str(", deterministic");
        }
        name.push_str(&format!(", {} threads)", opts.threads));
        let chunked = std::env::var("JLLM_GDN_CHUNKED").map(|v| v != "false").unwrap_or(true);
        let chunk_setting = std::env::var("JLLM_GDN_CHUNK").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(64).max(1);
        let chunk = chunk_setting.clamp(1, opts.max_batch);
        let pool = Arc::new(ThreadPool::new(opts.threads));
        Ok(Qwen3NextModel {
            weights,
            opts,
            pool,
            arch,
            name,
            state_format,
            chunked: AtomicBool::new(chunked),
            chunk: AtomicUsize::new(chunk),
        })
    }

    pub fn weights(&self) -> &Arc<ModelWeights> {
        &self.weights
    }

    pub fn options(&self) -> &CpuOptions {
        &self.opts
    }

    /// `setRecurrence`: use the chunked delta rule (chunks of `chunk` tokens clamped to the batch) or the token loop.
    pub fn set_recurrence(&self, chunked: bool, chunk: usize) {
        let len = chunk.clamp(1, self.opts.max_batch);
        self.chunked.store(chunked, Ordering::Relaxed);
        self.chunk.store(len, Ordering::Relaxed);
    }

    fn mtp(&self) -> Option<&Qwen3NextMtp> {
        self.weights.mtp.as_ref()
    }

    fn make_slot(&self) -> Qwen3NextSlot {
        let a = &self.arch;
        let c = &a.core;
        let mb = self.opts.max_batch;
        let dim = c.dim;
        let g = &a.attention;
        let mtp_on = self.mtp().is_some();
        let kv = if a.full_layers() > 0 || mtp_on {
            let dt = if self.opts.kv_dtype == KvDtype::Q4 && !jllm_kv::q4::supports(g.head_dim) {
                KvDtype::Q8 // the constructor already printed the fallback note
            } else {
                self.opts.kv_dtype
            };
            Some(KvCache::create(dt, a.full_layers() + usize::from(mtp_on), HeadShape::new(g.heads, g.kv_heads, g.head_dim), self.opts.ctx))
        } else {
            None
        };
        let dn = &a.delta_net;
        let conv_state = (0..a.linear_layers()).map(|_| vec![0.0; dn.conv_state_size()]).collect();
        let state = (0..a.linear_layers()).map(|_| vec![0.0; dn.state_size()]).collect();
        let split = (0..c.layers).any(|l| matches!(&self.weights.qwen3_next_layer(l).mixer, Qwen3NextMixer::DeltaNet(d) if d.split()));
        let max_mlp = a.max_mlp_dim();
        let dim_h = dim;
        let moe = if a.any_moe() {
            Some(MoeScratch::new(mb, a.max_top_k().max(1), a.max_experts().max(1), a.max_moe_dim().max(1), dim))
        } else {
            None
        };
        let chunk = self.chunk.load(Ordering::Relaxed).clamp(1, mb);
        Qwen3NextSlot {
            kv,
            conv_state,
            state,
            state_pos: 0,
            ck_conv: None,
            ck_state: None,
            ck_pos: 0,
            armed: false,
            armed_tokens: Vec::new(),
            armed_pos: 0,
            rope: Rope::new(&a.rope, self.opts.ctx),
            rope_custom_from: None,
            mm: CpuMatmul::new(self.pool.clone(), self.opts.int8, self.opts.deterministic),
            x: vec![0.0; mb * dim_h],
            xb: vec![0.0; mb * dim_h],
            proj: vec![0.0; mb * dn.proj_dim()],
            proj_z: if split { vec![0.0; mb * dn.value_width()] } else { Vec::new() },
            proj_ba: if split { vec![0.0; mb * 2 * dn.value_heads] } else { Vec::new() },
            qkv: vec![0.0; mb * dn.conv_dim()],
            o: vec![0.0; mb * dn.value_width()],
            decay: vec![0.0; mb * dn.value_heads],
            beta: vec![0.0; mb * dn.value_heads],
            q: vec![0.0; mb * g.q_dim()],
            gate: vec![0.0; mb * g.q_dim()],
            k_stage: vec![0.0; mb * g.kv_dim()],
            v_stage: vec![0.0; mb * g.kv_dim()],
            att: vec![0.0; mb * g.q_dim()],
            gate_up: vec![0.0; mb * 2 * max_mlp.max(1)],
            hidden: vec![0.0; mb * max_mlp.max(1)],
            shared: if a.any_moe() { vec![0.0; mb * dim] } else { Vec::new() },
            moe,
            mtp_in: if mtp_on { vec![0.0; mb * 2 * dim] } else { Vec::new() },
            hid: if mtp_on { vec![0.0; mb * dim] } else { Vec::new() },
            feeder: if mtp_on { Some(MtpFeeder::new(dim)) } else { None },
            chunk_buf: Some(ChunkBuf::new(chunk, dn.value_dim)),
        }
    }

    fn exec_mlp(&self, s: &mut Qwen3NextSlot, layer_w: &Qwen3NextLayer, spec: &jllm_model::mlp::Mlp, n: usize) -> Result<()> {
        let dim = self.arch.core.dim;
        match (&layer_w.mlp, spec) {
            (jllm_model::weights::MlpWeights::Dense(dw), jllm_model::mlp::Mlp::Dense(d)) => {
                let hdim = d.hidden;
                let rows = dw.gate_up.rows();
                s.mm.mul(&dw.gate_up, &s.xb[..n * dim], &mut s.gate_up[..n * rows], n, false);
                if d.act == jllm_model::mlp::Activation::Relu2 {
                    for i in 0..n * hdim {
                        let v = jllm_formats::javamath::max(s.gate_up[i], 0.0);
                        s.hidden[i] = v * v;
                    }
                } else {
                    silu_mul_scalar(&s.gate_up[..n * 2 * hdim], &mut s.hidden[..n * hdim], n, hdim);
                }
                s.mm.mul(&dw.down, &s.hidden[..n * hdim], &mut s.x[..n * dim], n, true);
                Ok(())
            }
            (jllm_model::weights::MlpWeights::Moe(mw), jllm_model::mlp::Mlp::Moe(m)) => {
                let xb = &s.xb[..];
                let top_k = m.top_k;
                let sc = s.moe.as_mut().ok_or_else(|| Error::invalid("Qwen3-Next MoE layer without scratch"))?;
                let mm = &mut s.mm;
                if n > 1 && !self.opts.deterministic {
                    for t in 0..n {
                        moe::route(&m.router, m, mw, sc, xb, t * dim, t * top_k, dim);
                    }
                    moe::batched(mm, sc, mw, &m.spec, m.experts, top_k, m.moe_dim, n, dim, xb, &mut s.x[..n * dim]);
                } else {
                    for t in 0..n {
                        moe::route(&m.router, m, mw, sc, xb, t * dim, t * top_k, dim);
                        moe::token(mm, sc, mw, &m.spec, top_k, m.moe_dim, t, dim, xb, &mut s.x[..n * dim]);
                    }
                }
                let shared_spec = m.shared.ok_or_else(|| Error::invalid("Qwen3-Next MoE layer without shared expert spec"))?;
                let shared_w = mw.shared.as_ref().ok_or_else(|| Error::invalid("Qwen3-Next MoE layer without shared expert weights"))?;
                let sh = shared_spec.hidden;
                s.mm.mul(&shared_w.gate_up, xb, &mut s.gate_up[..n * 2 * sh], n, false);
                silu_mul_scalar(&s.gate_up[..n * 2 * sh], &mut s.hidden[..n * sh], n, sh);
                s.mm.mul(&shared_w.down, &s.hidden[..n * sh], &mut s.shared[..n * dim], n, false);
                let gate = layer_w.shared_gate.as_deref().ok_or_else(|| Error::invalid("Qwen3-Next MoE layer without shared_gate"))?;
                for t in 0..n {
                    let g = sigmoid(vector::dot(gate, &xb[t * dim..(t + 1) * dim]));
                    vector::axpy(g, &s.shared[t * dim..(t + 1) * dim], &mut s.x[t * dim..(t + 1) * dim]);
                }
                Ok(())
            }
            _ => Err(Error::invalid("Qwen3-Next layer MLP spec and weights disagree")),
        }
    }

    fn delta_net(&self, s: &mut Qwen3NextSlot, li: usize, d: &DeltaNetWeights, n: usize) -> Result<()> {
        let dn = &self.arch.delta_net;
        let c = &self.arch.core;
        let dim = c.dim;
        let pd = dn.proj_dim();
        let cd = dn.conv_dim();
        let kc = dn.conv_kernel;
        let nv = dn.value_heads;
        let nk = dn.key_heads;
        let dk = dn.key_dim;
        let dv = dn.value_dim;
        let kw = dn.key_width();
        let vw = dn.value_width();
        s.mm.mul(&d.in_proj, &s.xb[..n * dim], &mut s.proj[..n * (if d.split() { cd } else { pd })], n, false);
        let sp = d.split();
        let ps = if sp { cd } else { pd };
        let zs = if sp { vw } else { pd };
        let zo0 = if sp { 0 } else { cd };
        let bas = if sp { 2 * nv } else { pd };
        let bao = if sp { 0 } else { cd + vw };
        if sp {
            let z = d.z.as_ref().ok_or_else(|| Error::invalid("split DeltaNet without z"))?;
            let ba = d.ba.as_ref().ok_or_else(|| Error::invalid("split DeltaNet without ba"))?;
            s.mm.mul(z, &s.xb[..n * dim], &mut s.proj_z[..n * vw], n, false);
            s.mm.mul(ba, &s.xb[..n * dim], &mut s.proj_ba[..n * 2 * nv], n, false);
        }
        {
            let proj = &s.proj[..n * ps];
            let qkv = &mut s.qkv[..n * cd];
            let cs = &mut s.conv_state[li];
            let cw = &d.conv;
            for ch in 0..cd {
                let so = ch * (kc - 1);
                let wo = ch * kc;
                for t in 0..n {
                    qkv[t * cd + ch] = conv_step(&cw[wo..wo + kc], 0.0, &mut cs[so..so + (kc - 1)], kc, proj[t * ps + ch]);
                }
            }
        }
        // q / k L2 normalization, beta and decay
        {
            let qkv = &mut s.qkv[..n * cd];
            let ba_arr: &[f32] = if sp { &s.proj_ba[..n * 2 * nv] } else { &s.proj[..n * pd] };
            let qscale = (1.0 / (dk as f64).sqrt()) as f32;
            for t in 0..n {
                let r = t * cd;
                for h in 0..nk {
                    l2norm(&mut qkv[r + h * dk..r + (h + 1) * dk], qscale);
                    l2norm(&mut qkv[r + kw + h * dk..r + kw + (h + 1) * dk], 1.0);
                }
                for h in 0..nv {
                    let b = ba_arr[t * bas + bao + h];
                    let a = ba_arr[t * bas + bao + nv + h];
                    s.beta[t * nv + h] = sigmoid(b);
                    s.decay[t * nv + h] = d.a[h] * softplus(a + d.dt_bias[h]);
                }
            }
        }
        let chunked = self.chunked.load(Ordering::Relaxed);
        let chunk = self.chunk.load(Ordering::Relaxed).clamp(1, self.opts.max_batch);
        if n > 1 && chunked && !self.opts.deterministic {
            if s.chunk_buf.as_ref().is_none_or(|b| b.chunk != chunk || b.ws.len() != chunk * dv) {
                s.chunk_buf = Some(ChunkBuf::new(chunk, dv));
            }
            // Java parallelizes over value heads; each head's columns are independent and have their own scratch.
            for h in 0..nv {
                let mut buf = s.chunk_buf.take().expect("chunk buffer");
                let mut t0 = 0;
                while t0 < n {
                    self.chunked_step(s, li, h, t0, buf.chunk.min(n - t0), &mut buf)?;
                    t0 += buf.chunk;
                }
                s.chunk_buf = Some(buf);
            }
        } else {
            self.recurrent(s, li, n);
        }
        // gated RMSNorm per (token, value head)
        {
            let o = &mut s.o[..];
            let z_arr: &[f32] = if sp { &s.proj_z[..n * vw] } else { &s.proj[..n * pd] };
            let z_off = zo0;
            for t in 0..n {
                for h in 0..nv {
                    let oo = t * vw + h * dv;
                    let zo = t * zs + z_off + h * dv;
                    vector::rmsnorm_row_in_place(&mut o[oo..oo + dv], &d.norm, c.norm_eps);
                    for j in 0..dv {
                        o[oo + j] *= vector::silu(z_arr[zo + j]);
                    }
                }
            }
        }
        s.mm.mul(&d.out_proj, &s.o[..n * vw], &mut s.x[..n * dim], n, true);
        Ok(())
    }

    fn recurrent(&self, s: &mut Qwen3NextSlot, li: usize, n: usize) {
        let dn = &self.arch.delta_net;
        let nv = dn.value_heads;
        let dk = dn.key_dim;
        let dv = dn.value_dim;
        let cd = dn.conv_dim();
        let kw = dn.key_width();
        let vw = dn.value_width();
        let state = &mut s.state[li];
        let qkv = &s.qkv[..];
        let decay = &s.decay[..n * nv];
        let beta = &s.beta[..n * nv];
        let o = &mut s.o[..];
        for h in 0..nv {
            let kh = dn.key_head_of(h);
            for j in 0..dv {
                let col = h * dv + j;
                let soff = col * dk;
                for t in 0..n {
                    let gamma = (decay[t * nv + h] as f64).exp() as f32;
                    let out = recurrent_step(
                        &mut state[soff..soff + dk],
                        &qkv[t * cd + kw + kh * dk..t * cd + kw + (kh + 1) * dk],
                        &qkv[t * cd + kh * dk..t * cd + (kh + 1) * dk],
                        qkv[t * cd + 2 * kw + h * dv + j],
                        gamma,
                        beta[t * nv + h],
                    );
                    o[t * vw + h * dv + j] = out;
                }
            }
        }
    }

    fn chunked_step(&self, s: &mut Qwen3NextSlot, li: usize, h: usize, t0: usize, len: usize, b: &mut ChunkBuf) -> Result<()> {
        let dn = &self.arch.delta_net;
        let nv = dn.value_heads;
        let dk = dn.key_dim;
        let dv = dn.value_dim;
        let cd = dn.conv_dim();
        let kw = dn.key_width();
        let vw = dn.value_width();
        let kh = dn.key_head_of(h);
        let s_base = h * dv * dk;
        let qkv = &s.qkv[..];
        let decay = &s.decay[..];
        let beta = &s.beta[..];
        let state = &mut s.state[li];
        let o = &mut s.o[..];
        let mut acc = 0.0f32;
        for u in 0..len {
            acc += decay[(t0 + u) * nv + h];
            b.cum[u] = acc;
        }
        for u in 0..len {
            let ko = (t0 + u) * cd + kw + kh * dk;
            let qo = (t0 + u) * cd + kh * dk;
            for j in 0..dv {
                let so = s_base + j * dk;
                b.ws[u * dv + j] = vector::dot(&state[so..so + dk], &qkv[ko..ko + dk]);
                b.qs[u * dv + j] = vector::dot(&state[so..so + dk], &qkv[qo..qo + dk]);
            }
            for v in 0..=u {
                let kv = (t0 + v) * cd + kw + kh * dk;
                b.qk[u * len + v] = vector::dot(&qkv[qo..qo + dk], &qkv[kv..kv + dk]);
                if v < u {
                    b.kk[u * len + v] = vector::dot(&qkv[ko..ko + dk], &qkv[kv..kv + dk]);
                }
            }
        }
        for u in 0..len {
            let t = t0 + u;
            let bt = beta[t * nv + h];
            let et = (b.cum[u] as f64).exp() as f32;
            let vo = t * cd + 2 * kw + h * dv;
            let d_off = u * dv;
            for j in 0..dv {
                b.delta[d_off + j] = qkv[vo + j] - et * b.ws[d_off + j];
            }
            for v in 0..u {
                let coef = ((b.cum[u] - b.cum[v]) as f64).exp() as f32 * b.kk[u * len + v];
                let (before, after) = b.delta.split_at_mut(d_off);
                vector::axpy(-coef, &before[v * dv..v * dv + dv], &mut after[..dv]);
            }
            vector::scale(&mut b.delta[d_off..d_off + dv], bt);
            let oo = t * vw + h * dv;
            for j in 0..dv {
                o[oo + j] = et * b.qs[d_off + j];
            }
            for v in 0..=u {
                let coef = ((b.cum[u] - b.cum[v]) as f64).exp() as f32 * b.qk[u * len + v];
                vector::axpy(coef, &b.delta[v * dv..v * dv + dv], &mut o[oo..oo + dv]);
            }
        }
        let cl = b.cum[len - 1];
        let e_l = (cl as f64).exp() as f32;
        for j in 0..dv {
            let so = s_base + j * dk;
            vector::scale(&mut state[so..so + dk], e_l);
            for u in 0..len {
                let coef = ((cl - b.cum[u]) as f64).exp() as f32 * b.delta[u * dv + j];
                let koff = (t0 + u) * cd + kw + kh * dk;
                vector::axpy(coef, &qkv[koff..koff + dk], &mut state[so..so + dk]);
            }
        }
        Ok(())
    }

    fn attention(&self, s: &mut Qwen3NextSlot, gqa: &jllm_model::weights::GqaWeights, gate_w: &QTensor, wo: &QTensor, fi: usize, n: usize, pos: usize) -> Result<()> {
        let g = &self.arch.attention;
        let dim = self.arch.core.dim;
        let hd = g.head_dim;
        let half = self.arch.rope.rotary_dim / 2;
        let qh = g.heads;
        let kh = g.kv_heads;
        let qd = g.q_dim();
        let kvd = g.kv_dim();
        s.mm.mul(&gqa.wq, &s.xb[..n * dim], &mut s.q[..n * qd], n, false);
        s.mm.mul(gate_w, &s.xb[..n * dim], &mut s.gate[..n * qd], n, false);
        s.mm.mul(&gqa.wk, &s.xb[..n * dim], &mut s.k_stage[..n * kvd], n, false);
        let wv = gqa.wv.as_ref().ok_or_else(|| Error::invalid("Qwen3-Next attention without v_proj"))?;
        s.mm.mul(wv, &s.xb[..n * dim], &mut s.v_stage[..n * kvd], n, false);
        let q_norm = gqa.q_norm.as_deref().ok_or_else(|| Error::invalid("Qwen3-Next attention without q_norm"))?;
        let k_norm = gqa.k_norm.as_deref().ok_or_else(|| Error::invalid("Qwen3-Next attention without k_norm"))?;
        for t in 0..n {
            let co = (pos + t) * half;
            for h in 0..qh {
                let off = t * qd + h * hd;
                vector::rmsnorm_row_in_place(&mut s.q[off..off + hd], q_norm, self.arch.core.norm_eps);
                vector::rope(&mut s.q[off..off + hd], half, &s.rope.cos[co..co + half], &s.rope.sin[co..co + half]);
            }
            for h in 0..kh {
                let off = t * kvd + h * hd;
                vector::rmsnorm_row_in_place(&mut s.k_stage[off..off + hd], k_norm, self.arch.core.norm_eps);
                vector::rope(&mut s.k_stage[off..off + hd], half, &s.rope.cos[co..co + half], &s.rope.sin[co..co + half]);
            }
        }
        let kv = s.kv.as_mut().ok_or_else(|| Error::invalid("Qwen3-Next attention without a KV cache"))?;
        kv.store(fi, pos, &s.k_stage[..n * kvd], &s.v_stage[..n * kvd], n);
        let opts = AttnOpts::new(0, g.scale, 0.0);
        kv.attention(&self.pool, fi, n, pos, &s.q[..n * qd], &mut s.att[..n * qd], &opts);
        for i in 0..n * qd {
            s.att[i] *= sigmoid(s.gate[i]);
        }
        s.mm.mul(wo, &s.att[..n * qd], &mut s.x[..n * dim], n, true);
        Ok(())
    }

    fn mtp_head_rows(&self, s: &mut Qwen3NextSlot, tokens: &[u32], h: &[f32], n: usize, pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        let mtp = self.mtp().ok_or_else(|| Error::invalid("no multi-token-prediction head"))?;
        let dim = self.arch.core.dim;
        let eps = self.arch.core.norm_eps;
        if tokens.len() < n || h.len() < n * dim {
            return Err(Error::invalid("multi-token-prediction head rows are short"));
        }
        for t in 0..n {
            let tok = tokens[t] as usize;
            if tok >= mtp.embed.rows() {
                return Err(Error::invalid(format!("token {tok} is outside the vocabulary of {}", mtp.embed.rows())));
            }
            let mut emb = vec![0.0f32; dim];
            mtp.embed.dequantize_row(tok, &mut emb);
            let (left, right) = s.mtp_in[t * 2 * dim..(t + 1) * 2 * dim].split_at_mut(dim);
            vector::rmsnorm_row(&emb, left, &mtp.enorm, eps);
            vector::rmsnorm_row(&h[t * dim..(t + 1) * dim], right, &mtp.hnorm, eps);
        }
        s.mm.mul(&mtp.eh_proj, &s.mtp_in[..n * 2 * dim], &mut s.x[..n * dim], n, false);
        let layer_w = &mtp.layer;
        for t in 0..n {
            let (xin, xout) = (&s.x[t * dim..(t + 1) * dim], &mut s.xb[t * dim..(t + 1) * dim]);
            vector::rmsnorm_row(xin, xout, &layer_w.attn_norm, eps);
        }
        match &layer_w.mixer {
            Qwen3NextMixer::GatedAttention { gqa, gate, wo } => {
                self.attention(s, gqa, gate, wo, self.arch.full_layers(), n, pos)?;
            }
            _ => return Err(Error::invalid("multi-token-prediction layer is not attention")),
        }
        for t in 0..n {
            let (xin, xout) = (&s.x[t * dim..(t + 1) * dim], &mut s.xb[t * dim..(t + 1) * dim]);
            vector::rmsnorm_row(xin, xout, &layer_w.ffn_norm, eps);
        }
        let spec = self.arch.mlps.last().ok_or_else(|| Error::invalid("no MLP spec for MTP head"))?;
        self.exec_mlp(s, layer_w, spec, n)?;
        if let Some(logits) = logits {
            let (xin, xout) = (&s.x[(n - 1) * dim..n * dim], &mut s.xb[..dim]);
            vector::rmsnorm_row(xin, xout, &mtp.head_norm, eps);
            let rows = mtp.head.rows().min(logits.len());
            s.mm.mul_rows(&mtp.head, rows, &s.xb[..dim], logits, 1, false);
        }
        Ok(())
    }

    fn feeder_after_pass(&self, s: &mut Qwen3NextSlot, tokens: &[u32], off: usize, n: usize, pos: usize, hidden: &[f32]) -> Result<()> {
        let dim = self.arch.core.dim;
        let Some(mut feeder) = s.feeder.take() else { return Ok(()) };
        if !feeder.enabled() {
            s.feeder = Some(feeder);
            return Ok(());
        }
        if pos == 0 {
            feeder.valid = true;
            feeder.pending_pos = -1;
            feeder.done_token = -1;
        } else if !feeder.valid || feeder.pending_pos != (pos as i64) - 1 {
            feeder.valid = false;
            s.feeder = Some(feeder);
            return Ok(());
        }
        let with_pending = pos > 0 && feeder.done_token != tokens[off] as i64;
        let rows = usize::from(with_pending) + n - 1;
        let mut res: Result<()> = Ok(());
        if rows > 0 {
            if feeder.rows_h.len() < rows * dim {
                feeder.rows_h.resize(rows * dim, 0.0);
                feeder.rows_t.resize(rows, 0);
            }
            let mut r = 0usize;
            if with_pending {
                feeder.rows_h[..dim].copy_from_slice(&feeder.pending);
                feeder.rows_t[0] = tokens[off];
                r += 1;
            }
            for i in 0..n - 1 {
                feeder.rows_h[r * dim..(r + 1) * dim].copy_from_slice(&hidden[i * dim..(i + 1) * dim]);
                feeder.rows_t[r] = tokens[off + 1 + i];
                r += 1;
            }
            let row_pos = if with_pending { pos - 1 } else { pos };
            res = self.mtp_head_rows(s, &feeder.rows_t[..rows], &feeder.rows_h[..rows * dim], rows, row_pos, None);
        }
        if res.is_err() {
            // the Java head.rows exception leaves the feeder's pending row where it was
            s.feeder = Some(feeder);
            return res;
        }
        feeder.pending.copy_from_slice(&hidden[(n - 1) * dim..n * dim]);
        feeder.pending_pos = (pos + n - 1) as i64;
        feeder.done_token = -1;
        s.feeder = Some(feeder);
        res
    }

    fn run(
        &self,
        s: &mut Qwen3NextSlot,
        tokens: Option<&[u32]>,
        embeds: Option<&[f32]>,
        off: usize,
        n: usize,
        pos: usize,
        logits: Option<&mut [f32]>,
        stride: usize,
    ) -> Result<()> {
        if n < 1 || n > self.opts.max_batch || pos + n > self.opts.ctx {
            return Err(Error::invalid(format!("bad forward(n={n}, pos={pos})")));
        }
        if s.armed && tokens.is_none() {
            s.armed = false;
        }
        if s.armed {
            s.armed = false;
            let toks = tokens.ok_or_else(|| Error::invalid("checkpoint pass without tokens"))?;
            if toks.len() < off + n {
                return Err(Error::invalid("checkpoint pass tokens are short"));
            }
            s.armed_tokens = toks[off..off + n].to_vec();
            s.armed_pos = pos;
        }
        if pos == 0 {
            for st in &mut s.conv_state {
                st.fill(0.0);
            }
            for st in &mut s.state {
                st.fill(0.0);
            }
        } else if pos as i64 != s.state_pos {
            return Err(Error::invalid(format!(
                "Qwen3-Next state holds {} tokens, cannot continue at {pos}",
                s.state_pos
            )));
        }
        s.state_pos = -1;
        let c = &self.arch.core;
        let dim = c.dim;
        if let Some(embeds) = embeds {
            if embeds.len() < n * dim {
                return Err(Error::invalid(format!(
                    "forward of {n} embeddings needs {} values, got {}",
                    n * dim,
                    embeds.len()
                )));
            }
            s.x[..n * dim].copy_from_slice(&embeds[..n * dim]);
        } else {
            let toks = tokens.ok_or_else(|| Error::invalid("forward without tokens or embeddings"))?;
            if toks.len() < off + n {
                return Err(Error::invalid(format!(
                    "forward of {n} tokens needs at least that many ids, got {}",
                    toks.len().saturating_sub(off)
                )));
            }
            for t in 0..n {
                let tok = toks[off + t] as usize;
                if tok >= c.vocab_size {
                    return Err(Error::invalid(format!("token {tok} is outside the vocabulary of {}", c.vocab_size)));
                }
                self.weights.embed.dequantize_row(tok, &mut s.x[t * dim..(t + 1) * dim]);
            }
        }
        for l in 0..c.layers {
            let layer_w = self.weights.qwen3_next_layer(l);
            for t in 0..n {
                let (xin, xout) = (&s.x[t * dim..(t + 1) * dim], &mut s.xb[t * dim..(t + 1) * dim]);
                vector::rmsnorm_row(xin, xout, &layer_w.attn_norm, c.norm_eps);
            }
            match &layer_w.mixer {
                Qwen3NextMixer::DeltaNet(d) => {
                    let li = self.arch.kind_index(l);
                    self.delta_net(s, li, d, n)?;
                }
                Qwen3NextMixer::GatedAttention { gqa, gate, wo } => {
                    let fi = self.arch.kind_index(l);
                    self.attention(s, gqa, gate, wo, fi, n, pos)?;
                }
            }
            for t in 0..n {
                let (xin, xout) = (&s.x[t * dim..(t + 1) * dim], &mut s.xb[t * dim..(t + 1) * dim]);
                vector::rmsnorm_row(xin, xout, &layer_w.ffn_norm, c.norm_eps);
            }
            self.exec_mlp(s, layer_w, &self.arch.mlps[l], n)?;
        }
        let mtp_on = s.feeder.as_ref().is_some_and(|f| f.enabled());
        if logits.is_none() && !mtp_on {
            s.state_pos = (pos + n) as i64;
            return Ok(());
        }
        if mtp_on {
            for t in 0..n {
                let (xin, xout) = (&s.x[t * dim..(t + 1) * dim], &mut s.xb[t * dim..(t + 1) * dim]);
                vector::rmsnorm_row(xin, xout, &self.weights.final_norm, c.norm_eps);
            }
            s.hid[..n * dim].copy_from_slice(&s.xb[..n * dim]);
        }
        match logits {
            None => {
                s.state_pos = (pos + n) as i64;
            }
            Some(logits) if stride == 0 => {
                let rows = self.weights.lm_head.rows().min(logits.len());
                if mtp_on {
                    let start = (n - 1) * dim;
                    let last = s.hid[start..start + dim].to_vec();
                    s.xb[..dim].copy_from_slice(&last);
                } else {
                    let (xin, xout) = (&s.x[(n - 1) * dim..n * dim], &mut s.xb[..dim]);
                    vector::rmsnorm_row(xin, xout, &self.weights.final_norm, c.norm_eps);
                }
                s.mm.mul_rows(&self.weights.lm_head, rows, &s.xb[..dim], logits, 1, false);
            }
            Some(logits) => {
                if logits.len() < n * stride {
                    return Err(Error::invalid(format!(
                        "forward_all needs {} logits for {n} rows of stride {stride}, got {}",
                        n * stride,
                        logits.len()
                    )));
                }
                if !mtp_on {
                    for t in 0..n {
                        let (xin, xout) = (&s.x[t * dim..(t + 1) * dim], &mut s.xb[t * dim..(t + 1) * dim]);
                        vector::rmsnorm_row(xin, xout, &self.weights.final_norm, c.norm_eps);
                    }
                }
                let head_rows = self.weights.lm_head.rows();
                let rows = head_rows.min(stride);
                if head_rows == stride {
                    s.mm.mul_rows(&self.weights.lm_head, rows, &s.xb[..n * dim], &mut logits[..n * stride], n, false);
                } else {
                    let mut tmp = vec![0.0f32; n * head_rows];
                    s.mm.mul_rows(&self.weights.lm_head, rows, &s.xb[..n * dim], &mut tmp, n, false);
                    for t in 0..n {
                        logits[t * stride..t * stride + rows].copy_from_slice(&tmp[t * head_rows..t * head_rows + rows]);
                    }
                }
            }
        }
        s.state_pos = (pos + n) as i64;
        if mtp_on {
            let hid = std::mem::take(&mut s.hid);
            let zeros;
            let toks_slice: &[u32] = match tokens {
                Some(ts) => ts,
                None => {
                    zeros = vec![0u32; off + n];
                    &zeros
                }
            };
            let res = self.feeder_after_pass(s, toks_slice, off, n, pos, &hid);
            s.hid = hid;
            res?;
        }
        Ok(())
    }

    fn check_positions(&self, s: &Qwen3NextSlot, n: usize) -> Result<()> {
        if n as i64 != s.state_pos {
            return Err(Error::invalid(format!(
                "the Qwen3-Next state holds {} tokens, not {n} (a recurrent state cannot be cut)",
                s.state_pos
            )));
        }
        Ok(())
    }
}

pub fn write_floats(a: &[f32], out: &mut dyn std::io::Write) -> Result<()> {
    let mut buf = Vec::with_capacity((a.len().min(1 << 14)) * 4);
    for chunk in a.chunks(1 << 14) {
        buf.clear();
        for &v in chunk {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        out.write_all(&buf)?;
    }
    Ok(())
}

pub fn read_floats(a: &mut [f32], input: &mut dyn std::io::Read) -> Result<()> {
    let mut buf = vec![0u8; a.len().min(1 << 14) * 4];
    let mut i = 0usize;
    while i < a.len() {
        let m = (a.len() - i).min(1 << 14);
        input.read_exact(&mut buf[..m * 4]).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                Error::Io(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "saved Qwen3-Next state is truncated"))
            } else {
                Error::Io(e)
            }
        })?;
        for j in 0..m {
            a[i + j] = f32::from_le_bytes(buf[j * 4..j * 4 + 4].try_into().unwrap());
        }
        i += m;
    }
    Ok(())
}

impl Model for Qwen3NextModel {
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
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next CPU slot"))?;
        self.run(s, Some(tokens), None, 0, tokens.len(), pos, logits, 0)
    }
    fn forward_all(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits_out: &mut [f32], stride: usize) -> Result<()> {
        if stride == 0 {
            return Err(Error::invalid("forward_all needs a stride of at least one value"));
        }
        let s = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next CPU slot"))?;
        self.run(s, Some(tokens), None, 0, tokens.len(), pos, Some(logits_out), stride)
    }
    fn supports_embeds(&self) -> bool {
        true
    }
    fn forward_embeds(
        &self,
        slot: &mut dyn SlotState,
        embeds: &[f32],
        n: usize,
        pos: usize,
        deepstack: Option<&[&[f32]]>,
        logits: Option<&mut [f32]>,
    ) -> Result<()> {
        if deepstack.is_some() {
            return Err(Error::Unsupported("deepstack features belong to Qwen3-VL, not to the Qwen3-Next family".into()));
        }
        let s = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next CPU slot"))?;
        self.run(s, None, Some(embeds), 0, n, pos, logits, 0)
    }
    fn set_rope_positions(&self, slot: &mut dyn SlotState, from: usize, p: Option<&jllm_model::rope::RopePositions>) -> Result<bool> {
        let s = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next CPU slot"))?;
        if from > self.opts.ctx {
            return Err(Error::invalid(format!("rope positions from {from} beyond the context {}", self.opts.ctx)));
        }
        s.rope.refill(&self.arch.rope, self.opts.ctx, from, p);
        if p.is_some() {
            s.rope_custom_from = Some(s.rope_custom_from.map_or(from, |c| c.min(from)));
        } else if from <= s.rope_custom_from.unwrap_or(usize::MAX) {
            s.rope_custom_from = None;
        }
        Ok(true)
    }
    fn supports_prefix_reuse(&self) -> bool {
        false
    }
    fn has_mtp(&self) -> bool {
        self.mtp().is_some()
    }
    fn enable_mtp(&self, slot: &mut dyn SlotState, on: bool) -> Result<()> {
        if self.mtp().is_none() {
            return Err(Error::Unsupported(format!("{}: the model has no multi-token-prediction head", self.name)));
        }
        let s = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next CPU slot"))?;
        if let Some(f) = s.feeder.as_mut() {
            f.enable(on);
        }
        Ok(())
    }
    fn mtp_draft(&self, slot: &mut dyn SlotState, token: u32, logits: &mut [f32]) -> Result<()> {
        let s = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next CPU slot"))?;
        let Some(mut feeder) = s.feeder.take() else {
            return Err(Error::Unsupported(format!("{}: the model has no multi-token-prediction head", self.name)));
        };
        if !feeder.ready(s.state_pos) {
            let msg = format!("the multi-token-prediction head does not follow the state at {}", s.state_pos);
            s.feeder = Some(feeder);
            return Err(Error::invalid(msg));
        }
        let pending = feeder.pending.clone();
        let pos = feeder.pending_pos as usize;
        let res = self.mtp_head_rows(s, &[token], &pending, 1, pos, Some(logits));
        if res.is_ok() {
            feeder.done_token = token as i64;
        }
        s.feeder = Some(feeder);
        res
    }
    fn supports_rollback(&self) -> bool {
        true
    }
    fn checkpoint_state(&self, slot: &mut dyn SlotState) -> Result<()> {
        let s = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next CPU slot"))?;
        s.ck_conv = Some(s.conv_state.clone());
        s.ck_state = Some(s.state.clone());
        s.ck_pos = s.state_pos;
        if let Some(f) = s.feeder.as_mut() {
            f.snapshot();
        }
        s.armed = true;
        Ok(())
    }
    fn rollback_state(&self, slot: &mut dyn SlotState, keep: usize) -> Result<()> {
        let s = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next CPU slot"))?;
        let Some(ck_conv) = s.ck_conv.clone() else {
            return Err(Error::invalid("rollback_state without a checkpoint pass"));
        };
        let ck_state = s.ck_state.clone().ok_or_else(|| Error::invalid("rollback_state without a checkpoint pass"))?;
        s.conv_state = ck_conv;
        s.state = ck_state;
        s.state_pos = s.ck_pos;
        if let Some(f) = s.feeder.as_mut() {
            f.restore();
        }
        let toks = s.armed_tokens.clone();
        let pos = s.armed_pos;
        self.run(s, Some(&toks), None, 0, keep, pos, None, 0)
    }
    fn state_format(&self) -> Option<String> {
        Some(self.state_format.clone())
    }
    fn save_state(&self, slot: &dyn SlotState, n: usize, out: &mut dyn std::io::Write) -> Result<()> {
        let s = slot
            .as_any()
            .downcast_ref::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next CPU slot"))?;
        self.check_positions(s, n)?;
        if let Some(kv) = &s.kv {
            kv.write(n, out)?;
        }
        for l in 0..s.conv_state.len() {
            write_floats(&s.conv_state[l], out)?;
            write_floats(&s.state[l], out)?;
        }
        Ok(())
    }
    fn load_state(&self, slot: &mut dyn SlotState, n: usize, input: &mut dyn std::io::Read) -> Result<()> {
        let s = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next CPU slot"))?;
        s.state_pos = -1;
        if let Some(f) = s.feeder.as_mut() {
            f.invalidate();
        }
        if let Some(kv) = s.kv.as_mut() {
            kv.read(n, input)?;
        }
        for l in 0..s.conv_state.len() {
            read_floats(&mut s.conv_state[l], input)?;
            read_floats(&mut s.state[l], input)?;
        }
        s.state_pos = n as i64;
        Ok(())
    }
    fn copy_state_from(&self, dst: &mut dyn SlotState, src: &dyn SlotState, n: usize) -> Result<()> {
        let Some(d) = dst.as_any_mut().downcast_mut::<Qwen3NextSlot>() else {
            return Err(Error::Unsupported(format!("{} cannot copy a cache", self.name)));
        };
        let Some(o) = src.as_any().downcast_ref::<Qwen3NextSlot>() else {
            return Err(Error::Unsupported(format!("{} cannot copy a cache", self.name)));
        };
        self.check_positions(o, n)?;
        d.state_pos = -1;
        if let Some(f) = d.feeder.as_mut() {
            f.invalidate();
        }
        match (&mut d.kv, &o.kv) {
            (Some(a), Some(b)) => a.copy_from(b, n)?,
            (None, None) => {}
            _ => return Err(Error::Unsupported(format!("{} cannot copy a cache", self.name))),
        }
        for l in 0..d.conv_state.len() {
            d.conv_state[l].copy_from_slice(&o.conv_state[l]);
            d.state[l].copy_from_slice(&o.state[l]);
        }
        d.state_pos = n as i64;
        Ok(())
    }
}

impl SlotState for Qwen3NextSlot {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
    fn rope_positions_custom(&self) -> bool {
        self.rope_custom_from.is_some()
    }
    fn mtp_ready(&self) -> bool {
        self.feeder.as_ref().is_some_and(|f| f.ready(self.state_pos))
    }
}
