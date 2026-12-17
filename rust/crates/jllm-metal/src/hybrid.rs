//! Port of `metal/HybridMetalBackend.java`: the attention / state-space hybrids (Granite 4, Nemotron-H, Jamba) on the
//! GPU. The state contract is `HybridCpuBackend`'s: `pos == 0` resets the recurrent states and every later pass must
//! continue at the state's position.
//!
//! Per layer: `rmsnorm`, the mixer, the residual add (the output projection accumulates into `x` when the layer's
//! multiplier is 1, else into a scratch that `vec_axpy` scales into `x`), then the feed-forward block the same way.
//! Attention: `matmul3` (q, k to f32 staging, v straight into the cache rows), `rope` (the identity table of a model
//! without positions copies k into the cache and leaves q alone), the attention kernel, `o_proj`. Mamba-2: `in_proj`,
//! `m2_conv`, `m2_scan`, `m2_gnorm`, `out_proj`. Mamba-1: the kernels of `MambaMetalBackend` with `rms3` on the output
//! of `x_proj`. Feed-forward: `matmul_swiglu` + down, `matmul` + `relu2` + down (Nemotron-H), or the router, the routed
//! experts (per-slot kernels or the expert-grouped ones for long chunks) and Granite's shared MLP.
#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use crate::constants::{MAX_EXPERTS, MAMBA_MAX_CONV, MAMBA_MAX_STATE};
use crate::device::MetalError;
use crate::kernels::{AttnExtra, KernelConfig, MetalKernels, MoeMath};
use crate::metal::{Buffer, OpenOptions};
use jllm_base::{Error, Result};
use jllm_kv::KvDtype;
use jllm_model::backend::{Model, SlotState};
use jllm_model::hybrid::{HybridArch, Layer as HybridLayerSpec, Mamba1, Mamba2, Mixer as HMixer};
use jllm_model::mlp::{Activation, Mlp, Router};
use jllm_model::model_weights::ModelWeights;
use jllm_model::rope::Rope;
use jllm_model::weights::{HybridLayer, HybridMixer, MlpWeights};
use std::sync::{Arc, Mutex};

fn merr(e: MetalError) -> Error {
    Error::other(e)
}

#[derive(Clone, Copy)]
struct LayerBufs {
    norm1: Buffer,
    norm2: Option<Buffer>,
    // attention
    wq: Option<Buffer>,
    wk: Option<Buffer>,
    wv: Option<Buffer>,
    wo: Option<Buffer>,
    // state-space
    in_proj: Option<Buffer>,
    conv: Option<Buffer>,
    conv_bias: Option<Buffer>,
    dt_bias: Option<Buffer>,
    a: Option<Buffer>,
    d_buf: Option<Buffer>,
    norm: Option<Buffer>,
    out_proj: Option<Buffer>,
    x_proj: Option<Buffer>,
    dt_proj: Option<Buffer>,
    norms3: Option<Buffer>,
    // feed-forward
    gate_up: Option<Buffer>,
    down: Option<Buffer>,
    router: Option<Buffer>,
    router_bias: Option<Buffer>,
    exp_gate_up: Option<Buffer>,
    exp_down: Option<Buffer>,
    shared_gate_up: Option<Buffer>,
    shared_down: Option<Buffer>,
}

struct Dev {
    k: MetalKernels,
    lm_head_q: Buffer,
    final_norm: Buffer,
    rope_cos: Option<Buffer>,
    rope_sin: Option<Buffer>,
    layers: Vec<LayerBufs>,
    x: Buffer,
    xb: Buffer,
    mix_out: Buffer,
    ffn_out: Buffer,
    proj: Buffer,
    conv_buf: Buffer,
    dbc: Option<Buffer>,
    y: Buffer,
    q: Option<Buffer>,
    k_stage: Option<Buffer>,
    att: Option<Buffer>,
    scores: Option<Buffer>,
    hidden: Buffer,
    assign: Option<Buffer>,
    route_weight: Option<Buffer>,
    moe_hidden: Option<Buffer>,
    moe_order: Option<Buffer>,
    moe_tiles: Option<Buffer>,
    moe_out: Option<Buffer>,
    logits_buf: Buffer,
}

/// The attention / state-space hybrids on Metal. The model owns the device and shared buffers; each slot owns its
/// attention KV rows and the recurrent conv / SSM states of the state-space layers.
pub struct HybridMetalBackend {
    weights: Arc<ModelWeights>,
    arch: HybridArch,
    ctx: usize,
    max_batch: usize,
    kv_half: bool,
    attn_kernel: Option<String>,
    rope_dim: usize,
    dev: Mutex<Dev>,
    name: String,
}

pub struct HybridSlot {
    key_cache: Vec<Buffer>,
    val_cache: Vec<Buffer>,
    conv_state: Vec<Option<Buffer>>,
    ssm_state: Vec<Option<Buffer>>,
    state_pos: usize,
}

impl HybridMetalBackend {
    /// Java `new HybridMetalBackend(w, ctx, maxBatch, metalLib, kvDtype)`.
    pub fn new(weights: Arc<ModelWeights>, ctx: usize, max_batch: usize, open: &OpenOptions, kv_dtype: KvDtype) -> Result<HybridMetalBackend> {
        HybridMetalBackend::with_config(weights, ctx, max_batch, open, kv_dtype, KernelConfig::default())
    }

    pub fn with_config(
        weights: Arc<ModelWeights>,
        ctx: usize,
        max_batch: usize,
        open: &OpenOptions,
        mut kv_dtype: KvDtype,
        cfg: KernelConfig,
    ) -> Result<HybridMetalBackend> {
        let arch = match &weights.arch {
            jllm_model::arch::Architecture::Hybrid(h) => h.clone(),
            other => return Err(Error::invalid(format!("Metal hybrid backend needs a hybrid model, got {other}"))),
        };
        let c = &arch.core;
        if ctx == 0 || max_batch == 0 {
            return Err(Error::invalid("ctx and max_batch must be positive"));
        }
        let m2 = arch.mamba2.as_ref();
        let m1 = arch.mamba1.as_ref();
        if matches!(kv_dtype, KvDtype::Q8 | KvDtype::Q4) {
            eprintln!("note: the Metal hybrid backend has no {kv_dtype} KV cache, using f16");
            kv_dtype = KvDtype::F16;
        }
        let kv_half = kv_dtype == KvDtype::F16;
        if let Some(g) = &arch.attention {
            let hd = g.head_dim;
            if hd % 32 != 0 || hd > 256 {
                return Err(Error::invalid(format!("Metal backend needs head_dim a multiple of 32 and <= 256, got {hd}")));
            }
        }
        if let Some(m2) = m2
            && m2.conv_kernel > MAMBA_MAX_CONV as usize
        {
            return Err(Error::invalid(format!(
                "Metal Mamba conv supports conv_kernel <= {MAMBA_MAX_CONV}, got {}",
                m2.conv_kernel
            )));
        }
        if let Some(m1) = m1
            && (m1.conv_kernel > MAMBA_MAX_CONV as usize || m1.state > MAMBA_MAX_STATE as usize)
        {
            return Err(Error::invalid(format!(
                "Metal Mamba supports conv_kernel <= {MAMBA_MAX_CONV} and state_size <= {MAMBA_MAX_STATE}, got {}",
                m1.java_string()
            )));
        }
        if arch.max_experts() > MAX_EXPERTS as usize {
            return Err(Error::invalid(format!("Metal router kernel supports at most {MAX_EXPERTS} experts")));
        }
        let metal = crate::metal::Metal::create_kernels(open).map_err(merr)?;
        let mut k = MetalKernels::new(metal, c.norm_eps, cfg).map_err(merr)?;
        let dim = c.dim;
        let layers_n = c.layers;
        let embed_q = k.wrap(weights.embed.data()).map_err(merr)?;
        let lm_head_q = if same_tensor(&weights.lm_head, &weights.embed) {
            embed_q
        } else {
            k.wrap(weights.lm_head.data()).map_err(merr)?
        };
        let final_norm = k.upload(&weights.final_norm).map_err(merr)?;
        let mut rope_cos = None;
        let mut rope_sin = None;
        let mut attn_kernel = None;
        let mut rope_dim = 0usize;
        if let Some(g) = &arch.attention {
            let hd = g.head_dim;
            let vh = if kv_half { "_h" } else { "" };
            attn_kernel = Some(if matches!(hd, 64 | 128 | 256) {
                format!("attention_g1_d{hd}{vh}")
            } else {
                format!("attention{vh}")
            });
            let table = arch.rope.clone().unwrap_or_else(|| {
                jllm_model::rope::RopeTable::simple(hd & !1, 10000.0, jllm_model::scaling::Scaling::Identity, jllm_model::rope::Pairing::Half)
                    .expect("identity rope")
            });
            let rope = Rope::new(&table, ctx);
            rope_dim = table.rotary_dim;
            rope_cos = Some(k.upload(&rope.cos).map_err(merr)?);
            rope_sin = Some(k.upload(&rope.sin).map_err(merr)?);
        }
        let mut layers = Vec::with_capacity(layers_n);
        for l in 0..layers_n {
            let spec = &arch.layers[l];
            let lw = weights.hybrid_layer(l);
            let mut b = LayerBufs {
                norm1: k.upload(&lw.norm1).map_err(merr)?,
                norm2: match &lw.norm2 {
                    Some(v) => Some(k.upload(v).map_err(merr)?),
                    None => None,
                },
                wq: None,
                wk: None,
                wv: None,
                wo: None,
                in_proj: None,
                conv: None,
                conv_bias: None,
                dt_bias: None,
                a: None,
                d_buf: None,
                norm: None,
                out_proj: None,
                x_proj: None,
                dt_proj: None,
                norms3: None,
                gate_up: None,
                down: None,
                router: None,
                router_bias: None,
                exp_gate_up: None,
                exp_down: None,
                shared_gate_up: None,
                shared_down: None,
            };
            let _ = spec;
            match &lw.mixer {
                Some(HybridMixer::Attn { gqa, wo }) => {
                    b.wq = Some(k.wrap(gqa.wq.data()).map_err(merr)?);
                    b.wk = Some(k.wrap(gqa.wk.data()).map_err(merr)?);
                    b.wv = Some(k.wrap(gqa.wv.as_ref().expect("hybrid attention has v").data()).map_err(merr)?);
                    b.wo = Some(k.wrap(wo.data()).map_err(merr)?);
                }
                Some(HybridMixer::M2 { in_proj, conv, conv_bias, dt_bias, a, d, norm, out_proj }) => {
                    b.in_proj = Some(k.wrap(in_proj.data()).map_err(merr)?);
                    b.conv = Some(k.upload(conv).map_err(merr)?);
                    b.conv_bias = Some(k.upload(conv_bias).map_err(merr)?);
                    b.dt_bias = Some(k.upload(dt_bias).map_err(merr)?);
                    b.a = Some(k.upload(a).map_err(merr)?);
                    b.d_buf = Some(k.upload(d).map_err(merr)?);
                    b.norm = Some(k.upload(norm).map_err(merr)?);
                    b.out_proj = Some(k.wrap(out_proj.data()).map_err(merr)?);
                }
                Some(HybridMixer::M1 { in_proj, conv, conv_bias, x_proj, dt_proj, dt_bias, a, d, out_proj, dt_norm, b_norm, c_norm }) => {
                    b.in_proj = Some(k.wrap(in_proj.data()).map_err(merr)?);
                    b.conv = Some(k.upload(conv).map_err(merr)?);
                    b.conv_bias = Some(k.upload(conv_bias).map_err(merr)?);
                    b.x_proj = Some(k.wrap(x_proj.data()).map_err(merr)?);
                    b.dt_proj = Some(k.upload(dt_proj).map_err(merr)?);
                    b.dt_bias = Some(k.upload(dt_bias).map_err(merr)?);
                    b.a = Some(k.upload(a).map_err(merr)?);
                    b.d_buf = Some(k.upload(d).map_err(merr)?);
                    b.out_proj = Some(k.wrap(out_proj.data()).map_err(merr)?);
                    let mut norms = Vec::with_capacity(dt_norm.len() + b_norm.len() + c_norm.len());
                    norms.extend_from_slice(dt_norm);
                    norms.extend_from_slice(b_norm);
                    norms.extend_from_slice(c_norm);
                    b.norms3 = Some(k.upload(&norms).map_err(merr)?);
                }
                None => {}
            }
            match &lw.mlp {
                None => {}
                Some(MlpWeights::Dense(d)) => {
                    b.gate_up = Some(k.wrap(d.gate_up.data()).map_err(merr)?);
                    b.down = Some(k.wrap(d.down.data()).map_err(merr)?);
                }
                Some(MlpWeights::Moe(mo)) => {
                    b.router = Some(k.upload(&mo.router).map_err(merr)?);
                    b.router_bias = match &mo.router_bias {
                        Some(v) => Some(k.upload(v).map_err(merr)?),
                        None => None,
                    };
                    b.exp_gate_up = Some(k.wrap(mo.exp_gate_up.data()).map_err(merr)?);
                    b.exp_down = Some(k.wrap(mo.exp_down.data()).map_err(merr)?);
                    if let Some(sh) = &mo.shared {
                        b.shared_gate_up = Some(k.wrap(sh.gate_up.data()).map_err(merr)?);
                        b.shared_down = Some(k.wrap(sh.down.data()).map_err(merr)?);
                    }
                }
            }
            layers.push(b);
        }
        let x = k.scratch((max_batch * dim * 4) as u64).map_err(merr)?;
        let xb = k.scratch((max_batch * dim * 4) as u64).map_err(merr)?;
        let mix_out = k.scratch((max_batch * dim * 4) as u64).map_err(merr)?;
        let ffn_out = k.scratch((max_batch * dim * 4) as u64).map_err(merr)?;
        let proj_width = m2.map_or(0, |m| m.proj_dim()).max(m1.map_or(0, |m| 2 * m.d_inner));
        let proj = k.scratch((max_batch * proj_width.max(1) * 4) as u64).map_err(merr)?;
        let conv_width = m2.map_or(0, |m| m.conv_dim()).max(m1.map_or(0, |m| m.d_inner));
        let conv_buf = k.scratch((max_batch * conv_width.max(1) * 4) as u64).map_err(merr)?;
        let dbc = match m1 {
            Some(m) => Some(k.scratch((max_batch * (m.dt_rank + 2 * m.state) * 4) as u64).map_err(merr)?),
            None => None,
        };
        let y = k.scratch((max_batch * arch.max_mixer_width().max(1) * 4) as u64).map_err(merr)?;
        let mut q = None;
        let mut k_stage = None;
        let mut att = None;
        let mut scores = None;
        if let Some(g) = &arch.attention {
            q = Some(k.scratch((max_batch * g.q_dim() * 4) as u64).map_err(merr)?);
            k_stage = Some(k.scratch((max_batch * g.kv_dim() * 4) as u64).map_err(merr)?);
            att = Some(k.scratch((max_batch * g.q_dim() * 4) as u64).map_err(merr)?);
            scores = Some(
                k.scratch((crate::constants::ATT_TILE.min(max_batch as i32) as usize * g.heads * ctx * 4) as u64)
                    .map_err(merr)?,
            );
        }
        let hidden = k.scratch((max_batch * arch.max_mlp_dim().max(1) * 4) as u64).map_err(merr)?;
        let mut assign = None;
        let mut route_weight = None;
        let mut moe_hidden = None;
        let mut moe_order = None;
        let mut moe_tiles = None;
        let mut moe_out = None;
        if arch.any_moe() {
            let slots = max_batch * arch.max_top_k();
            assign = Some(k.scratch((slots * 4) as u64).map_err(merr)?);
            route_weight = Some(k.scratch((slots * 4) as u64).map_err(merr)?);
            moe_hidden = Some(k.scratch((slots * arch.max_moe_dim() * 4) as u64).map_err(merr)?);
            moe_order = Some(k.scratch((slots * 4) as u64).map_err(merr)?);
            moe_tiles = Some(
                k.scratch(((1 + 3 * crate::kernels::moe_max_tiles(slots as i32, arch.max_experts() as i32)) * 4) as u64)
                    .map_err(merr)?,
            );
            moe_out = Some(k.scratch((slots * dim * 4) as u64).map_err(merr)?);
        }
        let logits_buf = k.scratch((weights.lm_head.rows() * 4) as u64).map_err(merr)?;
        let ws = k.metal.recommended_working_set();
        if weights.byte_size() > ws {
            eprintln!(
                "warning: weights ({:.1} GB) exceed Metal's recommended working set ({:.1} GB); expect paging",
                weights.byte_size() as f64 / 1e9,
                ws as f64 / 1e9
            );
        }
        let name = format!("metal hybrid ({})", k.metal.device_name());
        let dev = Dev {
            k,
            lm_head_q,
            final_norm,
            rope_cos,
            rope_sin,
            layers,
            x,
            xb,
            mix_out,
            ffn_out,
            proj,
            conv_buf,
            dbc,
            y,
            q,
            k_stage,
            att,
            scores,
            hidden,
            assign,
            route_weight,
            moe_hidden,
            moe_order,
            moe_tiles,
            moe_out,
            logits_buf,
        };
        Ok(HybridMetalBackend { weights, arch, ctx, max_batch, kv_half, attn_kernel, rope_dim, dev: Mutex::new(dev), name })
    }

    pub fn weights(&self) -> &Arc<ModelWeights> {
        &self.weights
    }

    pub fn concurrent(&self, on: bool) {
        let mode = if on { crate::kernels::concurrent_mode("true").unwrap_or(0) } else { 0 };
        let mut d = self.dev.lock().unwrap_or_else(|e| e.into_inner());
        let _ = d.k.concurrent(mode);
    }

    pub fn barriers(&self) -> i64 {
        self.dev.lock().unwrap_or_else(|e| e.into_inner()).k.metal.barriers()
    }
}

fn same_tensor(a: &jllm_formats::QTensor, b: &jllm_formats::QTensor) -> bool {
    a.data().as_slice().as_ptr() == b.data().as_slice().as_ptr() && a.rows() == b.rows() && a.cols() == b.cols()
}

impl Model for HybridMetalBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn context_length(&self) -> usize {
        self.ctx
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// The recurrent state of the state-space layers cannot be rewound to an earlier position.
    fn supports_prefix_reuse(&self) -> bool {
        false
    }

    fn new_slot(&self) -> Result<Box<dyn SlotState>> {
        let mut d = self.dev.lock().unwrap_or_else(|e| e.into_inner());
        let arch = &self.arch;
        let g = arch.attention.as_ref();
        let mut key_cache = Vec::with_capacity(arch.attention_layers());
        let mut val_cache = Vec::with_capacity(arch.attention_layers());
        if let Some(g) = g {
            let bytes = (self.ctx * g.kv_dim() * if self.kv_half { 2 } else { 4 }) as u64;
            for _ in 0..arch.attention_layers() {
                key_cache.push(d.k.scratch(bytes).map_err(merr)?);
                val_cache.push(d.k.scratch(bytes).map_err(merr)?);
            }
        }
        let mut conv_state = Vec::with_capacity(arch.core.layers);
        let mut ssm_state = Vec::with_capacity(arch.core.layers);
        for l in 0..arch.core.layers {
            match arch.layers[l].mixer {
                HMixer::Mamba2 => {
                    let m2 = arch.mamba2.as_ref().expect("m2");
                    conv_state.push(Some(d.k.metal.new_buffer((m2.conv_state_size() * 4) as u64).map_err(merr)?));
                    ssm_state.push(Some(d.k.metal.new_buffer((m2.ssm_state_size() * 4) as u64).map_err(merr)?));
                }
                HMixer::Mamba1 => {
                    let m1 = arch.mamba1.as_ref().expect("m1");
                    conv_state.push(Some(d.k.metal.new_buffer((m1.conv_state_size() * 4) as u64).map_err(merr)?));
                    ssm_state.push(Some(d.k.metal.new_buffer((m1.ssm_state_size() * 4) as u64).map_err(merr)?));
                }
                _ => {
                    conv_state.push(None);
                    ssm_state.push(None);
                }
            }
        }
        Ok(Box::new(HybridSlot { key_cache, val_cache, conv_state, ssm_state, state_pos: 0 }))
    }

    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        let n = tokens.len();
        if n == 0 || n > self.max_batch || pos + n > self.ctx {
            return Err(Error::invalid(format!("bad forward(n={n}, pos={pos})")));
        }
        let slot = slot
            .as_any_mut()
            .downcast_mut::<HybridSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Hybrid Metal slot"))?;
        let arch = &self.arch;
        let c = &arch.core;
        let mut d = self.dev.lock().unwrap_or_else(|e| e.into_inner());
        if pos == 0 {
            for l in 0..c.layers {
                if let Some(b) = slot.conv_state[l] {
                    let bytes = match arch.layers[l].mixer {
                        HMixer::Mamba2 => arch.mamba2.as_ref().unwrap().conv_state_size() * 4,
                        HMixer::Mamba1 => arch.mamba1.as_ref().unwrap().conv_state_size() * 4,
                        _ => 0,
                    };
                    b.write_bytes(0, &vec![0u8; bytes]);
                }
                if let Some(b) = slot.ssm_state[l] {
                    let bytes = match arch.layers[l].mixer {
                        HMixer::Mamba2 => arch.mamba2.as_ref().unwrap().ssm_state_size() * 4,
                        HMixer::Mamba1 => arch.mamba1.as_ref().unwrap().ssm_state_size() * 4,
                        _ => 0,
                    };
                    b.write_bytes(0, &vec![0u8; bytes]);
                }
            }
        } else if pos != slot.state_pos {
            return Err(Error::invalid(format!(
                "the hybrid state holds {} tokens, cannot continue at {pos}",
                slot.state_pos
            )));
        }
        slot.state_pos = usize::MAX;
        let dim = c.dim;
        let mut row = vec![0f32; dim];
        for (t, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.weights.embed.rows() {
                return Err(Error::invalid(format!("token {tok} is outside the vocabulary")));
            }
            self.weights.embed.dequantize_row(tok as usize, &mut row);
            if c.embed_scale != 1.0 {
                for v in &mut row {
                    *v *= c.embed_scale;
                }
            }
            d.x.write_f32(t * dim, &row);
        }
        d.k.begin().map_err(merr)?;
        let mut committed = false;
        let result = (|| -> Result<()> {
            for l in 0..c.layers {
                let spec = &arch.layers[l];
                let lw = self.weights.hybrid_layer(l);
                let layer_bufs = d.layers[l];
                if lw.mixer.is_some() {
                    let (norm1, x, xb) = (layer_bufs.norm1, d.x, d.xb);
                    k_rmsnorm(&mut d.k, &x, &norm1, &xb, n as i32, dim as i32)?;
                    match &lw.mixer {
                        Some(HybridMixer::Attn { gqa, .. }) => {
                            hybrid_attention(&mut d, arch, lw, l, spec.residual, n, pos, self.ctx, &self.attn_kernel, self.rope_dim, self.kv_half, slot)?;
                            let _ = gqa;
                        }
                        Some(HybridMixer::M2 { .. }) => {
                            hybrid_mamba2(&mut d, arch, lw, l, spec.residual, n, slot)?;
                        }
                        Some(HybridMixer::M1 { .. }) => {
                            hybrid_mamba1(&mut d, arch, lw, l, spec.residual, n, slot)?;
                        }
                        None => {}
                    }
                }
                if lw.mlp.is_some() {
                    let norm = if lw.mixer.is_some() {
                        layer_bufs.norm2.expect("norm2")
                    } else {
                        layer_bufs.norm1
                    };
                    rmsnorm_d(&mut d, &norm, n as i32, dim as i32)?;
                    hybrid_ffn(&mut d, arch, lw, l, spec, n)?;
                }
                if d.k.cfg.commit_layers > 0 && (l + 1) % d.k.cfg.commit_layers as usize == 0 && l + 1 < c.layers {
                    d.k.commit().map_err(merr)?;
                }
            }
            if logits.is_some() {
                let Dev { k, x, xb, final_norm, logits_buf, lm_head_q, .. } = &mut *d;
                k.rmsnorm(x, ((n - 1) * dim * 4) as u64, final_norm, xb, 1, dim as i32).map_err(merr)?;
                k.matmul(&self.weights.lm_head, lm_head_q, xb, 0, logits_buf, 0, 1, false, None, 0.0, None).map_err(merr)?;
            }
            d.k.commit_and_wait().map_err(merr)?;
            committed = true;
            Ok(())
        })();
        if !committed {
            d.k.abort();
        }
        result?;
        if let Some(out) = logits {
            let rows = self.weights.lm_head.rows().min(out.len());
            let got = d.logits_buf.read_f32(0, rows);
            out[..rows].copy_from_slice(&got);
            if arch.logits_divisor != 1.0 {
                for v in &mut out[..rows] {
                    *v /= arch.logits_divisor;
                }
            }
        }
        drop(d);
        slot.state_pos = pos + n;
        Ok(())
    }
}

fn k_rmsnorm(k: &mut MetalKernels, input: &Buffer, weight: &Buffer, out: &Buffer, n: i32, width: i32) -> Result<()> {
    k.rmsnorm(input, 0, weight, out, n, width).map_err(merr)?;
    Ok(())
}

fn rmsnorm_d(d: &mut Dev, weight: &Buffer, n: i32, width: i32) -> Result<()> {
    let Dev { k, x, xb, .. } = d;
    k.rmsnorm(x, 0, weight, xb, n, width).map_err(merr)?;
    Ok(())
}

fn project(d: &mut Dev, arch: &HybridArch, wt: &jllm_formats::QTensor, wbuf: &Buffer, input: &Buffer, r: f32, n: usize) -> Result<()> {
    let dim = arch.core.dim;
    let x = d.x;
    if r == 1.0 {
        d.k.matmul(wt, wbuf, input, 0, &x, 0, n as i32, true, None, 0.0, None).map_err(merr)?;
    } else {
        let mix_out = d.mix_out;
        d.k.matmul(wt, wbuf, input, 0, &mix_out, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
        d.k.vec_axpy(&mix_out, &x, (n * dim) as i32, r).map_err(merr)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn hybrid_attention(
    d: &mut Dev,
    arch: &HybridArch,
    lw: &HybridLayer,
    l: usize,
    r: f32,
    n: usize,
    pos: usize,
    ctx: usize,
    attn_kernel: &Option<String>,
    rope_dim: usize,
    kv_half: bool,
    slot: &HybridSlot,
) -> Result<()> {
    let g = arch.attention.as_ref().expect("attention");
    let HybridMixer::Attn { gqa, wo } = lw.mixer.as_ref().expect("attention mixer") else { unreachable!() };
    let wq_buf = d.layers[l].wq.expect("wq");
    let wk_buf = d.layers[l].wk.expect("wk");
    let wv_buf = d.layers[l].wv.expect("wv");
    let wo_buf = d.layers[l].wo.expect("wo");
    let ai = arch.kind_index(l);
    let hd = g.head_dim;
    let kv_dim = g.kv_dim();
    let cache_off = (pos * kv_dim * if kv_half { 2 } else { 4 }) as u64;
    let Dev { k, xb, q, k_stage, att, scores, rope_cos, rope_sin, .. } = d;
    let q_buf = q.expect("q");
    let ks = k_stage.expect("k_stage");
    let att_buf = att.expect("att");
    let scores_buf = scores.expect("scores");
    let cos = rope_cos.expect("rope cos");
    let sin = rope_sin.expect("rope sin");
    k.matmul3(
        &gqa.wq,
        &wq_buf,
        &gqa.wk,
        &wk_buf,
        gqa.wv.as_ref().unwrap(),
        &wv_buf,
        xb,
        None,
        &q_buf,
        &ks,
        0,
        &slot.val_cache[ai],
        cache_off,
        kv_half,
        None,
        None,
        None,
        n as i32,
    )
    .map_err(merr)?;
    k.rope(
        false,
        kv_half,
        &q_buf,
        &ks,
        0,
        &slot.key_cache[ai],
        cache_off,
        None,
        None,
        &cos,
        &sin,
        hd as i32,
        g.q_dim() as i32,
        kv_dim as i32,
        g.heads as i32,
        g.kv_heads as i32,
        pos as i32,
        0,
        (rope_dim / 2) as i32,
        n as i32,
    )
    .map_err(merr)?;
    k.attention(
        attn_kernel.as_ref().expect("attn kernel"),
        1,
        &q_buf,
        &slot.key_cache[ai],
        &slot.val_cache[ai],
        &att_buf,
        &scores_buf,
        g.heads as i32,
        g.kv_heads as i32,
        hd as i32,
        hd as i32,
        pos as i32,
        ctx as i32,
        g.scale,
        g.q_dim() as i32,
        kv_dim as i32,
        kv_dim as i32,
        g.q_dim() as i32,
        0,
        0.0,
        n as i32,
        AttnExtra::NONE,
    )
    .map_err(merr)?;
    project(d, arch, wo, &wo_buf, &att_buf, r, n)
}

fn hybrid_mamba2(d: &mut Dev, arch: &HybridArch, lw: &HybridLayer, l: usize, r: f32, n: usize, slot: &HybridSlot) -> Result<()> {
    let m2: &Mamba2 = arch.mamba2.as_ref().expect("m2");
    let HybridMixer::M2 { in_proj, out_proj, .. } = lw.mixer.as_ref().expect("m2 mixer") else { unreachable!() };
    let in_proj_buf = d.layers[l].in_proj.expect("in_proj");
    let conv = d.layers[l].conv.expect("conv");
    let conv_bias = d.layers[l].conv_bias.expect("conv_bias");
    let dt_bias = d.layers[l].dt_bias.expect("dt_bias");
    let a = d.layers[l].a.expect("a");
    let d_buf = d.layers[l].d_buf.expect("d");
    let norm = d.layers[l].norm.expect("norm");
    let out_proj_buf = d.layers[l].out_proj.expect("out_proj");
    let di = m2.d_inner();
    let cd = m2.conv_dim();
    let pw = m2.proj_dim();
    {
        let Dev { k, xb, proj, conv_buf, y, .. } = d;
        k.matmul(in_proj, &in_proj_buf, xb, 0, proj, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
        k.m2_conv(proj, &conv, &conv_bias, slot.conv_state[l].as_ref().unwrap(), conv_buf, cd as i32, m2.conv_kernel as i32, pw as i32, di as i32, n as i32).map_err(merr)?;
        k.m2_scan(conv_buf, proj, &dt_bias, &a, &d_buf, slot.ssm_state[l].as_ref().unwrap(), y, m2.heads as i32, m2.head_dim as i32, m2.groups as i32, m2.state as i32, pw as i32, (di + cd) as i32, cd as i32, di as i32, m2.dt_min, m2.dt_max, n as i32).map_err(merr)?;
        k.m2_gnorm(y, proj, &norm, di as i32, (di / m2.norm_groups) as i32, pw as i32, m2.norm_eps, n as i32).map_err(merr)?;
    }
    let y = d.y;
    project(d, arch, out_proj, &out_proj_buf, &y, r, n)
}

fn hybrid_mamba1(d: &mut Dev, arch: &HybridArch, lw: &HybridLayer, l: usize, r: f32, n: usize, slot: &HybridSlot) -> Result<()> {
    let m1: &Mamba1 = arch.mamba1.as_ref().expect("m1");
    let HybridMixer::M1 { in_proj, x_proj, out_proj, .. } = lw.mixer.as_ref().expect("m1 mixer") else { unreachable!() };
    let in_proj_buf = d.layers[l].in_proj.expect("in_proj");
    let conv = d.layers[l].conv.expect("conv");
    let conv_bias = d.layers[l].conv_bias.expect("conv_bias");
    let x_proj_buf = d.layers[l].x_proj.expect("x_proj");
    let dt_proj = d.layers[l].dt_proj.expect("dt_proj");
    let dt_bias = d.layers[l].dt_bias.expect("dt_bias");
    let a = d.layers[l].a.expect("a");
    let d_buf = d.layers[l].d_buf.expect("d");
    let norms3 = d.layers[l].norms3.expect("norms3");
    let out_proj_buf = d.layers[l].out_proj.expect("out_proj");
    let di = m1.d_inner;
    {
        let Dev { k, xb, proj, conv_buf, dbc, y, .. } = d;
        k.matmul(in_proj, &in_proj_buf, xb, 0, proj, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
        k.mamba_conv(proj, &conv, &conv_bias, slot.conv_state[l].as_ref().unwrap(), conv_buf, di as i32, m1.conv_kernel as i32, n as i32).map_err(merr)?;
        let dbc = dbc.as_ref().expect("dbc");
        k.matmul(x_proj, &x_proj_buf, conv_buf, 0, dbc, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
        k.rms3(dbc, &norms3, m1.dt_rank as i32, m1.state as i32, m1.norm_eps, n as i32).map_err(merr)?;
        k.mamba_scan(conv_buf, proj, dbc, &dt_proj, &dt_bias, &a, &d_buf, slot.ssm_state[l].as_ref().unwrap(), y, di as i32, m1.state as i32, m1.dt_rank as i32, n as i32).map_err(merr)?;
    }
    let y = d.y;
    project(d, arch, out_proj, &out_proj_buf, &y, r, n)
}

fn hybrid_ffn(d: &mut Dev, arch: &HybridArch, lw: &HybridLayer, l: usize, spec: &HybridLayerSpec, n: usize) -> Result<()> {
    let dim = arch.core.dim;
    let direct = spec.residual == 1.0;
    if !direct {
        d.k.vec_zero(&d.ffn_out, (n * dim) as i32).map_err(merr)?;
    }
    match &lw.mlp {
        None => {}
        Some(MlpWeights::Dense(dw)) => {
            let Mlp::Dense(ds) = spec.ffn.as_ref().expect("ffn spec") else { unreachable!() };
            let gate_up = d.layers[l].gate_up.expect("gate_up");
            let down_buf = d.layers[l].down.expect("down");
            let dst = if direct { d.x } else { d.ffn_out };
            {
                let Dev { k, xb, hidden, .. } = d;
                if ds.act == Activation::Relu2 {
                    k.matmul(&dw.gate_up, &gate_up, xb, 0, hidden, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
                    k.relu2(hidden, hidden, (n * ds.hidden) as i32).map_err(merr)?;
                } else {
                    k.swiglu(&dw.gate_up, &gate_up, xb, None, hidden, false, n as i32).map_err(merr)?;
                }
                k.matmul(&dw.down, &down_buf, hidden, 0, &dst, 0, n as i32, true, None, 0.0, None).map_err(merr)?;
            }
            if !direct {
                d.k.vec_axpy(&d.ffn_out, &d.x, (n * dim) as i32, spec.residual).map_err(merr)?;
            }
        }
        Some(MlpWeights::Moe(mw)) => {
            let Mlp::Moe(ms) = spec.ffn.as_ref().expect("ffn spec") else { unreachable!() };
            hybrid_moe(d, arch, lw, l, ms, mw, direct, n)?;
            if !direct {
                d.k.vec_axpy(&d.ffn_out, &d.x, (n * dim) as i32, spec.residual).map_err(merr)?;
            }
        }
    }
    Ok(())
}

fn hybrid_moe(d: &mut Dev, arch: &HybridArch, _lw: &HybridLayer, l: usize, spec: &jllm_model::mlp::Moe, m: &jllm_model::weights::MoeWeights, direct: bool, n: usize) -> Result<()> {
    let dim = arch.core.dim;
    let router = d.layers[l].router.expect("router");
    let router_bias = d.layers[l].router_bias;
    let exp_gate_up = d.layers[l].exp_gate_up.expect("exp_gate_up");
    let exp_down = d.layers[l].exp_down.expect("exp_down");
    let shared_gate_up = d.layers[l].shared_gate_up;
    let shared_down = d.layers[l].shared_down;
    let dst = if direct { d.x } else { d.ffn_out };
    let assign = d.assign.expect("assign");
    let rw = d.route_weight.expect("route_weight");
    match &spec.router {
        Router::TopLogits { sigmoid, .. } => {
            let sigmoid = *sigmoid;
            d.k.router_ds(
                &d.xb,
                &router,
                &assign,
                &rw,
                router_bias.as_ref(),
                spec.experts as i32,
                dim as i32,
                spec.top_k as i32,
                !sigmoid,
                1,
                1,
                sigmoid,
                if router_bias.is_some() { 3 } else { 0 },
                false,
                1.0,
                None,
                None,
                None,
                n as i32,
            )
            .map_err(merr)?;
        }
        _ => {
            d.k.router(&d.xb, &router, &assign, &rw, spec.experts as i32, dim as i32, spec.top_k as i32, spec.norm_top_k, None, None, None, n as i32).map_err(merr)?;
        }
    }
    if d.k.moe_grouped_fits(n as i32) {
        let order = d.moe_order.expect("order");
        let tiles = d.moe_tiles.expect("tiles");
        let hidden = d.moe_hidden.expect("moe hidden");
        let out = d.moe_out.expect("moe out");
        d.k.moe_grouped(
            &m.exp_gate_up,
            &exp_gate_up,
            &m.exp_down,
            &exp_down,
            &d.xb,
            &assign,
            &rw,
            &order,
            &tiles,
            &hidden,
            &out,
            &dst,
            spec.experts as i32,
            spec.moe_dim as i32,
            dim as i32,
            spec.top_k as i32,
            n as i32,
            &MoeMath::NONE,
        )
        .map_err(merr)?;
    } else {
        let hidden = d.moe_hidden.expect("moe hidden");
        d.k.moe_up(&m.exp_gate_up, &exp_gate_up, &d.xb, &assign, &hidden, spec.moe_dim as i32, spec.top_k as i32, n as i32, &MoeMath::NONE, None).map_err(merr)?;
        d.k.moe_down(&m.exp_down, &exp_down, &hidden, &assign, &rw, &dst, dim as i32, spec.top_k as i32, n as i32, &MoeMath::NONE).map_err(merr)?;
    }
    if let Some(shared) = &m.shared {
        let hidden = d.hidden;
        d.k.swiglu(&shared.gate_up, &shared_gate_up.expect("shared gate_up"), &d.xb, None, &hidden, false, n as i32).map_err(merr)?;
        d.k.matmul(&shared.down, &shared_down.expect("shared down"), &hidden, 0, &dst, 0, n as i32, true, None, 0.0, None).map_err(merr)?;
    }
    Ok(())
}

impl SlotState for HybridSlot {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}
