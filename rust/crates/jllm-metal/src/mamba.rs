//! Port of `metal/MambaMetalBackend.java`: Mamba (v1) forward pass on the GPU.
//!
//! Per layer: RMSNorm, `in_proj`, `mamba_conv`, `x_proj`, `mamba_scan`, `out_proj` (quantized matmul, rmsnorm and the
//! Mamba kernels of [`crate::kernels::MetalKernels`]). The recurrent states live in per-slot buffers (created zeroed;
//! `pos == 0` resets them and every later pass must continue at the state's position).
#![forbid(unsafe_code)]

use crate::constants::{MAMBA_MAX_CONV, MAMBA_MAX_STATE};
use crate::device::MetalError;
use crate::kernels::{KernelConfig, MetalKernels};
use crate::tuner::{Tuner, TunerConfig};
use crate::metal::{Buffer, OpenOptions};
use jllm_base::{Error, Result};
use jllm_model::backend::{Model, SlotState};
use jllm_model::mamba::MambaArch;
use jllm_model::model_weights::ModelWeights;
use jllm_model::weights::LayerWeights;
use std::sync::{Arc, Mutex};

fn merr(e: MetalError) -> Error {
    Error::other(e)
}

struct LayerBufs {
    norm: Buffer,
    in_proj: Buffer,
    conv: Buffer,
    conv_bias: Buffer,
    x_proj: Buffer,
    dt_proj: Buffer,
    dt_bias: Buffer,
    a: Buffer,
    d: Buffer,
    out_proj: Buffer,
}

/// Shared device buffers of one Mamba model.
struct Dev {
    k: MetalKernels,
    lm_head_q: Buffer,
    layers: Vec<LayerBufs>,
    final_norm: Buffer,
    x: Buffer,
    xb: Buffer,
    xz: Buffer,
    xc: Buffer,
    dbc: Buffer,
    y: Buffer,
    logits_buf: Buffer,
}

/// Mamba (v1) backend on Metal. One model owns the device context and the weights; every slot owns its recurrent
/// state (`conv_state` and `ssm_state` per layer, plus the position the state holds).
pub struct MambaMetalBackend {
    weights: Arc<ModelWeights>,
    m: MambaArch,
    ctx: usize,
    max_batch: usize,
    dev: Mutex<Dev>,
    name: String,
}

/// One conversation's recurrent state of [`MambaMetalBackend`].
pub struct MambaSlot {
    conv_state: Vec<Buffer>,
    ssm_state: Vec<Buffer>,
    state_pos: usize,
}

impl MambaMetalBackend {
    /// Java `new MambaMetalBackend(w, ctx, maxBatch, metalLib)`. `open` selects the emulator or the real GPU; the kernel
    /// configuration is the default (Mamba's kernels have no replay / flash choices).
    pub fn new(weights: Arc<ModelWeights>, ctx: usize, max_batch: usize, open: &OpenOptions) -> Result<MambaMetalBackend> {
        MambaMetalBackend::with_config(weights, ctx, max_batch, open, KernelConfig::default())
    }

    pub fn with_config(weights: Arc<ModelWeights>, ctx: usize, max_batch: usize, open: &OpenOptions, cfg: KernelConfig) -> Result<MambaMetalBackend> {
        let m = match &weights.arch {
            jllm_model::arch::Architecture::Mamba(m) => m.clone(),
            other => return Err(Error::invalid(format!("Metal Mamba backend needs a Mamba model, got {other}"))),
        };
        if ctx == 0 || max_batch == 0 {
            return Err(Error::invalid("ctx and max_batch must be positive"));
        }
        if m.d_state > MAMBA_MAX_STATE as usize {
            return Err(Error::invalid(format!(
                "Metal Mamba scan supports state_size <= {MAMBA_MAX_STATE}, got {}",
                m.d_state
            )));
        }
        if m.d_conv > MAMBA_MAX_CONV as usize {
            return Err(Error::invalid(format!(
                "Metal Mamba conv supports conv_kernel <= {MAMBA_MAX_CONV}, got {}",
                m.d_conv
            )));
        }
        let c = &m.core;
        let metal = crate::metal::Metal::create_kernels(open).map_err(merr)?;
        let mut k = MetalKernels::new(metal, c.norm_eps, cfg).map_err(merr)?;
        let embed_q = k.wrap(weights.embed.data()).map_err(merr)?;
        let lm_head_q = if same_tensor(&weights.lm_head, &weights.embed) {
            embed_q
        } else {
            k.wrap(weights.lm_head.data()).map_err(merr)?
        };
        let di = m.d_inner;
        Tuner::new(Tuner::default_cache_path(), TunerConfig::default())
            .prefill_matmuls(&mut k, &weights)
            .map_err(merr)?;
        let mut layers = Vec::with_capacity(c.layers);
        for l in 0..c.layers {
            let lw = match &weights.layers[l] {
                jllm_model::weights::LayerWeights::Mamba(lw) => lw,
                _ => return Err(Error::invalid("weights layer is not Mamba")),
            };
            layers.push(LayerBufs {
                norm: k.upload(&lw.norm).map_err(merr)?,
                in_proj: k.wrap(lw.in_proj.data()).map_err(merr)?,
                conv: k.upload(&lw.conv).map_err(merr)?,
                conv_bias: k.upload(&lw.conv_bias).map_err(merr)?,
                x_proj: k.wrap(lw.x_proj.data()).map_err(merr)?,
                dt_proj: k.upload(&lw.dt_proj).map_err(merr)?,
                dt_bias: k.upload(&lw.dt_bias).map_err(merr)?,
                a: k.upload(&lw.a).map_err(merr)?,
                d: k.upload(&lw.d).map_err(merr)?,
                out_proj: k.wrap(lw.out_proj.data()).map_err(merr)?,
            });
        }
        let final_norm = k.upload(&weights.final_norm).map_err(merr)?;
        let x = k.scratch((max_batch * c.dim * 4) as u64).map_err(merr)?;
        let xb = k.scratch((max_batch * c.dim * 4) as u64).map_err(merr)?;
        let xz = k.scratch((max_batch * 2 * di * 4) as u64).map_err(merr)?;
        let xc = k.scratch((max_batch * di * 4) as u64).map_err(merr)?;
        let dbc = k.scratch((max_batch * (m.dt_rank + 2 * m.d_state) * 4) as u64).map_err(merr)?;
        let y = k.scratch((max_batch * di * 4) as u64).map_err(merr)?;
        let logits_buf = k.scratch((weights.lm_head.rows() * 4) as u64).map_err(merr)?;
        let name = format!("metal mamba ({})", k.metal.device_name());
        let ws = k.metal.recommended_working_set();
        if weights.byte_size() > ws {
            eprintln!(
                "warning: the GPU holds {:.1} GB (this model {:.1} GB), more than Metal's recommended working set ({:.1} GB); expect paging",
                weights.byte_size() as f64 / 1e9,
                weights.byte_size() as f64 / 1e9,
                ws as f64 / 1e9
            );
        }
        Ok(MambaMetalBackend {
            weights,
            m,
            ctx,
            max_batch,
            dev: Mutex::new(Dev {
                k,
                lm_head_q,
                layers,
                final_norm,
                x,
                xb,
                xz,
                xc,
                dbc,
                y,
                logits_buf,
            }),
            name,
        })
    }

    pub fn weights(&self) -> &Arc<ModelWeights> {
        &self.weights
    }

    /// Selects the concurrent compute encoder (`-Djllm.metal.concurrent`), as Java `concurrent`.
    pub fn concurrent(&self, on: bool) {
        let mode = if on {
            crate::kernels::concurrent_mode("true").unwrap_or(0)
        } else {
            0
        };
        let mut d = self.dev.lock().unwrap_or_else(|e| e.into_inner());
        let _ = d.k.concurrent(mode);
    }

    /// Memory barriers the concurrent encoder has inserted so far.
    pub fn barriers(&self) -> i64 {
        self.dev.lock().unwrap_or_else(|e| e.into_inner()).k.metal.barriers()
    }

    pub fn d_inner(&self) -> usize {
        self.m.d_inner
    }

    pub fn d_state(&self) -> usize {
        self.m.d_state
    }

    pub fn d_conv(&self) -> usize {
        self.m.d_conv
    }
}

fn same_tensor(a: &jllm_formats::QTensor, b: &jllm_formats::QTensor) -> bool {
    a.data().as_slice().as_ptr() == b.data().as_slice().as_ptr() && a.rows() == b.rows() && a.cols() == b.cols()
}

impl Model for MambaMetalBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn context_length(&self) -> usize {
        self.ctx
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn thermal_state(&self) -> i32 {
        self.dev.lock().unwrap_or_else(|e| e.into_inner()).k.metal.thermal_state()
    }

    /// The recurrent state cannot be rewound to an earlier position.
    fn supports_prefix_reuse(&self) -> bool {
        false
    }

    fn new_slot(&self) -> Result<Box<dyn SlotState>> {
        let mut d = self.dev.lock().unwrap_or_else(|e| e.into_inner());
        let c = &self.m.core;
        let mut conv_state = Vec::with_capacity(c.layers);
        let mut ssm_state = Vec::with_capacity(c.layers);
        for _ in 0..c.layers {
            conv_state.push(
                d.k.metal
                    .new_buffer((self.m.d_inner * (self.m.d_conv - 1) * 4) as u64)
                    .map_err(merr)?,
            );
            ssm_state.push(
                d.k.metal
                    .new_buffer((self.m.d_inner * self.m.d_state * 4) as u64)
                    .map_err(merr)?,
            );
        }
        Ok(Box::new(MambaSlot { conv_state, ssm_state, state_pos: 0 }))
    }

    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        let n = tokens.len();
        if n == 0 || n > self.max_batch || pos + n > self.ctx {
            return Err(Error::invalid(format!("bad forward(n={n}, pos={pos})")));
        }
        let slot = slot
            .as_any_mut()
            .downcast_mut::<MambaSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Mamba Metal slot"))?;
        let mut d = self.dev.lock().unwrap_or_else(|e| e.into_inner());
        if pos == 0 {
            let conv_len = self.m.d_inner * (self.m.d_conv - 1) * 4;
            let ssm_len = self.m.d_inner * self.m.d_state * 4;
            let zeros_conv = vec![0u8; conv_len];
            let zeros_ssm = vec![0u8; ssm_len];
            for l in 0..self.m.core.layers {
                slot.conv_state[l].write_bytes(0, &zeros_conv);
                slot.ssm_state[l].write_bytes(0, &zeros_ssm);
            }
        } else if pos != slot.state_pos {
            return Err(Error::invalid(format!(
                "Mamba state holds {} tokens, cannot continue at {pos}",
                slot.state_pos
            )));
        }
        slot.state_pos = usize::MAX;
        let dim = self.m.core.dim;
        let mut row = vec![0f32; dim];
        for (t, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.weights.embed.rows() {
                return Err(Error::invalid(format!("token {tok} is outside the vocabulary")));
            }
            self.weights.embed.dequantize_row(tok as usize, &mut row);
            d.x.write_f32(t * dim, &row);
        }
        d.k.begin().map_err(merr)?;
        let mut committed = false;
        let result = (|| -> Result<()> {
            let Dev { k, layers, final_norm, x, xb, xz, xc, dbc, y, logits_buf, lm_head_q, .. } = &mut *d;
            for (l, lb) in layers.iter().enumerate().take(self.m.core.layers) {
                let lw = match &self.weights.layers[l] {
                    LayerWeights::Mamba(lw) => lw,
                    _ => unreachable!(),
                };
                k.rmsnorm(x, 0, &lb.norm, xb, n as i32, dim as i32).map_err(merr)?;
                k.matmul(&lw.in_proj, &lb.in_proj, xb, 0, xz, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
                k.mamba_conv(xz, &lb.conv, &lb.conv_bias, &slot.conv_state[l], xc, self.m.d_inner as i32, self.m.d_conv as i32, n as i32).map_err(merr)?;
                k.matmul(&lw.x_proj, &lb.x_proj, xc, 0, dbc, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
                k.mamba_scan(xc, xz, dbc, &lb.dt_proj, &lb.dt_bias, &lb.a, &lb.d, &slot.ssm_state[l], y, self.m.d_inner as i32, self.m.d_state as i32, self.m.dt_rank as i32, n as i32).map_err(merr)?;
                k.matmul(&lw.out_proj, &lb.out_proj, y, 0, x, 0, n as i32, true, None, 0.0, None).map_err(merr)?;
                if k.cfg.commit_layers > 0 && (l + 1) % k.cfg.commit_layers as usize == 0 && l + 1 < self.m.core.layers {
                    k.commit().map_err(merr)?;
                }
            }
            if logits.is_some() {
                k.rmsnorm(x, ((n - 1) * dim * 4) as u64, final_norm, xb, 1, dim as i32).map_err(merr)?;
                k.matmul(&self.weights.lm_head, lm_head_q, xb, 0, logits_buf, 0, 1, false, None, 0.0, None).map_err(merr)?;
            }
            k.commit_and_wait().map_err(merr)?;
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
        }
        drop(d);
        slot.state_pos = pos + n;
        Ok(())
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
