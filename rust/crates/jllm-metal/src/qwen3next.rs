//! Port of `metal/Qwen3NextMetalBackend.java`: Qwen3-Next forward pass on the GPU (`docs/14.14`).
//!
//! The state contract is `Qwen3NextCpuBackend`'s: `pos == 0` resets the DeltaNet states, the state cannot be rewound
//! except through one saved checkpoint (the first token of a two-token verification pass), and save / load / copy are
//! the KV rows of the full-attention layers followed by the conv and recurrent states of the DeltaNet layers.
//!
//! Per layer: a Gated DeltaNet (`gdn_conv`, `gdn_rule`, `gdn_norm_gate`), gated full attention (`matmul3`, the per-head
//! q / k norms with the plain `rmsnorm` kernel, `rope` on the rotary slice, `sigmoid_mul`) or the dense / mixture-of-
//! experts MLP with a gated shared expert. Only full-attention layers hold KV buffers; the DeltaNet states live in
//! per-slot zero-initialised buffers. The optional multi-token-prediction head has one extra KV slot and runs through
//! [`jllm_model::mtp_feeder::MtpFeeder`].
#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

use crate::constants::ATT_TILE;
use crate::device::MetalError;
use crate::kernels::{
    GDN_MAX_CONV, GDN_MAX_KEY_DIM, KernelConfig, MetalKernels, MoeMath,
};
use crate::metal::{Buffer, OpenOptions};
use jllm_base::{Error, Result};
use jllm_kv::KvDtype;
use jllm_model::backend::{Model, SlotState};
use jllm_model::mlp::{Mlp, Moe};
use jllm_model::model_weights::ModelWeights;
use jllm_model::mtp_feeder::{Head, MtpFeeder};
use jllm_model::qwen3next::Qwen3NextArch;
use jllm_model::rope::{Rope, RopePositions};
use jllm_model::weights::{DeltaNetWeights, GqaWeights, MlpWeights, Qwen3NextLayer, Qwen3NextMixer, Qwen3NextMtp};
use std::io::{Read, Write};
use std::sync::{Arc, Mutex};

fn merr(e: MetalError) -> Error {
    Error::other(e)
}

fn read_exact_state(input: &mut dyn Read, buf: &mut [u8]) -> Result<()> {
    input.read_exact(buf).map_err(|e| {
        if e.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::Io(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "saved Qwen3-Next state is truncated"))
        } else {
            Error::Io(e)
        }
    })
}

#[derive(Clone, Copy)]
struct LayerBufs {
    attn_norm: Buffer,
    ffn_norm: Buffer,
    in_proj: Option<Buffer>,
    in_proj_z: Option<Buffer>,
    in_proj_ba: Option<Buffer>,
    conv: Option<Buffer>,
    a: Option<Buffer>,
    dt_bias: Option<Buffer>,
    gdn_norm: Option<Buffer>,
    out_proj: Option<Buffer>,
    wq: Option<Buffer>,
    wk: Option<Buffer>,
    wv: Option<Buffer>,
    w_gate: Option<Buffer>,
    wo: Option<Buffer>,
    q_norm: Option<Buffer>,
    k_norm: Option<Buffer>,
    gate_up: Option<Buffer>,
    down: Option<Buffer>,
    router: Option<Buffer>,
    exp_gate_up: Option<Buffer>,
    exp_down: Option<Buffer>,
    shared_gate: Option<Buffer>,
}

struct Dev {
    k: MetalKernels,
    lm_head_q: Buffer,
    final_norm: Buffer,
    rope_cos: Buffer,
    rope_sin: Buffer,
    layers: Vec<LayerBufs>,
    mtp_bufs: Option<LayerBufs>,
    eh_buf: Option<Buffer>,
    head_buf: Option<Buffer>,
    head_norm: Option<Buffer>,
    mtp_in: Option<Buffer>,
    x: Buffer,
    xb: Buffer,
    proj: Buffer,
    proj_z: Option<Buffer>,
    proj_ba: Option<Buffer>,
    qkv: Buffer,
    o: Buffer,
    q: Buffer,
    gate: Buffer,
    k_stage: Buffer,
    att: Buffer,
    scores: Buffer,
    hidden: Buffer,
    shared_out: Option<Buffer>,
    assign: Option<Buffer>,
    route_weight: Option<Buffer>,
    moe_hidden: Option<Buffer>,
    moe_order: Option<Buffer>,
    moe_tiles: Option<Buffer>,
    moe_out: Option<Buffer>,
    logits_buf: Buffer,
}

/// One conversation's state of [`Qwen3NextMetalBackend`].
pub struct Qwen3NextSlot {
    key_cache: Vec<Buffer>,
    val_cache: Vec<Buffer>,
    conv_state: Vec<Buffer>,
    state: Vec<Buffer>,
    state_pos: usize,
    feeder: Option<MtpFeeder>,
    hid: Vec<f32>,
    logits_all: Option<(Buffer, usize)>,
    ck_conv: Option<Vec<Buffer>>,
    ck_state: Option<Vec<Buffer>>,
    armed: bool,
    captured: bool,
    captured_pos: usize,
    rope_custom_from: Option<usize>,
}

/// Qwen3-Next on Metal. The model owns the device context, weights and scratch; each slot owns its KV rows, DeltaNet
/// conv / recurrent states, the MTP feeder and one checkpoint.
pub struct Qwen3NextMetalBackend {
    weights: Arc<ModelWeights>,
    arch: Qwen3NextArch,
    ctx: usize,
    max_batch: usize,
    kv_half: bool,
    attn_kernel: String,
    rope_dim: usize,
    state_format: String,
    dev: Mutex<Dev>,
    name: String,
}

fn build_layer_bufs(k: &mut MetalKernels, layer: &Qwen3NextLayer) -> Result<LayerBufs> {
    let mut b = LayerBufs {
        attn_norm: k.upload(&layer.attn_norm).map_err(merr)?,
        ffn_norm: k.upload(&layer.ffn_norm).map_err(merr)?,
        in_proj: None,
        in_proj_z: None,
        in_proj_ba: None,
        conv: None,
        a: None,
        dt_bias: None,
        gdn_norm: None,
        out_proj: None,
        wq: None,
        wk: None,
        wv: None,
        w_gate: None,
        wo: None,
        q_norm: None,
        k_norm: None,
        gate_up: None,
        down: None,
        router: None,
        exp_gate_up: None,
        exp_down: None,
        shared_gate: None,
    };
    match &layer.mixer {
        Qwen3NextMixer::DeltaNet(d) => {
            b.in_proj = Some(k.wrap(d.in_proj.data()).map_err(merr)?);
            if let Some(z) = &d.z {
                b.in_proj_z = Some(k.wrap(z.data()).map_err(merr)?);
            }
            if let Some(ba) = &d.ba {
                b.in_proj_ba = Some(k.wrap(ba.data()).map_err(merr)?);
            }
            b.conv = Some(k.upload(&d.conv).map_err(merr)?);
            b.a = Some(k.upload(&d.a).map_err(merr)?);
            b.dt_bias = Some(k.upload(&d.dt_bias).map_err(merr)?);
            b.gdn_norm = Some(k.upload(&d.norm).map_err(merr)?);
            b.out_proj = Some(k.wrap(d.out_proj.data()).map_err(merr)?);
        }
        Qwen3NextMixer::GatedAttention { gqa, gate, wo } => {
            b.wq = Some(k.wrap(gqa.wq.data()).map_err(merr)?);
            b.wk = Some(k.wrap(gqa.wk.data()).map_err(merr)?);
            b.wv = Some(k.wrap(gqa.wv.as_ref().expect("v").data()).map_err(merr)?);
            b.w_gate = Some(k.wrap(gate.data()).map_err(merr)?);
            b.wo = Some(k.wrap(wo.data()).map_err(merr)?);
            b.q_norm = Some(k.upload(gqa.q_norm.as_ref().expect("q_norm")).map_err(merr)?);
            b.k_norm = Some(k.upload(gqa.k_norm.as_ref().expect("k_norm")).map_err(merr)?);
        }
    }
    match &layer.mlp {
        MlpWeights::Dense(d) => {
            b.gate_up = Some(k.wrap(d.gate_up.data()).map_err(merr)?);
            b.down = Some(k.wrap(d.down.data()).map_err(merr)?);
        }
        MlpWeights::Moe(m) => {
            b.router = Some(k.upload(&m.router).map_err(merr)?);
            b.exp_gate_up = Some(k.wrap(m.exp_gate_up.data()).map_err(merr)?);
            b.exp_down = Some(k.wrap(m.exp_down.data()).map_err(merr)?);
            if let Some(sh) = &m.shared {
                b.gate_up = Some(k.wrap(sh.gate_up.data()).map_err(merr)?);
                b.down = Some(k.wrap(sh.down.data()).map_err(merr)?);
            }
            b.shared_gate = Some(k.upload(layer.shared_gate.as_ref().expect("shared_gate")).map_err(merr)?);
        }
    }
    Ok(b)
}

fn same_tensor(a: &jllm_formats::QTensor, b: &jllm_formats::QTensor) -> bool {
    a.data().as_slice().as_ptr() == b.data().as_slice().as_ptr() && a.rows() == b.rows() && a.cols() == b.cols()
}

impl Qwen3NextMetalBackend {
    /// Java `new Qwen3NextMetalBackend(w, ctx, maxBatch, metalLib, kvDtype)`.
    pub fn new(weights: Arc<ModelWeights>, ctx: usize, max_batch: usize, open: &OpenOptions, kv_dtype: KvDtype) -> Result<Qwen3NextMetalBackend> {
        Qwen3NextMetalBackend::with_config(weights, ctx, max_batch, open, kv_dtype, KernelConfig::default())
    }

    pub fn with_config(
        weights: Arc<ModelWeights>,
        ctx: usize,
        max_batch: usize,
        open: &OpenOptions,
        mut kv_dtype: KvDtype,
        cfg: KernelConfig,
    ) -> Result<Qwen3NextMetalBackend> {
        let arch = match &weights.arch {
            jllm_model::arch::Architecture::Qwen3Next(q) => q.clone(),
            other => return Err(Error::invalid(format!("Metal Qwen3-Next backend needs a Qwen3-Next model, got {other}"))),
        };
        let c = &arch.core;
        if ctx == 0 || max_batch == 0 {
            return Err(Error::invalid("ctx and max_batch must be positive"));
        }
        if matches!(kv_dtype, KvDtype::Q8 | KvDtype::Q4) {
            eprintln!("note: the Metal Qwen3-Next backend has no {kv_dtype} KV cache, using f16");
            kv_dtype = KvDtype::F16;
        }
        let kv_half = kv_dtype == KvDtype::F16;
        let g = &arch.attention;
        let hd = g.head_dim;
        if hd % 32 != 0 || hd > 256 {
            return Err(Error::invalid(format!("Metal backend needs head_dim a multiple of 32 and <= 256, got {hd}")));
        }
        let dn = &arch.delta_net;
        if dn.key_dim % 32 != 0 || dn.key_dim > GDN_MAX_KEY_DIM as usize {
            return Err(Error::invalid(format!(
                "Metal Gated DeltaNet needs linear_key_head_dim a multiple of 32 and <= {GDN_MAX_KEY_DIM}, got {}",
                dn.key_dim
            )));
        }
        if dn.conv_kernel > GDN_MAX_CONV as usize {
            return Err(Error::invalid(format!(
                "Metal Gated DeltaNet supports linear_conv_kernel_dim <= {GDN_MAX_CONV}, got {}",
                dn.conv_kernel
            )));
        }
        if arch.max_experts() > crate::constants::MAX_EXPERTS as usize {
            return Err(Error::invalid(format!(
                "Metal router kernel supports at most {} experts",
                crate::constants::MAX_EXPERTS
            )));
        }
        let metal = crate::metal::Metal::create_kernels(open).map_err(merr)?;
        let mut k = MetalKernels::new(metal, c.norm_eps, cfg).map_err(merr)?;
        let vh = if kv_half { "_h" } else { "" };
        let attn_kernel = if matches!(hd, 64 | 128 | 256) {
            format!("attention_g1_d{hd}{vh}")
        } else {
            format!("attention{vh}")
        };
        let embed_q = k.wrap(weights.embed.data()).map_err(merr)?;
        let lm_head_q = if same_tensor(&weights.lm_head, &weights.embed) {
            embed_q
        } else {
            k.wrap(weights.lm_head.data()).map_err(merr)?
        };
        let final_norm = k.upload(&weights.final_norm).map_err(merr)?;
        let rope = Rope::new(&arch.rope, ctx);
        let rope_cos = k.upload(&rope.cos).map_err(merr)?;
        let rope_sin = k.upload(&rope.sin).map_err(merr)?;
        let layers = (0..c.layers)
            .map(|l| build_layer_bufs(&mut k, weights.qwen3_next_layer(l)))
            .collect::<Result<Vec<_>>>()?;
        let mut split_proj = false;
        for l in 0..c.layers {
            if let Qwen3NextMixer::DeltaNet(d) = &weights.qwen3_next_layer(l).mixer
                && d.split()
            {
                split_proj = true;
            }
        }
        let mut mtp_bufs = None;
        let mut eh_buf = None;
        let mut head_buf = None;
        let mut head_norm = None;
        let mut mtp_in = None;
        if let Some(mtp) = weights.mtp.as_ref() {
            mtp_bufs = Some(build_layer_bufs(&mut k, &mtp.layer)?);
            eh_buf = Some(k.wrap(mtp.eh_proj.data()).map_err(merr)?);
            head_buf = Some(if same_tensor(&mtp.head, &weights.lm_head) {
                lm_head_q
            } else {
                k.wrap(mtp.head.data()).map_err(merr)?
            });
            head_norm = Some(k.upload(&mtp.head_norm).map_err(merr)?);
            mtp_in = Some(k.scratch((max_batch * 2 * c.dim * 4) as u64).map_err(merr)?);
        }
        let dim = c.dim;
        let x = k.scratch((max_batch * dim * 4) as u64).map_err(merr)?;
        let xb = k.scratch((max_batch * dim * 4) as u64).map_err(merr)?;
        let proj = k.scratch((max_batch * dn.proj_dim() * 4) as u64).map_err(merr)?;
        let proj_z = if split_proj {
            Some(k.scratch((max_batch * dn.value_width() * 4) as u64).map_err(merr)?)
        } else {
            None
        };
        let proj_ba = if split_proj {
            Some(k.scratch((max_batch * 2 * dn.value_heads * 4) as u64).map_err(merr)?)
        } else {
            None
        };
        let qkv = k.scratch((max_batch * dn.conv_dim() * 4) as u64).map_err(merr)?;
        let o = k.scratch((max_batch * dn.value_width() * 4) as u64).map_err(merr)?;
        let q = k.scratch((max_batch * g.q_dim() * 4) as u64).map_err(merr)?;
        let gate = k.scratch((max_batch * g.q_dim() * 4) as u64).map_err(merr)?;
        let k_stage = k.scratch((max_batch * g.kv_dim() * 4) as u64).map_err(merr)?;
        let att = k.scratch((max_batch * g.q_dim() * 4) as u64).map_err(merr)?;
        let scores = k
            .scratch((ATT_TILE.min(max_batch as i32) as usize * g.heads * ctx * 4) as u64)
            .map_err(merr)?;
        let hidden = k.scratch((max_batch * arch.max_mlp_dim().max(1) * 4) as u64).map_err(merr)?;
        let mut shared_out = None;
        let mut assign = None;
        let mut route_weight = None;
        let mut moe_hidden = None;
        let mut moe_order = None;
        let mut moe_tiles = None;
        let mut moe_out = None;
        if arch.any_moe() {
            let slots = max_batch * arch.max_top_k();
            shared_out = Some(k.scratch((max_batch * dim * 4) as u64).map_err(merr)?);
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
        if ctx > c.max_positions.max(0) as usize {
            eprintln!(
                "warning: ctx {ctx} exceeds the model's max_position_embeddings ({}); RoPE positions beyond that are extrapolated and quality degrades",
                c.max_positions
            );
        }
        let ws = k.metal.recommended_working_set();
        if weights.byte_size() > ws {
            eprintln!(
                "warning: weights ({:.1} GB) exceed Metal's recommended working set ({:.1} GB); expect paging",
                weights.byte_size() as f64 / 1e9,
                ws as f64 / 1e9
            );
        }
        let kv_format = if arch.full_layers() == 0 {
            "none".to_string()
        } else {
            format!(
                "{} layers={} kvDim={} headDim={}",
                if kv_half { "f16" } else { "f32" },
                arch.full_layers(),
                g.kv_dim(),
                g.head_dim
            )
        };
        let state_format = format!(
            "qwen3next kv[{}] gdn layers={} conv={}x{} state={}x{}x{} f32",
            kv_format,
            arch.linear_layers(),
            dn.conv_dim(),
            dn.conv_kernel - 1,
            dn.value_heads,
            dn.value_dim,
            dn.key_dim
        );
        let name = format!("metal qwen3-next ({})", k.metal.device_name());
        let dev = Dev {
            k,
            lm_head_q,
            final_norm,
            rope_cos,
            rope_sin,
            layers,
            mtp_bufs,
            eh_buf,
            head_buf,
            head_norm,
            mtp_in,
            x,
            xb,
            proj,
            proj_z,
            proj_ba,
            qkv,
            o,
            q,
            gate,
            k_stage,
            att,
            scores,
            hidden,
            shared_out,
            assign,
            route_weight,
            moe_hidden,
            moe_order,
            moe_tiles,
            moe_out,
            logits_buf,
        };
        let rope_dim = arch.rope.rotary_dim;
        Ok(Qwen3NextMetalBackend {
            weights,
            arch,
            ctx,
            max_batch,
            kv_half,
            attn_kernel,
            rope_dim,
            state_format,
            dev: Mutex::new(dev),
            name,
        })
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

    fn check_positions(&self, slot: &Qwen3NextSlot, n: usize) -> Result<()> {
        if n != slot.state_pos {
            return Err(Error::invalid(format!(
                "the Qwen3-Next state holds {} tokens, not {n} (a recurrent state cannot be cut)",
                slot.state_pos
            )));
        }
        Ok(())
    }

    fn row_bytes(&self) -> usize {
        self.arch.attention.kv_dim() * if self.kv_half { 2 } else { 4 }
    }

    fn run_impl(
        &self,
        slot: &mut Qwen3NextSlot,
        tokens: Option<&[u32]>,
        embeds: Option<&[f32]>,
        n: usize,
        pos: usize,
        logits: Option<&mut [f32]>,
        stride: usize,
    ) -> Result<()> {
        if n == 0 || n > self.max_batch || pos + n > self.ctx {
            return Err(Error::invalid(format!("bad forward(n={n}, pos={pos})")));
        }
        if let Some(t) = tokens {
            if t.len() < n {
                return Err(Error::invalid(format!("tokens hold {} values, need {n}", t.len())));
            }
            for &tok in &t[..n] {
                if tok as usize >= self.weights.embed.rows() {
                    return Err(Error::invalid(format!("token {tok} is outside the vocabulary")));
                }
            }
        }
        let c = &self.arch.core;
        let dim = c.dim;
        if let Some(e) = embeds
            && e.len() < n * dim
        {
            return Err(Error::invalid(format!("embeds hold {} values, need {}", e.len(), n * dim)));
        }
        if stride > 0 && let Some(out) = &logits
            && out.len() < n * stride
        {
            return Err(Error::invalid(format!("forward_all logits need {} values, got {}", n * stride, out.len())));
        }
        let capture = slot.armed && n == 2 && stride > 0 && tokens.is_some();
        slot.armed = false;
        slot.captured = capture;
        slot.captured_pos = pos;
        let dn = &self.arch.delta_net;
        if pos == 0 {
            let zeros_conv = vec![0u8; dn.conv_state_size() * 4];
            let zeros_state = vec![0u8; dn.state_size() * 4];
            for i in 0..self.arch.linear_layers() {
                slot.conv_state[i].write_bytes(0, &zeros_conv);
                slot.state[i].write_bytes(0, &zeros_state);
            }
        } else if pos != slot.state_pos {
            return Err(Error::invalid(format!(
                "Qwen3-Next state holds {} tokens, cannot continue at {pos}",
                slot.state_pos
            )));
        }
        slot.state_pos = usize::MAX;
        let mut dev = self.dev.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(e) = embeds {
            dev.x.write_f32(0, &e[..n * dim]);
        } else if let Some(t) = tokens {
            let mut row = vec![0f32; dim];
            for (i, &tok) in t.iter().take(n).enumerate() {
                self.weights.embed.dequantize_row(tok as usize, &mut row);
                dev.x.write_f32(i * dim, &row);
            }
        }
        dev.k.begin().map_err(merr)?;
        let mut committed = false;
        let result = (|| -> Result<()> {
            for l in 0..c.layers {
                let lw = self.weights.qwen3_next_layer(l);
                let lb = dev.layers[l];
                let x = dev.x;
                let xb = dev.xb;
                dev.k.rmsnorm(&x, 0, &lb.attn_norm, &xb, n as i32, dim as i32).map_err(merr)?;
                match &lw.mixer {
                    Qwen3NextMixer::DeltaNet(d) => {
                        let li = self.arch.kind_index(l);
                        let snap_conv = if capture { slot.ck_conv.as_ref().map(|v| v[li]) } else { None };
                        let snap_state = if capture { slot.ck_state.as_ref().map(|v| v[li]) } else { None };
                        qwen_delta_net(&mut dev, &self.arch, lw, &lb, d, li, &slot.conv_state, &slot.state, n, snap_conv, snap_state)?;
                    }
                    Qwen3NextMixer::GatedAttention { gqa, gate, wo } => {
                        let fi = self.arch.kind_index(l);
                        let kc = slot.key_cache[fi];
                        let vc = slot.val_cache[fi];
                        qwen_attention(&mut dev, &self.arch, &lb, gqa, gate, wo, kc, vc, self.kv_half, &self.attn_kernel, self.rope_dim, self.ctx, n, pos)?;
                    }
                }
                let x = dev.x;
                let xb = dev.xb;
                dev.k.rmsnorm(&x, 0, &lb.ffn_norm, &xb, n as i32, dim as i32).map_err(merr)?;
                qwen_mlp(&mut dev, &self.arch, lw, &lb, &self.arch.mlps[l], n)?;
                if dev.k.cfg.commit_layers > 0 && (l + 1) % dev.k.cfg.commit_layers as usize == 0 && l + 1 < c.layers {
                    dev.k.commit().map_err(merr)?;
                }
            }
            let mtp_on = slot.feeder.as_ref().is_some_and(|f| f.enabled());
            let head_rows = self.weights.lm_head.rows();
            if stride > 0 && logits.is_some() {
                let need = n;
                if slot.logits_all.is_none_or(|(_, rows)| rows < need) {
                    let rows = need.max(4);
                    let b = dev.k.scratch((rows * head_rows * 4) as u64).map_err(merr)?;
                    slot.logits_all = Some((b, rows));
                }
                let all = slot.logits_all.unwrap().0;
                let x = dev.x;
                let xb = dev.xb;
                let fnorm = dev.final_norm;
                let lm_head_q = dev.lm_head_q;
                dev.k.rmsnorm(&x, 0, &fnorm, &xb, n as i32, dim as i32).map_err(merr)?;
                dev.k.matmul(&self.weights.lm_head, &lm_head_q, &xb, 0, &all, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
            } else if mtp_on {
                let x = dev.x;
                let xb = dev.xb;
                let fnorm = dev.final_norm;
                let lm_head_q = dev.lm_head_q;
                dev.k.rmsnorm(&x, 0, &fnorm, &xb, n as i32, dim as i32).map_err(merr)?;
                if logits.is_some() {
                    let logits_buf = dev.logits_buf;
                    dev.k.matmul(&self.weights.lm_head, &lm_head_q, &xb, ((n - 1) * dim * 4) as u64, &logits_buf, 0, 1, false, None, 0.0, None).map_err(merr)?;
                }
            } else if logits.is_some() {
                let x = dev.x;
                let xb = dev.xb;
                let logits_buf = dev.logits_buf;
                let fnorm = dev.final_norm;
                let lm_head_q = dev.lm_head_q;
                dev.k.rmsnorm(&x, ((n - 1) * dim * 4) as u64, &fnorm, &xb, 1, dim as i32).map_err(merr)?;
                dev.k.matmul(&self.weights.lm_head, &lm_head_q, &xb, 0, &logits_buf, 0, 1, false, None, 0.0, None).map_err(merr)?;
            }
            dev.k.commit_and_wait().map_err(merr)?;
            if mtp_on {
                let xb = dev.xb.read_f32(0, n * dim);
                slot.hid[..n * dim].copy_from_slice(&xb);
            }
            committed = true;
            Ok(())
        })();
        if !committed {
            dev.k.abort();
        }
        result?;
        if let Some(out) = logits {
            let head_rows = self.weights.lm_head.rows();
            if stride > 0 {
                let all = slot.logits_all.unwrap().0;
                let rows = head_rows.min(stride);
                let values = all.read_f32(0, n * head_rows);
                for i in 0..n {
                    out[i * stride..i * stride + rows].copy_from_slice(&values[i * head_rows..i * head_rows + rows]);
                }
            } else {
                let rows = head_rows.min(out.len());
                let got = dev.logits_buf.read_f32(0, rows);
                out[..rows].copy_from_slice(&got);
            }
        }
        slot.state_pos = pos + n;
        if slot.feeder.as_ref().is_some_and(|f| f.enabled()) && self.weights.mtp.is_some() {
            let last = self.arch.full_layers();
            let kc = slot.key_cache[last];
            let vc = slot.val_cache[last];
            let toks: Vec<u32> = match tokens {
                Some(t) => t[..n].to_vec(),
                None => vec![0u32; n],
            };
            let mut head = HeadCtx {
                weights: &self.weights,
                arch: &self.arch,
                kv_half: self.kv_half,
                attn_kernel: &self.attn_kernel,
                rope_dim: self.rope_dim,
                ctx: self.ctx,
                dev: &mut dev,
                kc,
                vc,
            };
            let Qwen3NextSlot { feeder, hid, .. } = slot;
            if let Some(f) = feeder.as_mut() {
                f.after_pass(&mut head, &toks, n, pos, &hid[..n * dim])?;
            }
        }
        Ok(())
    }
}

struct HeadCtx<'a> {
    weights: &'a ModelWeights,
    arch: &'a Qwen3NextArch,
    kv_half: bool,
    attn_kernel: &'a str,
    rope_dim: usize,
    ctx: usize,
    dev: &'a mut Dev,
    kc: Buffer,
    vc: Buffer,
}

impl Head for HeadCtx<'_> {
    fn rows(&mut self, tokens: &[u32], hidden: &[f32], n: usize, pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        mtp_rows(
            self.weights,
            self.arch,
            self.kv_half,
            self.attn_kernel,
            self.rope_dim,
            self.ctx,
            self.dev,
            self.kc,
            self.vc,
            tokens,
            hidden,
            n,
            pos,
            logits,
        )
    }
}

fn rmsnorm_row(input: &[f32], out: &mut [f32], gain: &[f32], eps: f32) {
    let width = input.len();
    let mut ss = 0f64;
    for v in input {
        ss += f64::from(*v) * f64::from(*v);
    }
    let inv = (1.0 / (ss / width as f64 + f64::from(eps)).sqrt()) as f32;
    for i in 0..width {
        out[i] = input[i] * inv * gain[i];
    }
}

#[allow(clippy::too_many_arguments)]
fn mtp_rows(
    weights: &ModelWeights,
    arch: &Qwen3NextArch,
    kv_half: bool,
    attn_kernel: &str,
    rope_dim: usize,
    ctx: usize,
    dev: &mut Dev,
    kc: Buffer,
    vc: Buffer,
    tokens: &[u32],
    h: &[f32],
    n: usize,
    pos: usize,
    logits: Option<&mut [f32]>,
) -> Result<()> {
    let mtp: &Qwen3NextMtp = weights.mtp.as_ref().ok_or_else(|| Error::invalid("no MTP head"))?;
    let dim = arch.core.dim;
    let mtp_in = dev.mtp_in.expect("mtp_in");
    let mut emb = vec![0f32; dim];
    let mut norm = vec![0f32; dim];
    for t in 0..n {
        if tokens[t] as usize >= mtp.embed.rows() {
            return Err(Error::invalid(format!("token {} is outside the MTP embedding", tokens[t])));
        }
        mtp.embed.dequantize_row(tokens[t] as usize, &mut emb);
        rmsnorm_row(&emb, &mut norm, &mtp.enorm, arch.core.norm_eps);
        mtp_in.write_f32(t * 2 * dim, &norm);
        rmsnorm_row(&h[t * dim..(t + 1) * dim], &mut norm, &mtp.hnorm, arch.core.norm_eps);
        mtp_in.write_f32(t * 2 * dim + dim, &norm);
    }
    let lb = dev.mtp_bufs.expect("mtp bufs");
    let x = dev.x;
    let xb = dev.xb;
    dev.k.begin().map_err(merr)?;
    let mut committed = false;
    let result = (|| -> Result<()> {
        dev.k.matmul(&mtp.eh_proj, &dev.eh_buf.expect("eh"), &mtp_in, 0, &x, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
        dev.k.rmsnorm(&x, 0, &lb.attn_norm, &xb, n as i32, dim as i32).map_err(merr)?;
        let Qwen3NextMixer::GatedAttention { gqa, gate, wo } = &mtp.layer.mixer else { unreachable!() };
        qwen_attention(dev, arch, &lb, gqa, gate, wo, kc, vc, kv_half, attn_kernel, rope_dim, ctx, n, pos)?;
        let x = dev.x;
        let xb = dev.xb;
        dev.k.rmsnorm(&x, 0, &lb.ffn_norm, &xb, n as i32, dim as i32).map_err(merr)?;
        let spec = arch.mlps.last().ok_or_else(|| Error::invalid("no MLP for the MTP layer"))?;
        qwen_mlp(dev, arch, &mtp.layer, &lb, spec, n)?;
        if logits.is_some() {
            let x = dev.x;
            let xb = dev.xb;
            let logits_buf = dev.logits_buf;
            let head_norm = dev.head_norm.expect("head_norm");
            dev.k.rmsnorm(&x, ((n - 1) * dim * 4) as u64, &head_norm, &xb, 1, dim as i32).map_err(merr)?;
            dev.k.matmul(&mtp.head, &dev.head_buf.expect("head_buf"), &xb, 0, &logits_buf, 0, 1, false, None, 0.0, None).map_err(merr)?;
        }
        dev.k.commit_and_wait().map_err(merr)?;
        committed = true;
        Ok(())
    })();
    if !committed {
        dev.k.abort();
    }
    result?;
    if let Some(out) = logits {
        let rows = mtp.head.rows().min(out.len());
        let got = dev.logits_buf.read_f32(0, rows);
        out[..rows].copy_from_slice(&got);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn qwen_delta_net(
    dev: &mut Dev,
    arch: &Qwen3NextArch,
    lw: &Qwen3NextLayer,
    lb: &LayerBufs,
    d: &DeltaNetWeights,
    li: usize,
    conv_state: &[Buffer],
    state: &[Buffer],
    n: usize,
    snap_conv: Option<Buffer>,
    snap_state: Option<Buffer>,
) -> Result<()> {
    let dn = &arch.delta_net;
    let pd = dn.proj_dim();
    let cd = dn.conv_dim();
    let xb = dev.xb;
    let proj = dev.proj;
    let pz = dev.proj_z;
    let pba = dev.proj_ba;
    let qkv = dev.qkv;
    let o = dev.o;
    let x = dev.x;
    let cs = conv_state[li];
    let st = state[li];
    let k = &mut dev.k;
    k.matmul(&d.in_proj, &lb.in_proj.expect("in_proj"), &xb, 0, &proj, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
    if d.split() {
        let pz = pz.expect("proj_z");
        let pba = pba.expect("proj_ba");
        let z = d.z.as_ref().expect("z");
        let ba = d.ba.as_ref().expect("ba");
        k.matmul(z, &lb.in_proj_z.expect("in_proj_z"), &xb, 0, &pz, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
        k.matmul(ba, &lb.in_proj_ba.expect("in_proj_ba"), &xb, 0, &pba, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
        k.gdn_conv(&proj, &lb.conv.expect("conv"), &cs, &qkv, cd as i32, dn.conv_kernel as i32, cd as i32, cd as i32, n as i32, snap_conv.as_ref(), 0).map_err(merr)?;
        k.gdn_rule(&qkv, &pba, &lb.a.expect("a"), &lb.dt_bias.expect("dt_bias"), &st, &o, dn.key_heads as i32, dn.value_heads as i32, dn.key_dim as i32, dn.value_dim as i32, cd as i32, (2 * dn.value_heads) as i32, 0, 1e-6, dn.tiled, n as i32, snap_state.as_ref(), 0).map_err(merr)?;
        k.gdn_norm_gate(&o, &pz, &lb.gdn_norm.expect("gdn_norm"), dn.value_dim as i32, dn.value_heads as i32, dn.value_width() as i32, 0, n as i32).map_err(merr)?;
    } else {
        k.gdn_conv(&proj, &lb.conv.expect("conv"), &cs, &qkv, cd as i32, dn.conv_kernel as i32, pd as i32, cd as i32, n as i32, snap_conv.as_ref(), 0).map_err(merr)?;
        k.gdn_rule(&qkv, &proj, &lb.a.expect("a"), &lb.dt_bias.expect("dt_bias"), &st, &o, dn.key_heads as i32, dn.value_heads as i32, dn.key_dim as i32, dn.value_dim as i32, cd as i32, pd as i32, (cd + dn.value_width()) as i32, 1e-6, dn.tiled, n as i32, snap_state.as_ref(), 0).map_err(merr)?;
        k.gdn_norm_gate(&o, &proj, &lb.gdn_norm.expect("gdn_norm"), dn.value_dim as i32, dn.value_heads as i32, pd as i32, cd as i32, n as i32).map_err(merr)?;
    }
    k.matmul(&d.out_proj, &lb.out_proj.expect("out_proj"), &o, 0, &x, 0, n as i32, true, None, 0.0, None).map_err(merr)?;
    let _ = lw;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn qwen_attention(
    dev: &mut Dev,
    arch: &Qwen3NextArch,
    lb: &LayerBufs,
    wg: &GqaWeights,
    gate_w: &jllm_formats::QTensor,
    wo: &jllm_formats::QTensor,
    kc: Buffer,
    vc: Buffer,
    kv_half: bool,
    attn_kernel: &str,
    rope_dim: usize,
    ctx: usize,
    n: usize,
    pos: usize,
) -> Result<()> {
    let g = &arch.attention;
    let hd = g.head_dim;
    let kv_dim = g.kv_dim();
    let cache_off = (pos * kv_dim * if kv_half { 2 } else { 4 }) as u64;
    let xb = dev.xb;
    let q = dev.q;
    let gate = dev.gate;
    let ks = dev.k_stage;
    let att = dev.att;
    let scores = dev.scores;
    let x = dev.x;
    let cos = dev.rope_cos;
    let sin = dev.rope_sin;
    let k = &mut dev.k;
    k.begin_independent();
    k.matmul3(&wg.wq, &lb.wq.expect("wq"), &wg.wk, &lb.wk.expect("wk"), wg.wv.as_ref().expect("wv"), &lb.wv.expect("wv"), &xb, None, &q, &ks, 0, &vc, cache_off, kv_half, None, None, None, n as i32).map_err(merr)?;
    k.matmul(gate_w, &lb.w_gate.expect("gate"), &xb, 0, &gate, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
    k.end_independent();
    k.begin_independent();
    k.rmsnorm(&q, 0, &lb.q_norm.expect("q_norm"), &q, (n * g.heads) as i32, hd as i32).map_err(merr)?;
    k.rmsnorm(&ks, 0, &lb.k_norm.expect("k_norm"), &ks, (n * g.kv_heads) as i32, hd as i32).map_err(merr)?;
    k.end_independent();
    k.rope(false, kv_half, &q, &ks, 0, &kc, cache_off, None, None, &cos, &sin, hd as i32, g.q_dim() as i32, kv_dim as i32, g.heads as i32, g.kv_heads as i32, pos as i32, 0, (rope_dim / 2) as i32, n as i32).map_err(merr)?;
    k.attention(attn_kernel, 1, &q, &kc, &vc, &att, &scores, g.heads as i32, g.kv_heads as i32, hd as i32, hd as i32, pos as i32, ctx as i32, g.scale, g.q_dim() as i32, kv_dim as i32, kv_dim as i32, g.q_dim() as i32, 0, 0.0, n as i32, crate::kernels::AttnExtra::NONE).map_err(merr)?;
    k.sigmoid_mul(&att, &gate, (n * g.q_dim()) as i32).map_err(merr)?;
    k.matmul(wo, &lb.wo.expect("wo"), &att, 0, &x, 0, n as i32, true, None, 0.0, None).map_err(merr)?;
    Ok(())
}

fn qwen_mlp(dev: &mut Dev, arch: &Qwen3NextArch, lw: &Qwen3NextLayer, lb: &LayerBufs, spec: &Mlp, n: usize) -> Result<()> {
    let xb = dev.xb;
    let hidden = dev.hidden;
    match (&lw.mlp, spec) {
        (MlpWeights::Dense(dw), Mlp::Dense(_)) => {
            let x = dev.x;
            let k = &mut dev.k;
            k.swiglu(&dw.gate_up, &lb.gate_up.expect("gate_up"), &xb, None, &hidden, false, n as i32).map_err(merr)?;
            k.matmul(&dw.down, &lb.down.expect("down"), &hidden, 0, &x, 0, n as i32, true, None, 0.0, None).map_err(merr)?;
        }
        (MlpWeights::Moe(mw), Mlp::Moe(ms)) => {
            qwen_moe(dev, arch, lw, lb, ms, mw, n)?;
        }
        _ => return Err(Error::invalid("Qwen3-Next MLP weights do not match config")),
    }
    Ok(())
}

fn qwen_moe(dev: &mut Dev, arch: &Qwen3NextArch, _lw: &Qwen3NextLayer, lb: &LayerBufs, spec: &Moe, m: &jllm_model::weights::MoeWeights, n: usize) -> Result<()> {
    let dim = arch.core.dim;
    let xb = dev.xb;
    let x = dev.x;
    let hidden = dev.hidden;
    let shared_out = dev.shared_out.expect("shared_out");
    let assign = dev.assign.expect("assign");
    let rw = dev.route_weight.expect("route_weight");
    let shared = m.shared.as_ref().expect("Qwen3-Next MoE shared expert");
    if dev.k.moe_grouped_fits(n as i32) {
        dev.k.router(&xb, &lb.router.expect("router"), &assign, &rw, spec.experts as i32, dim as i32, spec.top_k as i32, spec.norm_top_k, None, None, None, n as i32).map_err(merr)?;
        let order = dev.moe_order.expect("order");
        let tiles = dev.moe_tiles.expect("tiles");
        let hidden_moe = dev.moe_hidden.expect("moe_hidden");
        let out = dev.moe_out.expect("moe_out");
        dev.k.moe_grouped(&m.exp_gate_up, &lb.exp_gate_up.expect("exp_gate_up"), &m.exp_down, &lb.exp_down.expect("exp_down"), &xb, &assign, &rw, &order, &tiles, &hidden_moe, &out, &x, spec.experts as i32, spec.moe_dim as i32, dim as i32, spec.top_k as i32, n as i32, &MoeMath::NONE).map_err(merr)?;
        dev.k.swiglu(&shared.gate_up, &lb.gate_up.expect("shared gate_up"), &xb, None, &hidden, false, n as i32).map_err(merr)?;
        dev.k.matmul(&shared.down, &lb.down.expect("shared down"), &hidden, 0, &shared_out, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
    } else {
        dev.k.begin_independent();
        dev.k.router(&xb, &lb.router.expect("router"), &assign, &rw, spec.experts as i32, dim as i32, spec.top_k as i32, spec.norm_top_k, None, None, None, n as i32).map_err(merr)?;
        dev.k.swiglu(&shared.gate_up, &lb.gate_up.expect("shared gate_up"), &xb, None, &hidden, false, n as i32).map_err(merr)?;
        dev.k.end_independent();
        dev.k.begin_independent();
        let moe_hidden = dev.moe_hidden.expect("moe_hidden");
        dev.k.moe_up(&m.exp_gate_up, &lb.exp_gate_up.expect("exp_gate_up"), &xb, &assign, &moe_hidden, spec.moe_dim as i32, spec.top_k as i32, n as i32, &MoeMath::NONE, None).map_err(merr)?;
        dev.k.matmul(&shared.down, &lb.down.expect("shared down"), &hidden, 0, &shared_out, 0, n as i32, false, None, 0.0, None).map_err(merr)?;
        dev.k.end_independent();
        dev.k.moe_down(&m.exp_down, &lb.exp_down.expect("exp_down"), &moe_hidden, &assign, &rw, &x, dim as i32, spec.top_k as i32, n as i32, &MoeMath::NONE).map_err(merr)?;
    }
    dev.k.shared_gate_add(&xb, &lb.shared_gate.expect("shared_gate"), &shared_out, &x, dim as i32, n as i32).map_err(merr)?;
    Ok(())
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

impl Model for Qwen3NextMetalBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn context_length(&self) -> usize {
        self.ctx
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    /// The recurrent DeltaNet state cannot be rewound to an earlier position.
    fn supports_prefix_reuse(&self) -> bool {
        false
    }

    fn new_slot(&self) -> Result<Box<dyn SlotState>> {
        let mut dev = self.dev.lock().unwrap_or_else(|e| e.into_inner());
        let arch = &self.arch;
        let g = &arch.attention;
        let dn = &arch.delta_net;
        let elem = if self.kv_half { 2 } else { 4 };
        let kv_layers = arch.full_layers() + usize::from(self.weights.mtp.is_some());
        let mut key_cache = Vec::with_capacity(kv_layers);
        let mut val_cache = Vec::with_capacity(kv_layers);
        for _ in 0..kv_layers {
            let bytes = (self.ctx * g.kv_dim() * elem) as u64;
            key_cache.push(dev.k.scratch(bytes).map_err(merr)?);
            val_cache.push(dev.k.scratch(bytes).map_err(merr)?);
        }
        let mut conv_state = Vec::with_capacity(arch.linear_layers());
        let mut state = Vec::with_capacity(arch.linear_layers());
        for _ in 0..arch.linear_layers() {
            conv_state.push(
                dev.k.metal
                    .new_buffer((dn.conv_state_size() * 4) as u64)
                    .map_err(merr)?,
            );
            state.push(
                dev.k.metal
                    .new_buffer((dn.state_size() * 4) as u64)
                    .map_err(merr)?,
            );
        }
        let feeder = if self.weights.mtp.is_some() {
            let mut f = MtpFeeder::new(arch.core.dim);
            f.enable(false);
            Some(f)
        } else {
            None
        };
        Ok(Box::new(Qwen3NextSlot {
            key_cache,
            val_cache,
            conv_state,
            state,
            state_pos: 0,
            feeder,
            hid: vec![0.0; self.max_batch * arch.core.dim],
            logits_all: None,
            ck_conv: None,
            ck_state: None,
            armed: false,
            captured: false,
            captured_pos: 0,
            rope_custom_from: None,
        }))
    }

    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> Result<()> {
        let slot = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next Metal slot"))?;
        self.run_impl(slot, Some(tokens), None, tokens.len(), pos, logits, 0)
    }

    fn forward_all(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits_out: &mut [f32], stride: usize) -> Result<()> {
        if stride == 0 {
            return Err(Error::invalid("forward_all needs a stride of at least one value"));
        }
        if tokens.is_empty() {
            return Err(Error::invalid("bad forward(n=0)"));
        }
        if tokens.len() > 16 {
            let mut row = vec![0f32; stride];
            for i in 0..tokens.len() {
                self.forward(slot, &tokens[i..=i], pos + i, Some(&mut row))?;
                logits_out[i * stride..(i + 1) * stride].copy_from_slice(&row);
            }
            return Ok(());
        }
        let slot = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next Metal slot"))?;
        self.run_impl(slot, Some(tokens), None, tokens.len(), pos, Some(logits_out), stride)
    }

    fn supports_embeds(&self) -> bool {
        true
    }

    fn forward_embeds(&self, slot: &mut dyn SlotState, embeds: &[f32], n: usize, pos: usize, deepstack: Option<&[&[f32]]>, logits: Option<&mut [f32]>) -> Result<()> {
        if deepstack.is_some() {
            return Err(Error::Unsupported(
                "deepstack features belong to Qwen3-VL, not to the Qwen3-Next family".into(),
            ));
        }
        let slot = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next Metal slot"))?;
        self.run_impl(slot, None, Some(embeds), n, pos, logits, 0)
    }

    fn set_rope_positions(&self, slot: &mut dyn SlotState, from: usize, p: Option<&RopePositions>) -> Result<bool> {
        let slot = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next Metal slot"))?;
        if from > self.ctx {
            return Err(Error::invalid(format!("rope positions from {from} past the context {}", self.ctx)));
        }
        let half = self.arch.rope.rotary_dim / 2;
        let count = (self.ctx - from) * half;
        let mut c = vec![0f32; count];
        let mut s = vec![0f32; count];
        Rope::rows(&self.arch.rope, self.ctx, from, p, &mut c, &mut s);
        let dev = self.dev.lock().unwrap_or_else(|e| e.into_inner());
        let mut cb = vec![0u8; count * 4];
        let mut sb = vec![0u8; count * 4];
        for (i, v) in c.iter().enumerate() {
            cb[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, v) in s.iter().enumerate() {
            sb[4 * i..4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let off = from * half * 4;
        dev.rope_cos.write_bytes(off, &cb);
        dev.rope_sin.write_bytes(off, &sb);
        match p {
            Some(_) => slot.rope_custom_from = Some(slot.rope_custom_from.map_or(from, |v| v.min(from))),
            None => {
                if slot.rope_custom_from.is_some_and(|v| from <= v) {
                    slot.rope_custom_from = None;
                }
            }
        }
        Ok(true)
    }

    fn state_format(&self) -> Option<String> {
        Some(self.state_format.clone())
    }

    fn save_state(&self, slot: &dyn SlotState, n: usize, out: &mut dyn Write) -> Result<()> {
        let slot = slot
            .as_any()
            .downcast_ref::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next Metal slot"))?;
        self.check_positions(slot, n)?;
        let row = self.row_bytes();
        let mut buf = vec![0u8; row];
        for l in 0..self.arch.full_layers() {
            for pos in 0..n {
                slot.key_cache[l].read_bytes(pos * row, &mut buf);
                out.write_all(&buf)?;
                slot.val_cache[l].read_bytes(pos * row, &mut buf);
                out.write_all(&buf)?;
            }
        }
        let conv_bytes = self.arch.delta_net.conv_state_size() * 4;
        let state_bytes = self.arch.delta_net.state_size() * 4;
        for l in 0..self.arch.linear_layers() {
            let mut cb = vec![0u8; conv_bytes];
            slot.conv_state[l].read_bytes(0, &mut cb);
            out.write_all(&cb)?;
            let mut sb = vec![0u8; state_bytes];
            slot.state[l].read_bytes(0, &mut sb);
            out.write_all(&sb)?;
        }
        Ok(())
    }

    fn load_state(&self, slot: &mut dyn SlotState, n: usize, input: &mut dyn Read) -> Result<()> {
        let slot = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next Metal slot"))?;
        if n > self.ctx {
            return Err(Error::Io(std::io::Error::other(format!(
                "the saved cache holds {n} positions, the context is {}",
                self.ctx
            ))));
        }
        slot.state_pos = usize::MAX;
        if let Some(f) = slot.feeder.as_mut() {
            f.invalidate();
        }
        let row = self.row_bytes();
        let mut buf = vec![0u8; row];
        for l in 0..self.arch.full_layers() {
            for pos in 0..n {
                read_exact_state(input, &mut buf)?;
                slot.key_cache[l].write_bytes(pos * row, &buf);
                read_exact_state(input, &mut buf)?;
                slot.val_cache[l].write_bytes(pos * row, &buf);
            }
        }
        let conv_bytes = self.arch.delta_net.conv_state_size() * 4;
        let state_bytes = self.arch.delta_net.state_size() * 4;
        for l in 0..self.arch.linear_layers() {
            let mut cb = vec![0u8; conv_bytes];
            read_exact_state(input, &mut cb)?;
            slot.conv_state[l].write_bytes(0, &cb);
            let mut sb = vec![0u8; state_bytes];
            read_exact_state(input, &mut sb)?;
            slot.state[l].write_bytes(0, &sb);
        }
        slot.state_pos = n;
        Ok(())
    }

    fn copy_state_from(&self, dst: &mut dyn SlotState, src: &dyn SlotState, n: usize) -> Result<()> {
        let d = dst
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the destination slot is not a Qwen3-Next Metal slot"))?;
        let s = src
            .as_any()
            .downcast_ref::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the source slot is not a Qwen3-Next Metal slot"))?;
        self.check_positions(s, n)?;
        d.state_pos = usize::MAX;
        if let Some(f) = d.feeder.as_mut() {
            f.invalidate();
        }
        let row = self.row_bytes();
        let mut buf = vec![0u8; row];
        for l in 0..self.arch.full_layers() {
            for pos in 0..n {
                s.key_cache[l].read_bytes(pos * row, &mut buf);
                d.key_cache[l].write_bytes(pos * row, &buf);
                s.val_cache[l].read_bytes(pos * row, &mut buf);
                d.val_cache[l].write_bytes(pos * row, &buf);
            }
        }
        let conv_bytes = self.arch.delta_net.conv_state_size() * 4;
        let state_bytes = self.arch.delta_net.state_size() * 4;
        for l in 0..self.arch.linear_layers() {
            let mut cb = vec![0u8; conv_bytes];
            s.conv_state[l].read_bytes(0, &mut cb);
            d.conv_state[l].write_bytes(0, &cb);
            let mut sb = vec![0u8; state_bytes];
            s.state[l].read_bytes(0, &mut sb);
            d.state[l].write_bytes(0, &sb);
        }
        d.state_pos = n;
        Ok(())
    }

    fn has_mtp(&self) -> bool {
        self.weights.mtp.is_some()
    }

    fn enable_mtp(&self, slot: &mut dyn SlotState, on: bool) -> Result<()> {
        if self.weights.mtp.is_none() {
            return Err(Error::Unsupported(format!("{}: the model has no multi-token-prediction head", self.name)));
        }
        let slot = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next Metal slot"))?;
        if let Some(f) = slot.feeder.as_mut() {
            f.enable(on);
        }
        Ok(())
    }


    fn mtp_draft(&self, slot: &mut dyn SlotState, token: u32, logits: &mut [f32]) -> Result<()> {
        if self.weights.mtp.is_none() {
            return Err(Error::Unsupported(format!("{}: the model has no multi-token-prediction head", self.name)));
        }
        let slot = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next Metal slot"))?;
        if !slot.feeder.as_ref().is_some_and(|f| f.ready(slot.state_pos)) {
            return Err(Error::invalid(format!(
                "the multi-token-prediction head does not follow the state at {}",
                slot.state_pos
            )));
        }
        let last = self.arch.full_layers();
        let kc = slot.key_cache[last];
        let vc = slot.val_cache[last];
        let mut dev = self.dev.lock().unwrap_or_else(|e| e.into_inner());
        let mut head = HeadCtx {
            weights: &self.weights,
            arch: &self.arch,
            kv_half: self.kv_half,
            attn_kernel: &self.attn_kernel,
            rope_dim: self.rope_dim,
            ctx: self.ctx,
            dev: &mut dev,
            kc,
            vc,
        };
        let Qwen3NextSlot { feeder, .. } = slot;
        feeder.as_mut().expect("feeder").draft(&mut head, token, logits)?;
        Ok(())
    }

    fn supports_rollback(&self) -> bool {
        true
    }

    fn checkpoint_state(&self, slot: &mut dyn SlotState) -> Result<()> {
        let slot = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next Metal slot"))?;
        let dn = &self.arch.delta_net;
        let mut dev = self.dev.lock().unwrap_or_else(|e| e.into_inner());
        if slot.ck_conv.is_none() {
            let mut cc = Vec::with_capacity(self.arch.linear_layers());
            let mut cs = Vec::with_capacity(self.arch.linear_layers());
            for _ in 0..self.arch.linear_layers() {
                cc.push(dev.k.scratch((dn.conv_state_size() * 4) as u64).map_err(merr)?);
                cs.push(dev.k.scratch((dn.state_size() * 4) as u64).map_err(merr)?);
            }
            slot.ck_conv = Some(cc);
            slot.ck_state = Some(cs);
        }
        slot.armed = true;
        slot.captured = false;
        Ok(())
    }

    fn rollback_state(&self, slot: &mut dyn SlotState, keep: usize) -> Result<()> {
        let slot = slot
            .as_any_mut()
            .downcast_mut::<Qwen3NextSlot>()
            .ok_or_else(|| Error::invalid("the slot is not a Qwen3-Next Metal slot"))?;
        if !slot.captured || keep != 1 {
            return Err(Error::invalid(format!("no state was saved after {keep} tokens of the last pass")));
        }
        let mut ck_conv = slot.ck_conv.take().expect("checkpoint");
        let mut ck_state = slot.ck_state.take().expect("checkpoint");
        std::mem::swap(&mut slot.conv_state, &mut ck_conv);
        std::mem::swap(&mut slot.state, &mut ck_state);
        slot.ck_conv = Some(ck_conv);
        slot.ck_state = Some(ck_state);
        slot.captured = false;
        slot.state_pos = slot.captured_pos + keep;
        if let Some(f) = slot.feeder.as_mut() {
            f.truncate(slot.captured_pos, keep, &slot.hid);
        }
        Ok(())
    }
}
