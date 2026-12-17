//! Port of `vision/ClipMetal.java`: the vision encoder on the GPU, with the kernels of `vision.metal` in a Metal
//! context of its own. Weights are half (F16 tensors of the projector file are used in place, other types are
//! converted once at load), activations float; the patches are unfolded on the CPU (unified memory: the GPU reads the
//! same bytes), everything else is one command buffer per image.
//!
//! The parameter structs and writers of `vision.metal` live in `jllm-metal` (`params.rs` + `kernels/writers.rs`, the
//! `vit_*` methods of [`jllm_metal::MetalKernels`]). This module is the model-side orchestration, the counterpart of
//! the Java class; [`ClipMetal::new`] takes a [`OpenOptions`] (the emulator flag and/or explicit library path) and
//! [`ClipMetal::available`] reports whether a device can be opened with it. `VisionContext::open` applies Java's
//! `vision.backend` rules (`metal` / `auto` / `cpu`).
#![forbid(unsafe_code)]

use super::clip_cpu::ClipCpu;
use super::clip_model::{Act, ClipModel, Layer, Mat};
use super::preprocess::{Pixels, Projector};
use super::vision_encoder::{Encoded, VisionEncoder};
use jllm_base::{Error, Result};
use jllm_formats::halves::f32_to_f16;
use jllm_formats::GgmlType;
use jllm_metal::shader::Shader;
use jllm_metal::{Buffer, KernelConfig, Metal, MetalError, MetalKernels, OpenOptions};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

fn metal_err(e: MetalError) -> Error {
    Error::other(e)
}

fn filename(m: &ClipModel) -> String {
    m.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// The `OpenOptions` of the vision encoder for Java's `explicitLib` (`VisionContext.Options.metalLib`, the
/// `backend.metal.lib` setting): an explicit path is the emulator library in the Rust device layer, as in the
/// loader's `metal_open_options`. The device is chosen as in the rest of `jllm-metal` (`JLLM_METAL_EMULATOR=1` or the
/// cache library; otherwise the macOS shim).
pub fn open_options(metal_lib: Option<&str>) -> OpenOptions {
    OpenOptions {
        emulator: None,
        lib: metal_lib.filter(|s| !s.trim().is_empty()).map(PathBuf::from),
    }
}

/// A matrix as half on the GPU: F16 tensors in place, anything else converted once.
#[derive(Clone, Copy, Debug)]
struct W {
    buf: Buffer,
    rows: i32,
    cols: i32,
}

/// The GPU vision encoder, bound to one projector file and its own `vision.metal` context.
pub struct ClipMetal {
    m: Arc<ClipModel>,
    device: String,
    inner: Mutex<Inner>,
}

struct Inner {
    k: MetalKernels,
    scratch: HashMap<String, Buffer>,
    weights: HashMap<String, W>,
    /// Identity cache of uploaded vectors (Java `IdentityHashMap<float[], Metal.Buffer>`), keyed by the address and
    /// length of a slice owned by the model (`Layer` fields); those allocations outlive the encoder.
    vectors: HashMap<(usize, usize), Buffer>,
    /// Vectors read from the file by name / derived tables (`cachedVec`, `derivedFloats`), uploaded once.
    named_vecs: HashMap<String, Buffer>,
}

impl ClipMetal {
    /// `new ClipMetal(m, explicitLib)`: opens a Metal context compiling `vision.metal` as selected by `opts`. The
    /// encoder width must be a multiple of 4 (the `vit_gemm` kernel loads four k per step).
    pub fn new(m: Arc<ClipModel>, opts: &OpenOptions) -> Result<ClipMetal> {
        if m.n_embd % 4 != 0 {
            return Err(Error::invalid(format!("the encoder width {} is not a multiple of 4", m.n_embd)));
        }
        let metal = Metal::create(opts, "", Shader::Vision).map_err(metal_err)?;
        let device = metal.device_name();
        let k = MetalKernels::new(metal, m.eps, KernelConfig::default()).map_err(metal_err)?;
        Ok(ClipMetal {
            m,
            device,
            inner: Mutex::new(Inner {
                k,
                scratch: HashMap::new(),
                weights: HashMap::new(),
                vectors: HashMap::new(),
                named_vecs: HashMap::new(),
            }),
        })
    }

    /// True when a GPU (or the selected emulator) can run the encoder here (`ClipMetal.available`).
    pub fn available(opts: &OpenOptions) -> bool {
        jllm_metal::metal::available(opts)
    }

    pub fn model(&self) -> &Arc<ClipModel> {
        &self.m
    }
}

impl VisionEncoder for ClipMetal {
    fn name(&self) -> String {
        format!("metal ({})", self.device)
    }

    fn encode(&self, px: &Pixels) -> Result<Encoded> {
        // Java `synchronized encode`: the buffers, scratch map and loaded weights are one mutable context.
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.encode(&self.m, px)
    }
}

impl Inner {
    // ------------------------------------------------------------------ buffers and weights

    fn scratch(&mut self, name: &str, bytes: u64) -> Result<Buffer> {
        if let Some(&b) = self.scratch.get(name)
            && b.size() >= bytes
        {
            return Ok(b);
        }
        if let Some(old) = self.scratch.remove(name) {
            self.k.release(old);
        }
        let b = self.k.scratch(bytes.max(16)).map_err(metal_err)?;
        self.scratch.insert(name.to_string(), b);
        Ok(b)
    }

    /// A vector owned by the model, uploaded once per slice (Java's `IdentityHashMap` keyed by the `float[]`).
    fn vec_slice(&mut self, v: Option<&[f32]>) -> Result<Option<Buffer>> {
        let Some(x) = v else { return Ok(None) };
        let key = (x.as_ptr() as usize, x.len());
        if let Some(&b) = self.vectors.get(&key) {
            return Ok(Some(b));
        }
        let b = self.k.upload(x).map_err(metal_err)?;
        self.vectors.insert(key, b);
        Ok(Some(b))
    }

    /// A vector by tensor name, loaded and uploaded once (`cachedVec(name)`).
    fn cached_vec_buf(&mut self, m: &ClipModel, name: &str) -> Result<Option<Buffer>> {
        if let Some(&b) = self.named_vecs.get(name) {
            return Ok(Some(b));
        }
        let Some(v) = m.vec_opt(name)? else { return Ok(None) };
        let b = self.k.upload(&v).map_err(metal_err)?;
        self.named_vecs.insert(name.to_string(), b);
        Ok(Some(b))
    }

    /// A matrix of the file as half on the GPU, converted once (Java `weights` identity map; keyed by tensor name).
    fn weight(&mut self, mat: &Mat) -> Result<W> {
        let key = format!("mat:{}", mat.name);
        if let Some(&w) = self.weights.get(&key) {
            return Ok(w);
        }
        let w = self.build_weight(mat)?;
        self.weights.insert(key, w);
        Ok(w)
    }

    fn build_weight(&mut self, mat: &Mat) -> Result<W> {
        if !mat.cols.is_multiple_of(4) {
            return Err(Error::invalid(format!("{mat}: the row length must be a multiple of 4")));
        }
        let buf = if mat.ggml_type() == GgmlType::F16 {
            self.k.wrap(mat.data()).map_err(metal_err)?
        } else {
            let rows = mat.rows;
            let cols = mat.cols;
            let buf = self.k.metal.new_buffer_zeroed(2 * rows as u64 * cols as u64, false).map_err(metal_err)?;
            let mut row = vec![0f32; cols];
            let mut bytes = vec![0u8; cols * 2];
            for r in 0..rows {
                mat.rows(r, 1, &mut row, cols)?;
                for c in 0..cols {
                    let h = f32_to_f16(row[c]).to_le_bytes();
                    bytes[2 * c] = h[0];
                    bytes[2 * c + 1] = h[1];
                }
                buf.write_bytes(r * cols * 2, &bytes);
            }
            buf
        };
        Ok(W { buf, rows: mat.rows as i32, cols: mat.cols as i32 })
    }

    /// A half weight made of a float matrix in memory (`rows x cols`).
    fn weight_from_floats(&mut self, a: &[f32], rows: usize, cols: usize) -> Result<W> {
        let buf = self.k.metal.new_buffer_zeroed(2 * rows as u64 * cols as u64, false).map_err(metal_err)?;
        let mut bytes = vec![0u8; cols * 2];
        for r in 0..rows {
            for c in 0..cols {
                let h = f32_to_f16(a[r * cols + c]).to_le_bytes();
                bytes[2 * c] = h[0];
                bytes[2 * c + 1] = h[1];
            }
            buf.write_bytes(r * cols * 2, &bytes);
        }
        Ok(W { buf, rows: rows as i32, cols: cols as i32 })
    }

    /// A half weight of a named tensor, converted once (`weightByName`).
    fn named_weight(&mut self, m: &ClipModel, name: &str) -> Result<W> {
        let key = format!("named:{name}");
        if let Some(&w) = self.weights.get(&key) {
            return Ok(w);
        }
        let mat = m.mat(name)?;
        let w = self.weight(&mat)?;
        self.weights.insert(key, w);
        Ok(w)
    }

    /// The q, k or v part (`which` = 0, 1, 2) of a fused attention weight, as its own half matrix (made once).
    fn qkv_part(&mut self, m: &ClipModel, il: usize, l: &Layer, which: usize) -> Result<W> {
        let key = format!("qkv.{il}.{which}");
        if let Some(&w) = self.weights.get(&key) {
            return Ok(w);
        }
        let qkv = l
            .qkv
            .as_ref()
            .ok_or_else(|| Error::invalid(format!("the projector layer {il} has no attn_qkv.weight tensor")))?;
        let e = m.n_embd as usize;
        let mut part = vec![0f32; e * qkv.cols];
        qkv.rows(which * e, e, &mut part, qkv.cols)?;
        let w = self.weight_from_floats(&part, e, qkv.cols)?;
        self.weights.insert(key, w);
        Ok(w)
    }

    fn qkv_bias(&mut self, l: &Layer, which: usize, e: usize) -> Result<Option<Buffer>> {
        match &l.qkv_b {
            Some(v) if v.len() >= (which + 1) * e => self.vec_slice(Some(&v[which * e..(which + 1) * e])),
            Some(v) => Err(Error::invalid(format!(
                "attn_qkv.bias has {} values, too few for the {} part of width {e}",
                v.len(),
                ["q", "k", "v"][which]
            ))),
            None => Ok(None),
        }
    }

    /// The patch embedding weights as a half matrix `[nEmbd][kPad]`: the sum of the file's conv tensors.
    fn patch_weights(&mut self, m: &ClipModel, k_pad: usize, names: &[&str]) -> Result<W> {
        let mut w: Option<Vec<f32>> = None;
        let mut rows = 0usize;
        for &name in names {
            if !m.has(name) {
                continue;
            }
            let c = m.conv_mat(name)?;
            rows = c.rows;
            let mut part = vec![0f32; c.rows * k_pad];
            c.rows(0, c.rows, &mut part, k_pad)?;
            match w.as_mut() {
                None => w = Some(part),
                Some(ww) => {
                    for (a, b) in ww.iter_mut().zip(&part) {
                        *a += *b;
                    }
                }
            }
        }
        let w = w.ok_or_else(|| Error::invalid(format!("{}: no patch embedding tensor", filename(m))))?;
        self.weight_from_floats(&w, rows, k_pad)
    }

    /// A cached derived weight (`derived(key, ...)`); `make` is only called on the first use.
    fn derived_weight(&mut self, key: &str, make: impl FnOnce(&mut Self) -> Result<W>) -> Result<W> {
        let key = format!("derived:{key}");
        if let Some(&w) = self.weights.get(&key) {
            return Ok(w);
        }
        let w = make(self)?;
        self.weights.insert(key, w);
        Ok(w)
    }

    fn pos_buffer(&mut self, mat: &Mat) -> Result<Buffer> {
        let key = "derived:pos";
        if let Some(&b) = self.named_vecs.get(key) {
            return Ok(b);
        }
        let v = mat.to_floats()?;
        let b = self.k.upload(&v).map_err(metal_err)?;
        self.named_vecs.insert(key.to_string(), b);
        Ok(b)
    }

    // ------------------------------------------------------------------ operations

    fn act_code(m: &ClipModel) -> i32 {
        match m.act {
            Act::Gelu => 1,
            Act::Silu => 2,
            Act::GeluQuick => 3,
        }
    }

    /// `out = act(x . W^T + bias) (+ out)`: `m_tok` rows of `x` with stride `ldx`.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &mut self,
        x: &Buffer,
        w: W,
        bias: Option<&Buffer>,
        out: &Buffer,
        m_tok: i32,
        ldx: i32,
        ldo: i32,
        act: i32,
        acc: bool,
    ) -> Result<()> {
        self.k
            .vit_gemm(x, &w.buf, bias, out, m_tok, w.rows, w.cols, ldx, ldo, act, acc)
            .map_err(metal_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn norm_buf(
        &mut self,
        rms: bool,
        x: &Buffer,
        out: &Buffer,
        w: Option<&Buffer>,
        b: Option<&Buffer>,
        rows: usize,
        cols: usize,
        eps: f32,
    ) -> Result<()> {
        self.k.vit_norm(x, out, w, b, rows as i32, cols as i32, rms, eps).map_err(metal_err)
    }

    fn add(&mut self, a: &Buffer, b: &Buffer, n: usize) -> Result<()> {
        self.k.vit_add(a, b, n as i32).map_err(metal_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn blocks(
        &mut self,
        m: &ClipModel,
        x: &Buffer,
        t: usize,
        rms: bool,
        rope_cs: Option<&Buffer>,
        lo: &Buffer,
        hi: &Buffer,
        lo_w: Option<&Buffer>,
        hi_w: Option<&Buffer>,
        deepstack: bool,
    ) -> Result<usize> {
        let e = m.n_embd as usize;
        let heads = m.n_head;
        if heads <= 0 || !e.is_multiple_of(heads as usize) {
            return Err(Error::invalid(format!("the encoder width {e} is not divisible by {heads} heads")));
        }
        let dh = (e / heads as usize) as i32;
        let ld_f = m.n_ff;
        if ld_f <= 0 {
            return Err(Error::invalid(format!("the encoder feed-forward width {} is not positive", m.n_ff)));
        }
        let ld_f = ld_f as usize;
        let scale = 1.0f32 / (dh as f64).sqrt() as f32;
        let h = self.scratch("h", 4 * (t * e) as u64)?;
        let q = self.scratch("q", 4 * (t * e) as u64)?;
        let k = self.scratch("k", 4 * (t * e) as u64)?;
        let v = self.scratch("v", 4 * (t * e) as u64)?;
        let att = self.scratch("att", 4 * (t * e) as u64)?;
        let f1 = self.scratch("f1", 4 * (t * ld_f) as u64)?;
        let f2 = self.scratch("f2", 4 * (t * ld_f) as u64)?;
        let act = Self::act_code(m);
        let mut n_deep = 0usize;
        for il in 0..m.n_layer as usize {
            let l = m
                .layers
                .get(il)
                .ok_or_else(|| Error::invalid(format!("the projector has no layer {il}")))?;
            let ln1_w = self.vec_slice(l.ln1_w.as_deref())?;
            let ln1_b = self.vec_slice(l.ln1_b.as_deref())?;
            self.norm_buf(rms, x, &h, ln1_w.as_ref(), ln1_b.as_ref(), t, e, m.eps)?;
            if l.qkv.is_some() {
                for which in 0..3 {
                    let w = self.qkv_part(m, il, l, which)?;
                    let b = self.qkv_bias(l, which, e)?;
                    let out = match which {
                        0 => &q,
                        1 => &k,
                        _ => &v,
                    };
                    self.gemm(&h, w, b.as_ref(), out, t as i32, e as i32, e as i32, 0, false)?;
                }
            } else {
                let qw = l.q.as_ref().ok_or_else(|| Error::invalid(format!("the projector layer {il} has no attn_q.weight tensor")))?;
                let kw = l.k.as_ref().ok_or_else(|| Error::invalid(format!("the projector layer {il} has no attn_k.weight tensor")))?;
                let vw = l.v.as_ref().ok_or_else(|| Error::invalid(format!("the projector layer {il} has no attn_v.weight tensor")))?;
                let qw = self.weight(qw)?;
                let kw = self.weight(kw)?;
                let vw = self.weight(vw)?;
                let qb = self.vec_slice(l.q_b.as_deref())?;
                let kb = self.vec_slice(l.k_b.as_deref())?;
                let vb = self.vec_slice(l.v_b.as_deref())?;
                self.gemm(&h, qw, qb.as_ref(), &q, t as i32, e as i32, e as i32, 0, false)?;
                self.gemm(&h, kw, kb.as_ref(), &k, t as i32, e as i32, e as i32, 0, false)?;
                self.gemm(&h, vw, vb.as_ref(), &v, t as i32, e as i32, e as i32, 0, false)?;
            }
            if let Some(cs) = rope_cs {
                for qk in [&q, &k] {
                    self.k.vit_rope(qk, cs, t as i32, heads, dh).map_err(metal_err)?;
                }
            }
            let full_attn = lo_w.is_none() || m.n_wa_pattern <= 0 || (il as i32 + 1) % m.n_wa_pattern == 0;
            let (lob, hib) = if full_attn {
                (lo, hi)
            } else {
                let lw = lo_w.ok_or_else(|| Error::invalid("window attention needs loW"))?;
                let hw = hi_w.ok_or_else(|| Error::invalid("window attention needs hiW"))?;
                (lw, hw)
            };
            self.k
                .vit_attention(&q, &k, &v, &att, lob, hib, t as i32, heads, dh, scale)
                .map_err(metal_err)?;
            let wo = l.o.as_ref().ok_or_else(|| Error::invalid(format!("the projector layer {il} has no attn_out.weight tensor")))?;
            let wo = self.weight(wo)?;
            let ob = self.vec_slice(l.o_b.as_deref())?;
            self.gemm(&att, wo, ob.as_ref(), x, t as i32, e as i32, e as i32, 0, true)?;
            let ln2_w = self.vec_slice(l.ln2_w.as_deref())?;
            let ln2_b = self.vec_slice(l.ln2_b.as_deref())?;
            self.norm_buf(rms, x, &h, ln2_w.as_ref(), ln2_b.as_ref(), t, e, m.eps)?;
            let wup = l.up.as_ref().ok_or_else(|| Error::invalid(format!("the projector layer {il} has no ffn_up.weight tensor")))?;
            let wup = self.weight(wup)?;
            let up_b = self.vec_slice(l.up_b.as_deref())?;
            self.gemm(&h, wup, up_b.as_ref(), &f1, t as i32, e as i32, ld_f as i32, if l.gate.is_some() { 0 } else { act }, false)?;
            if let Some(gate) = &l.gate {
                let wgate = self.weight(gate)?;
                let gate_b = self.vec_slice(l.gate_b.as_deref())?;
                self.gemm(&h, wgate, gate_b.as_ref(), &f2, t as i32, e as i32, ld_f as i32, 0, false)?;
                self.k.vit_gated(&f2, &f1, (t * ld_f) as i32, act).map_err(metal_err)?;
                let wdown = l.down.as_ref().ok_or_else(|| Error::invalid(format!("the projector layer {il} has no ffn_down.weight tensor")))?;
                let wdown = self.weight(wdown)?;
                let down_b = self.vec_slice(l.down_b.as_deref())?;
                self.gemm(&f2, wdown, down_b.as_ref(), x, t as i32, ld_f as i32, e as i32, 0, true)?;
            } else {
                let wdown = l.down.as_ref().ok_or_else(|| Error::invalid(format!("the projector layer {il} has no ffn_down.weight tensor")))?;
                let wdown = self.weight(wdown)?;
                let down_b = self.vec_slice(l.down_b.as_deref())?;
                self.gemm(&f1, wdown, down_b.as_ref(), x, t as i32, ld_f as i32, e as i32, 0, true)?;
            }
            if deepstack && l.has_deepstack() {
                let mm = m.n_merge as usize * m.n_merge as usize;
                let tokens = t / mm;
                let feat = e * mm;
                let ds_norm = self.scratch("dsNorm", 4 * (t * e) as u64)?;
                let ds_w = self.vec_slice(l.ds_norm_w.as_deref())?;
                let ds_b = self.vec_slice(l.ds_norm_b.as_deref())?;
                self.norm_buf(false, x, &ds_norm, ds_w.as_ref(), ds_b.as_ref(), tokens, feat, m.eps)?;
                let fc1 = l.ds_fc1.as_ref().ok_or_else(|| Error::invalid(format!("the projector layer {il} has no deepstack fc1 tensor")))?;
                let fc2 = l.ds_fc2.as_ref().ok_or_else(|| Error::invalid(format!("the projector layer {il} has no deepstack fc2 tensor")))?;
                let f1w = self.weight(fc1)?;
                let f2w = self.weight(fc2)?;
                let d_fc1_b = self.vec_slice(l.ds_fc1_b.as_deref())?;
                let d_fc2_b = self.vec_slice(l.ds_fc2_b.as_deref())?;
                let dh1 = self.scratch("dsHid", 4 * tokens as u64 * f1w.rows as u64)?;
                let out_name = format!("ds{n_deep}");
                let dout = self.scratch(&out_name, 4 * tokens as u64 * f2w.rows as u64)?;
                self.gemm(&ds_norm, f1w, d_fc1_b.as_ref(), &dh1, tokens as i32, feat as i32, f1w.rows, 1, false)?;
                self.gemm(&dh1, f2w, d_fc2_b.as_ref(), &dout, tokens as i32, f1w.rows, f2w.rows, 0, false)?;
                n_deep += 1;
            }
        }
        Ok(n_deep)
    }

    // ------------------------------------------------------------------ patches

    fn unfold(px: &Pixels, order_y: &[i32], order_x: &[i32], k_pad: usize, p: usize) -> Vec<f32> {
        let w = px.width;
        let src = &px.hwc;
        let t = order_y.len();
        let mut out = vec![0f32; t * k_pad];
        for i in 0..t {
            let o = i * k_pad;
            let y0 = order_y[i] as usize * p;
            let x0 = order_x[i] as usize * p;
            for c in 0..3 {
                for ky in 0..p {
                    let s = 3 * ((y0 + ky) * w + x0) + c;
                    let d = o + c * p * p + ky * p;
                    for kx in 0..p {
                        out[d + kx] = src[s + 3 * kx];
                    }
                }
            }
        }
        out
    }

    // ------------------------------------------------------------------ encode

    fn encode(&mut self, m: &ClipModel, px: &Pixels) -> Result<Encoded> {
        match m.projector {
            Projector::Idefics3 | Projector::Gemma3 => self.siglip(m, px),
            Projector::Qwen2vl | Projector::Qwen25vl | Projector::Qwen3vl => self.qwen(m, px),
        }
    }

    fn siglip(&mut self, m: &ClipModel, px: &Pixels) -> Result<Encoded> {
        let p = m.patch_size as usize;
        if !px.width.is_multiple_of(p) || !px.height.is_multiple_of(p) {
            return Err(Error::invalid(format!(
                "image {}x{} is not a multiple of the patch size {p}",
                px.width, px.height
            )));
        }
        let gx = px.width / p;
        let gy = px.height / p;
        let t = gx * gy;
        let e = m.n_embd as usize;
        let k_pad = (3 * p * p).div_ceil(4) * 4;
        let mut oy = vec![0i32; t];
        let mut ox = vec![0i32; t];
        for i in 0..t {
            oy[i] = (i / gx) as i32;
            ox[i] = (i % gx) as i32;
        }
        let pw = self.derived_weight("patch", |s| s.patch_weights(m, k_pad, &["v.patch_embd.weight"]))?;
        let pos_m = m.mat("v.position_embd.weight")?;
        if pos_m.rows != t || pos_m.cols != e {
            return Err(Error::invalid(format!(
                "position embeddings {pos_m} do not fit {gx}x{gy} patches of width {e}"
            )));
        }
        let pos = self.pos_buffer(&pos_m)?;
        let patches = self.scratch("patches", 4 * (t * k_pad) as u64)?;
        let unfolded = Self::unfold(px, &oy, &ox, k_pad, p);
        patches.write_f32(0, &unfolded);
        let x = self.scratch("x", 4 * (t * e) as u64)?;
        let (lo, hi) = self.ranges(t)?;
        self.k.begin().map_err(metal_err)?;
        let res = (|| -> Result<Encoded> {
            let bias = self.cached_vec_buf(m, "v.patch_embd.bias")?;
            self.gemm(&patches, pw, bias.as_ref(), &x, t as i32, k_pad as i32, e as i32, 0, false)?;
            self.add(&x, &pos, t * e)?;
            if let Some(pre_w) = self.cached_vec_buf(m, "v.pre_ln.weight")? {
                let pre_b = self.cached_vec_buf(m, "v.pre_ln.bias")?;
                self.norm_buf(false, &x, &x, Some(&pre_w), pre_b.as_ref(), t, e, m.eps)?;
            }
            self.blocks(m, &x, t, false, None, &lo, &hi, None, None, false)?;
            if let Some(post_w) = self.cached_vec_buf(m, "v.post_ln.weight")? {
                let post_b = self.cached_vec_buf(m, "v.post_ln.bias")?;
                self.norm_buf(false, &x, &x, Some(&post_w), post_b.as_ref(), t, e, m.eps)?;
            }
            match m.projector {
                Projector::Idefics3 => self.idefics3_projector(m, &x, gx, gy),
                Projector::Gemma3 => self.gemma3_projector(m, &x, gx, gy),
                _ => Err(Error::invalid("siglip encoder called for a non-SigLIP projector")),
            }
        })();
        if let Err(e) = res {
            self.k.abort();
            return Err(e);
        }
        res
    }

    /// lo / hi buffers for full attention: every row attends to `[0, t)`.
    fn ranges(&mut self, t: usize) -> Result<(Buffer, Buffer)> {
        let lo = self.scratch("lo", 4 * t as u64)?;
        let hi = self.scratch("hi", 4 * t as u64)?;
        let a = vec![0i32; t];
        let b = vec![t as i32; t];
        lo.write_i32(0, &a);
        hi.write_i32(0, &b);
        Ok((lo, hi))
    }

    /// Pixel shuffle: each `s x s` block of patches becomes one token of `s*s*E` features, then a linear map.
    fn idefics3_projector(&mut self, m: &ClipModel, x: &Buffer, gx: usize, gy: usize) -> Result<Encoded> {
        let s = m.n_merge as usize;
        let e = m.n_embd as usize;
        let ox = gx / s;
        let oy = gy / s;
        let tokens = ox * oy;
        let g = s * s;
        let mut idx = vec![0i32; tokens * g];
        for by in 0..oy {
            for bx in 0..ox {
                for ys in 0..s {
                    for xs in 0..s {
                        idx[(by * ox + bx) * g + ys * s + xs] = ((by * s + ys) * gx + bx * s + xs) as i32;
                    }
                }
            }
        }
        let ib = self.scratch("idx", 4 * idx.len() as u64)?;
        ib.write_i32(0, &idx);
        let shuffled = self.scratch("shuf", 4 * (tokens * g * e) as u64)?;
        self.k.vit_gather(x, &shuffled, &ib, (tokens * g) as i32, e as i32).map_err(metal_err)?;
        let fc = self.named_weight(m, "mm.model.fc.weight")?;
        let out = self.scratch("out", 4 * tokens as u64 * fc.rows as u64)?;
        self.gemm(&shuffled, fc, None, &out, tokens as i32, (g * e) as i32, fc.rows, 0, false)?;
        self.finish(&out, tokens, fc.rows as usize, ox as i32, oy as i32)
    }

    /// Average pooling over `s x s` blocks of patches, RMS norm with the projector's weight, linear map.
    fn gemma3_projector(&mut self, m: &ClipModel, x: &Buffer, gx: usize, gy: usize) -> Result<Encoded> {
        let s = m.n_merge as usize;
        let e = m.n_embd as usize;
        let ox = gx / s;
        let oy = gy / s;
        let tokens = ox * oy;
        let g = s * s;
        let mut idx = vec![0i32; tokens * g];
        for by in 0..oy {
            for bx in 0..ox {
                for ys in 0..s {
                    for xs in 0..s {
                        idx[(by * ox + bx) * g + ys * s + xs] = ((by * s + ys) * gx + bx * s + xs) as i32;
                    }
                }
            }
        }
        let ib = self.scratch("idx", 4 * idx.len() as u64)?;
        ib.write_i32(0, &idx);
        let pooled = self.scratch("pool", 4 * (tokens * e) as u64)?;
        self.k.vit_gather_mean(x, &pooled, &ib, tokens as i32, e as i32, g as i32).map_err(metal_err)?;
        let norm_w = self.cached_vec_buf(m, "mm.soft_emb_norm.weight")?;
        self.norm_buf(true, &pooled, &pooled, norm_w.as_ref(), None, tokens, e, m.eps)?;
        // mm.input_projection.weight is [in = e][out = text width] in the file's rows: out = normed . W
        let wt = self.derived_weight("gemma-proj", |s| {
            let pj = m.mat("mm.input_projection.weight")?;
            let w = pj.to_floats()?;
            let mut tr = vec![0f32; pj.cols * pj.rows];
            for i in 0..pj.rows {
                for o in 0..pj.cols {
                    tr[o * pj.rows + i] = w[i * pj.cols + o];
                }
            }
            s.weight_from_floats(&tr, pj.cols, pj.rows)
        })?;
        let out = self.scratch("out", 4 * tokens as u64 * wt.rows as u64)?;
        self.gemm(&pooled, wt, None, &out, tokens as i32, e as i32, wt.rows, 0, false)?;
        self.finish(&out, tokens, wt.rows as usize, ox as i32, oy as i32)
    }

    fn qwen(&mut self, m: &ClipModel, px: &Pixels) -> Result<Encoded> {
        let p = m.patch_size as usize;
        let mg = m.n_merge as usize;
        if !px.width.is_multiple_of(p * mg) || !px.height.is_multiple_of(p * mg) {
            return Err(Error::invalid(format!(
                "image {}x{} is not a multiple of {}",
                px.width,
                px.height,
                p * mg
            )));
        }
        let gx = px.width / p;
        let gy = px.height / p;
        let t = gx * gy;
        let e = m.n_embd as usize;
        let rms = m.projector == Projector::Qwen25vl;
        let mut oy = vec![0i32; t];
        let mut ox = vec![0i32; t];
        let mut n = 0;
        let mut y = 0;
        while y < gy {
            let mut x = 0;
            while x < gx {
                for dy in 0..mg {
                    for dx in 0..mg {
                        oy[n] = (y + dy) as i32;
                        ox[n] = (x + dx) as i32;
                        n += 1;
                    }
                }
                x += mg;
            }
            y += mg;
        }
        let mm = mg * mg;
        let bw = gx / mg;
        let bh = gy / mg;
        let mut block_order = vec![0usize; bw * bh];
        let lo = vec![0i32; t];
        let hi = vec![t as i32; t];
        let mut lo_w: Option<Vec<i32>> = None;
        let mut hi_w: Option<Vec<i32>> = None;
        if m.n_wa_pattern > 0 {
            let ws = if m.window_size > 0 { m.window_size as usize } else { 112 };
            let gw = (ws / p / mg).max(1);
            let mut lw = vec![0i32; t];
            let mut hw = vec![0i32; t];
            let mut dst = 0usize;
            let mut wy = 0usize;
            while wy < bh {
                let mut wx = 0usize;
                while wx < bw {
                    let wh = gw.min(bh - wy);
                    let wwid = gw.min(bw - wx);
                    let start = dst * mm;
                    for dy in 0..wh {
                        for dx in 0..wwid {
                            block_order[dst] = (wy + dy) * bw + (wx + dx);
                            dst += 1;
                        }
                    }
                    for i in start..dst * mm {
                        lw[i] = start as i32;
                        hw[i] = (dst * mm) as i32;
                    }
                    wx += gw;
                }
                wy += gw;
            }
            let mut ny = vec![0i32; t];
            let mut nx = vec![0i32; t];
            for d in 0..bw * bh {
                let src = block_order[d] * mm;
                ny[d * mm..(d + 1) * mm].copy_from_slice(&oy[src..src + mm]);
                nx[d * mm..(d + 1) * mm].copy_from_slice(&ox[src..src + mm]);
            }
            oy = ny;
            ox = nx;
            lo_w = Some(lw);
            hi_w = Some(hw);
        } else {
            for (i, b) in block_order.iter_mut().enumerate() {
                *b = i;
            }
        }
        let k_pad = (3 * p * p).div_ceil(4) * 4;
        let pw = self.derived_weight("patch", |s| {
            s.patch_weights(m, k_pad, &["v.patch_embd.weight", "v.patch_embd.weight.1"])
        })?;
        let patches = self.scratch("patches", 4 * (t * k_pad) as u64)?;
        let unfolded = Self::unfold(px, &oy, &ox, k_pad, p);
        patches.write_f32(0, &unfolded);
        let x = self.scratch("x", 4 * (t * e) as u64)?;
        // rotary table: per row the cos / sin of its (y, x) position
        let dh = e / m.n_head as usize;
        let half = dh / 2;
        let quarter = dh / 4;
        let mut cs = vec![0f32; t * half * 2];
        let mut inv = vec![0f64; quarter];
        for (j, v) in inv.iter_mut().enumerate() {
            *v = 1.0 / 10000.0f64.powf(2.0 * j as f64 / half as f64);
        }
        for r in 0..t {
            for j in 0..quarter {
                let a = f64::from(oy[r]) * inv[j];
                let b = f64::from(ox[r]) * inv[j];
                cs[(r * half + j) * 2] = a.cos() as f32;
                cs[(r * half + j) * 2 + 1] = a.sin() as f32;
                cs[(r * half + quarter + j) * 2] = b.cos() as f32;
                cs[(r * half + quarter + j) * 2 + 1] = b.sin() as f32;
            }
        }
        let csb = self.scratch("cs", 4 * cs.len() as u64)?;
        csb.write_f32(0, &cs);
        let lob = self.scratch("lo", 4 * t as u64)?;
        let hib = self.scratch("hi", 4 * t as u64)?;
        lob.write_i32(0, &lo);
        hib.write_i32(0, &hi);
        let lowb = match &lo_w {
            Some(v) => {
                let b = self.scratch("loW", 4 * t as u64)?;
                b.write_i32(0, v);
                Some(b)
            }
            None => None,
        };
        let hiwb = match &hi_w {
            Some(v) => {
                let b = self.scratch("hiW", 4 * t as u64)?;
                b.write_i32(0, v);
                Some(b)
            }
            None => None,
        };
        let tokens = t / mm;
        let feat = e * mm;
        let w0 = self.named_weight(m, "mm.0.weight")?;
        let w2 = self.named_weight(m, "mm.2.weight")?;
        let hid = self.scratch("hid", 4 * tokens as u64 * w0.rows as u64)?;
        let merged = self.scratch("out", 4 * tokens as u64 * w2.rows as u64)?;
        self.k.begin().map_err(metal_err)?;
        let res = (|| -> Result<usize> {
            let bias = self.cached_vec_buf(m, "v.patch_embd.bias")?;
            self.gemm(&patches, pw, bias.as_ref(), &x, t as i32, k_pad as i32, e as i32, 0, false)?;
            if m.projector == Projector::Qwen3vl {
                // learned positions, interpolated to this grid
                let posb = self.scratch("pos", 4 * (t * e) as u64)?;
                let ip = ClipCpu::interpolated_positions(
                    &m.mat("v.position_embd.weight")?,
                    gx as i32,
                    gy as i32,
                    &oy,
                    &ox,
                )?;
                posb.write_f32(0, &ip);
                self.add(&x, &posb, t * e)?;
            }
            if let Some(pre_w) = self.cached_vec_buf(m, "v.pre_ln.weight")? {
                let pre_b = self.cached_vec_buf(m, "v.pre_ln.bias")?;
                self.norm_buf(rms, &x, &x, Some(&pre_w), pre_b.as_ref(), t, e, m.eps)?;
            }
            let _ds_norm = self.scratch("dsNorm", 4 * (t * e) as u64)?;
            let n_deep = self.blocks(
                m,
                &x,
                t,
                rms,
                Some(&csb),
                &lob,
                &hib,
                lowb.as_ref(),
                hiwb.as_ref(),
                m.projector == Projector::Qwen3vl,
            )?;
            if let Some(post_w) = self.cached_vec_buf(m, "v.post_ln.weight")? {
                let post_b = self.cached_vec_buf(m, "v.post_ln.bias")?;
                self.norm_buf(rms, &x, &x, Some(&post_w), post_b.as_ref(), t, e, m.eps)?;
            }
            let b0 = self.cached_vec_buf(m, "mm.0.bias")?;
            self.gemm(&x, w0, b0.as_ref(), &hid, tokens as i32, feat as i32, w0.rows, 1, false)?;
            let b2 = self.cached_vec_buf(m, "mm.2.bias")?;
            self.gemm(&hid, w2, b2.as_ref(), &merged, tokens as i32, w0.rows, w2.rows, 0, false)?;
            Ok(n_deep)
        })();
        let n_deep = match res {
            Ok(n) => n,
            Err(e) => {
                self.k.abort();
                return Err(e);
            }
        };
        self.k.commit_and_wait().map_err(metal_err)?;
        let out_all = merged.read_f32(0, tokens * w2.rows as usize);
        let out = if m.n_wa_pattern > 0 {
            // back to raster order of the merged grid
            let mut out = vec![0f32; out_all.len()];
            let dim = w2.rows as usize;
            for d in 0..tokens {
                let dst = block_order[d] * dim;
                out[dst..dst + dim].copy_from_slice(&out_all[d * dim..(d + 1) * dim]);
            }
            out
        } else {
            out_all
        };
        let mut deep = None;
        if n_deep > 0 {
            let mut ds = Vec::with_capacity(n_deep);
            let len = tokens * w2.rows as usize;
            for j in 0..n_deep {
                let b = self.scratch(&format!("ds{j}"), 0)?;
                ds.push(b.read_f32(0, len));
            }
            deep = Some(ds);
        }
        Ok(Encoded::new(out, tokens, bw as i32, bh as i32, deep))
    }

    /// Waits for the command buffer and reads the result.
    fn finish(&mut self, out: &Buffer, tokens: usize, dim: usize, nx: i32, ny: i32) -> Result<Encoded> {
        self.k.commit_and_wait().map_err(metal_err)?;
        let res = out.read_f32(0, tokens * dim);
        Ok(Encoded::new(res, tokens, nx, ny, None))
    }
}
