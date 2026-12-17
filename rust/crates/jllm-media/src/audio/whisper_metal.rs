//! Port of `audio/WhisperMetal.java`: Whisper on the GPU.
//!
//! The encoder (the two convolutions as products over patches, the transformer layers, the final norm and the
//! cross-attention keys and values of every decoder layer) runs as one command buffer of `audio.metal` kernels. The
//! decoder runs there too when the model is wide enough to pay (`audio.metal.decoder`: `auto` = d_model of 768 or
//! more), one command buffer per chunk of at most `DEC_CHUNK` tokens: embedding lookup, per layer the layer norms,
//! projections, attention against the session's self-attention and cross-attention caches and the feed-forward block,
//! and the tied output projection of the last token. Smaller models decode on [`WhisperCpu`] from the keys and values
//! the GPU wrote (copied out of the shared buffers).
//!
//! Linear layers use half-precision weight tiles with float activations and accumulators by default; `exact` keeps
//! float weight tiles everywhere. Attention products always use float tiles (`wh_gemm_ff`). All GPU work is serialised
//! by the one `state` mutex (the dispatch scratch is shared), as Java's `ReentrantLock`.
//!
//! What differs from Java: the A2 [`WhisperWeights`] hold every matrix as resident floats (the Java code keeps the
//! checkpoint's raw f16 / f32 tensors and wraps them zero-copy). The upload therefore converts the resident floats to
//! half buffers by default or uploads them as float buffers in `exact` mode. For an f16 checkpoint the half round trip
//! `f16 -> f32 -> f16` is exact and the float path uses the same f16 values, so the numbers are the same; only the
//! zero-copy mapping and the memory are not. The dispatch helpers (`GpuCtx.run` in Java) live on [`MetalKernels`] in
//! `jllm-metal` (`kernels/writers.rs`), and the GPU methods convert `MetalError` to the workspace error. All unsafe is
//! in `jllm-metal`; this module is safe (`#![forbid(unsafe_code)]`).

#![forbid(unsafe_code)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

use jllm_base::{Error, Result};
use jllm_formats::halves::f32_to_f16;
use jllm_metal::constants::{WH_ACC, WH_BIAS, WH_GELU};
use jllm_metal::kernels::MetalKernels;
use jllm_metal::{Buffer, KernelConfig, Metal};

use super::dense::Mat;
use super::whisper_config::WhisperConfig;
use super::whisper_cpu::WhisperCpu;
use super::whisper_net::{WhisperNet, WhisperSession};
use super::whisper_weights::WhisperWeights;

/// `LayerNorm` epsilon of the released checkpoints.
pub(crate) const LN_EPS: f32 = 1e-5;
/// Tokens per decoder call (longer prompts are fed in pieces).
const DEC_CHUNK: usize = 64;
/// The encoder is submitted every this many layers (without waiting), so no command buffer runs for seconds.
const COMMIT_LAYERS: usize = 3;

/// `Metal.command buffer failed` tests (macOS kills a command buffer when the GPU is too busy to answer the display
/// or has been reset; the pass is idempotent, so it is tried again a little later).
fn transient_(e: &Error) -> bool {
    e.to_string().contains("command buffer failed")
}

fn pause(attempt: usize) {
    eprintln!("whisper: the GPU refused a command buffer, trying again");
    std::thread::sleep(Duration::from_millis(250 * (attempt as u64 + 1)));
}

/// A weight matrix on the GPU: buffer, element type (`half` or float), shape and bias (`None` for none).
#[derive(Clone, Copy)]
struct Gm {
    w: Buffer,
    half: bool,
    rows: i32,
    cols: i32,
    bias: Option<Buffer>,
}

/// An encoder layer on the GPU.
#[derive(Clone, Copy)]
struct GLayer {
    q: Gm,
    k: Gm,
    v: Gm,
    out: Gm,
    fc1: Gm,
    fc2: Gm,
    ln1g: Buffer,
    ln1b: Buffer,
    ln2g: Buffer,
    ln2b: Buffer,
}

/// A decoder layer on the GPU: self-attention (q, k, v, out), cross-attention (q and out; its keys and values are made
/// once per window), FFN, and the three layer norms.
#[derive(Clone, Copy)]
struct DLayer {
    sq: Gm,
    sk: Gm,
    sv: Gm,
    so: Gm,
    cq: Gm,
    co: Gm,
    fc1: Gm,
    fc2: Gm,
    ln1g: Buffer,
    ln1b: Buffer,
    ln2g: Buffer,
    ln2b: Buffer,
    ln3g: Buffer,
    ln3b: Buffer,
}

/// GPU decoder buffers (present only when the decoder runs on the GPU).
struct DecoderState {
    layers: Vec<DLayer>,
    embed: Gm,
    pos: Buffer,
    ln_g: Buffer,
    ln_b: Buffer,
    dx: Buffer,
    dxn: Buffer,
    dq: Buffer,
    dk: Buffer,
    dv: Buffer,
    dqh: Buffer,
    dctx: Buffer,
    dhid: Buffer,
    dscores: Buffer,
    tok_buf: Buffer,
    last_ln: Buffer,
    logits_buf: Buffer,
}

/// One uninitialised scratch buffer of `bytes` (`GpuCtx.buffer`: `Metal.newBuffer(max(16, bytes), false)`).
fn buffer(k: &mut MetalKernels, bytes: u64) -> Result<Buffer> {
    k.scratch(bytes).map_err(Error::other)
}

/// A buffer holding a copy of `data` (`GpuCtx.floats`).
fn floats(k: &mut MetalKernels, data: &[f32]) -> Result<Buffer> {
    let b = buffer(k, 4u64 * data.len() as u64)?;
    if !data.is_empty() {
        b.write_f32(0, data);
    }
    Ok(b)
}

/// Releases the buffers in `bufs` and empties the vector (Java `WhisperMetal.releaseAll` for one set).
fn release_buffers(k: &mut MetalKernels, bufs: &mut Vec<Buffer>) {
    for b in bufs.drain(..) {
        k.release(b);
    }
}

/// A buffer holding `f` converted to half, rounded to nearest even (`Float.floatToFloat16`).
fn to_half_buffer(k: &mut MetalKernels, f: &[f32]) -> Result<Buffer> {
    let b = buffer(k, 2u64 * f.len() as u64)?;
    const CHUNK: usize = 1 << 14;
    let mut bytes = Vec::with_capacity(2 * CHUNK);
    let mut off = 0usize;
    for chunk in f.chunks(CHUNK) {
        bytes.clear();
        for &v in chunk {
            bytes.extend_from_slice(&f32_to_f16(v).to_le_bytes());
        }
        b.write_bytes(off, &bytes);
        off += bytes.len();
    }
    Ok(b)
}

/// Uploads a weight matrix (`WhisperMetal.up`): the bias as floats, the matrix as half unless the checkpoint stored an
/// `F32` matrix and `exact` is on (then as floats). Java additionally wraps an f16 or exact-f32 tensor zero-copy; the
/// A2 [`WhisperWeights`] have no raw tensor mappings, so the bytes are written into a new buffer here (see the module
/// docs). The element type and kernel instantiation are the same as Java's.
fn up(k: &mut MetalKernels, m: &Mat, exact: bool) -> Result<Gm> {
    let bias = match &m.bias {
        Some(b) => Some(floats(k, b)?),
        None => None,
    };
    let half = !exact || !m.source_f32;
    let w = if half {
        to_half_buffer(k, &m.w)?
    } else {
        floats(k, &m.w)?
    };
    let rows = i32::try_from(m.rows).map_err(|_| Error::invalid(format!("matrix has {} rows, too many", m.rows)))?;
    let cols = i32::try_from(m.cols).map_err(|_| Error::invalid(format!("matrix has {} cols, too many", m.cols)))?;
    Ok(Gm { w, half, rows, cols, bias })
}

/// The GPU context and all buffers of one Whisper net: Java's `GpuCtx` plus the `owned` buffers and weights of
/// `WhisperMetal`. `WhisperMetal` owns it behind one mutex.
struct GpuState {
    k: MetalKernels,
    exact: bool,
    conv1: Gm,
    conv2: Gm,
    enc: Vec<GLayer>,
    enc_ln_g: Buffer,
    enc_ln_b: Buffer,
    cross_k: Vec<Gm>,
    cross_v: Vec<Gm>,
    // encoder activations, sized for one window
    mel_buf: Buffer,
    col1: Buffer,
    h1: Buffer,
    col2: Buffer,
    x: Buffer,
    xn: Buffer,
    qb: Buffer,
    kb: Buffer,
    vb: Buffer,
    qh: Buffer,
    kh: Buffer,
    vt: Buffer,
    scores: Buffer,
    ctx: Buffer,
    hid: Buffer,
    enc_out: Buffer,
    // cross-attention keys / values written by the last encode, for the CPU decoder
    cross_kh: Vec<Buffer>,
    cross_vt: Vec<Buffer>,
    // GPU decoder
    dec: Option<DecoderState>,
}

impl GpuState {
    #[allow(clippy::too_many_arguments)]
    fn new(k: MetalKernels, w: &WhisperWeights, exact: bool, gpu_decoder: bool) -> Result<GpuState> {
        let mut k = k;
        let c = &w.cfg;
        let d = c.d_model;
        let frames = c.window_frames();
        let t2 = c.source_pos;
        let heads = c.enc_heads;

        let conv1 = up(&mut k, &w.conv1, exact)?;
        let conv2 = up(&mut k, &w.conv2, exact)?;
        let mut enc = Vec::with_capacity(w.enc.len());
        for l in &w.enc {
            enc.push(GLayer {
                q: up(&mut k, &l.self_attn.q, exact)?,
                k: up(&mut k, &l.self_attn.k, exact)?,
                v: up(&mut k, &l.self_attn.v, exact)?,
                out: up(&mut k, &l.self_attn.out, exact)?,
                fc1: up(&mut k, &l.fc1, exact)?,
                fc2: up(&mut k, &l.fc2, exact)?,
                ln1g: floats(&mut k, &l.self_attn.ln_gamma)?,
                ln1b: floats(&mut k, &l.self_attn.ln_beta)?,
                ln2g: floats(&mut k, &l.ffn_ln_gamma)?,
                ln2b: floats(&mut k, &l.ffn_ln_beta)?,
            });
        }
        let enc_ln_g = floats(&mut k, &w.enc_ln_gamma)?;
        let enc_ln_b = floats(&mut k, &w.enc_ln_beta)?;

        let mut cross_k = Vec::with_capacity(w.dec.len());
        let mut cross_v = Vec::with_capacity(w.dec.len());
        let mut cross_kh = Vec::new();
        let mut cross_vt = Vec::new();
        for (i, l) in w.dec.iter().enumerate() {
            let cross = l
                .cross
                .as_ref()
                .ok_or_else(|| Error::invalid(format!("decoder layer {i} has no cross-attention")))?;
            cross_k.push(up(&mut k, &cross.k, exact)?);
            cross_v.push(up(&mut k, &cross.v, exact)?);
            if !gpu_decoder {
                cross_kh.push(buffer(&mut k, 4u64 * (t2 * d) as u64)?);
                cross_vt.push(buffer(&mut k, 4u64 * (t2 * d) as u64)?);
            }
        }

        let mel_buf = buffer(&mut k, 4u64 * (c.n_mels * frames) as u64)?;
        let col1 = buffer(&mut k, 4u64 * (frames * c.n_mels * 3) as u64)?;
        let h1 = buffer(&mut k, 4u64 * (frames * d) as u64)?;
        let col2 = buffer(&mut k, 4u64 * (t2 * d * 3) as u64)?;
        let x = buffer(&mut k, 4u64 * (t2 * d) as u64)?;
        let xn = buffer(&mut k, 4u64 * (t2 * d) as u64)?;
        let qb = buffer(&mut k, 4u64 * (t2 * d) as u64)?;
        let kb = buffer(&mut k, 4u64 * (t2 * d) as u64)?;
        let vb = buffer(&mut k, 4u64 * (t2 * d) as u64)?;
        let qh = buffer(&mut k, 4u64 * (t2 * d) as u64)?;
        let kh = buffer(&mut k, 4u64 * (t2 * d) as u64)?;
        let vt = buffer(&mut k, 4u64 * (t2 * d) as u64)?;
        let scores = buffer(&mut k, 4u64 * (heads * t2 * t2) as u64)?;
        let ctx = buffer(&mut k, 4u64 * (t2 * d) as u64)?;
        let hid = buffer(&mut k, 4u64 * (t2 * c.enc_ffn.max(1)) as u64)?;
        let enc_out = buffer(&mut k, 4u64 * (t2 * d) as u64)?;

        let dec = if gpu_decoder {
            let mut layers = Vec::with_capacity(w.dec.len());
            for (i, l) in w.dec.iter().enumerate() {
                let cross = l
                    .cross
                    .as_ref()
                    .ok_or_else(|| Error::invalid(format!("decoder layer {i} has no cross-attention")))?;
                layers.push(DLayer {
                    sq: up(&mut k, &l.self_attn.q, exact)?,
                    sk: up(&mut k, &l.self_attn.k, exact)?,
                    sv: up(&mut k, &l.self_attn.v, exact)?,
                    so: up(&mut k, &l.self_attn.out, exact)?,
                    cq: up(&mut k, &cross.q, exact)?,
                    co: up(&mut k, &cross.out, exact)?,
                    fc1: up(&mut k, &l.fc1, exact)?,
                    fc2: up(&mut k, &l.fc2, exact)?,
                    ln1g: floats(&mut k, &l.self_attn.ln_gamma)?,
                    ln1b: floats(&mut k, &l.self_attn.ln_beta)?,
                    ln2g: floats(&mut k, &cross.ln_gamma)?,
                    ln2b: floats(&mut k, &cross.ln_beta)?,
                    ln3g: floats(&mut k, &l.ffn_ln_gamma)?,
                    ln3b: floats(&mut k, &l.ffn_ln_beta)?,
                });
            }
            let embed = up(&mut k, &w.embed, exact)?;
            let pos = floats(&mut k, &w.dec_pos)?;
            let ln_g = floats(&mut k, &w.dec_ln_gamma)?;
            let ln_b = floats(&mut k, &w.dec_ln_beta)?;
            let dh = c.dec_heads;
            Some(DecoderState {
                layers,
                embed,
                pos,
                ln_g,
                ln_b,
                dx: buffer(&mut k, 4u64 * (DEC_CHUNK * d) as u64)?,
                dxn: buffer(&mut k, 4u64 * (DEC_CHUNK * d) as u64)?,
                dq: buffer(&mut k, 4u64 * (DEC_CHUNK * d) as u64)?,
                dk: buffer(&mut k, 4u64 * (DEC_CHUNK * d) as u64)?,
                dv: buffer(&mut k, 4u64 * (DEC_CHUNK * d) as u64)?,
                dqh: buffer(&mut k, 4u64 * (DEC_CHUNK * d) as u64)?,
                dctx: buffer(&mut k, 4u64 * (DEC_CHUNK * d) as u64)?,
                dhid: buffer(&mut k, 4u64 * (DEC_CHUNK * c.dec_ffn) as u64)?,
                dscores: buffer(&mut k, 4u64 * (dh * DEC_CHUNK * t2.max(c.target_pos)) as u64)?,
                tok_buf: buffer(&mut k, 4u64 * DEC_CHUNK as u64)?,
                last_ln: buffer(&mut k, 4u64 * d as u64)?,
                logits_buf: buffer(&mut k, 4u64 * c.vocab as u64)?,
            })
        } else {
            None
        };

        Ok(GpuState {
            k,
            exact,
            conv1,
            conv2,
            enc,
            enc_ln_g,
            enc_ln_b,
            cross_k,
            cross_v,
            mel_buf,
            col1,
            h1,
            col2,
            x,
            xn,
            qb,
            kb,
            vb,
            qh,
            kh,
            vt,
            scores,
            ctx,
            hid,
            enc_out,
            cross_kh,
            cross_vt,
            dec,
        })
    }

    /// `WhisperMetal.linear`: `out[t][r] (+)= act(bias + x[t] . w[r])` for a weight matrix on the GPU.
    fn linear(&mut self, m: &Gm, input: Buffer, out: Buffer, ntok: i32, flags: i32) -> Result<()> {
        let kernel = match (m.half, self.exact) {
            (true, true) => "wh_gemm_hf",
            (true, false) => "wh_gemm_hh",
            (false, true) => "wh_gemm_ff",
            (false, false) => "wh_gemm_fh",
        };
        let fl = flags | if m.bias.is_some() { WH_BIAS } else { 0 };
        self.k
            .wh_gemm(
                kernel,
                m.rows,
                m.cols,
                ntok,
                m.cols,
                m.cols,
                m.rows,
                fl,
                0,
                0,
                0,
                1,
                &m.w,
                &input,
                &out,
                m.bias.as_ref(),
            )
            .map_err(Error::other)
    }

    /// `WhisperMetal.layerNorm` at byte `x_off` of `input`.
    #[allow(clippy::too_many_arguments)]
    fn layer_norm_at(
        &mut self,
        input: Buffer,
        x_off: u64,
        out: Buffer,
        gamma: Buffer,
        beta: Option<Buffer>,
        n: i32,
        d: i32,
    ) -> Result<()> {
        self.k
            .wh_layernorm(&input, x_off, &out, &gamma, beta.as_ref(), n, d, LN_EPS)
            .map_err(Error::other)
    }

    fn layer_norm(&mut self, input: Buffer, out: Buffer, gamma: Buffer, beta: Option<Buffer>, n: i32, d: i32) -> Result<()> {
        self.layer_norm_at(input, 0, out, gamma, beta, n, d)
    }

    /// `WhisperMetal.attention`: batched attention of `n` query rows (`q[h][n][hd]`, scaled) over `len` keys
    /// (`k[h][cap][hd]`, `v[h][hd][cap]`): `S = Q K^T`, softmax (causal from `pos0` when `causal`), `ctx[n][d] = P V`.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &mut self,
        q: Buffer,
        k: Buffer,
        v: Buffer,
        s: Buffer,
        out: Buffer,
        n: i32,
        len: i32,
        heads: i32,
        hd: i32,
        cap: i32,
        causal: bool,
        pos0: i32,
    ) -> Result<()> {
        let d = heads * hd;
        self.k
            .wh_gemm(
                "wh_gemm_ff",
                len,
                hd,
                n,
                hd,
                hd,
                len,
                0,
                cap * hd,
                n * hd,
                n * len,
                heads,
                &k,
                &q,
                &s,
                None,
            )
            .map_err(Error::other)?;
        self.k
            .wh_softmax(&s, n, heads, len, causal, pos0)
            .map_err(Error::other)?;
        self.k
            .wh_gemm(
                "wh_gemm_ff",
                hd,
                len,
                n,
                cap,
                len,
                d,
                0,
                hd * cap,
                n * len,
                hd,
                heads,
                &v,
                &s,
                &out,
                None,
            )
            .map_err(Error::other)?;
        Ok(())
    }

    fn im2col_mel(&mut self, mel: Buffer, col: Buffer, t: i32, c: i32, tin: i32) -> Result<()> {
        self.k.wh_im2col_mel(&mel, &col, t, c, tin).map_err(Error::other)
    }

    fn im2col_s2(&mut self, h: Buffer, col: Buffer, t: i32, c: i32, tin: i32) -> Result<()> {
        self.k.wh_im2col_s2(&h, &col, t, c, tin).map_err(Error::other)
    }

    #[allow(clippy::too_many_arguments)]
    fn split_heads(
        &mut self,
        q: Buffer,
        k: Buffer,
        v: Buffer,
        qh: Buffer,
        kh: Buffer,
        vt: Buffer,
        n: i32,
        heads: i32,
        hd: i32,
        cap: i32,
        pos0: i32,
        scale: f32,
        do_q: bool,
        do_kv: bool,
    ) -> Result<()> {
        self.k
            .wh_split_heads(&q, &k, &v, &qh, &kh, &vt, n, heads, hd, cap, pos0, scale, do_q, do_kv)
            .map_err(Error::other)
    }

    #[allow(clippy::too_many_arguments)]
    fn embed(&mut self, half: bool, table: Buffer, pos: Buffer, tok: Buffer, x: Buffer, n: i32, d: i32, pos0: i32) -> Result<()> {
        self.k
            .wh_embed(half, &table, &pos, &tok, &x, n, d, pos0)
            .map_err(Error::other)
    }
}

/// Whisper on the GPU (`WhisperMetal`). Owns the CPU fallback net, the weights (inside `WhisperCpu`), and the GPU
/// state behind one mutex.
pub struct WhisperMetal {
    cpu: WhisperCpu,
    c: WhisperConfig,
    state: Mutex<GpuState>,
    exact: bool,
    gpu_decoder: bool,
    device: String,
}

impl WhisperMetal {
    /// `new WhisperMetal(w, g, threads, exact, gpuDecoder)` from a Metal context that already compiled `audio.metal`.
    pub fn new(w: WhisperWeights, metal: Metal, threads: usize, exact: bool, gpu_decoder: bool) -> Result<WhisperMetal> {
        let k = MetalKernels::new(metal, LN_EPS, KernelConfig::default()).map_err(Error::other)?;
        WhisperMetal::from_kernels(w, k, threads, exact, gpu_decoder)
    }

    /// Builds the net from a [`MetalKernels`] whose Metal context compiled `audio.metal` (used by the loader).
    pub fn from_kernels(
        w: WhisperWeights,
        k: MetalKernels,
        threads: usize,
        exact: bool,
        gpu_decoder: bool,
    ) -> Result<WhisperMetal> {
        WhisperMetal::from_shared(Arc::new(w), k, threads, exact, gpu_decoder)
    }

    /// As [`from_kernels`](Self::from_kernels), sharing the checkpoint's weights with the model (and its CPU fallback
    /// net). A failed GPU build leaves the caller's `Arc` intact, so `WhisperModel.load` can fall back to the CPU.
    pub fn from_shared(
        w: Arc<WhisperWeights>,
        k: MetalKernels,
        threads: usize,
        exact: bool,
        gpu_decoder: bool,
    ) -> Result<WhisperMetal> {
        let cfg = w.cfg.clone();
        let state = GpuState::new(k, &w, exact, gpu_decoder)?;
        let device = format!(
            "metal ({}{}{})",
            state.k.metal.device_name(),
            if exact { ", exact" } else { "" },
            if gpu_decoder { "" } else { ", decoder on the CPU" }
        );
        let cpu = WhisperCpu::from_shared(w, threads);
        Ok(WhisperMetal {
            cpu,
            c: cfg,
            state: Mutex::new(state),
            exact,
            gpu_decoder,
            device,
        })
    }

    pub fn exact(&self) -> bool {
        self.exact
    }

    pub fn gpu_decoder(&self) -> bool {
        self.gpu_decoder
    }

    /// `WhisperMetal.encodeLocked`: the encoder plus the cross-attention projections of every decoder layer. `st` is
    /// the locked GPU state (Java holds the `ReentrantLock` around the whole call).
    fn encode_locked<'a>(&'a self, st: &mut GpuState, mel: &[Vec<f32>]) -> Result<Box<dyn WhisperSession + 'a>> {
        let c = &self.c;
        let (d, nm, frames, t2) = (c.d_model, c.n_mels, c.window_frames(), c.source_pos);
        let (heads, hd) = (c.enc_heads, c.enc_head_dim());
        if mel.len() != nm || mel.iter().any(|row| row.len() != frames) {
            return Err(Error::invalid(format!("mel must be {nm} x {frames}")));
        }
        for (i, row) in mel.iter().enumerate() {
            st.mel_buf.write_f32(i * frames, row);
        }
        let w = self.cpu.weights();
        if w.enc_pos.len() < t2 * d {
            return Err(Error::invalid(format!(
                "encoder positions have {} values, need {}",
                w.enc_pos.len(),
                t2 * d
            )));
        }
        st.x.write_f32(0, &w.enc_pos[..t2 * d]);

        // a GPU decoder session owns the cross-attention buffers (the next encode must not overwrite them)
        let mut session_cross_k: Vec<Buffer> = Vec::new();
        let mut session_cross_v: Vec<Buffer> = Vec::new();
        if self.gpu_decoder {
            session_cross_k.reserve(c.dec_layers);
            session_cross_v.reserve(c.dec_layers);
            for _ in 0..c.dec_layers {
                session_cross_k.push(buffer(&mut st.k, 4u64 * (t2 * d) as u64)?);
                session_cross_v.push(buffer(&mut st.k, 4u64 * (t2 * d) as u64)?);
            }
        }

        st.k.begin().map_err(Error::other)?;
        let dispatched = (|| -> Result<()> {
            let (di, ni, fi, ti) = (d as i32, nm as i32, frames as i32, t2 as i32);
            let (hi, hdi) = (heads as i32, hd as i32);
            st.im2col_mel(st.mel_buf, st.col1, fi, ni, fi)?;
            let conv1 = st.conv1;
            st.linear(&conv1, st.col1, st.h1, fi, WH_GELU)?;
            st.im2col_s2(st.h1, st.col2, ti, di, fi)?;
            let conv2 = st.conv2;
            st.linear(&conv2, st.col2, st.x, ti, WH_GELU | WH_ACC)?;
            let scale = (1.0 / (hd as f64).sqrt()) as f32;
            let enc_layers = st.enc.len();
            for layer_no in 0..enc_layers {
                if layer_no % COMMIT_LAYERS == COMMIT_LAYERS - 1 {
                    st.k.commit().map_err(Error::other)?;
                }
                let l = st.enc[layer_no];
                st.layer_norm(st.x, st.xn, l.ln1g, Some(l.ln1b), ti, di)?;
                st.linear(&l.q, st.xn, st.qb, ti, 0)?;
                st.linear(&l.k, st.xn, st.kb, ti, 0)?;
                st.linear(&l.v, st.xn, st.vb, ti, 0)?;
                st.split_heads(
                    st.qb, st.kb, st.vb, st.qh, st.kh, st.vt, ti, hi, hdi, ti, 0, scale, true, true,
                )?;
                st.attention(st.qh, st.kh, st.vt, st.scores, st.ctx, ti, ti, hi, hdi, ti, false, 0)?;
                st.linear(&l.out, st.ctx, st.x, ti, WH_ACC)?;
                st.layer_norm(st.x, st.xn, l.ln2g, Some(l.ln2b), ti, di)?;
                st.linear(&l.fc1, st.xn, st.hid, ti, WH_GELU)?;
                st.linear(&l.fc2, st.hid, st.x, ti, WH_ACC)?;
            }
            st.layer_norm(st.x, st.enc_out, st.enc_ln_g, Some(st.enc_ln_b), ti, di)?;
            let dh = c.dec_heads as i32;
            let dhd = c.dec_head_dim() as i32;
            for i in 0..c.dec_layers {
                let ck_m = st.cross_k[i];
                let cv_m = st.cross_v[i];
                st.linear(&ck_m, st.enc_out, st.kb, ti, 0)?;
                st.linear(&cv_m, st.enc_out, st.vb, ti, 0)?;
                let (ck, cv) = if self.gpu_decoder {
                    (session_cross_k[i], session_cross_v[i])
                } else {
                    (st.cross_kh[i], st.cross_vt[i])
                };
                st.split_heads(
                    st.qb, st.kb, st.vb, st.qh, ck, cv, ti, dh, dhd, ti, 0, 1.0, false, true,
                )?;
            }
            Ok(())
        })();

        if let Err(e) = dispatched {
            st.k.abort();
            if self.gpu_decoder {
                release_buffers(&mut st.k, &mut session_cross_k);
                release_buffers(&mut st.k, &mut session_cross_v);
            }
            return Err(e);
        }
        if let Err(e) = st.k.commit_and_wait() {
            if self.gpu_decoder {
                release_buffers(&mut st.k, &mut session_cross_k);
                release_buffers(&mut st.k, &mut session_cross_v);
            }
            return Err(Error::other(e));
        }

        let enc_arr = st.enc_out.read_f32(0, t2 * d);
        if self.gpu_decoder {
            let mut self_k = Vec::with_capacity(c.dec_layers);
            let mut self_vt = Vec::with_capacity(c.dec_layers);
            for _ in 0..c.dec_layers {
                match buffer(&mut st.k, 4u64 * (c.target_pos * d) as u64) {
                    Ok(b) => self_k.push(b),
                    Err(e) => {
                        for b in self_k.drain(..) {
                            st.k.release(b);
                        }
                        release_buffers(&mut st.k, &mut session_cross_k);
                        release_buffers(&mut st.k, &mut session_cross_v);
                        return Err(e);
                    }
                }
            }
            for _ in 0..c.dec_layers {
                match buffer(&mut st.k, 4u64 * (c.target_pos * d) as u64) {
                    Ok(b) => self_vt.push(b),
                    Err(e) => {
                        for b in self_k.drain(..).chain(self_vt.drain(..)) {
                            st.k.release(b);
                        }
                        release_buffers(&mut st.k, &mut session_cross_k);
                        release_buffers(&mut st.k, &mut session_cross_v);
                        return Err(e);
                    }
                }
            }
            return Ok(Box::new(GpuSession {
                net: self,
                enc: enc_arr,
                cross_k: session_cross_k,
                cross_v: session_cross_v,
                self_k,
                self_vt,
            }));
        }

        let mut ck_arr = Vec::with_capacity(c.dec_layers);
        let mut cv_arr = Vec::with_capacity(c.dec_layers);
        for i in 0..c.dec_layers {
            ck_arr.push(st.cross_kh[i].read_f32(0, t2 * d));
            cv_arr.push(st.cross_vt[i].read_f32(0, t2 * d));
        }
        self.cpu.session_of(&enc_arr, Some(&ck_arr), Some(&cv_arr))
    }

    /// One decoder chunk over `n <= DEC_CHUNK` tokens at positions `[pos, pos + n)`; logits of the last token when
    /// asked. Java `WhisperMetal.chunk(GpuSession, int[], int, int, int, float[])`.
    fn chunk(
        &self,
        st: &mut GpuState,
        s: &GpuSession<'_>,
        tokens: &[usize],
        pos: usize,
        mut logits: Option<&mut [f32]>,
    ) -> Result<()> {
        let c = &self.c;
        let (d, ti) = (c.d_model, c.source_pos as i32);
        let n = tokens.len();
        let (heads, hd) = (c.dec_heads as i32, c.dec_head_dim() as i32);
        let cap = c.target_pos as i32;
        let scale = (1.0 / (c.dec_head_dim() as f64).sqrt()) as f32;
        let dec = st
            .dec
            .as_ref()
            .ok_or_else(|| Error::invalid("the decoder is not on the GPU"))?;
        let (dx, dxn, dq, dk, dv, dqh, dctx, dhid, dscores, tok_buf, last_ln, logits_buf, embed, dec_pos, ln_g, ln_b) = (
            dec.dx,
            dec.dxn,
            dec.dq,
            dec.dk,
            dec.dv,
            dec.dqh,
            dec.dctx,
            dec.dhid,
            dec.dscores,
            dec.tok_buf,
            dec.last_ln,
            dec.logits_buf,
            dec.embed,
            dec.pos,
            dec.ln_g,
            dec.ln_b,
        );
        let layers = dec.layers.len();
        let toks: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        tok_buf.write_i32(0, &toks);

        st.k.begin().map_err(Error::other)?;
        let dispatched = (|| -> Result<()> {
            let di = d as i32;
            st.embed(embed.half, embed.w, dec_pos, tok_buf, dx, n as i32, di, pos as i32)?;
            for li in 0..layers {
                let l = st.dec.as_ref().expect("decoder state").layers[li];
                st.layer_norm(dx, dxn, l.ln1g, Some(l.ln1b), n as i32, di)?;
                st.linear(&l.sq, dxn, dq, n as i32, 0)?;
                st.linear(&l.sk, dxn, dk, n as i32, 0)?;
                st.linear(&l.sv, dxn, dv, n as i32, 0)?;
                st.split_heads(
                    dq, dk, dv, dqh, s.self_k[li], s.self_vt[li], n as i32, heads, hd, cap, pos as i32, scale, true, true,
                )?;
                st.attention(
                    dqh,
                    s.self_k[li],
                    s.self_vt[li],
                    dscores,
                    dctx,
                    n as i32,
                    (pos + n) as i32,
                    heads,
                    hd,
                    cap,
                    true,
                    pos as i32,
                )?;
                st.linear(&l.so, dctx, dx, n as i32, WH_ACC)?;
                st.layer_norm(dx, dxn, l.ln2g, Some(l.ln2b), n as i32, di)?;
                st.linear(&l.cq, dxn, dq, n as i32, 0)?;
                st.split_heads(
                    dq, dk, dv, dqh, s.self_k[li], s.self_vt[li], n as i32, heads, hd, cap, 0, scale, true, false,
                )?;
                st.attention(
                    dqh,
                    s.cross_k[li],
                    s.cross_v[li],
                    dscores,
                    dctx,
                    n as i32,
                    ti,
                    heads,
                    hd,
                    ti,
                    false,
                    0,
                )?;
                st.linear(&l.co, dctx, dx, n as i32, WH_ACC)?;
                st.layer_norm(dx, dxn, l.ln3g, Some(l.ln3b), n as i32, di)?;
                st.linear(&l.fc1, dxn, dhid, n as i32, WH_GELU)?;
                st.linear(&l.fc2, dhid, dx, n as i32, WH_ACC)?;
            }
            if logits.is_some() {
                st.layer_norm_at(dx, 4 * (n - 1) as u64 * d as u64, last_ln, ln_g, Some(ln_b), 1, di)?;
                st.linear(&embed, last_ln, logits_buf, 1, 0)?;
            }
            Ok(())
        })();
        if let Err(e) = dispatched {
            st.k.abort();
            return Err(e);
        }
        st.k.commit_and_wait().map_err(Error::other)?;
        if let Some(dst) = logits.as_mut() {
            let got = logits_buf.read_f32(0, c.vocab);
            dst.copy_from_slice(&got);
        }
        Ok(())
    }
}

impl WhisperNet for WhisperMetal {
    fn config(&self) -> &WhisperConfig {
        &self.c
    }

    fn name(&self) -> String {
        self.device.clone()
    }

    fn encode<'a>(&'a self, mel: &[Vec<f32>]) -> Result<Box<dyn WhisperSession + 'a>> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut attempt = 0usize;
        loop {
            match self.encode_locked(&mut st, mel) {
                Ok(session) => return Ok(session),
                Err(e) => {
                    if !transient_(&e) || attempt >= 2 {
                        return Err(e);
                    }
                    pause(attempt);
                    attempt += 1;
                }
            }
        }
    }
}

/// One window's GPU decoder session: the encoder output, the session's cross-attention keys and values (on the GPU),
/// and the self-attention caches. Dropping it releases the four sets of buffers, as `GpuSession.close` does.
struct GpuSession<'a> {
    net: &'a WhisperMetal,
    enc: Vec<f32>,
    cross_k: Vec<Buffer>,
    cross_v: Vec<Buffer>,
    self_k: Vec<Buffer>,
    self_vt: Vec<Buffer>,
}

impl WhisperSession for GpuSession<'_> {
    fn decode(&mut self, tokens: &[usize], pos: usize, logits: &mut [f32]) -> Result<()> {
        let c = &self.net.c;
        let n = tokens.len();
        if pos + n > c.target_pos {
            return Err(Error::invalid(format!(
                "decoder positions {pos}..{} exceed {}",
                pos + n,
                c.target_pos
            )));
        }
        if logits.len() != c.vocab {
            return Err(Error::invalid(format!(
                "logits buffer has {} values, the vocabulary has {}",
                logits.len(),
                c.vocab
            )));
        }
        if let Some(&bad) = tokens.iter().find(|&&t| t >= c.vocab) {
            return Err(Error::invalid(format!(
                "token {bad} is outside the vocabulary of {}",
                c.vocab
            )));
        }
        if n == 0 {
            return Ok(());
        }
        let mut st = self.net.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut done = 0usize;
        while done < n {
            let m = DEC_CHUNK.min(n - done);
            let mut attempt = 0usize;
            loop {
                let last = done + m == n;
                let r = if last {
                    self.net
                        .chunk(&mut st, self, &tokens[done..done + m], pos + done, Some(logits))
                } else {
                    self.net
                        .chunk(&mut st, self, &tokens[done..done + m], pos + done, None)
                };
                match r {
                    Ok(()) => break,
                    Err(e) => {
                        if !transient_(&e) || attempt >= 2 {
                            return Err(e);
                        }
                        pause(attempt);
                        attempt += 1;
                    }
                }
            }
            done += m;
        }
        Ok(())
    }

    fn cross_attention(&mut self, tokens: &[usize], heads: &[(usize, usize)]) -> Result<Vec<Vec<f32>>> {
        let c = &self.net.c;
        let (t2, d) = (c.source_pos, c.d_model);
        let mut ck = Vec::with_capacity(c.dec_layers);
        let mut cv = Vec::with_capacity(c.dec_layers);
        {
            let _st = self.net.state.lock().unwrap_or_else(|e| e.into_inner());
            for i in 0..c.dec_layers {
                ck.push(self.cross_k[i].read_f32(0, t2 * d));
                cv.push(self.cross_v[i].read_f32(0, t2 * d));
            }
        }
        let mut s = self.net.cpu.session_of(&self.enc, Some(&ck), Some(&cv))?;
        s.cross_attention(tokens, heads)
    }

    fn encoder_output(&self) -> &[f32] {
        &self.enc
    }
}

impl Drop for GpuSession<'_> {
    fn drop(&mut self) {
        let mut st = self.net.state.lock().unwrap_or_else(|e| e.into_inner());
        for b in self
            .cross_k
            .drain(..)
            .chain(self.cross_v.drain(..))
            .chain(self.self_k.drain(..))
            .chain(self.self_vt.drain(..))
        {
            st.k.release(b);
        }
    }
}
