//! Port of `diffusion/WanTransformer.java`: `WanTransformer3DModel` of Wan 2.1 (text-to-video), read from the
//! diffusers checkpoint: a diffusion transformer over the tokens of a video latent. It predicts the velocity
//! `v = ε − x₀` of a flow-matching model.
//!
//! ```text
//!   tokens  = patchify(latent [F, h, w, C])            2 × 2 patches of one frame → [F·h/2·w/2, 4·C] → linear → [N, dim]
//!   temb    = MLP(sinusoidal(t));  tproj = Linear(silu(temb)) → 6 chunks of dim (shift, scale, gate ×2)
//!   text    = Linear(gelu_tanh(Linear(umt5 embeddings [L, 4096])))                                    → [L, dim]
//!   block:  x += gate₁ · SelfAttn(modulate(LN(x)), 3-D rotary positions, RMS-normed q and k over all heads)
//!           x +=         CrossAttn(LN_affine(x), text)                                                (RMS-normed q and k)
//!           x += gate₂ · FFN(modulate(LN(x)))                                                        (linear, GELU tanh, linear)
//!   out:    proj_out(modulate(LN(x))) → unpatchify → [F, h, w, out_channels]
//! ```
//!
//! Every parameter `scale_shift_table [6, dim]` of a block is added to the time projection before it is used as shift,
//! scale or gate. The 3-D rotary embedding splits each head's 128 channels into 44 for the frame axis and 42 + 42 for
//! height and width. The Rust module uses the same tensor layouts, config keys, weight names and loops as Java; the
//! trace switch is the environment variable `JLLM_WAN_TRACE=true` (Java's `-Djllm.wan.trace=true`).

#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::OnceLock;

use jllm_base::{Error, Result};

use super::checkpoint::{Checkpoint, Loader};
use super::ops::{Act, Ops, Tensor};
use super::unet::UNet;
use crate::javamath::io_err;

struct Attn {
    q: Tensor,
    qb: Tensor,
    k: Tensor,
    kb: Tensor,
    v: Tensor,
    vb: Tensor,
    o: Tensor,
    ob: Tensor,
    nq: Tensor,
    nk: Tensor,
}

struct Block {
    table: Tensor,
    a1: Attn,
    a2: Attn,
    n2g: Tensor,
    n2b: Tensor,
    f0w: Tensor,
    f0b: Tensor,
    f2w: Tensor,
    f2b: Tensor,
}

fn trace_enabled() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| {
        matches!(
            std::env::var("JLLM_WAN_TRACE").as_deref(),
            Ok("true") | Ok("TRUE") | Ok("1")
        )
    })
}

/// The Wan 2.1 diffusion transformer (Java `WanTransformer`).
pub struct WanTransformer<'a> {
    ops: &'a dyn Ops,
    ckpt: Checkpoint,
    pub dim: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub text_dim: usize,
    freq_dim: usize,
    patch: Vec<usize>,
    eps: f32,
    patch_w: Tensor,
    patch_b: Tensor,
    time_w1: Tensor,
    time_b1: Tensor,
    time_w2: Tensor,
    time_b2: Tensor,
    proj_w: Tensor,
    proj_b: Tensor,
    text_w1: Tensor,
    text_b1: Tensor,
    text_w2: Tensor,
    text_b2: Tensor,
    blocks: Vec<Block>,
    out_table: Tensor,
    out_w: Tensor,
    out_b: Tensor,
}

fn load_attn(ld: &Loader, p: &str) -> Result<Attn> {
    Ok(Attn {
        q: ld.lin(&format!("{p}to_q.weight"))?,
        qb: ld.vec(&format!("{p}to_q.bias"))?,
        k: ld.lin(&format!("{p}to_k.weight"))?,
        kb: ld.vec(&format!("{p}to_k.bias"))?,
        v: ld.lin(&format!("{p}to_v.weight"))?,
        vb: ld.vec(&format!("{p}to_v.bias"))?,
        o: ld.lin(&format!("{p}to_out.0.weight"))?,
        ob: ld.vec(&format!("{p}to_out.0.bias"))?,
        nq: ld.vec(&format!("{p}norm_q.weight"))?,
        nk: ld.vec(&format!("{p}norm_k.weight"))?,
    })
}

impl<'a> WanTransformer<'a> {
    pub fn new(ops: &'a dyn Ops, dir: &Path) -> Result<WanTransformer<'a>> {
        let ckpt = Checkpoint::open(dir, "diffusion_pytorch_model")?;
        let ld = Loader::new(ops, &ckpt);
        let heads = ckpt.get_int("num_attention_heads", 40) as usize;
        let head_dim = ckpt.get_int("attention_head_dim", 128) as usize;
        let dim = heads * head_dim;
        let layers = ckpt.get_int("num_layers", 40) as usize;
        let in_channels = ckpt.get_int("in_channels", 16) as usize;
        let out_channels = ckpt.get_int("out_channels", in_channels as i32) as usize;
        let text_dim = ckpt.get_int("text_dim", 4096) as usize;
        let freq_dim = ckpt.get_int("freq_dim", 256) as usize;
        let eps = ckpt.get_double("eps", 1e-6) as f32;
        let _rope_max = ckpt.get_int("rope_max_seq_len", 1024);
        let patch_i = ckpt.get_int_array("patch_size", &[1, 2, 2]);
        let qk_norm = ckpt.get_string("qk_norm", "rms_norm_across_heads");
        if ckpt.has_config("image_dim")
            || ckpt.has_config("added_kv_proj_dim")
            || !ckpt.get_bool("cross_attn_norm", true)
            || qk_norm != "rms_norm_across_heads"
            || patch_i.len() != 3
            || patch_i[0] != 1
        {
            return Err(io_err(format!(
                "unsupported Wan configuration in {} (text-to-video with qk RMS norm across heads, patch (1, p, p))",
                dir.display()
            )));
        }
        let patch: Vec<usize> = patch_i.iter().map(|&v| v as usize).collect();
        if patch[1] == 0 || patch[2] == 0 || heads == 0 || head_dim == 0 {
            return Err(Error::invalid(format!(
                "unsupported Wan dimensions in {}: patch {patch:?}, heads {heads}, head width {head_dim}",
                dir.display()
            )));
        }
        // The patch embedding is a convolution with kernel = stride = patch: a linear layer over the (kh, kw, channel)
        // patch. The checkpoint stores [dim, C, 1, ph, pw]; the linear weight needs [dim, (kh, kw, channel)].
        let pw = ckpt.get("patch_embedding.weight")?.to_float_vec()?;
        let pp = patch[1] * patch[2];
        if pw.len() != dim * in_channels * pp {
            return Err(Error::invalid(format!(
                "patch_embedding.weight in {} has {} values, expected {}",
                dir.display(),
                pw.len(),
                dim * in_channels * pp
            )));
        }
        let mut w2 = vec![0f32; dim * pp * in_channels];
        for o in 0..dim {
            for c in 0..in_channels {
                for k in 0..pp {
                    w2[o * pp * in_channels + k * in_channels + c] =
                        pw[(o * in_channels + c) * pp + k];
                }
            }
        }
        let patch_w = ops.matrix(w2, super::ops::Kind::Linear, &[dim, pp * in_channels])?;
        let patch_b = ld.vec("patch_embedding.bias")?;
        let time_w1 = ld.lin("condition_embedder.time_embedder.linear_1.weight")?;
        let time_b1 = ld.vec("condition_embedder.time_embedder.linear_1.bias")?;
        let time_w2 = ld.lin("condition_embedder.time_embedder.linear_2.weight")?;
        let time_b2 = ld.vec("condition_embedder.time_embedder.linear_2.bias")?;
        let proj_w = ld.lin("condition_embedder.time_proj.weight")?;
        let proj_b = ld.vec("condition_embedder.time_proj.bias")?;
        let text_w1 = ld.lin("condition_embedder.text_embedder.linear_1.weight")?;
        let text_b1 = ld.vec("condition_embedder.text_embedder.linear_1.bias")?;
        let text_w2 = ld.lin("condition_embedder.text_embedder.linear_2.weight")?;
        let text_b2 = ld.vec("condition_embedder.text_embedder.linear_2.bias")?;
        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            let p = format!("blocks.{i}.");
            blocks.push(Block {
                table: ld.vec(&format!("{p}scale_shift_table"))?,
                a1: load_attn(&ld, &format!("{p}attn1."))?,
                a2: load_attn(&ld, &format!("{p}attn2."))?,
                n2g: ld.vec(&format!("{p}norm2.weight"))?,
                n2b: ld.vec(&format!("{p}norm2.bias"))?,
                f0w: ld.lin(&format!("{p}ffn.net.0.proj.weight"))?,
                f0b: ld.vec(&format!("{p}ffn.net.0.proj.bias"))?,
                f2w: ld.lin(&format!("{p}ffn.net.2.weight"))?,
                f2b: ld.vec(&format!("{p}ffn.net.2.bias"))?,
            });
        }
        let out_table = ld.vec("scale_shift_table")?;
        let out_w = ld.lin("proj_out.weight")?;
        let out_b = ld.vec("proj_out.bias")?;
        Ok(WanTransformer {
            ops,
            ckpt,
            dim,
            heads,
            head_dim,
            layers,
            in_channels,
            out_channels,
            text_dim,
            freq_dim,
            patch,
            eps,
            patch_w,
            patch_b,
            time_w1,
            time_b1,
            time_w2,
            time_b2,
            proj_w,
            proj_b,
            text_w1,
            text_b1,
            text_w2,
            text_b2,
            blocks,
            out_table,
            out_w,
            out_b,
        })
    }

    /// The text embeddings `[L, text_dim]` (host floats) projected to the model width: `[1, L, dim]`.
    pub fn encode_text(&self, text: &[f32], length: usize) -> Result<Tensor> {
        let input = self.ops.upload(text.to_vec(), &[1, length, self.text_dim])?;
        let a = self
            .ops
            .linear(&input, &self.text_w1, Some(&self.text_b1), None, Act::GeluTanh)?;
        self.ops
            .linear(&a, &self.text_w2, Some(&self.text_b2), None, Act::None)
    }

    /// One tensor of rotary angles per token: `[N, head_dim/2]` cosines and sines (frame, height, width axes:
    /// 22 + 21 + 21 pairs for 128 channels).
    fn rotary(&self, f: usize, ph: usize, pw: usize) -> (Vec<f32>, Vec<f32>) {
        let hw = 2 * (self.head_dim / 6);
        let t_dim = self.head_dim - 2 * hw;
        let half = self.head_dim / 2;
        let n = f * ph * pw;
        let mut cos = vec![0f32; n * half];
        let mut sin = vec![0f32; n * half];
        let dims = [t_dim, hw, hw];
        for fi in 0..f {
            for hi in 0..ph {
                for wi in 0..pw {
                    let tok = (fi * ph + hi) * pw + wi;
                    let pos = [fi, hi, wi];
                    let mut o = 0usize;
                    for ax in 0..3 {
                        for i in 0..dims[ax] / 2 {
                            let freq =
                                1.0 / 10000f64.powf((2 * i) as f64 / dims[ax] as f64);
                            let ang = pos[ax] as f64 * freq;
                            cos[tok * half + o] = ang.cos() as f32;
                            sin[tok * half + o] = ang.sin() as f32;
                            o += 1;
                        }
                    }
                }
            }
        }
        (cos, sin)
    }

    /// One evaluation of the network.
    ///
    /// * `x`: latent `[f, h, w, in_channels]` (frames-major, channels last)
    /// * `text`: the projected text embeddings from [`encode_text`](Self::encode_text) `[1, L, dim]`
    ///
    /// Returns the velocity prediction in the layout of `x`.
    pub fn forward(
        &self,
        x: &[f32],
        f: usize,
        h: usize,
        w: usize,
        timestep: f32,
        text: &Tensor,
    ) -> Result<Vec<f32>> {
        if !f.is_multiple_of(self.patch[0])
            || !h.is_multiple_of(self.patch[1])
            || !w.is_multiple_of(self.patch[2])
        {
            return Err(Error::invalid(format!(
                "latent {f}x{h}x{w} does not fit the patch {:?}",
                self.patch
            )));
        }
        let c = self.in_channels;
        if x.len() != f * h * w * c {
            return Err(Error::invalid(format!(
                "latent has {} values, expected {}x{}x{}x{}",
                x.len(),
                f,
                h,
                w,
                c
            )));
        }
        let fp = f / self.patch[0];
        let hp = h / self.patch[1];
        let wp = w / self.patch[2];
        let n = fp * hp * wp;
        let ph = self.patch[1];
        let pw = self.patch[2];
        // patchify: token (f, i, j), feature (kh, kw, channel)
        let mut tok = vec![0f32; n * ph * pw * c];
        for fi in 0..f {
            for i in 0..hp {
                for j in 0..wp {
                    let t = (fi * hp + i) * wp + j;
                    for kh in 0..ph {
                        for kw in 0..pw {
                            let src = ((fi * h + i * ph + kh) * w + j * pw + kw) * c;
                            let dst = (t * ph * pw + kh * pw + kw) * c;
                            tok[dst..dst + c].copy_from_slice(&x[src..src + c]);
                        }
                    }
                }
            }
        }
        let (rot_cos, rot_sin) = self.rotary(fp, hp, wp);
        let cos_t = self.ops.vector(rot_cos, &[n, self.head_dim / 2])?;
        let sin_t = self.ops.vector(rot_sin, &[n, self.head_dim / 2])?;
        // time conditioning
        let te = UNet::timestep_embedding(timestep, self.freq_dim, true, 0.0);
        let tin = self.ops.upload(te, &[1, self.freq_dim])?;
        let t1 = self
            .ops
            .linear(&tin, &self.time_w1, Some(&self.time_b1), None, Act::Silu)?;
        let temb = self
            .ops
            .linear(&t1, &self.time_w2, Some(&self.time_b2), None, Act::None)?;
        let ts = self.ops.silu(&temb)?;
        let tproj = self
            .ops
            .linear(&ts, &self.proj_w, Some(&self.proj_b), None, Act::None)?;
        let tokens = self.ops.upload(tok, &[1, n, ph * pw * c])?;
        let mut hs = self
            .ops
            .linear(&tokens, &self.patch_w, Some(&self.patch_b), None, Act::None)?;
        let d = self.dim;
        let di = d as i32;
        self.trace("patch embedding", &hs);
        self.trace("time projection", &tproj);
        self.trace("text", text);
        let mut block_no = 0usize;
        for b in &self.blocks {
            block_no += 1;
            // 1. self-attention with shift / scale / gate from the modulation
            let n1 = self.ops.layer_norm(&hs, None, None, self.eps)?;
            let m1 = self.ops.modulate(
                &n1,
                &tproj,
                &b.table,
                &[6 * di, di, 0, di, 0],
                1,
            )?;
            let a1 = self.attention(&b.a1, &m1, &m1, Some(&cos_t), Some(&sin_t), n, None)?;
            if trace_enabled() {
                self.trace(&format!("block {block_no} modulated input"), &m1);
                self.trace(&format!("block {block_no} self-attention"), &a1);
            }
            let x1 = self
                .ops
                .gated_add(&hs, &a1, &tproj, &b.table, 6 * d, 2 * d, 2 * d, 1)?;
            // 2. cross-attention to the text
            let n2 = self.ops.layer_norm(&x1, Some(&b.n2g), Some(&b.n2b), self.eps)?;
            let a2 = self.attention(&b.a2, &n2, text, None, None, n, Some(&x1))?;
            self.trace(&format!("block {block_no} cross-attention"), &a2);
            // 3. feed-forward
            let n3 = self.ops.layer_norm(&a2, None, None, self.eps)?;
            let m3 = self.ops.modulate(
                &n3,
                &tproj,
                &b.table,
                &[6 * di, 4 * di, 3 * di, 4 * di, 3 * di],
                1,
            )?;
            let g = self
                .ops
                .linear(&m3, &b.f0w, Some(&b.f0b), None, Act::GeluTanh)?;
            let ff = self
                .ops
                .linear(&g, &b.f2w, Some(&b.f2b), None, Act::None)?;
            hs = self
                .ops
                .gated_add(&a2, &ff, &tproj, &b.table, 6 * d, 5 * d, 5 * d, 1)?;
            self.trace(&format!("block {block_no} output"), &hs);
        }
        let no = self.ops.layer_norm(&hs, None, None, self.eps)?;
        let mo = self.ops.modulate(&no, &temb, &self.out_table, &[di, 0, 0, di, 0], 1)?;
        let y = self
            .ops
            .linear(&mo, &self.out_w, Some(&self.out_b), None, Act::None)?;
        let yo = self.ops.download(&y);
        // unpatchify: feature (kh, kw, channel) of token (f, i, j) is pixel (i·ph + kh, j·pw + kw)
        let oc = self.out_channels;
        let mut out = vec![0f32; f * h * w * oc];
        for fi in 0..f {
            for i in 0..hp {
                for j in 0..wp {
                    let t = (fi * hp + i) * wp + j;
                    for kh in 0..ph {
                        for kw in 0..pw {
                            let src = (t * ph * pw + kh * pw + kw) * oc;
                            let dst = ((fi * h + i * ph + kh) * w + j * pw + kw) * oc;
                            out[dst..dst + oc].copy_from_slice(&yo[src..src + oc]);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    fn trace(&self, what: &str, t: &Tensor) {
        if !trace_enabled() {
            return;
        }
        let v = self.ops.download(t);
        let mut max = 0f64;
        let mut bad = 0usize;
        for &f in &v {
            if f.is_nan() || f.is_infinite() {
                bad += 1;
            } else {
                max = max.max(f64::from(f).abs());
            }
        }
        eprintln!(
            "trace {what:<34} max |x| {max:.4e}, {bad} non-finite of {}",
            v.len()
        );
    }

    /// Attention with RMS-normed q / k over all heads (and rotary positions in self-attention); returns
    /// `to_out(attention)` plus `residual` when given.
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        a: &Attn,
        x: &Tensor,
        ctx: &Tensor,
        cos: Option<&Tensor>,
        sin: Option<&Tensor>,
        period: usize,
        residual: Option<&Tensor>,
    ) -> Result<Tensor> {
        let q = self.ops.linear(x, &a.q, Some(&a.qb), None, Act::None)?;
        let k = self.ops.linear(ctx, &a.k, Some(&a.kb), None, Act::None)?;
        let v = self.ops.linear(ctx, &a.v, Some(&a.vb), None, Act::None)?;
        let qn = self.ops.rms_norm(&q, Some(&a.nq), self.eps)?;
        let kn = self.ops.rms_norm(&k, Some(&a.nk), self.eps)?;
        let (qn, kn) = if let (Some(c), Some(s)) = (cos, sin) {
            (
                self.ops.rope(&qn, c, s, self.heads, period)?,
                self.ops.rope(&kn, c, s, self.heads, period)?,
            )
        } else {
            (qn, kn)
        };
        let o = self.ops.attention(&qn, &kn, &v, self.heads, false)?;
        self.ops.linear(&o, &a.o, Some(&a.ob), residual, Act::None)
    }

    pub fn weight_bytes(&self) -> u64 {
        self.ckpt.bytes()
    }
}
