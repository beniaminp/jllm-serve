//! Port of `diffusion/WanVae.java`: the decoder of `AutoencoderKLWan` (Wan 2.1's causal 3-D VAE). Latents of 16
//! channels per `8 × 8` pixels and 4 frames become RGB video frames: the first latent frame gives one picture and every
//! further one four (`F' = 1 + 4 (F − 1)`).
//!
//! ```text
//!   z → post_quant 1×1×1 → causal 3×3×3 conv (z_dim → base) → ResNet · spatial attention · ResNet
//!     → up blocks [num_res_blocks + 1 ResNets, then a resampler: 2× in space (nearest + 3×3 conv, channels halve),
//!       the first two also 2× in time]
//!     → RMS norm, SiLU, causal 3×3×3 conv (→ 3), clamp to [−1, 1]
//! ```
//!
//! A causal 3 × 3 × 3 convolution looks at the current frame and the two before it (zeros before the first):
//! `out[t] = Σ_k W_k ⋆ x[t − 2 + k]`. It is computed as three shifted 2-D convolutions accumulated through the
//! convolution's residual input, using [`Ops::frame_shift`]. Temporal upsampling leaves the first frame alone and
//! passes the others through a causal `(3, 1, 1)` convolution to twice the channels whose two halves become two
//! consecutive frames. Java has a decoder only; there is no Wan VAE encoder to port.

#![forbid(unsafe_code)]

use std::path::Path;

use jllm_base::{Result, Value};

use super::checkpoint::{Checkpoint, Loader};
use super::ops::{Act, Kind, Ops, Tensor};
use crate::javamath::{io_err, max_f32, min_f32};

struct Conv3 {
    w: Vec<Tensor>,
    b: Tensor,
}

struct Res {
    n1: Tensor,
    c1: Conv3,
    n2: Tensor,
    c2: Conv3,
    short_w: Option<Tensor>,
    short_b: Option<Tensor>,
}

struct Attn {
    norm: Tensor,
    q: Tensor,
    qb: Tensor,
    k: Tensor,
    kb: Tensor,
    v: Tensor,
    vb: Tensor,
    proj: Tensor,
    proj_b: Tensor,
}

struct Up {
    res: Vec<Res>,
    up: bool,
    temporal: bool,
    conv_w: Option<Tensor>,
    conv_b: Option<Tensor>,
    time_a: Option<Vec<Tensor>>,
    time_b: Option<Vec<Tensor>>,
    time_bias_a: Option<Tensor>,
    time_bias_b: Option<Tensor>,
}

/// `F.normalize` clamps the norm at 1e-12.
const NORM_EPS: f32 = 1e-24f32;

/// A causal 3 × 3 × 3 convolution `[O, I, 3, 3, 3]` as three 2-D weights (one per temporal tap).
fn conv3(ld: &Loader, p: &str) -> Result<Conv3> {
    let name = format!("{p}.weight");
    let t = ld.ckpt.get(&name)?;
    if t.shape.len() < 2 {
        return Err(io_err(format!(
            "Wan VAE conv weight {name} in {} has shape {:?}, expected [O, I, 3, 3, 3]",
            ld.ckpt.dir.display(),
            t.shape
        )));
    }
    let o = t.shape[0] as usize;
    let inn = t.shape[1] as usize;
    let w = t.to_float_vec()?;
    if w.len() < o * inn * 27 {
        return Err(io_err(format!(
            "Wan VAE conv weight {name} in {} has {} values, expected {}",
            ld.ckpt.dir.display(),
            w.len(),
            o * inn * 27
        )));
    }
    let mut parts = Vec::with_capacity(3);
    for kt in 0..3 {
        let mut part = vec![0f32; o * 9 * inn];
        for oo in 0..o {
            for c in 0..inn {
                for k in 0..9 {
                    part[oo * 9 * inn + k * inn + c] = w[((oo * inn + c) * 3 + kt) * 9 + k];
                }
            }
        }
        parts.push(ld.ops.matrix(part, Kind::Conv, &[o, 3, 3, inn])?);
    }
    let b = ld.vec(&format!("{p}.bias"))?;
    Ok(Conv3 { w: parts, b })
}

fn res(ld: &Loader, p: &str) -> Result<Res> {
    let sc = ld.has(&format!("{p}conv_shortcut.weight"));
    let short_w = if sc {
        Some(ld.lin(&format!("{p}conv_shortcut.weight"))?)
    } else {
        None
    };
    let short_b = if sc {
        Some(ld.vec(&format!("{p}conv_shortcut.bias"))?)
    } else {
        None
    };
    Ok(Res {
        n1: ld.vec(&format!("{p}norm1.gamma"))?,
        c1: conv3(ld, &format!("{p}conv1"))?,
        n2: ld.vec(&format!("{p}norm2.gamma"))?,
        c2: conv3(ld, &format!("{p}conv2"))?,
        short_w,
        short_b,
    })
}

fn attn(ld: &Loader, p: &str) -> Result<Attn> {
    let w = ld.ckpt.get(&format!("{p}to_qkv.weight"))?.to_float_vec()?;
    let b = ld.ckpt.get(&format!("{p}to_qkv.bias"))?.to_float_vec()?;
    let c = b.len() / 3;
    if c == 0 || w.len() < 3 * c * c {
        return Err(io_err(format!(
            "Wan VAE attention {p} in {} has a malformed to_qkv weight",
            ld.ckpt.dir.display()
        )));
    }
    let mut ws = Vec::with_capacity(3);
    let mut bs = Vec::with_capacity(3);
    for i in 0..3 {
        ws.push(ld.ops.matrix(
            w[i * c * c..(i + 1) * c * c].to_vec(),
            Kind::Linear,
            &[c, c],
        )?);
        bs.push(ld.ops.vector(b[i * c..(i + 1) * c].to_vec(), &[c])?);
    }
    let mut ws = ws.into_iter();
    let mut bs = bs.into_iter();
    Ok(Attn {
        norm: ld.vec(&format!("{p}norm.gamma"))?,
        q: ws.next().unwrap(),
        qb: bs.next().unwrap(),
        k: ws.next().unwrap(),
        kb: bs.next().unwrap(),
        v: ws.next().unwrap(),
        vb: bs.next().unwrap(),
        proj: ld.lin(&format!("{p}proj.weight"))?,
        proj_b: ld.vec(&format!("{p}proj.bias"))?,
    })
}

fn floats(config: &Value, key: &str, n: usize, def: f32) -> Vec<f32> {
    let mut out = vec![def; n];
    if let Some(l) = config.get(key).and_then(Value::as_array) {
        for (i, slot) in out.iter_mut().enumerate().take(n.min(l.len())) {
            if let Some(v) = l[i].as_f64() {
                *slot = v as f32;
            }
        }
    }
    out
}

/// The Wan 2.1 causal 3-D VAE decoder (Java `WanVae`).
pub struct WanVae<'a> {
    ops: &'a dyn Ops,
    ckpt: Checkpoint,
    pub z_dim: usize,
    pub latents_mean: Vec<f32>,
    pub latents_std: Vec<f32>,
    post_w: Tensor,
    post_b: Tensor,
    conv_in: Conv3,
    mid0: Res,
    mid_attn: Attn,
    mid1: Res,
    ups: Vec<Up>,
    norm_out: Tensor,
    conv_out: Conv3,
}

impl<'a> WanVae<'a> {
    pub fn new(ops: &'a dyn Ops, dir: &Path) -> Result<WanVae<'a>> {
        let ckpt = Checkpoint::open(dir, "diffusion_pytorch_model")?;
        let z_dim = ckpt.get_int("z_dim", 16) as usize;
        let mult_i = ckpt.get_int_array("dim_mult", &[1, 2, 4, 4]);
        let blocks = ckpt.get_int("num_res_blocks", 2);
        if mult_i.is_empty() || blocks < 0 {
            return Err(io_err(format!(
                "unsupported Wan VAE variant in {} (empty dim_mult or negative num_res_blocks)",
                dir.display()
            )));
        }
        let mult: Vec<usize> = mult_i.iter().map(|&v| v.max(0) as usize).collect();
        let mut down = vec![false; mult.len() - 1];
        if let Some(td) = ckpt.config.get("temperal_downsample").and_then(Value::as_array) {
            for (i, d) in down.iter_mut().enumerate() {
                *d = td.get(i).and_then(Value::as_bool).unwrap_or(false);
            }
        }
        if ckpt.get_bool("is_residual", false) || ckpt.has_config("patch_size") {
            return Err(io_err(format!(
                "unsupported Wan VAE variant in {} (the 2.1 decoder without residual up blocks / patching)",
                dir.display()
            )));
        }
        let latents_mean = floats(&ckpt.config, "latents_mean", z_dim, 0f32);
        let latents_std = floats(&ckpt.config, "latents_std", z_dim, 1f32);
        let ld = Loader::new(ops, &ckpt);
        let post_w = ld.lin("post_quant_conv.weight")?;
        let post_b = ld.vec("post_quant_conv.bias")?;
        let conv_in = conv3(&ld, "decoder.conv_in")?;
        let mid0 = res(&ld, "decoder.mid_block.resnets.0.")?;
        let mid_attn = attn(&ld, "decoder.mid_block.attentions.0.")?;
        let mid1 = res(&ld, "decoder.mid_block.resnets.1.")?;
        let mut ups = Vec::with_capacity(mult.len());
        let blocks = blocks as usize;
        for i in 0..mult.len() {
            let p = format!("decoder.up_blocks.{i}.");
            let mut rs = Vec::with_capacity(blocks + 1);
            for j in 0..=blocks {
                rs.push(res(&ld, &format!("{p}resnets.{j}."))?);
            }
            let up = i != mult.len() - 1;
            let temporal = up && down[mult.len() - 2 - i]; // temperal_upsample = reversed temperal_downsample
            if !up {
                ups.push(Up {
                    res: rs,
                    up: false,
                    temporal: false,
                    conv_w: None,
                    conv_b: None,
                    time_a: None,
                    time_b: None,
                    time_bias_a: None,
                    time_bias_b: None,
                });
                continue;
            }
            let u = format!("{p}upsamplers.0.");
            let conv_w = ld.conv(&format!("{u}resample.1.weight"))?;
            let conv_b = ld.vec(&format!("{u}resample.1.bias"))?;
            let mut ta: Option<Vec<Tensor>> = None;
            let mut tb: Option<Vec<Tensor>> = None;
            let mut ba: Option<Tensor> = None;
            let mut bb: Option<Tensor> = None;
            if temporal {
                // time_conv [2C, C, 3, 1, 1]: output channels 0..C-1 are the first new frame, C..2C-1 the second
                let w = ckpt.get(&format!("{u}time_conv.weight"))?.to_float_vec()?;
                let b = ckpt.get(&format!("{u}time_conv.bias"))?.to_float_vec()?;
                let c2 = b.len();
                let c = c2 / 2;
                if c == 0 || w.len() < 2 * c * c * 3 {
                    return Err(io_err(format!(
                        "Wan VAE upsample {u} in {} has a malformed time_conv weight",
                        ckpt.dir.display()
                    )));
                }
                let mut a_parts = Vec::with_capacity(3);
                let mut b_parts = Vec::with_capacity(3);
                for kt in 0..3 {
                    let mut a = vec![0f32; c * c];
                    let mut bw = vec![0f32; c * c];
                    for o in 0..c {
                        for ci in 0..c {
                            a[o * c + ci] = w[(o * c + ci) * 3 + kt];
                            bw[o * c + ci] = w[((o + c) * c + ci) * 3 + kt];
                        }
                    }
                    a_parts.push(ops.matrix(a, Kind::Linear, &[c, c])?);
                    b_parts.push(ops.matrix(bw, Kind::Linear, &[c, c])?);
                }
                ba = Some(ops.vector(b[0..c].to_vec(), &[c])?);
                bb = Some(ops.vector(b[c..c2].to_vec(), &[c])?);
                ta = Some(a_parts);
                tb = Some(b_parts);
            }
            ups.push(Up {
                res: rs,
                up: true,
                temporal,
                conv_w: Some(conv_w),
                conv_b: Some(conv_b),
                time_a: ta,
                time_b: tb,
                time_bias_a: ba,
                time_bias_b: bb,
            });
        }
        let norm_out = ld.vec("decoder.norm_out.gamma")?;
        let conv_out = conv3(&ld, "decoder.conv_out")?;
        Ok(WanVae {
            ops,
            ckpt,
            z_dim,
            latents_mean,
            latents_std,
            post_w,
            post_b,
            conv_in,
            mid0,
            mid_attn,
            mid1,
            ups,
            norm_out,
            conv_out,
        })
    }

    /// Causal convolution; `residual` (same shape as the output) is added.
    fn causal_conv(&self, x: &Tensor, c: &Conv3, residual: Option<&Tensor>) -> Result<Tensor> {
        let s2 = self.ops.frame_shift(x, 2)?;
        let a = self.ops.conv2d(
            &s2,
            &c.w[0],
            Some(&c.b),
            1,
            1,
            1,
            1,
            1,
            None,
            residual,
        )?;
        let s1 = self.ops.frame_shift(x, 1)?;
        let b = self.ops.conv2d(
            &s1,
            &c.w[1],
            None,
            1,
            1,
            1,
            1,
            1,
            None,
            Some(&a),
        )?;
        self.ops.conv2d(
            x,
            &c.w[2],
            None,
            1,
            1,
            1,
            1,
            1,
            None,
            Some(&b),
        )
    }

    fn res_block(&self, r: &Res, x: &Tensor) -> Result<Tensor> {
        let h = if let Some(sw) = &r.short_w {
            Some(self.ops.linear(
                x,
                sw,
                r.short_b.as_ref(),
                None,
                Act::None,
            )?)
        } else {
            None
        };
        let n1 = self.ops.rms_norm(x, Some(&r.n1), NORM_EPS)?;
        let a1 = self.ops.silu(&n1)?;
        let c1 = self.causal_conv(&a1, &r.c1, None)?;
        let n2 = self.ops.rms_norm(&c1, Some(&r.n2), NORM_EPS)?;
        let a2 = self.ops.silu(&n2)?;
        self.causal_conv(&a2, &r.c2, h.as_ref().or(Some(x)))
    }

    fn attention(&self, a: &Attn, x: &Tensor) -> Result<Tensor> {
        let n = self.ops.rms_norm(x, Some(&a.norm), NORM_EPS)?;
        let q = self.ops.linear(&n, &a.q, Some(&a.qb), None, Act::None)?;
        let k = self.ops.linear(&n, &a.k, Some(&a.kb), None, Act::None)?;
        let v = self.ops.linear(&n, &a.v, Some(&a.vb), None, Act::None)?;
        // one head over the H·W positions of each frame
        let o = self.ops.attention(&q, &k, &v, 1, false)?;
        self.ops.linear(&o, &a.proj, Some(&a.proj_b), Some(x), Act::None)
    }

    fn upsample(&self, u: &Up, x: &Tensor) -> Result<Tensor> {
        let t = x.dim(0);
        let h = x.dim(1);
        let w = x.dim(2);
        let mut y_owned: Option<Tensor> = None;
        if u.temporal && t > 1 {
            let first = self.ops.rows(x, 0, 1)?;
            let tail = self.ops.rows(x, 1, t - 1)?;
            let mut halves = Vec::with_capacity(2);
            for half in 0..2 {
                let wk = if half == 0 {
                    u.time_a.as_ref().unwrap()
                } else {
                    u.time_b.as_ref().unwrap()
                };
                let bias = if half == 0 {
                    u.time_bias_a.as_ref()
                } else {
                    u.time_bias_b.as_ref()
                };
                let s2 = self.ops.frame_shift(&tail, 2)?;
                let a = self.ops.linear(&s2, &wk[0], bias, None, Act::None)?;
                let s1 = self.ops.frame_shift(&tail, 1)?;
                let b = self.ops.linear(&s1, &wk[1], None, Some(&a), Act::None)?;
                let out = self.ops.linear(&tail, &wk[2], None, Some(&b), Act::None)?;
                halves.push(out);
            }
            let ab = self.ops.stack(&halves[0], &halves[1])?;
            let p = h * w;
            let c = ab.last();
            let pix = self
                .ops
                .swap_axes(&ab, 1, 2, (t - 1) * p, &[t - 1, p, 2, c])?;
            let frames = self
                .ops
                .swap_axes(&pix, t - 1, p, 2, &[2 * (t - 1), h, w, c])?;
            y_owned = Some(self.ops.stack(&first, &frames)?);
        }
        let y = y_owned.as_ref().unwrap_or(x);
        let conv_w = u.conv_w.as_ref().ok_or_else(|| {
            io_err("Wan VAE upsample called on an up block without a resampler")
        })?;
        self.ops.upsample_conv(y, conv_w, u.conv_b.as_ref())
    }

    /// Decodes latents.
    ///
    /// * `z`: `[f, h, w, z_dim]` (already un-normalised: `z / std + mean`)
    /// * returns pixels `[1 + 4 (f − 1), 8 h, 8 w, 3]` in `[−1, 1]`
    pub fn decode(&self, z: &[f32], f: usize, h: usize, w: usize) -> Result<Vec<f32>> {
        let x = self.ops.upload(z.to_vec(), &[f, h, w, self.z_dim])?;
        let p = self
            .ops
            .linear(&x, &self.post_w, Some(&self.post_b), None, Act::None)?;
        let mut x = self.causal_conv(&p, &self.conv_in, None)?;
        x = self.res_block(&self.mid0, &x)?;
        x = self.attention(&self.mid_attn, &x)?;
        x = self.res_block(&self.mid1, &x)?;
        for u in &self.ups {
            for r in &u.res {
                x = self.res_block(r, &x)?;
            }
            if u.up {
                x = self.upsample(u, &x)?;
            }
        }
        let n = self.ops.rms_norm(&x, Some(&self.norm_out), NORM_EPS)?;
        let a = self.ops.silu(&n)?;
        let o = self.causal_conv(&a, &self.conv_out, None)?;
        let mut px = self.ops.download(&o);
        for v in &mut px {
            *v = max_f32(-1f32, min_f32(1f32, *v));
        }
        Ok(px)
    }

    pub fn weight_bytes(&self) -> u64 {
        self.ckpt.bytes()
    }
}
