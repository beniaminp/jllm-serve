//! Port of `diffusion/UNet.java`: `UNet2DConditionModel` of Stable Diffusion 1.x / 2.x (including SD-Turbo) and
//! SDXL (SDXL-Turbo), read from the diffusers checkpoint, including the AnimateDiff motion adapter (`attachMotion`,
//! `forward` with frames > 1).
//!
//! Configuration keys, tensor names and the `attention_head_dim` naming quirk are the Java ones; everything runs on
//! the given [`Ops`]. Rust owns tensors, so the Java `held` identity set (skips that must not be freed) disappears:
//! cloned tensors share their `Arc` storage.

#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::Arc;

use jllm_base::{Error, Result};

use super::checkpoint::{Checkpoint, Loader};
use super::ops::{Act, Ops, OpsRef, Tensor};
use crate::javamath::io_err;

/// What the network is conditioned on besides the timestep (Java `UNet.Cond`).
pub struct Cond<'a> {
    /// `[B, L, crossDim]` text embeddings on the ops' device.
    pub encoder: &'a Tensor,
    /// Pooled text embeddings (SDXL).
    pub pooled: Option<&'a [f32]>,
    /// Image size time ids (SDXL), `[B, 6]` floats.
    pub time_ids: Option<&'a [f32]>,
}

struct Res {
    n1g: Tensor,
    n1b: Tensor,
    c1w: Tensor,
    c1b: Tensor,
    tw: Tensor,
    tb: Tensor,
    n2g: Tensor,
    n2b: Tensor,
    c2w: Tensor,
    c2b: Tensor,
    sw: Option<Tensor>,
    sb: Option<Tensor>,
}

struct Attn {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    ow: Tensor,
    ob: Tensor,
    heads: usize,
}

struct Block {
    n1g: Tensor,
    n1b: Tensor,
    a1: Attn,
    n2g: Tensor,
    n2b: Tensor,
    a2: Attn,
    n3g: Tensor,
    n3b: Tensor,
    f0w: Tensor,
    f0b: Tensor,
    f2w: Tensor,
    f2b: Tensor,
}

struct Trans {
    ng: Tensor,
    nb: Tensor,
    pinw: Tensor,
    pinb: Tensor,
    blocks: Vec<Block>,
    poutw: Tensor,
    poutb: Tensor,
}

struct Conv {
    w: Tensor,
    b: Tensor,
}

struct Down {
    res: Vec<Res>,
    att: Option<Vec<Trans>>,
    down: Option<Conv>,
}

struct Up {
    res: Vec<Res>,
    att: Option<Vec<Trans>>,
    up: Option<Conv>,
}

struct MBlock {
    n1g: Tensor,
    n1b: Tensor,
    a1: Attn,
    n2g: Tensor,
    n2b: Tensor,
    a2: Attn,
    n3g: Tensor,
    n3b: Tensor,
    f0w: Tensor,
    f0b: Tensor,
    f2w: Tensor,
    f2b: Tensor,
    pos: Tensor,
}

struct Motion {
    ng: Tensor,
    nb: Tensor,
    pinw: Tensor,
    pinb: Tensor,
    blocks: Vec<MBlock>,
    poutw: Tensor,
    poutb: Tensor,
    groups: usize,
}

struct MotionSet {
    ckpt: Checkpoint,
    down: Vec<Vec<Motion>>,
    mid: Option<Vec<Motion>>,
    up: Vec<Vec<Motion>>,
    max_frames: usize,
}

fn load_res(ld: &Loader, p: &str) -> Result<Res> {
    let sw = if ld.has(&format!("{p}conv_shortcut.weight")) {
        Some(ld.conv(&format!("{p}conv_shortcut.weight"))?)
    } else {
        None
    };
    let sb = if ld.has(&format!("{p}conv_shortcut.bias")) {
        Some(ld.vec(&format!("{p}conv_shortcut.bias"))?)
    } else {
        None
    };
    Ok(Res {
        n1g: ld.vec(&format!("{p}norm1.weight"))?,
        n1b: ld.vec(&format!("{p}norm1.bias"))?,
        c1w: ld.conv(&format!("{p}conv1.weight"))?,
        c1b: ld.vec(&format!("{p}conv1.bias"))?,
        tw: ld.lin(&format!("{p}time_emb_proj.weight"))?,
        tb: ld.vec(&format!("{p}time_emb_proj.bias"))?,
        n2g: ld.vec(&format!("{p}norm2.weight"))?,
        n2b: ld.vec(&format!("{p}norm2.bias"))?,
        c2w: ld.conv(&format!("{p}conv2.weight"))?,
        c2b: ld.vec(&format!("{p}conv2.bias"))?,
        sw,
        sb,
    })
}

fn load_attn(ld: &Loader, p: &str, heads: usize) -> Result<Attn> {
    Ok(Attn {
        q: ld.lin(&format!("{p}to_q.weight"))?,
        k: ld.lin(&format!("{p}to_k.weight"))?,
        v: ld.lin(&format!("{p}to_v.weight"))?,
        ow: ld.lin(&format!("{p}to_out.0.weight"))?,
        ob: ld.vec(&format!("{p}to_out.0.bias"))?,
        heads,
    })
}

fn load_trans(ld: &Loader, p: &str, heads: usize, depth: usize) -> Result<Trans> {
    let mut bs = Vec::with_capacity(depth);
    for i in 0..depth {
        let q = format!("{p}transformer_blocks.{i}.");
        bs.push(Block {
            n1g: ld.vec(&format!("{q}norm1.weight"))?,
            n1b: ld.vec(&format!("{q}norm1.bias"))?,
            a1: load_attn(ld, &format!("{q}attn1."), heads)?,
            n2g: ld.vec(&format!("{q}norm2.weight"))?,
            n2b: ld.vec(&format!("{q}norm2.bias"))?,
            a2: load_attn(ld, &format!("{q}attn2."), heads)?,
            n3g: ld.vec(&format!("{q}norm3.weight"))?,
            n3b: ld.vec(&format!("{q}norm3.bias"))?,
            f0w: ld.lin(&format!("{q}ff.net.0.proj.weight"))?,
            f0b: ld.vec(&format!("{q}ff.net.0.proj.bias"))?,
            f2w: ld.lin(&format!("{q}ff.net.2.weight"))?,
            f2b: ld.vec(&format!("{q}ff.net.2.bias"))?,
        });
    }
    Ok(Trans {
        ng: ld.vec(&format!("{p}norm.weight"))?,
        nb: ld.vec(&format!("{p}norm.bias"))?,
        pinw: ld.lin(&format!("{p}proj_in.weight"))?,
        pinb: ld.vec(&format!("{p}proj_in.bias"))?,
        blocks: bs,
        poutw: ld.lin(&format!("{p}proj_out.weight"))?,
        poutb: ld.vec(&format!("{p}proj_out.bias"))?,
    })
}

/// `UNet2DConditionModel` (Java `UNet`).
pub struct UNet<'a> {
    ops: OpsRef<'a>,
    ckpt: Checkpoint,
    motion: Option<MotionSet>,
    frames: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub block_count: usize,
    pub cross_dim: usize,
    pub text_time: bool,
    pub sample_size: usize,
    groups: usize,
    eps: f32,
    flip_sin_to_cos: bool,
    freq_shift: f32,
    base_channels: usize,
    add_time_dim: usize,
    time_w1: Tensor,
    time_b1: Tensor,
    time_w2: Tensor,
    time_b2: Tensor,
    add_w1: Option<Tensor>,
    add_b1: Option<Tensor>,
    add_w2: Option<Tensor>,
    add_b2: Option<Tensor>,
    conv_in: Conv,
    downs: Vec<Down>,
    mid_res: Vec<Res>,
    mid_att: Trans,
    ups: Vec<Up>,
    norm_out_g: Tensor,
    norm_out_b: Tensor,
    conv_out: Conv,
}

impl<'a> UNet<'a> {
    pub fn new(ops: &'a dyn Ops, dir: &Path) -> Result<UNet<'a>> {
        UNet::open(OpsRef::Borrowed(ops), dir)
    }

    /// As [`UNet::new`], owning the device handle so a pipeline can own the network.
    pub fn new_owned(ops: Arc<dyn Ops>, dir: &Path) -> Result<UNet<'static>> {
        UNet::open(OpsRef::Owned(ops), dir)
    }

    fn open(ops: OpsRef<'a>, dir: &Path) -> Result<UNet<'a>> {
        let ckpt = Checkpoint::open(dir, "diffusion_pytorch_model")?;
        let ld = Loader::new(ops.as_ops(), &ckpt);
        let block_out = ckpt.get_int_array("block_out_channels", &[320, 640, 1280, 1280]);
        let block_count = block_out.len();
        if block_count == 0 {
            return Err(io_err(format!("unsupported UNet in {}: no block_out_channels", dir.display())));
        }
        let base_channels = block_out[0] as usize;
        let in_channels = ckpt.get_int("in_channels", 4) as usize;
        let out_channels = ckpt.get_int("out_channels", 4) as usize;
        let cross_dim = ckpt.get_int("cross_attention_dim", 768) as usize;
        let sample_size = ckpt.get_int("sample_size", 64) as usize;
        let groups = ckpt.get_int("norm_num_groups", 32) as usize;
        let eps = ckpt.get_double("norm_eps", 1e-5) as f32;
        let flip_sin_to_cos = ckpt.get_bool("flip_sin_to_cos", true);
        let freq_shift = ckpt.get_double("freq_shift", 0.0) as f32;
        let layers_per_block = ckpt.get_int("layers_per_block", 2) as usize;
        let down_types = ckpt.get_string_list("down_block_types");
        let up_types = ckpt.get_string_list("up_block_types");
        if down_types.len() < block_count || up_types.len() < block_count {
            return Err(io_err(format!(
                "unsupported UNet in {}: down/up block type lists are shorter than block_out_channels",
                dir.display()
            )));
        }
        let heads_i = if ckpt.has_config("num_attention_heads") {
            ckpt.get_int_list("num_attention_heads", block_count, 8)
        } else {
            ckpt.get_int_list("attention_head_dim", block_count, 8)
        };
        let heads: Vec<usize> = heads_i.iter().map(|&h| h as usize).collect();
        let t_layers_i = ckpt.get_int_list("transformer_layers_per_block", block_count, 1);
        let t_layers: Vec<usize> = t_layers_i.iter().map(|&v| v as usize).collect();
        let linear_proj = ckpt.get_bool("use_linear_projection", false);
        let add_type = ckpt.get_string_opt("addition_embed_type");
        let text_time = add_type == Some("text_time");
        let add_time_dim = ckpt.get_int("addition_time_embed_dim", 256) as usize;
        if ckpt.has_config("time_cond_proj_dim")
            || ckpt.has_config("class_embed_type")
            || ckpt.has_config("num_class_embeds")
            || ckpt.has_config("encoder_hid_dim_type")
            || (add_type.is_some() && !text_time)
        {
            return Err(io_err(format!(
                "unsupported UNet conditioning in {} (class/addition embeddings other than text_time)",
                dir.display()
            )));
        }
        if ckpt.get_string("time_embedding_type", "positional") != "positional" {
            return Err(io_err(format!("unsupported time_embedding_type in {}", dir.display())));
        }
        if ckpt.get_string("resnet_time_scale_shift", "default") != "default" {
            return Err(io_err(format!(
                "unsupported resnet_time_scale_shift in {}",
                dir.display()
            )));
        }
        let time_w1 = ld.lin("time_embedding.linear_1.weight")?;
        let time_b1 = ld.vec("time_embedding.linear_1.bias")?;
        let time_w2 = ld.lin("time_embedding.linear_2.weight")?;
        let time_b2 = ld.vec("time_embedding.linear_2.bias")?;
        let (add_w1, add_b1, add_w2, add_b2) = if text_time {
            (
                Some(ld.lin("add_embedding.linear_1.weight")?),
                Some(ld.vec("add_embedding.linear_1.bias")?),
                Some(ld.lin("add_embedding.linear_2.weight")?),
                Some(ld.vec("add_embedding.linear_2.bias")?),
            )
        } else {
            (None, None, None, None)
        };
        let conv_in = Conv {
            w: ld.conv("conv_in.weight")?,
            b: ld.vec("conv_in.bias")?,
        };
        let mut downs = Vec::with_capacity(block_count);
        for i in 0..block_count {
            let cross = down_types[i].starts_with("CrossAttn");
            let p = format!("down_blocks.{i}.");
            let mut rs = Vec::with_capacity(layers_per_block);
            let mut at = if cross { Some(Vec::with_capacity(layers_per_block)) } else { None };
            for j in 0..layers_per_block {
                rs.push(load_res(&ld, &format!("{p}resnets.{j}."))?);
                if let Some(at) = &mut at {
                    at.push(load_trans(
                        &ld,
                        &format!("{p}attentions.{j}."),
                        heads[i],
                        t_layers[i],
                    )?);
                }
            }
            let down = if ld.has(&format!("{p}downsamplers.0.conv.weight")) {
                Some(Conv {
                    w: ld.conv(&format!("{p}downsamplers.0.conv.weight"))?,
                    b: ld.vec(&format!("{p}downsamplers.0.conv.bias"))?,
                })
            } else {
                None
            };
            downs.push(Down { res: rs, att: at, down });
        }
        let mid_res = vec![
            load_res(&ld, "mid_block.resnets.0.")?,
            load_res(&ld, "mid_block.resnets.1.")?,
        ];
        let mid_att = load_trans(
            &ld,
            "mid_block.attentions.0.",
            heads[block_count - 1],
            t_layers[block_count - 1],
        )?;
        let mut ups = Vec::with_capacity(block_count);
        for i in 0..block_count {
            let cross = up_types[i].starts_with("CrossAttn");
            let p = format!("up_blocks.{i}.");
            let lvl = block_count - 1 - i;
            let count = layers_per_block + 1;
            let mut rs = Vec::with_capacity(count);
            let mut at = if cross { Some(Vec::with_capacity(count)) } else { None };
            for j in 0..count {
                rs.push(load_res(&ld, &format!("{p}resnets.{j}."))?);
                if let Some(at) = &mut at {
                    at.push(load_trans(
                        &ld,
                        &format!("{p}attentions.{j}."),
                        heads[lvl],
                        t_layers[lvl],
                    )?);
                }
            }
            let up = if ld.has(&format!("{p}upsamplers.0.conv.weight")) {
                Some(Conv {
                    w: ld.conv(&format!("{p}upsamplers.0.conv.weight"))?,
                    b: ld.vec(&format!("{p}upsamplers.0.conv.bias"))?,
                })
            } else {
                None
            };
            ups.push(Up { res: rs, att: at, up });
        }
        let norm_out_g = ld.vec("conv_norm_out.weight")?;
        let norm_out_b = ld.vec("conv_norm_out.bias")?;
        let conv_out = Conv {
            w: ld.conv("conv_out.weight")?,
            b: ld.vec("conv_out.bias")?,
        };
        let _ = linear_proj;
        Ok(UNet {
            ops,
            ckpt,
            motion: None,
            frames: 1,
            in_channels,
            out_channels,
            block_count,
            cross_dim,
            text_time,
            sample_size,
            groups,
            eps,
            flip_sin_to_cos,
            freq_shift,
            base_channels,
            add_time_dim,
            time_w1,
            time_b1,
            time_w2,
            time_b2,
            add_w1,
            add_b1,
            add_w2,
            add_b2,
            conv_in,
            downs,
            mid_res,
            mid_att,
            ups,
            norm_out_g,
            norm_out_b,
            conv_out,
        })
    }

    /// `get_timestep_embedding`: `[cos | sin]` of `t · 10000^(-i / (dim/2 - shift))`, or `[sin | cos]` without
    /// `flipSinToCos`.
    pub fn timestep_embedding(t: f32, dim: usize, flip_sin_to_cos: bool, freq_shift: f32) -> Vec<f32> {
        let half = dim / 2;
        let mut out = vec![0f32; dim];
        let lg = (-10000f64.ln()) as f32;
        for i in 0..half {
            let exponent = lg * i as f32 / (half as f32 - freq_shift);
            let freq = f64::from(exponent).exp() as f32;
            let arg = t * freq;
            let s = f64::from(arg).sin() as f32;
            let c = f64::from(arg).cos() as f32;
            if flip_sin_to_cos {
                out[i] = c;
                out[half + i] = s;
            } else {
                out[i] = s;
                out[half + i] = c;
            }
        }
        out
    }

    /// diffusers `SinusoidalPositionalEmbedding`: `pe[p, 2i] = sin(p·w_i)`, `pe[p, 2i+1] = cos(p·w_i)`.
    pub fn sinusoidal_positions(max_seq: usize, channels: usize) -> Vec<f32> {
        let mut pe = vec![0f32; max_seq * channels];
        for p in 0..max_seq {
            for i in 0..channels / 2 {
                let w = (2.0 * i as f64 * (-10000f64.ln() / channels as f64)).exp();
                pe[p * channels + 2 * i] = (p as f64 * w).sin() as f32;
                pe[p * channels + 2 * i + 1] = (p as f64 * w).cos() as f32;
            }
        }
        pe
    }

    pub fn has_motion(&self) -> bool {
        self.motion.is_some()
    }

    pub fn motion_max_frames(&self) -> usize {
        self.motion.as_ref().map_or(1, |m| m.max_frames)
    }

    /// One evaluation of the network on an image or a video latent.
    pub fn forward(
        &mut self,
        sample: &Tensor,
        timestep: f32,
        cond: &Cond,
        frames: usize,
    ) -> Result<Tensor> {
        if frames > 1 && self.motion.is_none() {
            return Err(Error::invalid("this UNet has no motion adapter: it can only make single images"));
        }
        if let Some(m) = &self.motion
            && frames > m.max_frames
        {
            return Err(Error::invalid(format!(
                "at most {} frames (the motion adapter's temporal embedding), got {frames}",
                m.max_frames
            )));
        }
        if frames == 0 || !sample.dim(0).is_multiple_of(frames) {
            return Err(Error::invalid(format!(
                "batch {} is not a multiple of {frames} frames",
                sample.dim(0)
            )));
        }
        self.frames = frames;
        let b = sample.dim(0);
        let te = Self::timestep_embedding(timestep, self.base_channels, self.flip_sin_to_cos, self.freq_shift);
        let mut teb = vec![0f32; b * self.base_channels];
        for i in 0..b {
            teb[i * self.base_channels..(i + 1) * self.base_channels].copy_from_slice(&te);
        }
        let tin = self.ops.upload(teb, &[b, self.base_channels])?;
        let l1 = self.ops.linear(&tin, &self.time_w1, Some(&self.time_b1), None, Act::Silu)?;
        let mut emb = self.ops.linear(&l1, &self.time_w2, Some(&self.time_b2), None, Act::None)?;
        if self.text_time {
            let (pooled, time_ids) = match (cond.pooled, cond.time_ids) {
                (Some(p), Some(t)) => (p, t),
                _ => {
                    return Err(Error::invalid(
                        "this UNet needs pooled text embeddings and time ids (SDXL)",
                    ));
                }
            };
            let pd = pooled.len() / b;
            let n_ids = time_ids.len() / b;
            let mut a = vec![0f32; b * (pd + n_ids * self.add_time_dim)];
            for i in 0..b {
                let o = i * (pd + n_ids * self.add_time_dim);
                a[o..o + pd].copy_from_slice(&pooled[i * pd..(i + 1) * pd]);
                for j in 0..n_ids {
                    let e = Self::timestep_embedding(
                        time_ids[i * n_ids + j],
                        self.add_time_dim,
                        self.flip_sin_to_cos,
                        self.freq_shift,
                    );
                    let dst = o + pd + j * self.add_time_dim;
                    a[dst..dst + self.add_time_dim].copy_from_slice(&e);
                }
            }
            let ain = self.ops.upload(a, &[b, b * (pd + n_ids * self.add_time_dim) / b])?;
            let aw1 = self.add_w1.as_ref().unwrap();
            let ab1 = self.add_b1.as_ref().unwrap();
            let aw2 = self.add_w2.as_ref().unwrap();
            let ab2 = self.add_b2.as_ref().unwrap();
            let a1 = self.ops.linear(&ain, aw1, Some(ab1), None, Act::Silu)?;
            let aug = self.ops.linear(&a1, aw2, Some(ab2), None, Act::None)?;
            emb = self.ops.add(&emb, &aug)?;
        }
        let emb_act = self.ops.silu(&emb)?;
        let mut skips: Vec<Tensor> = Vec::new();
        let mut x = self.ops.conv2d(
            sample,
            &self.conv_in.w,
            Some(&self.conv_in.b),
            1,
            1,
            1,
            1,
            1,
            None,
            None,
        )?;
        skips.push(x.clone());
        for i in 0..self.downs.len() {
            let layers = self.downs[i].res.len();
            for j in 0..layers {
                x = self.resnet(&self.downs[i].res[j], &x, &emb_act)?;
                if let Some(att) = &self.downs[i].att {
                    x = self.transformer(&att[j], &x, cond.encoder)?;
                }
                if frames > 1 {
                    let m = &self.motion.as_ref().unwrap().down[i][j];
                    x = self.motion(m, &x)?;
                }
                skips.push(x.clone());
            }
            if let Some(d) = &self.downs[i].down {
                x = self.ops.conv2d(&x, &d.w, Some(&d.b), 2, 1, 1, 1, 1, None, None)?;
                skips.push(x.clone());
            }
        }
        x = self.resnet(&self.mid_res[0], &x, &emb_act)?;
        x = self.transformer(&self.mid_att, &x, cond.encoder)?;
        if frames > 1
            && let Some(mid) = &self.motion.as_ref().unwrap().mid
        {
            x = self.motion(&mid[0], &x)?;
        }
        x = self.resnet(&self.mid_res[1], &x, &emb_act)?;
        for i in 0..self.ups.len() {
            let layers = self.ups[i].res.len();
            for j in 0..layers {
                let skip = skips.pop().ok_or_else(|| Error::invalid("UNet skip stack underflow"))?;
                let cat = self.ops.concat(&x, &skip)?;
                x = self.resnet(&self.ups[i].res[j], &cat, &emb_act)?;
                if let Some(att) = &self.ups[i].att {
                    x = self.transformer(&att[j], &x, cond.encoder)?;
                }
                if frames > 1 {
                    let m = &self.motion.as_ref().unwrap().up[i][j];
                    x = self.motion(m, &x)?;
                }
            }
            if let Some(u) = &self.ups[i].up {
                x = self.ops.upsample_conv(&x, &u.w, Some(&u.b))?;
            }
        }
        let nrm = self
            .ops
            .group_norm(&x, &self.norm_out_g, &self.norm_out_b, self.groups, self.eps, true)?;
        self.ops.conv2d(
            &nrm,
            &self.conv_out.w,
            Some(&self.conv_out.b),
            1,
            1,
            1,
            1,
            1,
            None,
            None,
        )
    }

    fn resnet(&self, r: &Res, x: &Tensor, emb_act: &Tensor) -> Result<Tensor> {
        let h = self
            .ops
            .group_norm(x, &r.n1g, &r.n1b, self.groups, self.eps, true)?;
        let t = self.ops.linear(emb_act, &r.tw, Some(&r.tb), None, Act::None)?;
        let c1 = self.ops.conv2d(&h, &r.c1w, Some(&r.c1b), 1, 1, 1, 1, 1, Some(&t), None)?;
        let h2 = self
            .ops
            .group_norm(&c1, &r.n2g, &r.n2b, self.groups, self.eps, true)?;
        let shortcut_owned;
        let shortcut: &Tensor = if let Some(sw) = &r.sw {
            shortcut_owned = self.ops.conv2d(x, sw, r.sb.as_ref(), 1, 0, 0, 0, 0, None, None)?;
            &shortcut_owned
        } else {
            x
        };
        self.ops.conv2d(&h2, &r.c2w, Some(&r.c2b), 1, 1, 1, 1, 1, None, Some(shortcut))
    }

    fn transformer(&self, t: &Trans, x: &Tensor, enc: &Tensor) -> Result<Tensor> {
        let n = self.ops.group_norm(x, &t.ng, &t.nb, self.groups, 1e-6, false)?;
        let mut h = self.ops.linear(&n, &t.pinw, Some(&t.pinb), None, Act::None)?;
        for bl in &t.blocks {
            h = self.block(bl, &h, enc)?;
        }
        self.ops.linear(&h, &t.poutw, Some(&t.poutb), Some(x), Act::None)
    }

    fn block(&self, b: &Block, h: &Tensor, enc: &Tensor) -> Result<Tensor> {
        let n1 = self.ops.layer_norm(h, Some(&b.n1g), Some(&b.n1b), 1e-5)?;
        let a1 = self.attention(&b.a1, &n1, &n1, h)?;
        let n2 = self.ops.layer_norm(&a1, Some(&b.n2g), Some(&b.n2b), 1e-5)?;
        let a2 = self.attention(&b.a2, &n2, enc, &a1)?;
        let n3 = self.ops.layer_norm(&a2, Some(&b.n3g), Some(&b.n3b), 1e-5)?;
        let g = self.ops.linear(&n3, &b.f0w, Some(&b.f0b), None, Act::None)?;
        let gg = self.ops.geglu(&g)?;
        self.ops.linear(&gg, &b.f2w, Some(&b.f2b), Some(&a2), Act::None)
    }

    fn attention(&self, a: &Attn, x: &Tensor, ctx: &Tensor, residual: &Tensor) -> Result<Tensor> {
        let q = self.ops.linear(x, &a.q, None, None, Act::None)?;
        let k = self.ops.linear(ctx, &a.k, None, None, Act::None)?;
        let v = self.ops.linear(ctx, &a.v, None, None, Act::None)?;
        let o = self.ops.attention(&q, &k, &v, a.heads, false)?;
        self.ops.linear(&o, &a.ow, Some(&a.ob), Some(residual), Act::None)
    }

    // ------------------------------------------------------------------ motion adapter (AnimateDiff)

    /// Loads the motion modules of an AnimateDiff `MotionAdapter` and attaches them to this network.
    pub fn attach_motion(&mut self, dir: &Path) -> Result<()> {
        if self.motion.is_some() {
            return Err(Error::invalid("a motion adapter is already attached"));
        }
        let set = load_motion_set(self.ops.as_ops(), dir, &self.ckpt)?;
        self.motion = Some(set);
        Ok(())
    }

    fn motion(&self, m: &Motion, x: &Tensor) -> Result<Tensor> {
        let f = self.frames;
        let bf = x.dim(0);
        let bsz = bf / f;
        let h = x.dim(1);
        let w = x.dim(2);
        let c = x.dim(3);
        let n = self.ops.group_norm_samples(x, &m.ng, &m.nb, m.groups, 1e-6, false, bsz)?;
        let t = self.ops.swap_axes(&n, bsz, f, h * w, &[bsz * h * w, f, c])?;
        let mut hs = self.ops.linear(&t, &m.pinw, Some(&m.pinb), None, Act::None)?;
        for bl in &m.blocks {
            hs = self.motion_block(bl, &hs, f)?;
        }
        let o = self.ops.linear(&hs, &m.poutw, Some(&m.poutb), None, Act::None)?;
        let back = self.ops.swap_axes(&o, bsz, h * w, f, &[bf, h, w, c])?;
        self.ops.add(&back, x)
    }

    fn motion_block(&self, b: &MBlock, h: &Tensor, f: usize) -> Result<Tensor> {
        let n1 = self.ops.layer_norm(h, Some(&b.n1g), Some(&b.n1b), 1e-5)?;
        let p1 = self.ops.add_rows(&n1, &b.pos, f)?;
        let a1 = self.attention(&b.a1, &p1, &p1, h)?;
        let n2 = self.ops.layer_norm(&a1, Some(&b.n2g), Some(&b.n2b), 1e-5)?;
        let p2 = self.ops.add_rows(&n2, &b.pos, f)?;
        let a2 = self.attention(&b.a2, &p2, &p2, &a1)?;
        let n3 = self.ops.layer_norm(&a2, Some(&b.n3g), Some(&b.n3b), 1e-5)?;
        let g = self.ops.linear(&n3, &b.f0w, Some(&b.f0b), None, Act::None)?;
        let gg = self.ops.geglu(&g)?;
        self.ops.linear(&gg, &b.f2w, Some(&b.f2b), Some(&a2), Act::None)
    }

    /// Bytes of the checkpoint this network was read from (with the motion adapter, if attached).
    pub fn weight_bytes(&self) -> u64 {
        self.ckpt.bytes() + self.motion.as_ref().map_or(0, |m| m.ckpt.bytes())
    }
}

fn fmt_ints(v: &[i32]) -> String {
    let parts: Vec<String> = v.iter().map(|x| x.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

fn load_motion_set(ops: &dyn Ops, dir: &Path, unet_ckpt: &Checkpoint) -> Result<MotionSet> {
    let mc = Checkpoint::open(dir, "diffusion_pytorch_model")?;
    let ml = Loader::new(ops, &mc);
    let block_out = mc.get_int_array("block_out_channels", &[320, 640, 1280, 1280]);
    let unet_blocks = unet_ckpt.get_int_array("block_out_channels", &[320, 640, 1280, 1280]);
    if block_out != unet_blocks {
        return Err(io_err(format!(
            "the motion adapter in {} was made for blocks {}, this UNet has {}",
            dir.display(),
            fmt_ints(&block_out),
            fmt_ints(&unet_blocks)
        )));
    }
    let n = block_out.len();
    let layers = mc.get_int_list("motion_layers_per_block", n, 2);
    let t_layers = mc.get_int_list("motion_transformer_layers_per_block", n, 1);
    let heads = mc.get_int_list("motion_num_attention_heads", n, 8);
    let mg = mc.get_int("motion_norm_num_groups", 32) as usize;
    let max_seq = mc.get_int("motion_max_seq_length", 32) as usize;
    if mc.get_string("motion_activation_fn", "geglu") != "geglu"
        || mc.has_config("motion_cross_attention_dim")
    {
        return Err(io_err(format!(
            "unsupported motion adapter configuration in {} (geglu self-attention modules only)",
            dir.display()
        )));
    }
    let mut down = Vec::with_capacity(n);
    let mut up = Vec::with_capacity(n);
    for i in 0..n {
        let li = layers[i].max(0) as usize;
        let mut d = Vec::with_capacity(li);
        for j in 0..li {
            d.push(load_motion_module(
                &ml,
                &format!("down_blocks.{i}.motion_modules.{j}."),
                block_out[i] as usize,
                heads[i] as usize,
                t_layers[i] as usize,
                mg,
                max_seq,
            )?);
        }
        down.push(d);
        let r = n - 1 - i;
        let lr = layers[r].max(0) as usize;
        let mut u = Vec::with_capacity(lr + 1);
        for j in 0..=lr {
            u.push(load_motion_module(
                &ml,
                &format!("up_blocks.{i}.motion_modules.{j}."),
                block_out[r] as usize,
                heads[r] as usize,
                t_layers[r] as usize,
                mg,
                max_seq,
            )?);
        }
        up.push(u);
    }
    let mut mid = None;
    if mc.get_bool("use_motion_mid_block", true) {
        let mid_layers = mc.get_int("motion_mid_block_layers_per_block", 1);
        if mid_layers != 1 {
            return Err(io_err(format!(
                "unsupported motion adapter: {mid_layers} motion modules in the middle block (1 expected)"
            )));
        }
        let mt = mc.get_int_list("motion_transformer_layers_per_mid_block", mid_layers as usize, 1);
        let mut m = Vec::with_capacity(mid_layers as usize);
        for j in 0..mid_layers as usize {
            m.push(load_motion_module(
                &ml,
                &format!("mid_block.motion_modules.{j}."),
                block_out[n - 1] as usize,
                heads[n - 1] as usize,
                mt[j] as usize,
                mg,
                max_seq,
            )?);
        }
        mid = Some(m);
    }
    Ok(MotionSet { ckpt: mc, down, mid, up, max_frames: max_seq })
}

#[allow(clippy::too_many_arguments)]
fn load_motion_module(
    ml: &Loader,
    p: &str,
    channels: usize,
    heads: usize,
    depth: usize,
    groups: usize,
    max_seq: usize,
) -> Result<Motion> {
    let mut bs = Vec::with_capacity(depth);
    for i in 0..depth {
        let q = format!("{p}transformer_blocks.{i}.");
        bs.push(MBlock {
            n1g: ml.vec(&format!("{q}norm1.weight"))?,
            n1b: ml.vec(&format!("{q}norm1.bias"))?,
            a1: load_attn(ml, &format!("{q}attn1."), heads)?,
            n2g: ml.vec(&format!("{q}norm2.weight"))?,
            n2b: ml.vec(&format!("{q}norm2.bias"))?,
            a2: load_attn(ml, &format!("{q}attn2."), heads)?,
            n3g: ml.vec(&format!("{q}norm3.weight"))?,
            n3b: ml.vec(&format!("{q}norm3.bias"))?,
            f0w: ml.lin(&format!("{q}ff.net.0.proj.weight"))?,
            f0b: ml.vec(&format!("{q}ff.net.0.proj.bias"))?,
            f2w: ml.lin(&format!("{q}ff.net.2.weight"))?,
            f2b: ml.vec(&format!("{q}ff.net.2.bias"))?,
            pos: {
                let name = format!("{q}pos_embed.pe");
                if ml.has(&name) {
                    ml.vec(&name)?
                } else {
                    ml.ops.vector(UNet::sinusoidal_positions(max_seq, channels), &[max_seq, channels])?
                }
            },
        });
    }
    Ok(Motion {
        ng: ml.vec(&format!("{p}norm.weight"))?,
        nb: ml.vec(&format!("{p}norm.bias"))?,
        pinw: ml.lin(&format!("{p}proj_in.weight"))?,
        pinb: ml.vec(&format!("{p}proj_in.bias"))?,
        blocks: bs,
        poutw: ml.lin(&format!("{p}proj_out.weight"))?,
        poutb: ml.vec(&format!("{p}proj_out.bias"))?,
        groups,
    })
}
