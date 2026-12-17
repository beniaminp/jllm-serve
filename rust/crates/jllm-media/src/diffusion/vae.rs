//! Port of `diffusion/Vae.java`: `AutoencoderKL`, the variational auto-encoder between pixels `[B, H, W, 3]` (in
//! -1..1) and latents `[B, H/f, W/f, C]` (`f = 2^(blocks-1) = 8` for Stable Diffusion, `C = 4`).
//!
//! Large images are processed in overlapping tiles blended linearly, so the memory of the attention in the middle
//! block stays bounded. The tiling plan and the blending are the Java code line for line.

#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::Arc;

use jllm_base::{Error, Result};

use super::checkpoint::{Checkpoint, Loader};
use super::ops::{Act, Ops, OpsRef, Tensor};
use crate::javamath::{io_err, max_f32, min_f32};

struct Res {
    n1g: Tensor,
    n1b: Tensor,
    c1w: Tensor,
    c1b: Tensor,
    n2g: Tensor,
    n2b: Tensor,
    c2w: Tensor,
    c2b: Tensor,
    sw: Option<Tensor>,
    sb: Option<Tensor>,
}

struct Conv {
    w: Tensor,
    b: Tensor,
}

struct Mid {
    r0: Res,
    ng: Tensor,
    nb: Tensor,
    q: Tensor,
    qb: Tensor,
    k: Tensor,
    kb: Tensor,
    v: Tensor,
    vb: Tensor,
    o: Tensor,
    ob: Tensor,
    r1: Res,
}

struct Stage {
    res: Vec<Res>,
    sample: Option<Conv>,
}

/// The posterior of an image: per-latent-pixel mean and standard deviation (both `[B, h, w, C]`, unscaled).
pub struct Posterior {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub h: usize,
    pub w: usize,
}

/// The VAE (Java `Vae`).
pub struct Vae<'a> {
    ops: OpsRef<'a>,
    ckpt: Checkpoint,
    pub latent_channels: usize,
    /// Pixels per latent pixel.
    pub scale: usize,
    pub scaling_factor: f32,
    pub force_upcast: bool,
    groups: usize,
    eps: f32,
    blocks: usize,
    post_quant: Option<Conv>,
    quant: Option<Conv>,
    enc_in: Conv,
    enc: Vec<Stage>,
    enc_mid: Mid,
    enc_norm_g: Tensor,
    enc_norm_b: Tensor,
    enc_out: Conv,
    dec_in: Conv,
    dec_mid: Mid,
    dec: Vec<Stage>,
    dec_norm_g: Tensor,
    dec_norm_b: Tensor,
    dec_out: Conv,
    /// Largest latent edge decoded in one piece; bigger images are tiled.
    pub tile_latents: usize,
    /// Overlap of neighbouring tiles, in latent pixels.
    pub tile_overlap: usize,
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
        n2g: ld.vec(&format!("{p}norm2.weight"))?,
        n2b: ld.vec(&format!("{p}norm2.bias"))?,
        c2w: ld.conv(&format!("{p}conv2.weight"))?,
        c2b: ld.vec(&format!("{p}conv2.bias"))?,
        sw,
        sb,
    })
}

fn load_mid(ld: &Loader, p: &str) -> Result<Mid> {
    let a = format!("{p}attentions.0.");
    let legacy = !ld.has(&format!("{a}to_q.weight"));
    let names = if legacy {
        ["query", "key", "value", "proj_attn"]
    } else {
        ["to_q", "to_k", "to_v", "to_out.0"]
    };
    Ok(Mid {
        r0: load_res(ld, &format!("{p}resnets.0."))?,
        ng: ld.vec(&format!("{a}group_norm.weight"))?,
        nb: ld.vec(&format!("{a}group_norm.bias"))?,
        q: ld.lin(&format!("{a}{}.weight", names[0]))?,
        qb: ld.vec(&format!("{a}{}.bias", names[0]))?,
        k: ld.lin(&format!("{a}{}.weight", names[1]))?,
        kb: ld.vec(&format!("{a}{}.bias", names[1]))?,
        v: ld.lin(&format!("{a}{}.weight", names[2]))?,
        vb: ld.vec(&format!("{a}{}.bias", names[2]))?,
        o: ld.lin(&format!("{a}{}.weight", names[3]))?,
        ob: ld.vec(&format!("{a}{}.bias", names[3]))?,
        r1: load_res(ld, &format!("{p}resnets.1."))?,
    })
}

impl<'a> Vae<'a> {
    pub fn new(ops: &'a dyn Ops, dir: &Path) -> Result<Vae<'a>> {
        Vae::open(OpsRef::Borrowed(ops), dir)
    }

    /// As [`Vae::new`], owning the device handle so a pipeline can own the network.
    pub fn new_owned(ops: Arc<dyn Ops>, dir: &Path) -> Result<Vae<'static>> {
        Vae::open(OpsRef::Owned(ops), dir)
    }

    fn open(ops: OpsRef<'a>, dir: &Path) -> Result<Vae<'a>> {
        let ckpt = Checkpoint::open(dir, "diffusion_pytorch_model")?;
        let ld = Loader::new(ops.as_ops(), &ckpt);
        let block_out = ckpt.get_int_array("block_out_channels", &[128, 256, 512, 512]);
        let blocks = block_out.len();
        if blocks == 0 {
            return Err(io_err(format!("unsupported VAE in {}: no block_out_channels", dir.display())));
        }
        let scale = 1usize << (blocks - 1);
        let latent_channels = ckpt.get_int("latent_channels", 4) as usize;
        let scaling_factor = ckpt.get_double("scaling_factor", 0.18215) as f32;
        let force_upcast = ckpt.get_bool("force_upcast", true);
        let groups = ckpt.get_int("norm_num_groups", 32) as usize;
        let layers = ckpt.get_int("layers_per_block", 2) as usize;
        let post_quant = if ld.has("post_quant_conv.weight") {
            Some(Conv {
                w: ld.conv("post_quant_conv.weight")?,
                b: ld.vec("post_quant_conv.bias")?,
            })
        } else {
            None
        };
        let quant = if ld.has("quant_conv.weight") {
            Some(Conv {
                w: ld.conv("quant_conv.weight")?,
                b: ld.vec("quant_conv.bias")?,
            })
        } else {
            None
        };
        let enc_in = Conv {
            w: ld.conv("encoder.conv_in.weight")?,
            b: ld.vec("encoder.conv_in.bias")?,
        };
        let mut enc = Vec::with_capacity(blocks);
        for i in 0..blocks {
            let p = format!("encoder.down_blocks.{i}.");
            let mut rs = Vec::with_capacity(layers);
            for j in 0..layers {
                rs.push(load_res(&ld, &format!("{p}resnets.{j}."))?);
            }
            let dn = if ld.has(&format!("{p}downsamplers.0.conv.weight")) {
                Some(Conv {
                    w: ld.conv(&format!("{p}downsamplers.0.conv.weight"))?,
                    b: ld.vec(&format!("{p}downsamplers.0.conv.bias"))?,
                })
            } else {
                None
            };
            enc.push(Stage { res: rs, sample: dn });
        }
        let enc_mid = load_mid(&ld, "encoder.mid_block.")?;
        let enc_norm_g = ld.vec("encoder.conv_norm_out.weight")?;
        let enc_norm_b = ld.vec("encoder.conv_norm_out.bias")?;
        let enc_out = Conv {
            w: ld.conv("encoder.conv_out.weight")?,
            b: ld.vec("encoder.conv_out.bias")?,
        };
        let dec_in = Conv {
            w: ld.conv("decoder.conv_in.weight")?,
            b: ld.vec("decoder.conv_in.bias")?,
        };
        let dec_mid = load_mid(&ld, "decoder.mid_block.")?;
        let mut dec = Vec::with_capacity(blocks);
        for i in 0..blocks {
            let p = format!("decoder.up_blocks.{i}.");
            let count = layers + 1;
            let mut rs = Vec::with_capacity(count);
            for j in 0..count {
                rs.push(load_res(&ld, &format!("{p}resnets.{j}."))?);
            }
            let up = if ld.has(&format!("{p}upsamplers.0.conv.weight")) {
                Some(Conv {
                    w: ld.conv(&format!("{p}upsamplers.0.conv.weight"))?,
                    b: ld.vec(&format!("{p}upsamplers.0.conv.bias"))?,
                })
            } else {
                None
            };
            dec.push(Stage { res: rs, sample: up });
        }
        let dec_norm_g = ld.vec("decoder.conv_norm_out.weight")?;
        let dec_norm_b = ld.vec("decoder.conv_norm_out.bias")?;
        let dec_out = Conv {
            w: ld.conv("decoder.conv_out.weight")?,
            b: ld.vec("decoder.conv_out.bias")?,
        };
        Ok(Vae {
            ops,
            ckpt,
            latent_channels,
            scale,
            scaling_factor,
            force_upcast,
            groups,
            eps: 1e-6,
            blocks,
            post_quant,
            quant,
            enc_in,
            enc,
            enc_mid,
            enc_norm_g,
            enc_norm_b,
            enc_out,
            dec_in,
            dec_mid,
            dec,
            dec_norm_g,
            dec_norm_b,
            dec_out,
            tile_latents: 128,
            tile_overlap: 8,
        })
    }

    fn resnet(&self, r: &Res, x: &Tensor) -> Result<Tensor> {
        let h = self.ops.group_norm(x, &r.n1g, &r.n1b, self.groups, self.eps, true)?;
        let c1 = self.ops.conv2d(&h, &r.c1w, Some(&r.c1b), 1, 1, 1, 1, 1, None, None)?;
        let h2 = self.ops.group_norm(&c1, &r.n2g, &r.n2b, self.groups, self.eps, true)?;
        let shortcut_owned;
        let shortcut: &Tensor = if let Some(sw) = &r.sw {
            shortcut_owned = self.ops.conv2d(x, sw, r.sb.as_ref(), 1, 0, 0, 0, 0, None, None)?;
            &shortcut_owned
        } else {
            x
        };
        self.ops.conv2d(&h2, &r.c2w, Some(&r.c2b), 1, 1, 1, 1, 1, None, Some(shortcut))
    }

    fn middle(&self, m: &Mid, x: &Tensor) -> Result<Tensor> {
        let x = self.resnet(&m.r0, x)?;
        let n = self.ops.group_norm(&x, &m.ng, &m.nb, self.groups, self.eps, false)?;
        let q = self.ops.linear(&n, &m.q, Some(&m.qb), None, Act::None)?;
        let k = self.ops.linear(&n, &m.k, Some(&m.kb), None, Act::None)?;
        let v = self.ops.linear(&n, &m.v, Some(&m.vb), None, Act::None)?;
        let a = self.ops.attention(&q, &k, &v, 1, false)?;
        let o = self.ops.linear(&a, &m.o, Some(&m.ob), Some(&x), Act::None)?;
        self.resnet(&m.r1, &o)
    }

    /// Decodes latents (already divided by the scaling factor) to pixels.
    pub fn decode(&self, z: &[f32], b: usize, h: usize, w: usize) -> Result<Vec<f32>> {
        if h <= self.tile_latents && w <= self.tile_latents {
            return self.decode_tile(z, b, h, w);
        }
        self.decode_tiled(z, b, h, w, |tile, b, th, tw| self.decode_tile(tile, b, th, tw))
    }

    /// The tiling plan and the blending of [`Vae::decode`], for any tile decoder.
    pub fn decode_tiled<F>(
        &self,
        z: &[f32],
        b: usize,
        h: usize,
        w: usize,
        tile_decoder: F,
    ) -> Result<Vec<f32>>
    where
        F: Fn(&[f32], usize, usize, usize) -> Result<Vec<f32>>,
    {
        if self.tile_latents <= self.tile_overlap {
            return Err(Error::invalid("tile_latents must be greater than tile_overlap"));
        }
        let c = self.latent_channels;
        let hs = h * self.scale;
        let ws = w * self.scale;
        let step = self.tile_latents - self.tile_overlap;
        let blend = self.tile_overlap * self.scale;
        let mut out = vec![0f32; b * hs * ws * 3];
        let mut wsum = vec![0f32; hs * ws];
        let mut y0 = 0usize;
        while y0 < h {
            let th = self.tile_latents.min(h - y0);
            let mut x0 = 0usize;
            while x0 < w {
                let tw = self.tile_latents.min(w - x0);
                let mut tile = vec![0f32; b * th * tw * c];
                for bi in 0..b {
                    for y in 0..th {
                        let src = ((bi * h + y0 + y) * w + x0) * c;
                        let dst = ((bi * th + y) * tw) * c;
                        tile[dst..dst + tw * c].copy_from_slice(&z[src..src + tw * c]);
                    }
                }
                let img = tile_decoder(&tile, b, th, tw)?;
                blend_into(
                    &mut out,
                    &mut wsum,
                    &img,
                    b,
                    y0 * self.scale,
                    x0 * self.scale,
                    th * self.scale,
                    tw * self.scale,
                    hs,
                    ws,
                    blend,
                    y0 > 0,
                    x0 > 0,
                    y0 + th < h,
                    x0 + tw < w,
                    3,
                );
                if x0 + tw >= w {
                    break;
                }
                x0 += step;
            }
            if y0 + th >= h {
                break;
            }
            y0 += step;
        }
        for i in 0..hs * ws {
            let inv = 1f32 / wsum[i];
            for bi in 0..b {
                for k in 0..3 {
                    out[(bi * hs * ws + i) * 3 + k] *= inv;
                }
            }
        }
        Ok(out)
    }

    fn decode_tile(&self, z: &[f32], b: usize, h: usize, w: usize) -> Result<Vec<f32>> {
        let mut x = self
            .ops
            .upload(z.to_vec(), &[b, h, w, self.latent_channels])?;
        if let Some(pq) = &self.post_quant {
            x = self.ops.conv2d(&x, &pq.w, Some(&pq.b), 1, 0, 0, 0, 0, None, None)?;
        }
        let t = self.ops.conv2d(&x, &self.dec_in.w, Some(&self.dec_in.b), 1, 1, 1, 1, 1, None, None)?;
        x = self.middle(&self.dec_mid, &t)?;
        for s in &self.dec {
            for r in &s.res {
                x = self.resnet(r, &x)?;
            }
            if let Some(sample) = &s.sample {
                x = self.ops.upsample_conv(&x, &sample.w, Some(&sample.b))?;
            }
        }
        let nrm = self
            .ops
            .group_norm(&x, &self.dec_norm_g, &self.dec_norm_b, self.groups, self.eps, true)?;
        let out = self
            .ops
            .conv2d(&nrm, &self.dec_out.w, Some(&self.dec_out.b), 1, 1, 1, 1, 1, None, None)?;
        Ok(self.ops.download(&out))
    }

    /// The posterior of an image `[B, H, W, 3]` in -1..1; H and W multiples of the scale factor.
    pub fn encode(&self, img: &[f32], b: usize, hp: usize, wp: usize) -> Result<Posterior> {
        let tile_px = self.tile_latents * self.scale;
        if hp <= tile_px && wp <= tile_px {
            return self.encode_tile(img, b, hp, wp);
        }
        if self.tile_latents <= self.tile_overlap {
            return Err(Error::invalid("tile_latents must be greater than tile_overlap"));
        }
        let c = self.latent_channels;
        let h = hp / self.scale;
        let w = wp / self.scale;
        let step_px = (self.tile_latents - self.tile_overlap) * self.scale;
        let blend_lat = self.tile_overlap;
        let mut mean = vec![0f32; b * h * w * c];
        let mut std = vec![0f32; b * h * w * c];
        let mut wsum = vec![0f32; h * w];
        let mut y0 = 0usize;
        while y0 < hp {
            let th = tile_px.min(hp - y0);
            let mut x0 = 0usize;
            while x0 < wp {
                let tw = tile_px.min(wp - x0);
                let mut tile = vec![0f32; b * th * tw * 3];
                for bi in 0..b {
                    for y in 0..th {
                        let src = ((bi * hp + y0 + y) * wp + x0) * 3;
                        let dst = ((bi * th + y) * tw) * 3;
                        tile[dst..dst + tw * 3].copy_from_slice(&img[src..src + tw * 3]);
                    }
                }
                let p = self.encode_tile(&tile, b, th, tw)?;
                let top = y0 > 0;
                let left = x0 > 0;
                let bottom = y0 + th < hp;
                let right = x0 + tw < wp;
                blend_into(
                    &mut mean,
                    &mut wsum,
                    &p.mean,
                    b,
                    y0 / self.scale,
                    x0 / self.scale,
                    p.h,
                    p.w,
                    h,
                    w,
                    blend_lat,
                    top,
                    left,
                    bottom,
                    right,
                    c,
                );
                let mut ws2 = vec![0f32; h * w];
                blend_into(
                    &mut std,
                    &mut ws2,
                    &p.std,
                    b,
                    y0 / self.scale,
                    x0 / self.scale,
                    p.h,
                    p.w,
                    h,
                    w,
                    blend_lat,
                    top,
                    left,
                    bottom,
                    right,
                    c,
                );
                if x0 + tw >= wp {
                    break;
                }
                x0 += step_px;
            }
            if y0 + th >= hp {
                break;
            }
            y0 += step_px;
        }
        for i in 0..h * w {
            let inv = 1f32 / wsum[i];
            for bi in 0..b {
                for k in 0..c {
                    mean[(bi * h * w + i) * c + k] *= inv;
                    std[(bi * h * w + i) * c + k] *= inv;
                }
            }
        }
        Ok(Posterior { mean, std, h, w })
    }

    fn encode_tile(&self, img: &[f32], b: usize, hp: usize, wp: usize) -> Result<Posterior> {
        let x = self.ops.upload(img.to_vec(), &[b, hp, wp, 3])?;
        let mut x = self.ops.conv2d(&x, &self.enc_in.w, Some(&self.enc_in.b), 1, 1, 1, 1, 1, None, None)?;
        for s in &self.enc {
            for r in &s.res {
                x = self.resnet(r, &x)?;
            }
            if let Some(sample) = &s.sample {
                // asymmetric (0, 1, 0, 1) padding
                x = self
                    .ops
                    .conv2d(&x, &sample.w, Some(&sample.b), 2, 0, 0, 1, 1, None, None)?;
            }
        }
        x = self.middle(&self.enc_mid, &x)?;
        let nrm = self
            .ops
            .group_norm(&x, &self.enc_norm_g, &self.enc_norm_b, self.groups, self.eps, true)?;
        let mut moments = self
            .ops
            .conv2d(&nrm, &self.enc_out.w, Some(&self.enc_out.b), 1, 1, 1, 1, 1, None, None)?;
        if let Some(q) = &self.quant {
            moments = self.ops.conv2d(&moments, &q.w, Some(&q.b), 1, 0, 0, 0, 0, None, None)?;
        }
        let m = self.ops.download(&moments);
        let h = hp / self.scale;
        let w = wp / self.scale;
        let c = self.latent_channels;
        let mut mean = vec![0f32; b * h * w * c];
        let mut std = vec![0f32; b * h * w * c];
        for i in 0..b * h * w {
            for k in 0..c {
                mean[i * c + k] = m[i * 2 * c + k];
                let logvar = max_f32(-30f32, min_f32(20f32, m[i * 2 * c + c + k]));
                std[i * c + k] = (0.5 * f64::from(logvar)).exp() as f32;
            }
        }
        Ok(Posterior { mean, std, h, w })
    }

    /// Bytes of the checkpoint this network was read from.
    pub fn weight_bytes(&self) -> u64 {
        self.ckpt.bytes()
    }

    pub fn info(&self) -> Vec<String> {
        vec![
            format!("blocks={}", self.blocks),
            format!("scale={}", self.scale),
            format!("latent={}", self.latent_channels),
        ]
    }
}

#[allow(clippy::too_many_arguments)]
fn blend_into(
    out: &mut [f32],
    wsum: &mut [f32],
    tile: &[f32],
    b: usize,
    y0: usize,
    x0: usize,
    th: usize,
    tw: usize,
    hs: usize,
    ws: usize,
    blend: usize,
    top: bool,
    left: bool,
    bottom: bool,
    right: bool,
    ch: usize,
) {
    for y in 0..th {
        let mut wy = 1f32;
        if top && y < blend {
            wy = (y as f32 + 0.5f32) / blend as f32;
        }
        if bottom && th - 1 - y < blend {
            wy = min_f32(wy, ((th - 1 - y) as f32 + 0.5f32) / blend as f32);
        }
        for x in 0..tw {
            let mut wx = 1f32;
            if left && x < blend {
                wx = (x as f32 + 0.5f32) / blend as f32;
            }
            if right && tw - 1 - x < blend {
                wx = min_f32(wx, ((tw - 1 - x) as f32 + 0.5f32) / blend as f32);
            }
            let wt = wy * wx;
            let pix = (y0 + y) * ws + x0 + x;
            wsum[pix] += wt;
            for bi in 0..b {
                for k in 0..ch {
                    out[(bi * hs * ws + pix) * ch + k] +=
                        wt * tile[((bi * th + y) * tw + x) * ch + k];
                }
            }
        }
    }
}
