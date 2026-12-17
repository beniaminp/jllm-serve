//! Port of `vision/ClipCpu.java`: the vision encoder on the CPU (patch embedding, transformer blocks, projector) in
//! float32 with the weights dequantized on the fly from the projector file. It follows llama.cpp's graph for each
//! projector type (`idefics3`, `gemma3`, `qwen2vl_merger`, `qwen2.5vl_merger`, `qwen3vl_merger`); see docs/20 and
//! `rust/docs/24-vision.md`.
#![forbid(unsafe_code)]

use super::clip_model::{Act, ClipModel, Layer, Mat};
use super::preprocess::{Pixels, Projector};
use super::vision_encoder::{Encoded, VisionEncoder};
use super::vmath;
use jllm_base::{Error, Result};
use jllm_cpu::ThreadPool;
use std::sync::Arc;

/// Called with the hidden state after each block (Qwen3-VL's deepstack taps some of them).
type LayerHook<'a> = &'a mut dyn FnMut(usize, &Layer, &[f32]);

/// The CPU vision encoder, bound to one projector file and its thread pool.
pub struct ClipCpu {
    m: Arc<ClipModel>,
    pool: Arc<ThreadPool>,
}

fn filename(m: &ClipModel) -> String {
    m.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

impl ClipCpu {
    /// `ClipCpu(ClipModel, int threads)`: owns a pool of `threads` threads.
    pub fn new(m: Arc<ClipModel>, threads: usize) -> Result<ClipCpu> {
        if m.n_embd.rem_euclid(vmath::PAD as i32) != 0 {
            return Err(Error::invalid(format!(
                "the encoder width {} is not a multiple of {}",
                m.n_embd,
                vmath::PAD
            )));
        }
        Ok(ClipCpu { m, pool: Arc::new(ThreadPool::new(threads)) })
    }

    /// `ClipCpu(ClipModel, ThreadPool, boolean)` with a shared pool.
    pub fn with_pool(m: Arc<ClipModel>, pool: Arc<ThreadPool>) -> Result<ClipCpu> {
        if m.n_embd.rem_euclid(vmath::PAD as i32) != 0 {
            return Err(Error::invalid(format!(
                "the encoder width {} is not a multiple of {}",
                m.n_embd,
                vmath::PAD
            )));
        }
        Ok(ClipCpu { m, pool })
    }

    pub fn model(&self) -> &Arc<ClipModel> {
        &self.m
    }

    // ------------------------------------------------------------------ building blocks

    #[allow(clippy::too_many_arguments)]
    fn lin(&self, w: &Mat, bias: Option<&[f32]>, x: &[f32], t: usize, k_pad: usize, y: &mut [f32], ldy: usize) {
        let rows = |r0: usize, n: usize, dst: &mut [f32]| {
            w.rows(r0, n, dst, k_pad).expect("a matrix validated at load");
        };
        vmath::gemm(&self.pool, &rows, w.rows, k_pad, bias, x, t, y, ldy);
    }

    #[allow(clippy::too_many_arguments)]
    fn norm(&self, rms: bool, x: &[f32], t: usize, n: usize, w: Option<&[f32]>, b: Option<&[f32]>, out: &mut [f32]) {
        if rms {
            vmath::rms_norm(&self.pool, x, t, n, w, self.m.eps, out);
        } else {
            vmath::layer_norm(&self.pool, x, t, n, w, b, self.m.eps, out);
        }
    }

    fn norm_in_place(&self, rms: bool, x: &mut [f32], t: usize, n: usize, w: Option<&[f32]>, b: Option<&[f32]>) {
        let src = x.to_vec();
        self.norm(rms, &src, t, n, w, b, x);
    }

    fn act_kind(&self) -> usize {
        match self.m.act {
            Act::Gelu => 0,
            Act::Silu => 1,
            Act::GeluQuick => 2,
        }
    }

    fn need<'a>(&self, o: &'a Option<Mat>, il: usize, what: &str) -> Result<&'a Mat> {
        o.as_ref()
            .ok_or_else(|| Error::invalid(format!("the projector layer {il} has no {what} tensor")))
    }

    /// The transformer blocks over `x` (`t x nEmbd`), in place.
    #[allow(clippy::too_many_arguments)]
    fn blocks(
        &self,
        x: &mut [f32],
        t: usize,
        rms: bool,
        pos_a: Option<&[i32]>,
        pos_b: Option<&[i32]>,
        theta: f32,
        win_start: Option<&[i32]>,
        n_win: usize,
        mut hook: Option<LayerHook<'_>>,
    ) -> Result<()> {
        let e = self.m.n_embd as usize;
        let heads = self.m.n_head as usize;
        if heads == 0 || !e.is_multiple_of(heads) {
            return Err(Error::invalid(format!("the encoder width {e} is not divisible by {heads} heads")));
        }
        let dh = e / heads;
        let ld_f = vmath::pad(self.m.n_ff as usize);
        let scale = 1.0f32 / (dh as f64).sqrt() as f32;
        let mut h = vec![0f32; t * e];
        let mut q = vec![0f32; t * e];
        let mut k = vec![0f32; t * e];
        let mut v = vec![0f32; t * e];
        let mut att = vec![0f32; t * e];
        let mut tmp = vec![0f32; t * e];
        let mut f1 = vec![0f32; t * ld_f];
        let mut f2: Option<Vec<f32>> = None;
        let full = [0i32, t as i32];
        let kind = self.act_kind();
        for il in 0..self.m.n_layer as usize {
            let l = &self.m.layers[il];
            self.norm(rms, x, t, e, l.ln1_w.as_deref(), l.ln1_b.as_deref(), &mut h);
            if let Some(qkvw) = &l.qkv {
                let mut qkv = vec![0f32; t * 3 * e];
                self.lin(qkvw, l.qkv_b.as_deref(), &h, t, e, &mut qkv, 3 * e);
                for r in 0..t {
                    q[r * e..(r + 1) * e].copy_from_slice(&qkv[r * 3 * e..r * 3 * e + e]);
                    k[r * e..(r + 1) * e].copy_from_slice(&qkv[r * 3 * e + e..r * 3 * e + 2 * e]);
                    v[r * e..(r + 1) * e].copy_from_slice(&qkv[r * 3 * e + 2 * e..r * 3 * e + 3 * e]);
                }
            } else {
                self.lin(self.need(&l.q, il, "attn_q.weight")?, l.q_b.as_deref(), &h, t, e, &mut q, e);
                self.lin(self.need(&l.k, il, "attn_k.weight")?, l.k_b.as_deref(), &h, t, e, &mut k, e);
                self.lin(self.need(&l.v, il, "attn_v.weight")?, l.v_b.as_deref(), &h, t, e, &mut v, e);
            }
            if let Some(pa) = pos_a {
                let pb = pos_b.ok_or_else(|| Error::invalid("2-D rotary positions need both axes"))?;
                vmath::rope2d(&self.pool, &mut q, t, heads, dh, pa, pb, theta);
                vmath::rope2d(&self.pool, &mut k, t, heads, dh, pa, pb, theta);
            }
            let full_attn = win_start.is_none() || self.m.n_wa_pattern <= 0 || (il as i32 + 1) % self.m.n_wa_pattern == 0;
            if full_attn {
                vmath::attention(&self.pool, &q, &k, &v, t, heads, dh, scale, &full, 1, &mut att);
            } else {
                let ws = win_start.expect("checked above");
                vmath::attention(&self.pool, &q, &k, &v, t, heads, dh, scale, ws, n_win, &mut att);
            }
            self.lin(self.need(&l.o, il, "attn_out.weight")?, l.o_b.as_deref(), &att, t, e, &mut tmp, e);
            vmath::add_to(&self.pool, x, &tmp);
            self.norm(rms, x, t, e, l.ln2_w.as_deref(), l.ln2_b.as_deref(), &mut h);
            self.lin(self.need(&l.up, il, "ffn_up.weight")?, l.up_b.as_deref(), &h, t, e, &mut f1, ld_f);
            if let Some(gate) = &l.gate {
                let f2v = f2.get_or_insert_with(|| vec![0f32; t * ld_f]);
                self.lin(gate, l.gate_b.as_deref(), &h, t, e, f2v, ld_f);
                vmath::gated(&self.pool, f2v, &f1, kind);
                self.lin(self.need(&l.down, il, "ffn_down.weight")?, l.down_b.as_deref(), f2v, t, ld_f, &mut tmp, e);
            } else {
                vmath::activate(&self.pool, &mut f1, kind);
                self.lin(self.need(&l.down, il, "ffn_down.weight")?, l.down_b.as_deref(), &f1, t, ld_f, &mut tmp, e);
            }
            vmath::add_to(&self.pool, x, &tmp);
            if let Some(hk) = hook.as_deref_mut() {
                hk(il, l, x);
            }
        }
        Ok(())
    }

    /// The patch embedding weights as a float matrix `[nEmbd][kPad]`: the sum of the file's conv tensors.
    fn patch_weights(&self, k_pad: usize, names: &[&str]) -> Result<Vec<f32>> {
        let mut w: Option<Vec<f32>> = None;
        for &name in names {
            if !self.m.has(name) {
                continue;
            }
            let c = self.m.conv_mat(name)?;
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
        w.ok_or_else(|| Error::invalid(format!("{}: no patch embedding tensor", filename(&self.m))))
    }

    /// The flattened patches of the image, one row per patch (`3 * p * p` values in the conv weights' order:
    /// channel, row, column; zero padded to `kPad`) for the patches `(orderY[i], orderX[i])`.
    fn unfold(&self, px: &Pixels, order_y: &[i32], order_x: &[i32], k_pad: usize) -> Vec<f32> {
        let p = self.m.patch_size as usize;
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

    fn patch_embed(&self, patches: &[f32], t: usize, k_pad: usize, w: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
        let e = self.m.n_embd as usize;
        let mut x = vec![0f32; t * e];
        let rows = |r0: usize, n: usize, dst: &mut [f32]| {
            dst[..n * k_pad].copy_from_slice(&w[r0 * k_pad..(r0 + n) * k_pad]);
        };
        vmath::gemm(&self.pool, &rows, e, k_pad, bias, patches, t, &mut x, e);
        x
    }

    // ------------------------------------------------------------------ SigLIP (SmolVLM, Gemma 3)

    fn siglip(&self, px: &Pixels) -> Result<Encoded> {
        let p = self.m.patch_size as usize;
        if !px.width.is_multiple_of(p) || !px.height.is_multiple_of(p) {
            return Err(Error::invalid(format!(
                "image {}x{} is not a multiple of the patch size {p}",
                px.width, px.height
            )));
        }
        let gx = px.width / p;
        let gy = px.height / p;
        let t = gx * gy;
        let e = self.m.n_embd as usize;
        let k_pad = vmath::pad(3 * p * p);
        let mut oy = vec![0i32; t];
        let mut ox = vec![0i32; t];
        for i in 0..t {
            oy[i] = (i / gx) as i32;
            ox[i] = (i % gx) as i32;
        }
        let patches = self.unfold(px, &oy, &ox, k_pad);
        let pw = self.patch_weights(k_pad, &["v.patch_embd.weight"])?;
        let bias = self.m.vec_opt("v.patch_embd.bias")?;
        let mut x = self.patch_embed(&patches, t, k_pad, &pw, bias.as_deref());
        let pos = self.m.mat("v.position_embd.weight")?;
        if pos.rows != t || pos.cols != e {
            return Err(Error::invalid(format!(
                "position embeddings {pos} do not fit {gx}x{gy} patches of width {e}"
            )));
        }
        let pe = pos.to_floats()?;
        vmath::add_to(&self.pool, &mut x, &pe);
        if let Some(pre_w) = self.m.vec_opt("v.pre_ln.weight")? {
            let pre_b = self.m.vec_opt("v.pre_ln.bias")?;
            self.norm_in_place(false, &mut x, t, e, Some(&pre_w), pre_b.as_deref());
        }
        self.blocks(&mut x, t, false, None, None, 0.0, None, 0, None)?;
        if let Some(post_w) = self.m.vec_opt("v.post_ln.weight")? {
            let post_b = self.m.vec_opt("v.post_ln.bias")?;
            self.norm_in_place(false, &mut x, t, e, Some(&post_w), post_b.as_deref());
        }
        match self.m.projector {
            Projector::Idefics3 => self.idefics3_projector(&x, gx, gy),
            Projector::Gemma3 => self.gemma3_projector(&x, gx, gy),
            _ => Err(Error::invalid("siglip encoder called for a non-SigLIP projector")),
        }
    }

    /// Pixel shuffle: each `s x s` block of patches becomes one token of `s*s*E` features, then a linear map.
    fn idefics3_projector(&self, x: &[f32], gx: usize, gy: usize) -> Result<Encoded> {
        let s = self.m.n_merge as usize;
        let e = self.m.n_embd as usize;
        let ox = gx / s;
        let oy = gy / s;
        let tokens = ox * oy;
        let feat = e * s * s;
        let mut shuffled = vec![0f32; tokens * feat];
        for by in 0..oy {
            for bx in 0..ox {
                let dst = (by * ox + bx) * feat;
                for ys in 0..s {
                    for xs in 0..s {
                        let src = ((by * s + ys) * gx + bx * s + xs) * e;
                        let d = dst + (ys * s + xs) * e;
                        shuffled[d..d + e].copy_from_slice(&x[src..src + e]);
                    }
                }
            }
        }
        let fc = self.m.mat("mm.model.fc.weight")?;
        let mut out = vec![0f32; tokens * fc.rows];
        self.lin(&fc, None, &shuffled, tokens, feat, &mut out, fc.rows);
        Ok(Encoded::new(out, tokens, ox as i32, oy as i32, None))
    }

    /// Average pooling over `s x s` blocks of patches, RMS norm with the projector's weight, linear map.
    fn gemma3_projector(&self, x: &[f32], gx: usize, gy: usize) -> Result<Encoded> {
        let s = self.m.n_merge as usize;
        let e = self.m.n_embd as usize;
        let ox = gx / s;
        let oy = gy / s;
        let tokens = ox * oy;
        let mut pooled = vec![0f32; tokens * e];
        let inv = 1.0f32 / (s * s) as f32;
        for by in 0..oy {
            for bx in 0..ox {
                let dst = (by * ox + bx) * e;
                for ys in 0..s {
                    for xs in 0..s {
                        let src = ((by * s + ys) * gx + bx * s + xs) * e;
                        for i in 0..e {
                            pooled[dst + i] += x[src + i];
                        }
                    }
                }
                for i in 0..e {
                    pooled[dst + i] *= inv;
                }
            }
        }
        let nw = self.m.vec("mm.soft_emb_norm.weight")?;
        let mut normed = vec![0f32; tokens * e];
        vmath::rms_norm(&self.pool, &pooled, tokens, e, Some(&nw), self.m.eps, &mut normed);
        // mm.input_projection.weight is [in = e][out = text width] in the file's rows: out = normed . W
        let pj = self.m.mat("mm.input_projection.weight")?;
        let w = pj.to_floats()?;
        let n_out = pj.cols;
        let mut wt = vec![0f32; n_out * e];
        for i in 0..e {
            for o in 0..n_out {
                wt[o * e + i] = w[i * n_out + o];
            }
        }
        let mut out = vec![0f32; tokens * n_out];
        let rows = |r0: usize, n: usize, dst: &mut [f32]| {
            dst[..n * e].copy_from_slice(&wt[r0 * e..(r0 + n) * e]);
        };
        vmath::gemm(&self.pool, &rows, n_out, e, None, &normed, tokens, &mut out, n_out);
        Ok(Encoded::new(out, tokens, ox as i32, oy as i32, None))
    }

    // ------------------------------------------------------------------ Qwen-VL

    fn qwen(&self, px: &Pixels) -> Result<Encoded> {
        let p = self.m.patch_size as usize;
        let mg = self.m.n_merge as usize;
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
        let e = self.m.n_embd as usize;
        let rms = self.m.projector == Projector::Qwen25vl;
        // patch order: merge blocks of mg x mg patches, block rows first (the order the merger concatenates)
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
        // window attention (Qwen2.5-VL): blocks are regrouped so that each window is a contiguous range
        let mut block_order = vec![0usize; bw * bh]; // block_order[dst] = source block
        let mut win_start: Option<Vec<i32>> = None;
        let mut n_win = 0usize;
        if self.m.n_wa_pattern > 0 {
            let ws = if self.m.window_size > 0 { self.m.window_size as usize } else { 112 };
            let gw = (ws / p / mg).max(1);
            let mut starts: Vec<i32> = Vec::new();
            let mut dst = 0usize;
            let mut y = 0;
            while y < bh {
                let mut x = 0;
                while x < bw {
                    let wh = gw.min(bh - y);
                    let wwid = gw.min(bw - x);
                    starts.push((dst * mm) as i32);
                    for dy in 0..wh {
                        for dx in 0..wwid {
                            block_order[dst] = (y + dy) * bw + (x + dx);
                            dst += 1;
                        }
                    }
                    x += gw;
                }
                y += gw;
            }
            starts.push((dst * mm) as i32);
            n_win = starts.len() - 1;
            win_start = Some(starts);
            let mut ny = vec![0i32; t];
            let mut nx = vec![0i32; t];
            for d in 0..bw * bh {
                let src = block_order[d] * mm;
                ny[d * mm..(d + 1) * mm].copy_from_slice(&oy[src..src + mm]);
                nx[d * mm..(d + 1) * mm].copy_from_slice(&ox[src..src + mm]);
            }
            oy = ny;
            ox = nx;
        } else {
            for (i, b) in block_order.iter_mut().enumerate() {
                *b = i;
            }
        }
        let k_pad = vmath::pad(3 * p * p);
        let patches = self.unfold(px, &oy, &ox, k_pad);
        let pw = self.patch_weights(k_pad, &["v.patch_embd.weight", "v.patch_embd.weight.1"])?;
        let bias = self.m.vec_opt("v.patch_embd.bias")?;
        let mut x = self.patch_embed(&patches, t, k_pad, &pw, bias.as_deref());
        if self.m.projector == Projector::Qwen3vl {
            // learned positions, interpolated to the grid
            let pos = self.m.mat("v.position_embd.weight")?;
            let ip = Self::interpolated_positions(&pos, gx as i32, gy as i32, &oy, &ox)?;
            vmath::add_to(&self.pool, &mut x, &ip);
        }
        if let Some(pre_w) = self.m.vec_opt("v.pre_ln.weight")? {
            let pre_b = self.m.vec_opt("v.pre_ln.bias")?;
            self.norm_in_place(rms, &mut x, t, e, Some(&pre_w), pre_b.as_deref());
        }
        let mut deep: Vec<Vec<f32>> = Vec::new();
        let mut hook = |_il: usize, l: &Layer, hidden: &[f32]| {
            if self.m.projector == Projector::Qwen3vl && l.has_deepstack() {
                deep.push(self.deepstack_feature(l, hidden, t / mm, e * mm));
            }
        };
        self.blocks(
            &mut x,
            t,
            rms,
            Some(&oy),
            Some(&ox),
            10000.0,
            win_start.as_deref(),
            n_win,
            Some(&mut hook),
        )?;
        if let Some(post_w) = self.m.vec_opt("v.post_ln.weight")? {
            let post_b = self.m.vec_opt("v.post_ln.bias")?;
            self.norm_in_place(rms, &mut x, t, e, Some(&post_w), post_b.as_deref());
        }
        // merger: mg*mg consecutive tokens form one row of mm*E features
        let tokens = t / mm;
        let feat = e * mm;
        let w0 = self.m.mat("mm.0.weight")?;
        let w2 = self.m.mat("mm.2.weight")?;
        let hid_size = vmath::pad(w0.rows);
        let mut hid = vec![0f32; tokens * hid_size];
        self.lin(&w0, self.m.vec_opt("mm.0.bias")?.as_deref(), &x, tokens, feat, &mut hid, hid_size);
        vmath::activate(&self.pool, &mut hid, 0);
        let mut merged = vec![0f32; tokens * w2.rows];
        self.lin(&w2, self.m.vec_opt("mm.2.bias")?.as_deref(), &hid, tokens, hid_size, &mut merged, w2.rows);
        let out = if self.m.n_wa_pattern > 0 {
            // back to raster order of the merged grid
            let mut out = vec![0f32; merged.len()];
            let dim = w2.rows;
            for d in 0..tokens {
                let dst = block_order[d] * dim;
                out[dst..dst + dim].copy_from_slice(&merged[d * dim..(d + 1) * dim]);
            }
            out
        } else {
            merged
        };
        Ok(Encoded::new(out, tokens, bw as i32, bh as i32, if deep.is_empty() { None } else { Some(deep) }))
    }

    /// Qwen3-VL deepstack: the hidden state of a tapped block, 2 x 2 tokens per row, LayerNorm over the merged row, then
    /// fc1, GELU, fc2 (the same shape as the final merger): `tokens x projection_dim`.
    fn deepstack_feature(&self, l: &Layer, hidden: &[f32], tokens: usize, feat: usize) -> Vec<f32> {
        let mut normed = vec![0f32; tokens * feat];
        vmath::layer_norm(
            &self.pool,
            hidden,
            tokens,
            feat,
            l.ds_norm_w.as_deref(),
            l.ds_norm_b.as_deref(),
            self.m.eps,
            &mut normed,
        );
        let fc1 = l.ds_fc1.as_ref().expect("checked has_deepstack");
        let hid_size = vmath::pad(fc1.rows);
        let mut hid = vec![0f32; tokens * hid_size];
        self.lin(fc1, l.ds_fc1_b.as_deref(), &normed, tokens, feat, &mut hid, hid_size);
        vmath::activate(&self.pool, &mut hid, 0);
        let fc2 = l.ds_fc2.as_ref().expect("checked has_deepstack");
        let mut out = vec![0f32; tokens * fc2.rows];
        self.lin(fc2, l.ds_fc2_b.as_deref(), &hid, tokens, hid_size, &mut out, fc2.rows);
        out
    }

    /// Qwen3-VL's learned position embeddings (a square grid of `n x n`), resized to the image's patch grid with
    /// bilinear interpolation, corners aligned (ggml's `BILINEAR | ALIGN_CORNERS`), listed in the order of the tokens.
    pub fn interpolated_positions(pos: &Mat, gx: i32, gy: i32, oy: &[i32], ox: &[i32]) -> Result<Vec<f32>> {
        let n = (pos.rows as f64).sqrt().round() as i64;
        if n * n != pos.rows as i64 {
            return Err(Error::invalid(format!("position embeddings {pos} are not a square grid")));
        }
        let n = n as usize;
        let e = pos.cols;
        let tab = pos.to_floats()?;
        let mut out = vec![0f32; oy.len() * e];
        let sfy = if gy > 1 && n > 1 { (gy - 1) as f32 / (n - 1) as f32 } else { gy as f32 / n as f32 };
        let sfx = if gx > 1 && n > 1 { (gx - 1) as f32 / (n - 1) as f32 } else { gx as f32 / n as f32 };
        for i in 0..oy.len() {
            let y = oy[i] as f32 / sfy;
            let x = ox[i] as f32 / sfx;
            let mut y0 = (y.floor() as i32).max(0);
            let mut x0 = (x.floor() as i32).max(0);
            let y1 = (y0 + 1).min(n as i32 - 1);
            let x1 = (x0 + 1).min(n as i32 - 1);
            y0 = y0.min(n as i32 - 1);
            x0 = x0.min(n as i32 - 1);
            let dy = (y - y0 as f32).clamp(0.0, 1.0);
            let dx = (x - x0 as f32).clamp(0.0, 1.0);
            let (y0, x0, y1, x1) = (y0 as usize, x0 as usize, y1 as usize, x1 as usize);
            for c in 0..e {
                let v00 = tab[(y0 * n + x0) * e + c];
                let v01 = tab[(y0 * n + x1) * e + c];
                let v10 = tab[(y1 * n + x0) * e + c];
                let v11 = tab[(y1 * n + x1) * e + c];
                out[i * e + c] = (v00 * (1.0f32 - dx) + v01 * dx) * (1.0f32 - dy) + (v10 * (1.0f32 - dx) + v11 * dx) * dy;
            }
        }
        Ok(out)
    }
}

impl VisionEncoder for ClipCpu {
    fn name(&self) -> String {
        format!("cpu ({} threads)", self.pool.threads())
    }

    fn encode(&self, px: &Pixels) -> Result<Encoded> {
        match self.m.projector {
            Projector::Idefics3 | Projector::Gemma3 => self.siglip(px),
            Projector::Qwen2vl | Projector::Qwen25vl | Projector::Qwen3vl => self.qwen(px),
        }
    }
}
