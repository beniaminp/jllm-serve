//! Port of `diffusion/ClipText.java`: the CLIP text transformer of Stable Diffusion (`CLIPTextModel`,
//! `CLIPTextModelWithProjection`), token + position embeddings, pre-norm causal transformer layers and a final layer
//! norm, with the layer math on [`Ops`].
//!
//! Which output a pipeline wants differs: SD 1.x / 2.x use the final-normed last layer; SDXL the (un-normed) input
//! of the last layer (`hidden_states[-2]`) of both encoders plus the projected end-of-text state of the second one.

#![forbid(unsafe_code)]

use std::path::Path;
use std::sync::Arc;

use jllm_base::{Error, Result};

use super::checkpoint::{Checkpoint, Loader};
use super::ops::{Act, Ops, OpsRef, Tensor};

/// The output of [`ClipText::encode`].
pub struct Output {
    /// `[B, L, hidden]` on the ops' device.
    pub hidden: Tensor,
    /// Projected end-of-text state `[B, projection]`, or `None`.
    pub pooled: Option<Vec<f32>>,
}

struct Layer {
    ln1g: Tensor,
    ln1b: Tensor,
    wq: Tensor,
    bq: Tensor,
    wk: Tensor,
    bk: Tensor,
    wv: Tensor,
    bv: Tensor,
    wo: Tensor,
    bo: Tensor,
    ln2g: Tensor,
    ln2b: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
}

/// The CLIP text transformer (Java `ClipText`).
pub struct ClipText<'a> {
    ops: OpsRef<'a>,
    ckpt: Checkpoint,
    pub hidden: usize,
    pub heads: usize,
    pub layer_count: usize,
    pub max_positions: usize,
    /// 0 for `CLIPTextModel`.
    pub projection: usize,
    eps: f32,
    act: Act,
    token_emb: jllm_formats::safetensors::Tensor,
    pos_emb: Vec<f32>,
    layers: Vec<Layer>,
    final_g: Tensor,
    final_b: Tensor,
    text_proj: Option<Tensor>,
}

impl<'a> ClipText<'a> {
    pub fn new(ops: &'a dyn Ops, dir: &Path) -> Result<ClipText<'a>> {
        ClipText::open(OpsRef::Borrowed(ops), dir)
    }

    /// As [`ClipText::new`], owning the device handle so a pipeline can own the network.
    pub fn new_owned(ops: Arc<dyn Ops>, dir: &Path) -> Result<ClipText<'static>> {
        ClipText::open(OpsRef::Owned(ops), dir)
    }

    fn open(ops: OpsRef<'a>, dir: &Path) -> Result<ClipText<'a>> {
        let ckpt = Checkpoint::open(dir, "model")?;
        let ld = Loader::new(ops.as_ops(), &ckpt);
        let hidden = ckpt.get_int("hidden_size", 768) as usize;
        let heads = ckpt.get_int("num_attention_heads", 12) as usize;
        let layer_count = ckpt.get_int("num_hidden_layers", 12) as usize;
        let max_positions = ckpt.get_int("max_position_embeddings", 77) as usize;
        let eps = ckpt.get_double("layer_norm_eps", 1e-5) as f32;
        let a = ckpt.get_string("hidden_act", "quick_gelu");
        let act = if a == "quick_gelu" { Act::QuickGelu } else { Act::Gelu };
        let with_proj = ckpt.has("text_projection.weight");
        let projection = if with_proj { ckpt.get_int("projection_dim", hidden as i32) as usize } else { 0 };
        let p = if ckpt.has("text_model.embeddings.token_embedding.weight") { "text_model." } else { "" };
        let token_emb = ckpt.get(&format!("{p}embeddings.token_embedding.weight"))?.clone();
        let pos_emb = ckpt
            .get(&format!("{p}embeddings.position_embedding.weight"))?
            .to_float_vec()?;
        let mut layers = Vec::with_capacity(layer_count);
        for i in 0..layer_count {
            let q = format!("{p}encoder.layers.{i}.");
            layers.push(Layer {
                ln1g: ld.vec(&format!("{q}layer_norm1.weight"))?,
                ln1b: ld.vec(&format!("{q}layer_norm1.bias"))?,
                wq: ld.lin(&format!("{q}self_attn.q_proj.weight"))?,
                bq: ld.vec(&format!("{q}self_attn.q_proj.bias"))?,
                wk: ld.lin(&format!("{q}self_attn.k_proj.weight"))?,
                bk: ld.vec(&format!("{q}self_attn.k_proj.bias"))?,
                wv: ld.lin(&format!("{q}self_attn.v_proj.weight"))?,
                bv: ld.vec(&format!("{q}self_attn.v_proj.bias"))?,
                wo: ld.lin(&format!("{q}self_attn.out_proj.weight"))?,
                bo: ld.vec(&format!("{q}self_attn.out_proj.bias"))?,
                ln2g: ld.vec(&format!("{q}layer_norm2.weight"))?,
                ln2b: ld.vec(&format!("{q}layer_norm2.bias"))?,
                w1: ld.lin(&format!("{q}mlp.fc1.weight"))?,
                b1: ld.vec(&format!("{q}mlp.fc1.bias"))?,
                w2: ld.lin(&format!("{q}mlp.fc2.weight"))?,
                b2: ld.vec(&format!("{q}mlp.fc2.bias"))?,
            });
        }
        let final_g = ld.vec(&format!("{p}final_layer_norm.weight"))?;
        let final_b = ld.vec(&format!("{p}final_layer_norm.bias"))?;
        let text_proj = if with_proj { Some(ld.lin("text_projection.weight")?) } else { None };
        Ok(ClipText {
            ops,
            ckpt,
            hidden,
            heads,
            layer_count,
            max_positions,
            projection,
            eps,
            act,
            token_emb,
            pos_emb,
            layers,
            final_g,
            final_b,
            text_proj,
        })
    }

    /// `ids [B][L]`; `skip_layers` layers left out at the end; `final_norm` applies the final layer norm to the
    /// returned hidden states; `pooled` also computes the projected end-of-text state.
    pub fn encode(
        &self,
        ids: &[Vec<i32>],
        skip_layers: usize,
        final_norm: bool,
        pooled: bool,
    ) -> Result<Output> {
        if ids.is_empty() {
            return Err(Error::invalid("ClipText.encode: no batch rows"));
        }
        let b = ids.len();
        let len = ids[0].len();
        if ids.iter().any(|r| r.len() != len) {
            return Err(Error::invalid("ClipText.encode: batch rows differ in length"));
        }
        if len > self.max_positions {
            return Err(Error::invalid(format!(
                "ClipText.encode: {len} positions exceed the model's {0}",
                self.max_positions
            )));
        }
        let hidden = self.hidden;
        let mut x = vec![0f32; b * len * hidden];
        let mut row = vec![0f32; hidden];
        let vocab_rows = self.token_emb.numel() / hidden;
        for i in 0..b {
            for j in 0..len {
                let id = ids[i][j];
                if id < 0 || id as usize >= vocab_rows {
                    return Err(Error::invalid(format!("token id {id} is outside the embedding table")));
                }
                self.token_emb.to_float(id as usize * hidden, &mut row)?;
                let o = (i * len + j) * hidden;
                for c in 0..hidden {
                    x[o + c] = row[c] + self.pos_emb[j * hidden + c];
                }
            }
        }
        let mut h = self.ops.upload(x, &[b, len, hidden])?;
        let stop = self.layer_count as isize - skip_layers as isize;
        let mut kept: Option<Tensor> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            if skip_layers > 0 && i as isize == stop {
                kept = Some(h.clone());
            }
            let next = self.layer(layer, &h)?;
            h = next;
        }
        let mut h_opt = Some(h);
        let mut selected = if skip_layers == 0 {
            h_opt.take().unwrap()
        } else {
            kept.ok_or_else(|| Error::invalid("ClipText.encode: skip_layers leaves no layer"))?
        };
        let mut pool: Option<Vec<f32>> = None;
        if pooled {
            let proj_w = self
                .text_proj
                .as_ref()
                .ok_or_else(|| Error::invalid("this text encoder has no text_projection"))?;
            let base = h_opt.as_ref().unwrap_or(&selected);
            let fin = self
                .ops
                .layer_norm(base, Some(&self.final_g), Some(&self.final_b), self.eps)?;
            let fh = self.ops.download(&fin);
            let mut eos = vec![0f32; b * hidden];
            for i in 0..b {
                let mut best = 0usize;
                for j in 1..len {
                    if ids[i][j] > ids[i][best] {
                        best = j; // the end-of-text token has the largest id
                    }
                }
                let src = (i * len + best) * hidden;
                eos[i * hidden..(i + 1) * hidden].copy_from_slice(&fh[src..src + hidden]);
            }
            let e = self.ops.upload(eos, &[b, hidden])?;
            let proj = self.ops.linear(&e, proj_w, None, None, Act::None)?;
            pool = Some(self.ops.download(&proj));
        }
        drop(h_opt);
        if final_norm {
            selected = self
                .ops
                .layer_norm(&selected, Some(&self.final_g), Some(&self.final_b), self.eps)?;
        }
        Ok(Output { hidden: selected, pooled: pool })
    }

    fn layer(&self, l: &Layer, h: &Tensor) -> Result<Tensor> {
        let n1 = self
            .ops
            .layer_norm(h, Some(&l.ln1g), Some(&l.ln1b), self.eps)?;
        let q = self.ops.linear(&n1, &l.wq, Some(&l.bq), None, Act::None)?;
        let k = self.ops.linear(&n1, &l.wk, Some(&l.bk), None, Act::None)?;
        let v = self.ops.linear(&n1, &l.wv, Some(&l.bv), None, Act::None)?;
        let a = self.ops.attention(&q, &k, &v, self.heads, true)?;
        let h2 = self.ops.linear(&a, &l.wo, Some(&l.bo), Some(h), Act::None)?;
        let n2 = self
            .ops
            .layer_norm(&h2, Some(&l.ln2g), Some(&l.ln2b), self.eps)?;
        let f = self.ops.linear(&n2, &l.w1, Some(&l.b1), None, self.act)?;
        let h3 = self.ops.linear(&f, &l.w2, Some(&l.b2), Some(&h2), Act::None)?;
        Ok(h3)
    }

    /// Bytes of the checkpoint this network was read from.
    pub fn weight_bytes(&self) -> u64 {
        self.ckpt.bytes()
    }
}
