//! Port of `gguf/GgufQwenNext.java`: the tensors of the Gated DeltaNet hybrids (`qwen35`: Qwen3.5, `qwen3next`:
//! Qwen3-Next) in the layout the engine's `Qwen3NextLayer` wants, from llama.cpp's (convert_hf_to_gguf.py,
//! `Qwen3NextModel` / `Qwen3_5TextModel`). What the converter did, and what is undone or kept here:
//!
//! * **full-attention layers**: `attn_q` is the checkpoint's `q_proj`, per head `head_dim` query rows then `head_dim`
//!   output-gate rows. The engine keeps them as two matrices (`q_proj`, `q_gate`), so the rows are gathered (a copy of the
//!   compressed rows). `attn_k`, `attn_v`, `attn_output` are read in place.
//! * **Gated DeltaNet layers**: `attn_qkv` = [q | k | v] and `attn_gate` = z are read in place as they are (the converter
//!   already flattened the checkpoint's per-key-head groups of Qwen3-Next into q, k, v, z blocks). `ssm_conv1d`
//!   `[convDim, kernel]`, `ssm_a` (= `-exp(A_log)`), `ssm_dt.bias` and `ssm_norm` are floats; `ssm_out` is read in place.
//! * **beta and alpha** (`b`, `a`): `ssm_beta` / `ssm_alpha` (Qwen3.5, F32) or the fused `ssm_ba` (Qwen3-Next, rows
//!   [b a] per key head, regrouped here to [b (all heads) | a]) become one tiny Q8_0 matrix `[2 * valueHeads, dim]`.
//! * **value-head order**: for Qwen3.5 the converter reorders the value heads from grouped-by-key-head to tiled (v head p
//!   reads key head `p % keyHeads`) in all of `attn_qkv`'s v rows, `attn_gate`, `ssm_alpha`/`beta`, `ssm_conv1d`'s v
//!   channels, `ssm_a`, `ssm_dt` and the *columns* of `ssm_out`. Nothing is permuted back (the columns of a Q5_K matrix
//!   cannot be moved without requantizing): the architecture is flagged tiled (`jllm_gguf_tiled_value_heads`) and the
//!   kernels pick the key head that way.
//! * The norm gains already contain the `1 +` the checkpoint's zero-centred norms need (the engine's cache folds it in
//!   too), and `ssm_norm` does not.
//!
//! The multi-token-prediction block (`blk.<layers>.nextn.*`) is read through [`super::weights::GgufWeights`]' plain table.
#![forbid(unsafe_code)]

use super::weights::{GgufWeights, split_layer};
use jllm_base::{Error, Result};
use jllm_formats::gguf::Tensor;
use jllm_formats::qtensor::{PAGE, align};
use jllm_formats::{AlignedBuf, GgufFile, QTensor};

pub struct QwenNext {
    /// qwen35 and qwen35moe: tiled value heads, separate beta / alpha.
    qwen35: bool,
    value_heads: usize,
    key_heads: usize,
    head_dim: usize,
    heads: usize,
}

impl QwenNext {
    pub fn new(g: &GgufFile, arch: &str) -> QwenNext {
        let n = |k: &str| g.num(&format!("{arch}.{k}"), 0) as usize;
        QwenNext {
            qwen35: arch.starts_with("qwen35"),
            value_heads: n("ssm.time_step_rank"),
            key_heads: n("ssm.group_count"),
            head_dim: n("attention.key_length"),
            heads: n("attention.head_count"),
        }
    }

    /// The canonical names this class maps (everything else goes through `GgufWeights`' plain table).
    pub fn owns(&self, name: &str) -> bool {
        matches!(
            split_layer(name, "model.layers.").map(|(_, s)| s),
            Some(
                "self_attn.q_proj.weight"
                    | "self_attn.q_gate"
                    | "linear_attn.in_proj"
                    | "linear_attn.in_proj_z"
                    | "linear_attn.in_proj_ba"
                    | "linear_attn.conv1d.weight"
                    | "linear_attn.A"
                    | "linear_attn.dt_bias"
                    | "linear_attn.norm.weight"
                    | "linear_attn.out_proj.weight"
            )
        )
    }

    fn files(&self, name: &str) -> Vec<String> {
        let (n, s) = split_layer(name, "model.layers.").expect("owned names match");
        let b = format!("blk.{n}.");
        let one = |t: &str| vec![format!("{b}{t}")];
        match s {
            "self_attn.q_proj.weight" | "self_attn.q_gate" => one("attn_q.weight"),
            "linear_attn.in_proj" => one("attn_qkv.weight"),
            "linear_attn.in_proj_z" => one("attn_gate.weight"),
            "linear_attn.in_proj_ba" => {
                if self.qwen35 {
                    vec![format!("{b}ssm_beta.weight"), format!("{b}ssm_alpha.weight")]
                } else {
                    one("ssm_ba.weight")
                }
            }
            "linear_attn.conv1d.weight" => one("ssm_conv1d.weight"),
            "linear_attn.A" => one("ssm_a"),
            "linear_attn.dt_bias" => one("ssm_dt.bias"),
            "linear_attn.norm.weight" => one("ssm_norm.weight"),
            "linear_attn.out_proj.weight" => one("ssm_out.weight"),
            _ => unreachable!("{name}"),
        }
    }

    pub fn has(&self, g: &GgufFile, name: &str) -> bool {
        self.files(name).iter().all(|f| g.has_tensor(f))
    }

    fn require(&self, g: &GgufFile, name: &str) -> Result<Vec<String>> {
        if !self.has(g, name) {
            return Err(Error::invalid(format!("tensor not in the GGUF file: {name} ({})", self.files(name).join(" + "))));
        }
        Ok(self.files(name))
    }

    pub fn tensor(&self, w: &GgufWeights, name: &str) -> Result<QTensor> {
        let f = self.require(w.file(), name)?;
        let t = w.file().tensor(&f[0])?;
        if name.ends_with("self_attn.q_proj.weight") || name.ends_with("self_attn.q_gate") {
            let gate = name.ends_with("q_gate");
            let rows = t.rows() as usize;
            if self.heads == 0 || rows != 2 * self.heads * self.head_dim {
                return Err(Error::invalid(format!("{t} is not [dim, 2 x heads x headDim] ({} heads of {})", self.heads, self.head_dim)));
            }
            let hd = self.head_dim;
            let src: Vec<usize> = (0..self.heads).flat_map(|h| (0..hd).map(move |i| h * 2 * hd + if gate { hd } else { 0 } + i)).collect();
            return self.gather_rows(w, t, &src);
        }
        if name.ends_with("in_proj_ba") {
            return self.ba(w, &f);
        }
        w.matrix(t)
    }

    /// `[b (all value heads) | a]` as a Q8_0 matrix, from llama.cpp's separate or fused (per key head) rows.
    fn ba(&self, w: &GgufWeights, f: &[String]) -> Result<QTensor> {
        let nv = self.value_heads;
        let g = w.file();
        if self.qwen35 {
            let (b, a) = (g.tensor(&f[0])?, g.tensor(&f[1])?);
            if b.rows() as usize != nv || a.rows() as usize != nv {
                return Err(Error::invalid(format!("{b} / {a}: expected {nv} rows each")));
            }
            return w.requantize(2 * nv, b.cols() as usize, &[b, a]);
        }
        let t = g.tensor(&f[0])?;
        if self.key_heads == 0 || t.rows() as usize != 2 * nv || !nv.is_multiple_of(self.key_heads) {
            return Err(Error::invalid(format!("{t}: expected {} rows for {nv} value heads", 2 * nv)));
        }
        let r = nv / self.key_heads;
        let mut src = vec![0usize; 2 * nv];
        for part in 0..2 {
            for kg in 0..self.key_heads {
                for j in 0..r {
                    src[part * nv + kg * r + j] = kg * 2 * r + part * r + j;
                }
            }
        }
        w.requantize_rows(t, &src)
    }

    pub fn floats(&self, w: &GgufWeights, name: &str) -> Result<Vec<f32>> {
        let f = self.require(w.file(), name)?;
        w.floats_of(w.file().tensor(&f[0])?)
    }

    /// The rows `src[i]` of `t` as a matrix of the same format when the format is viewed in place, else Q8_0.
    fn gather_rows(&self, w: &GgufWeights, t: &Tensor, src: &[usize]) -> Result<QTensor> {
        let Some(q) = w.native_type_of(t.ggml_type) else { return w.requantize_rows(t, src) };
        let rb = t.row_bytes() as usize;
        let size = rb * src.len();
        // page aligned and padded to whole pages: the Metal backend wraps the memory without copying it
        let mut buf = AlignedBuf::zeroed(align(size, PAGE), PAGE);
        let data = w.file().data(t);
        for (i, &s) in src.iter().enumerate() {
            buf.as_mut_slice()[i * rb..(i + 1) * rb].copy_from_slice(&data[s * rb..(s + 1) * rb]);
        }
        w.count_converted(t.ggml_type, size as u64);
        QTensor::mapped(q, src.len(), t.cols() as usize, buf.into_bytes().slice(0, size))
    }
}
