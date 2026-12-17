//! Port of `audio/WhisperWeights.java`: the weights of a Whisper checkpoint (`model.safetensors` + `config.json`) in the
//! layouts the CPU backend multiplies with: every `nn.Linear` as a [`Mat`] `[out, in]`, the two convolutions as matrices
//! over `(channel, tap)`, norms and biases as float vectors.
//!
//! Java keeps the tensors memory-mapped and converts a matrix on use when the checkpoint is bigger than
//! `audio.resident-mb`; this port reads every tensor into floats (the `residentLimitBytes` path of Java with everything
//! resident). The numbers are the same; the memory is not. Metal's `gpuEncoder` variant keeps only the `F32` source
//! dtype flag on each [`Mat`] so `WhisperMetal` chooses the same half/float buffers and kernel instantiations; it does
//! not keep raw mapped tensor bytes (`rust/docs/26-whisper-metal.md`).
//!
//! The "model." prefix of the released checkpoints is detected as Java does.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use jllm_base::{Error, Result, json};
use jllm_formats::SafeTensors;

use super::dense::Mat;
use super::whisper_config::WhisperConfig;

/// A self- or cross-attention block: q, v and out have biases, k does not (in the released checkpoints).
#[derive(Clone, Debug)]
pub struct Attn {
    pub q: Mat,
    pub k: Mat,
    pub v: Mat,
    pub out: Mat,
    /// The layer norm in front of the block.
    pub ln_gamma: Vec<f32>,
    pub ln_beta: Vec<f32>,
}

/// One transformer layer. `cross` is `None` in the encoder.
#[derive(Clone, Debug)]
pub struct Layer {
    pub self_attn: Attn,
    pub cross: Option<Attn>,
    pub ffn_ln_gamma: Vec<f32>,
    pub ffn_ln_beta: Vec<f32>,
    pub fc1: Mat,
    pub fc2: Mat,
}

/// The loaded checkpoint (`WhisperWeights`, with the Java field names in snake case).
#[derive(Debug)]
pub struct WhisperWeights {
    pub cfg: WhisperConfig,
    pub dir: PathBuf,
    pub conv1: Mat,
    pub conv2: Mat,
    /// `[>= source_pos * d_model]` encoder positions.
    pub enc_pos: Vec<f32>,
    pub enc: Vec<Layer>,
    pub enc_ln_gamma: Vec<f32>,
    pub enc_ln_beta: Vec<f32>,
    /// `[vocab, d_model]`: the token embedding, which is also the output projection (tied weights).
    pub embed: Mat,
    /// `[>= target_pos * d_model]` decoder positions.
    pub dec_pos: Vec<f32>,
    pub dec: Vec<Layer>,
    pub dec_ln_gamma: Vec<f32>,
    pub dec_ln_beta: Vec<f32>,
}

/// `WhisperWeights.isWhisper`: `config.json` exists and its `model_type` is `whisper`.
pub fn is_whisper(dir: &Path) -> bool {
    let c = dir.join("config.json");
    if !c.is_file() {
        return false;
    }
    match fs::read_to_string(&c).ok().and_then(|t| json::parse(&t).ok()) {
        Some(v) => matches!(v.get("model_type"), Some(json::Value::Str(s)) if s == "whisper"),
        None => false,
    }
}

/// Reads the tensors through the checkpoint, with the "model." prefix if the file has it.
struct Names<'a> {
    st: &'a SafeTensors,
    prefix: &'static str,
}

impl Names<'_> {
    fn tensor(&self, name: &str) -> Result<&jllm_formats::safetensors::Tensor> {
        self.st
            .tensors()
            .get(&format!("{}{name}", self.prefix))
            .ok_or_else(|| Error::invalid(format!("checkpoint has no tensor {}{name}", self.prefix)))
    }

    fn has(&self, name: &str) -> bool {
        self.st.has(&format!("{}{name}", self.prefix))
    }

    fn vec(&self, name: &str) -> Result<Vec<f32>> {
        self.tensor(name)?.to_float_vec().map_err(Error::other)
    }

    /// A vector of exactly `n` values (layer norm weights): a checkpoint with another length is an error, not an
    /// out-of-range index later.
    fn vec_n(&self, name: &str, n: usize) -> Result<Vec<f32>> {
        let v = self.vec(name)?;
        if v.len() != n {
            return Err(Error::invalid(format!(
                "{}{name} has {} values, expected {n}",
                self.prefix,
                v.len()
            )));
        }
        Ok(v)
    }

    /// `Mat.of(tensor(name), rows, cols, bias)`: `name` is the full tensor name (the convolutions have no `.weight`
    /// suffix added).
    fn mat_named(&self, name: &str, rows: usize, cols: usize, bias: Option<Vec<f32>>) -> Result<Mat> {
        let t = self.tensor(name)?;
        if t.numel() != rows * cols {
            return Err(Error::invalid(format!(
                "{} has {} values, expected {rows}x{cols}",
                t.name,
                t.numel()
            )));
        }
        let source_f32 = t.dtype == jllm_formats::safetensors::DType::F32;
        Mat::with_source_f32(self.vec(name)?, rows, cols, bias, source_f32)
    }

    /// `mat(base, rows, cols, bias)`: `base.weight` and, if `bias`, `base.bias`.
    fn mat(&self, base: &str, rows: usize, cols: usize, bias: bool) -> Result<Mat> {
        let b = if bias {
            Some(self.vec(&format!("{base}.bias"))?)
        } else {
            None
        };
        self.mat_named(&format!("{base}.weight"), rows, cols, b)
    }

    fn attn(&self, base: &str, d: usize) -> Result<Attn> {
        let k_bias = self.has(&format!("{base}.k_proj.bias"));
        Ok(Attn {
            q: self.mat(&format!("{base}.q_proj"), d, d, true)?,
            k: self.mat(&format!("{base}.k_proj"), d, d, k_bias)?,
            v: self.mat(&format!("{base}.v_proj"), d, d, true)?,
            out: self.mat(&format!("{base}.out_proj"), d, d, true)?,
            ln_gamma: Vec::new(),
            ln_beta: Vec::new(),
        })
    }
}

impl WhisperWeights {
    /// `WhisperWeights.load(dir)`: `config.json` and a single `model.safetensors` (a sharded checkpoint is refused, as
    /// in Java).
    pub fn load(dir: &Path) -> Result<WhisperWeights> {
        let text = fs::read_to_string(dir.join("config.json"))?;
        let cfg = WhisperConfig::parse(&json::parse(&text)?)?;
        let file = dir.join("model.safetensors");
        if !file.is_file() {
            return Err(Error::Io(std::io::Error::other(format!(
                "no model.safetensors in {} (a sharded Whisper checkpoint is not supported)",
                dir.display()
            ))));
        }
        let st = SafeTensors::open(&file)?;
        let prefix = if st.has("model.encoder.conv1.weight") {
            "model."
        } else {
            ""
        };
        let n = Names { st: &st, prefix };
        let d = cfg.d_model;
        let t2 = cfg.source_pos;

        let conv1 = n.mat_named(
            "encoder.conv1.weight",
            d,
            cfg.n_mels * 3,
            Some(n.vec("encoder.conv1.bias")?),
        )?;
        let conv2 = n.mat_named("encoder.conv2.weight", d, d * 3, Some(n.vec("encoder.conv2.bias")?))?;
        let enc_pos = if n.has("encoder.embed_positions.weight") {
            n.vec("encoder.embed_positions.weight")?
        } else {
            sinusoids(t2, d)
        };
        if enc_pos.len() < t2 * d {
            return Err(Error::invalid(format!(
                "encoder positions have {} values, need {}",
                enc_pos.len(),
                t2 * d
            )));
        }
        let mut enc = Vec::with_capacity(cfg.enc_layers);
        for i in 0..cfg.enc_layers {
            let b = format!("encoder.layers.{i}");
            enc.push(layer(&n, &b, d, cfg.enc_ffn, false)?);
        }
        let enc_ln_gamma = n.vec_n("encoder.layer_norm.weight", d)?;
        let enc_ln_beta = n.vec_n("encoder.layer_norm.bias", d)?;

        let embed = n.mat_named("decoder.embed_tokens.weight", cfg.vocab, d, None)?;
        let dec_pos = n.vec("decoder.embed_positions.weight")?;
        if dec_pos.len() < cfg.target_pos * d {
            return Err(Error::invalid(format!(
                "decoder positions have {} values, need {}",
                dec_pos.len(),
                cfg.target_pos * d
            )));
        }
        let mut dec = Vec::with_capacity(cfg.dec_layers);
        for i in 0..cfg.dec_layers {
            let b = format!("decoder.layers.{i}");
            dec.push(layer(&n, &b, d, cfg.dec_ffn, true)?);
        }
        let dec_ln_gamma = n.vec_n("decoder.layer_norm.weight", d)?;
        let dec_ln_beta = n.vec_n("decoder.layer_norm.bias", d)?;

        if st.has("proj_out.weight")
            && !same_tensor(&st, "proj_out.weight", &format!("{prefix}decoder.embed_tokens.weight"))
        {
            return Err(Error::invalid(
                "a Whisper checkpoint with an untied proj_out.weight is not supported",
            ));
        }
        Ok(WhisperWeights {
            cfg,
            dir: dir.to_path_buf(),
            conv1,
            conv2,
            enc_pos,
            enc,
            enc_ln_gamma,
            enc_ln_beta,
            embed,
            dec_pos,
            dec,
            dec_ln_gamma,
            dec_ln_beta,
        })
    }
}

/// One encoder or decoder layer under `base` (`encoder.layers.i` / `decoder.layers.i`).
fn layer(n: &Names<'_>, base: &str, d: usize, ffn: usize, decoder: bool) -> Result<Layer> {
    let mut self_attn = n.attn(&format!("{base}.self_attn"), d)?;
    self_attn.ln_gamma = n.vec_n(&format!("{base}.self_attn_layer_norm.weight"), d)?;
    self_attn.ln_beta = n.vec_n(&format!("{base}.self_attn_layer_norm.bias"), d)?;
    let cross = if decoder {
        let mut c = n.attn(&format!("{base}.encoder_attn"), d)?;
        c.ln_gamma = n.vec_n(&format!("{base}.encoder_attn_layer_norm.weight"), d)?;
        c.ln_beta = n.vec_n(&format!("{base}.encoder_attn_layer_norm.bias"), d)?;
        Some(c)
    } else {
        None
    };
    Ok(Layer {
        self_attn,
        cross,
        ffn_ln_gamma: n.vec_n(&format!("{base}.final_layer_norm.weight"), d)?,
        ffn_ln_beta: n.vec_n(&format!("{base}.final_layer_norm.bias"), d)?,
        fc1: n.mat(&format!("{base}.fc1"), ffn, d, true)?,
        fc2: n.mat(&format!("{base}.fc2"), d, ffn, true)?,
    })
}

/// `WhisperWeights.sameTensor`: both names are one tensor (same bytes in the file).
fn same_tensor(st: &SafeTensors, a: &str, b: &str) -> bool {
    match (st.tensors().get(a), st.tensors().get(b)) {
        (Some(x), Some(y)) => std::ptr::eq(x.data.as_slice().as_ptr(), y.data.as_slice().as_ptr()),
        _ => false,
    }
}

/// Whisper's sinusoidal positions: `sin(pos * exp(-ln(10000) i / (d/2 - 1)))` then the cosines, as `WhisperWeights`.
pub fn sinusoids(length: usize, channels: usize) -> Vec<f32> {
    let mut out = vec![0f32; length * channels];
    let half = channels / 2;
    let inc = (10000f64).ln() / (half as f64 - 1.0);
    for p in 0..length {
        for i in 0..half {
            let a = p as f64 * (-inc * i as f64).exp();
            out[p * channels + i] = a.sin() as f32;
            out[p * channels + half + i] = a.cos() as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinusoids_are_sines_then_cosines_with_the_paper_frequencies() {
        let (len, ch) = (4usize, 8usize);
        let s = sinusoids(len, ch);
        // position 0: sines 0, cosines 1
        assert_eq!(&s[..4], &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(&s[4..8], &[1.0, 1.0, 1.0, 1.0]);
        // position 1, channel 0: frequency 1 (exp(0)): sin 1, cos 1 in the first pair
        let row1 = &s[ch..2 * ch];
        assert!((row1[0] - 1f32.sin()).abs() < 1e-6 && (row1[4] - 1f32.cos()).abs() < 1e-6);
        // the last frequency is 10000^(-1) for half = 4: angle pos / 10000^(3/3) = pos / 10000... check channel 3 at pos 2
        let a = 2.0 * (10000f64).powf(-1.0);
        assert!((s[2 * ch + 3] as f64 - a.sin()).abs() < 1e-6);
    }
}
