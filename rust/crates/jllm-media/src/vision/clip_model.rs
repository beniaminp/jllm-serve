//! Port of `vision/ClipModel.java` and `vision/Mat.java`: a multimodal projector file (`mmproj-*.gguf`, llama.cpp's
//! `clip` format): the `clip.*` hyper-parameters and the tensors of the vision transformer and its small projection
//! network.
//!
//! [`Mat`] is a tensor seen as a row-major matrix `[rows][cols]` (`cols` = ggml's `ne[0]`): the bytes stay in the
//! GGUF mapping ([`jllm_formats::Bytes`]) and rows are dequantized on demand with
//! [`jllm_formats::codec::dequantize_row`]. A projector type this build does not know is refused with the Java
//! message; there is no fallback output.
#![forbid(unsafe_code)]

pub use super::preprocess::Projector;
use super::preprocess::VisionParams;
use jllm_base::{Error, Result};
use jllm_formats::codec::{self, dequantize_row};
use jllm_formats::gguf::Tensor;
use jllm_formats::{Bytes, GgmlType, GgufFile};
use std::fmt;
use std::path::{Path, PathBuf};

fn io_err(msg: impl Into<String>) -> Error {
    Error::Io(std::io::Error::other(msg.into()))
}

/// A tensor of a projector file seen as a row-major matrix `[rows][cols]`, dequantized row by row on demand.
#[derive(Clone)]
pub struct Mat {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    ggml_type: GgmlType,
    data: Bytes,
    row_bytes: usize,
}

impl fmt::Display for Mat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {} [{} x {}]", self.name, self.ggml_type, self.rows, self.cols)
    }
}

impl fmt::Debug for Mat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl Mat {
    /// The tensor viewed as `rows` rows of `cols`.
    pub fn new(file: &GgufFile, t: &Tensor, rows: usize, cols: usize) -> Result<Mat> {
        if !codec::can_dequantize(t.ggml_type) {
            return Err(Error::invalid(format!(
                "{t}: ggml type {} is not supported in a vision projector",
                t.ggml_type
            )));
        }
        if rows as u64 * cols as u64 != t.elements() || !(cols as u64).is_multiple_of(t.ggml_type.block_size()) {
            return Err(Error::invalid(format!("{t} cannot be viewed as {rows} x {cols}")));
        }
        Ok(Mat {
            name: t.name.clone(),
            rows,
            cols,
            ggml_type: t.ggml_type,
            data: file.data(t),
            row_bytes: t.ggml_type.row_bytes(cols as u64) as usize,
        })
    }

    /// Rows `[r0, r0 + n)` as floats into `dst`, row stride `stride` (>= cols); the padding is zeroed.
    pub fn rows(&self, r0: usize, n: usize, dst: &mut [f32], stride: usize) -> Result<()> {
        if stride < self.cols || dst.len() < n * stride {
            return Err(Error::invalid(format!(
                "{}: destination of {} floats for {n} rows of stride {stride} (cols {})",
                self.name,
                dst.len(),
                self.cols
            )));
        }
        if (r0 + n) * self.row_bytes > self.data.len() {
            return Err(Error::invalid(format!("{}: rows {r0}..{} leave the tensor", self.name, r0 + n)));
        }
        for i in 0..n {
            let off = (r0 + i) * self.row_bytes;
            let row = &self.data[off..off + self.row_bytes];
            dequantize_row(self.ggml_type, row, self.cols, &mut dst[i * stride..i * stride + self.cols])?;
            if stride > self.cols {
                dst[i * stride + self.cols..(i + 1) * stride].fill(0.0);
            }
        }
        Ok(())
    }

    /// The whole matrix as floats (`rows * cols`).
    pub fn to_floats(&self) -> Result<Vec<f32>> {
        let mut out = vec![0f32; self.rows * self.cols];
        self.rows(0, self.rows, &mut out, self.cols)?;
        Ok(out)
    }

    pub fn ggml_type(&self) -> GgmlType {
        self.ggml_type
    }

    /// The mapped bytes of the whole matrix.
    pub fn data(&self) -> &Bytes {
        &self.data
    }
}

/// The feed-forward activation of the encoder (`clip.use_gelu` / `clip.use_silu`, else quick-gelu).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Gelu,
    Silu,
    GeluQuick,
}

/// One transformer block's tensors; absent ones are `None`.
#[derive(Clone, Default)]
pub struct Layer {
    pub q: Option<Mat>,
    pub k: Option<Mat>,
    pub v: Option<Mat>,
    pub qkv: Option<Mat>,
    pub o: Option<Mat>,
    pub up: Option<Mat>,
    pub gate: Option<Mat>,
    pub down: Option<Mat>,
    pub q_b: Option<Vec<f32>>,
    pub k_b: Option<Vec<f32>>,
    pub v_b: Option<Vec<f32>>,
    pub qkv_b: Option<Vec<f32>>,
    pub o_b: Option<Vec<f32>>,
    pub up_b: Option<Vec<f32>>,
    pub gate_b: Option<Vec<f32>>,
    pub down_b: Option<Vec<f32>>,
    pub ln1_w: Option<Vec<f32>>,
    pub ln1_b: Option<Vec<f32>>,
    pub ln2_w: Option<Vec<f32>>,
    pub ln2_b: Option<Vec<f32>>,
    /// Qwen3-VL deepstack merger after this block: norm, fc1, fc2 over 2 x 2 merged tokens.
    pub ds_fc1: Option<Mat>,
    pub ds_fc2: Option<Mat>,
    pub ds_norm_w: Option<Vec<f32>>,
    pub ds_norm_b: Option<Vec<f32>>,
    pub ds_fc1_b: Option<Vec<f32>>,
    pub ds_fc2_b: Option<Vec<f32>>,
}

impl Layer {
    pub fn has_deepstack(&self) -> bool {
        self.ds_fc1.is_some()
    }
}

/// A multimodal projector file (`general.architecture = clip`).
pub struct ClipModel {
    file: GgufFile,
    pub path: PathBuf,
    pub projector: Projector,
    pub image_size: i32,
    pub patch_size: i32,
    pub n_embd: i32,
    pub n_ff: i32,
    pub n_layer: i32,
    pub n_head: i32,
    pub projection_dim: i32,
    pub eps: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub act: Act,
    pub n_merge: i32,
    pub n_wa_pattern: i32,
    pub window_size: i32,
    pub image_longest_edge: i32,
    pub min_pixels: i32,
    pub max_pixels: i32,
    pub feature_layers: Vec<i32>,
    pub layers: Vec<Layer>,
}

impl ClipModel {
    /// The file name shown in messages (Java's `path.getFileName()`).
    fn file_name(&self) -> String {
        self.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
    }

    pub fn open(path: &Path) -> Result<ClipModel> {
        let file = GgufFile::open(path)?;
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        if file.str("general.architecture", "") != "clip" {
            return Err(io_err(format!(
                "{name} is not a multimodal projector (general.architecture is '{}', expected 'clip')",
                file.str("general.architecture", "?")
            )));
        }
        if !file.bool("clip.has_vision_encoder", false) {
            return Err(io_err(format!("{name} has no vision encoder (an audio projector?)")));
        }
        let pt = file.str("clip.projector_type", file.str("clip.vision.projector_type", ""));
        let projector = Projector::of(pt).ok_or_else(|| {
            io_err(format!(
                "{name}: projector type '{pt}' is not supported (supported: [idefics3, gemma3, qwen2vl_merger, qwen2.5vl_merger, qwen3vl_merger])"
            ))
        })?;
        let req = |key: &str| -> Result<i32> {
            if !file.has(key) {
                return Err(io_err(format!("{name}: the key {key} is missing")));
            }
            Ok(file.num(key, 0) as i32)
        };
        let n_embd = req("clip.vision.embedding_length")?;
        let n_ff = file.num("clip.vision.feed_forward_length", 0) as i32;
        let n_layer = req("clip.vision.block_count")?;
        let n_head = req("clip.vision.attention.head_count")?;
        let projection_dim = req("clip.vision.projection_dim")?;
        let image_size = req("clip.vision.image_size")?;
        let patch_size = req("clip.vision.patch_size")?;
        let eps = file.dbl("clip.vision.attention.layer_norm_epsilon", 1e-6) as f32;
        let mean_src = file.doubles("clip.vision.image_mean");
        let std_src = file.doubles("clip.vision.image_std");
        let (Some(m), Some(sd)) = (mean_src, std_src) else {
            return Err(io_err(format!("{name}: clip.vision.image_mean / image_std are missing")));
        };
        if m.len() < 3 || sd.len() < 3 {
            return Err(io_err(format!("{name}: clip.vision.image_mean / image_std are missing")));
        }
        let mean = [m[0] as f32, m[1] as f32, m[2] as f32];
        let std = [sd[0] as f32, sd[1] as f32, sd[2] as f32];
        let gelu = file.bool("clip.use_gelu", false);
        let silu = file.bool("clip.use_silu", false);
        let act = if gelu {
            Act::Gelu
        } else if silu {
            Act::Silu
        } else {
            Act::GeluQuick
        };
        let mut merge = match projector {
            Projector::Gemma3 => 4,
            Projector::Qwen2vl | Projector::Qwen25vl | Projector::Qwen3vl => 2,
            Projector::Idefics3 => 1,
        };
        merge = file.num("clip.vision.projector.scale_factor", i64::from(merge)) as i32;
        if matches!(projector, Projector::Qwen2vl | Projector::Qwen25vl | Projector::Qwen3vl) {
            merge = file.num("clip.vision.spatial_merge_size", i64::from(merge)) as i32;
        }
        let n_wa_pattern = file.num("clip.vision.n_wa_pattern", 0) as i32;
        let window_size = file.num("clip.vision.window_size", 0) as i32;
        let image_longest_edge = file.num("clip.vision.preproc_image_size", 0) as i32;
        let min_pixels = file.num("clip.vision.image_min_pixels", -1) as i32;
        let max_pixels = file.num("clip.vision.image_max_pixels", -1) as i32;
        let feature_layers: Vec<i32> = file.longs("clip.vision.feature_layer").map(|a| a.iter().map(|&x| x as i32).collect()).unwrap_or_default();
        let layers: Vec<Layer> = (0..n_layer).map(|il| ClipModel::layer(&file, &name, il, n_embd)).collect::<Result<_>>()?;
        Ok(ClipModel {
            file,
            path: path.to_path_buf(),
            projector,
            image_size,
            patch_size,
            n_embd,
            n_ff,
            n_layer,
            n_head,
            projection_dim,
            eps,
            mean,
            std,
            act,
            n_merge: merge,
            n_wa_pattern,
            window_size,
            image_longest_edge,
            min_pixels,
            max_pixels,
            feature_layers,
            layers,
        })
    }

    fn layer(file: &GgufFile, name: &str, il: i32, n_embd: i32) -> Result<Layer> {
        let b = format!("v.blk.{il}.");
        let mat_opt = |n: String| -> Result<Option<Mat>> {
            match file.tensors().get(&n) {
                Some(t) => Ok(Some(Mat::new(file, t, t.rows() as usize, t.cols() as usize)?)),
                None => Ok(None),
            }
        };
        let vec_opt = |n: String| -> Result<Option<Vec<f32>>> {
            match mat_opt(n)? {
                Some(m) => Ok(Some(m.to_floats()?)),
                None => Ok(None),
            }
        };
        let mat_req = |n: String| -> Result<Mat> {
            match mat_opt(n.clone())? {
                Some(m) => Ok(m),
                None => Err(Error::invalid(format!("{name}: tensor {n} is missing"))),
            }
        };
        let mut l = Layer {
            q: mat_opt(format!("{b}attn_q.weight"))?,
            k: mat_opt(format!("{b}attn_k.weight"))?,
            v: mat_opt(format!("{b}attn_v.weight"))?,
            qkv: mat_opt(format!("{b}attn_qkv.weight"))?,
            o: Some(mat_req(format!("{b}attn_out.weight"))?),
            up: mat_opt(format!("{b}ffn_up.weight"))?,
            gate: mat_opt(format!("{b}ffn_gate.weight"))?,
            down: mat_opt(format!("{b}ffn_down.weight"))?,
            q_b: vec_opt(format!("{b}attn_q.bias"))?,
            k_b: vec_opt(format!("{b}attn_k.bias"))?,
            v_b: vec_opt(format!("{b}attn_v.bias"))?,
            qkv_b: vec_opt(format!("{b}attn_qkv.bias"))?,
            o_b: vec_opt(format!("{b}attn_out.bias"))?,
            up_b: vec_opt(format!("{b}ffn_up.bias"))?,
            gate_b: vec_opt(format!("{b}ffn_gate.bias"))?,
            down_b: vec_opt(format!("{b}ffn_down.bias"))?,
            ln1_w: vec_opt(format!("{b}ln1.weight"))?,
            ln1_b: vec_opt(format!("{b}ln1.bias"))?,
            ln2_w: vec_opt(format!("{b}ln2.weight"))?,
            ln2_b: vec_opt(format!("{b}ln2.bias"))?,
            ds_fc1: None,
            ds_fc2: None,
            ds_norm_w: None,
            ds_norm_b: None,
            ds_fc1_b: None,
            ds_fc2_b: None,
        };
        let ds = format!("v.deepstack.{il}.");
        l.ds_fc1 = mat_opt(format!("{ds}fc1.weight"))?;
        l.ds_fc2 = mat_opt(format!("{ds}fc2.weight"))?;
        l.ds_norm_w = vec_opt(format!("{ds}norm.weight"))?;
        l.ds_norm_b = vec_opt(format!("{ds}norm.bias"))?;
        l.ds_fc1_b = vec_opt(format!("{ds}fc1.bias"))?;
        l.ds_fc2_b = vec_opt(format!("{ds}fc2.bias"))?;
        // some projectors were exported with the feed-forward names swapped (ggml's mul_mat takes the weight's ne[0]
        // as its input width: an "up" matrix whose ne[0] is not the embedding width is really the down projection)
        if l.up.is_some()
            && l.down.as_ref().is_some_and(|d| d.cols as i32 == n_embd)
        {
            std::mem::swap(&mut l.up, &mut l.down);
            std::mem::swap(&mut l.up_b, &mut l.down_b);
        }
        Ok(l)
    }

    /// What `Preprocess` reads from the file.
    pub fn vision_params(&self) -> VisionParams {
        VisionParams {
            projector: self.projector,
            image_size: self.image_size,
            patch_size: self.patch_size,
            n_merge: self.n_merge,
            image_longest_edge: self.image_longest_edge,
            mean: self.mean,
            std: self.std,
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.file.has_tensor(name)
    }

    pub fn mat(&self, name: &str) -> Result<Mat> {
        let Some(t) = self.file.tensors().get(name) else {
            return Err(Error::invalid(format!("{}: tensor {name} is missing", self.file_name())));
        };
        Mat::new(&self.file, t, t.rows() as usize, t.cols() as usize)
    }

    /// A convolution kernel (ggml dims `kx, ky, c, out`) as the matrix `[out][c * ky * kx]`.
    pub fn conv_mat(&self, name: &str) -> Result<Mat> {
        let Some(t) = self.file.tensors().get(name) else {
            return Err(Error::invalid(format!("{}: tensor {name} is missing", self.file_name())));
        };
        let out_u64 = *t.dims.last().unwrap_or(&0);
        let out = i32::try_from(out_u64).map_err(|_| Error::invalid(format!("{t}: output dimension does not fit an int")))? as usize;
        if out == 0 {
            return Err(Error::invalid(format!("{t}: zero output dimension")));
        }
        Mat::new(&self.file, t, out, (t.elements() / out as u64) as usize)
    }

    pub fn mat_opt(&self, name: &str) -> Result<Option<Mat>> {
        match self.file.tensors().get(name) {
            Some(t) => Ok(Some(Mat::new(&self.file, t, t.rows() as usize, t.cols() as usize)?)),
            None => Ok(None),
        }
    }

    pub fn vec(&self, name: &str) -> Result<Vec<f32>> {
        self.vec_opt(name)?.ok_or_else(|| Error::invalid(format!("{}: tensor {name} is missing", self.file_name())))
    }

    pub fn vec_opt(&self, name: &str) -> Result<Option<Vec<f32>>> {
        match self.mat_opt(name)? {
            Some(m) => Ok(Some(m.to_floats()?)),
            None => Ok(None),
        }
    }

    pub fn file(&self) -> &GgufFile {
        &self.file
    }

    /// Size of the tensors in bytes, for the log.
    pub fn byte_size(&self) -> u64 {
        self.file.byte_size()
    }

    /// `ClipModel.close`: the mapping is released when the model is dropped.
    pub fn close(&self) {}
}
