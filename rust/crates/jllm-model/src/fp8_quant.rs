//! Port of `model/Fp8Quant.java`: checkpoints block-quantized to FP8 (DeepSeek-V3 / R1 as published, and other
//! `"quant_method": "fp8"` releases). Every quantized linear layer `X` is stored as `X.weight` (`F8_E4M3`, `[out, in]`)
//! and `X.weight_scale_inv` (f32, `[ceil(out / bh), ceil(in / bw)]`), and
//!
//! ```text
//! w[r][c] = fp8(X.weight[r][c]) * X.weight_scale_inv[r / bh][c / bw]
//! ```
//!
//! with the block `[bh, bw]` from `quantization_config.weight_block_size` (`[128, 128]` by default; despite its name the
//! scale is multiplied, as in DeepSeek's `weight_dequant`). The converter reads such a matrix through
//! [`Fp8Quant::dequantized`] like any float tensor and stores it in the engine's own format, exactly as
//! [`crate::mlx_quant::MlxQuant`] does for MLX checkpoints.
#![forbid(unsafe_code)]

use jllm_base::json::{self, Value};
use jllm_base::{Error, Result};
use jllm_formats::safetensors::{DType, Tensor, TensorReader};
use std::path::Path;
use std::sync::Arc;

/// The default block, DeepSeek-V3's.
pub const DEFAULT_BLOCK: usize = 128;

fn io_err(msg: String) -> Error {
    Error::Io(std::io::Error::other(msg))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8Quant {
    /// Rows of a scale block (`weight_block_size[0]`).
    pub block_rows: usize,
    /// Columns of a scale block (`weight_block_size[1]`).
    pub block_cols: usize,
}

impl Fp8Quant {
    /// Errors (`InvalidArgument`, like Java's `IllegalArgumentException`) for a block with a zero side.
    pub fn new(block_rows: usize, block_cols: usize) -> Result<Fp8Quant> {
        if block_rows == 0 || block_cols == 0 {
            return Err(Error::invalid(format!("invalid FP8 block {block_rows}x{block_cols}")));
        }
        Ok(Fp8Quant { block_rows, block_cols })
    }

    /// The FP8 block quantization of the checkpoint in `dir`: `quantization_config.weight_block_size` of its
    /// `config.json`, `[128, 128]` when there is none. Only called for a checkpoint that has `weight_scale_inv` tensors.
    pub fn read(dir: &Path) -> Result<Fp8Quant> {
        let cfg = dir.join("config.json");
        let root = if cfg.is_file() { Some(json::parse(&std::fs::read_to_string(&cfg)?)?) } else { None };
        let q = root.as_ref().and_then(|r| r.get("quantization_config")).filter(|v| matches!(v, Value::Object(_)));
        let method = q.map_or("fp8", |q| q.str("quant_method", "fp8"));
        if method != "fp8" {
            return Err(io_err(format!(
                "checkpoint has weight_scale_inv tensors but quantization_config.quant_method is '{method}' (only fp8 is supported)"
            )));
        }
        let Some(block) = q.and_then(|q| q.list("weight_block_size")) else {
            return Fp8Quant::new(DEFAULT_BLOCK, DEFAULT_BLOCK);
        };
        let side = |v: &Value| match v {
            Value::Long(n) => Some(*n as i32),
            Value::Double(d) => Some(*d as i32),
            Value::Float(f) => Some(*f as i32),
            _ => None,
        };
        match block.as_slice() {
            [r, c] if side(r).is_some_and(|r| r > 0) && side(c).is_some_and(|c| c > 0) => {
                Fp8Quant::new(side(r).expect("checked") as usize, side(c).expect("checked") as usize)
            }
            _ => Err(io_err(format!(
                "invalid quantization_config.weight_block_size {} (expected [rows, cols])",
                json::write(&Value::Array(block.clone()))
            ))),
        }
    }

    /// The float view of an FP8 matrix: shape `[out, in]`, each element its FP8 value times the scale of its block. A
    /// scale with a single element applies to the whole matrix (per-tensor quantization).
    ///
    /// Errors (`Io`) if the weight is not a 2-D FP8 tensor or the scale grid does not cover it.
    pub fn dequantized(&self, name: &str, weight: &Tensor, scale_inv: &Tensor) -> Result<Tensor> {
        if weight.shape.len() != 2 || !matches!(weight.dtype, DType::F8_E4M3 | DType::F8_E5M2) {
            return Err(io_err(format!("FP8 tensor {name} must be a 2-D F8_E4M3 / F8_E5M2 matrix, got {weight}")));
        }
        let (rows, cols) = (weight.dim(0), weight.dim(1));
        let (grid_cols, bh, bw);
        if scale_inv.numel() == 1 {
            grid_cols = 1;
            bh = rows.max(1);
            bw = cols.max(1);
        } else {
            let grid_rows = rows.div_ceil(self.block_rows);
            grid_cols = cols.div_ceil(self.block_cols);
            bh = self.block_rows;
            bw = self.block_cols;
            if scale_inv.shape.len() != 2 || scale_inv.dim(0) != grid_rows || scale_inv.dim(1) != grid_cols {
                return Err(io_err(format!(
                    "FP8 tensor {name}: scale {scale_inv} does not match the {}x{} blocks of {weight} (expected [{grid_rows}, {grid_cols}])",
                    self.block_rows, self.block_cols
                )));
            }
        }
        // one per block: 8064 floats for DeepSeek-V3's largest matrix
        let scale = scale_inv.to_float_vec()?;
        let reader = Reader { weight: weight.clone(), scale, cols, bh, bw, grid_cols };
        Ok(Tensor::computed(name, weight.dtype, weight.shape.clone(), weight.data.clone(), Arc::new(reader)))
    }
}

struct Reader {
    weight: Tensor,
    scale: Vec<f32>,
    cols: usize,
    bh: usize,
    bw: usize,
    grid_cols: usize,
}

impl TensorReader for Reader {
    fn to_float(&self, start: usize, dst: &mut [f32]) -> Result<()> {
        self.weight.to_float(start, dst)?;
        for (i, v) in dst.iter_mut().enumerate() {
            let e = start + i;
            let (r, c) = (e / self.cols, e % self.cols);
            *v *= self.scale[(r / self.bh) * self.grid_cols + c / self.bw];
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jllm_formats::Bytes;

    fn t(name: &str, dtype: DType, shape: &[i64], data: Vec<u8>) -> Tensor {
        Tensor::new(name, dtype, shape.to_vec(), Bytes::from_vec(data))
    }

    /// A 2x4 matrix of 1.0 (0x38) in 1x2 blocks: element (r, c) is scaled by scale[r][c / 2].
    #[test]
    fn block_scales_by_hand() {
        let w = t("w", DType::F8_E4M3, &[2, 4], vec![0x38; 8]);
        let scale: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let s = t("w_scale_inv", DType::F32, &[2, 2], scale);
        let d = Fp8Quant::new(1, 2).unwrap().dequantized("w", &w, &s).unwrap();
        assert_eq!(d.to_float_vec().unwrap(), [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]);
        let one = t("w_scale_inv", DType::F32, &[1], 0.5f32.to_le_bytes().to_vec());
        assert_eq!(Fp8Quant::new(128, 128).unwrap().dequantized("w", &w, &one).unwrap().to_float_vec().unwrap(), [0.5; 8], "per-tensor scale");
        let msg = Fp8Quant::new(2, 2).unwrap().dequantized("w", &w, &s).unwrap_err().to_string();
        assert!(msg.contains("expected [1, 2]"), "{msg}");
        let f32w = t("w", DType::F32, &[2, 4], vec![0; 32]);
        assert!(Fp8Quant::new(1, 2).unwrap().dequantized("w", &f32w, &s).unwrap_err().to_string().contains("must be a 2-D F8_E4M3"));
        assert!(Fp8Quant::new(0, 1).is_err());
    }

    #[test]
    fn config_block_and_method() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = |s: &str| std::fs::write(dir.path().join("config.json"), s).unwrap();
        assert_eq!(Fp8Quant::read(dir.path()).unwrap(), Fp8Quant::new(128, 128).unwrap(), "no config.json: the default");
        cfg(r#"{"quantization_config":{"quant_method":"fp8","weight_block_size":[64,32]}}"#);
        assert_eq!(Fp8Quant::read(dir.path()).unwrap(), Fp8Quant::new(64, 32).unwrap());
        cfg(r#"{"quantization_config":{"quant_method":"gptq"}}"#);
        assert!(Fp8Quant::read(dir.path()).unwrap_err().to_string().contains("quant_method is 'gptq'"));
        cfg(r#"{"quantization_config":{"weight_block_size":[0,32]}}"#);
        assert!(Fp8Quant::read(dir.path()).unwrap_err().to_string().contains("invalid quantization_config.weight_block_size [0,32]"));
    }
}
