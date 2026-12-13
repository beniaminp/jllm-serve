//! Port of `model/MlxQuant.java`: checkpoints quantized by Apple's MLX (`mlx_lm.convert -q`, the
//! `mlx-community/*-4bit` repositories). Every quantized linear layer `X` is stored as `X.weight` (unsigned `bits`-wide
//! codes packed little-endian into uint32 words, `[out, in * bits / 32]`), `X.scales` and `X.biases`
//! (`[out, in / groupSize]`, f16 or bf16), and
//!
//! ```text
//! w[r][c] = scales[r][c / g] * q[r][c] + biases[r][c / g]        (affine: the bias is the group's minimum)
//! ```
//!
//! `config.json` names the scheme (`"quantization": {"group_size": 64, "bits": 4}`; layers may differ: the bit width of
//! each tensor follows from its shapes). The converter reads such a matrix through [`MlxQuant::dequantized`] like any
//! float tensor and stores it in the engine's own format.
//!
//! The microscaling modes (`"mode": "mxfp4"` / `"mxfp8"`, OCP MX) pack the codes the same way but store no biases: each
//! group of 32 shares a power-of-two scale, a uint8 E8M0 exponent in `X.scales`, and
//!
//! ```text
//! w[r][c] = fp(q[r][c]) * 2^(scales[r][c / 32] - 127)              (E8M0 255 is NaN)
//! ```
//!
//! with `fp` the FP4 E2M1 value of a 4-bit code or the FP8 E4M3 value of an 8-bit code. `nvfp4` is refused.
#![forbid(unsafe_code)]

use jllm_base::json::{self, Value};
use jllm_base::{Error, Result};
use jllm_formats::safetensors::{DType, Tensor, TensorReader, e4m3_to_float};
use std::path::Path;
use std::sync::Arc;

/// The group size of the microscaling modes (the OCP MX block).
pub const MX_GROUP: usize = 32;

/// The 16 values of an FP4 E2M1 code: bit 3 the sign, bits 2-1 the exponent (bias 1), bit 0 the mantissa.
const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

fn io_err(msg: String) -> Error {
    Error::Io(std::io::Error::other(msg))
}

/// The `quantization.mode` of the checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// `scale * q + bias`, any of 2 / 4 / 8 bits.
    Affine,
    /// FP4 E2M1 codes, E8M0 scale per 32.
    Mxfp4,
    /// FP8 E4M3 codes, E8M0 scale per 32.
    Mxfp8,
}

impl Mode {
    pub const ALL: [Mode; 3] = [Mode::Affine, Mode::Mxfp4, Mode::Mxfp8];

    /// The config.json spelling.
    pub fn key(self) -> &'static str {
        match self {
            Mode::Affine => "affine",
            Mode::Mxfp4 => "mxfp4",
            Mode::Mxfp8 => "mxfp8",
        }
    }

    /// Bits per code of a microscaling mode, 0 for affine (the shapes decide).
    fn bits(self) -> usize {
        match self {
            Mode::Affine => 0,
            Mode::Mxfp4 => 4,
            Mode::Mxfp8 => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlxQuant {
    /// The default group size of the checkpoint (`quantization.group_size`).
    pub group_size: i32,
    /// The default bit width (`quantization.bits`); informational, each tensor's own follows from its shapes.
    pub bits: i32,
    /// How codes become values.
    pub mode: Mode,
}

/// The value of an FP4 E2M1 code (the low 4 bits of `code`).
pub fn e2m1_to_float(code: u32) -> f32 {
    E2M1[(code & 0xF) as usize]
}

/// The value of an E8M0 scale byte: `2^(e - 127)`, NaN for 255.
pub fn e8m0_to_float(e: u32) -> f32 {
    let e = e & 0xFF;
    match e {
        0xFF => f32::NAN,
        0 => f32::from_bits(1 << 22), // 2^-127 is the one subnormal power of two a scale byte can name
        _ => f32::from_bits(e << 23),
    }
}

fn int_value(v: &Value) -> Option<i32> {
    match v {
        Value::Long(n) => Some(*n as i32),
        Value::Double(d) => Some(*d as i32),
        Value::Float(f) => Some(*f as i32),
        _ => None,
    }
}

impl MlxQuant {
    /// The MLX quantization of the checkpoint in `dir`, or `None` if it is not MLX-quantized.
    pub fn read(dir: &Path) -> Result<Option<MlxQuant>> {
        let cfg = dir.join("config.json");
        if !cfg.is_file() {
            return Ok(None);
        }
        let root = json::parse(&std::fs::read_to_string(&cfg)?)?;
        let obj = |k: &str| root.get(k).filter(|v| matches!(v, Value::Object(_)));
        let Some(q) = obj("quantization").or_else(|| obj("quantization_config")) else {
            return Ok(None);
        };
        let (Some(group), Some(bits)) = (q.get("group_size").and_then(int_value), q.get("bits").and_then(int_value)) else {
            return Ok(None); // not MLX (or another scheme such as GPTQ / AWQ, which name their tensors differently)
        };
        let key = q.str("mode", "affine");
        let Some(mode) = Mode::ALL.into_iter().find(|m| m.key() == key) else {
            return Err(io_err(format!("MLX quantization mode '{key}' is not supported (affine, mxfp4, mxfp8)")));
        };
        if mode != Mode::Affine && (group != MX_GROUP as i32 || bits != mode.bits() as i32) {
            return Err(io_err(format!("MLX {key} needs group_size {MX_GROUP} and bits {}, got {group} / {bits}", mode.bits())));
        }
        Ok(Some(MlxQuant { group_size: group, bits, mode }))
    }

    /// The float view of a packed MLX matrix: shape `[out, in]`, values dequantized on read. The group size is the
    /// checkpoint's unless the shapes rule it out; the bit width follows from the shapes.
    ///
    /// `biases` are the affine offsets; ignored (and may be `None`) in the microscaling modes.
    /// Errors (`Io`) if the shapes do not fit together or the bit width is not 2, 4 or 8.
    pub fn dequantized(&self, name: &str, packed: &Tensor, scales: &Tensor, biases: Option<&Tensor>) -> Result<Tensor> {
        if self.mode != Mode::Affine {
            return self.microscaled(name, packed, scales);
        }
        let malformed = || {
            let b = biases.map_or("null".to_string(), ToString::to_string);
            io_err(format!("malformed MLX quantized tensor {name}: {packed}, {scales}, {b}"))
        };
        let Some(biases) = biases else { return Err(malformed()) };
        if packed.shape.len() != 2 || scales.shape.len() != 2 || packed.dtype != DType::U32 || scales.shape != biases.shape || scales.dim(0) != packed.dim(0) {
            return Err(malformed());
        }
        let rows = packed.dim(0);
        let groups = scales.dim(1);
        let packed_bits = packed.dim(1) as i64 * 32;
        // in = groups * g and packedBits = in * bits: with the checkpoint's group size first (an 8-bit layer with
        // groups of 64 has the shapes of a 4-bit one with groups of 128), the bit width follows
        let mut found = None;
        for g in [self.group_size as i64, 64, 32, 128] {
            let cols = groups as i64 * g;
            if cols > 0 && packed_bits % cols == 0 {
                let b = packed_bits / cols;
                if b == 2 || b == 4 || b == 8 {
                    found = Some((b as usize, g as usize));
                    break;
                }
            }
        }
        let Some((bits, group)) = found else {
            return Err(io_err(format!(
                "MLX tensor {name}: unsupported bit width or group size ({packed}, {scales}); 2, 4 and 8 bits with groups of 32, 64 or 128 are supported"
            )));
        };
        let cols = groups * group;
        let reader = Affine { packed: packed.clone(), scales: scales.clone(), biases: biases.clone(), cols, groups, group, bits, words: packed.dim(1) };
        Ok(Tensor::computed(name, packed.dtype, vec![rows as i64, cols as i64], packed.data.clone(), Arc::new(reader)))
    }

    /// mxfp4 / mxfp8: `bits`-wide codes packed like affine ones, one uint8 E8M0 exponent per 32 columns.
    fn microscaled(&self, name: &str, packed: &Tensor, scales: &Tensor) -> Result<Tensor> {
        let b = self.mode.bits();
        if packed.shape.len() != 2
            || scales.shape.len() != 2
            || packed.dtype != DType::U32
            || scales.dtype != DType::U8
            || scales.dim(0) != packed.dim(0)
            || packed.dim(1) * 32 != scales.dim(1) * MX_GROUP * b
        {
            return Err(io_err(format!(
                "malformed MLX {} tensor {name}: {packed}, {scales} (expected U32 [out, in * {b} / 32] and U8 [out, in / {MX_GROUP}])",
                self.mode.key()
            )));
        }
        let (rows, groups) = (packed.dim(0), scales.dim(1));
        let cols = groups * MX_GROUP;
        let reader = Micro { packed: packed.clone(), scales: scales.clone(), cols, groups, bits: b, words: packed.dim(1), fp4: self.mode == Mode::Mxfp4 };
        Ok(Tensor::computed(name, packed.dtype, vec![rows as i64, cols as i64], packed.data.clone(), Arc::new(reader)))
    }
}

/// Word `i` (little endian) of a packed tensor.
fn word(t: &Tensor, i: usize) -> u32 {
    let d = &t.data[i * 4..i * 4 + 4];
    u32::from_le_bytes([d[0], d[1], d[2], d[3]])
}

struct Affine {
    packed: Tensor,
    scales: Tensor,
    biases: Tensor,
    cols: usize,
    groups: usize,
    group: usize,
    bits: usize,
    words: usize,
}

impl TensorReader for Affine {
    fn to_float(&self, start: usize, dst: &mut [f32]) -> Result<()> {
        let per_word = 32 / self.bits;
        let mask = (1u32 << self.bits) - 1;
        let mut s = vec![0f32; self.groups];
        let mut z = vec![0f32; self.groups];
        let mut row = usize::MAX;
        for (i, out) in dst.iter_mut().enumerate() {
            let e = start + i;
            let (r, c) = (e / self.cols, e % self.cols);
            if r != row {
                row = r;
                self.scales.to_float(r * self.groups, &mut s)?;
                self.biases.to_float(r * self.groups, &mut z)?;
            }
            let w = word(&self.packed, r * self.words + c / per_word);
            let q = (w >> ((c % per_word) * self.bits)) & mask;
            *out = s[c / self.group] * q as f32 + z[c / self.group];
        }
        Ok(())
    }
}

struct Micro {
    packed: Tensor,
    scales: Tensor,
    cols: usize,
    groups: usize,
    bits: usize,
    words: usize,
    fp4: bool,
}

impl TensorReader for Micro {
    fn to_float(&self, start: usize, dst: &mut [f32]) -> Result<()> {
        let per_word = 32 / self.bits;
        let mask = (1u32 << self.bits) - 1;
        let mut s = vec![0f32; self.groups];
        let mut row = usize::MAX;
        for (i, out) in dst.iter_mut().enumerate() {
            let e = start + i;
            let (r, c) = (e / self.cols, e % self.cols);
            if r != row {
                row = r;
                for (g, v) in s.iter_mut().enumerate() {
                    *v = e8m0_to_float(u32::from(self.scales.data[r * self.groups + g]));
                }
            }
            let w = word(&self.packed, r * self.words + c / per_word);
            let q = (w >> ((c % per_word) * self.bits)) & mask;
            let v = if self.fp4 { E2M1[q as usize] } else { e4m3_to_float(q as u8) };
            *out = v * s[c / MX_GROUP];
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

    #[test]
    fn scale_and_code_tables() {
        assert_eq!(e8m0_to_float(127), 1.0);
        assert_eq!(e8m0_to_float(128), 2.0);
        assert_eq!(e8m0_to_float(1), 2f32.powi(-126));
        assert_eq!(e8m0_to_float(0), 2f32.powi(-127));
        assert!(e8m0_to_float(255).is_nan());
        assert_eq!([e2m1_to_float(1), e2m1_to_float(7), e2m1_to_float(9), e2m1_to_float(15)], [0.5, 6.0, -0.5, -6.0]);
    }

    /// One row of 8 codes of 4 bits in one word: value = scale * q + bias per group of 4.
    #[test]
    fn affine_four_bit_by_hand() {
        let word: u32 = 0x7654_3210; // codes 0..7, low nibble first
        let packed = t("w", DType::U32, &[1, 1], word.to_le_bytes().to_vec());
        let f = |v: [f32; 2]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let scales = t("s", DType::F32, &[1, 2], f([0.5, 2.0]));
        let biases = t("b", DType::F32, &[1, 2], f([-1.0, 10.0]));
        let m = MlxQuant { group_size: 4, bits: 4, mode: Mode::Affine };
        // the shapes say 8 columns in 2 groups: group 4 is tried only after the checkpoint's 4 -> bits = 32 / 8 = 4
        let d = m.dequantized("w", &packed, &scales, Some(&biases)).unwrap();
        assert_eq!(d.shape, [1, 8]);
        // group sizes 4 and 64/32/128 are all tried; 4 fits first
        assert_eq!(d.to_float_vec().unwrap(), [-1.0, -0.5, 0.0, 0.5, 18.0, 20.0, 22.0, 24.0]);
        let mut part = [0f32; 3];
        d.to_float(3, &mut part).unwrap();
        assert_eq!(part, [0.5, 18.0, 20.0], "a read that starts inside a row");
        assert!(m.dequantized("w", &packed, &scales, None).unwrap_err().to_string().contains("malformed MLX quantized tensor w"));
    }

    #[test]
    fn microscaling_by_hand() {
        // 32 four-bit codes = 4 words; code 7 (6.0) everywhere, scale byte 128 (x2)
        let packed = t("w", DType::U32, &[1, 4], vec![0x77; 16]);
        let scales = t("s", DType::U8, &[1, 1], vec![128]);
        let m = MlxQuant { group_size: 32, bits: 4, mode: Mode::Mxfp4 };
        let d = m.dequantized("w", &packed, &scales, None).unwrap();
        assert_eq!(d.shape, [1, 32]);
        assert!(d.to_float_vec().unwrap().iter().all(|&v| v == 12.0));
        let bad = t("s", DType::U8, &[1, 2], vec![128, 128]);
        assert!(m.dequantized("w", &packed, &bad, None).unwrap_err().to_string().contains("malformed MLX mxfp4 tensor"));
    }

    #[test]
    fn config_is_read_or_refused() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = |s: &str| std::fs::write(dir.path().join("config.json"), s).unwrap();
        assert!(MlxQuant::read(dir.path()).unwrap().is_none(), "no config.json");
        cfg(r#"{"quantization_config":{"quant_method":"fp8"}}"#);
        assert!(MlxQuant::read(dir.path()).unwrap().is_none(), "fp8 is not MLX");
        cfg(r#"{"quantization":{"group_size":64,"bits":4}}"#);
        assert_eq!(MlxQuant::read(dir.path()).unwrap(), Some(MlxQuant { group_size: 64, bits: 4, mode: Mode::Affine }));
        cfg(r#"{"quantization":{"group_size":32,"bits":4,"mode":"mxfp4"}}"#);
        assert_eq!(MlxQuant::read(dir.path()).unwrap().unwrap().mode, Mode::Mxfp4);
        cfg(r#"{"quantization":{"group_size":16,"bits":4,"mode":"nvfp4"}}"#);
        assert!(MlxQuant::read(dir.path()).unwrap_err().to_string().contains("'nvfp4' is not supported"));
        cfg(r#"{"quantization":{"group_size":64,"bits":4,"mode":"mxfp4"}}"#);
        assert!(MlxQuant::read(dir.path()).unwrap_err().to_string().contains("needs group_size 32 and bits 4, got 64 / 4"));
    }
}
