//! Port of model/QType.java: the block quantization formats the engine computes with.
//!
//! * `Q4_0` / `Q8_0`: the engine's own layout: blocks of 32 weights, the f32 scale kept apart (16 and 32 bytes per
//!   block plus 4 bytes of scale in a separate region of the tensor).
//! * `Q2_K` / `Q6_K`: llama.cpp's layouts, 256-weight super-blocks with the scales inside, also quantized by the engine.
//! * all the others: views of a GGUF file's bytes ([`QType::is_gguf`]); the engine never produces them.
#![forbid(unsafe_code)]
#![allow(non_camel_case_types)]

use crate::ggml;
use crate::{q2k, q6k};
use jllm_base::{Error, Result};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum QType {
    Q4_0,
    Q8_0,
    /// llama.cpp Q2_K: 256-weight super-blocks of 84 bytes carrying their own 4-bit scales and mins ([`q2k`]).
    Q2_K,
    /// ggml Q4_0: 18-byte blocks of 32 weights, f16 scale then 16 nibble bytes.
    Q4_0G,
    /// ggml Q8_0: 34-byte blocks of 32 weights, f16 scale then 32 signed bytes.
    Q8_0G,
    Q4_K,
    Q5_K,
    /// llama.cpp Q6_K: 256-weight super-blocks of 210 bytes ([`q6k`]).
    Q6_K,
    Q4_1,
    Q5_0,
    Q5_1,
    Q3_K,
    IQ4_NL,
    IQ4_XS,
    MXFP4,
    /// f16 weights of a GGUF file, used as they are: "blocks" of 32 halves (64 bytes).
    F16,
    /// bf16 weights of a GGUF file, used as they are: "blocks" of 32 bfloat16 (64 bytes).
    BF16,
}

impl QType {
    /// Weights per block of the 32-weight types.
    pub const BLOCK: usize = 32;

    pub const ALL: [QType; 17] = [
        QType::Q4_0,
        QType::Q8_0,
        QType::Q2_K,
        QType::Q4_0G,
        QType::Q8_0G,
        QType::Q4_K,
        QType::Q5_K,
        QType::Q6_K,
        QType::Q4_1,
        QType::Q5_0,
        QType::Q5_1,
        QType::Q3_K,
        QType::IQ4_NL,
        QType::IQ4_XS,
        QType::MXFP4,
        QType::F16,
        QType::BF16,
    ];

    /// Bytes of quantized data per block (an engine-layout scale is stored separately, see [`QType::scale_bytes`]).
    pub const fn block_bytes(self) -> usize {
        match self {
            QType::Q4_0 => 16,
            QType::Q8_0 => 32,
            QType::Q2_K => q2k::BLOCK_BYTES,
            QType::Q4_0G => ggml::Q4_0_BYTES,
            QType::Q8_0G => ggml::Q8_0_BYTES,
            QType::Q4_K => ggml::Q4_K_BYTES,
            QType::Q5_K => ggml::Q5_K_BYTES,
            QType::Q6_K => q6k::BLOCK_BYTES,
            QType::Q4_1 => ggml::Q4_1_BYTES,
            QType::Q5_0 => ggml::Q5_0_BYTES,
            QType::Q5_1 => ggml::Q5_1_BYTES,
            QType::Q3_K => ggml::Q3_K_BYTES,
            QType::IQ4_NL => ggml::IQ4_NL_BYTES,
            QType::IQ4_XS => ggml::IQ4_XS_BYTES,
            QType::MXFP4 => ggml::MXFP4_BYTES,
            QType::F16 | QType::BF16 => 64,
        }
    }

    /// Weights per block: 32 for the legacy types, 256 (a super-block) for the K and IQ4_XS types.
    pub const fn block_size(self) -> usize {
        match self {
            QType::Q2_K | QType::Q6_K | QType::Q4_K | QType::Q5_K | QType::Q3_K | QType::IQ4_XS => 256,
            _ => QType::BLOCK,
        }
    }

    /// Bytes of separately stored f32 scale per block; 0 when the scales live inside the block.
    pub const fn scale_bytes(self) -> usize {
        match self {
            QType::Q4_0 | QType::Q8_0 => 4,
            _ => 0,
        }
    }

    /// True for the formats that exist only as in-place views of a GGUF file's tensors: rows are contiguous blocks
    /// with no scale region and no page padding, and the engine cannot quantize to them. (`Q2_K` and `Q6_K` are
    /// not in this class: the engine quantizes to them, though their blocks have no separate scales either.)
    pub const fn is_gguf(self) -> bool {
        !matches!(self, QType::Q4_0 | QType::Q8_0 | QType::Q2_K | QType::Q6_K)
    }

    /// The Java enum constant name.
    pub const fn name(self) -> &'static str {
        match self {
            QType::Q4_0 => "Q4_0",
            QType::Q8_0 => "Q8_0",
            QType::Q2_K => "Q2_K",
            QType::Q4_0G => "Q4_0G",
            QType::Q8_0G => "Q8_0G",
            QType::Q4_K => "Q4_K",
            QType::Q5_K => "Q5_K",
            QType::Q6_K => "Q6_K",
            QType::Q4_1 => "Q4_1",
            QType::Q5_0 => "Q5_0",
            QType::Q5_1 => "Q5_1",
            QType::Q3_K => "Q3_K",
            QType::IQ4_NL => "IQ4_NL",
            QType::IQ4_XS => "IQ4_XS",
            QType::MXFP4 => "MXFP4",
            QType::F16 => "F16",
            QType::BF16 => "BF16",
        }
    }

    /// The format of the embedding / LM head: `q8` (the default) or `q6k`.
    pub fn parse_head(s: &str) -> Result<QType> {
        match QType::parse(s) {
            Ok(t @ (QType::Q8_0 | QType::Q6_K)) => Ok(t),
            _ => Err(Error::invalid(format!("unknown head quantization '{s}' (use q8 or q6k)"))),
        }
    }

    /// `model.quant`: `q4`, `q8`, `q2k`, `q6k` (case-insensitive, with or without the underscore).
    pub fn parse(s: &str) -> Result<QType> {
        match s.to_lowercase().as_str() {
            "q4" | "q4_0" => Ok(QType::Q4_0),
            "q8" | "q8_0" => Ok(QType::Q8_0),
            "q2k" | "q2_k" => Ok(QType::Q2_K),
            "q6k" | "q6_k" => Ok(QType::Q6_K),
            _ => Err(Error::invalid(format!("unknown quantization '{s}' (use q4, q8, q2k or q6k)"))),
        }
    }
}

impl fmt::Display for QType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_matches_the_java_enum() {
        // (type, block bytes, block size, scale bytes, gguf)
        let want = [
            (QType::Q4_0, 16, 32, 4, false),
            (QType::Q8_0, 32, 32, 4, false),
            (QType::Q2_K, 84, 256, 0, false),
            (QType::Q4_0G, 18, 32, 0, true),
            (QType::Q8_0G, 34, 32, 0, true),
            (QType::Q4_K, 144, 256, 0, true),
            (QType::Q5_K, 176, 256, 0, true),
            (QType::Q6_K, 210, 256, 0, false),
            (QType::Q4_1, 20, 32, 0, true),
            (QType::Q5_0, 22, 32, 0, true),
            (QType::Q5_1, 24, 32, 0, true),
            (QType::Q3_K, 110, 256, 0, true),
            (QType::IQ4_NL, 18, 32, 0, true),
            (QType::IQ4_XS, 136, 256, 0, true),
            (QType::MXFP4, 17, 32, 0, true),
            (QType::F16, 64, 32, 0, true),
            (QType::BF16, 64, 32, 0, true),
        ];
        for (t, bb, bs, sb, g) in want {
            assert_eq!((t.block_bytes(), t.block_size(), t.scale_bytes(), t.is_gguf()), (bb, bs, sb, g), "{t}");
        }
        assert_eq!(QType::ALL.len(), want.len());
    }

    #[test]
    fn parse_accepts_the_java_spellings() {
        assert_eq!(QType::parse("Q4").unwrap(), QType::Q4_0);
        assert_eq!(QType::parse("q8_0").unwrap(), QType::Q8_0);
        assert_eq!(QType::parse("Q2K").unwrap(), QType::Q2_K);
        assert_eq!(QType::parse("q6_K").unwrap(), QType::Q6_K);
        assert_eq!(QType::parse("q5").unwrap_err().to_string(), "unknown quantization 'q5' (use q4, q8, q2k or q6k)");
        assert_eq!(QType::parse_head("q6k").unwrap(), QType::Q6_K);
        assert_eq!(QType::parse_head("q4").unwrap_err().to_string(), "unknown head quantization 'q4' (use q8 or q6k)");
    }
}
