//! Port of gguf/GgmlCodec.java: what the engine can do with each ggml tensor type: compute with it in place (the
//! [`native_type`] view), or only dequantize it row by row so the loader can requantize it to Q8_0. Everything else
//! (the other IQ types, the ternary types, integers) is rejected with the type's name.
//!
//! The Java class keeps the set of types to requantize in a static, filled from the system property
//! `jllm.gguf.requantize`. Here that state is an explicit [`RequantizePolicy`] the loader owns and passes along.
#![forbid(unsafe_code)]

use crate::ggml;
use crate::ggml_type::GgmlType;
use crate::qtype::QType;
use crate::q2k;
use jllm_base::{Error, Result};

/// The names in the "unsupported" message.
pub const SUPPORTED: &str = "F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, MXFP4";

/// A set of ggml types (a bit per entry of [`GgmlType::ALL`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TypeSet(u64);

impl TypeSet {
    pub fn contains(self, t: GgmlType) -> bool {
        self.0 & Self::bit(t) != 0
    }

    pub fn insert(&mut self, t: GgmlType) {
        self.0 |= Self::bit(t);
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The members, in the order of [`GgmlType::ALL`].
    pub fn types(self) -> Vec<GgmlType> {
        GgmlType::ALL.iter().copied().filter(|&t| self.contains(t)).collect()
    }

    fn bit(t: GgmlType) -> u64 {
        1u64 << GgmlType::ALL.iter().position(|&x| x == t).expect("listed type")
    }

    /// Parses the value of `jllm.gguf.requantize`: type names separated by commas, `all`, `none` or empty.
    pub fn parse(list: &str) -> Result<TypeSet> {
        let mut out = TypeSet::default();
        for n in list.split(',') {
            let n = n.trim();
            if n.is_empty() || n.eq_ignore_ascii_case("none") {
                continue;
            }
            if n.eq_ignore_ascii_case("all") {
                for &t in GgmlType::ALL {
                    out.insert(t);
                }
                continue;
            }
            match GgmlType::from_name(n) {
                Some(t) => out.insert(t),
                None => return Err(Error::invalid(format!("jllm.gguf.requantize: unknown ggml type '{n}'"))),
            }
        }
        Ok(out)
    }
}

/// What the CPU backend requantizes by default: its decode is faster on the Q8_0 kernels than on the in-place kernels
/// of these formats by more than 25% (Q5_1: 29%, Q3_K: 37%, F16 and BF16 read twice the bytes of Q8_0; measured in
/// docs/16 16.9). Metal reads everything in place.
pub fn cpu_default() -> TypeSet {
    let mut s = TypeSet::default();
    for t in [GgmlType::Q5_1, GgmlType::Q3_K, GgmlType::F16, GgmlType::BF16] {
        s.insert(t);
    }
    s
}

/// The types viewed in place versus requantized to Q8_0 at load.
#[derive(Clone, Copy, Debug, Default)]
pub struct RequantizePolicy {
    set: TypeSet,
    /// True when `jllm.gguf.requantize` was given (to anything, `none` included): it then overrides the backend defaults.
    explicit: bool,
}

impl RequantizePolicy {
    /// From the value of the property, if set.
    pub fn from_property(value: Option<&str>) -> Result<RequantizePolicy> {
        match value {
            Some(v) => Ok(RequantizePolicy { set: TypeSet::parse(v)?, explicit: true }),
            None => Ok(RequantizePolicy::default()),
        }
    }

    /// Sets the default for the backend the next model is loaded for (`cpu`: [`cpu_default`]; otherwise nothing is
    /// requantized) unless the property was given. Returns the types now requantized by that default (empty when
    /// the property overrides it).
    pub fn backend_default(&mut self, cpu: bool) -> TypeSet {
        if !self.explicit {
            self.set = if cpu { cpu_default() } else { TypeSet::default() };
        }
        if self.explicit { TypeSet::default() } else { self.set }
    }

    /// Sets the types that are requantized instead of used in place (tests).
    pub fn set_requantize(&mut self, list: &str) -> Result<()> {
        self.set = TypeSet::parse(list)?;
        Ok(())
    }

    /// The types currently requantized instead of viewed (for the load report).
    pub fn requantized(&self) -> TypeSet {
        self.set
    }

    /// The engine format that views this ggml type's bytes without converting them, or `None`.
    pub fn native_type(&self, t: GgmlType) -> Option<QType> {
        if self.set.contains(t) { None } else { native_type(t) }
    }
}

/// The engine format that views this ggml type's bytes without converting them (ignoring any requantize list).
pub fn native_type(t: GgmlType) -> Option<QType> {
    Some(match t {
        GgmlType::Q4_0 => QType::Q4_0G,
        GgmlType::Q8_0 => QType::Q8_0G,
        GgmlType::Q4_K => QType::Q4_K,
        GgmlType::Q5_K => QType::Q5_K,
        GgmlType::Q2_K => QType::Q2_K,
        GgmlType::Q6_K => QType::Q6_K,
        GgmlType::Q4_1 => QType::Q4_1,
        GgmlType::Q5_0 => QType::Q5_0,
        GgmlType::Q5_1 => QType::Q5_1,
        GgmlType::Q3_K => QType::Q3_K,
        GgmlType::IQ4_NL => QType::IQ4_NL,
        GgmlType::IQ4_XS => QType::IQ4_XS,
        GgmlType::MXFP4 => QType::MXFP4,
        GgmlType::F16 => QType::F16,
        GgmlType::BF16 => QType::BF16,
        _ => return None,
    })
}

/// True if [`dequantize_row`] handles the type.
pub fn can_dequantize(t: GgmlType) -> bool {
    matches!(
        t,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::BF16
            | GgmlType::Q4_0
            | GgmlType::Q4_1
            | GgmlType::Q5_0
            | GgmlType::Q5_1
            | GgmlType::Q8_0
            | GgmlType::Q2_K
            | GgmlType::Q3_K
            | GgmlType::Q4_K
            | GgmlType::Q5_K
            | GgmlType::Q6_K
            | GgmlType::IQ4_NL
            | GgmlType::IQ4_XS
            | GgmlType::MXFP4
    )
}

/// True for the floating-point types a matrix is quantized from at load (as opposed to a quantized format).
pub fn is_float(t: GgmlType) -> bool {
    matches!(t, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
}

/// Dequantizes the row of `cols` elements at the start of `src` into `dst[..cols]`.
pub fn dequantize_row(t: GgmlType, src: &[u8], cols: usize, dst: &mut [f32]) -> Result<()> {
    match t {
        GgmlType::F32 => ggml::dequant_f32(src, cols, dst),
        GgmlType::F16 => ggml::dequant_f16(src, cols, dst),
        GgmlType::BF16 => ggml::dequant_bf16(src, cols, dst),
        GgmlType::Q4_0 => ggml::dequant_q4_0(src, cols, dst),
        GgmlType::Q4_1 => ggml::dequant_q4_1(src, cols, dst),
        GgmlType::Q5_0 => ggml::dequant_q5_0(src, cols, dst),
        GgmlType::Q5_1 => ggml::dequant_q5_1(src, cols, dst),
        GgmlType::Q8_0 => ggml::dequant_q8_0(src, cols, dst),
        GgmlType::Q2_K => q2k::dequantize_row(src, cols, dst),
        GgmlType::Q3_K => ggml::dequant_q3_k(src, cols, dst),
        GgmlType::Q4_K => ggml::dequant_q4_k(src, cols, dst),
        GgmlType::Q5_K => ggml::dequant_q5_k(src, cols, dst),
        // as in Java, Q6_K goes through the ggml dequantizer here (q6k::dequantize_row is QTensor's path); same floats
        GgmlType::Q6_K => ggml::dequant_q6_k(src, cols, dst),
        GgmlType::IQ4_NL => ggml::dequant_iq4_nl(src, cols, dst),
        GgmlType::IQ4_XS => ggml::dequant_iq4_xs(src, cols, dst),
        GgmlType::MXFP4 => ggml::dequant_mxfp4(src, cols, dst),
        _ => {
            return Err(Error::invalid(format!("unsupported ggml tensor type {t} (supported: {SUPPORTED})")));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requantize_list_parsing() {
        assert!(TypeSet::parse("").unwrap().is_empty());
        assert!(TypeSet::parse("none").unwrap().is_empty());
        assert_eq!(TypeSet::parse(" q5_1 , Q3_K").unwrap().types(), vec![GgmlType::Q5_1, GgmlType::Q3_K]);
        assert_eq!(TypeSet::parse("all").unwrap().types().len(), GgmlType::ALL.len());
        assert_eq!(
            TypeSet::parse("q9").unwrap_err().to_string(),
            "jllm.gguf.requantize: unknown ggml type 'q9'"
        );
    }

    #[test]
    fn backend_defaults_and_overrides() {
        let mut p = RequantizePolicy::default();
        assert_eq!(p.backend_default(true), cpu_default());
        assert_eq!(p.native_type(GgmlType::Q5_1), None);
        assert_eq!(p.native_type(GgmlType::Q4_K), Some(QType::Q4_K));
        assert!(p.backend_default(false).is_empty());
        assert_eq!(p.native_type(GgmlType::Q5_1), Some(QType::Q5_1));
        // an explicit property wins over the backend default
        let mut p = RequantizePolicy::from_property(Some("none")).unwrap();
        assert!(p.backend_default(true).is_empty());
        assert_eq!(p.native_type(GgmlType::Q3_K), Some(QType::Q3_K));
        let mut p = RequantizePolicy::from_property(Some("q8_0")).unwrap();
        p.backend_default(false);
        assert_eq!(p.native_type(GgmlType::Q8_0), None);
    }

    #[test]
    fn native_types_and_support() {
        assert_eq!(native_type(GgmlType::Q4_0), Some(QType::Q4_0G));
        assert_eq!(native_type(GgmlType::F32), None);
        assert_eq!(native_type(GgmlType::IQ2_XXS), None);
        assert!(can_dequantize(GgmlType::MXFP4) && !can_dequantize(GgmlType::Q8_K) && !can_dequantize(GgmlType::I32));
        let err = dequantize_row(GgmlType::IQ3_S, &[], 0, &mut []).unwrap_err().to_string();
        assert!(err.starts_with("unsupported ggml tensor type IQ3_S (supported: F32, F16"));
        assert!(is_float(GgmlType::BF16) && !is_float(GgmlType::Q8_0));
    }
}
