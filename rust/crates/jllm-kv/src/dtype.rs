//! Port of `model/KvDtype.java`: the element type of the KV cache (`backend.kv-dtype`).
//!
//! Plain f32, f16 to halve the memory and traffic, q8 (int8 values with one f32 scale per row of a kv head,
//! symmetric, `scale = max|x| / 127`, `q = rint(x / scale)`), or q4 (about an eighth: Walsh-Hadamard rotated keys,
//! 4-bit codes and a half scale per group of 32, see [`crate::q4`]) plus the latest `backend.kv-q4-recent` positions
//! kept as halves. q8 optionally rotates the keys like q4 (`backend.kv-q8-rotate`).
#![forbid(unsafe_code)]

use crate::q4;
use jllm_base::{Error, Result, javafmt};
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

/// Element type of the KV cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvDtype {
    F32,
    F16,
    Q8,
    Q4,
}

/// Default of `backend.kv-q4-recent`.
pub const Q4_RECENT_DEFAULT: i32 = 128;

/// What a backend built without the settings (library use, tests) does: the plain q8 format. The shipped
/// `jllm.properties` sets `backend.kv-q8-rotate=true` (docs/07 §7.13).
pub const Q8_ROTATE_DEFAULT: bool = false;

// Java keeps these two as `static volatile` fields that the model loader sets once from the settings and every
// backend reads when it creates its cache. Process-wide atomics are the same thing; relaxed ordering is enough
// because nothing else is published through them.
static Q4_RECENT: AtomicI32 = AtomicI32::new(Q4_RECENT_DEFAULT);
static Q8_ROTATE: AtomicBool = AtomicBool::new(Q8_ROTATE_DEFAULT);

impl KvDtype {
    /// All four, in declaration order (`values()`).
    pub const ALL: [KvDtype; 4] = [KvDtype::F32, KvDtype::F16, KvDtype::Q8, KvDtype::Q4];

    /// Bytes per stored value, without q8's per-row scales (see [`KvDtype::row_bytes`]).
    pub const fn bytes(self) -> usize {
        match self {
            KvDtype::F32 => 4,
            KvDtype::F16 => 2,
            KvDtype::Q8 | KvDtype::Q4 => 1,
        }
    }

    /// Position in the enum (`Enum.ordinal()`), for file headers.
    pub const fn ordinal(self) -> usize {
        match self {
            KvDtype::F32 => 0,
            KvDtype::F16 => 1,
            KvDtype::Q8 => 2,
            KvDtype::Q4 => 3,
        }
    }

    /// The constant's name as Java prints it (`name()`): `F32`, `F16`, `Q8`, `Q4`.
    pub const fn name(self) -> &'static str {
        match self {
            KvDtype::F32 => "F32",
            KvDtype::F16 => "F16",
            KvDtype::Q8 => "Q8",
            KvDtype::Q4 => "Q4",
        }
    }

    /// Bytes of one position's row of `heads` heads, `width` values in all: the values, then for q8 one f32 scale
    /// per head. This is also the row stride of the Metal caches and of a saved cache.
    pub const fn row_bytes(self, width: usize, heads: usize) -> usize {
        match self {
            // nibbles, then one half scale per group of 32 (KvQ4)
            KvDtype::Q4 => width / 2 + 2 * (width / q4::GROUP),
            KvDtype::Q8 => width + 4 * heads,
            _ => width * self.bytes(),
        }
    }

    /// [`KvDtype::row_bytes`] in units of the stored value: the row stride the Metal attention kernels take.
    pub const fn row_stride(self, width: usize, heads: usize) -> usize {
        self.row_bytes(width, heads) / self.bytes()
    }

    /// The q8 scale of a row whose largest magnitude is `max`: `max / 127` (0 for an all-zero row).
    #[inline]
    pub fn q8_scale(max: f32) -> f32 {
        max / 127.0
    }

    /// `x` quantized with `scale`: `rint(x / scale)`, clamped to [-127, 127]; 0 when the scale is 0.
    #[inline]
    pub fn q8(x: f32, scale: f32) -> i8 {
        if scale == 0.0 {
            return 0;
        }
        // (int) Math.rint(f) saturates and maps NaN to 0, as `as` does; the clamp then bounds it
        ((x / scale).round_ties_even() as i32).clamp(-127, 127) as i8
    }

    /// `KvDtype.parse`: `f32|float32|fp32`, `f16|float16|fp16|half`, `q8|int8`, `q4|int4`, case-insensitive, trimmed.
    pub fn parse(s: &str) -> Result<KvDtype> {
        match javafmt::trim(s).to_lowercase().as_str() {
            "f32" | "float32" | "fp32" => Ok(KvDtype::F32),
            "f16" | "float16" | "fp16" | "half" => Ok(KvDtype::F16),
            "q8" | "int8" => Ok(KvDtype::Q8),
            "q4" | "int4" => Ok(KvDtype::Q4),
            _ => Err(Error::invalid(format!("backend.kv-dtype must be f32, f16, q8 or q4, got '{s}'"))),
        }
    }
}

/// Positions a q4 cache keeps exact besides their q4 rows (`backend.kv-q4-recent`): set once from the settings by the
/// model loader, read when a backend creates its cache.
pub fn q4_recent() -> i32 {
    Q4_RECENT.load(Ordering::Relaxed)
}

/// Sets [`q4_recent`]; a negative value is an error with Java's message.
pub fn set_q4_recent(recent: i32) -> Result<()> {
    if recent < 0 {
        return Err(Error::invalid(format!("backend.kv-q4-recent must be >= 0, got {recent}")));
    }
    Q4_RECENT.store(recent, Ordering::Relaxed);
    Ok(())
}

/// Whether a q8 cache stores Walsh-Hadamard rotated keys (`backend.kv-q8-rotate`, see [`q4::block`]): set once from
/// the settings by the model loader, read when a backend creates its cache. It only applies to grouped-query attention
/// with a head size that is a multiple of [`q4::GROUP`]; elsewhere (DeepSeek's latent cache, other head sizes) the
/// cache stays plain q8.
pub fn q8_rotate() -> bool {
    Q8_ROTATE.load(Ordering::Relaxed)
}

/// Sets [`q8_rotate`].
pub fn set_q8_rotate(rotate: bool) {
    Q8_ROTATE.store(rotate, Ordering::Relaxed);
}

/// Lower case, like Java's `toString` (`backend.kv-dtype` spelling).
impl fmt::Display for KvDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name().to_lowercase())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_bytes_match_the_java_formulas() {
        // 8 kv heads of 128: width 1024
        assert_eq!(KvDtype::F32.row_bytes(1024, 8), 4096);
        assert_eq!(KvDtype::F16.row_bytes(1024, 8), 2048);
        assert_eq!(KvDtype::Q8.row_bytes(1024, 8), 1024 + 32);
        assert_eq!(KvDtype::Q4.row_bytes(1024, 8), 512 + 2 * 32);
        assert_eq!(KvDtype::Q4.row_stride(1024, 8), 576);
        assert_eq!(KvDtype::F16.row_stride(1024, 8), 1024);
        assert_eq!(KvDtype::F32.row_stride(64, 1), 64);
    }

    #[test]
    fn parse_and_display() {
        for (s, d) in [("F32", KvDtype::F32), (" half ", KvDtype::F16), ("INT8", KvDtype::Q8), ("int4", KvDtype::Q4)] {
            assert_eq!(KvDtype::parse(s).unwrap(), d);
        }
        assert_eq!(KvDtype::Q8.to_string(), "q8");
        let e = KvDtype::parse("f64").unwrap_err().to_string();
        assert_eq!(e, "backend.kv-dtype must be f32, f16, q8 or q4, got 'f64'");
    }

    #[test]
    fn q8_arithmetic() {
        let s = KvDtype::q8_scale(2.54);
        assert_eq!(s, 2.54f32 / 127.0);
        assert_eq!(KvDtype::q8(2.54, s), 127);
        assert_eq!(KvDtype::q8(-2.54, s), -127);
        assert_eq!(KvDtype::q8(1.0, 0.0), 0);
        // exact halves go to even: rint(0.5) = 0, rint(1.5) = 2, rint(2.5) = 2
        assert_eq!(KvDtype::q8(0.5, 1.0), 0);
        assert_eq!(KvDtype::q8(1.5, 1.0), 2);
        assert_eq!(KvDtype::q8(2.5, 1.0), 2);
        assert_eq!(KvDtype::q8(f32::NAN, 1.0), 0);
        assert_eq!(KvDtype::q8(1e30, 1.0), 127);
    }

    #[test]
    fn q4_recent_rejects_negative() {
        assert!(set_q4_recent(-1).is_err());
        assert_eq!(q4_recent(), Q4_RECENT_DEFAULT);
    }
}
