//! Java's `Math.min` / `Math.max` / `Math.round` / `Math.rint` on floats, where they differ from Rust's.
//!
//! The quantizers of `model/Q2K.java`, `Q6K.java` and `QTensor.java` are defined by what these Java methods do
//! (docs/30 §30.6): `Math.round` rounds exact halves up, `rint` rounds them to even, `Math.min` propagates NaN.
#![forbid(unsafe_code)]

/// `Math.min(a, b)` for floats: NaN wins, and `-0.0` is smaller than `0.0`.
#[inline]
pub fn min(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        f32::from_bits(a.to_bits() | b.to_bits())
    } else if a < b {
        a
    } else {
        b
    }
}

/// `Math.max(a, b)` for floats: NaN wins, and `0.0` is larger than `-0.0`.
#[inline]
pub fn max(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a == 0.0 && b == 0.0 {
        f32::from_bits(a.to_bits() & b.to_bits())
    } else if a > b {
        a
    } else {
        b
    }
}

/// `Math.round(float)`: `floor(x + 1/2)` computed exactly, saturating to `i32`, NaN gives 0.
/// (`-2.5` gives `-2`; C's `roundf` and numpy give `-3` and `-2` respectively for `-2.5` and `2.5` away from zero or to
/// even, which is why Q8_0 bytes of this engine can differ from llama.cpp's on exact halves.)
#[inline]
pub fn round(x: f32) -> i32 {
    if x.is_nan() {
        return 0;
    }
    // x + 0.5 is exact in f64 for every f32
    ((x as f64) + 0.5).floor() as i32
}

/// `(int) Math.rint(x)`: ties to even, saturating cast.
#[inline]
pub fn rint_i(x: f32) -> i32 {
    x.round_ties_even() as i32
}

/// `Math.abs(float)`.
#[inline]
pub fn abs(x: f32) -> f32 {
    x.abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_halves_up() {
        assert_eq!(round(2.5), 3);
        assert_eq!(round(-2.5), -2);
        assert_eq!(round(0.5), 1);
        assert_eq!(round(-0.5), 0);
        assert_eq!(round(0.49999997), 0); // x + 0.5 would round up in f32
        assert_eq!(round(f32::NAN), 0);
        assert_eq!(round(3e9), i32::MAX);
        assert_eq!(round(-3e9), i32::MIN);
    }

    #[test]
    fn rint_ties_even() {
        assert_eq!(rint_i(2.5), 2);
        assert_eq!(rint_i(3.5), 4);
        assert_eq!(rint_i(-2.5), -2);
    }

    #[test]
    fn min_max_nan_and_zero() {
        assert!(min(f32::NAN, 1.0).is_nan());
        assert!(max(1.0, f32::NAN).is_nan());
        assert!(min(0.0, -0.0).is_sign_negative());
        assert!(max(-0.0, 0.0).is_sign_positive());
        assert_eq!(min(1.0, 2.0), 1.0);
        assert_eq!(max(1.0, 2.0), 2.0);
    }
}
