//! The few `java.lang.Math` behaviours the Java front ends depend on and Rust's `as` / `round` do not share.

/// `Math.round(float)`: floor(x + 1/2) computed exactly (no double rounding), NaN is 0, saturating.
pub(crate) fn round_f32(x: f32) -> i32 {
    if x.is_nan() {
        return 0;
    }
    let f = x.floor();
    let r = if x - f >= 0.5 { f + 1.0 } else { f };
    r as i32
}

/// `Math.round(double)`: the same for doubles, as a `long`.
pub(crate) fn round_f64(x: f64) -> i64 {
    if x.is_nan() {
        return 0;
    }
    let f = x.floor();
    let r = if x - f >= 0.5 { f + 1.0 } else { f };
    r as i64
}

/// `Math.min(float, float)`: NaN wins.
pub(crate) fn min_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.min(b)
    }
}

/// `Math.max(float, float)`: NaN wins.
pub(crate) fn max_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else {
        a.max(b)
    }
}

/// `Math.scalb(double, int)` without overflow to NaN: `x * 2^n` in steps small enough to stay finite.
pub(crate) fn scalb(mut x: f64, mut n: i32) -> f64 {
    while n > 1000 {
        x *= 2f64.powi(1000);
        n -= 1000;
    }
    while n < -1000 {
        x *= 2f64.powi(-1000);
        n += 1000;
    }
    x * 2f64.powi(n)
}

/// An `IOException`: the error value of the decoders. `Display` is the Java message.
pub(crate) fn io_err(msg: impl Into<String>) -> jllm_base::Error {
    jllm_base::Error::Io(std::io::Error::other(msg.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_like_java() {
        assert_eq!(round_f32(0.5), 1);
        assert_eq!(round_f32(-0.5), 0);
        assert_eq!(round_f32(-1.5), -1);
        assert_eq!(round_f32(2.4999998), 2);
        assert_eq!(round_f32(f32::NAN), 0);
        assert_eq!(round_f64(0.49999999999999994), 0);
        assert_eq!(round_f64(-2.5), -2);
        assert_eq!(round_f64(f64::INFINITY), i64::MAX);
    }

    #[test]
    fn scalb_does_not_make_nan() {
        assert_eq!(scalb(1.0, 20000), f64::INFINITY);
        assert_eq!(scalb(1.0, -20000), 0.0);
        assert_eq!(scalb(3.0, 2), 12.0);
    }
}
