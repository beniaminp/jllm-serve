//! The two `String.format` conversions the canonical model descriptions use: `%g` (Java's, not C's: no trailing-zero
//! removal, six significant digits, `e+05` style exponent) and `%.0f`.
//!
//! The description of a model is recorded in the quantized cache index and compared on resume, so it must be Java's
//! text. Java's `Formatter` rounds half up on the *shortest* decimal digits of the double (`FormattedFloatingDecimal`),
//! which is what is done here (the shortest digits come from Rust's `{:e}`; JDK 21's `Formatter` still uses the older
//! `FloatingDecimal` digit generator, which differs from the shortest only for a handful of doubles and never after
//! rounding to six digits for the values configs hold).
#![forbid(unsafe_code)]

/// Shortest round-trip digits and the decimal exponent of a finite non-zero `x`: `x = 0.d0 d1 d2... * 10^(exp+1)`,
/// i.e. `d0.d1d2... * 10^exp`.
fn digits(x: f64) -> (Vec<u8>, i32) {
    let s = format!("{:e}", x.abs());
    let (m, e) = s.split_once('e').expect("exponent");
    let ds = m.bytes().filter(u8::is_ascii_digit).map(|b| b - b'0').collect();
    (ds, e.parse().expect("exponent"))
}

/// Rounds `ds` half up to `n` digits; returns the digits (length `n`) and whether a carry raised the exponent.
fn round_digits(ds: &[u8], n: usize) -> (Vec<u8>, bool) {
    let mut out: Vec<u8> = ds.iter().copied().take(n).collect();
    out.resize(n, 0);
    if ds.len() > n && ds[n] >= 5 {
        let mut i = n;
        loop {
            if i == 0 {
                out.insert(0, 1);
                out.truncate(n);
                return (out, true);
            }
            i -= 1;
            if out[i] == 9 {
                out[i] = 0;
            } else {
                out[i] += 1;
                break;
            }
        }
    }
    (out, false)
}

fn special(x: f64) -> Option<String> {
    if x.is_nan() {
        Some("NaN".into())
    } else if x.is_infinite() {
        Some(if x > 0.0 { "Infinity" } else { "-Infinity" }.into())
    } else {
        None
    }
}

/// `String.format("%.0f", x)`.
pub fn f0(x: f64) -> String {
    if let Some(s) = special(x) {
        return s;
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.into();
    }
    let (ds, e) = digits(x);
    let sign = if x < 0.0 { "-" } else { "" };
    let int_digits = e + 1;
    if int_digits <= 0 {
        // below one: only the first fractional digit can round up to 1
        let up = int_digits == 0 && ds[0] >= 5;
        return format!("{sign}{}", if up { "1" } else { "0" });
    }
    let n = int_digits as usize;
    let (r, carry) = round_digits(&ds, n);
    let mut s: String = r.iter().map(|d| char::from(b'0' + d)).collect();
    if carry {
        s.push('0');
    }
    format!("{sign}{s}")
}

/// `String.format("%g", x)` (precision 6).
pub fn g(x: f64) -> String {
    const PREC: usize = 6;
    if let Some(s) = special(x) {
        return s;
    }
    let sign = if x.is_sign_negative() && x != 0.0 { "-" } else { "" };
    if x == 0.0 {
        return format!("{}0.00000", if x.is_sign_negative() { "-" } else { "" });
    }
    let (ds, e) = digits(x);
    let (r, carry) = round_digits(&ds, PREC);
    let e = if carry { e + 1 } else { e };
    let body = if (-4..PREC as i32).contains(&e) {
        let all: String = r.iter().map(|d| char::from(b'0' + d)).collect();
        if e >= 0 {
            let k = e as usize + 1;
            format!("{}.{}", &all[..k], &all[k..])
        } else {
            format!("0.{}{}", "0".repeat((-e - 1) as usize), all)
        }
    } else {
        let all: String = r.iter().map(|d| char::from(b'0' + d)).collect();
        format!("{}.{}e{}{:02}", &all[..1], &all[1..], if e < 0 { '-' } else { '+' }, e.abs())
    };
    format!("{sign}{body}")
}

/// `%g` of a float argument (Java widens it to a double first).
pub fn gf(x: f32) -> String {
    g(f64::from(x))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percent_g_follows_java() {
        assert_eq!(g(0.125), "0.125000");
        assert_eq!(g(1.0), "1.00000");
        assert_eq!(g(100.0), "100.000");
        assert_eq!(g(0.0625), "0.0625000");
        assert_eq!(g(0.00001), "1.00000e-05");
        assert_eq!(g(123456.0), "123456.");
        assert_eq!(g(1234567.0), "1.23457e+06");
        assert_eq!(g(0.0), "0.00000");
        assert_eq!(gf(0.1), "0.100000");
        assert_eq!(g(0.0001), "0.000100000");
        assert_eq!(g(999999.5), "1.00000e+06");
    }

    #[test]
    fn percent_dot_zero_f_rounds_half_up() {
        assert_eq!(f0(10000.0), "10000");
        assert_eq!(f0(1000000.0), "1000000");
        assert_eq!(f0(10000.5), "10001");
        assert_eq!(f0(2.5), "3");
        assert_eq!(f0(0.4), "0");
        assert_eq!(f0(0.5), "1");
        assert_eq!(f0(999.5), "1000");
        assert_eq!(f0(1e10), "10000000000");
    }
}
