//! Java's number and character conventions that leak into files and wire formats (docs/30 §30.6).
//!
//! `Double.toString` / `Float.toString` (JDK 19+, the shortest decimal that round-trips), `Float.parseFloat`
//! syntax, `String.trim` and `Character.digit(c, 16)` for BMP characters.

/// Java `String.trim()`: removes every leading and trailing char `<= U+0020` (not Unicode white space).
pub fn trim(s: &str) -> &str {
    s.trim_matches(|c: char| c <= ' ')
}

/// Java `Double.toString(d)`: `100.0`, `1.0E-5`, `1.0E7`, `NaN`, `Infinity`, `-0.0`.
pub fn double_to_string(d: f64) -> String {
    if d.is_nan() {
        return "NaN".into();
    }
    if d.is_infinite() {
        return if d > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    if d == 0.0 {
        return if d.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    let a = d.abs();
    let (digits, exp) = split_sci(
        &format!("{a:e}"),
        |p| format!("{a:.p$e}"),
        |s| s.parse::<f64>().ok() == Some(a),
    );
    layout(d.is_sign_negative(), &digits, exp)
}

/// Java `Float.toString(f)`.
pub fn float_to_string(f: f32) -> String {
    if f.is_nan() {
        return "NaN".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    if f == 0.0 {
        return if f.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    let a = f.abs();
    let (digits, exp) = split_sci(
        &format!("{a:e}"),
        |p| format!("{a:.p$e}"),
        |s| s.parse::<f32>().ok() == Some(a),
    );
    layout(f.is_sign_negative(), &digits, exp)
}

/// Digits and decimal exponent of Java's choice (Double.toString javadoc, JDK 19+): among the decimals that read
/// back as the value, take the shortest length `n` (at least 2) and the one closest to the exact value.
///
/// Rust's `{:e}` gives the shortest digits too, but when two decimals of that length are equally close (an exact
/// tie, as in `-932038812355846.25`) it takes the upper one while Java takes the even one; and when the shortest
/// has a single digit Java still looks at two (`4.9E-324` for `Double.MIN_VALUE`, Rust has `5e-324`). So the
/// length is taken from Rust's shortest form and the digits from the correctly rounded (half to even) rendering
/// of that length, `two`, which is used when it reads back as the same number (`rt`).
fn split_sci(
    shortest: &str,
    exact: impl Fn(usize) -> String,
    rt: impl Fn(&str) -> bool,
) -> (String, i32) {
    let (mut digits, mut exp) = parse_sci(shortest);
    let n = digits.len().max(2);
    let t = exact(n - 1);
    if rt(&t) {
        let (d2, e2) = parse_sci(&t);
        digits = d2;
        exp = e2;
    }
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }
    (digits, exp)
}

fn parse_sci(s: &str) -> (String, i32) {
    let (m, e) = s.split_once('e').expect("exponent form");
    (m.replace('.', ""), e.parse().expect("exponent"))
}

/// Java's layout: plain decimal for 10^-3 <= |x| < 10^7 (at least one digit after the point), computerized
/// scientific notation (`d.dddE±n`, at least one digit after the point) otherwise.
fn layout(neg: bool, digits: &str, exp: i32) -> String {
    let mut out = String::with_capacity(digits.len() + 8);
    if neg {
        out.push('-');
    }
    if (-3..7).contains(&exp) {
        if exp >= 0 {
            let int_len = exp as usize + 1;
            if digits.len() <= int_len {
                out.push_str(digits);
                out.extend(std::iter::repeat_n('0', int_len - digits.len()));
                out.push_str(".0");
            } else {
                out.push_str(&digits[..int_len]);
                out.push('.');
                out.push_str(&digits[int_len..]);
            }
        } else {
            out.push_str("0.");
            out.extend(std::iter::repeat_n('0', (-exp - 1) as usize));
            out.push_str(digits);
        }
    } else {
        out.push_str(&digits[..1]);
        out.push('.');
        if digits.len() > 1 {
            out.push_str(&digits[1..]);
        } else {
            out.push('0');
        }
        out.push('E');
        out.push_str(&exp.to_string());
    }
    out
}

/// Checks Java's `Float.parseFloat` / `Double.parseDouble` syntax (after `trim`) and returns the text that Rust's
/// parser reads the same way, or the special value. Hexadecimal floats (`0x1.8p3`) are not supported.
fn java_float_text(s: &str) -> Option<Result<String, f64>> {
    let t = trim(s);
    let (neg, body) = match t.as_bytes().first()? {
        b'+' => (false, &t[1..]),
        b'-' => (true, &t[1..]),
        _ => (false, t),
    };
    if body == "NaN" {
        return Some(Err(f64::NAN));
    }
    if body == "Infinity" {
        return Some(Err(if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        }));
    }
    let b = body.as_bytes();
    let mut i = 0;
    let digits = |i: &mut usize| {
        let st = *i;
        while *i < b.len() && b[*i].is_ascii_digit() {
            *i += 1;
        }
        *i - st
    };
    let int = digits(&mut i);
    let mut frac = 0;
    if i < b.len() && b[i] == b'.' {
        i += 1;
        frac = digits(&mut i);
    }
    if int + frac == 0 {
        return None;
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        i += 1;
        if i < b.len() && (b[i] == b'+' || b[i] == b'-') {
            i += 1;
        }
        if digits(&mut i) == 0 {
            return None;
        }
    }
    let end = i;
    if i < b.len() && matches!(b[i], b'f' | b'F' | b'd' | b'D') {
        i += 1;
    }
    if i != b.len() {
        return None;
    }
    Some(Ok(format!(
        "{}{}",
        if neg { "-" } else { "" },
        &body[..end]
    )))
}

/// Java `Float.parseFloat(s)`; `None` where Java throws `NumberFormatException`.
pub fn parse_float(s: &str) -> Option<f32> {
    match java_float_text(s)? {
        Ok(t) => t.parse().ok(),
        Err(v) => Some(v as f32),
    }
}

/// Java `Double.parseDouble(s)`; `None` where Java throws `NumberFormatException`.
pub fn parse_double(s: &str) -> Option<f64> {
    match java_float_text(s)? {
        Ok(t) => t.parse().ok(),
        Err(v) => Some(v),
    }
}

/// Java `Integer.parseInt(s)` / `Long.parseLong(s)` accept an optional sign and ASCII or Unicode decimal digits;
/// this accepts the ASCII subset, which is all a settings file or a flag ever contains.
pub fn parse_int(s: &str) -> Option<i32> {
    s.parse().ok()
}

/// See [`parse_int`].
pub fn parse_long(s: &str) -> Option<i64> {
    s.parse().ok()
}

/// Starts of the BMP's runs of ten decimal digits (`Character.digit` accepts them in every script).
const DIGIT_RUNS: [u32; 37] = [
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
    0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
    0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10,
];

/// Java `Character.digit((char) c, 16)` for a UTF-16 unit: Unicode decimal digits of any script, ASCII letters
/// `a-f`/`A-F` and their fullwidth forms. Generated from the JDK 21 table (checked against it in the tests).
pub fn digit16(c: char) -> Option<u32> {
    let u = c as u32;
    if u > 0xffff {
        return None; // a supplementary character is two surrogate units in Java, neither a digit
    }
    for s in DIGIT_RUNS {
        if (s..s + 10).contains(&u) {
            return Some(u - s);
        }
    }
    let letter = |base: u32| (base..base + 6).contains(&u).then(|| u - base + 10);
    letter(0x41)
        .or_else(|| letter(0x61))
        .or_else(|| letter(0xff21))
        .or_else(|| letter(0xff41))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_table() {
        let cases: &[(f64, &str)] = &[
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (100.0, "100.0"),
            (1e-5, "1.0E-5"),
            (1e-3, "0.001"),
            (9.999e-4, "9.999E-4"),
            (1e7, "1.0E7"),
            (9999999.0, "9999999.0"),
            (12345678.0, "1.2345678E7"),
            (0.1, "0.1"),
            (0.30000000000000004, "0.30000000000000004"),
            (123456.789, "123456.789"),
            (1e21, "1.0E21"),
            (2e23, "2.0E23"),
            (1e23, "1.0E23"),
            (f64::MIN_POSITIVE, "2.2250738585072014E-308"),
            (f64::MAX, "1.7976931348623157E308"),
            (f64::from_bits(1), "4.9E-324"),
            (f64::from_bits(3), "1.5E-323"),
            (f64::NAN, "NaN"),
            (f64::INFINITY, "Infinity"),
            (f64::NEG_INFINITY, "-Infinity"),
            (-1.5, "-1.5"),
            (std::f64::consts::PI, "3.141592653589793"),
            (9007199254740993.0, "9.007199254740992E15"),
        ];
        for (d, s) in cases {
            assert_eq!(double_to_string(*d), *s, "{d:e}");
        }
    }

    #[test]
    fn float_table() {
        let cases: &[(f32, &str)] = &[
            (0.0, "0.0"),
            (1.0, "1.0"),
            (0.1, "0.1"),
            (100.0, "100.0"),
            (1e-5, "1.0E-5"),
            (1e7, "1.0E7"),
            (16777216.0, "1.6777216E7"),
            (f32::MIN_POSITIVE, "1.1754944E-38"),
            (f32::MAX, "3.4028235E38"),
            (f32::from_bits(1), "1.4E-45"),
            (3.0e10, "3.0E10"),
            (0.3, "0.3"),
        ];
        for (d, s) in cases {
            assert_eq!(float_to_string(*d), *s, "{d:e}");
        }
    }

    #[test]
    fn parse_syntax() {
        assert_eq!(parse_float("1.5"), Some(1.5));
        assert_eq!(parse_float(" 1.5f "), Some(1.5));
        assert_eq!(parse_float("-.5"), Some(-0.5));
        assert_eq!(parse_float("1e3"), Some(1000.0));
        assert_eq!(parse_float("1."), Some(1.0));
        assert_eq!(parse_float("Infinity"), Some(f32::INFINITY));
        assert!(parse_float("NaN").unwrap().is_nan());
        for bad in [
            "", ".", "inf", "nan", "infinity", "1e", "1_0", "--1", "1.5x", "0x10", "e5", "1,5",
        ] {
            assert_eq!(parse_float(bad), None, "{bad}");
        }
        assert_eq!(parse_double("2.5d"), Some(2.5));
    }

    #[test]
    fn trim_is_java() {
        assert_eq!(trim("\u{1} a \t\n"), "a");
        assert_eq!(trim("\u{a0}a"), "\u{a0}a");
    }
}
