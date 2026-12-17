//! Java library behaviour that the Metal planner and tuner leak into persisted names, cache files and test inputs.
//!
//! * [`java_string_hash`]: `String.hashCode()`, the 31-polynomial over UTF-16 code units with wrapping `int`
//!   arithmetic. It names the expert-usage files ([`crate::expert_placement::stats_file`]) and keys the tuner's cache
//!   through `Metal.sourceHash`.
//! * [`JavaRandom`]: `java.util.Random` (48-bit LCG). The self-check's synthetic data and the random cases of
//!   `ExpertPlacementCheck` come from it, so the same seed gives the same inputs as in Java.
//! * [`fixed`]: `String.format("%.Nf", x)`: HALF_UP rounding of the shortest decimal that round-trips (what the
//!   `Formatter` does), not of the exact binary value as C's `printf` does.
//! * [`split_comma`], [`lines`]: `String.split(",")` (trailing empty strings removed) and `Files.readAllLines`
//!   (terminators `\n`, `\r`, `\r\n`).
//! * [`store_properties`]: `Properties.store` (the escapes of `saveConvert`), so a cache file written here reads back in
//!   Java and the other way round. The entry order is sorted here; Java writes its hash-table order.
//!
//! Port of the Java semantics that docs/30 §30.6 lists for `String.hashCode`; the Java classes are
//! `metal/ExpertPlacement.java`, `metal/MetalTuner.java` (`java.util.Properties`) and the tests' `java.util.Random`.

use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

/// `String.hashCode()` of the UTF-16 code units `units`.
pub fn string_hash_utf16(units: impl IntoIterator<Item = u16>) -> i32 {
    units.into_iter().fold(0i32, |h, u| h.wrapping_mul(31).wrapping_add(u as i32))
}

/// `String.hashCode()` of `s` (its UTF-16 code units, so an emoji counts as two).
pub fn java_string_hash(s: &str) -> i32 {
    string_hash_utf16(s.encode_utf16())
}

/// `Java String.length()`: the number of UTF-16 code units.
pub fn java_len(s: &str) -> usize {
    s.encode_utf16().count()
}

const MULTIPLIER: u64 = 0x5_DEEC_E66D;
const ADDEND: u64 = 0xB;
const MASK: u64 = (1u64 << 48) - 1;

/// `java.util.Random`: the same sequence for the same seed, as the JDK's generator produces it.
#[derive(Clone, Debug)]
pub struct JavaRandom {
    seed: u64,
}

impl JavaRandom {
    /// `new Random(seed)`.
    pub fn new(seed: i64) -> JavaRandom {
        JavaRandom { seed: (seed as u64 ^ MULTIPLIER) & MASK }
    }

    /// `next(bits)`: the top `bits` bits of the next 48-bit state, as an `int`.
    fn next(&mut self, bits: u32) -> i32 {
        self.seed = (self.seed.wrapping_mul(MULTIPLIER).wrapping_add(ADDEND)) & MASK;
        (self.seed >> (48 - bits)) as u32 as i32
    }

    /// `nextInt()`.
    pub fn next_int(&mut self) -> i32 {
        self.next(32)
    }

    /// `nextInt(bound)` for `bound > 0`.
    pub fn next_int_bound(&mut self, bound: i32) -> i32 {
        assert!(bound > 0, "bound must be positive");
        let mut r = self.next(31);
        let m = bound - 1;
        if bound & m == 0 {
            return ((bound as i64 * r as i64) >> 31) as i32;
        }
        let mut u = r;
        loop {
            r = u % bound;
            if u.wrapping_sub(r).wrapping_add(m) < 0 {
                u = self.next(31);
            } else {
                return r;
            }
        }
    }

    /// `nextLong()`.
    pub fn next_long(&mut self) -> i64 {
        ((self.next(32) as i64) << 32).wrapping_add(self.next(32) as i64)
    }

    /// `nextFloat()`: `next(24) / 2^24`, in [0, 1).
    pub fn next_float(&mut self) -> f32 {
        self.next(24) as f32 / (1u32 << 24) as f32
    }

    /// `nextDouble()`: 53 bits, in [0, 1).
    pub fn next_double(&mut self) -> f64 {
        let hi = (self.next(26) as i64) << 27;
        let lo = self.next(27) as i64;
        (hi + lo) as f64 * (1.0f64 / (1u64 << 53) as f64)
    }

    /// `nextBoolean()`.
    pub fn next_boolean(&mut self) -> bool {
        self.next(1) != 0
    }
}

/// `String.format("%.{prec}f", x)` for a double: the shortest round-trip digits, rounded HALF_UP at `prec` decimals.
/// `NaN` and the infinities print as Java does; `-0.0` keeps its sign.
pub fn fixed(x: f64, prec: usize) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    let neg = x.is_sign_negative();
    // `{:e}` is the shortest round-trip form: "2.675e0", "0e0"
    let sci = format!("{:e}", x.abs());
    let (mant, exp) = sci.split_once('e').expect("scientific form");
    let exp: i32 = exp.parse().expect("exponent");
    let mut digits: Vec<u8> = mant.bytes().filter(|b| b.is_ascii_digit()).map(|b| b - b'0').collect();
    // the value is 0.d0 d1 ... x 10^(exp+1): `point` digits lie before the decimal point
    let mut point = exp + 1;
    if point < 1 {
        let zeros = (1 - point) as usize;
        digits.splice(0..0, std::iter::repeat_n(0u8, zeros));
        point = 1;
    }
    let point = point as usize;
    // one digit past the last kept place decides the rounding
    if digits.len() < point + prec + 1 {
        digits.resize(point + prec + 1, 0);
    }
    let round_up = digits[point + prec] >= 5;
    digits.truncate(point + prec);
    if round_up {
        // add one unit in the last kept place, with carries
        let mut i = digits.len();
        loop {
            if i == 0 {
                digits.insert(0, 1);
                break;
            }
            i -= 1;
            if digits[i] == 9 {
                digits[i] = 0;
            } else {
                digits[i] += 1;
                break;
            }
        }
    }
    let int_len = digits.len() - prec;
    let int_part = &digits[..int_len];
    let frac_part = &digits[int_len..];
    let mut s = String::new();
    if neg {
        s.push('-');
    }
    let mut seen_nonzero = false;
    for (i, d) in int_part.iter().enumerate() {
        if *d != 0 || i + 1 == int_part.len() {
            seen_nonzero = true;
        }
        if seen_nonzero {
            s.push((b'0' + d) as char);
        }
    }
    if prec > 0 {
        s.push('.');
        for d in frac_part {
            s.push((b'0' + d) as char);
        }
    }
    s
}

/// `String.format("%.{prec}e", x)` for a float. `Formatter` widens a `Float` to `double` first, so the digits are those
/// of the double (`0.35f` is `0.3499999940395355`, which rounds to `3e-01`, not to `4e-01`), then rounded HALF_UP,
/// with the exponent's sign and at least two digits (`1.3e-07`).
pub fn sci_f32(x: f32, prec: usize) -> String {
    if !x.is_finite() {
        return if x.is_nan() { "NaN".into() } else if x > 0.0 { "Infinity".into() } else { "-Infinity".into() };
    }
    let neg = x.is_sign_negative();
    let repr = format!("{:e}", f64::from(x).abs());
    let (mant, exp) = repr.split_once('e').expect("scientific form");
    let mut exp: i32 = exp.parse().expect("exponent");
    let mut digits: Vec<u8> = mant.bytes().filter(|b| b.is_ascii_digit()).map(|b| b - b'0').collect();
    if x == 0.0 {
        exp = 0;
    }
    // one digit past the last kept place decides the rounding
    if digits.len() < prec + 2 {
        digits.resize(prec + 2, 0);
    }
    let round_up = digits[prec + 1] >= 5;
    digits.truncate(prec + 1);
    if round_up {
        let mut i = digits.len();
        loop {
            if i == 0 {
                digits.insert(0, 1);
                digits.truncate(prec + 1);
                exp += 1;
                break;
            }
            i -= 1;
            if digits[i] == 9 {
                digits[i] = 0;
            } else {
                digits[i] += 1;
                break;
            }
        }
    }
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    out.push((b'0' + digits[0]) as char);
    if prec > 0 {
        out.push('.');
        for d in &digits[1..] {
            out.push((b'0' + d) as char);
        }
    }
    out.push('e');
    out.push(if exp < 0 { '-' } else { '+' });
    out.push_str(&format!("{:02}", exp.abs()));
    out
}

/// `String.split(",")`: the pieces, with trailing empty pieces removed; a string without a comma is one piece
/// (even when it is empty).
pub fn split_comma(s: &str) -> Vec<&str> {
    if !s.contains(',') {
        return vec![s];
    }
    let mut parts: Vec<&str> = s.split(',').collect();
    while parts.last().is_some_and(|p| p.is_empty()) {
        parts.pop();
    }
    parts
}

/// `Files.readAllLines(..., UTF_8)`: the lines of `text`, with `\n`, `\r` or `\r\n` ending each; a last line without a
/// terminator counts, an empty last piece does not.
pub fn lines(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\n' => out.push(std::mem::take(&mut cur)),
            '\r' => {
                out.push(std::mem::take(&mut cur));
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
            }
            _ => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// `Properties.saveConvert`: the escaped form of one key (`is_key`) or value.
fn save_convert(s: &str, is_key: bool) -> String {
    let mut out = String::new();
    for (i, unit) in s.encode_utf16().enumerate() {
        if unit > 61 && unit < 127 {
            if unit == b'\\' as u16 {
                out.push_str("\\\\");
            } else {
                out.push(unit as u8 as char);
            }
            continue;
        }
        match unit {
            0x20 => {
                if i == 0 || is_key {
                    out.push_str("\\ ");
                } else {
                    out.push(' ');
                }
            }
            0x09 => out.push_str("\\t"),
            0x0a => out.push_str("\\n"),
            0x0d => out.push_str("\\r"),
            0x0c => out.push_str("\\f"),
            0x3d | 0x3a | 0x23 | 0x21 => {
                out.push('\\');
                out.push(unit as u8 as char);
            }
            0x21..=0x7e => out.push(unit as u8 as char),
            _ => out.push_str(&format!("\\u{unit:04X}")),
        }
    }
    out
}

/// `Date.toString()` in UTC: `Sun Dec 13 18:58:00 UTC 2026`.
fn date_line(secs: i64) -> String {
    const DAYS: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];
    const MONTHS: [&str; 12] = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // civil date of a day number (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    let wd = DAYS[days.rem_euclid(7) as usize];
    format!(
        "{wd} {} {d:02} {:02}:{:02}:{:02} UTC {y}",
        MONTHS[(m - 1) as usize],
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// `Properties.store(out, comment)`: `#comment`, `#<date>`, then `key=value` lines in key order.
pub fn store_properties(entries: &BTreeMap<String, String>, comment: &str) -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let mut out = format!("#{comment}\n#{}\n", date_line(secs));
    for (k, v) in entries {
        out.push_str(&save_convert(k, true));
        out.push('=');
        out.push_str(&save_convert(v, false));
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn string_hash_matches_java() {
        assert_eq!(java_string_hash("hello"), 99_162_322);
        assert_eq!(java_string_hash(""), 0);
        // a surrogate pair is two code units, so it hashes as the two units
        assert_eq!(java_string_hash("\u{1F600}"), string_hash_utf16([0xD83D, 0xDE00]));
        // wraps like Java's int
        assert_eq!(java_string_hash("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"), 0x2643_0372);
    }

    #[test]
    fn java_random_matches_the_jdk() {
        // new Random(42).nextInt() = -1170105035 (JDK 21)
        assert_eq!(JavaRandom::new(42).next_int(), -1_170_105_035);
        // new Random(42).nextInt(10) = 0 (first draw of next(31) is 1170105035... mod 10 path)
        let mut r = JavaRandom::new(42);
        assert_eq!(r.next_int_bound(10), 0);
        let mut r = JavaRandom::new(7);
        for _ in 0..1000 {
            let v = r.next_int_bound(37);
            assert!((0..37).contains(&v));
            let f = r.next_float();
            assert!((0.0..1.0).contains(&f));
            let d = r.next_double();
            assert!((0.0..1.0).contains(&d));
        }
    }

    #[test]
    fn fixed_rounds_half_up_on_the_shortest_digits() {
        assert_eq!(fixed(0.25, 1), "0.3"); // C printf gives 0.2
        assert_eq!(fixed(2.675, 2), "2.68"); // the binary value is 2.67499999..., Java says 2.68
        assert_eq!(fixed(1.5, 0), "2");
        assert_eq!(fixed(0.0, 1), "0.0");
        assert_eq!(fixed(-0.0, 1), "-0.0");
        assert_eq!(fixed(9.96, 1), "10.0");
        assert_eq!(fixed(0.04, 1), "0.0");
        assert_eq!(fixed(123_456.789, 0), "123457");
        assert_eq!(fixed(1e-7, 3), "0.000");
    }

    #[test]
    fn sci_rounds_half_up_like_java() {
        assert_eq!(sci_f32(1.25e-7, 1), "1.2e-07"); // verified against Java 21: the float widens to 1.2500000...e-7 as a double, then HALF_UP; tie-free here
        assert_eq!(sci_f32(3.0e12, 1), "3.0e+12");
        assert_eq!(sci_f32(0.0, 1), "0.0e+00");
        assert_eq!(sci_f32(9.96, 1), "1.0e+01");
        assert_eq!(sci_f32(-2.5e-3, 2), "-2.50e-03");
    }

    #[test]
    fn split_and_lines_follow_java() {
        assert_eq!(split_comma(""), vec![""]);
        assert_eq!(split_comma("1,,2,,"), vec!["1", "", "2"]);
        assert_eq!(split_comma(","), Vec::<&str>::new());
        assert_eq!(lines("a\r\nb\rc\n\nd"), vec!["a", "b", "c", "", "d"]);
        assert_eq!(lines("x\n"), vec!["x"]);
        assert!(lines("").is_empty());
    }

    #[test]
    fn store_escapes_like_java() {
        let mut m = BTreeMap::new();
        m.insert("a b=c".to_string(), "x y=z:w#!\\".to_string());
        m.insert("k".to_string(), " lead".to_string());
        m.insert("u".to_string(), "caf\u{e9}\u{1F600}".to_string());
        let text = store_properties(&m, "comment");
        let body: Vec<&str> = text.lines().skip(2).collect();
        assert_eq!(body[0], "a\\ b\\=c=x y\\=z\\:w\\#\\!\\\\");
        assert_eq!(body[1], "k=\\ lead");
        assert_eq!(body[2], "u=caf\\u00E9\\uD83D\\uDE00");
        assert!(text.starts_with("#comment\n#"));
    }
}
