//! Port of `audio/NumberWords.java`: English number names as the Python library `inflect` writes them (what OuteTTS's
//! text front end uses): "one hundred and one", "one thousand, two hundred and thirty-four", "one thousand and ten",
//! "three point one four". Groups of three digits ("thousand", "million", ...) are joined with ", ", except that a last
//! group below 100 follows with " and "; "and" also follows "hundred" inside a group.

#![forbid(unsafe_code)]

const ONES: [&str; 20] = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
    "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
];
const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
const MAGNITUDES: [&str; 12] = [
    "", "thousand", "million", "billion", "trillion", "quadrillion", "quintillion", "sextillion", "septillion",
    "octillion", "nonillion", "decillion",
];

/// `NumberWords.of`: the words of a non-negative decimal literal such as "42" or "3.14".
pub fn of(number: &str) -> String {
    let dot = number.find('.');
    let whole = match dot {
        Some(i) => &number[..i],
        None => number,
    };
    let mut sb = integer(whole);
    if let Some(i) = dot {
        sb.push_str(" point");
        for c in number[i + 1..].chars() {
            let d = (c as u32).wrapping_sub('0' as u32) as usize;
            sb.push(' ');
            sb.push_str(ONES.get(d).copied().unwrap_or("zero"));
        }
    }
    sb
}

/// `NumberWords.integer`: the words of a string of digits.
pub fn integer(digits: &str) -> String {
    // Java: digits.replaceFirst("^0+(?=.)", "")
    let trimmed = digits.trim_start_matches('0');
    let d = if trimmed.is_empty() { "0" } else { trimmed };
    if d.len() > 36 {
        // beyond decillions: read the digits one by one
        let mut sb = String::new();
        for c in d.chars() {
            let x = (c as u32).wrapping_sub('0' as u32) as usize;
            if !sb.is_empty() {
                sb.push(' ');
            }
            sb.push_str(ONES.get(x).copied().unwrap_or("zero"));
        }
        return sb;
    }
    if d.chars().all(|c| c == '0') {
        return "zero".to_string();
    }
    let groups = d.len().div_ceil(3);
    let mut g = vec![0u32; groups];
    // groups of three from the right; parse by hand rather than an integer type (36 digits fit u128, but this is the
    // BigInteger divideAndRemainder loop of Java translated directly)
    for (i, chunk) in d.as_bytes().rchunks(3).enumerate() {
        let mut v = 0u32;
        for &b in chunk {
            v = v * 10 + u32::from(b - b'0');
        }
        g[i] = v;
    }
    let mut sb = String::new();
    let mut any = false;
    for i in (0..groups).rev() {
        if g[i] == 0 {
            continue;
        }
        let chunk = three(g[i]);
        if any {
            sb.push_str(if i == 0 && g[0] < 100 { " and " } else { ", " });
        }
        sb.push_str(&chunk);
        if i > 0 {
            sb.push(' ');
            sb.push_str(MAGNITUDES[i]);
        }
        any = true;
    }
    sb
}

/// 1..999 as "x hundred and y".
fn three(v: u32) -> String {
    let mut sb = String::new();
    let h = v / 100;
    let r = v % 100;
    if h > 0 {
        sb.push_str(ONES[h as usize]);
        sb.push_str(" hundred");
        if r > 0 {
            sb.push_str(" and ");
        }
    }
    if r > 0 {
        if r < 20 {
            sb.push_str(ONES[r as usize]);
        } else {
            sb.push_str(TENS[(r / 10) as usize]);
            if !r.is_multiple_of(10) {
                sb.push('-');
                sb.push_str(ONES[(r % 10) as usize]);
            }
        }
    }
    sb
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn examples() {
        assert_eq!(of("0"), "zero");
        assert_eq!(of("42"), "forty-two");
        assert_eq!(of("101"), "one hundred and one");
        assert_eq!(of("1234"), "one thousand, two hundred and thirty-four");
        assert_eq!(of("1010"), "one thousand and ten");
        assert_eq!(of("3.14"), "three point one four");
        assert_eq!(of("00012"), "twelve");
    }
}
