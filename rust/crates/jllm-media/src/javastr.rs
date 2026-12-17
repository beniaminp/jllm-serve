//! The `java.lang.String` and `Character` behaviours the transcriber and the transcript renderings depend on.
//! Rust's `char::is_whitespace` is the Unicode `White_Space` property, which is not Java's `Character.isWhitespace`
//! (Java excludes the no-break spaces and includes U+001C..U+001F), so `strip` and `isBlank` need their own test.

/// `Character.isWhitespace(int)`: space separators and line / paragraph separators except the no-break spaces, plus
/// the ASCII controls `\t \n \u000B \f \r` and `U+001C..U+001F`.
pub(crate) fn is_whitespace(c: char) -> bool {
    matches!(
        c,
        '\u{1C}'..='\u{1F}'
            | '\t'
            | '\n'
            | '\u{0B}'
            | '\u{0C}'
            | '\r'
            | ' '
            | '\u{1680}'
            | '\u{2000}'..='\u{2006}'
            | '\u{2008}'..='\u{200A}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{205F}'
            | '\u{3000}'
    )
}

/// `String.strip()`: removes leading and trailing `Character.isWhitespace` characters.
pub(crate) fn strip(s: &str) -> &str {
    s.trim_matches(is_whitespace)
}

/// `String.isBlank()`: empty or only white space in Java's sense.
pub(crate) fn is_blank(s: &str) -> bool {
    s.chars().all(is_whitespace)
}

/// `String.trim()`: removes every leading and trailing character up to U+0020.
pub(crate) fn trim(s: &str) -> &str {
    s.trim_matches(|c: char| c <= ' ')
}

/// `String.format("%0<width>d", v)` for a `long`: the sign first, then zeros up to `width` characters in all.
pub(crate) fn zero_pad(v: i64, width: usize) -> String {
    let digits = v.unsigned_abs().to_string();
    if v < 0 {
        let w = width.saturating_sub(1);
        format!("-{digits:0>w$}")
    } else {
        format!("{digits:0>width$}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whitespace_is_java_s() {
        assert!(is_whitespace('\u{1C}'));
        assert!(is_whitespace('\u{3000}'));
        assert!(!is_whitespace('\u{A0}'), "no-break space is not Java whitespace");
        assert!(!is_whitespace('\u{85}'), "NEL is a control, not whitespace, for Java");
        assert_eq!(strip("\u{2007}x \u{A0}"), "\u{2007}x \u{A0}", "no-break spaces stay");
        assert_eq!(strip("  a b\t"), "a b");
        assert!(is_blank(" \u{1F}\n"));
        assert!(!is_blank("\u{A0}"));
    }

    #[test]
    fn zero_pad_matches_java_formatter() {
        assert_eq!(zero_pad(5, 2), "05");
        assert_eq!(zero_pad(123, 2), "123");
        assert_eq!(zero_pad(-5, 2), "-5");
        assert_eq!(zero_pad(-5, 3), "-05");
        assert_eq!(zero_pad(-500, 3), "-500");
        assert_eq!(zero_pad(7, 3), "007");
    }
}
