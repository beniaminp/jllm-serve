//! Java's `.properties` format, as `java.util.Properties.load(Reader)` reads it (JDK 21).
//!
//! * lines end at `\n`, `\r` or `\r\n`; leading white space (space, tab, form feed) is dropped;
//! * a line whose first character is `#` or `!` is a comment (a trailing backslash does not continue it);
//! * a line ending in an odd number of backslashes continues on the next line, whose leading white space is
//!   dropped; a blank line after a continuation ends the entry;
//! * the key ends at the first unescaped `=`, `:` or white space; white space around the separator, and one `=`
//!   or `:` after it, are skipped; the value is the rest of the logical line (trailing white space is kept);
//! * escapes in key and value: `\t \r \n \f`, `\uXXXX`; any other `\c` is `c`.
//!
//! A later duplicate key replaces the earlier one. Lone UTF-16 surrogates from `\uD800` escapes become U+FFFD
//! (a valid pair becomes one character).

use crate::error::{Error, Result};
use std::collections::BTreeMap;

/// Parses `text` into key/value pairs in file order (duplicates included: the caller keeps the last).
pub fn parse_pairs(text: &str) -> Result<Vec<(String, String)>> {
    let chars: Vec<char> = text.chars().collect();
    let mut reader = LineReader {
        chars: &chars,
        off: 0,
    };
    let mut out = Vec::new();
    while let Some(line) = reader.read_line() {
        out.push(split_line(&line)?);
    }
    Ok(out)
}

/// `Properties.load`: the map of keys to values (sorted, as `stringPropertyNames` callers sort anyway).
pub fn parse(text: &str) -> Result<BTreeMap<String, String>> {
    Ok(parse_pairs(text)?.into_iter().collect())
}

struct LineReader<'a> {
    chars: &'a [char],
    off: usize,
}

impl LineReader<'_> {
    /// A faithful port of `Properties.LineReader.readLine`, including its state flags.
    fn read_line(&mut self) -> Option<Vec<char>> {
        let mut buf: Vec<char> = Vec::new();
        let mut skip_white = true;
        let mut is_comment = false;
        let mut is_new_line = true;
        let mut appended_line_begin = false;
        let mut preceding_backslash = false;
        let mut skip_lf = false;
        loop {
            let Some(&c) = self.chars.get(self.off) else {
                if buf.is_empty() || is_comment {
                    return None;
                }
                if preceding_backslash {
                    buf.pop();
                }
                return Some(buf);
            };
            self.off += 1;
            if skip_lf {
                skip_lf = false;
                if c == '\n' {
                    continue;
                }
            }
            if skip_white {
                if c == ' ' || c == '\t' || c == '\u{c}' {
                    continue;
                }
                if !appended_line_begin && (c == '\r' || c == '\n') {
                    continue;
                }
                skip_white = false;
                appended_line_begin = false;
            }
            if is_new_line {
                is_new_line = false;
                if c == '#' || c == '!' {
                    is_comment = true;
                    continue;
                }
            }
            if c != '\n' && c != '\r' {
                buf.push(c);
                preceding_backslash = if c == '\\' {
                    !preceding_backslash
                } else {
                    false
                };
            } else {
                if is_comment || buf.is_empty() {
                    is_comment = false;
                    is_new_line = true;
                    skip_white = true;
                    buf.clear();
                    continue;
                }
                if self.off >= self.chars.len() {
                    if preceding_backslash {
                        buf.pop();
                    }
                    return Some(buf);
                }
                if preceding_backslash {
                    buf.pop(); // the backslash at the end of the line is not part of it
                    skip_white = true;
                    appended_line_begin = true;
                    preceding_backslash = false;
                    if c == '\r' {
                        skip_lf = true;
                    }
                } else {
                    return Some(buf);
                }
            }
        }
    }
}

fn split_line(line: &[char]) -> Result<(String, String)> {
    let limit = line.len();
    let mut key_len = 0;
    let mut value_start = limit;
    let mut has_sep = false;
    let mut preceding_backslash = false;
    while key_len < limit {
        let c = line[key_len];
        if (c == '=' || c == ':') && !preceding_backslash {
            value_start = key_len + 1;
            has_sep = true;
            break;
        } else if (c == ' ' || c == '\t' || c == '\u{c}') && !preceding_backslash {
            value_start = key_len + 1;
            break;
        }
        preceding_backslash = if c == '\\' {
            !preceding_backslash
        } else {
            false
        };
        key_len += 1;
    }
    while value_start < limit {
        let c = line[value_start];
        if c != ' ' && c != '\t' && c != '\u{c}' {
            if !has_sep && (c == '=' || c == ':') {
                has_sep = true;
            } else {
                break;
            }
        }
        value_start += 1;
    }
    Ok((
        load_convert(&line[..key_len])?,
        load_convert(&line[value_start..])?,
    ))
}

fn load_convert(s: &[char]) -> Result<String> {
    let malformed = || Error::invalid("Malformed \\uxxxx encoding.");
    let mut out: Vec<u16> = Vec::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        let c = s[i];
        i += 1;
        if c != '\\' {
            let mut b = [0u16; 2];
            out.extend_from_slice(c.encode_utf16(&mut b));
            continue;
        }
        // a trailing lone backslash cannot reach here (the line reader drops it); be safe anyway
        let Some(&e) = s.get(i) else { break };
        i += 1;
        if e == 'u' {
            if i + 4 > s.len() {
                return Err(malformed());
            }
            let mut v = 0u32;
            for _ in 0..4 {
                v = (v << 4) | s[i].to_digit(16).ok_or_else(malformed)?;
                i += 1;
            }
            out.push(v as u16);
        } else {
            let r = match e {
                't' => '\t',
                'r' => '\r',
                'n' => '\n',
                'f' => '\u{c}',
                o => o,
            };
            let mut b = [0u16; 2];
            out.extend_from_slice(r.encode_utf16(&mut b));
        }
    }
    Ok(String::from_utf16_lossy(&out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(text: &str) -> Vec<(String, String)> {
        parse_pairs(text).unwrap()
    }

    fn kv(k: &str, v: &str) -> (String, String) {
        (k.to_string(), v.to_string())
    }

    #[test]
    fn separators() {
        assert_eq!(
            p("a=b\nc:d\ne f\ng = h\ni : j\nk\t=\tl"),
            [
                kv("a", "b"),
                kv("c", "d"),
                kv("e", "f"),
                kv("g", "h"),
                kv("i", "j"),
                kv("k", "l")
            ]
        );
        assert_eq!(
            p("novalue\nempty=\nempty2 = "),
            [kv("novalue", ""), kv("empty", ""), kv("empty2", "")]
        );
        // only one '=' after white space is a separator; the second belongs to the value
        assert_eq!(p("a==b\na  :=b"), [kv("a", "=b"), kv("a", "=b")]);
        // the value keeps trailing white space and inner separators
        assert_eq!(p("url=http://x:80/a=b  "), [kv("url", "http://x:80/a=b  ")]);
    }

    #[test]
    fn comments_and_blank_lines() {
        assert_eq!(
            p("# c\n! d\n\n   \n  # indented\na=1 # not a comment\n"),
            [kv("a", "1 # not a comment")]
        );
        // a comment ending in a backslash does not swallow the next line
        assert_eq!(p("# c \\\na=1"), [kv("a", "1")]);
    }

    #[test]
    fn continuation() {
        assert_eq!(
            p("a=b\\\n    c\\\r\n  d\ne=f"),
            [kv("a", "bcd"), kv("e", "f")]
        );
        // an even number of backslashes is an escaped backslash, not a continuation
        assert_eq!(p("a=b\\\\\nc=d"), [kv("a", "b\\"), kv("c", "d")]);
        // a blank line after a continuation ends the entry
        assert_eq!(p("a=b\\\n\nc=d"), [kv("a", "b"), kv("c", "d")]);
        // a backslash at end of file is dropped
        assert_eq!(p("a=b\\"), [kv("a", "b")]);
    }

    #[test]
    fn line_endings() {
        assert_eq!(
            p("a=1\r\nb=2\rc=3\n"),
            [kv("a", "1"), kv("b", "2"), kv("c", "3")]
        );
    }

    #[test]
    fn escapes() {
        assert_eq!(p(r"a\ b=c\td\nA\x\\"), [kv("a b", "c\td\nAx\\")]);
        assert_eq!(p(r"a\=b=c\:d"), [kv("a=b", "c:d")]);
        assert_eq!(p("k=\\u00e9\\uD83D\\uDE00 é"), [kv("k", "é\u{1F600} é")]);
        assert_eq!(p(r"k=\ud800"), [kv("k", "\u{fffd}")]);
        assert!(parse_pairs(r"k=\u12").is_err());
        assert!(parse_pairs(r"k=\u12G4").is_err());
        assert_eq!(
            parse_pairs(r"k=\u12").unwrap_err().to_string(),
            "Malformed \\uxxxx encoding."
        );
    }

    #[test]
    fn duplicates_last_wins() {
        let m = parse("a=1\nb=2\na=3").unwrap();
        assert_eq!(m["a"], "3");
        assert_eq!(m.len(), 2);
    }
}
