//! `java.util.regex` (compiled with `UNICODE_CHARACTER_CLASS`) on top of `fancy-regex`.
//!
//! The pre-tokenizer patterns of `tokenizer.json` files and of llama.cpp are written for Rust's `onig` / C++, and
//! the Java engine runs them through `java.util.regex`. Everything they use is common to both flavours (`\p{L}`,
//! `[^\r\n\p{L}\p{N}]?`, `\s+(?!\S)`, `&&` in classes, `\z`) except the points this module translates:
//!
//! * `(?i:...)` and an inline `(?i)`: Java's case-insensitive matching is **ASCII only** unless `UNICODE_CASE` is set
//!   (it is not), while the `regex` crate folds Unicode (`'ſ` would match `'s`, the Kelvin sign `K`). Each ASCII letter
//!   under the flag is therefore written as the class `[xX]`, in classes as both cases (ranges `a-z` also get `A-Z`).
//! * `\uXXXX` becomes `\x{XXXX}`; `\Q...\E` is quoted.
//!
//! What the translation does not cover (`\h`, `\R`, possessive quantifiers, named Java classes such as
//! `\p{javaLowerCase}`) is rejected with an error naming the pattern, rather than matching differently.
//!
//! Java and fancy-regex agree on the matching strategy that matters here: alternatives are tried left to right,
//! quantifiers are greedy and backtrack, lookahead is zero width. `\s` is Unicode `White_Space`, `\w` is
//! Alphabetic + Mark + Nd + Pc + Join_Control, `\d` is Nd in both.

use fancy_regex::{Regex, RegexBuilder};
use jllm_base::{Error, Result};

/// A compiled pattern with Java semantics.
pub struct JavaRegex {
    re: Regex,
    source: String,
}

impl std::fmt::Debug for JavaRegex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "JavaRegex({:?})", self.source)
    }
}

impl JavaRegex {
    /// Compiles `java_source` as `Pattern.compile(java_source, Pattern.UNICODE_CHARACTER_CLASS)` would.
    pub fn new(java_source: &str) -> Result<JavaRegex> {
        let translated = translate(java_source)?;
        let re = RegexBuilder::new(&translated)
            // a long run of white space with `\s+(?!\S)` must not hit a backtracking limit Java does not have
            .backtrack_limit(usize::MAX / 4)
            .delegate_size_limit(256 << 20)
            .delegate_dfa_size_limit(256 << 20)
            .build()
            .map_err(|e| Error::invalid(format!("cannot compile regex {java_source:?}: {e}")))?;
        Ok(JavaRegex {
            re,
            source: java_source.to_string(),
        })
    }

    /// `Pattern.compile(Pattern.quote(literal))`.
    pub fn literal(literal: &str) -> JavaRegex {
        JavaRegex::new(&format!("\\Q{literal}\\E")).expect("a quoted literal always compiles")
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    /// The `Matcher.find()` loop: successive non-overlapping matches as byte ranges (empty matches included; the
    /// callers skip them, as Java's `split` does).
    pub fn find_iter<'a>(&'a self, s: &'a str) -> impl Iterator<Item = (usize, usize)> + 'a {
        self.re.find_iter(s).map_while(|m| m.ok().map(|m| (m.start(), m.end())))
    }

    /// Whether the pattern matches somewhere in `s`.
    pub fn is_match(&self, s: &str) -> bool {
        self.re.is_match(s).unwrap_or(false)
    }

    /// `Matcher.replaceAll(Matcher.quoteReplacement(replacement))`: every non-empty or empty match replaced by the
    /// literal text.
    pub fn replace_all_literal(&self, s: &str, replacement: &str) -> String {
        let mut out = String::with_capacity(s.len());
        let mut last = 0;
        for (a, b) in self.find_iter(s) {
            out.push_str(&s[last..a]);
            out.push_str(replacement);
            last = b;
        }
        out.push_str(&s[last..]);
        out
    }
}

/// Java source to the syntax `fancy-regex` takes, see the module comment.
pub fn translate(src: &str) -> Result<String> {
    let chars: Vec<char> = src.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(src.len() + 16);
    // case-insensitivity of the enclosing groups, innermost last
    let mut ci_stack: Vec<bool> = Vec::new();
    let mut ci = false;
    let mut i = 0;
    let bad = |what: &str| Error::invalid(format!("unsupported Java regex construct ({what}) in {src:?}"));
    while i < n {
        let c = chars[i];
        match c {
            '\\' => {
                i += 1;
                if i >= n {
                    return Err(bad("trailing backslash"));
                }
                let e = chars[i];
                match e {
                    'Q' => {
                        // \Q ... \E
                        i += 1;
                        let start = i;
                        while i < n && !(chars[i] == '\\' && i + 1 < n && chars[i + 1] == 'E') {
                            i += 1;
                        }
                        for &q in &chars[start..i] {
                            push_literal(&mut out, q, ci);
                        }
                        i += 2; // past \E (or the end)
                        continue;
                    }
                    'u' => {
                        let hex: String = chars[i + 1..(i + 5).min(n)].iter().collect();
                        if hex.len() != 4 || u32::from_str_radix(&hex, 16).is_err() {
                            return Err(bad("\\u escape"));
                        }
                        out.push_str(&format!("\\x{{{hex}}}"));
                        i += 5;
                        continue;
                    }
                    'p' | 'P' => {
                        out.push('\\');
                        out.push(e);
                        i += 1;
                        if i < n && chars[i] == '{' {
                            while i < n && chars[i] != '}' {
                                out.push(chars[i]);
                                i += 1;
                            }
                            if i < n {
                                out.push('}');
                                i += 1;
                            }
                        } else if i < n {
                            out.push(chars[i]);
                            i += 1;
                        }
                        continue;
                    }
                    'h' | 'H' | 'R' | 'X' | 'G' | 'Z' | 'k' | 'e' | 'c' | '0' => return Err(bad(&format!("\\{e}"))),
                    _ => {
                        out.push('\\');
                        out.push(e);
                        i += 1;
                        continue;
                    }
                }
            }
            '[' => {
                i = copy_class(&chars, i, ci, &mut out)?;
                continue;
            }
            '(' => {
                ci_stack.push(ci);
                if i + 1 < n && chars[i + 1] == '?' {
                    // (?:  (?=  (?!  (?<=  (?<!  (?>  (?<name>  (?i:  (?i)
                    let rest: String = chars[i + 2..(i + 5).min(n)].iter().collect();
                    if rest.starts_with("i:") {
                        ci = true;
                        out.push_str("(?:");
                        i += 4;
                        continue;
                    }
                    if rest.starts_with("i)") {
                        // applies to the rest of the enclosing group
                        ci_stack.pop();
                        ci = true;
                        i += 4;
                        continue;
                    }
                    let flag_char = chars.get(i + 2).copied().unwrap_or(' ');
                    if flag_char.is_ascii_alphabetic() && !rest.starts_with("<") || rest.starts_with('-') {
                        return Err(bad("inline flags other than (?i)"));
                    }
                }
                out.push('(');
                i += 1;
            }
            ')' => {
                ci = ci_stack.pop().unwrap_or(false);
                out.push(')');
                i += 1;
            }
            '+' | '*' | '?' | '}' => {
                out.push(c);
                i += 1;
                // a possessive quantifier (`a*+`) is a different thing in Java; none of the known patterns has one
                if i < n && chars[i] == '+' && c != '(' {
                    return Err(bad("possessive quantifier"));
                }
            }
            _ if ci && c.is_ascii_alphabetic() => {
                push_literal(&mut out, c, true);
                i += 1;
            }
            _ => {
                out.push(c);
                i += 1;
            }
        }
    }
    Ok(out)
}

fn push_literal(out: &mut String, c: char, ci: bool) {
    if ci && c.is_ascii_alphabetic() {
        out.push('[');
        out.push(c.to_ascii_lowercase());
        out.push(c.to_ascii_uppercase());
        out.push(']');
    } else if "\\.+*?()|[]{}^$#&-~".contains(c) {
        // only the metacharacters: `\<` and `\>` are word boundaries in the regex crate
        out.push('\\');
        out.push(c);
    } else {
        out.push(c);
    }
}

/// Copies the character class starting at `chars[start] == '['`; returns the index after its closing `]`.
fn copy_class(chars: &[char], start: usize, ci: bool, out: &mut String) -> Result<usize> {
    let n = chars.len();
    let mut i = start + 1;
    out.push('[');
    if i < n && chars[i] == '^' {
        out.push('^');
        i += 1;
    }
    // Java accepts a `]` right after `[` or `[^` as a literal? No: it is an error there; so no special case.
    while i < n {
        let c = chars[i];
        match c {
            ']' => {
                out.push(']');
                return Ok(i + 1);
            }
            '[' => {
                i = copy_class(chars, i, ci, out)?;
            }
            '\\' => {
                // escapes inside a class are copied as they are (\p{..} whole, \uXXXX translated)
                let e = chars.get(i + 1).copied().ok_or_else(|| Error::invalid("trailing backslash in class"))?;
                match e {
                    'u' => {
                        let hex: String = chars[i + 2..(i + 6).min(n)].iter().collect();
                        out.push_str(&format!("\\x{{{hex}}}"));
                        i += 6;
                    }
                    'p' | 'P' if chars.get(i + 2) == Some(&'{') => {
                        out.push('\\');
                        out.push(e);
                        i += 2;
                        while i < n && chars[i] != '}' {
                            out.push(chars[i]);
                            i += 1;
                        }
                        out.push('}');
                        i += 1;
                    }
                    _ => {
                        out.push('\\');
                        out.push(e);
                        i += 2;
                    }
                }
            }
            '&' if chars.get(i + 1) == Some(&'&') => {
                out.push_str("&&");
                i += 2;
            }
            _ if ci && c.is_ascii_alphabetic() => {
                // x or a range x-y
                if chars.get(i + 1) == Some(&'-') && chars.get(i + 2).is_some_and(|d| d.is_ascii_alphabetic()) {
                    let d = chars[i + 2];
                    out.push_str(&format!("{c}-{d}"));
                    if c.is_ascii_lowercase() == d.is_ascii_lowercase() {
                        let (a, b) = if c.is_ascii_lowercase() {
                            (c.to_ascii_uppercase(), d.to_ascii_uppercase())
                        } else {
                            (c.to_ascii_lowercase(), d.to_ascii_lowercase())
                        };
                        out.push_str(&format!("{a}-{b}"));
                    }
                    i += 3;
                } else {
                    out.push(c.to_ascii_lowercase());
                    out.push(c.to_ascii_uppercase());
                    i += 1;
                }
            }
            _ => {
                out.push(c);
                i += 1;
            }
        }
    }
    Err(Error::invalid("unclosed character class"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(re: &str, s: &str) -> Vec<String> {
        let r = JavaRegex::new(re).unwrap();
        r.find_iter(s).map(|(a, b)| s[a..b].to_string()).collect()
    }

    #[test]
    fn case_insensitive_is_ascii_only() {
        let re = "(?i:'s|'t|'re)";
        assert_eq!(pieces(re, "it'S 'RE 'ſ"), vec!["'S", "'RE"]);
        // a letter outside the group is case sensitive again
        assert_eq!(pieces("(?i:a)b", "Ab AB"), vec!["Ab"]);
    }

    #[test]
    fn lookahead_whitespace() {
        // `\s+(?!\S)` leaves the last space of a run in front of a word to the next piece
        assert_eq!(pieces("\\s+(?!\\S)|\\s+", "a   b"), vec!["  ", " "]);
    }

    #[test]
    fn unicode_classes() {
        assert_eq!(pieces("\\p{L}+", "héllo wörld 你好"), vec!["héllo", "wörld", "你好"]);
        assert_eq!(pieces("[\\p{L}&&[^a-z]]+", "abcÀÉdef"), vec!["ÀÉ"]);
        assert_eq!(pieces("\\s+", "a\u{3000}\u{a0}b"), vec!["\u{3000}\u{a0}"]);
    }

    #[test]
    fn quote_and_escapes() {
        assert_eq!(pieces("\\Q<|a|>\\E", "x<|a|>y"), vec!["<|a|>"]);
        assert_eq!(pieces("\\u200C+", "a\u{200c}\u{200c}b"), vec!["\u{200c}\u{200c}"]);
        assert!(JavaRegex::new("\\h").is_err());
    }
}
