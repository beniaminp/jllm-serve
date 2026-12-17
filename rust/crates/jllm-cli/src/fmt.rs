//! Java-compatible output formatting and line reading used by the commands.
//!
//! `String.format` `%.Nf` is HALF_UP over the shortest round-trip decimal: `jllm_metal::java::fixed` implements
//! exactly that, so the statistics and bench lines match Java on half-way values too.

use std::io::{self, BufRead};

use jllm_base::javafmt;
use jllm_engine::engine::Stats;

/// Java `String.format("%.Nf", x)`.
pub fn fixed(x: f64, prec: usize) -> String {
    jllm_metal::java::fixed(x, prec)
}

/// `Main.statsLine(Engine.Stats)`: the one-line summary of a completion.
pub fn stats_line(s: &Stats) -> String {
    let spec = if s.drafted_tokens == 0 {
        String::new()
    } else {
        format!(
            ", speculation accepted {} of {} drafted ({}%)",
            s.accepted_tokens,
            s.drafted_tokens,
            fixed(100.0 * s.accepted_tokens as f64 / s.drafted_tokens as f64, 0)
        )
    };
    format!(
        "{} prompt tok ({} cached), prefill {} ms, {} generated in {} ms = {} tok/s{}",
        s.prompt_tokens,
        s.cached_tokens,
        fixed(s.prefill_ms, 0),
        s.generated_tokens,
        fixed(s.decode_ms, 0),
        fixed(s.tok_per_sec(), 1),
        spec
    )
}

/// Java `String.trim()`.
pub fn java_trim(s: &str) -> &str {
    javafmt::trim(s)
}

/// Java `String.isBlank()` (a superset of `trim().is_empty()` for non-ASCII whitespace).
pub fn is_java_blank(s: &str) -> bool {
    s.chars().all(char::is_whitespace)
}

/// Java `BufferedReader.readLine()`: lines end at `\n`, `\r` or `\r\n`; valid UTF-8 is decoded with Java's
/// replacement rules. Returns `None` at end of stream with no bytes.
pub fn read_java_line(reader: &mut impl BufRead) -> io::Result<Option<String>> {
    let mut bytes = Vec::new();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if bytes.is_empty() {
                return Ok(None);
            }
            break;
        }
        let found = available.iter().position(|&b| b == b'\n' || b == b'\r');
        let (take, consume, delim) = match found {
            Some(i) => (i, i + 1, Some(available[i])),
            None => (available.len(), available.len(), None),
        };
        bytes.extend_from_slice(&available[..take]);
        reader.consume(consume);
        if let Some(d) = delim {
            if d == b'\r' {
                let next = reader.fill_buf()?;
                if next.first() == Some(&b'\n') {
                    reader.consume(1);
                }
            }
            break;
        }
    }
    Ok(Some(jllm_tokenizer::javatext::decode_utf8(&bytes)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn java_lines_and_formatting() {
        let input = b"a\nb\r\nc\rd";
        let mut r = input.as_slice();
        assert_eq!(read_java_line(&mut r).unwrap().as_deref(), Some("a"));
        assert_eq!(read_java_line(&mut r).unwrap().as_deref(), Some("b"));
        assert_eq!(read_java_line(&mut r).unwrap().as_deref(), Some("c"));
        assert_eq!(read_java_line(&mut r).unwrap().as_deref(), Some("d"));
        assert_eq!(read_java_line(&mut r).unwrap(), None);
        assert_eq!(fixed(2.5, 0), "3");
        assert_eq!(fixed(2.675, 2), "2.68");
        assert_eq!(is_java_blank(" \t\n"), true);
        assert_eq!(is_java_blank(" x "), false);
    }
}
