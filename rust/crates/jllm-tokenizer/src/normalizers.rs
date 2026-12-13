//! Port of `tokenizer/Normalizers.java`: the `normalizer` stage of a tokenizer.json as a composed string function.
//!
//! Supported: `Sequence`, `NFC` / `NFD` / `NFKC` / `NFKD`, `Lowercase`, `StripAccents`, `Nmt`, `Precompiled`,
//! `BertNormalizer`, `Prepend`, `Strip`, `Replace`. Anything else fails loudly.

use crate::jregex::JavaRegex;
use crate::jsonx::{as_obj, opt_str};
use base64::Engine;
use jllm_base::{Error, Result, Value};
use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::UnicodeNormalization;
use unicode_segmentation::UnicodeSegmentation;

enum Op {
    Nfc,
    Nfd,
    Nfkc,
    Nfkd,
    Lowercase,
    StripAccents,
    Nmt,
    Precompiled(Precompiled),
    Bert { clean: bool, chinese: bool, strip: bool, lower: bool },
    Prepend(String),
    Strip { left: bool, right: bool },
    ReplaceLiteral { literal: String, content: String },
    ReplaceRegex { re: JavaRegex, content: String },
}

/// A composed normalizer.
pub struct Normalizer {
    ops: Vec<Op>,
}

impl Normalizer {
    /// The composed normalizer, or `None` when the tokenizer has none.
    pub fn build(node: Option<&Value>) -> Result<Option<Normalizer>> {
        let Some(node) = node else { return Ok(None) };
        let mut ops = Vec::new();
        collect(node, &mut ops)?;
        if ops.is_empty() {
            return Ok(None);
        }
        Ok(Some(Normalizer { ops }))
    }

    pub fn apply(&self, text: &str) -> String {
        let mut s = text.to_string();
        for op in &self.ops {
            s = op.apply(&s);
        }
        s
    }
}

fn collect(node: &Value, ops: &mut Vec<Op>) -> Result<()> {
    let ty = node.str("type", "");
    match ty {
        "Sequence" => {
            if let Some(children) = crate::jsonx::list(node, "normalizers") {
                for c in children {
                    // a child that is no object has type "" and is rejected below, as in Java
                    collect(as_obj(c).unwrap_or(&Value::Null), ops)?;
                }
            }
        }
        "NFC" => ops.push(Op::Nfc),
        "NFD" => ops.push(Op::Nfd),
        "NFKC" => ops.push(Op::Nfkc),
        "NFKD" => ops.push(Op::Nfkd),
        "Lowercase" => ops.push(Op::Lowercase),
        // all marks; the reference does not decompose first
        "StripAccents" => ops.push(Op::StripAccents),
        "Nmt" => ops.push(Op::Nmt),
        "Precompiled" => ops.push(Op::Precompiled(Precompiled::of(opt_str(node, "precompiled_charsmap"))?)),
        "BertNormalizer" => {
            let clean = node.bool("clean_text", true);
            let chinese = node.bool("handle_chinese_chars", true);
            let lower = node.bool("lowercase", true);
            // strip_accents: null means "follow lowercase"
            let strip = match node.get("strip_accents") {
                Some(Value::Bool(b)) => *b,
                _ => lower,
            };
            ops.push(Op::Bert { clean, chinese, strip, lower });
        }
        // HF prepends to non-empty text only
        "Prepend" => ops.push(Op::Prepend(node.str("prepend", "").to_string())),
        // Rust str::trim_start / trim_end: the Unicode White_Space property
        "Strip" => ops.push(Op::Strip {
            left: node.bool("strip_left", true),
            right: node.bool("strip_right", true),
        }),
        "Replace" => {
            let pat = crate::jsonx::obj(node, "pattern");
            let content = node.str("content", "").to_string();
            if let Some(literal) = pat.and_then(|p| opt_str(p, "String")) {
                ops.push(Op::ReplaceLiteral { literal: literal.to_string(), content });
            } else {
                let Some(regex) = pat.and_then(|p| opt_str(p, "Regex")) else {
                    return Err(Error::invalid("Replace normalizer has no String/Regex pattern"));
                };
                ops.push(Op::ReplaceRegex { re: JavaRegex::new(regex)?, content });
            }
        }
        other => return Err(Error::invalid(format!("unsupported normalizer type: {other}"))),
    }
    Ok(())
}

impl Op {
    fn apply(&self, s: &str) -> String {
        match self {
            Op::Nfc => s.nfc().collect(),
            Op::Nfd => s.nfd().collect(),
            Op::Nfkc => s.nfkc().collect(),
            Op::Nfkd => s.nfkd().collect(),
            Op::Lowercase => lowercase(s),
            Op::StripAccents => remove_marks(s, false),
            Op::Nmt => nmt(s),
            Op::Precompiled(p) => p.apply(s),
            Op::Bert { clean, chinese, strip, lower } => bert(s, *clean, *chinese, *strip, *lower),
            Op::Prepend(p) => {
                if s.is_empty() {
                    String::new()
                } else {
                    format!("{p}{s}")
                }
            }
            Op::Strip { left, right } => {
                let mut t = s;
                if *left {
                    t = t.trim_start_matches(char::is_whitespace);
                }
                if *right {
                    t = t.trim_end_matches(char::is_whitespace);
                }
                t.to_string()
            }
            Op::ReplaceLiteral { literal, content } => s.replace(literal.as_str(), content),
            Op::ReplaceRegex { re, content } => re.replace_all_literal(s, content),
        }
    }
}

/// Hugging Face's `Lowercase`: every code point on its own through the full Unicode lowercase mapping (Rust
/// `char::to_lowercase`), so a final capital sigma becomes `σ`, not the context-dependent `ς` of `String.toLowerCase`.
pub fn lowercase(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        out.extend(c.to_lowercase());
    }
    out
}

/// Drops combining marks: all of General_Category M, or only Mn (nonspacing) when `nonspacing_only`.
pub fn remove_marks(s: &str, nonspacing_only: bool) -> String {
    s.chars()
        .filter(|&c| {
            let t = get_general_category(c);
            let mark = t == GeneralCategory::NonspacingMark
                || (!nonspacing_only
                    && (t == GeneralCategory::SpacingMark || t == GeneralCategory::EnclosingMark));
            !mark
        })
        .collect()
}

/// SentencePiece's NMT normalization: drop some control characters, turn others and odd spaces into a space.
pub fn nmt(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        let u = c as u32;
        if (0x01..=0x08).contains(&u) || u == 0x0B || (0x0E..=0x1F).contains(&u) || u == 0x7F || u == 0x8F || u == 0x9F {
            continue;
        }
        let space = matches!(u, 0x09 | 0x0A | 0x0C | 0x0D | 0x1680 | 0x2028 | 0x2029 | 0x2581 | 0xFEFF | 0xFFFD)
            || (0x200B..=0x200F).contains(&u);
        out.push(if space { ' ' } else { c });
    }
    out
}

/// BERT's normalizer, in the reference's order: clean text (drop NUL, U+FFFD and control / format / private-use
/// characters, turn every whitespace character into a space), put spaces around CJK ideographs, strip accents (NFD,
/// then drop nonspacing marks), lowercase.
pub fn bert(s: &str, clean: bool, chinese: bool, strip_accents: bool, lower: bool) -> String {
    let mut s = s.to_string();
    if clean || chinese {
        let mut sb = String::with_capacity(s.len() + 8);
        for c in s.chars() {
            let mut c = c;
            if clean {
                if c == '\0' || c == '\u{FFFD}' || is_bert_control(c) {
                    continue;
                }
                if c.is_whitespace() {
                    c = ' '; // includes tab, newline, carriage return
                }
            }
            if chinese && is_cjk(c as u32) {
                sb.push(' ');
                sb.push(c);
                sb.push(' ');
            } else {
                sb.push(c);
            }
        }
        s = sb;
    }
    if strip_accents {
        let d: String = s.nfd().collect();
        s = remove_marks(&d, true);
    }
    if lower { lowercase(&s) } else { s }
}

/// Control characters for BERT's clean-up: categories Cc, Cf and Co except tab, newline and carriage return (which
/// count as whitespace). Unassigned code points are kept, like the reference.
fn is_bert_control(c: char) -> bool {
    if c == '\t' || c == '\n' || c == '\r' {
        return false;
    }
    matches!(
        get_general_category(c),
        GeneralCategory::Control | GeneralCategory::Format | GeneralCategory::PrivateUse | GeneralCategory::Surrogate
    )
}

/// The "Chinese character" ranges of BERT's normalizer (CJK Unified Ideographs and some of their extensions).
pub fn is_cjk(cp: u32) -> bool {
    (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
        || (0x20000..=0x2A6DF).contains(&cp)
        || (0x2A700..=0x2B73F).contains(&cp)
        || (0x2B740..=0x2B81F).contains(&cp)
        || (0x2B920..=0x2CEAF).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0x2F800..=0x2FA1F).contains(&cp)
}

/// SentencePiece's `Precompiled` normalizer: the `precompiled_charsmap` of the `.model` file, a darts-clone
/// double-array trie over UTF-8 byte strings whose values point into a blob of NUL-terminated replacement strings
/// (for the usual `nmt_nfkc` rules: NFKC plus SentencePiece's whitespace and control-character clean-up). Like the
/// reference it is applied grapheme cluster by grapheme cluster: a cluster shorter than 6 UTF-8 bytes is replaced as a
/// whole when a prefix of it is in the trie (the shortest such prefix decides the replacement), otherwise each code
/// point is looked up on its own. Grapheme clusters come from `unicode-segmentation` (Java: `\X`); the Unicode versions
/// of the two may differ slightly.
///
/// A missing charsmap (which the reference refuses to load) falls back to `NFKC`, the bulk of `nmt_nfkc`; that
/// approximation differs on control characters and unusual spaces.
pub enum Precompiled {
    Nfkc,
    Trie { trie: Vec<u32>, strings: Vec<u8> },
}

impl Precompiled {
    pub fn of(base64: Option<&str>) -> Result<Precompiled> {
        let Some(b64) = base64 else {
            eprintln!("tokenizer: Precompiled normalizer without a charsmap, using NFKC instead");
            return Ok(Precompiled::Nfkc);
        };
        // java.util.Base64.getDecoder(): the basic alphabet, padding optional
        let engine = base64::engine::GeneralPurpose::new(
            &base64::alphabet::STANDARD,
            base64::engine::GeneralPurposeConfig::new()
                .with_decode_padding_mode(base64::engine::DecodePaddingMode::Indifferent)
                .with_decode_allow_trailing_bits(true),
        );
        let blob = engine
            .decode(b64)
            .map_err(|e| Error::invalid(format!("Precompiled normalizer: {e}")))?;
        if blob.len() < 4 {
            return Err(Error::invalid("Precompiled normalizer: precompiled_charsmap is too short"));
        }
        let trie_bytes = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
        if trie_bytes == 0 || !trie_bytes.is_multiple_of(4) || 4 + trie_bytes > blob.len() {
            return Err(Error::invalid("Precompiled normalizer: cannot parse precompiled_charsmap"));
        }
        let trie = (0..trie_bytes / 4)
            .map(|i| {
                let o = 4 + 4 * i;
                u32::from_le_bytes([blob[o], blob[o + 1], blob[o + 2], blob[o + 3]])
            })
            .collect();
        Ok(Precompiled::Trie { trie, strings: blob[4 + trie_bytes..].to_vec() })
    }

    /// The replacement of the shortest prefix of `key` found in the trie, or `None`.
    fn transform(trie: &[u32], strings: &[u8], key: &[u8]) -> Option<String> {
        let mut pos = offset(trie[0]) as usize;
        for &b in key {
            let c = u32::from(b);
            if c == 0 {
                break;
            }
            pos ^= c as usize;
            if pos >= trie.len() {
                return None;
            }
            let unit = trie[pos];
            if unit & 0x8000_00FF != c {
                return None;
            }
            pos ^= offset(unit) as usize;
            if (unit >> 8) & 1 != 0 {
                if pos >= trie.len() {
                    return None;
                }
                let start = (trie[pos] & 0x7FFF_FFFF) as usize;
                if start > strings.len() {
                    return None;
                }
                let mut end = start;
                while end < strings.len() && strings[end] != 0 {
                    end += 1;
                }
                return Some(crate::javatext::decode_utf8(&strings[start..end]));
            }
        }
        None
    }

    fn apply(&self, s: &str) -> String {
        match self {
            Precompiled::Nfkc => s.nfkc().collect(),
            Precompiled::Trie { trie, strings } => {
                let mut out = String::with_capacity(s.len() + 8);
                for g in s.graphemes(true) {
                    if g.len() < 6 {
                        if let Some(norm) = Self::transform(trie, strings, g.as_bytes()) {
                            out.push_str(&norm);
                            continue;
                        }
                    }
                    for c in g.chars() {
                        let mut buf = [0u8; 4];
                        let part = c.encode_utf8(&mut buf);
                        match Self::transform(trie, strings, part.as_bytes()) {
                            Some(norm) => out.push_str(&norm),
                            None => out.push(c),
                        }
                    }
                }
                out
            }
        }
    }
}

/// darts-clone unit offset: bits 10.. shifted left by 8 when bit 9 is set.
fn offset(unit: u32) -> u32 {
    (unit >> 10) << ((unit & (1 << 9)) >> 6)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jllm_base::json;

    fn norm(json_text: &str) -> Normalizer {
        let v = json::parse(json_text).unwrap();
        Normalizer::build(Some(&v)).unwrap().unwrap()
    }

    #[test]
    fn lowercase_is_per_code_point() {
        assert_eq!(lowercase("ΟΔΟΣ"), "οδοσ"); // final sigma stays σ
        assert_eq!(lowercase("İ"), "i\u{307}");
        assert_eq!(lowercase("ÀB"), "àb");
    }

    #[test]
    fn strip_uses_unicode_white_space() {
        let n = norm(r#"{"type":"Strip","strip_left":true,"strip_right":true}"#);
        assert_eq!(n.apply("\u{3000}\u{a0}x\u{85}"), "x");
        // U+001C is not White_Space in Rust (it is for Java's Character.isWhitespace)
        assert_eq!(n.apply("\u{1c}x"), "\u{1c}x");
    }

    #[test]
    fn sequence_prepend_replace() {
        let n = norm(
            r#"{"type":"Sequence","normalizers":[{"type":"Prepend","prepend":"▁"},{"type":"Replace","pattern":{"String":" "},"content":"▁"}]}"#,
        );
        assert_eq!(n.apply("a b"), "▁a▁b");
        assert_eq!(n.apply(""), "");
        let r = norm(r#"{"type":"Replace","pattern":{"Regex":"\\s+"},"content":"_"}"#);
        assert_eq!(r.apply("a \u{3000} b"), "a_b");
    }

    #[test]
    fn bert_pipeline() {
        let n = norm(r#"{"type":"BertNormalizer","clean_text":true,"handle_chinese_chars":true,"strip_accents":null,"lowercase":true}"#);
        assert_eq!(n.apply("Héllo\tWörld 你好\u{0}"), "hello world  你  好 ");
    }

    #[test]
    fn unknown_type_fails_loudly() {
        let v = json::parse(r#"{"type":"ByteLevel"}"#).unwrap();
        let e = Normalizer::build(Some(&v)).err().unwrap();
        assert!(e.to_string().contains("unsupported normalizer type: ByteLevel"));
    }
}
