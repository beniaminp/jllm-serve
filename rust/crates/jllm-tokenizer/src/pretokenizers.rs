//! Port of `tokenizer/PreTokenizers.java`: the `pre_tokenizer` stage of a tokenizer.json, a chain of stages, each of
//! which splits (and possibly rewrites) the pieces produced by the previous one. Supported: `Sequence`, `Split` (all
//! behaviors, regex or literal, invert), `ByteLevel` (add_prefix_space, use_regex), `Metaspace` (prepend_scheme /
//! add_prefix_space / split), `Digits`, `WhitespaceSplit`, `Whitespace`, `BertPreTokenizer` and `Punctuation`.
//!
//! Pieces are byte ranges of the input string; Java's UTF-16 offsets are not needed because every split falls on
//! a character boundary.

use crate::jregex::JavaRegex;
use crate::jsonx::{as_obj, list, obj, opt_str};
use jllm_base::{Error, Result, Value};

/// HF's ByteLevel default pattern (GPT-2).
pub const GPT2_REGEX: &str = "'s|'t|'re|'ve|'m|'ll|'d| ?\\p{L}+| ?\\p{N}+| ?[^\\s\\p{L}\\p{N}]+|\\s+(?!\\S)|\\s+";

/// One punctuation character as BERT defines it: ASCII punctuation (which includes symbols such as `$`, `+`, `<`, `|`)
/// or Unicode General_Category P. Matching one character at a time is what makes `"?!"` two pieces under the Isolated
/// behavior.
const PUNCTUATION: &str = "[!-/:-@\\[-`{-~]|\\p{P}";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Behavior {
    Removed,
    Isolated,
    Contiguous,
    MergedWithPrevious,
    MergedWithNext,
}

impl Behavior {
    fn parse(s: &str) -> Result<Behavior> {
        Ok(match s {
            "Removed" => Behavior::Removed,
            "Isolated" => Behavior::Isolated,
            "Contiguous" => Behavior::Contiguous,
            "MergedWithPrevious" => Behavior::MergedWithPrevious,
            "MergedWithNext" => Behavior::MergedWithNext,
            other => return Err(Error::invalid(format!("unsupported Split behavior: {other}"))),
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Scheme {
    Always,
    First,
    Never,
}

enum Stage {
    Split { re: JavaRegex, behavior: Behavior, invert: bool },
    ByteLevel { prefix: bool, re: Option<JavaRegex> },
    Metaspace { repl: String, scheme: Scheme, split: Option<JavaRegex> },
    Digits { individual: bool, re: JavaRegex },
    WhitespaceSplit(JavaRegex),
    Whitespace(JavaRegex),
    Bert { ws: JavaRegex, punct: JavaRegex },
    Punctuation { re: JavaRegex, behavior: Behavior },
}

/// A composed chain of stages.
pub struct Chain {
    stages: Vec<Stage>,
    pub byte_level: bool,
    pub metaspace: bool,
}

impl Chain {
    /// The chain of `node` (empty when there is no pre-tokenizer).
    pub fn build(node: Option<&Value>) -> Result<Chain> {
        let mut chain = Chain { stages: Vec::new(), byte_level: false, metaspace: false };
        if let Some(n) = node {
            collect(n, &mut chain)?;
        }
        Ok(chain)
    }

    /// A chain made of regex `Split` stages with the `Isolated` behavior (llama.cpp's list of expressions, or Qwen's
    /// default) followed by nothing.
    pub fn from_regex_splits(regexes: &[String]) -> Result<Chain> {
        let mut chain = Chain { stages: Vec::new(), byte_level: false, metaspace: false };
        for r in regexes {
            chain.stages.push(Stage::Split { re: JavaRegex::new(r)?, behavior: Behavior::Isolated, invert: false });
        }
        Ok(chain)
    }

    /// `first`: the text starts at offset 0 of the user's input (only Metaspace with `prepend_scheme: first` cares).
    pub fn apply(&self, text: &str, first: bool) -> Vec<String> {
        let mut pieces: Vec<String> = Vec::with_capacity(1);
        if !text.is_empty() {
            pieces.push(text.to_string());
        }
        for st in &self.stages {
            pieces = st.apply(pieces, first);
        }
        pieces
    }
}

fn collect(node: &Value, chain: &mut Chain) -> Result<()> {
    let ty = node.str("type", "");
    match ty {
        "Sequence" => {
            if let Some(children) = list(node, "pretokenizers") {
                for c in children {
                    collect(as_obj(c).unwrap_or(&Value::Null), chain)?;
                }
            }
        }
        "Split" => {
            let pattern = obj(node, "pattern");
            let regex = pattern.and_then(|p| opt_str(p, "Regex"));
            let literal = pattern.and_then(|p| opt_str(p, "String"));
            let re = match (regex, literal) {
                (Some(r), _) => JavaRegex::new(r)?,
                (None, Some(l)) => JavaRegex::literal(l),
                (None, None) => return Err(Error::invalid("Split pre-tokenizer has no String/Regex pattern")),
            };
            let behavior = Behavior::parse(node.str("behavior", "Isolated"))?;
            chain.stages.push(Stage::Split { re, behavior, invert: node.bool("invert", false) });
        }
        "ByteLevel" => {
            chain.byte_level = true;
            let prefix = node.bool("add_prefix_space", false);
            let use_regex = node.bool("use_regex", true);
            chain.stages.push(Stage::ByteLevel {
                prefix,
                re: if use_regex { Some(JavaRegex::new(GPT2_REGEX)?) } else { None },
            });
        }
        "Metaspace" => {
            chain.metaspace = true;
            let repl = node.str("replacement", "▁").to_string();
            let scheme = match opt_str(node, "prepend_scheme") {
                Some("always") => Scheme::Always,
                Some("first") => Scheme::First,
                Some(_) => Scheme::Never, // "never" and anything else: no prefix, like Java's string comparisons
                None => {
                    if node.bool("add_prefix_space", true) { Scheme::Always } else { Scheme::Never }
                }
            };
            let split = node.bool("split", true).then(|| JavaRegex::literal(&repl));
            chain.stages.push(Stage::Metaspace { repl, scheme, split });
        }
        "Digits" => chain.stages.push(Stage::Digits {
            individual: node.bool("individual_digits", false),
            re: JavaRegex::new("\\p{Nd}")?,
        }),
        "WhitespaceSplit" => chain.stages.push(Stage::WhitespaceSplit(JavaRegex::new("\\s+")?)),
        "Whitespace" => chain.stages.push(Stage::Whitespace(JavaRegex::new("\\w+|[^\\w\\s]+")?)),
        // whitespace removed, then every punctuation character on its own
        "BertPreTokenizer" => chain.stages.push(Stage::Bert {
            ws: JavaRegex::new("\\s+")?,
            punct: JavaRegex::new(PUNCTUATION)?,
        }),
        "Punctuation" => chain.stages.push(Stage::Punctuation {
            re: JavaRegex::new(PUNCTUATION)?,
            behavior: Behavior::parse(node.str("behavior", "Isolated"))?,
        }),
        other => return Err(Error::invalid(format!("unsupported pre_tokenizer type: {other}"))),
    }
    Ok(())
}

impl Stage {
    fn apply(&self, pieces: Vec<String>, first: bool) -> Vec<String> {
        match self {
            Stage::Split { re, behavior, invert } => split_all(&pieces, re, *behavior, *invert),
            Stage::ByteLevel { prefix, re } => {
                let input: Vec<String> = if *prefix {
                    pieces
                        .into_iter()
                        .map(|s| if s.starts_with(' ') { s } else { format!(" {s}") })
                        .collect()
                } else {
                    pieces
                };
                match re {
                    Some(re) => split_all(&input, re, Behavior::Isolated, false),
                    None => input,
                }
            }
            Stage::Metaspace { repl, scheme, split } => {
                let mut out: Vec<String> = Vec::with_capacity(pieces.len() + 1);
                for (i, p) in pieces.iter().enumerate() {
                    let mut s = p.replace(' ', repl);
                    if !s.is_empty()
                        && !s.starts_with(repl.as_str())
                        && (*scheme == Scheme::Always || (*scheme == Scheme::First && first && i == 0))
                    {
                        s = format!("{repl}{s}");
                    }
                    out.push(s);
                }
                match split {
                    Some(rp) => split_all(&out, rp, Behavior::MergedWithNext, false),
                    None => out,
                }
            }
            Stage::Digits { individual, re } => {
                let b = if *individual { Behavior::Isolated } else { Behavior::Contiguous };
                split_all(&pieces, re, b, false)
            }
            Stage::WhitespaceSplit(re) => split_all(&pieces, re, Behavior::Removed, false),
            Stage::Whitespace(re) => split_all(&pieces, re, Behavior::Removed, true),
            Stage::Bert { ws, punct } => {
                let a = split_all(&pieces, ws, Behavior::Removed, false);
                split_all(&a, punct, Behavior::Isolated, false)
            }
            Stage::Punctuation { re, behavior } => split_all(&pieces, re, *behavior, false),
        }
    }
}

fn split_all(pieces: &[String], re: &JavaRegex, behavior: Behavior, invert: bool) -> Vec<String> {
    let mut out = Vec::with_capacity(pieces.len() + 8);
    for s in pieces {
        split(s, re, behavior, invert, &mut out);
    }
    out
}

/// HF `NormalizedString::split`: the text is cut into alternating "match" and "gap" spans (invert swaps their roles)
/// and the behavior decides what to keep and how to glue spans.
pub fn split(s: &str, re: &JavaRegex, behavior: Behavior, invert: bool, out: &mut Vec<String>) {
    if s.is_empty() {
        return;
    }
    // spans as (start, end, is_match)
    let mut spans: Vec<(usize, usize, bool)> = Vec::new();
    let mut last = 0;
    for (a, b) in re.find_iter(s) {
        if a == b {
            continue;
        }
        if a > last {
            spans.push((last, a, invert));
        }
        spans.push((a, b, !invert));
        last = b;
    }
    if last < s.len() {
        spans.push((last, s.len(), invert));
    }
    match behavior {
        Behavior::Removed => {
            for &(a, b, m) in &spans {
                if !m {
                    out.push(s[a..b].to_string());
                }
            }
        }
        Behavior::Isolated => {
            for &(a, b, _) in &spans {
                out.push(s[a..b].to_string());
            }
        }
        Behavior::Contiguous => {
            let mut i = 0;
            while i < spans.len() {
                let mut j = i;
                while j + 1 < spans.len() && spans[j + 1].2 == spans[i].2 {
                    j += 1;
                }
                out.push(s[spans[i].0..spans[j].1].to_string());
                i = j + 1;
            }
        }
        Behavior::MergedWithPrevious => {
            let mut merged: Vec<(usize, usize)> = Vec::new();
            let mut prev_match = false;
            for &(a, b, m) in &spans {
                if m && !prev_match && !merged.is_empty() {
                    merged.last_mut().unwrap().1 = b;
                } else {
                    merged.push((a, b));
                }
                prev_match = m;
            }
            for (a, b) in merged {
                out.push(s[a..b].to_string());
            }
        }
        Behavior::MergedWithNext => {
            let mut merged: Vec<(usize, usize)> = Vec::new();
            let mut prev_match = false;
            for &(a, b, m) in spans.iter().rev() {
                if m && !prev_match && !merged.is_empty() {
                    merged.last_mut().unwrap().0 = a;
                } else {
                    merged.push((a, b));
                }
                prev_match = m;
            }
            for &(a, b) in merged.iter().rev() {
                out.push(s[a..b].to_string());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jllm_base::json;

    fn run(json_text: &str, text: &str) -> Vec<String> {
        let v = json::parse(json_text).unwrap();
        Chain::build(Some(&v)).unwrap().apply(text, true)
    }

    #[test]
    fn split_behaviors() {
        let mk = |b: &str| format!(r#"{{"type":"Split","pattern":{{"String":"-"}},"behavior":"{b}"}}"#);
        assert_eq!(run(&mk("Removed"), "a-b--c"), ["a", "b", "c"]);
        assert_eq!(run(&mk("Isolated"), "a-b--c"), ["a", "-", "b", "-", "-", "c"]);
        assert_eq!(run(&mk("Contiguous"), "a-b--c"), ["a", "-", "b", "--", "c"]);
        assert_eq!(run(&mk("MergedWithPrevious"), "a-b--c"), ["a-", "b-", "-", "c"]);
        assert_eq!(run(&mk("MergedWithNext"), "a-b--c"), ["a", "-b", "-", "-c"]);
    }

    #[test]
    fn byte_level_gpt2() {
        let t = r#"{"type":"ByteLevel","add_prefix_space":false,"use_regex":true}"#;
        assert_eq!(run(t, "Hello, world!  x"), ["Hello", ",", " world", "!", " ", " x"]);
    }

    #[test]
    fn metaspace_prefix() {
        let t = r#"{"type":"Metaspace","replacement":"▁","prepend_scheme":"always","split":true}"#;
        assert_eq!(run(t, "a b"), ["▁a", "▁b"]);
        let f = r#"{"type":"Metaspace","replacement":"▁","prepend_scheme":"first","split":false}"#;
        let v = json::parse(f).unwrap();
        let c = Chain::build(Some(&v)).unwrap();
        assert_eq!(c.apply("a b", true), ["▁a▁b"]);
        assert_eq!(c.apply("a b", false), ["a▁b"]);
    }

    #[test]
    fn bert_punctuation_and_digits() {
        assert_eq!(run(r#"{"type":"BertPreTokenizer"}"#, "hi, you?!"), ["hi", ",", "you", "?", "!"]);
        assert_eq!(run(r#"{"type":"Digits","individual_digits":false}"#, "ab12cd345"), ["ab", "12", "cd", "345"]);
        assert_eq!(run(r#"{"type":"Digits","individual_digits":true}"#, "a12"), ["a", "1", "2"]);
    }
}
