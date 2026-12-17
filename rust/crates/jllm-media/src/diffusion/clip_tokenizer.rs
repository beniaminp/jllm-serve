//! Port of `diffusion/ClipTokenizer.java`: the CLIP byte-pair-encoding tokenizer of Stable Diffusion's text encoders
//! (`vocab.json` + `merges.txt`).
//!
//! The text is NFC-normalised, ASCII white-space runs collapsed, lower-cased and cut into words by the fixed CLIP
//! pattern; each word's UTF-8 bytes map to printable characters, the last gets `</w>`, and merges apply in rank order.
//! The sequence is `<|startoftext|> ids <|endoftext|>`, truncated and padded to the model's length.

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

use jllm_base::{Error, Result, Value, json};
use jllm_tokenizer::jregex::JavaRegex;
use unicode_normalization::UnicodeNormalization;

use crate::javamath::io_err;
use crate::javastr;

// Java's Pattern.compile(pattern, CASE_INSENSITIVE) without UNICODE_CHARACTER_CLASS: `\s` is ASCII white space.
// `jllm_tokenizer::jregex` compiles with UNICODE_CHARACTER_CLASS semantics, so write the ASCII class out.
const WORD_PATTERN: &str = r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^ \t\n\x0B\f\r\p{L}\p{N}]+";

/// The CLIP tokenizer (Java `ClipTokenizer`).
pub struct ClipTokenizer {
    vocab: HashMap<String, i32>,
    ranks: HashMap<String, i32>,
    byte_char: Vec<String>,
    cache: RefCell<HashMap<String, Vec<i32>>>,
    literal: HashMap<String, i32>,
    literal_pattern: Option<JavaRegex>,
    words_re: JavaRegex,
    pub bos: i32,
    pub eos: i32,
    pub pad: i32,
    pub max_length: usize,
}

fn as_i32(v: &Value) -> Result<i32> {
    match v {
        Value::Long(n) => Ok(*n as i32),
        Value::Double(d) => Ok(*d as i32),
        Value::Float(f) => Ok(*f as i32),
        _ => Err(Error::invalid("expected a number in tokenizer json")),
    }
}

impl ClipTokenizer {
    pub fn new(dir: &Path) -> Result<ClipTokenizer> {
        let v = json::parse(&fs::read_to_string(dir.join("vocab.json"))?)?;
        let mut vocab = HashMap::new();
        if let Some(m) = v.as_object() {
            for (k, val) in m {
                vocab.insert(k.clone(), as_i32(val)?);
            }
        }
        let mut ranks = HashMap::new();
        let merges = fs::read_to_string(dir.join("merges.txt"))?;
        let mut rank = 0i32;
        for line in merges.lines() {
            if line.is_empty() || line.starts_with("#version") {
                continue;
            }
            ranks.insert(line.to_string(), rank);
            rank += 1;
        }
        let mut byte_char = vec![String::new(); 256];
        let mut n = 0u32;
        for b in 0..256usize {
            let printable = (b >= b'!' as usize && b <= b'~' as usize)
                || (0xA1..=0xAC).contains(&b)
                || (0xAE..=0xFF).contains(&b);
            let cp = if printable { b as u32 } else { 256 + n };
            if !printable {
                n += 1;
            }
            byte_char[b] = char::from_u32(cp).unwrap().to_string();
        }
        let cfg_file = dir.join("tokenizer_config.json");
        let cfg = if cfg_file.is_file() {
            json::parse(&fs::read_to_string(&cfg_file)?)?
        } else {
            json::parse("{}")?
        };
        let bos = *vocab
            .get("<|startoftext|>")
            .ok_or_else(|| io_err(format!("{}: vocab.json lacks <|startoftext|> / <|endoftext|>", dir.display())))?;
        let eos = *vocab
            .get("<|endoftext|>")
            .ok_or_else(|| io_err(format!("{}: vocab.json lacks <|startoftext|> / <|endoftext|>", dir.display())))?;
        let pad_token = cfg.str("pad_token", "<|endoftext|>");
        let pad = vocab.get(pad_token).copied().unwrap_or(eos);
        let mut literal = HashMap::new();
        if let Some(added) = cfg.map("added_tokens_decoder") {
            for (key, en) in added {
                let content = en.get("content").and_then(Value::as_str);
                if let Some(content) = content
                    && !en.bool("normalized", true)
                    && !content.is_empty()
                    && let Ok(id) = key.parse::<i32>()
                {
                    literal.insert(content.to_string(), id);
                }
            }
        }
        let literal_pattern = if literal.is_empty() {
            None
        } else {
            let mut toks: Vec<&String> = literal.keys().collect();
            // Java String.length(): UTF-16 code units, descending
            toks.sort_by_key(|t| std::cmp::Reverse(t.encode_utf16().count()));
            let mut re = String::new();
            for t in toks {
                if !re.is_empty() {
                    re.push('|');
                }
                re.push_str("\\Q");
                re.push_str(t);
                re.push_str("\\E");
            }
            Some(JavaRegex::new(&re)?)
        };
        let max = cfg.num("model_max_length", 77);
        let max_length = if max > 0 && max < 100_000 { max as usize } else { 77 };
        let words_re = JavaRegex::new(&format!("(?i){WORD_PATTERN}"))?;
        Ok(ClipTokenizer {
            vocab,
            ranks,
            byte_char,
            cache: RefCell::new(HashMap::new()),
            literal,
            literal_pattern,
            words_re,
            bos,
            eos,
            pad,
            max_length,
        })
    }

    /// Token ids of `text`: begin-of-text, the words, end-of-text, padded or truncated to `length`.
    pub fn encode(&self, text: &str, length: usize) -> Vec<i32> {
        let mut ids: Vec<i32> = Vec::new();
        match &self.literal_pattern {
            None => self.words(text, &mut ids),
            Some(lp) => {
                let mut at = 0usize;
                for (a, b) in lp.find_iter(text) {
                    self.words(&text[at..a], &mut ids);
                    if let Some(&id) = self.literal.get(&text[a..b]) {
                        ids.push(id);
                    }
                    at = b;
                }
                self.words(&text[at..], &mut ids);
            }
        }
        let mut out = vec![self.pad; length];
        if length == 0 {
            return out;
        }
        out[0] = self.bos;
        if length >= 2 {
            let n = ids.len().min(length - 2);
            out[1..1 + n].copy_from_slice(&ids[..n]);
            out[1 + n] = self.eos;
        }
        out
    }

    pub fn encode_default(&self, text: &str) -> Vec<i32> {
        self.encode(text, self.max_length)
    }

    /// Normalises a stretch of text, cuts it into words and appends the BPE ids of the words.
    fn words(&self, text: &str, ids: &mut Vec<i32>) {
        let nfc: String = text.nfc().collect();
        let collapsed = collapse_ascii_ws(&nfc);
        let lower = collapsed.to_lowercase();
        let norm = javastr::strip(&lower);
        for (a, b) in self.words_re.find_iter(norm) {
            let w = &norm[a..b];
            if w == "<|startoftext|>" {
                ids.push(self.bos);
            } else if w == "<|endoftext|>" {
                ids.push(self.eos);
            } else {
                ids.extend(self.bpe(w));
            }
        }
    }

    fn bpe(&self, word: &str) -> Vec<i32> {
        if let Some(hit) = self.cache.borrow().get(word) {
            return hit.clone();
        }
        let bytes = word.as_bytes();
        let mut sym: Vec<String> = bytes
            .iter()
            .map(|&b| self.byte_char[b as usize].clone())
            .collect();
        if let Some(last) = sym.last_mut() {
            last.push_str("</w>");
        }
        while sym.len() > 1 {
            let mut best = i32::MAX;
            let mut at: Option<usize> = None;
            for i in 0..sym.len() - 1 {
                let pair = format!("{} {}", sym[i], sym[i + 1]);
                if let Some(&r) = self.ranks.get(&pair)
                    && r < best
                {
                    best = r;
                    at = Some(i);
                }
            }
            let Some(at) = at else { break };
            let a = sym[at].clone();
            let b = sym[at + 1].clone();
            let mut next = Vec::with_capacity(sym.len());
            let mut i = 0;
            while i < sym.len() {
                if i + 1 < sym.len() && sym[i] == a && sym[i + 1] == b {
                    next.push(format!("{a}{b}"));
                    i += 2;
                } else {
                    next.push(sym[i].clone());
                    i += 1;
                }
            }
            sym = next;
        }
        let ids: Vec<i32> = sym
            .iter()
            .map(|s| self.vocab.get(s).copied().unwrap_or(self.eos))
            .collect();
        self.cache.borrow_mut().insert(word.to_string(), ids.clone());
        ids
    }
}

/// `text.replaceAll("\\s+", " ")` with Java's default ASCII `\s`: `[ \t\n\x0B\f\r]`.
fn collapse_ascii_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_ws = false;
    for c in s.chars() {
        let ws = matches!(c, ' ' | '\t' | '\n' | '\u{0B}' | '\u{0C}' | '\r');
        if ws {
            if !in_ws {
                out.push(' ');
                in_ws = true;
            }
        } else {
            out.push(c);
            in_ws = false;
        }
    }
    out
}
