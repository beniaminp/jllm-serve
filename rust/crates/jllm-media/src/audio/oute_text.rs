//! Port of `audio/OuteText.java`: OuteTTS 0.2 / 0.3's text front end for Latin-script text (English, German, French,
//! ...), a port of the `TextProcessor` of the Python package `outetts` without its native dependencies:
//!
//! 1. apostrophes and backticks go ("don't" is read "dont" - the model was trained that way);
//! 2. the text is split into letter runs, digit runs and single symbols (what MeCab's `-Owakati` does to Latin text),
//!    and joined again with two spaces between words and no space before punctuation;
//! 3. letters are transliterated to ASCII (accents dropped, ß to ss, Æ to AE, ...), dashes become spaces, numbers are
//!    spelled out ([`number_words`]) and everything but letters and the punctuation the model knows is removed;
//! 4. each word keeps the punctuation tokens that stood before and after it (`<|comma|>`, `<|period|>`, ...).
//!
//! Chinese, Japanese and Korean text needs MeCab / uroman and is not supported (those characters are dropped).

#![forbid(unsafe_code)]

use unicode_general_category::{GeneralCategory, get_general_category};
use unicode_normalization::UnicodeNormalization;

use super::number_words;
use crate::javastr;

/// A word with the punctuation tokens before and after it (`OuteText.Word`).
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub word: String,
    pub before: Vec<String>,
    pub after: Vec<String>,
}

impl Word {
    /// `Word.text`: the prompt text of the word, punctuation tokens around the letters.
    pub fn text(&self) -> String {
        let mut sb = String::new();
        for b in &self.before {
            sb.push_str(b);
        }
        sb.push_str(&self.word);
        for a in &self.after {
            sb.push_str(a);
        }
        sb
    }
}

/// `OuteText.PUNCT`: a symbol to its OuteTTS control token, in Java's insertion order.
pub const PUNCT: [(&str, &str); 15] = [
    (".", "<|period|>"),
    ("!", "<|exclamation_mark|>"),
    ("?", "<|question_mark|>"),
    (",", "<|comma|>"),
    ("\"", "<|double_quote|>"),
    ("„", "<|low_double_quote|>"),
    ("¡", "<|inverted_exclamation|>"),
    ("¿", "<|inverted_question|>"),
    ("…", "<|ellipsis|>"),
    ("...", "<|ellipsis|>"),
    ("。", "<|cjk_period|>"),
    ("！", "<|cjk_exclamation|>"),
    ("？", "<|cjk_question|>"),
    ("，", "<|cjk_comma|>"),
    ("؟", "<|arabic_question|>"),
];

fn punct(s: &str) -> Option<&'static str> {
    PUNCT.iter().find(|(k, _)| *k == s).map(|(_, v)| *v)
}

const ASCII_PUNCTUATION: &str = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";

/// `OuteText.process`: the words of `text` as OuteTTS reads them.
pub fn process(text: &str) -> Vec<Word> {
    let cleaned = text.replace(['\'', '`'], "");
    let tokens = wakati(&cleaned);
    if tokens.is_empty() {
        return Vec::new();
    }
    let mut joined = tokens[0].clone();
    for t in &tokens[1..] {
        joined.push_str(if punct(t).is_some() { " " } else { "  " });
        joined.push_str(t);
    }
    // WHITESPACE = (?<!\s)\s(?!\s): remove isolated whitespace characters
    let chars: Vec<char> = joined.chars().collect();
    let mut no_ws = String::new();
    for (i, &c) in chars.iter().enumerate() {
        let prev_ws = i > 0 && chars[i - 1].is_whitespace();
        let next_ws = i + 1 < chars.len() && chars[i + 1].is_whitespace();
        if c.is_whitespace() && !prev_ws && !next_ws {
            continue;
        }
        no_ws.push(c);
    }
    let mut s = asciify(&no_ws);
    s = s.replace(['—', '–', '-'], " ");
    let lower = s.to_lowercase();
    s = replace_numbers(&lower);
    // PUNCT_REMOVE = [^a-zA-Z\u0080-\uffff.!?,"„¡¿…。！？，؟\s]
    s = s
        .chars()
        .filter(|&c| {
            c.is_ascii_alphabetic()
                || (c as u32) >= 0x80
                || c == '.'
                || c == '!'
                || c == '?'
                || c == ','
                || c == '"'
                || c == '„'
                || c == '¡'
                || c == '¿'
                || c == '…'
                || c == '。'
                || c == '！'
                || c == '？'
                || c == '，'
                || c == '؟'
                || c.is_whitespace()
        })
        .collect();
    s = collapse_whitespace(&s);
    s = javastr::strip(&s).to_lowercase();
    let original = s.clone();
    // CLEAN = [^a-z\s]
    let kept: String = s.chars().filter(|&c| c.is_ascii_lowercase() || c.is_whitespace()).collect();
    let words: Vec<&str> = kept.split_whitespace().filter(|w| !w.is_empty()).collect();
    let original_split = join_punctuation(&original);
    let mut out = Vec::new();
    for (i, w) in words.iter().enumerate() {
        let mut before = Vec::new();
        let mut after = Vec::new();
        if i < original_split.len() {
            let orig = &original_split[i];
            let orig_lower = orig.to_lowercase();
            if let Some(at) = orig_lower.find(w) {
                before = marks(&orig[..at]);
                after = marks(&orig[at + w.len()..]);
            }
        }
        out.push(Word { word: (*w).to_string(), before, after });
    }
    out
}

/// `OuteText.promptText`: the prompt form of a word list, words joined by `<|space|>`.
pub fn prompt_text(words: &[Word]) -> String {
    let mut sb = String::new();
    for w in words {
        if !sb.is_empty() {
            sb.push_str("<|space|>");
        }
        sb.push_str(&w.text());
    }
    sb
}

fn marks(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    for c in s.chars() {
        let one = c.to_string();
        if let Some(m) = punct(&one) {
            out.push(m.to_string());
        }
    }
    out
}

fn join_punctuation(text: &str) -> Vec<String> {
    let mut t: Vec<String> = text.split_whitespace().filter(|w| !w.is_empty()).map(str::to_string).collect();
    let mut i = 0;
    while i < t.len() {
        if punct(&t[i]).is_some() && i > 0 {
            let joined = format!("{}{}", t[i - 1], t[i]);
            t[i - 1] = joined;
            t.remove(i);
        } else {
            i += 1;
        }
    }
    let mut out = Vec::new();
    for w in t {
        if punct(&w).is_some() {
            continue;
        }
        let all_punct = w.chars().all(|c| ASCII_PUNCTUATION.contains(c));
        if !all_punct {
            out.push(w);
        }
    }
    out
}

fn collapse_whitespace(s: &str) -> String {
    let mut out = String::new();
    let mut in_ws = false;
    for c in s.chars() {
        if c.is_whitespace() {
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

fn replace_numbers(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_digit() {
            let start = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i + 1 < b.len() && b[i] == b'.' && b[i + 1].is_ascii_digit() {
                i += 1;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
            }
            out.push_str(&number_words::of(&s[start..i]));
        } else {
            let ch = s[i..].chars().next().expect("char boundary");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// `OuteText.wakati`: letter runs, digit runs and single other symbols; white space separates (MeCab's `-Owakati` of
/// Latin text).
pub fn wakati(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut kind = 0i32; // 1 letters, 2 digits
    let mut prev_symbol = false;
    for cp in text.chars() {
        let cat = get_general_category(cp);
        let k = if cat == GeneralCategory::UppercaseLetter
            || cat == GeneralCategory::LowercaseLetter
            || cat == GeneralCategory::TitlecaseLetter
            || cat == GeneralCategory::ModifierLetter
            || cat == GeneralCategory::OtherLetter
            || cat == GeneralCategory::NonspacingMark
        {
            1
        } else if cat == GeneralCategory::DecimalNumber {
            2
        } else if javastr::is_whitespace(cp) {
            -1
        } else {
            0
        };
        if k > 0 && k == kind {
            cur.push(cp);
            continue;
        }
        if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
        kind = 0;
        if k > 0 {
            cur.push(cp);
            kind = k;
            prev_symbol = false;
        } else if k == 0 {
            let sym = cp.to_string();
            if prev_symbol && !out.is_empty() {
                let p = out.last().unwrap().clone();
                let pq = p == "\"";
                let tq = sym == "\"";
                let pp = p.chars().count() == 1 && ".,!?".contains(&p);
                let tp = ".,!?".contains(&sym);
                if (pp && tq) || (pq && tp) {
                    let last = out.len() - 1;
                    out[last] = format!("{p}{sym}");
                    continue;
                }
            }
            out.push(sym);
            prev_symbol = true;
        } else {
            prev_symbol = false;
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// `OuteText.asciify`: Latin letters with their accents removed (what `anyascii` does to them); other scripts are
/// dropped.
pub fn asciify(s: &str) -> String {
    let mut sb = String::with_capacity(s.len());
    for cp in s.chars() {
        let one = cp.to_string();
        if (cp as u32) < 128 || punct(&one).is_some() {
            sb.push(cp);
            continue;
        }
        let special = match cp {
            'Æ' => Some("AE"),
            'æ' => Some("ae"),
            'Œ' => Some("OE"),
            'œ' => Some("oe"),
            'ß' => Some("ss"),
            'Ø' => Some("O"),
            'ø' => Some("o"),
            'Ł' => Some("L"),
            'ł' => Some("l"),
            'Đ' | 'Ð' => Some("D"),
            'đ' | 'ð' => Some("d"),
            'Þ' => Some("Th"),
            'þ' => Some("th"),
            'ı' => Some("i"),
            'Ħ' => Some("H"),
            'ħ' => Some("h"),
            '’' | '‘' => Some(""),
            '“' | '”' => Some("\""),
            '«' | '»' => Some("\""),
            '€' => Some(""),
            _ => None,
        };
        if let Some(sp) = special {
            sb.push_str(sp);
            continue;
        }
        let d: String = one.nfkd().collect();
        for c in d.chars() {
            if (c as u32) < 128 {
                sb.push(c);
            }
        }
    }
    sb
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_few_known_cases() {
        assert_eq!(prompt_text(&process("Hello, world.")), "hello<|comma|><|space|>world<|period|>");
        assert_eq!(prompt_text(&process("Wait... what? Really?! No way!")), "wait<|period|><|period|><|period|><|space|>what<|question_mark|><|space|>really<|question_mark|><|exclamation_mark|><|space|>no<|space|>way<|exclamation_mark|>");
        assert_eq!(prompt_text(&process("straße")), "strasse");
        assert_eq!(prompt_text(&process("3.14")), "three<|period|><|space|>fourteen");
    }
}
