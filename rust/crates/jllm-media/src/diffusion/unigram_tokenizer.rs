//! Port of `diffusion/UnigramTokenizer.java`: the SentencePiece Unigram tokenizer of T5 / UMT5 (Wan's text encoder)
//! read from a Hugging Face `tokenizer.json`.
//!
//! Space runs collapse to one space, every word gets the marker `▁` in front (`Metaspace` with `prepend_scheme =
//! always`), each word is segmented by the Viterbi pass of [`jllm_tokenizer::unigram::Unigram`] over the piece
//! scores (consecutive unknown characters fuse into the unknown token), and `</s>` follows. The Java class is a
//! standalone port of the same algorithm; Rust builds the tokenizer crate's trie and Viterbi so both shared code
//! paths stay in one place.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use jllm_base::{Result, Value, json};
use jllm_tokenizer::unigram::Unigram;

use crate::javamath::io_err;

const MARK: char = '▁';

/// The UMT5 Unigram tokenizer (Java `UnigramTokenizer`).
pub struct UnigramTokenizer {
    unigram: Unigram,
    eos: i32,
}

impl UnigramTokenizer {
    pub fn new(tokenizer_json: &Path) -> Result<UnigramTokenizer> {
        let root = json::parse(&fs::read_to_string(tokenizer_json)?)?;
        let model = root
            .map("model")
            .ok_or_else(|| io_err(format!("{}: no model object", tokenizer_json.display())))?;
        let ty = model.get("type").and_then(Value::as_str).unwrap_or("");
        if ty != "Unigram" {
            return Err(io_err(format!(
                "{} is not a Unigram tokenizer",
                tokenizer_json.display()
            )));
        }
        let vocab = model
            .get("vocab")
            .and_then(Value::as_array)
            .ok_or_else(|| io_err(format!("{}: model has no vocab list", tokenizer_json.display())))?;
        let mut pieces = Vec::with_capacity(vocab.len());
        let mut scores = Vec::with_capacity(vocab.len());
        let mut ids: HashMap<String, i32> = HashMap::new();
        for (i, e) in vocab.iter().enumerate() {
            let pair = e
                .as_array()
                .ok_or_else(|| io_err(format!("{}: vocab entry {i} is not a pair", tokenizer_json.display())))?;
            let piece = pair
                .first()
                .and_then(Value::as_str)
                .ok_or_else(|| io_err(format!("{}: vocab entry {i} has no piece", tokenizer_json.display())))?;
            let score = pair
                .get(1)
                .and_then(Value::as_f64)
                .ok_or_else(|| io_err(format!("{}: vocab entry {i} has no score", tokenizer_json.display())))?;
            pieces.push(piece.to_string());
            scores.push(score);
            ids.entry(piece.to_string()).or_insert(i as i32);
        }
        let unk = model
            .get("unk_id")
            .and_then(Value::as_i64)
            .unwrap_or(3) as i32;
        let unigram = Unigram::new(&pieces, scores, &ids, unk);
        Ok(UnigramTokenizer { unigram, eos: 1 })
    }

    pub fn eos(&self) -> i32 {
        self.eos
    }

    /// Token ids of `text` followed by `</s>`.
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let t = collapse_spaces(text);
        if t.is_empty() {
            return vec![self.eos];
        }
        let mut s = t.replace(' ', &MARK.to_string());
        if !s.starts_with(MARK) {
            s.insert(0, MARK);
        }
        let mut words: Vec<String> = Vec::new();
        let mut word = String::new();
        for cp in s.chars() {
            if cp == MARK && !word.is_empty() {
                words.push(std::mem::take(&mut word));
            }
            word.push(cp);
        }
        if !word.is_empty() {
            words.push(word);
        }
        let mut out: Vec<i32> = Vec::new();
        for w in &words {
            for (_, _, id) in self.unigram.segment(w) {
                // `Unigram::segment` maps unknown runs to `unk_id` and fuses adjacent unknowns, as Java does with
                // its -1 marker followed by mapping to `unk`.
                out.push(id);
            }
        }
        out.push(self.eos);
        out
    }
}

/// `text.replaceAll(" {2,}", " ")`: runs of ASCII spaces collapse to one space.
fn collapse_spaces(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for c in s.chars() {
        if c == ' ' {
            if !prev_space {
                out.push(' ');
            }
            prev_space = true;
        } else {
            out.push(c);
            prev_space = false;
        }
    }
    out
}
