//! Port of `tokenizer/SpmGreedy.java`: llama.cpp's SentencePiece segmentation (`llm_tokenizer_spm`), used for GGUF
//! files with `tokenizer.ggml.model = llama`: the text is cut into characters, then the adjacent pair whose
//! concatenation is a token of the vocabulary (of any type) and has the highest score is merged, over and over (equal
//! scores: the leftmost pair first); a character that is no token becomes its `<0xXX>` byte tokens. This is not the
//! same as BPE merges ranked by score: user-defined and byte tokens take part, and two pairs with equal scores merge
//! left to right instead of in the order of the merge list. (Control tokens do not: llama.cpp lets them, so that with
//! special tokens not parsed the text `</s>` becomes the token; here it stays text.)

use jllm_base::{Error, Result, Value};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

pub struct SpmGreedy {
    ids: HashMap<String, i32>,
    scores: Vec<f64>,
    /// `<0xXX>` (or, failing that, the one-byte string) token of each byte, -1 if the vocabulary has neither.
    byte_ids: [i32; 256],
}

#[derive(PartialEq)]
struct Bigram {
    score: f64,
    left: usize,
    right: usize,
    size: usize,
}

impl Eq for Bigram {}

impl Ord for Bigram {
    /// "Greater" pops first: the higher score, then the smaller left index (Java's comparator reversed).
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| other.right.cmp(&self.right))
    }
}

impl PartialOrd for Bigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl SpmGreedy {
    /// `tokens[i]` is `None` for a control token, which takes no part in the merges (see `GgufTokenizer`).
    pub fn new(tokens: &[Option<String>], scores: Vec<f64>) -> SpmGreedy {
        let mut ids = HashMap::with_capacity(tokens.len() * 2);
        for (i, t) in tokens.iter().enumerate() {
            if let Some(t) = t {
                // a repeated text resolves to its last id, like token_to_id[word] = i
                ids.insert(t.clone(), i as i32);
            }
        }
        let mut byte_ids = [-1i32; 256];
        for (b, slot) in byte_ids.iter_mut().enumerate() {
            let mut id = ids.get(&format!("<0x{b:02X}>")).copied();
            if id.is_none() && b < 128 {
                id = ids.get(&(b as u8 as char).to_string()).copied();
            }
            *slot = id.unwrap_or(-1);
        }
        SpmGreedy { ids, scores, byte_ids }
    }

    /// From the `model` object `GgufTokenizer` writes: `spm_tokens` (all tokens by id, null for control tokens) and
    /// `spm_scores`.
    pub fn from_json(model: &Value) -> Result<SpmGreedy> {
        let (Some(t), Some(sc)) = (crate::jsonx::list(model, "spm_tokens"), crate::jsonx::list(model, "spm_scores")) else {
            return Err(Error::invalid("LlamaSpm model needs spm_tokens and spm_scores"));
        };
        if sc.len() < t.len() {
            return Err(Error::invalid("LlamaSpm model needs spm_tokens and spm_scores"));
        }
        let tokens: Vec<Option<String>> = t.iter().map(|v| v.as_str().map(str::to_string)).collect();
        let scores: Vec<f64> = sc
            .iter()
            .take(t.len())
            .map(|v| v.as_f64().ok_or_else(|| Error::invalid("spm_scores entry is not a number")))
            .collect::<Result<_>>()?;
        Ok(SpmGreedy::new(&tokens, scores))
    }

    pub fn encode(&self, text: &str) -> Vec<i32> {
        let starts: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        let n = starts.len();
        let mut len: Vec<usize> = text.chars().map(char::len_utf8).collect();
        let mut prev: Vec<i64> = (0..n as i64).map(|i| i - 1).collect();
        let mut next: Vec<i64> = (0..n as i64).map(|i| if i + 1 < n as i64 { i + 1 } else { -1 }).collect();
        let mut queue: BinaryHeap<Bigram> = BinaryHeap::new();
        for i in 1..n {
            self.offer(&mut queue, text, &starts, &len, i - 1, i);
        }
        while let Some(b) = queue.pop() {
            if len[b.left] == 0 || len[b.right] == 0 || len[b.left] + len[b.right] != b.size {
                continue; // one of the symbols was merged in the meantime
            }
            len[b.left] += len[b.right];
            len[b.right] = 0;
            next[b.left] = next[b.right];
            if next[b.right] >= 0 {
                prev[next[b.right] as usize] = b.left as i64;
            }
            if prev[b.left] >= 0 {
                self.offer(&mut queue, text, &starts, &len, prev[b.left] as usize, b.left);
            }
            if next[b.left] >= 0 {
                self.offer(&mut queue, text, &starts, &len, b.left, next[b.left] as usize);
            }
        }
        let mut out = Vec::with_capacity(text.len() + 8);
        let mut i: i64 = if n == 0 { -1 } else { 0 };
        while i != -1 {
            let iu = i as usize;
            let piece = &text[starts[iu]..starts[iu] + len[iu]];
            if let Some(&id) = self.ids.get(piece) {
                out.push(id);
            } else {
                // no token: its bytes
                for &by in piece.as_bytes() {
                    let bid = self.byte_ids[by as usize];
                    if bid >= 0 {
                        out.push(bid);
                    }
                }
            }
            i = next[iu];
        }
        out
    }

    fn offer(&self, queue: &mut BinaryHeap<Bigram>, text: &str, start: &[usize], len: &[usize], left: usize, right: usize) {
        if let Some(&id) = self.ids.get(&text[start[left]..start[right] + len[right]]) {
            queue.push(Bigram { score: self.scores[id as usize], left, right, size: len[left] + len[right] });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn highest_score_then_leftmost() {
        // "abab": ab (-1) twice; leftmost first, then "abab" (-0.5) is a token
        let toks: Vec<Option<String>> = ["a", "b", "ab", "abab", "<0x63>"].iter().map(|s| Some(s.to_string())).collect();
        let s = SpmGreedy::new(&toks, vec![0.0, 0.0, -1.0, -0.5, 0.0]);
        assert_eq!(s.encode("abab"), vec![3]);
        assert_eq!(s.encode("abc"), vec![2, 4]); // c has no token: its byte token
        assert_eq!(s.encode(""), Vec::<i32>::new());
    }
}
