//! Port of `tokenizer/Unigram.java`: the SentencePiece unigram model (`"model": {"type": "Unigram"}`).
//!
//! Every vocabulary piece has a score, the log-probability of the piece, and a word is segmented into the pieces
//! whose scores have the largest sum (the most probable segmentation), found by a Viterbi pass over the lattice of
//! all pieces that occur in the word. This reproduces Hugging Face's `Unigram::encode_optimized` exactly, including
//! its tie-breaking (the first best path found wins; ends are relaxed in order of increasing start, shorter pieces
//! first), the score of an unknown character (`min score - 10`) and the fusing of runs of unknown characters into one
//! `unk` (always on for this model).
//!
//! Offsets are byte offsets of the UTF-8 string where Java has UTF-16 offsets; the order of the relaxations is the
//! same because both grow with the position.

use crate::long_map::{LongLongMap, MISSING};
use std::collections::HashMap;

/// Hugging Face's `K_UNK_PENALTY`: an unknown character scores this much below the worst piece.
const UNK_PENALTY: f64 = 10.0;

pub struct Unigram {
    /// Child links of the piece trie: key = `(node << 32 | code point)`, value = child node. Node 0 is the root.
    children: LongLongMap,
    /// Token id ending at each trie node, or -1.
    terminal: Vec<i32>,
    scores: Vec<f64>,
    unk_score: f64,
    unk_id: i32,
}

impl Unigram {
    /// `pieces`: the vocabulary in id order; `scores`: the log-probability of each piece; `ids`: piece -> id as the
    /// tokenizer resolves it (for duplicate pieces the last one, like the reference).
    pub fn new(pieces: &[String], scores: Vec<f64>, ids: &HashMap<String, i32>, unk_id: i32) -> Unigram {
        let mut min = f64::MAX;
        for &s in &scores {
            min = min.min(s);
        }
        let mut children = LongLongMap::new(pieces.len() * 4);
        let mut terminal = vec![-1i32; (pieces.len() * 2).max(16)];
        let mut nodes = 1usize;
        for p in pieces {
            if p.is_empty() {
                continue;
            }
            let mut node = 0usize;
            for c in p.chars() {
                let key = ((node as u64) << 32) | u64::from(c as u32);
                let mut child = children.get(key);
                if child == MISSING {
                    child = nodes as i64;
                    nodes += 1;
                    children.put_if_absent(key, child);
                    if nodes > terminal.len() {
                        let n = terminal.len() * 2;
                        terminal.resize(n, -1);
                    }
                }
                node = child as usize;
            }
            terminal[node] = ids[p.as_str()];
        }
        Unigram { children, terminal, scores, unk_score: min - UNK_PENALTY, unk_id }
    }

    /// Viterbi segmentation of one pre-tokenized piece: the pieces of the best path as `(start, end, id)` in order;
    /// runs of unknown characters are fused into one triple with id `unk_id`.
    pub fn segment(&self, s: &str) -> Vec<(usize, usize, i32)> {
        let n = s.len();
        // best[e]: score of the best path covering s[0, e); from[e]: start of its last piece; id[e]: that piece
        let mut best = vec![0f64; n + 1];
        let mut from = vec![-1i64; n + 1];
        let mut id = vec![0i32; n + 1];
        for (start, ch) in s.char_indices() {
            let cl = ch.len_utf8();
            let base = best[start];
            let mut single = false;
            let mut node = 0usize;
            for (off, c) in s[start..].char_indices() {
                let child = self.children.get(((node as u64) << 32) | u64::from(c as u32));
                if child == MISSING {
                    break;
                }
                node = child as usize;
                let t = self.terminal[node];
                if t < 0 {
                    continue;
                }
                let end = start + off + c.len_utf8();
                let cand = self.scores[t as usize] + base;
                if from[end] < 0 || cand > best[end] {
                    best[end] = cand;
                    from[end] = start as i64;
                    id[end] = t;
                }
                if end - start == cl {
                    single = true;
                }
            }
            if !single {
                // no piece covers this character: it is unknown
                let end = start + cl;
                let cand = self.unk_score + base;
                if from[end] < 0 || cand > best[end] {
                    best[end] = cand;
                    from[end] = start as i64;
                    id[end] = self.unk_id;
                }
            }
        }
        // backtrack, fusing adjacent unknowns (the reference's fuse_unk is always on for Unigram)
        let mut out: Vec<(usize, usize, i32)> = Vec::new(); // reversed
        let mut end = n;
        while end > 0 {
            let start = from[end] as usize;
            let t = id[end];
            match out.last_mut() {
                Some(last) if self.unk_id >= 0 && t == self.unk_id && last.2 == self.unk_id && last.0 == end => {
                    last.0 = start; // extend the unknown run that follows
                }
                _ => out.push((start, end, t)),
            }
            end = start;
        }
        out.reverse();
        out
    }

    /// Ids of one pre-tokenized piece: the Viterbi pieces; a fused unknown run is looked up as a string (it may happen
    /// to be a piece), else spelled as `<0xXX>` byte tokens when byte fallback is on and all of them exist, else it is
    /// `unk_id`. Without an unknown token the run is dropped (the reference raises an error).
    pub fn encode(&self, s: &str, vocab: &HashMap<String, i32>, byte_fallback: bool, byte_token_ids: &[i32; 256]) -> Vec<i32> {
        let mut out = Vec::new();
        for (a, b, t) in self.segment(s) {
            if t != self.unk_id {
                out.push(t);
                continue;
            }
            let text = &s[a..b];
            if let Some(&known) = vocab.get(text) {
                out.push(known);
                continue;
            }
            if byte_fallback {
                let bs = text.as_bytes();
                if bs.iter().all(|&x| byte_token_ids[x as usize] >= 0) {
                    out.extend(bs.iter().map(|&x| byte_token_ids[x as usize]));
                    continue;
                }
            }
            if self.unk_id >= 0 {
                out.push(self.unk_id);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model(pieces: &[(&str, f64)], unk: i32) -> (Unigram, HashMap<String, i32>) {
        let names: Vec<String> = pieces.iter().map(|p| p.0.to_string()).collect();
        let ids: HashMap<String, i32> = names.iter().enumerate().map(|(i, p)| (p.clone(), i as i32)).collect();
        (Unigram::new(&names, pieces.iter().map(|p| p.1).collect(), &ids, unk), ids)
    }

    #[test]
    fn viterbi_prefers_the_higher_total_score() {
        let (u, ids) = model(&[("<unk>", 0.0), ("a", -2.0), ("b", -2.0), ("ab", -3.0), ("abc", -10.0), ("c", -2.0)], 0);
        let seg = u.segment("abc");
        // "ab"+"c" = -5 beats "a"+"b"+"c" = -6 and "abc" = -10
        assert_eq!(seg, vec![(0, 2, 3), (2, 3, 5)]);
        assert_eq!(u.encode("abc", &ids, false, &[-1; 256]), vec![3, 5]);
    }

    #[test]
    fn unknown_runs_fuse() {
        let (u, ids) = model(&[("<unk>", 0.0), ("a", -1.0)], 0);
        assert_eq!(u.segment("axya"), vec![(0, 1, 1), (1, 3, 0), (3, 4, 1)]);
        assert_eq!(u.encode("axya", &ids, false, &[-1; 256]), vec![1, 0, 1]);
    }
}
