//! Port of `tokenizer/AddedTokenTrie.java`.
//!
//! Leftmost-longest matcher for the added tokens of a tokenizer: a trie over characters, with a bit set of the
//! characters that start at least one token so that the common case (a character that starts no added token) costs
//! one bit test. It replaces a regex alternation over every added token, which scales with the number of tokens
//! (6 415 for Gemma 3) at every position of the text.
//!
//! Java walks UTF-16 units; here a node edge is a Unicode scalar value. A supplementary character is two edges in
//! Java and one here, which makes no difference to what matches (a token is a whole string either way).

use std::collections::{BTreeMap, HashMap};

pub struct AddedTokenTrie {
    /// One bit per scalar value that starts at least one added token.
    starts: Vec<u64>,
    /// Per node: outgoing edge labels (ascending) and target nodes; `term[node]` is the token id or -1.
    keys: Vec<Vec<char>>,
    next: Vec<Vec<u32>>,
    term: Vec<i32>,
}

impl AddedTokenTrie {
    /// The trie, or `None` when there is no non-empty token to match.
    pub fn build(tokens: &HashMap<String, i32>) -> Option<AddedTokenTrie> {
        let mut children: Vec<BTreeMap<char, u32>> = vec![BTreeMap::new()];
        let mut ids: Vec<i32> = vec![-1];
        // sorted, so the structure does not depend on hash order (the result does not either)
        let mut entries: Vec<(&String, &i32)> = tokens.iter().collect();
        entries.sort();
        for (s, &id) in entries {
            if s.is_empty() {
                continue;
            }
            let mut node = 0usize;
            for c in s.chars() {
                let child = match children[node].get(&c) {
                    Some(&ch) => ch,
                    None => {
                        let ch = children.len() as u32;
                        children[node].insert(c, ch);
                        children.push(BTreeMap::new());
                        ids.push(-1);
                        ch
                    }
                };
                node = child as usize;
            }
            ids[node] = id;
        }
        if children[0].is_empty() {
            return None;
        }
        let mut starts = vec![0u64; 0x11_0000 / 64 + 1];
        for &c in children[0].keys() {
            starts[c as usize / 64] |= 1 << (c as usize % 64);
        }
        let mut keys = Vec::with_capacity(children.len());
        let mut next = Vec::with_capacity(children.len());
        for ch in &children {
            keys.push(ch.keys().copied().collect());
            next.push(ch.values().copied().collect());
        }
        Some(AddedTokenTrie {
            starts,
            keys,
            next,
            term: ids,
        })
    }

    /// True when some added token starts with `c` (cheap pre-check for the scan loop).
    #[inline]
    pub fn may_start(&self, c: char) -> bool {
        self.starts[c as usize / 64] >> (c as usize % 64) & 1 != 0
    }

    /// Longest added token starting at byte offset `from` of `s` whose id satisfies `allowed`.
    ///
    /// Returns `(length in bytes, id)`.
    pub fn longest(&self, s: &str, from: usize, allowed: &dyn Fn(i32) -> bool) -> Option<(usize, i32)> {
        let mut node = 0usize;
        let mut best = None;
        for (off, c) in s[from..].char_indices() {
            match self.child(node, c) {
                None => break,
                Some(n) => node = n,
            }
            let id = self.term[node];
            if id >= 0 && allowed(id) {
                best = Some((off + c.len_utf8(), id));
            }
        }
        best
    }

    fn child(&self, node: usize, c: char) -> Option<usize> {
        let k = &self.keys[node];
        if k.len() <= 8 {
            k.iter().position(|&x| x == c).map(|i| self.next[node][i] as usize)
        } else {
            k.binary_search(&c).ok().map(|i| self.next[node][i] as usize)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leftmost_longest() {
        let mut t = HashMap::new();
        t.insert("<|a|>".to_string(), 1);
        t.insert("<|a".to_string(), 2);
        t.insert("<".to_string(), 3);
        t.insert("é".to_string(), 4);
        let trie = AddedTokenTrie::build(&t).unwrap();
        assert_eq!(trie.longest("<|a|>x", 0, &|_| true), Some((5, 1)));
        assert_eq!(trie.longest("<|a|>x", 0, &|id| id != 1), Some((3, 2)));
        assert_eq!(trie.longest("<|b", 0, &|_| true), Some((1, 3)));
        assert_eq!(trie.longest("xé", 1, &|_| true), Some((2, 4)));
        assert!(trie.may_start('é') && !trie.may_start('x'));
        assert!(AddedTokenTrie::build(&HashMap::new()).is_none());
    }
}
