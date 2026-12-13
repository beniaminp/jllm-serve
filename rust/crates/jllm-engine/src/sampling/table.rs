//! The vocabulary as bytes: `JsonConstraint.tokenTable(tok)` of the Java code, plus the byte trie built from it.
//!
//! Java kept both in `WeakHashMap`s keyed by the tokenizer or the table (docs/30 §30.6: no equivalent). Here a
//! [`TokenTable`] owns its [`TokenTrie`]; whoever owns the tokenizer (the loaded model) holds one
//! `Arc<TokenTable>` next to it and hands that to every constraint, so the cache lives exactly as long as the
//! vocabulary does and needs no global map.

use super::trie::TokenTrie;
use jllm_tokenizer::Tokenizer;
use std::sync::{Arc, OnceLock};

/// The bytes of every token id; a token with no bytes to offer (a special token, which never belongs in JSON, or an
/// empty one) is *absent*, which is `null` in the Java `byte[][]`.
pub struct TokenTable {
    data: Vec<u8>,
    /// `off[i]..off[i + 1]` are the bytes of token `i`; an empty range is an absent token.
    off: Vec<u32>,
    trie: OnceLock<TokenTrie>,
}

impl TokenTable {
    /// The table of a tokenizer (`JsonConstraint.tokenTable`): bytes of every id below `vocab_size()`, absent for
    /// special and empty tokens. Computed once per tokenizer by the caller, who keeps the `Arc`.
    pub fn for_tokenizer(tok: &Tokenizer) -> Arc<TokenTable> {
        let n = tok.vocab_size();
        let mut data = Vec::new();
        let mut off = Vec::with_capacity(n + 1);
        off.push(0u32);
        for i in 0..n {
            let id = i as i32;
            if !tok.is_special(id) {
                data.extend_from_slice(tok.token_bytes(id));
            }
            off.push(data.len() as u32);
        }
        Arc::new(TokenTable { data, off, trie: OnceLock::new() })
    }

    /// A table from explicit token bytes (`None` or empty = absent). For tests and synthetic vocabularies.
    pub fn from_tokens<T: AsRef<[u8]>>(tokens: &[Option<T>]) -> Arc<TokenTable> {
        let mut data = Vec::new();
        let mut off = vec![0u32];
        for t in tokens {
            if let Some(t) = t {
                data.extend_from_slice(t.as_ref());
            }
            off.push(data.len() as u32);
        }
        Arc::new(TokenTable { data, off, trie: OnceLock::new() })
    }

    /// A table with no tokens (`new byte[0][]` in the Java tests): only the automaton's own methods are usable.
    pub fn empty() -> Arc<TokenTable> {
        Self::from_tokens::<&[u8]>(&[])
    }

    /// Number of token ids (present or not).
    pub fn len(&self) -> usize {
        self.off.len() - 1
    }

    /// Whether the table has no ids.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bytes of token `id`, `None` for an absent token or an id out of range.
    pub fn bytes(&self, id: i32) -> Option<&[u8]> {
        if id < 0 || id as usize >= self.len() {
            return None;
        }
        let (a, b) = (self.off[id as usize] as usize, self.off[id as usize + 1] as usize);
        if a == b { None } else { Some(&self.data[a..b]) }
    }

    /// The byte trie of the vocabulary, built on first use.
    pub fn trie(&self) -> &TokenTrie {
        self.trie.get_or_init(|| TokenTrie::build(self))
    }
}
