//! Port of `sampling/ByteConstraint.java`.
//!
//! A [`TokenConstraint`] driven by a byte automaton: a token is allowed when the automaton, fed the token's bytes
//! one by one from (a copy of) the current state, accepts all of them. Shared by [`JsonConstraint`] and
//! [`ToolCallConstraint`]; provides the three things that make constrained decoding cheap:
//!
//! * **allowed-token masks.** Checking a candidate costs a state copy and one step per byte, fine for the few most
//!   likely tokens the sampler looks at first. When the sampler has to search further (none of its top candidates
//!   is allowed, typically the first token of a JSON value when the model wanted to write prose) the whole allowed
//!   set is computed once by walking the vocabulary trie ([`TokenTrie`]) and later checks are a bit test. Masks of
//!   strict states are memoized by the state's [key](ByteAutomaton::key), per constraint family ([`MaskCache`]), so
//!   recurring states (the start of a tool's arguments, the position after a value in an object) cost a lookup the
//!   second time.
//! * **jump-forward** ([`TokenConstraint::jump`]): when exactly one byte is allowed, repeatedly, the forced text is
//!   tokenized and appended without sampling.
//! * **copies** for speculative decoding.
//!
//! Java's class hierarchy (an abstract class with two subclasses) is a generic struct here: `ByteConstraint<S>` for
//! an automaton `S`.
//!
//! [`JsonConstraint`]: super::JsonConstraint
//! [`ToolCallConstraint`]: super::ToolCallConstraint

use super::constraint::TokenConstraint;
use super::table::TokenTable;
use super::trie::ByteFeed;
use jllm_base::{Error, Result};
use jllm_tokenizer::Tokenizer;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// A state of the byte automaton.
pub trait ByteAutomaton: ByteFeed + Send + 'static {
    /// Whether the output may end here (an end-of-sequence token is allowed).
    fn can_end(&self) -> bool;

    /// Whether the output is complete and nothing may follow.
    fn done(&self) -> bool;

    /// Whether a special token (no bytes, e.g. `<|im_start|>`) is allowed here.
    fn allows_special(&self) -> bool {
        false
    }

    /// Whether a large part of the vocabulary is allowed here (inside a JSON string): not worth computing the
    /// allowed set ([`TokenConstraint::allowed_tokens`]).
    fn wide(&self) -> bool {
        false
    }

    /// Whether nearly everything is allowed here ([`TokenConstraint::relaxed`]).
    fn relaxed(&self) -> bool {
        false
    }

    /// A key that identifies the set of tokens this state allows (two states with equal keys allow the same
    /// tokens), or `None` when the state is not worth memoizing.
    fn key(&self) -> Option<StateKey> {
        None
    }
}

/// A memoization key: an injective byte encoding of the fields that decide what a state allows.
pub type StateKey = Vec<u8>;

/// Builds a [`StateKey`]; every field is length- or width-delimited so that two different field lists never give the
/// same bytes.
#[derive(Default)]
pub struct KeyBuilder(pub(crate) Vec<u8>);

impl KeyBuilder {
    /// A new, empty key.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends an integer field.
    pub fn int(&mut self, v: i64) -> &mut Self {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }

    /// Appends a flag.
    pub fn flag(&mut self, v: bool) -> &mut Self {
        self.0.push(v as u8);
        self
    }

    /// Appends a byte string (length-prefixed).
    pub fn bytes(&mut self, v: &[u8]) -> &mut Self {
        self.0.extend_from_slice(&(v.len() as u64).to_le_bytes());
        self.0.extend_from_slice(v);
        self
    }

    /// The finished key.
    pub fn finish(&mut self) -> StateKey {
        std::mem::take(&mut self.0)
    }
}

/// A state's allowed set as a bit mask, and as a list when small.
struct MaskSet {
    mask: Vec<u64>,
    list: Option<Arc<[i32]>>,
}

enum Entry {
    /// A state whose allowed set is too large to compute within [`LIST_BUDGET`].
    TooBig,
    /// A state that was met once without computing its allowed set.
    Seen,
    Masks(Arc<MaskSet>),
}

#[derive(Default)]
struct Lru {
    map: HashMap<StateKey, (Arc<Entry>, u64)>,
    tick: u64,
}

/// Memoized allowed-token masks by state key, bounded (256 states, least recently used out); shared by the
/// constraints of one schema / tool set (clone the handle).
#[derive(Clone, Default)]
pub struct MaskCache(Arc<Mutex<Lru>>);

impl MaskCache {
    const MAX: usize = 256;

    /// A new, empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    fn get(&self, key: &StateKey) -> Option<Arc<Entry>> {
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        g.tick += 1;
        let t = g.tick;
        g.map.get_mut(key).map(|e| {
            e.1 = t;
            e.0.clone()
        })
    }

    fn put(&self, key: StateKey, e: Entry) {
        let mut g = self.0.lock().unwrap_or_else(|e| e.into_inner());
        g.tick += 1;
        let t = g.tick;
        g.map.insert(key, (Arc::new(e), t));
        while g.map.len() > Self::MAX {
            let oldest = g.map.iter().min_by_key(|(_, v)| v.1).map(|(k, _)| k.clone());
            match oldest {
                Some(k) => g.map.remove(&k),
                None => break,
            };
        }
    }

    /// Number of memoized states.
    pub fn len(&self) -> usize {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).map.len()
    }

    /// Whether nothing is memoized.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Whether allowed-token masks are computed and memoized (`engine.constraint-masks`); off, every candidate is
/// checked by feeding its bytes to the automaton, as before the masks existed.
static FAST_MASKS: AtomicBool = AtomicBool::new(true);
static MASKS_COMPUTED: AtomicU64 = AtomicU64::new(0);
static NODES_VISITED: AtomicU64 = AtomicU64::new(0);

/// Turns the allowed-token masks (trie walks, memoized masks and lists) of every constraint on or off.
pub fn set_fast_masks(on: bool) {
    FAST_MASKS.store(on, Ordering::Relaxed);
}

/// For benchmarks: how many full allowed-token masks were computed by trie walks, and the nodes they visited.
pub fn mask_stats() -> (u64, u64) {
    (MASKS_COMPUTED.load(Ordering::Relaxed), NODES_VISITED.load(Ordering::Relaxed))
}

/// Candidate checks in one state after which the full allowed set is computed (the sampler is searching wide).
pub const MASK_AFTER: u32 = 300;
/// Longest forced text a jump-forward computes.
pub const MAX_JUMP_BYTES: usize = 256;
/// Most tokens [`TokenConstraint::allowed_tokens`] lists.
pub const LIST_MAX: usize = 2048;
/// Most trie nodes [`TokenConstraint::allowed_tokens`] visits.
pub const LIST_BUDGET: i64 = 6000;

/// A token constraint driven by the byte automaton `S`.
pub struct ByteConstraint<S: ByteAutomaton> {
    tokens: Arc<TokenTable>,
    cache: MaskCache,
    pub(crate) state: S,
    /// The allowed set of the current state, once computed (immutable once built, shared with the cache).
    mask: Option<Arc<MaskSet>>,
    checks: u32,
    too_big: bool,
}

impl<S: ByteAutomaton> ByteConstraint<S> {
    /// `cache` is shared by the constraints of one schema / tool set; `None` gives this sequence its own.
    pub fn with_state(tokens: Arc<TokenTable>, start: S, cache: Option<MaskCache>) -> Self {
        ByteConstraint { tokens, cache: cache.unwrap_or_default(), state: start, mask: None, checks: 0, too_big: false }
    }

    /// An independent copy in the same state (the copy constructor of Java: the pending check count starts over).
    pub fn duplicate(&self) -> Self {
        ByteConstraint {
            tokens: self.tokens.clone(),
            cache: self.cache.clone(),
            state: self.state.clone(),
            mask: self.mask.clone(),
            checks: 0,
            too_big: self.too_big,
        }
    }

    /// The automaton in its current state (for tests and diagnostics).
    pub fn automaton(&self) -> &S {
        &self.state
    }

    /// The vocabulary table this constraint walks.
    pub fn table(&self) -> &Arc<TokenTable> {
        &self.tokens
    }

    fn reset_masks(&mut self) {
        self.mask = None;
        self.too_big = false;
        self.checks = 0;
    }

    /// Takes the memoized masks of the current state, if any. Returns whether the state was met before without its
    /// masks being computed.
    fn cached(&mut self) -> bool {
        let m = self.state.key().and_then(|k| self.cache.get(&k));
        match m.as_deref() {
            Some(Entry::TooBig) => {
                self.too_big = true;
                false
            }
            Some(Entry::Masks(ms)) => {
                self.mask = Some(ms.clone());
                false
            }
            Some(Entry::Seen) => true,
            None => false,
        }
    }

    /// Computes the allowed set of the current state (special tokens excluded) with the vocabulary trie, giving up
    /// after `budget` nodes; memoizes the outcome.
    fn masks(&mut self, budget: i64) {
        let mut m = vec![0u64; self.tokens.len().div_ceil(64)];
        let visited = self.tokens.trie().allowed_within(self.state.clone(), &mut m, budget);
        MASKS_COMPUTED.fetch_add(1, Ordering::Relaxed);
        NODES_VISITED.fetch_add(visited.max(0) as u64, Ordering::Relaxed);
        let entry = if visited < 0 {
            self.too_big = true;
            Entry::TooBig
        } else {
            let n: usize = m.iter().map(|w| w.count_ones() as usize).sum();
            let list = (n <= LIST_MAX).then(|| {
                let mut l = Vec::with_capacity(n);
                for (i, &w0) in m.iter().enumerate() {
                    let mut w = w0;
                    while w != 0 {
                        l.push((i * 64) as i32 + w.trailing_zeros() as i32);
                        w &= w - 1;
                    }
                }
                Arc::<[i32]>::from(l)
            });
            let ms = Arc::new(MaskSet { mask: m, list });
            self.mask = Some(ms.clone());
            Entry::Masks(ms)
        };
        if let Some(key) = self.state.key() {
            self.cache.put(key, entry);
        }
    }

    /// Whether `bytes` are accepted from the current state, fed one by one (no mask); for tests.
    pub fn allows_bytes(&self, bytes: &[u8]) -> bool {
        let mut s = self.state.clone();
        bytes.iter().all(|&b| s.feed(b))
    }

    /// Whether `text` (UTF-8) is accepted from the current state; for tests and diagnostics.
    pub fn allows_text(&self, text: &str) -> bool {
        self.allows_bytes(text.as_bytes())
    }

    /// Whether `text` is accepted from the current state and leaves it complete; for tests.
    pub fn completes_with(&self, text: &str) -> bool {
        let mut s = self.state.clone();
        text.bytes().all(|b| s.feed(b)) && s.can_end()
    }

    /// Feeds `text` as if generated; for tests. An error when it is not allowed.
    pub fn accept_text(&mut self, text: &str) -> Result<()> {
        let mut s = self.state.clone();
        for b in text.bytes() {
            if !s.feed(b) {
                return Err(Error::invalid(format!("not allowed: {text}")));
            }
        }
        self.state = s;
        self.reset_masks();
        Ok(())
    }

    /// The bytes that must come next: while exactly one byte is allowed and the output cannot end, that byte. Each
    /// step tries the 256 byte values on copies of the state and stops at the second one allowed.
    pub fn forced_bytes(&self, max: usize) -> Vec<u8> {
        if self.state.relaxed() {
            return Vec::new();
        }
        let mut s = self.state.clone();
        let mut out = Vec::new();
        while out.len() < max && !s.can_end() {
            let mut only: Option<(S, u8)> = None;
            let mut ambiguous = false;
            for b in 0..=255u8 {
                let mut t = s.clone();
                if t.feed(b) {
                    if only.is_some() {
                        ambiguous = true;
                        break;
                    }
                    only = Some((t, b));
                }
            }
            let Some((t, b)) = only.filter(|_| !ambiguous) else { break };
            out.push(b);
            s = t;
            if s.relaxed() {
                break;
            }
        }
        out
    }

    /// The length of the longest prefix of `b` that ends on a UTF-8 character boundary.
    pub fn utf8_boundary(b: &[u8]) -> usize {
        let n = b.len();
        let mut i = n as isize - 1;
        while i >= 0 && (b[i as usize] & 0xC0) == 0x80 {
            i -= 1; // continuation bytes
        }
        if i < 0 {
            return 0;
        }
        let i = i as usize;
        let lead = b[i];
        let len = if lead < 0x80 {
            1
        } else if lead >= 0xF0 {
            4
        } else if lead >= 0xE0 {
            3
        } else {
            2
        };
        if i + len <= n { n } else { i }
    }
}

impl<S: ByteAutomaton> TokenConstraint for ByteConstraint<S> {
    fn allows(&mut self, token: i32) -> bool {
        if token < 0 || token as usize >= self.tokens.len() {
            return false;
        }
        if self.tokens.bytes(token).is_none() {
            return self.state.allows_special();
        }
        if self.mask.is_none() && FAST_MASKS.load(Ordering::Relaxed) {
            self.checks = self.checks.wrapping_add(1);
            if self.checks == MASK_AFTER {
                self.masks(i64::MAX);
            } else if self.checks == 1 {
                self.cached();
            }
        }
        if let Some(m) = &self.mask {
            return m.mask[token as usize >> 6] & (1u64 << (token & 63)) != 0;
        }
        let b = self.tokens.bytes(token).unwrap();
        let mut s = self.state.clone();
        b.iter().all(|&x| s.feed(x))
    }

    fn accept(&mut self, token: i32) -> Result<()> {
        let Some(b) = self.tokens.bytes(token) else {
            if token >= 0 && (token as usize) < self.tokens.len() && self.state.allows_special() {
                return Ok(()); // a special token in free text: no bytes, no state change
            }
            return Err(Error::invalid(format!("token {token} cannot be part of this output")));
        };
        let mut s = self.state.clone();
        for &x in b {
            if !s.feed(x) {
                return Err(Error::invalid(format!("token {token} is not valid here")));
            }
        }
        self.state = s;
        self.reset_masks();
        Ok(())
    }

    fn can_end(&self) -> bool {
        self.state.can_end()
    }

    fn must_end(&self) -> bool {
        self.state.done()
    }

    fn relaxed(&self) -> bool {
        self.state.relaxed()
    }

    /// The tokens this state allows, in id order, when there are at most [`LIST_MAX`] and finding them takes a trie
    /// walk of at most [`LIST_BUDGET`] nodes (a structural JSON position, a key of a closed object, an enum value,
    /// the envelope of a tool call); else `None` (inside a string most of the vocabulary is allowed). The walk is
    /// done when `compute` is set or when the state was seen before (the memo then marks it), so one-off states do
    /// not pay for it; its result (or the fact that there is none) is memoized by state.
    fn allowed_tokens(&mut self, compute: bool) -> Option<Arc<[i32]>> {
        if !FAST_MASKS.load(Ordering::Relaxed) || self.state.relaxed() || (self.mask.is_none() && self.state.wide()) {
            return None;
        }
        if self.mask.is_none() && !self.too_big {
            let seen = self.cached();
            if self.mask.is_none() && !self.too_big {
                if compute || seen {
                    self.masks(LIST_BUDGET);
                } else if let Some(key) = self.state.key() {
                    self.cache.put(key, Entry::Seen);
                }
            }
        }
        self.mask.as_ref().and_then(|m| m.list.clone())
    }

    fn copy(&self) -> Option<Box<dyn TokenConstraint>> {
        Some(Box::new(self.duplicate()))
    }

    /// Jump-forward. The forced text ([`forced_bytes`](ByteConstraint::forced_bytes), cut back to whole UTF-8
    /// characters) is encoded with the tokenizer as ordinary text, the way the model would see it in its training
    /// data. The tokens are kept while their bytes spell the forced text and the constraint accepts them; the last
    /// one is then held back unless no vocabulary token extends it ([`TokenTrie::extendable`]), because at the
    /// boundary between forced and free text the model's own tokenization may merge across it (the forced `": "`
    /// followed by a value `"abc` is better written `": "` + `abc` or `":` + ` "abc`, which the model picks itself
    /// from the constrained choices). An added token such as `</tool_call>` is never extended.
    fn jump(&self, tok: &Tokenizer, max: usize) -> Vec<i32> {
        if max == 0 || self.state.relaxed() || self.state.can_end() {
            return Vec::new();
        }
        let f = self.forced_bytes(MAX_JUMP_BYTES);
        let cut = Self::utf8_boundary(&f);
        if cut == 0 {
            return Vec::new();
        }
        // (a cut at a UTF-8 boundary of valid text; forced bytes come from a JSON / tag automaton, valid UTF-8 up to the cut)
        let text = String::from_utf8_lossy(&f[..cut]).into_owned();
        let ids = tok.encode_with(&text, false);
        let mut s = self.state.clone();
        let mut off = 0usize;
        let mut n = 0usize;
        for &id in &ids {
            let Some(b) = self.tokens.bytes(id) else { break };
            if off + b.len() > cut || b != &f[off..off + b.len()] {
                break;
            }
            let mut ok = true;
            for &x in b {
                ok &= s.feed(x);
            }
            if !ok {
                break;
            }
            off += b.len();
            n += 1;
        }
        if n > 0 && self.tokens.trie().extendable(self.tokens.bytes(ids[n - 1]).unwrap()) {
            n -= 1;
        }
        ids[..n.min(max)].to_vec()
    }
}
