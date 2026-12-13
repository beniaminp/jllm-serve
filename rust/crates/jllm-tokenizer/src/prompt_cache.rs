//! Port of `tokenizer/PromptCache.java`.
//!
//! The token ids of recently rendered chat prompts, so that a prompt extending one rendered before (the next request of a
//! conversation, which resends everything) is tokenized only from where it is new. The result is always exactly the ids
//! of tokenizing the whole prompt (docs/17 §17.5).
//!
//! A chat template renders a conversation as a list of pieces, control strings and message texts
//! ([`crate::chat_template`]), which the [`SequenceEncoder`](crate::tokenizer::SequenceEncoder) turns into ids. Pieces
//! are not tokenized separately (the text between two special tokens is one run, whatever pieces it came from), but right
//! after an added token the encoding of what follows does not depend on what came before: the encoder reports these
//! boundaries. For every piece boundary `k` of a prompt, the cache stores under a 128-bit hash of the pieces `[0, k)`
//! (texts and kinds) the last such boundary inside them: its piece, its offset, and how many ids precede it. A new prompt
//! looks up its own piece prefixes from the longest down; on a hit it copies the stored ids and encodes from the boundary
//! on.
//!
//! Bounded by bytes (least recently used prompts go first) and thread-safe; encoding runs outside the lock.
//!
//! Offsets into a piece are byte offsets of the UTF-8 text (Java: UTF-16 units); the hash still runs over UTF-16 units so
//! that a key equals Java's for the same text.

use crate::tokenizer::Tokenizer;
use std::collections::{BTreeSet, HashMap};
use std::sync::Mutex;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Key(u64, u64);

/// Where to resume: `ids` ids of the entry precede byte offset `offset` of piece `piece`.
#[derive(Clone, Copy)]
struct Ref {
    entry: u64,
    piece: usize,
    offset: usize,
    ids: usize,
}

/// A rendered prompt: all its ids, and the hashes under which its piece prefixes are found.
struct Entry {
    ids: Vec<i32>,
    keys: Vec<Key>,
    /// Keys that still point here.
    live: usize,
    bytes: u64,
    /// The access clock at the last use (the LRU order of Java's access-ordered `LinkedHashMap`).
    used: u64,
}

/// Counters, for logs and tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stats {
    pub requests: u64,
    pub hits: u64,
    pub reused_tokens: u64,
    pub encoded_tokens: u64,
    pub entries: usize,
    pub bytes: u64,
}

const KEY_BYTES: u64 = 96; // a map node, the key and the reference
const ENTRY_BYTES: u64 = 64;

#[derive(Default)]
struct Inner {
    refs: HashMap<Key, Ref>,
    entries: HashMap<u64, Entry>,
    next_id: u64,
    clock: u64,
    bytes: u64,
    requests: u64,
    hits: u64,
    reused: u64,
    encoded: u64,
}

pub struct PromptCache<'t> {
    tok: &'t Tokenizer,
    max_bytes: u64,
    inner: Mutex<Inner>,
}

impl<'t> PromptCache<'t> {
    /// `max_bytes`: memory for the cached ids and their index; prompts larger than a quarter of it are not kept.
    pub fn new(tok: &'t Tokenizer, max_bytes: u64) -> PromptCache<'t> {
        assert!(max_bytes > 0, "maxBytes must be positive");
        PromptCache { tok, max_bytes, inner: Mutex::new(Inner::default()) }
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        self.tok
    }

    /// The ids of the pieces, as `tok.new_sequence_protected(protected_tokens)` gives them when fed `texts[i]` with
    /// `special` or `text` according to `control[i]`. `scope`: what else decides the ids besides the pieces (the template
    /// family): prompts of different scopes never share ids.
    pub fn encode(&self, scope: &str, texts: &[String], control: &[bool], protected_tokens: &[String]) -> Vec<i32> {
        let n = texts.len();
        let keys = keys(scope, protected_tokens, texts, control);
        let mut hit: Option<Ref> = None;
        let mut hit_k = 0usize; // pieces [0, hit_k) are known
        let mut prefix: Option<Vec<i32>> = None;
        {
            let mut g = self.inner.lock().unwrap();
            g.requests += 1;
            for k in (1..=n).rev() {
                if let Some(&r) = g.refs.get(&keys[k - 1]) {
                    hit = Some(r);
                    hit_k = k;
                    g.clock += 1;
                    let clock = g.clock;
                    let e = g.entries.get_mut(&r.entry).expect("a reference points to a live entry");
                    e.used = clock; // most recently used
                    prefix = Some(e.ids[..r.ids].to_vec());
                    break;
                }
            }
        }
        // the last boundary seen: piece, offset, ids before it
        let mut last: Option<(usize, usize, usize)> = hit.map(|h| (h.piece, h.offset, h.ids));
        let mut enc = match &prefix {
            Some(p) => self.tok.resume_sequence(protected_tokens, p),
            None => self.tok.new_sequence_protected(protected_tokens),
        };
        let start = hit.map_or(0, |h| h.piece);
        let mut last_at: Vec<Option<(usize, usize, usize)>> = vec![None; n];
        for i in start..n {
            let from = match hit {
                Some(h) if i == h.piece => h.offset,
                _ => 0,
            };
            let before = enc.boundary_count();
            if control[i] {
                enc.special_from(&texts[i], from);
            } else {
                enc.text_from(&texts[i], from);
            }
            if enc.boundary_count() != before {
                let (off, ids) = enc.last_boundary().expect("a boundary was reported");
                last = Some((i, off, ids));
            }
            if i + 1 > hit_k && last.is_some() {
                last_at[i] = last;
            }
        }
        let ids = enc.into_ids();
        let mut new_keys: Vec<Key> = Vec::new();
        let mut new_refs: Vec<(usize, usize, usize)> = Vec::new();
        for i in 0..n {
            if let Some(l) = last_at[i] {
                new_keys.push(keys[i]);
                new_refs.push(l);
            }
        }
        let entry_bytes = ENTRY_BYTES + 4 * ids.len() as u64 + KEY_BYTES * new_keys.len() as u64;
        let mut g = self.inner.lock().unwrap();
        g.hits += u64::from(hit.is_some());
        let reused = prefix.as_ref().map_or(0, Vec::len);
        g.reused += reused as u64;
        g.encoded += (ids.len() - reused) as u64;
        if !new_keys.is_empty() && entry_bytes <= self.max_bytes / 4 {
            let id = g.next_id;
            g.next_id += 1;
            g.clock += 1;
            let clock = g.clock;
            for (k, (piece, offset, nids)) in new_keys.iter().zip(&new_refs) {
                let old = g.refs.insert(*k, Ref { entry: id, piece: *piece, offset: *offset, ids: *nids });
                if let Some(old) = old {
                    let drop_it = match g.entries.get_mut(&old.entry) {
                        Some(e) => {
                            e.live -= 1;
                            e.live == 0
                        }
                        None => false,
                    };
                    if drop_it {
                        if let Some(e) = g.entries.remove(&old.entry) {
                            g.bytes -= e.bytes;
                        }
                    }
                }
            }
            let live = new_keys.len();
            g.entries.insert(id, Entry { ids: ids.clone(), keys: new_keys, live, bytes: entry_bytes, used: clock });
            g.bytes += entry_bytes;
            // least recently used first, until the budget holds (the new entry is never evicted by its own insertion)
            while g.bytes > self.max_bytes {
                let oldest = g.entries.iter().filter(|(eid, _)| **eid != id).min_by_key(|(_, e)| e.used).map(|(eid, _)| *eid);
                let Some(oldest) = oldest else { break };
                let e = g.entries.remove(&oldest).unwrap();
                g.bytes -= e.bytes;
                for k in &e.keys {
                    if g.refs.get(k).is_some_and(|r| r.entry == oldest) {
                        g.refs.remove(k);
                    }
                }
            }
        }
        ids
    }

    pub fn stats(&self) -> Stats {
        let g = self.inner.lock().unwrap();
        Stats {
            requests: g.requests,
            hits: g.hits,
            reused_tokens: g.reused,
            encoded_tokens: g.encoded,
            entries: g.entries.len(),
            bytes: g.bytes,
        }
    }

    pub fn clear(&self) {
        let mut g = self.inner.lock().unwrap();
        g.refs.clear();
        g.entries.clear();
        g.bytes = 0;
    }
}

const M1: u64 = 0x9E37_79B9_7F4A_7C15;
const M2: u64 = 0xC2B2_AE3D_27D4_EB4F;

/// `keys[k - 1]` identifies the pieces `[0, k)`: two 64-bit multiply-rotate hashes over the scope, then per piece its
/// kind and length followed by its characters. A collision would need both to agree: about 2^-128 for a pair of different
/// prompts.
fn keys(scope: &str, protected_tokens: &[String], texts: &[String], control: &[bool]) -> Vec<Key> {
    let mut a: u64 = 0x243F_6A88_85A3_08D3;
    let mut b: u64 = 0x1319_8A2E_0370_7344;
    // scope + '\0' + new TreeSet<>(protectedTokens).toString(), ordered like Java Strings (UTF-16 units)
    let sorted: BTreeSet<Vec<u16>> = protected_tokens.iter().map(|t| t.encode_utf16().collect()).collect();
    let mut seed: Vec<u16> = scope.encode_utf16().collect();
    seed.push(0);
    seed.push(u16::from(b'['));
    for (i, t) in sorted.iter().enumerate() {
        if i > 0 {
            seed.push(u16::from(b','));
            seed.push(u16::from(b' '));
        }
        seed.extend_from_slice(t);
    }
    seed.push(u16::from(b']'));
    for &c in &seed {
        a = (a ^ u64::from(c)).wrapping_mul(M1).rotate_left(29);
        b = b.wrapping_add(u64::from(c)).wrapping_mul(M2).rotate_left(31);
    }
    let mut out = Vec::with_capacity(texts.len());
    for (p, t) in texts.iter().enumerate() {
        let units: Vec<u16> = t.encode_utf16().collect();
        let head = ((units.len() as u64) << 1) | u64::from(control[p]);
        a = (a ^ head).wrapping_mul(M1).rotate_left(29);
        b = b.wrapping_add(head).wrapping_mul(M2).rotate_left(31);
        let mut chunks = units.chunks_exact(4);
        for c in &mut chunks {
            // four UTF-16 units per round
            let v = u64::from(c[0]) | u64::from(c[1]) << 16 | u64::from(c[2]) << 32 | u64::from(c[3]) << 48;
            a = (a ^ v).wrapping_mul(M1).rotate_left(29);
            b = b.wrapping_add(v).wrapping_mul(M2).rotate_left(31);
        }
        for &c in chunks.remainder() {
            a = (a ^ u64::from(c)).wrapping_mul(M1).rotate_left(29);
            b = b.wrapping_add(u64::from(c)).wrapping_mul(M2).rotate_left(31);
        }
        out.push(Key(fmix(a), fmix(b ^ a)));
    }
    out
}

/// MurmurHash3's 64-bit finalizer.
fn fmix(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^= h >> 33;
    h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    h ^= h >> 33;
    h
}
