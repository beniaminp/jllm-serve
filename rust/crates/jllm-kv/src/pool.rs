//! Port of `kv/KvPool.java`: a model's KV memory as a pool of fixed-size blocks, with a prefix tree over the tokens they
//! hold (docs/24).
//!
//! A *block* holds `block_tokens` consecutive positions of every layer. A [`PagedSequence`] (one per backend slot) is a
//! *block table*: logical block `i` (positions `[i*B, (i+1)*B)`) lives in physical block `table[i]`. A block with
//! *reference count* `refs` is in `refs` tables. A block that holds a full block's worth of tokens can be *published* into
//! the *prefix tree*, a trie over token ids with one node per full block: the node reached by the tokens
//! `t[0 .. (i+1)*B)` owns the block whose rows were computed from exactly those tokens (keys and values depend on the whole
//! prefix, so a block is identified by its path, not by its own tokens). Published blocks are immutable: a sequence that
//! must write into one first makes a private copy (*copy on write*).
//!
//! A block is in one of four states: *used* (`refs > 0`), *cached* (`refs == 0`, in the tree, evictable), *free*, or never
//! handed out. When a block is needed and none is free, the least recently used evictable block *with no resident
//! children* goes: it is written to the [`KvSpill`] store if there is one (and found again by the hash of its path), else
//! dropped. Ids are never renumbered, so a kernel may cache them while a sequence holds the block.
//!
//! # Rust structure
//!
//! * Everything the Java monitor protected is one `Mutex<State>`: refcounts, owners, free list, the node arena, the LRU
//!   set and the counters. Every public method takes it once; internal steps are `State` methods that run under the guard
//!   (Java's reentrant `synchronized` becomes "pass the state down"), so there is no recursive locking.
//! * The tree is an [`Arena`] with generational ids (docs/30 §30.7.4 item 2).
//! * The eviction order is a `BTreeSet` keyed `(tick, deeper first, serial)`, which is what Java's `TreeSet` comparator
//!   sorts by; with a scripted scenario both implementations pick the same victims and hand out the same block ids (the
//!   trace test of `tests/java_trace.rs`).
//! * The block *data* is not in the pool: the [`KvStorage`] holds it and kernels read and write rows of blocks their
//!   sequence references without taking the lock. The invariant that makes this sound is stated at
//!   [`store`](crate::store): referenced implies not evictable; a referenced block is private or published-immutable.
//!   Every path in this file that could break it (`alloc` reusing a block, `evict_one`, `adopt`'s partial copy, `begin_write`'s
//!   copy on write) hands out a block only when `refs` was 0 / it just copies *from* a retained one.
//! * The `Reclaimer` callback of Java ("called with the monitor held, try-lock only") receives a [`PoolGuard`] that lets it
//!   release an idle sequence's blocks without re-entering the lock.
//! * The pool is shared by `Arc`; closing is idempotent and also happens on drop (which flushes the warm tier).
#![forbid(unsafe_code)]

use crate::arena::{Arena, NodeId};
use crate::error::{KvError, KvPoolExhausted};
use crate::sequence::{PagedSequence, Table};
use crate::spill::KvSpill;
use crate::storage::KvStorage;
use crate::sync::{Mutex, MutexGuard, lock};
use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::sync::Arc;

/// The hash of the root of every path (the empty prefix).
pub const ROOT_HASH: u64 = 0x2545_F491_4F6C_DD1D;

/// The hash of the path that reaches the block holding `block_tokens` from the node with hash `parent`
/// (`KvPool.pathHash`). Wrapping arithmetic on 64 bits, with the token sign-extended to 64 bits like Java's `int + long`,
/// so path hashes (and the spill files named by them) equal Java's.
pub fn path_hash(parent: u64, block_tokens: &[i32]) -> u64 {
    let mut h = parent;
    for &t in block_tokens {
        h = (h ^ (i64::from(t) as u64).wrapping_add(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        h ^= h >> 32;
    }
    h.wrapping_mul(0xC4CE_B9FE_1A85_EC53) ^ (h >> 29)
}

/// The hash of the root of the path, for spill stores that want to derive file names (`KvPool.rootHash`).
pub fn root_hash() -> u64 {
    ROOT_HASH
}

/// Counters for the console and the tests (`KvPool.Stats`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    pub block_tokens: usize,
    pub max_blocks: usize,
    pub resident_blocks: usize,
    pub used_blocks: usize,
    pub cached_blocks: usize,
    pub free_blocks: usize,
    pub resident_bytes: u64,
    pub evictions: u64,
    pub spills: u64,
    pub reloads: u64,
    pub copies_on_write: u64,
    pub dedups: u64,
    pub spill_files: usize,
    pub spill_bytes: u64,
    pub hot_cap: usize,
    pub committed_blocks: usize,
    pub committed_bytes: u64,
    pub prefetch_hints: u64,
}

/// What `match` found: `tokens` leading tokens in the tree, of which `spilled` are on disk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Match {
    pub tokens: usize,
    pub spilled: usize,
}

/// Who can give blocks back under memory pressure (`KvPool.Reclaimer`): called when every block is held by a sequence and
/// none can be evicted, with the pool's lock held, so it must not wait for other locks (try-lock only). It frees blocks
/// held by sequences nobody is using (an idle slot's conversation, which stays findable in the tree) through the guard
/// and says whether it freed any.
pub type Reclaimer = Arc<dyn Fn(&mut PoolGuard<'_>) -> bool + Send + Sync>;

/// The locked pool, as handed to a [`Reclaimer`].
pub struct PoolGuard<'a> {
    st: &'a mut State,
}

impl PoolGuard<'_> {
    /// Releases every block of `seq` (its length becomes 0), as `KvSequence.clear()` does.
    pub fn clear(&mut self, seq: &mut PagedSequence) {
        self.st.truncate(seq.table_mut(), 0);
    }
}

#[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy)]
struct EvictKey {
    tick: u64,
    deeper_first: Reverse<u32>,
    serial: u64,
    id: NodeId,
}

pub(crate) struct State {
    storage: Arc<dyn KvStorage>,
    b: usize,
    max_blocks: usize,
    hot_cap: usize,
    refs: Vec<u32>,
    owner: Vec<Option<NodeId>>,
    arena: Arena,
    root: NodeId,
    high_water: usize,
    free: Vec<u32>,
    used: usize,
    cached: usize,
    tick: u64,
    /// Cached blocks whose node has no resident child, oldest first (ties: deepest first).
    evictable: BTreeSet<EvictKey>,
    spill: Option<Arc<dyn KvSpill>>,
    reclaimer: Option<Reclaimer>,
    sharing: bool,
    prefetch: bool,
    spill_buf: Vec<u8>,
    evictions: u64,
    spills: u64,
    reloads: u64,
    cows: u64,
    dedups: u64,
    prefetch_hints: u64,
    closed: bool,
}

/// A model's pool of KV blocks. See the module comment.
pub struct KvPool {
    state: Mutex<State>,
    storage: Arc<dyn KvStorage>,
    b: usize,
    max_blocks: usize,
    format: String,
}

impl KvPool {
    /// `new KvPool(storage, maxBlocks, format)`: `max_blocks` is the most blocks ever resident at once; `format` describes
    /// the row layout (dtype, layers, widths): spill files of another format are not read.
    pub fn new(storage: Arc<dyn KvStorage>, max_blocks: usize, format: impl Into<String>) -> Result<Arc<KvPool>, KvError> {
        if max_blocks < 1 {
            return Err(KvError::Invalid("a KV pool needs at least one block".into()));
        }
        if max_blocks > u32::MAX as usize {
            return Err(KvError::Invalid("block ids are 32 bits wide".into()));
        }
        let b = storage.block_tokens();
        let mut arena = Arena::new();
        let root = arena.insert(None, Box::new([]), ROOT_HASH, u32::MAX);
        let st = State {
            storage: storage.clone(),
            b,
            max_blocks,
            hot_cap: max_blocks,
            refs: vec![0; max_blocks],
            owner: vec![None; max_blocks],
            arena,
            root,
            high_water: 0,
            free: Vec::with_capacity(64),
            used: 0,
            cached: 0,
            tick: 0,
            evictable: BTreeSet::new(),
            spill: None,
            reclaimer: None,
            sharing: true,
            prefetch: true,
            spill_buf: Vec::new(),
            evictions: 0,
            spills: 0,
            reloads: 0,
            cows: 0,
            dedups: 0,
            prefetch_hints: 0,
            closed: false,
        };
        Ok(Arc::new(KvPool { state: Mutex::new(st), storage, b, max_blocks, format: format.into() }))
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Tokens per block.
    pub fn block_tokens(&self) -> usize {
        self.b
    }

    pub fn max_blocks(&self) -> usize {
        self.max_blocks
    }

    pub fn storage(&self) -> &Arc<dyn KvStorage> {
        &self.storage
    }

    /// The row layout this pool stores.
    pub fn format(&self) -> &str {
        &self.format
    }

    /// A sequence (block table) for positions `[0, max_positions)`.
    pub fn new_sequence(self: &Arc<Self>, max_positions: usize) -> PagedSequence {
        PagedSequence::new(self.clone(), max_positions)
    }

    /// Limits the blocks that are ever committed in the storage to `blocks` (the hot tier's budget): beyond it allocation
    /// evicts a cached block, which goes down to the warm and cold tiers, instead of growing. Blocks already committed stay,
    /// so lowering the cap below the high-water mark only stops further growth; raising it lets the pool grow again, up to
    /// [`KvPool::max_blocks`].
    pub fn set_hot_cap(&self, blocks: usize) {
        self.lock().hot_cap = blocks.min(self.max_blocks).max(1);
    }

    pub fn hot_cap(&self) -> usize {
        self.lock().hot_cap
    }

    /// Whether `match` asks the spill store to prefetch the blocks a prompt will adopt.
    pub fn set_prefetch(&self, on: bool) {
        self.lock().prefetch = on;
    }

    /// Blocks committed in the storage so far (the high-water mark of ids ever handed out).
    pub fn committed_blocks(&self) -> usize {
        self.lock().high_water
    }

    /// Registers who can give blocks back under memory pressure; `None` = nobody.
    pub fn set_reclaimer(&self, r: Option<Reclaimer>) {
        self.lock().reclaimer = r;
    }

    /// Where evicted blocks go; `None` = they are dropped.
    pub fn set_spill(&self, spill: Option<Arc<dyn KvSpill>>) {
        self.lock().spill = spill;
    }

    pub fn spill(&self) -> Option<Arc<dyn KvSpill>> {
        self.lock().spill.clone()
    }

    /// Whether sequences adopt blocks of the tree and publish their own (`backend.kv-prefix-share`).
    pub fn set_sharing(&self, on: bool) {
        self.lock().sharing = on;
    }

    pub fn sharing(&self) -> bool {
        self.lock().sharing
    }

    /// References to block `b` (tests and traces).
    pub fn refs(&self, b: u32) -> u32 {
        self.lock().refs[b as usize]
    }

    /// Whether writing into block `b` would be visible to someone else: referenced twice or published.
    pub fn is_shared(&self, b: u32) -> bool {
        self.lock().shared(b)
    }

    /// The longest prefix of `tokens[0 .. max)` the tree (and the spill store) holds, to the token.
    pub fn match_prefix(&self, tokens: &[i32], max: usize) -> Match {
        self.lock().match_prefix(tokens, max)
    }

    /// Writes the blocks of the tree path of `tokens[0 .. n)` that the spill store does not hold yet, keeping them
    /// resident: a saved session in the block files' format (docs/26 §26.2.5). Reloading it needs no file of its own: the
    /// tokens find the blocks by their path hashes. Blocks beyond the first one the tree (or the store) lacks are not
    /// written. Returns the number of blocks written.
    pub fn persist(&self, tokens: &[i32], n: usize) -> usize {
        self.lock().persist(tokens, n)
    }

    /// Moves everything the warm tier holds to the block files, so that it survives a restart.
    pub fn flush_spill(&self) {
        let sp = self.lock().spill.clone();
        if let Some(sp) = sp {
            sp.flush();
        }
    }

    pub fn stats(&self) -> Stats {
        self.lock().stats()
    }

    /// Blocks in memory that hold data (referenced or cached).
    pub fn resident_blocks(&self) -> usize {
        let st = self.lock();
        st.high_water - st.free.len()
    }

    /// Nodes of the prefix tree, the root not counted.
    pub fn tree_nodes(&self) -> usize {
        self.lock().arena.len() - 1
    }

    /// Drops every cached (unreferenced) block, spilling them if there is a store. For tests and for flushing to disk.
    pub fn evict_all_cached(&self) -> usize {
        self.lock().evict_all_cached()
    }

    /// Flushes the spill store (the warm tier writes what it holds to the files) and releases the storage. Idempotent.
    pub fn close(&self) {
        let mut st = self.lock();
        if st.closed {
            return;
        }
        st.closed = true;
        if let Some(sp) = st.spill.clone() {
            sp.close();
        }
        st.storage.close();
    }

    // ----- used by the sequences (the guard is taken there)

    pub(crate) fn same_pool(&self, o: &KvPool) -> bool {
        std::ptr::eq(self, o)
    }
}

impl Drop for KvPool {
    fn drop(&mut self) {
        self.close();
    }
}

impl State {
    fn key(&self, id: NodeId) -> EvictKey {
        let n = self.arena.get(id);
        EvictKey { tick: n.tick, deeper_first: Reverse(n.depth), serial: n.serial, id }
    }

    // ------------------------------------------------------------------ blocks

    /// A fresh block with one reference (the caller's), private. Evicts the least recently used cached block if needed.
    pub(crate) fn alloc(&mut self) -> Result<u32, KvPoolExhausted> {
        let b = loop {
            if let Some(b) = self.free.pop() {
                break b;
            } else if self.high_water < self.hot_cap {
                let b = self.high_water as u32;
                self.high_water += 1;
                self.storage.grow(self.high_water);
                break b;
            } else if let Some(b) = self.evict_one() {
                break b;
            } else {
                if let Some(rc) = self.reclaimer.clone()
                    && rc(&mut PoolGuard { st: self }) {
                        continue; // idle holders gave blocks back: start over (they may be free ones)
                    }
                return Err(KvPoolExhausted(format!(
                    "the KV pool is full: all {} blocks of {} positions are in use by running sequences; raise {} or lower the context / slots",
                    self.hot_cap,
                    self.b,
                    if self.hot_cap < self.max_blocks { "backend.kv-hot-mb" } else { "backend.kv-pool-tokens" }
                )));
            }
        };
        self.refs[b as usize] = 1;
        self.owner[b as usize] = None;
        self.used += 1;
        Ok(b)
    }

    pub(crate) fn retain(&mut self, b: u32) {
        let bi = b as usize;
        let was = self.refs[bi];
        self.refs[bi] += 1;
        if was == 0
            && let Some(n) = self.owner[bi] {
                self.cached -= 1;
                self.used += 1;
                let k = self.key(n);
                self.evictable.remove(&k);
            }
    }

    pub(crate) fn release(&mut self, b: u32) {
        let bi = b as usize;
        assert!(self.refs[bi] > 0, "release of unreferenced block {b}");
        self.refs[bi] -= 1;
        if self.refs[bi] > 0 {
            return;
        }
        self.used -= 1;
        if let Some(n) = self.owner[bi] {
            self.cached += 1;
            if self.arena.get(n).res_children == 0 {
                let k = self.key(n);
                self.evictable.insert(k);
            }
        } else {
            self.free.push(b);
        }
    }

    pub(crate) fn shared(&self, b: u32) -> bool {
        self.refs[b as usize] > 1 || self.owner[b as usize].is_some()
    }

    pub(crate) fn copy_rows(&mut self, src: u32, dst: u32, rows: usize) {
        self.storage.copy(src, dst, rows);
        self.cows += 1;
    }

    fn ensure_spill_buf(&mut self) {
        if self.spill_buf.is_empty() {
            self.spill_buf = vec![0u8; self.storage.spill_bytes()];
        }
    }

    /// Takes the least recently used evictable block (writing it to the spill store), or `None` if none can go.
    fn evict_one(&mut self) -> Option<u32> {
        let key = self.evictable.pop_first()?;
        let n = key.id;
        let b = self.arena.get(n).block;
        if let Some(sp) = self.spill.clone() {
            self.ensure_spill_buf();
            self.storage.save(b, &mut self.spill_buf);
            let node = self.arena.get(n);
            if sp.put(node.hash, &node.tokens, &self.spill_buf) {
                self.spills += 1;
            }
        }
        let p = self.arena.get(n).parent.expect("an evictable node has a parent");
        self.arena.remove_child_and_free(p, n);
        if p != self.root && self.arena.get(p).res_children == 0 && self.refs[self.arena.get(p).block as usize] == 0 {
            let k = self.key(p);
            self.evictable.insert(k);
        }
        self.owner[b as usize] = None;
        self.cached -= 1;
        self.evictions += 1;
        Some(b)
    }

    /// Makes `c` a resident child of `parent`, which can no longer be evicted before it.
    fn attach(&mut self, parent: NodeId, c: NodeId) {
        if parent != self.root {
            let k = self.key(parent);
            self.evictable.remove(&k);
        }
        self.arena.add_child(parent, c);
    }

    fn touch(&mut self, n: NodeId, t: u64) {
        if self.arena.get(n).tick == t {
            return;
        }
        let k = self.key(n);
        let was = self.evictable.remove(&k);
        self.arena.get_mut(n).tick = t;
        if was {
            let k = self.key(n);
            self.evictable.insert(k);
        }
    }

    /// Returns an allocated, never published block to the free list.
    fn drop_raw(&mut self, b: u32) {
        self.refs[b as usize] = 0;
        self.used -= 1;
        self.free.push(b);
    }

    // ------------------------------------------------------------------ the tree

    pub(crate) fn match_prefix(&mut self, tokens: &[i32], max: usize) -> Match {
        if !self.sharing || max == 0 {
            return Match::default();
        }
        let b = self.b;
        self.tick += 1;
        let t = self.tick;
        let mut node = self.root;
        let mut i = 0;
        while i + b <= max {
            let Some(c) = self.arena.find(node, tokens, i, b) else { break };
            self.touch(c, t);
            node = c;
            i += b;
        }
        let mut spilled = 0;
        if let Some(sp) = self.spill.clone() {
            let mut h = self.arena.get(node).hash;
            let hint = self.prefetch;
            while i + b <= max {
                let ph = path_hash(h, &tokens[i..i + b]);
                if !sp.has(ph) {
                    break;
                }
                if hint {
                    // the prompt that asked will adopt this block next: have the store bring it closer
                    sp.prefetch(ph, &tokens[i..i + b], self.storage.spill_bytes());
                    self.prefetch_hints += 1;
                }
                h = ph;
                i += b;
                spilled += b;
            }
        }
        if spilled == 0 && i < max {
            // the rest may share the start of a resident block: copy on adopt
            let (l, _) = self.best_partial(node, tokens, i, b.min(max - i));
            i += l;
        }
        Match { tokens: i, spilled }
    }

    /// Length of the longest common start of `tokens[off .. off + want)` and a child of `node`, and that child (the first
    /// one of the longest).
    fn best_partial(&self, node: NodeId, tokens: &[i32], off: usize, want: usize) -> (usize, Option<NodeId>) {
        if want == 0 {
            return (0, None);
        }
        let mut best = 0;
        let mut which = None;
        for &c in self.arena.kids_starting(node, tokens[off]) {
            let ct = &self.arena.get(c).tokens;
            let k = ct.iter().zip(&tokens[off..off + want]).take_while(|(a, b)| a == b).count();
            if k > best {
                best = k;
                which = Some(c);
            }
        }
        (best, which)
    }

    /// Makes `tbl` the path of `tokens[0 .. n)`: the blocks of the tree (retained; spilled ones are read back into fresh
    /// blocks) and, for a last part that is less than a block or shares only the start of one, a private copy of that
    /// block's first rows. Returns how many leading tokens the table holds now.
    pub(crate) fn adopt(&mut self, tbl: &mut Table, tokens: &[i32], n: usize) -> usize {
        if !self.sharing || !tbl.shareable || n == 0 {
            return 0;
        }
        let b = self.b;
        self.tick += 1;
        let t = self.tick;
        let mut node = self.root;
        let mut i = 0;
        let full = n / b;
        while i < full {
            let Some(c) = self.arena.find(node, tokens, i * b, b) else { break };
            self.touch(c, t);
            let blk = self.arena.get(c).block;
            self.place(tbl, i, blk, true);
            node = c;
            i += 1;
        }
        // what the sequence holds past the shared part is replaced anyway: free it first, so that reading spilled blocks
        // back can evict it (a full pool whose only evictable blocks are this sequence's old tail would run out)
        self.table_drop_from(tbl, i);
        if let Some(sp) = self.spill.clone() {
            while i < full {
                let off = i * b;
                let ph = path_hash(self.arena.get(node).hash, &tokens[off..off + b]);
                if !sp.has(ph) {
                    break;
                }
                let Ok(blk) = self.alloc() else { break };
                self.ensure_spill_buf();
                let tk: Box<[i32]> = tokens[off..off + b].into();
                if !sp.get(ph, &tk, &mut self.spill_buf) {
                    sp.remove(ph);
                    self.drop_raw(blk);
                    break;
                }
                self.storage.load(blk, &self.spill_buf);
                self.reloads += 1;
                sp.remove(ph);
                let c = self.arena.insert(Some(node), tk, ph, blk);
                self.arena.get_mut(c).tick = t;
                self.owner[blk as usize] = Some(c);
                self.attach(node, c);
                self.place(tbl, i, blk, false); // takes over alloc's reference
                node = c;
                i += 1;
            }
        }
        let mut got = i * b;
        let want = b.min(n - got);
        let (l, cand) = self.best_partial(node, tokens, got, want);
        if l > 0 {
            let c = cand.expect("a partial match has a node");
            self.touch(c, t);
            let src = self.arena.get(c).block;
            self.retain(src); // alloc below may evict: keep the source
            if let Ok(blk) = self.alloc() {
                self.storage.copy(src, blk, l);
                self.cows += 1;
                self.place(tbl, i, blk, false);
                got += l;
                i += 1;
            } // else: adopt what is whole
            self.release(src);
        }
        self.table_drop_from(tbl, i);
        tbl.length = got;
        got
    }

    /// Puts physical block `blk` at logical `i` of `tbl`; `retain` when the caller holds no reference of its own.
    fn place(&mut self, tbl: &mut Table, i: usize, blk: u32, retain: bool) {
        if i < tbl.blocks && tbl.table[i] == blk {
            if !retain {
                self.release(blk); // the caller's reference duplicates the table's
            }
            return;
        }
        if retain {
            self.retain(blk);
        }
        self.table_put(tbl, i, blk);
    }

    /// Publishes the full blocks of `tbl` that hold `tokens[0 .. n)`: each becomes (or already is) the node of its path.
    /// When the tree already has a block for the path, the sequence switches to it and its own copy is freed.
    pub(crate) fn publish(&mut self, tbl: &mut Table, tokens: &[i32], n: usize) {
        if !self.sharing || !tbl.shareable {
            return;
        }
        let b = self.b;
        self.tick += 1;
        let t = self.tick;
        let mut node = self.root;
        let full = (n / b).min(tbl.blocks);
        let sp = self.spill.clone();
        for i in 0..full {
            let blk = tbl.table[i];
            let c = if let Some(c) = self.arena.find(node, tokens, i * b, b) {
                self.touch(c, t);
                let cb = self.arena.get(c).block;
                if cb != blk {
                    self.place(tbl, i, cb, true); // releases blk
                    self.dedups += 1;
                }
                c
            } else {
                if self.owner[blk as usize].is_some() {
                    return; // blk is published under another path: the table does not match tokens
                }
                let tk: Box<[i32]> = tokens[i * b..(i + 1) * b].into();
                let ph = path_hash(self.arena.get(node).hash, &tk);
                let c = self.arena.insert(Some(node), tk, ph, blk);
                self.arena.get_mut(c).tick = t;
                self.owner[blk as usize] = Some(c);
                self.attach(node, c);
                if let Some(sp) = &sp {
                    sp.remove(ph);
                }
                c
            };
            node = c;
        }
    }

    pub(crate) fn persist(&mut self, tokens: &[i32], n: usize) -> usize {
        let Some(sp) = self.spill.clone() else { return 0 };
        if !self.sharing {
            return 0;
        }
        let b = self.b;
        let mut node = self.root;
        let mut written = 0;
        let mut i = 0;
        while i + b <= n {
            let Some(c) = self.arena.find(node, tokens, i, b) else { break };
            let (hash, blk) = {
                let nd = self.arena.get(c);
                (nd.hash, nd.block)
            };
            if !sp.has(hash) {
                self.ensure_spill_buf();
                self.storage.save(blk, &mut self.spill_buf);
                if sp.put(hash, &self.arena.get(c).tokens, &self.spill_buf) {
                    written += 1;
                    self.spills += 1;
                }
            }
            node = c;
            i += b;
        }
        written
    }

    pub(crate) fn stats(&self) -> Stats {
        let sp = &self.spill;
        let resident = self.high_water - self.free.len();
        let rb = self.storage.resident_bytes();
        Stats {
            block_tokens: self.b,
            max_blocks: self.max_blocks,
            resident_blocks: resident,
            used_blocks: self.used,
            cached_blocks: self.cached,
            free_blocks: self.free.len(),
            resident_bytes: resident as u64 * rb,
            evictions: self.evictions,
            spills: self.spills,
            reloads: self.reloads,
            copies_on_write: self.cows,
            dedups: self.dedups,
            spill_files: sp.as_ref().map_or(0, |s| s.files()),
            spill_bytes: sp.as_ref().map_or(0, |s| s.bytes()),
            hot_cap: self.hot_cap,
            committed_blocks: self.high_water,
            committed_bytes: self.high_water as u64 * rb,
            prefetch_hints: self.prefetch_hints,
        }
    }

    fn evict_all_cached(&mut self) -> usize {
        let mut n = 0;
        while let Some(b) = self.evict_one() {
            self.free.push(b);
            n += 1;
        }
        n
    }

    // ------------------------------------------------------------------ the sequence's table (Java KvSequence, under the pool's monitor)

    /// Sets logical block `i` (an existing entry or the next one), releasing what was there.
    pub(crate) fn table_put(&mut self, tbl: &mut Table, i: usize, blk: u32) {
        if i < tbl.blocks {
            self.release(tbl.table[i]);
        } else if i == tbl.blocks {
            tbl.blocks += 1;
        } else {
            panic!("table gap at {i} ({} blocks)", tbl.blocks);
        }
        tbl.table[i] = blk;
        tbl.notify(i, blk);
    }

    /// Releases the entries `>= n`.
    pub(crate) fn table_drop_from(&mut self, tbl: &mut Table, n: usize) {
        while tbl.blocks > n {
            tbl.blocks -= 1;
            self.release(tbl.table[tbl.blocks]);
        }
    }

    /// `KvSequence.beginWrite` after its argument check.
    pub(crate) fn begin_write(&mut self, tbl: &mut Table, pos: usize, n: usize) -> Result<(), KvPoolExhausted> {
        let b = self.b;
        let keep = pos.div_ceil(b);
        self.table_drop_from(tbl, keep);
        let had = tbl.blocks;
        let need = (pos + n).div_ceil(b);
        while tbl.blocks < need {
            let blk = self.alloc()?;
            tbl.table[tbl.blocks] = blk;
            tbl.notify(tbl.blocks, blk);
            tbl.blocks += 1;
        }
        let j = pos / b;
        if !pos.is_multiple_of(b) && j < had {
            // the block that holds [.., pos) keeps those rows and takes the new ones
            let blk = tbl.table[j];
            if self.shared(blk) {
                let nb = self.alloc()?;
                self.copy_rows(blk, nb, pos % b);
                self.release(blk);
                tbl.table[j] = nb;
                tbl.notify(j, nb);
            }
        }
        tbl.length = pos + n;
        Ok(())
    }

    pub(crate) fn truncate(&mut self, tbl: &mut Table, n: usize) {
        let keep = n.div_ceil(self.b);
        self.table_drop_from(tbl, keep);
        tbl.length = tbl.length.min(n);
    }

    pub(crate) fn share_from(&mut self, dst: &mut Table, src: &Table, n: usize) {
        let need = n.div_ceil(self.b);
        for i in 0..need {
            let blk = src.table[i];
            if i < dst.blocks && dst.table[i] == blk {
                continue;
            }
            self.retain(blk);
            self.table_put(dst, i, blk);
        }
        self.table_drop_from(dst, need);
        dst.length = n;
    }
}
