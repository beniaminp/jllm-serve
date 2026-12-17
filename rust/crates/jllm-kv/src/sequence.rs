//! Port of `kv/KvSequence.java`: one slot's view of a [`KvPool`], a *block table*.
//!
//! Two items live here:
//!
//! * [`KvSequence`], the trait the `Backend` trait of `jllm-model` refers to (package K0). Its four required methods are
//!   unchanged, so mocks and backends written against K0 still compile. K1 adds only provided methods, with "not paged"
//!   defaults: [`KvSequence::as_paged`] / [`KvSequence::as_paged_mut`] give the engine the full API of the real sequence
//!   through the trait object a backend returns (`SlotState::kv_sequence_mut`); a mock returns `None`.
//!   **C4 / C5 / X3 adapt by:** implementing `as_paged` / `as_paged_mut` (`Some(&self.seq)`) on their slot's sequence
//!   adapter, or by returning the [`PagedSequence`] itself as the trait object; nothing else changes.
//! * [`PagedSequence`], the real thing: a table of physical block ids plus the number of valid positions. A backend owns
//!   exactly one. Mutating methods are called by the thread that runs the slot (the engine's lock) and take the pool's lock
//!   for everything that touches shared state.
//!
//! # The contract between a backend and its sequence
//!
//! 1. Before a forward pass writes positions `[pos, pos + n)`, the backend calls [`PagedSequence::begin_write`]. It releases
//!    the blocks wholly after `pos` (positions past the new write are invalid anyway: speculation rollback, a retried
//!    prompt), makes the block that contains `pos` private when someone else can see it (copy on write), and allocates the
//!    blocks up to `pos + n - 1`. After it every table entry `[0, ceil((pos + n) / B))` is a block this sequence may read,
//!    and those covering `[pos, pos + n)` are private, so kernels write straight into them.
//! 2. Kernels address position `p` at row `p % B` of the physical block `block(p / B)`. The table is the only
//!    indirection; [`PagedSequence::table`] hands out the live entries and a [`TableSink`] mirrors every change into a
//!    device buffer (the Metal backend).
//! 3. The engine calls `match_prefix` / `adopt` before prefilling a prompt (the tree may hold a longer prefix than this
//!    slot's own cache) and `publish` when tokens are final, which makes full blocks shareable and immutable.
//!
//! Rust differences: positions are `usize`; block ids `u32`; `close()` is `Drop` (which releases every block, so a leaked
//! sequence cannot leak blocks; do not drop one inside a [`Reclaimer`](crate::Reclaimer) call, which holds the pool's
//! lock); `TableSink` is a boxed closure that runs under the pool's lock and must not call back into the pool.
#![forbid(unsafe_code)]

use crate::error::KvError;
use crate::pool::{KvPool, Match};
use crate::reports;
use jllm_base::Value;
use std::sync::Arc;

/// One conversation's view of the paged KV cache: its block table and the pool behind it.
///
/// Implemented by the real sequence of K1 ([`PagedSequence`]) and by test doubles. `Send` because a slot (and so its
/// sequence) moves between the scheduler's threads.
pub trait KvSequence: Send {
    /// Tokens per block of the pool (`KvSequence.blockTokens()`).
    fn block_tokens(&self) -> usize;

    /// Positions that can be held at most (`KvSequence.maxPositions()`).
    fn max_positions(&self) -> usize;

    /// Positions written so far (`KvSequence.length()`).
    fn length(&self) -> usize;

    /// `KvReports.pool(pool())`: the JSON-ready description of the pool this sequence lives in (blocks, tiers,
    /// counters), the default content of `Backend.memoryReport()`.
    fn pool_report(&self) -> Value;

    /// The full paged API (`adopt`, `publish`, `truncate`, `suspend`, ...) when this is a [`PagedSequence`], or `None`
    /// for a test double that only has the four methods above.
    fn as_paged(&self) -> Option<&PagedSequence> {
        None
    }

    /// The same, mutable.
    fn as_paged_mut(&mut self) -> Option<&mut PagedSequence> {
        None
    }
}

/// Told about every change of the table, so a device copy can follow (`KvSequence.TableSink`): `(logical, block)`.
/// Called under the pool's lock. `Sync` lets a sequence be shared immutably with the CPU / GPU kernel threads (which
/// only read its table, never the sink).
pub type TableSink = Box<dyn FnMut(usize, u32) + Send + Sync>;

/// The table itself, separate from the pool handle so that the pool's `State` methods can work on it under the lock.
pub(crate) struct Table {
    pub table: Vec<u32>,
    pub blocks: usize,
    pub length: usize,
    pub shareable: bool,
    pub sink: Option<TableSink>,
}

impl Table {
    pub(crate) fn notify(&mut self, i: usize, b: u32) {
        if let Some(s) = self.sink.as_mut() {
            s(i, b);
        }
    }
}

/// What [`PagedSequence::suspend`] leaves of a paused sequence: the number of valid positions and the one block that
/// cannot be found again through the tree, the partly filled last one (its reference is kept).
#[derive(Debug)]
#[must_use = "pass it to PagedSequence::resume or PagedSequence::discard, or its tail block stays referenced"]
pub struct Suspended {
    positions: usize,
    full_blocks: usize,
    tail: Option<u32>,
}

impl Suspended {
    /// Positions that were valid.
    pub fn positions(&self) -> usize {
        self.positions
    }
}

/// One slot's block table in a [`KvPool`].
pub struct PagedSequence {
    pool: Arc<KvPool>,
    b: usize,
    max_positions: usize,
    t: Table,
}

impl PagedSequence {
    pub(crate) fn new(pool: Arc<KvPool>, max_positions: usize) -> Self {
        let b = pool.block_tokens();
        let t = Table { table: vec![0; max_positions.div_ceil(b)], blocks: 0, length: 0, shareable: true, sink: None };
        PagedSequence { pool, b, max_positions, t }
    }

    pub(crate) fn table_mut(&mut self) -> &mut Table {
        &mut self.t
    }

    pub fn pool(&self) -> &Arc<KvPool> {
        &self.pool
    }

    pub fn block_tokens(&self) -> usize {
        self.b
    }

    /// Most positions the sequence can hold.
    pub fn max_positions(&self) -> usize {
        self.max_positions
    }

    /// Positions whose rows are valid (the end of the last `begin_write`).
    pub fn length(&self) -> usize {
        self.t.length
    }

    /// Logical blocks in the table.
    pub fn blocks(&self) -> usize {
        self.t.blocks
    }

    /// The physical block of logical block `i` (`i < blocks()`).
    pub fn block(&self, i: usize) -> u32 {
        assert!(i < self.t.blocks, "logical block {i} of {}", self.t.blocks);
        self.t.table[i]
    }

    /// The live table: entries `[0, blocks())`, read-only for callers.
    pub fn table(&self) -> &[u32] {
        &self.t.table[..self.t.blocks]
    }

    /// Mirrors table changes (including the entries already there) into a device buffer.
    pub fn set_sink(&mut self, sink: Option<TableSink>) {
        let _pool = self.pool.lock(); // the sink runs under the pool's lock, so changing it takes it too
        self.t.sink = sink;
        for i in 0..self.t.blocks {
            let b = self.t.table[i];
            self.t.notify(i, b);
        }
    }

    /// Whether this sequence takes part in sharing: when false `adopt` finds nothing and `publish` does nothing. Off for a
    /// sequence whose rows do not depend on the tokens alone (pictures, custom rotary positions).
    pub fn shareable(&self) -> bool {
        self.t.shareable
    }

    pub fn set_shareable(&mut self, on: bool) {
        self.t.shareable = on;
    }

    // ------------------------------------------------------------------ writing

    /// Prepares the table for a forward pass that writes positions `[pos, pos + n)` and declares the sequence's valid
    /// positions to be `[0, pos + n)` afterwards. On `Exhausted` the blocks allocated so far stay in the table.
    pub fn begin_write(&mut self, pos: usize, n: usize) -> Result<(), KvError> {
        if pos + n > self.max_positions {
            return Err(KvError::Invalid(format!(
                "positions [{pos}, {}) do not fit a sequence of {}",
                pos + n,
                self.max_positions
            )));
        }
        let mut st = self.pool.lock();
        st.begin_write(&mut self.t, pos, n)?;
        Ok(())
    }

    /// Forgets the positions `>= n`: whole blocks beyond are released.
    pub fn truncate(&mut self, n: usize) {
        self.pool.lock().truncate(&mut self.t, n);
    }

    /// Releases every block.
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    // ------------------------------------------------------------------ sharing

    /// How many leading tokens of `tokens[0 .. max)` the pool's tree (and spill store) can supply. A snapshot: eviction by
    /// another slot may change it, so `adopt` may return less.
    pub fn match_prefix(&self, tokens: &[i32], max: usize) -> usize {
        self.match_detail(tokens, max).tokens
    }

    /// [`PagedSequence::match_prefix`] with the part that has to come back from disk.
    pub fn match_detail(&self, tokens: &[i32], max: usize) -> Match {
        if self.t.shareable { self.pool.match_prefix(tokens, max) } else { Match::default() }
    }

    /// Makes this sequence hold the rows of `tokens[0 .. n)` as the tree has them (shared blocks are retained, not copied;
    /// a last partial block is copied). Blocks the sequence holds beyond are released. Returns the number of leading
    /// positions now valid, at most `n`; 0 leaves the sequence untouched.
    pub fn adopt(&mut self, tokens: &[i32], n: usize) -> usize {
        if !self.t.shareable {
            return 0;
        }
        let n = n.min(self.max_positions);
        self.pool.lock().adopt(&mut self.t, tokens, n)
    }

    /// Makes the full blocks holding `tokens[0 .. n)` (those below `length`) shareable.
    pub fn publish(&mut self, tokens: &[i32], n: usize) {
        let n = n.min(self.t.length);
        self.pool.lock().publish(&mut self.t, tokens, n);
    }

    /// Takes over the first `n` positions of `o`'s blocks (retained: a copy is made on the first write).
    pub fn share_from(&mut self, o: &PagedSequence, n: usize) -> Result<(), KvError> {
        if !self.pool.same_pool(&o.pool) {
            return Err(KvError::Invalid("sequences of different pools cannot share blocks".into()));
        }
        if n.div_ceil(self.b) > o.t.blocks {
            return Err(KvError::Invalid(format!("cannot share {n} positions of a table of {} blocks", o.t.blocks)));
        }
        self.pool.lock().share_from(&mut self.t, &o.t, n);
        Ok(())
    }

    /// A second sequence that holds the first `n` positions of this one's blocks (retained: a writer copies a shared block
    /// first), so another thread can read them (a background save) while this sequence goes on. Drop it when done.
    pub fn snapshot(&self, n: usize) -> Result<PagedSequence, KvError> {
        let mut copy = self.pool.new_sequence(n.max(1));
        copy.share_from(self, n)?;
        Ok(copy)
    }

    // ------------------------------------------------------------------ pausing a generation (docs/25)

    /// Whether `suspend` can give the blocks back and `resume` find them again: the sequence shares through the tree (rows
    /// that are a function of the tokens alone) and the pool has sharing on.
    pub fn suspendable(&self) -> bool {
        self.t.shareable && self.pool.sharing()
    }

    /// Pauses the sequence at `n` valid positions (tokens `tokens[0 .. n)`): its full blocks are published and released, so
    /// they are ordinary cached blocks that the pool may evict (and spill to disk) when it needs room, while another
    /// conversation runs; only the last partly filled block, at most `B - 1` rows, is kept. The table is empty afterwards;
    /// [`PagedSequence::resume`] brings the rows back.
    pub fn suspend(&mut self, tokens: &[i32], n: usize) -> Result<Suspended, KvError> {
        let mut st = self.pool.lock();
        if n > self.t.length {
            return Err(KvError::Invalid(format!("cannot suspend {n} positions of a sequence with {}", self.t.length)));
        }
        st.truncate(&mut self.t, n);
        st.publish(&mut self.t, tokens, n);
        let full = n / self.b;
        let tail = if !n.is_multiple_of(self.b) { Some(self.t.table[full]) } else { None };
        for i in 0..full {
            st.release(self.t.table[i]);
        }
        self.t.blocks = 0;
        self.t.length = 0;
        Ok(Suspended { positions: n, full_blocks: full, tail })
    }

    /// Takes the rows of a suspended sequence back: the full blocks come from the tree (reading spilled ones from disk) and
    /// the kept tail block is put after them. Returns the positions valid now: `s.positions()` when everything came back,
    /// else fewer (a block was evicted without a store, or the pool is full), and the caller computes the rest again from
    /// the tokens.
    pub fn resume(&mut self, s: Suspended, tokens: &[i32]) -> usize {
        let mut st = self.pool.lock();
        let got = if s.full_blocks == 0 { 0 } else { st.adopt(&mut self.t, tokens, s.full_blocks * self.b) };
        if got == s.full_blocks * self.b
            && let Some(tail) = s.tail {
                st.table_put(&mut self.t, s.full_blocks, tail);
                self.t.length = s.positions;
                return s.positions;
            }
        if let Some(tail) = s.tail {
            st.release(tail);
        }
        got
    }

    /// Gives up a suspended state without resuming: releases its tail block.
    pub fn discard(&mut self, s: Suspended) {
        if let Some(tail) = s.tail {
            self.pool.lock().release(tail);
        }
    }
}

impl Drop for PagedSequence {
    fn drop(&mut self) {
        self.clear();
    }
}

impl KvSequence for PagedSequence {
    fn block_tokens(&self) -> usize {
        self.b
    }

    fn max_positions(&self) -> usize {
        self.max_positions
    }

    fn length(&self) -> usize {
        self.t.length
    }

    fn pool_report(&self) -> Value {
        reports::pool(&self.pool)
    }

    fn as_paged(&self) -> Option<&PagedSequence> {
        Some(self)
    }

    fn as_paged_mut(&mut self) -> Option<&mut PagedSequence> {
        Some(self)
    }
}
