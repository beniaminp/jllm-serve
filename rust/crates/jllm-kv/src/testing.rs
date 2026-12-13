//! Test support: a [`KvStorage`] whose "rows" are one `u64` per position, built on the real
//! [`BlockStore`](crate::store::BlockStore), and the helpers of `KvPoolTest.java` (`fill`, `holds`, `tokens`).
//!
//! The row of a position is the rolling hash of the tokens up to it (like a real key, a row depends on the whole prefix), so
//! every sharing mistake in the pool shows up as a wrong row. Public so that other crates' tests (the CPU backend's paged
//! cache, the engine) can use a pool without a model. Not for production use.
#![allow(unsafe_code)] // the calls into the block store, each justified below

use crate::error::KvError;
use crate::sequence::PagedSequence;
use crate::storage::KvStorage;
use crate::store::BlockStore;
use std::sync::atomic::{AtomicUsize, Ordering};

/// One `u64` per position; `capacity` blocks are addressable up front (so `grow` only checks).
pub struct RowStorage {
    store: BlockStore,
    b: usize,
    capacity: usize,
    /// How many `copy` calls happened (`FakeStorage.copies`).
    pub copies: AtomicUsize,
}

impl RowStorage {
    pub fn new(block_tokens: usize, capacity: usize) -> RowStorage {
        RowStorage {
            store: BlockStore::new(block_tokens * 8, capacity).expect("block store"),
            b: block_tokens,
            capacity,
            copies: AtomicUsize::new(0),
        }
    }

    pub fn copies(&self) -> usize {
        self.copies.load(Ordering::Relaxed)
    }

    /// The row `r` of block `block`. The caller holds a reference to the block and nobody writes it (the tests' protocol).
    pub fn row(&self, block: u32, r: usize) -> u64 {
        // SAFETY: the tests only read blocks their sequence holds, while no writer runs (checked by the debug flags).
        let g = unsafe { self.store.read(block) };
        u64::from_le_bytes(g[r * 8..r * 8 + 8].try_into().unwrap())
    }

    /// Writes row `r` of block `block`, which the caller holds privately (after `begin_write`).
    pub fn set_row(&self, block: u32, r: usize, v: u64) {
        // SAFETY: only called for the blocks `begin_write` made private to the calling sequence.
        let mut g = unsafe { self.store.write(block) };
        g[r * 8..r * 8 + 8].copy_from_slice(&v.to_le_bytes());
    }

    pub fn store(&self) -> &BlockStore {
        &self.store
    }
}

impl KvStorage for RowStorage {
    fn block_tokens(&self) -> usize {
        self.b
    }

    fn spill_bytes(&self) -> usize {
        self.b * 8
    }

    fn resident_bytes(&self) -> u64 {
        self.b as u64 * 8
    }

    fn grow(&self, blocks: usize) {
        assert!(blocks <= self.capacity, "fake storage too small");
    }

    fn copy(&self, src: u32, dst: u32, rows: usize) {
        // SAFETY: the pool calls this with `src` retained or shared-immutable and `dst` freshly allocated (private).
        unsafe { self.store.copy_bytes(src, dst, rows * 8) };
        self.copies.fetch_add(1, Ordering::Relaxed);
    }

    fn save(&self, block: u32, dst: &mut [u8]) {
        // SAFETY: the pool saves a block it evicts (nobody holds it) or persists (published-immutable).
        let g = unsafe { self.store.read(block) };
        dst.copy_from_slice(&g[..self.b * 8]);
    }

    fn load(&self, block: u32, src: &[u8]) {
        // SAFETY: the pool loads into a block it just allocated (private).
        let mut g = unsafe { self.store.write(block) };
        g[..self.b * 8].copy_from_slice(src);
    }
}

/// The row value of every position of `t`: depends on every token up to it.
pub fn row_values(t: &[i32]) -> Vec<u64> {
    let mut h: u64 = 1469598103934665603;
    t.iter()
        .enumerate()
        .map(|(i, &x)| {
            h = (h ^ (i64::from(x) + 1) as u64).wrapping_mul(1099511628211).wrapping_add(i as u64);
            h
        })
        .collect()
}

/// A deterministic token sequence (splitmix64), ids below 1000.
pub fn tokens(seed: u64, n: usize) -> Vec<i32> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(12345);
    (0..n)
        .map(|_| {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) % 1000) as i32
        })
        .collect()
}

/// `t[..n]` followed by `b` (`KvPoolTest.concat`).
pub fn concat(a: &[i32], n: usize, b: &[i32]) -> Vec<i32> {
    let mut r = a[..n].to_vec();
    r.extend_from_slice(b);
    r
}

/// Writes the rows of `t[from, to)` the way a forward pass does.
pub fn fill(st: &RowStorage, s: &mut PagedSequence, t: &[i32], from: usize, to: usize) -> Result<(), KvError> {
    s.begin_write(from, to - from)?;
    let v = row_values(t);
    let b = s.block_tokens();
    for (p, &val) in v.iter().enumerate().take(to).skip(from) {
        st.set_row(s.block(p / b), p % b, val);
    }
    Ok(())
}

/// Whether positions `[0, n)` of the sequence hold the rows of `t`.
pub fn holds(st: &RowStorage, s: &PagedSequence, t: &[i32], n: usize) -> bool {
    let v = row_values(t);
    let b = s.block_tokens();
    (0..n).all(|p| st.row(s.block(p / b), p % b) == v[p])
}
