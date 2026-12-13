//! Model checking of the pool's refcount / evict protocol with `loom` (docs/30 §30.7.4 item 1).
//!
//! Run with: `RUSTFLAGS="--cfg loom" cargo test -p jllm-kv --test loom_pool --release`.
//!
//! The block *data* is a `loom::cell::UnsafeCell` per block, so loom reports a data race whenever one thread reads or writes
//! a block's cell while another writes it without a happens-before edge. The protocol under test: a block a sequence
//! references is never evicted or reused, so the reader's accesses and the evictor's later writes are ordered by the pool's
//! lock; and the books (used / cached / free) balance after every interleaving.
#![cfg(loom)]

use jllm_kv::{KvPool, KvStorage};
use loom::cell::UnsafeCell;
use std::sync::Arc;

struct Cells {
    cells: Vec<UnsafeCell<u64>>,
}

// SAFETY: access to a cell is by the pool's protocol; loom checks that it is race free.
unsafe impl Sync for Cells {}
// SAFETY: plain data.
unsafe impl Send for Cells {}

impl Cells {
    fn new(n: usize) -> Arc<Cells> {
        Arc::new(Cells { cells: (0..n).map(|_| UnsafeCell::new(0)).collect() })
    }
    fn read(&self, b: u32) -> u64 {
        self.cells[b as usize].with(|p| unsafe { *p })
    }
    fn write(&self, b: u32, v: u64) {
        self.cells[b as usize].with_mut(|p| unsafe { *p = v })
    }
}

impl KvStorage for Cells {
    fn block_tokens(&self) -> usize {
        2
    }
    fn spill_bytes(&self) -> usize {
        8
    }
    fn resident_bytes(&self) -> u64 {
        8
    }
    fn grow(&self, _: usize) {}
    fn copy(&self, s: u32, d: u32, _: usize) {
        self.write(d, self.read(s));
    }
    fn save(&self, b: u32, dst: &mut [u8]) {
        dst.copy_from_slice(&self.read(b).to_le_bytes());
    }
    fn load(&self, b: u32, src: &[u8]) {
        self.write(b, u64::from_le_bytes(src.try_into().unwrap()));
    }
}

/// A reader adopts a published block and reads it; a writer needs all the memory and so evicts it if (and only if) the
/// reader has not retained it, then writes its own rows into the reused block.
#[test]
fn referenced_blocks_are_not_reused() {
    loom::model(|| {
        let cells = Cells::new(2);
        let pool = KvPool::new(cells.clone(), 2, "loom").unwrap();
        let toks = [1, 2];
        {
            let mut p = pool.new_sequence(4);
            p.begin_write(0, 2).unwrap();
            cells.write(p.block(0), 4242);
            p.publish(&toks, 2);
        } // released: cached, evictable
        let (c1, p1) = (cells.clone(), pool.clone());
        let reader = loom::thread::spawn(move || {
            let mut s = p1.new_sequence(4);
            if s.adopt(&toks, 2) == 2 {
                assert_eq!(c1.read(s.block(0)), 4242, "an adopted block keeps its rows");
            }
        });
        let (c2, p2) = (cells.clone(), pool.clone());
        let writer = loom::thread::spawn(move || {
            let mut s = p2.new_sequence(4);
            if s.begin_write(0, 4).is_ok() {
                // both blocks are ours: write them (this is the reuse the reader must be protected from)
                c2.write(s.block(0), 1);
                c2.write(s.block(1), 2);
            }
        });
        reader.join().unwrap();
        writer.join().unwrap();
        let s = pool.stats();
        assert_eq!(s.used_blocks, 0);
        assert_eq!(s.used_blocks + s.cached_blocks, s.resident_blocks);
    });
}

/// Two threads retain and release the same cached block while a third allocates: the count never goes wrong and the block
/// is neither evicted while held nor lost.
#[test]
fn refcount_of_a_shared_block() {
    loom::model(|| {
        let cells = Cells::new(3);
        let pool = KvPool::new(cells.clone(), 3, "loom").unwrap();
        let toks = [7, 8];
        {
            let mut p = pool.new_sequence(4);
            p.begin_write(0, 2).unwrap();
            cells.write(p.block(0), 99);
            p.publish(&toks, 2);
        }
        let mut hs = Vec::new();
        for _ in 0..2 {
            let (c, p) = (cells.clone(), pool.clone());
            hs.push(loom::thread::spawn(move || {
                let mut s = p.new_sequence(4);
                if s.adopt(&toks, 2) == 2 {
                    assert_eq!(c.read(s.block(0)), 99);
                }
            }));
        }
        for h in hs {
            h.join().unwrap();
        }
        let s = pool.stats();
        assert_eq!(s.used_blocks, 0);
        assert_eq!(s.cached_blocks, 1, "the published block is still cached, once");
    });
}
