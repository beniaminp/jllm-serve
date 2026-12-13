//! The block store of a pool: one big zero-filled allocation addressed by block id (docs/30 §30.7.4 item 1).
//!
//! In Java the keys and values of a block are written by kernels (and by the GPU) *outside* the pool's lock, which is safe
//! through a runtime protocol, not through the type system:
//!
//! 1. a block that a sequence holds has `refs > 0`, so the pool never evicts, reuses or overwrites it;
//! 2. such a block is either **private** (referenced once, not in the prefix tree: only the owning sequence writes it) or
//!    **published-immutable** (in the tree: nobody writes it; whoever wants to write first copies it, `beginWrite`).
//!
//! `BlockStore` is the Rust form of "memory addressed by block id without a lock". It cannot enforce the protocol, so its
//! accessors are `unsafe` and carry it as their contract:
//!
//! * [`BlockStore::read`] / [`BlockStore::write`] / [`BlockStore::ptr`]: the caller holds a reference to block `id` (so it
//!   is not evictable) and, for a write, the block is private to the caller; for a read, nobody writes it for the
//!   lifetime of the guard (it is private to the caller, or published-immutable).
//! * The pool itself only calls [`BlockStore::copy_bytes`], [`BlockStore::read`] and [`BlockStore::write`] on blocks it has
//!   just allocated (private, refs = 1) or retained, while it holds its own lock.
//!
//! In debug builds (every `cargo test`) each block carries a reader / writer flag and the guards check it, so a kernel
//! that writes a block somebody else reads panics instead of silently corrupting a cache. In release builds the guards are
//! plain slices.
//!
//! The allocation is an anonymous memory map (zero-filled lazily by the OS, page aligned, so a pool sized for a million
//! positions costs address space, not memory, until blocks are touched) or, for the CPU backend's disk-backed cache, a
//! mapping of a file (`CpuKvStorage`'s store is package C4; it can build on [`BlockStore::file_backed`]). Block `id` starts
//! at byte `id * stride`, where the stride is `block_bytes` rounded up to 64 so every block starts on a cache line;
//! offsets are `usize`, so a store beyond 4 GB (a million positions of a real model) is addressed without a 32-bit
//! overflow (docs/24 §24.2.9).
#![allow(unsafe_code)]

use memmap2::MmapMut;
use std::io;
use std::ops::{Deref, DerefMut};
use std::path::Path;
#[cfg(debug_assertions)]
use std::sync::atomic::{AtomicIsize, Ordering};

/// Alignment of every block start.
pub const BLOCK_ALIGN: usize = 64;

/// Fixed-capacity memory for `blocks` blocks of `block_bytes` bytes each. See the module comment for the protocol.
pub struct BlockStore {
    map: MmapMut,
    /// The mapping's start, taken once from `&mut MmapMut` so that writes through it are not writes through a shared borrow.
    base: *mut u8,
    block_bytes: usize,
    stride: usize,
    blocks: usize,
    /// 0 = free, n > 0 = n readers, -1 = one writer (debug builds only).
    #[cfg(debug_assertions)]
    flags: Box<[AtomicIsize]>,
}

// SAFETY: the mapping is plain memory with no thread affinity. Concurrent access to *different* blocks is always fine, to
// the same block it is governed by the protocol of the module comment (checked in debug builds), exactly like the Java
// off-heap slabs the kernels write.
unsafe impl Send for BlockStore {}
// SAFETY: see above; shared references only hand out pointers / guards through `unsafe` methods whose contract is the protocol.
unsafe impl Sync for BlockStore {}

impl BlockStore {
    /// An anonymous zero-filled store of `blocks` blocks.
    pub fn new(block_bytes: usize, blocks: usize) -> io::Result<BlockStore> {
        let (stride, len) = Self::geometry(block_bytes, blocks)?;
        let map = MmapMut::map_anon(len.max(1))?;
        Ok(Self::with_map(map, block_bytes, stride, blocks))
    }

    /// A store backed by `file` (created, extended to the needed size; contents of an existing file are kept), so that
    /// blocks beyond the RAM budget live on the SSD (`CpuKvStorage`'s memory-mapped slabs).
    pub fn file_backed(path: &Path, block_bytes: usize, blocks: usize) -> io::Result<BlockStore> {
        let (stride, len) = Self::geometry(block_bytes, blocks)?;
        let f = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path)?;
        if f.metadata()?.len() < len as u64 {
            f.set_len(len as u64)?;
        }
        // SAFETY: the file is private to this store (the caller names a file nobody else maps or truncates); the
        // mapping outlives only `self`.
        let map = unsafe { MmapMut::map_mut(&f)? };
        Ok(Self::with_map(map, block_bytes, stride, blocks))
    }

    fn geometry(block_bytes: usize, blocks: usize) -> io::Result<(usize, usize)> {
        let stride = block_bytes.div_ceil(BLOCK_ALIGN).max(1) * BLOCK_ALIGN;
        let len = stride
            .checked_mul(blocks)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "block store size overflows usize"))?;
        Ok((stride, len))
    }

    fn with_map(mut map: MmapMut, block_bytes: usize, stride: usize, blocks: usize) -> BlockStore {
        let base = map.as_mut_ptr();
        BlockStore {
            map,
            base,
            block_bytes,
            stride,
            blocks,
            #[cfg(debug_assertions)]
            flags: (0..blocks).map(|_| AtomicIsize::new(0)).collect(),
        }
    }

    /// Bytes of one block that callers may use.
    pub fn block_bytes(&self) -> usize {
        self.block_bytes
    }

    /// Distance between two block starts (a multiple of [`BLOCK_ALIGN`]).
    pub fn stride(&self) -> usize {
        self.stride
    }

    /// Number of blocks the store can address.
    pub fn capacity(&self) -> usize {
        self.blocks
    }

    /// Total bytes mapped.
    pub fn mapped_bytes(&self) -> usize {
        self.map.len()
    }

    #[inline]
    fn offset(&self, id: u32) -> usize {
        let id = id as usize;
        assert!(id < self.blocks, "block {id} out of range (the store has {} blocks)", self.blocks);
        id * self.stride
    }

    /// The start of block `id`, valid for [`BlockStore::block_bytes`] bytes. For kernels that take raw pointers.
    ///
    /// # Safety
    /// The pointer may only be dereferenced under the module's protocol: the caller holds a reference to `id`; writes only
    /// into a block that is private to the writer; reads only while nobody writes. The pointer must not outlive `self`.
    #[inline]
    pub unsafe fn ptr(&self, id: u32) -> *mut u8 {
        let off = self.offset(id);
        // SAFETY: `off + block_bytes <= len` by construction (`offset` checked `id`).
        // `base` is the mapping's start, which does not move when `self` does.
        unsafe { self.base.add(off) }
    }

    /// Reads block `id`.
    ///
    /// # Safety
    /// The caller holds a reference to block `id` (it cannot be evicted or reused) and nobody writes it while the guard
    /// lives (it is private to the caller or published-immutable).
    #[inline]
    pub unsafe fn read(&self, id: u32) -> BlockRead<'_> {
        #[cfg(debug_assertions)]
        {
            let f = &self.flags[id as usize];
            let prev = f.fetch_add(1, Ordering::AcqRel);
            assert!(prev >= 0, "KV block {id} is read while it is being written (a shared block was written without copy on write)");
        }
        // SAFETY: in range by `offset`; no writer by the caller's contract.
        let s = unsafe { std::slice::from_raw_parts(self.ptr(id), self.block_bytes) };
        BlockRead {
            s,
            #[cfg(debug_assertions)]
            flag: &self.flags[id as usize],
        }
    }

    /// Writes block `id`.
    ///
    /// # Safety
    /// The caller holds a reference to block `id`, the block is private to the caller (referenced once, not published) and
    /// nobody reads it while the guard lives.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn write(&self, id: u32) -> BlockWrite<'_> {
        #[cfg(debug_assertions)]
        {
            let f = &self.flags[id as usize];
            assert!(
                f.compare_exchange(0, -1, Ordering::AcqRel, Ordering::Acquire).is_ok(),
                "KV block {id} is written while somebody else reads or writes it (a published or shared block was not copied first)"
            );
        }
        // SAFETY: in range by `offset`; exclusive by the caller's contract.
        let s = unsafe { std::slice::from_raw_parts_mut(self.ptr(id), self.block_bytes) };
        BlockWrite {
            s,
            #[cfg(debug_assertions)]
            flag: &self.flags[id as usize],
        }
    }

    /// Copies the first `bytes` bytes of block `src` into block `dst` (copy on write of a layout that keeps the first
    /// rows first; a backend with another layout copies row by row through [`BlockStore::ptr`]).
    ///
    /// # Safety
    /// As [`BlockStore::read`] for `src` and [`BlockStore::write`] for `dst`; `src != dst`.
    pub unsafe fn copy_bytes(&self, src: u32, dst: u32, bytes: usize) {
        assert!(src != dst, "copy of block {src} onto itself");
        assert!(bytes <= self.block_bytes);
        // SAFETY: both blocks are in range, distinct (so non-overlapping), and under the caller's contract.
        let (r, mut w) = unsafe { (self.read(src), self.write(dst)) };
        w[..bytes].copy_from_slice(&r[..bytes]);
    }
}

/// A shared view of one block (see [`BlockStore::read`]).
pub struct BlockRead<'a> {
    s: &'a [u8],
    #[cfg(debug_assertions)]
    flag: &'a AtomicIsize,
}

impl Deref for BlockRead<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.s
    }
}

#[cfg(debug_assertions)]
impl Drop for BlockRead<'_> {
    fn drop(&mut self) {
        self.flag.fetch_sub(1, Ordering::AcqRel);
    }
}

/// An exclusive view of one block (see [`BlockStore::write`]).
pub struct BlockWrite<'a> {
    s: &'a mut [u8],
    #[cfg(debug_assertions)]
    flag: &'a AtomicIsize,
}

impl Deref for BlockWrite<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.s
    }
}

impl DerefMut for BlockWrite<'_> {
    fn deref_mut(&mut self) -> &mut [u8] {
        self.s
    }
}

#[cfg(debug_assertions)]
impl Drop for BlockWrite<'_> {
    fn drop(&mut self) {
        self.flag.store(0, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_filled_and_aligned() {
        let s = BlockStore::new(100, 10).unwrap();
        assert_eq!(s.stride(), 128);
        // SAFETY: single thread, nobody writes.
        unsafe {
            for id in 0..10 {
                assert_eq!(s.ptr(id) as usize % BLOCK_ALIGN, 0);
                assert!(s.read(id).iter().all(|&b| b == 0));
            }
        }
    }

    #[test]
    fn write_read_copy() {
        let s = BlockStore::new(64, 4).unwrap();
        // SAFETY: single thread.
        unsafe {
            s.write(1).iter_mut().enumerate().for_each(|(i, b)| *b = i as u8);
            s.copy_bytes(1, 3, 10);
            let r = s.read(3);
            assert_eq!(&r[..10], &(0..10).collect::<Vec<u8>>()[..]);
            assert!(r[10..].iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn file_backed_persists() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("slab");
        {
            let s = BlockStore::file_backed(&p, 64, 4).unwrap();
            // SAFETY: single thread.
            unsafe { s.write(2)[5] = 77 };
        }
        let s = BlockStore::file_backed(&p, 64, 4).unwrap();
        // SAFETY: single thread.
        assert_eq!(unsafe { s.read(2)[5] }, 77);
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "written while somebody else")]
    fn write_during_read_is_caught() {
        let s = BlockStore::new(64, 2).unwrap();
        // SAFETY: deliberately violates the protocol; the debug flags must catch it.
        unsafe {
            let _r = s.read(0);
            let _w = s.write(0);
        }
    }

    /// A store of more than 4 GB is addressed without 32-bit overflow (docs/24 §24.2.9); only touched pages cost memory.
    #[test]
    fn beyond_four_gigabytes() {
        let block = 80 * 1024;
        let blocks = 62_500; // a million positions of 16 per block: 5 GB of address space
        let Ok(s) = BlockStore::new(block, blocks) else {
            eprintln!("skipped: no address space for a 5 GB anonymous map here");
            return;
        };
        assert!(s.mapped_bytes() > 1 << 32);
        // SAFETY: single thread.
        unsafe {
            s.write(62_499)[block - 1] = 9;
            s.write(0)[0] = 1;
            assert_eq!(s.read(62_499)[block - 1], 9);
            assert_eq!(s.read(0)[0], 1);
            assert_eq!(s.read(40_000)[123], 0);
        }
    }
}
