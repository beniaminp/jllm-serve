//! The memory of one slab of [`CpuKvStorage`](super::CpuKvStorage): either a mapping of an unlinked temporary file (the SSD
//! tier of docs/26 §26.2.3: the operating system pages it between RAM and the disk, and the space goes back with the
//! mapping, even after a crash) or a 64-byte aligned, zeroed heap allocation (the fallback, and the hot slabs).
//!
//! Java: `Arena.ofAuto().allocate(bytes, 64)` and `FileChannel.map` of a `createTempFile` that is deleted at once. Both
//! are zero-filled, 64-byte aligned (a mapping is page aligned) and freed on `Drop` here, where Java waits for the GC.
#![allow(unsafe_code)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::io;
use std::path::Path;

use memmap2::MmapMut;

/// Alignment of a slab (a cache line, like the `allocate(bytes, 64)` of Java).
pub const SLAB_ALIGN: usize = 64;

enum Mem {
    Heap(Layout),
    #[allow(dead_code)] // held to keep the mapping alive
    Mapped(MmapMut),
}

/// A zero-filled, 64-byte aligned block of memory that does not move.
pub struct Slab {
    ptr: *mut u8,
    len: usize,
    mem: Mem,
}

// SAFETY: plain memory without thread affinity; concurrent access to different bytes is the caller's protocol (the pool
// hands each block to one writer at a time), exactly like the Java off-heap slabs.
unsafe impl Send for Slab {}
// SAFETY: see above.
unsafe impl Sync for Slab {}

impl Slab {
    /// `len` zeroed bytes from the allocator, aligned to [`SLAB_ALIGN`].
    pub fn heap(len: usize) -> io::Result<Slab> {
        let layout = Layout::from_size_align(len.max(1), SLAB_ALIGN).map_err(io::Error::other)?;
        // SAFETY: the layout has a non-zero size.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(io::Error::new(io::ErrorKind::OutOfMemory, format!("cannot allocate a KV slab of {len} bytes")));
        }
        Ok(Slab { ptr, len, mem: Mem::Heap(layout) })
    }

    /// A shared read-write mapping of a new temporary file of `len` bytes in `dir`, unlinked at once.
    pub fn mapped(len: usize, dir: &Path) -> io::Result<Slab> {
        std::fs::create_dir_all(dir)?;
        let f = tempfile::tempfile_in(dir)?; // unlinked while open: the space goes back with the mapping
        f.set_len(len.max(1) as u64)?;
        // SAFETY: the file is private to this slab (anonymous, nobody else can open or truncate it).
        let mut map = unsafe { MmapMut::map_mut(&f)? };
        let ptr = map.as_mut_ptr();
        Ok(Slab { ptr, len, mem: Mem::Mapped(map) })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether this slab is a file mapping (the SSD tier).
    pub fn is_mapped(&self) -> bool {
        matches!(self.mem, Mem::Mapped(_))
    }

    /// The start of the slab.
    #[inline(always)]
    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for Slab {
    fn drop(&mut self) {
        if let Mem::Heap(layout) = &self.mem {
            // SAFETY: allocated by `alloc_zeroed` with this layout in `heap`, freed once.
            unsafe { dealloc(self.ptr, *layout) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heap_slab_is_zeroed_and_aligned() {
        let s = Slab::heap(1000).unwrap();
        assert_eq!(s.ptr() as usize % SLAB_ALIGN, 0);
        // SAFETY: 1000 bytes were allocated.
        assert!(unsafe { std::slice::from_raw_parts(s.ptr(), 1000) }.iter().all(|&b| b == 0));
        assert!(!s.is_mapped());
    }

    #[test]
    fn mapped_slab_is_zeroed_writable_and_unlinked() {
        let dir = tempfile::tempdir().unwrap();
        let s = Slab::mapped(10_000, dir.path()).unwrap();
        assert!(s.is_mapped());
        assert_eq!(s.ptr() as usize % SLAB_ALIGN, 0);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0, "the temp file is unlinked while mapped");
        // SAFETY: 10000 bytes are mapped, nobody else touches them.
        let b = unsafe { std::slice::from_raw_parts_mut(s.ptr(), 10_000) };
        assert!(b.iter().all(|&x| x == 0));
        b[9_999] = 7;
        assert_eq!(b[9_999], 7);
    }
}
