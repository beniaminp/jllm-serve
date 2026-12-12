//! Shared, immutable byte ranges: the Rust stand-in for Java's `MemorySegment` slices.
//!
//! A [`Bytes`] is an `Arc` of something that owns bytes (a memory-mapped file, a page-aligned buffer, a `Vec`)
//! plus an offset and a length. Slicing it never copies and never borrows, so a tensor can hold its bytes without a
//! self-referential struct (docs/30 §30.3, "`FileChannel.map` -> `MemorySegment`").
#![forbid(unsafe_code)]

use std::ops::Deref;
use std::sync::Arc;

/// Something that owns a contiguous run of bytes for as long as it lives.
pub trait Backing: Send + Sync + 'static {
    fn bytes(&self) -> &[u8];
}

impl Backing for Vec<u8> {
    fn bytes(&self) -> &[u8] {
        self
    }
}

/// A cheap-to-clone view of `len` bytes at `off` of a shared backing.
#[derive(Clone)]
pub struct Bytes {
    backing: Arc<dyn Backing>,
    off: usize,
    len: usize,
}

impl Bytes {
    /// All bytes of `backing`.
    pub fn new(backing: Arc<dyn Backing>) -> Bytes {
        let len = backing.bytes().len();
        Bytes { backing, off: 0, len }
    }

    pub fn from_vec(v: Vec<u8>) -> Bytes {
        Bytes::new(Arc::new(v))
    }

    pub fn empty() -> Bytes {
        Bytes::from_vec(Vec::new())
    }

    /// `len` bytes starting at `off` (relative to this view); `None` if they do not fit.
    pub fn try_slice(&self, off: usize, len: usize) -> Option<Bytes> {
        let end = off.checked_add(len)?;
        if end > self.len {
            return None;
        }
        Some(Bytes { backing: Arc::clone(&self.backing), off: self.off + off, len })
    }

    /// Like [`Bytes::try_slice`]; panics when the range is outside this view (a caller bug: file readers validate
    /// ranges when they open a file).
    pub fn slice(&self, off: usize, len: usize) -> Bytes {
        self.try_slice(off, len)
            .unwrap_or_else(|| panic!("slice {off}+{len} outside a view of {} bytes", self.len))
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.backing.bytes()[self.off..self.off + self.len]
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Deref for Bytes {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl AsRef<[u8]> for Bytes {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::fmt::Debug for Bytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Bytes({} bytes)", self.len)
    }
}

impl From<Vec<u8>> for Bytes {
    fn from(v: Vec<u8>) -> Bytes {
        Bytes::from_vec(v)
    }
}

/// Zeroed, writable bytes whose first byte is aligned to a power of two (the 16 KiB `QTensor.PAGE` of the Metal
/// backend, which wraps whole pages without copying). Built in safe code: allocate `len + align` bytes and start at
/// the first aligned address; the heap block does not move when the buffer does.
pub struct AlignedBuf {
    buf: Vec<u8>,
    start: usize,
    len: usize,
}

impl AlignedBuf {
    pub fn zeroed(len: usize, align: usize) -> AlignedBuf {
        assert!(align.is_power_of_two(), "alignment {align} is not a power of two");
        let buf = vec![0u8; len + align];
        let addr = buf.as_ptr() as usize;
        let start = (align - addr % align) % align;
        AlignedBuf { buf, start, len }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        &self.buf[self.start..self.start + self.len]
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.buf[self.start..self.start + self.len]
    }

    /// Freezes the buffer into shared read-only bytes (the alignment is kept).
    pub fn into_bytes(self) -> Bytes {
        Bytes::new(Arc::new(self))
    }
}

impl Backing for AlignedBuf {
    fn bytes(&self) -> &[u8] {
        self.as_slice()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slicing_shares_and_checks_bounds() {
        let b = Bytes::from_vec((0u8..10).collect());
        let s = b.slice(2, 5);
        assert_eq!(&*s, &[2, 3, 4, 5, 6]);
        let t = s.slice(1, 2);
        assert_eq!(&*t, &[3, 4]);
        assert!(s.try_slice(3, 3).is_none());
        assert!(b.try_slice(usize::MAX, 2).is_none());
    }

    #[test]
    fn aligned_buffers_are_aligned_and_zeroed() {
        for align in [64usize, 4096, 16384] {
            let mut a = AlignedBuf::zeroed(100, align);
            assert_eq!(a.as_slice().as_ptr() as usize % align, 0);
            assert!(a.as_slice().iter().all(|&b| b == 0));
            a.as_mut_slice()[99] = 7;
            let b = a.into_bytes();
            assert_eq!(b.as_ptr() as usize % align, 0);
            assert_eq!(b[99], 7);
        }
    }
}
