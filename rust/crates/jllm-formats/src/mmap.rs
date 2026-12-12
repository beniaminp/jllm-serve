//! Read-only memory mapping of a file: the one place of this crate that needs `unsafe`.

use crate::bytes::Backing;
use std::fs::File;
use std::io;
use std::path::Path;

/// A file mapped read-only. An empty file (which `mmap` refuses) is represented by no mapping.
pub struct MappedFile {
    map: Option<memmap2::Mmap>,
}

impl MappedFile {
    pub fn open(path: &Path) -> io::Result<MappedFile> {
        let file = File::open(path)?;
        if file.metadata()?.len() == 0 {
            return Ok(MappedFile { map: None });
        }
        // SAFETY: the mapping is read-only and private. As with Java's `FileChannel.map`, another process that
        // truncates or rewrites the file while it is mapped can make reads fault or return changed bytes; model
        // files are not modified in place while the engine runs, and all offsets are validated against the length
        // taken from the mapping itself when the file is opened.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        Ok(MappedFile { map: Some(map) })
    }
}

impl Backing for MappedFile {
    fn bytes(&self) -> &[u8] {
        match &self.map {
            Some(m) => m,
            None => &[],
        }
    }
}
