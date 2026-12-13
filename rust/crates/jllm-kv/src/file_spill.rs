//! Port of `kv/FileSpill.java`: a [`KvSpill`] that keeps one file per block in a directory:
//! `<dir>/<fingerprint hash>/<path hash>.kvb`.
//!
//! The fingerprint (the model, its quantization and cache type, the block size) keeps blocks of another model or setting
//! from ever being read; a file also carries the block's tokens, which [`KvSpill::get`] compares, so a hash collision
//! returns nothing instead of wrong rows. Files left by an earlier run are found again by listing the directory, so a
//! restart finds the blocks the last run spilled. The total size is kept under a budget by deleting the least recently
//! used files.
//!
//! # File format (all little endian), identical to Java's
//!
//! ```text
//! i32 MAGIC 0x4B564231 ("KVB1") | i64 fingerprint (first 8 bytes of SHA-256, big endian as a long) | i64 path hash
//! i32 token count | i32 tokens... | i32 payload bytes | payload
//! ```
//!
//! The directory name is the 16 lower-case hex digits of the fingerprint hash; a file is `Long.toHexString(pathHash)` (no
//! leading zeros) plus `.kvb`. Writes go to `<hex>.tmp` and are renamed over the final name, so a crash leaves either the old
//! file or the new one; leftover `.tmp` files are deleted when the directory is opened.
//!
//! # Differences from Java
//!
//! * **Eviction order.** `trim()` sorts the index by "last use" and Java leaves ties in `ConcurrentHashMap` order, so which
//!   of two equally old files is deleted first was arbitrary. Here ties break on the path hash (unsigned, ascending): the
//!   same budget and the same history always delete the same files (docs/30 §30.6).
//! * Reads are plain `pread`s; Java maps payloads of 64 KiB and more (`jllm.kv.mapReads`) as an optimization only.
//! * The "last used" stamp is Java's `++clock + currentTimeMillis()`; on start it is the file's modification time in
//!   milliseconds.
#![forbid(unsafe_code)]

use crate::spill::KvSpill;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Write};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

/// `"KVB1"` as a Java `int`.
pub const MAGIC: i32 = 0x4B56_4231;

#[derive(Clone, Copy)]
struct Info {
    size: u64,
    used: i64,
}

struct Inner {
    index: HashMap<u64, Info>,
    bytes: u64,
    clock: i64,
}

/// One file per block under a fingerprint directory. Thread safe.
pub struct FileSpill {
    dir: PathBuf,
    fingerprint: i64,
    max_bytes: u64,
    inner: Mutex<Inner>,
}

fn millis_now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

/// The first 8 bytes of the SHA-256 of `s` (UTF-8) as a big-endian `long` (`FileSpill.fingerprintHash`).
pub fn fingerprint_hash(s: &str) -> i64 {
    let d = Sha256::digest(s.as_bytes());
    i64::from_be_bytes(d[..8].try_into().unwrap())
}

impl FileSpill {
    /// `new FileSpill(root, fingerprint, maxBytes)`: `fingerprint` identifies the rows (model, quantization, cache type,
    /// layers, block size); `max_bytes` is the budget, the oldest files go beyond it.
    pub fn new(root: &Path, fingerprint: &str, max_bytes: u64) -> io::Result<FileSpill> {
        let fp = fingerprint_hash(fingerprint);
        let dir = root.join(hex16(fp));
        fs::create_dir_all(&dir)?;
        let mut index = HashMap::new();
        let mut bytes = 0u64;
        for e in fs::read_dir(&dir)? {
            let e = e?;
            let name = e.file_name();
            let Some(n) = name.to_str() else { continue };
            if let Some(stem) = n.strip_suffix(".kvb") {
                if let Ok(h) = u64::from_str_radix(stem, 16) {
                    let md = e.metadata()?;
                    let used = md
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map_or(0, |d| d.as_millis() as i64);
                    index.insert(h, Info { size: md.len(), used });
                    bytes += md.len();
                }
                // else: not ours
            } else if n.ends_with(".tmp") {
                let _ = fs::remove_file(e.path()); // a write that did not finish
            }
        }
        Ok(FileSpill { dir, fingerprint: fp, max_bytes, inner: Mutex::new(Inner { index, bytes, clock: 0 }) })
    }

    fn inner(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn file(&self, h: u64) -> PathBuf {
        self.dir.join(format!("{h:x}.kvb"))
    }

    /// The directory this store writes to (`<root>/<fingerprint hash>`).
    pub fn directory(&self) -> &Path {
        &self.dir
    }

    /// Deletes every block file of this fingerprint.
    pub fn clear(&self) {
        let all: Vec<u64> = self.inner().index.keys().copied().collect();
        for h in all {
            self.remove(h);
        }
    }

    fn head(&self, path_hash: u64, tokens: &[i32], payload_bytes: usize) -> Vec<u8> {
        let mut head = Vec::with_capacity(28 + 4 * tokens.len());
        head.extend_from_slice(&MAGIC.to_le_bytes());
        head.extend_from_slice(&self.fingerprint.to_le_bytes());
        head.extend_from_slice(&(path_hash as i64).to_le_bytes());
        head.extend_from_slice(&(tokens.len() as i32).to_le_bytes());
        for t in tokens {
            head.extend_from_slice(&t.to_le_bytes());
        }
        head.extend_from_slice(&(payload_bytes as i32).to_le_bytes());
        head
    }

    /// Deletes the least recently used files until the budget holds (ties: lower path hash first).
    fn trim(&self) {
        let victims: Vec<u64> = {
            let mut g = self.inner();
            if g.bytes <= self.max_bytes {
                return;
            }
            let mut all: Vec<(i64, u64)> = g.index.iter().map(|(h, i)| (i.used, *h)).collect();
            all.sort_unstable();
            let mut out = Vec::new();
            for (_, h) in all {
                if g.bytes <= self.max_bytes {
                    break;
                }
                if let Some(old) = g.index.remove(&h) {
                    g.bytes -= old.size;
                    out.push(h);
                }
            }
            out
        };
        for h in victims {
            let _ = fs::remove_file(self.file(h)); // a leftover file is reindexed on the next start
        }
    }

    fn read_block(&self, path_hash: u64, tokens: &[i32], payload: &mut [u8]) -> io::Result<bool> {
        let f = File::open(self.file(path_hash))?;
        let head_len = 4 + 8 + 8 + 4 + 4 * tokens.len() + 4;
        let mut head = vec![0u8; head_len];
        match f.read_exact_at(&mut head, 0) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(false),
            Err(e) => return Err(e),
        }
        let i32at = |o: usize| i32::from_le_bytes(head[o..o + 4].try_into().unwrap());
        let i64at = |o: usize| i64::from_le_bytes(head[o..o + 8].try_into().unwrap());
        if i32at(0) != MAGIC || i64at(4) != self.fingerprint || i64at(12) != path_hash as i64 || i32at(20) != tokens.len() as i32 {
            return Ok(false);
        }
        for (k, t) in tokens.iter().enumerate() {
            if i32at(24 + 4 * k) != *t {
                return Ok(false);
            }
        }
        let n = i32at(24 + 4 * tokens.len());
        if n < 0 || n as usize != payload.len() {
            return Ok(false);
        }
        if f.metadata()?.len() < (head_len + payload.len()) as u64 {
            return Ok(false);
        }
        match f.read_exact_at(payload, head_len as u64) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
            Err(e) => Err(e),
        }
    }
}

fn hex16(v: i64) -> String {
    v.to_be_bytes().iter().map(|b| format!("{b:02x}")).collect()
}

impl KvSpill for FileSpill {
    fn has(&self, path_hash: u64) -> bool {
        self.inner().index.contains_key(&path_hash)
    }

    fn put(&self, path_hash: u64, tokens: &[i32], payload: &[u8]) -> bool {
        let head = self.head(path_hash, tokens, payload.len());
        let size = (head.len() + payload.len()) as u64;
        if size > self.max_bytes {
            return false;
        }
        let tmp = self.dir.join(format!("{path_hash:x}.tmp"));
        let write = || -> io::Result<()> {
            let mut f = File::create(&tmp)?;
            f.write_all(&head)?;
            f.write_all(payload)?;
            drop(f);
            fs::rename(&tmp, self.file(path_hash))
        };
        if write().is_err() {
            let _ = fs::remove_file(&tmp);
            return false;
        }
        {
            let mut g = self.inner();
            g.clock += 1;
            let used = g.clock + millis_now();
            let old = g.index.insert(path_hash, Info { size, used });
            g.bytes = g.bytes + size - old.map_or(0, |o| o.size);
        }
        self.trim();
        true
    }

    fn get(&self, path_hash: u64, tokens: &[i32], payload: &mut [u8]) -> bool {
        if !self.inner().index.contains_key(&path_hash) {
            return false;
        }
        if !self.read_block(path_hash, tokens, payload).unwrap_or(false) {
            return false;
        }
        let mut g = self.inner();
        g.clock += 1;
        let used = g.clock + millis_now();
        if let Some(i) = g.index.get_mut(&path_hash) {
            i.used = used;
        }
        true
    }

    fn remove(&self, path_hash: u64) {
        let old = {
            let mut g = self.inner();
            let old = g.index.remove(&path_hash);
            if let Some(o) = old {
                g.bytes -= o.size;
            }
            old
        };
        if old.is_some() {
            let _ = fs::remove_file(self.file(path_hash)); // retried never; a leftover file is reindexed on the next start
        }
    }

    fn files(&self) -> usize {
        self.inner().index.len()
    }

    fn bytes(&self) -> u64 {
        self.inner().bytes
    }
}
