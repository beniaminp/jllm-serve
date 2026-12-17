//! Port of `engine/NgramIndex.java`: where each n-gram of a token history last ended, for prompt-lookup speculation.
//!
//! An open-addressing hash table from `(n, the n tokens)` to the index of the n-gram's last token. Only the most recent
//! occurrence is kept; a hit is checked against the history, so hash collisions only cost a miss. The hash is Java's
//! wrapping 64-bit arithmetic (`long` and logical `>>>`) on purpose, so the table layout and probe order match Java.
//! When the history is cut back to a common prefix ([`NgramIndex::truncate`]) the index is rebuilt over the kept prefix.
#![forbid(unsafe_code)]

/// Java `NgramIndex.MAX_N`.
pub const MAX_N: usize = 16;

pub struct NgramIndex {
    min: usize,
    max: usize,
    keys: Vec<u64>,
    ends: Vec<i32>,
    used: usize,
    indexed: i64, // the last end added; -1 = none
}

impl NgramIndex {
    pub fn new(min: usize, max: usize) -> NgramIndex {
        NgramIndex {
            min,
            max,
            keys: vec![0; 1 << 12],
            ends: vec![0; 1 << 12],
            used: 0,
            indexed: -1,
        }
    }

    fn hash(h: &[i32], end: usize, n: usize) -> u64 {
        let mut x: u64 = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul((n as u64).wrapping_add(1));
        let start = end + 1 - n;
        for &tok in &h[start..=end] {
            // Java: (h[i] + 1) is an int addition (wraps) widened to long, xor with x, then the wrapping multiply.
            let v = tok.wrapping_add(1) as i64 as u64;
            x = (x ^ v).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 31; // Java >>> on long (logical)
        }
        if x == 0 { 1 } else { x }
    }

    fn slot(k: u64, mask: usize) -> usize {
        // Java: (int) (k ^ (k >>> 32)) & mask
        ((k ^ (k >> 32)) as u32 as usize) & mask
    }

    /// Indexes the n-grams that end at `end` (all tokens up to it are in `h`).
    pub fn add(&mut self, h: &[i32], end: usize) {
        self.indexed = self.indexed.max(end as i64);
        let max_n = self.max.min(end + 1);
        for n in self.min..=max_n {
            self.put(Self::hash(h, end, n), end);
        }
    }

    /// The end of the latest earlier occurrence of the n-gram `h[end-n+1 ..= end]`, or -1.
    pub fn find(&self, h: &[i32], end: usize, n: usize) -> i32 {
        if n > end + 1 {
            return -1;
        }
        let k = Self::hash(h, end, n);
        let mask = self.keys.len() - 1;
        let mut i = Self::slot(k, mask);
        while self.keys[i] != 0 {
            if self.keys[i] == k {
                let e = self.ends[i];
                if e >= end as i32 {
                    return -1;
                }
                for j in 0..n {
                    if e - (j as i32) < 0 || h[e as usize - j] != h[end - j] {
                        return -1; // a collision
                    }
                }
                return e;
            }
            i = (i + 1) & mask;
        }
        -1
    }

    /// The history now has `len` tokens, a prefix of what was indexed.
    pub fn truncate(&mut self, h: &[i32], len: usize) {
        if len as i64 - 2 >= self.indexed {
            return; // nothing past the cut was indexed
        }
        self.keys.fill(0);
        self.used = 0;
        self.indexed = -1;
        if len >= 2 {
            for end in 0..=len - 2 {
                // as onToken does: the n-grams ending one token back
                self.add(h, end);
            }
        }
    }

    fn put(&mut self, k: u64, end: usize) {
        if 2 * (self.used + 1) > self.keys.len() {
            self.grow();
        }
        let mask = self.keys.len() - 1;
        let mut i = Self::slot(k, mask);
        while self.keys[i] != 0 && self.keys[i] != k {
            i = (i + 1) & mask;
        }
        if self.keys[i] == 0 {
            self.used += 1;
        }
        self.keys[i] = k;
        self.ends[i] = end as i32;
    }

    fn grow(&mut self) {
        let ok = std::mem::take(&mut self.keys);
        let oe = std::mem::take(&mut self.ends);
        self.keys = vec![0; ok.len() * 2];
        self.ends = vec![0; oe.len() * 2];
        self.used = 0;
        for i in 0..ok.len() {
            if ok[i] != 0 {
                self.put(ok[i], oe[i] as usize);
            }
        }
    }
}
