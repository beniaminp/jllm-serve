//! Port of `tokenizer/LongLongMap.java`.
//!
//! Open-addressed `u64 -> i64` map for the merge table keyed by `(left << 32) | right` and for the Unigram trie
//! (`(node << 32) | code point`). std's `HashMap` with SipHash is several times slower on the merge loop, which is
//! the hottest code of the tokenizer; the slot index comes from a 64-bit multiplicative mix of the whole key, as in
//! Java. Values are non-negative; [`MISSING`] marks an empty slot. Linear probing, load factor at most 1/2, grows by
//! doubling.

/// Returned by [`LongLongMap::get`] for an absent key (`LongLongMap.MISSING`).
pub const MISSING: i64 = -1;

#[derive(Debug, Clone)]
pub struct LongLongMap {
    keys: Vec<u64>,
    values: Vec<i64>,
    mask: usize,
    size: usize,
}

#[inline]
fn slot(key: u64, mask: usize) -> usize {
    let h = key.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((h ^ (h >> 32)) as usize) & mask
}

impl LongLongMap {
    pub fn new(expected: usize) -> Self {
        let mut cap = 16usize;
        while cap < expected.saturating_mul(2) {
            cap <<= 1;
        }
        LongLongMap {
            keys: vec![0; cap],
            values: vec![MISSING; cap],
            mask: cap - 1,
            size: 0,
        }
    }

    /// The value for `key`, or [`MISSING`].
    #[inline]
    pub fn get(&self, key: u64) -> i64 {
        let mut i = slot(key, self.mask);
        loop {
            let v = self.values[i];
            if v == MISSING || self.keys[i] == key {
                return v;
            }
            i = (i + 1) & self.mask;
        }
    }

    /// Stores `value` (which must be non-negative) unless `key` is already present.
    pub fn put_if_absent(&mut self, key: u64, value: i64) {
        assert!(value >= 0, "negative value {value}");
        if (self.size + 1) * 2 > self.keys.len() {
            self.grow();
        }
        let mut i = slot(key, self.mask);
        while self.values[i] != MISSING {
            if self.keys[i] == key {
                return;
            }
            i = (i + 1) & self.mask;
        }
        self.keys[i] = key;
        self.values[i] = value;
        self.size += 1;
    }

    pub fn len(&self) -> usize {
        self.size
    }

    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    fn grow(&mut self) {
        let cap = self.keys.len() * 2;
        let ok = std::mem::replace(&mut self.keys, vec![0; cap]);
        let ov = std::mem::replace(&mut self.values, vec![MISSING; cap]);
        self.mask = cap - 1;
        for (k, v) in ok.into_iter().zip(ov) {
            if v != MISSING {
                let mut j = slot(k, self.mask);
                while self.values[j] != MISSING {
                    j = (j + 1) & self.mask;
                }
                self.keys[j] = k;
                self.values[j] = v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn put_get_grow() {
        let mut m = LongLongMap::new(0);
        for i in 0..10_000u64 {
            m.put_if_absent(i << 32 | (i * 7), i as i64);
        }
        assert_eq!(m.len(), 10_000);
        for i in 0..10_000u64 {
            assert_eq!(m.get(i << 32 | (i * 7)), i as i64);
        }
        assert_eq!(m.get(5), MISSING);
        m.put_if_absent(0, 99); // already there: the first value stays
        assert_eq!(m.get(0), 0);
    }
}
