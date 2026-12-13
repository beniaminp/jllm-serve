//! Port of `kv/CodecSpill.java`: a [`KvSpill`] that stores the blocks it is given through a [`KvBlockCodec`] (smaller rows
//! on the SSD) and decodes them on the way back. Put it between the warm tier and the file store.
#![forbid(unsafe_code)]

use crate::codec::KvBlockCodec;
use crate::spill::KvSpill;
use std::sync::Arc;

pub struct CodecSpill {
    lower: Arc<dyn KvSpill>,
    codec: KvBlockCodec,
}

impl CodecSpill {
    pub fn new(lower: Arc<dyn KvSpill>, codec: KvBlockCodec) -> Self {
        CodecSpill { lower, codec }
    }
}

impl KvSpill for CodecSpill {
    fn has(&self, path_hash: u64) -> bool {
        self.lower.has(path_hash)
    }

    fn put(&self, path_hash: u64, tokens: &[i32], payload: &[u8]) -> bool {
        if self.codec.identity() {
            return self.lower.put(path_hash, tokens, payload);
        }
        let mut enc = vec![0u8; self.codec.encoded_bytes()];
        self.codec.encode(payload, &mut enc);
        self.lower.put(path_hash, tokens, &enc)
    }

    fn get(&self, path_hash: u64, tokens: &[i32], payload: &mut [u8]) -> bool {
        if self.codec.identity() {
            return self.lower.get(path_hash, tokens, payload);
        }
        let mut enc = vec![0u8; self.codec.encoded_bytes()];
        if !self.lower.get(path_hash, tokens, &mut enc) {
            return false;
        }
        self.codec.decode(&enc, payload);
        true
    }

    fn prefetch(&self, path_hash: u64, tokens: &[i32], payload_bytes: usize) {
        let n = if self.codec.identity() { payload_bytes } else { self.codec.encoded_bytes() };
        self.lower.prefetch(path_hash, tokens, n);
    }

    fn remove(&self, path_hash: u64) {
        self.lower.remove(path_hash);
    }

    fn files(&self) -> usize {
        self.lower.files()
    }

    fn bytes(&self) -> u64 {
        self.lower.bytes()
    }

    fn flush(&self) {
        self.lower.flush();
    }

    fn close(&self) {
        self.lower.close();
    }

    fn tier_stats(&self) -> Option<crate::spill::TieredStats> {
        self.lower.tier_stats()
    }
}
