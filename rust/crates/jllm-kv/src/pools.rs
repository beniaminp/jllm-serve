//! Port of `kv/KvPools.java`: the pool of KV blocks of each loaded model.
//!
//! Java: a static `WeakHashMap<Object, Map<String, KvPool>>` keyed by the model's weights object, so the first backend
//! that runs on a model creates the pool, the other slots of the same model find it, and a pool goes away with its model.
//! Rust has no weak-keyed global map (docs/30 §30.6): **the pool belongs to the object it was keyed on**. The model's
//! weights object (`ModelWeights`, the owner crate's choice) holds one `KvPools` value; when the weights are dropped the
//! registry is dropped, the `Arc<KvPool>`s it holds lose a reference and each pool closes (flushing its warm tier) when the
//! last sequence handle is gone. [`KvPools::release`] is the explicit "model is being unloaded" call of Java.
//!
//! `create` may return `None` (the model cannot be paged); that is remembered, as in Java.
#![forbid(unsafe_code)]

use crate::pool::KvPool;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// The pools of one model, keyed by `(backend, cache type, block size, context)` strings of the caller's choosing.
#[derive(Default)]
pub struct KvPools {
    pools: Mutex<HashMap<String, Option<Arc<KvPool>>>>,
}

impl KvPools {
    pub fn new() -> Self {
        Self::default()
    }

    /// The pool for `key`, made by `create` on first use (under the registry's lock, like Java's `synchronized`, so two
    /// slots starting together create it once).
    pub fn get(&self, key: &str, create: impl FnOnce() -> Option<Arc<KvPool>>) -> Option<Arc<KvPool>> {
        let mut m = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        m.entry(key.to_string()).or_insert_with(create).clone()
    }

    /// The fallible form of [`get`](Self::get): a creation error leaves the registry untouched and is returned to the
    /// caller; a successful `None` (the model cannot be paged) is remembered, as in Java.
    pub fn get_result<E>(
        &self,
        key: &str,
        create: impl FnOnce() -> std::result::Result<Option<Arc<KvPool>>, E>,
    ) -> std::result::Result<Option<Arc<KvPool>>, E> {
        let mut m = self.pools.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pool) = m.get(key) {
            return Ok(pool.clone());
        }
        let pool = create()?;
        m.insert(key.to_string(), pool.clone());
        Ok(pool)
    }

    /// The pool `get` would return, without creating one.
    pub fn peek(&self, key: &str) -> Option<Arc<KvPool>> {
        self.pools.lock().unwrap_or_else(|e| e.into_inner()).get(key).cloned().flatten()
    }

    /// Closes and forgets the pools (the model is being unloaded; no sequence of it is in use any more).
    pub fn release(&self) {
        let all: Vec<_> = {
            let mut m = self.pools.lock().unwrap_or_else(|e| e.into_inner());
            m.drain().filter_map(|(_, p)| p).collect()
        };
        for p in all {
            p.close();
        }
    }
}

impl Drop for KvPools {
    fn drop(&mut self) {
        self.release();
    }
}
