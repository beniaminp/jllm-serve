//! Every open Metal backend of the process, attention and Mamba models alike.
//!
//! Port of `metal/DeviceLedger.java`. Metal's working set is the device's, so a model planning its GPU memory
//! (`backend.metal.cpu-moe`) or warning about it must count what the others hold: their own buffers (KV caches, states,
//! activations), and once per weights the part of them on the GPU. The Java identity sets become `Vec`s of `Arc`s
//! compared by pointer; the weights are identified by the [`Resident::weights`] token (a pointer or id of the owner).

use std::collections::HashSet;
use std::sync::{Arc, Mutex, OnceLock};

/// What one backend keeps resident on the GPU.
pub trait Resident: Send + Sync {
    /// Identity of the weights the backend runs (Java `ModelWeights`, compared by identity).
    fn weights(&self) -> usize;
    /// Bytes of the weights given to the GPU (all of them, unless experts are left on the CPU).
    fn gpu_weight_bytes(&self) -> u64;
    /// Bytes of the backend's own buffers.
    fn own_bytes(&self) -> u64;
}

/// A set of live backends. [`DeviceLedger::global`] is the process's ledger, as the static set in Java.
#[derive(Default)]
pub struct DeviceLedger {
    live: Mutex<Vec<Arc<dyn Resident>>>,
}

impl DeviceLedger {
    /// The process-wide ledger.
    pub fn global() -> &'static DeviceLedger {
        static GLOBAL: OnceLock<DeviceLedger> = OnceLock::new();
        GLOBAL.get_or_init(DeviceLedger::default)
    }

    fn live(&self) -> std::sync::MutexGuard<'_, Vec<Arc<dyn Resident>>> {
        self.live.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Registers a backend (adding one already present does nothing, as in the Java identity set).
    pub fn add(&self, r: Arc<dyn Resident>) {
        let mut live = self.live();
        if !live.iter().any(|o| Arc::ptr_eq(o, &r)) {
            live.push(r);
        }
    }

    /// Unregisters a backend.
    pub fn remove(&self, r: &Arc<dyn Resident>) {
        self.live().retain(|o| !Arc::ptr_eq(o, r));
    }

    /// GPU-resident bytes of every open backend: their buffers, and once per weights their GPU share.
    pub fn total(&self) -> u64 {
        let live = self.live();
        let mut b = 0u64;
        let mut counted: HashSet<usize> = HashSet::new();
        for o in live.iter() {
            b += o.own_bytes();
            if counted.insert(o.weights()) {
                b += o.gpu_weight_bytes();
            }
        }
        b
    }

    /// GPU-resident bytes of every open backend but `me`: their buffers, and once per weights their GPU share, except
    /// the weights `me` runs (those are `me`'s to count).
    pub fn others(&self, me: &Arc<dyn Resident>) -> u64 {
        let live = self.live();
        let mut b = 0u64;
        let mut counted: HashSet<usize> = HashSet::new();
        for o in live.iter() {
            if Arc::ptr_eq(o, me) {
                continue;
            }
            b += o.own_bytes();
            if o.weights() != me.weights() && counted.insert(o.weights()) {
                b += o.gpu_weight_bytes();
            }
        }
        b
    }
}
