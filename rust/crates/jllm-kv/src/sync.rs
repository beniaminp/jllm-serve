//! The synchronization primitives of the pool, switchable to `loom`'s for the model-checking tests.
//!
//! Only what the refcount / evict protocol itself uses goes through here (the pool's mutex and its flags); the storage
//! and spill objects are plain `std` `Arc`s because they are not part of the protocol being checked.
#![forbid(unsafe_code)]

#[cfg(loom)]
pub(crate) use loom::sync::{Mutex, MutexGuard};
#[cfg(not(loom))]
pub(crate) use std::sync::{Mutex, MutexGuard};

/// Locks `m`; a poisoned lock (a panic while the pool's books were being changed) is taken over as it is, as Java's
/// monitors are: the panic is the bug, a second one from every later caller helps nobody.
pub(crate) fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    }
}
