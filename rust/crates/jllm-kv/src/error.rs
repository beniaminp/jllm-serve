//! Errors of the pool: `kv/KvPoolExhausted.java` and the `IllegalArgumentException`s of `KvSequence`.
#![forbid(unsafe_code)]

use std::fmt;

/// Every block of a [`KvPool`](crate::KvPool) is referenced by a sequence and none can be evicted
/// (`KvPoolExhausted`). The message names the setting to raise, as Java's does.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvPoolExhausted(pub String);

impl fmt::Display for KvPoolExhausted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for KvPoolExhausted {}

/// What a sequence operation can fail with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvError {
    /// The pool is full of referenced blocks.
    Exhausted(KvPoolExhausted),
    /// A bad argument (`IllegalArgumentException` / `IllegalStateException` in Java).
    Invalid(String),
}

impl fmt::Display for KvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KvError::Exhausted(e) => e.fmt(f),
            KvError::Invalid(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for KvError {}

impl From<KvPoolExhausted> for KvError {
    fn from(e: KvPoolExhausted) -> Self {
        KvError::Exhausted(e)
    }
}

impl From<KvError> for jllm_base::Error {
    fn from(e: KvError) -> Self {
        jllm_base::Error::invalid(e.to_string())
    }
}
