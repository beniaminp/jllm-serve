//! Port of `kv/KvTierConfig.java`: the tiered KV storage settings a backend or pool is built with (`backend.kv-tier` and its
//! companions, docs/26).
#![forbid(unsafe_code)]

use crate::codec::Format;
use jllm_base::{Error, Result};
use std::path::PathBuf;

/// Whether a slot may stream its KV layer by layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stream {
    /// Only when the slot's context cannot fit the hot budget.
    Auto,
    /// Never: a slot that does not fit fails when the pool is full.
    Off,
    /// Always (tests and measurements).
    Force,
}

impl Stream {
    /// `Stream.parse`: `auto`; `off` / `false`; `force` / `on` / `true` (any case, trimmed).
    pub fn parse(s: &str) -> Result<Stream> {
        match s.trim().to_lowercase().as_str() {
            "auto" => Ok(Stream::Auto),
            "off" | "false" => Ok(Stream::Off),
            "force" | "on" | "true" => Ok(Stream::Force),
            _ => Err(Error::invalid(format!("must be auto, off or force, got '{s}'"))),
        }
    }
}

/// The tier settings (`KvTierConfig` record).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvTierConfig {
    /// KV bytes the fast tier may hold: the Metal pool's committed blocks (the GPU's share of the working set), or the CPU
    /// pool's slabs in the process's own memory; 0 = no limit of its own (the planner or the pool's capacity decide).
    pub hot_bytes: u64,
    /// Host memory for blocks pushed out of the hot pool, before they go to the SSD (0 = straight to the SSD).
    pub host_bytes: u64,
    /// How the block files store rows.
    pub disk_format: Format,
    /// Bring blocks a prompt is about to adopt closer ahead of time.
    pub prefetch: bool,
    /// The memory planner is on (`backend.memory-plan`): it sizes the hot tier and moves experts as contexts grow.
    pub plan: bool,
    /// A slot whose whole context does not fit the hot budget keeps its KV in host memory and streams one layer at a time
    /// to the GPU.
    pub stream: Stream,
    /// Where the SSD tier lives (block files, memory-mapped slabs).
    pub dir: Option<PathBuf>,
}

impl KvTierConfig {
    /// The canonical constructor with Java's validation: negative budgets are an error (`i64` inputs, like Java's `long`).
    pub fn new(
        hot_bytes: i64,
        host_bytes: i64,
        disk_format: Option<Format>,
        prefetch: bool,
        plan: bool,
        stream: Option<Stream>,
        dir: Option<PathBuf>,
    ) -> Result<KvTierConfig> {
        if hot_bytes < 0 || host_bytes < 0 {
            return Err(Error::invalid("tier budgets must not be negative"));
        }
        Ok(KvTierConfig {
            hot_bytes: hot_bytes as u64,
            host_bytes: host_bytes as u64,
            disk_format: disk_format.unwrap_or(Format::Native),
            prefetch,
            plan,
            stream: stream.unwrap_or(Stream::Auto),
            dir,
        })
    }

    pub fn with_hot_bytes(&self, bytes: u64) -> KvTierConfig {
        KvTierConfig { hot_bytes: bytes, ..self.clone() }
    }

    pub fn with_stream(&self, s: Stream) -> KvTierConfig {
        KvTierConfig { stream: s, ..self.clone() }
    }
}
