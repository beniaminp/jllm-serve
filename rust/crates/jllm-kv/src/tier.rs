//! Port of `kv/KvTier.java`: builds the block store behind a pool: warm tier in host memory, then (possibly compressed)
//! block files.
#![forbid(unsafe_code)]

use crate::codec_spill::CodecSpill;
use crate::file_spill::FileSpill;
use crate::pool::KvPool;
use crate::spill::KvSpill;
use crate::tier_config::KvTierConfig;
use crate::tiered::TieredSpill;
use std::io;
use std::path::Path;
use std::sync::Arc;

/// Gives `pool` the tiered spill store of `cfg`: blocks it evicts go to a host-memory tier of `cfg.host_bytes`, whose
/// overflow goes to files under `dir` (at most `max_bytes`), stored in `cfg.disk_format` where the pool's row type allows.
/// Files are named by the model's fingerprint, the pool's row layout and the disk format, so a run with other settings never
/// reads them.
pub fn attach(pool: &KvPool, cfg: &KvTierConfig, fingerprint: &str, dir: &Path, max_bytes: u64) -> io::Result<Arc<TieredSpill>> {
    let codec = pool.storage().codec(cfg.disk_format);
    let fp = format!(
        "{fingerprint}|{}{}",
        pool.format(),
        codec.as_ref().map_or(String::new(), |c| format!("|disk={}", c.describe()))
    );
    let files: Arc<FileSpill> = Arc::new(FileSpill::new(dir, &fp, max_bytes)?);
    let lowest: Arc<dyn KvSpill> = match codec {
        Some(c) if !c.identity() => Arc::new(CodecSpill::new(files, c)),
        _ => files,
    };
    let tiered = Arc::new(TieredSpill::new(Some(lowest), cfg.host_bytes));
    pool.set_spill(Some(tiered.clone()));
    pool.set_prefetch(cfg.prefetch);
    Ok(tiered)
}
