//! Port of `model/ShardProvider.java`: supplies safetensors shards to the converter one at a time, so a 60 GB checkpoint
//! can be quantized on a machine that cannot hold all of it on disk.
//!
//! Shard names come from `model.safetensors.index.json`, i.e. from the downloaded repository, and a low-disk
//! implementation deletes `dir/name` on [`ShardProvider::release`]. Implementations must therefore only accept names that
//! [`check_name`] approves: plain file names of `.safetensors` files that live directly in the model directory.
#![forbid(unsafe_code)]

use crate::hub::HuggingFaceHub;
use jllm_base::{Error, Result};
use std::path::{Component, Path, PathBuf};

pub trait ShardProvider: Send + Sync {
    /// Returns the path of `file_name`, downloading it first if necessary.
    fn ensure(&self, file_name: &str) -> Result<PathBuf>;

    /// Called when the converter no longer needs `file_name` (a low-disk implementation deletes it).
    fn release(&self, file_name: &str) -> Result<()>;

    /// The Hub commit the shards come from, recorded in the cache index; `None` when unknown (local files).
    fn commit_sha(&self) -> Option<String> {
        None
    }
}

fn io_err(msg: String) -> Error {
    Error::Io(std::io::Error::other(msg))
}

/// Validates a shard file name taken from an untrusted index: it must be a plain `.safetensors` file name (no directory
/// separators, no `..`) that resolves to a direct child of `dir`.
///
/// Returns `file_name`; errors (an I/O error, as in Java) if the name is rejected.
pub fn check_name<'a>(dir: &Path, file_name: &'a str) -> Result<&'a str> {
    if file_name.trim().is_empty()
        || file_name.contains('/')
        || file_name.contains('\\')
        || file_name.contains("..")
        || file_name.contains('\0')
        || !file_name.ends_with(".safetensors")
    {
        return Err(io_err(format!("invalid shard file name in index: '{file_name}'")));
    }
    // a name with no separator and no `..` is one normal component; the check keeps the Java guarantee explicit
    let mut it = Path::new(file_name).components();
    match (it.next(), it.next()) {
        (Some(Component::Normal(n)), None) if n == file_name => {}
        _ => return Err(io_err(format!("shard file name escapes the model directory: '{file_name}'"))),
    }
    let _ = dir;
    Ok(file_name)
}

/// Files are expected to be present already (`ShardProvider.local`).
pub struct LocalShards {
    dir: PathBuf,
}

impl LocalShards {
    pub fn new(dir: impl Into<PathBuf>) -> LocalShards {
        LocalShards { dir: dir.into() }
    }
}

impl ShardProvider for LocalShards {
    fn ensure(&self, file_name: &str) -> Result<PathBuf> {
        let p = self.dir.join(check_name(&self.dir, file_name)?);
        if !p.is_file() {
            return Err(io_err(format!("missing {}", p.display())));
        }
        Ok(p)
    }

    fn release(&self, file_name: &str) -> Result<()> {
        check_name(&self.dir, file_name)?;
        Ok(())
    }
}

/// The provider of `ModelLoader.shardProvider`: a shard that is not in `dir` yet is downloaded from the Hub (resumable and
/// SHA-256 verified, [`HuggingFaceHub::ensure`]); with `low_disk` (`model.low-disk`) [`ShardProvider::release`] deletes
/// the shard, so a checkpoint larger than the free disk can be quantized one shard at a time. Without it nothing is
/// deleted. The commit is the one the listing reports, `None` when the Hub cannot be reached (the cache then records no
/// commit).
pub struct HubShards<'a> {
    hub: &'a HuggingFaceHub,
    repo: String,
    revision: String,
    dir: PathBuf,
    low_disk: bool,
}

impl<'a> HubShards<'a> {
    pub fn new(hub: &'a HuggingFaceHub, repo: &str, revision: &str, dir: impl Into<PathBuf>, low_disk: bool) -> HubShards<'a> {
        HubShards { hub, repo: repo.to_string(), revision: revision.to_string(), dir: dir.into(), low_disk }
    }
}

impl ShardProvider for HubShards<'_> {
    fn ensure(&self, file_name: &str) -> Result<PathBuf> {
        let p = self.dir.join(check_name(&self.dir, file_name)?);
        if p.is_file() {
            return Ok(p);
        }
        self.hub.ensure(&self.repo, &self.revision, &self.dir, file_name)
    }

    fn release(&self, file_name: &str) -> Result<()> {
        let name = check_name(&self.dir, file_name)?;
        if self.low_disk {
            match std::fs::remove_file(self.dir.join(name)) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
            eprintln!("\ndeleted {name} (model.low-disk)");
        }
        Ok(())
    }

    fn commit_sha(&self) -> Option<String> {
        self.hub.commit_sha(&self.repo, &self.revision).ok().flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_safetensors_names_pass() {
        let d = Path::new("/m");
        assert_eq!(check_name(d, "model-00001-of-00002.safetensors").unwrap(), "model-00001-of-00002.safetensors");
        for bad in ["", " ", "a/b.safetensors", "..\\x.safetensors", "../x.safetensors", "a..b.safetensors", "x.bin", "x.safetensors\0", "x.safetensors.part"] {
            let e = check_name(d, bad).unwrap_err().to_string();
            assert!(e.starts_with("invalid shard file name in index: '"), "{bad:?}: {e}");
        }
    }

    #[test]
    fn hub_shards_delete_only_in_low_disk_mode() {
        let dir = tempfile::tempdir().unwrap();
        let hub = HuggingFaceHub::with(Some("http://127.0.0.1:9"), None, 200).unwrap();
        for (low, kept) in [(false, true), (true, false)] {
            let s = HubShards::new(&hub, "org/m", "main", dir.path(), low);
            std::fs::write(dir.path().join("a.safetensors"), b"x").unwrap();
            assert_eq!(s.ensure("a.safetensors").unwrap(), dir.path().join("a.safetensors"), "present: no request");
            s.release("a.safetensors").unwrap();
            assert_eq!(dir.path().join("a.safetensors").exists(), kept, "low_disk={low}");
            s.release("a.safetensors").unwrap(); // already gone is fine
        }
        let s = HubShards::new(&hub, "org/m", "main", dir.path(), true);
        assert!(s.release("../x.safetensors").is_err());
        assert!(s.ensure("b.safetensors").is_err(), "missing and the Hub is unreachable");
    }

    #[test]
    fn local_shards_need_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let s = LocalShards::new(dir.path());
        assert!(s.ensure("a.safetensors").unwrap_err().to_string().starts_with("missing "));
        std::fs::write(dir.path().join("a.safetensors"), b"x").unwrap();
        assert_eq!(s.ensure("a.safetensors").unwrap(), dir.path().join("a.safetensors"));
        s.release("a.safetensors").unwrap();
        assert!(dir.path().join("a.safetensors").exists(), "the local provider never deletes");
        assert!(s.release("../a.safetensors").is_err());
        assert_eq!(s.commit_sha(), None);
    }
}
