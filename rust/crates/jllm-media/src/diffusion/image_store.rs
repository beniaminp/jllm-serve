//! Port of `diffusion/ImageStore.java`: generated images kept for a while so `response_format: "url"` can point at
//! them (`GET /v1/images/files/<id>.png`) and chat tools can show a picture inline. A bounded in-memory LRU (by
//! count and by bytes); the id is 24 lowercase hex characters from `/dev/urandom` (Java `SecureRandom` 12 bytes).

#![forbid(unsafe_code)]

use std::io::Read;

/// Bounded LRU of PNG bytes by random id (Java `ImageStore`).
pub struct ImageStore {
    max_images: usize,
    max_bytes: u64,
    /// Least recently used first, most recent last (Java's access-ordered `LinkedHashMap`).
    entries: Vec<(String, Vec<u8>)>,
    bytes: u64,
}

impl ImageStore {
    pub fn new(max_images: usize, max_bytes: u64) -> ImageStore {
        ImageStore { max_images, max_bytes, entries: Vec::new(), bytes: 0 }
    }

    /// Keeps a PNG and returns its id (an unguessable token: the URL is the capability to read it).
    pub fn put(&mut self, png: &[u8]) -> String {
        let mut id = [0u8; 12];
        let ok = std::fs::File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(&mut id))
            .is_ok();
        if !ok {
            fill_fallback(&mut id);
        }
        let key: String = id.iter().map(|b| format!("{b:02x}")).collect();
        self.entries.push((key.clone(), png.to_vec()));
        self.bytes += png.len() as u64;
        while self.entries.len() > self.max_images
            || (self.bytes > self.max_bytes && self.entries.len() > 1)
        {
            let (_, oldest) = self.entries.remove(0);
            self.bytes -= oldest.len() as u64;
        }
        key
    }

    /// The PNG with this id, or `None` (unknown or evicted); marks it most recently used.
    pub fn get(&mut self, id: &str) -> Option<Vec<u8>> {
        let pos = self.entries.iter().position(|(k, _)| k == id)?;
        let e = self.entries.remove(pos);
        let out = e.1.clone();
        self.entries.push(e);
        Some(out)
    }

    pub fn size(&self) -> usize {
        self.entries.len()
    }
}

fn fill_fallback(out: &mut [u8]) {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
        .hash(&mut h);
    std::process::id().hash(&mut h);
    let mut state = h.finish();
    for b in out.iter_mut() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *b = state as u8;
    }
}
