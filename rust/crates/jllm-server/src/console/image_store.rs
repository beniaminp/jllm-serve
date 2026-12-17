//! Port of `web/chat/ImageStore.java`: pictures uploaded to `POST /api/images` for the chat tools, decoded into
//! RGB and kept in memory (least recently used first out, 128 MB). The id is `img-` plus the first 12 hex digits of
//! the pixel hash.
#![forbid(unsafe_code)]

use jllm_media::vision::image_decoder;
use jllm_media::vision::Rgb;

const MAX_BYTES: usize = 128 << 20;

pub struct ImageStore {
    /// Least recently used first; `get` moves the hit to the end (Java's access-ordered `LinkedHashMap`).
    entries: Vec<(String, Rgb)>,
    bytes: usize,
}

impl Default for ImageStore {
    fn default() -> Self {
        ImageStore::new()
    }
}

impl ImageStore {
    pub fn new() -> ImageStore {
        ImageStore { entries: Vec::new(), bytes: 0 }
    }

    /// Decodes and keeps a picture; the id is `img-` and the first 12 hex digits of its pixel hash.
    pub fn put(&mut self, file: &[u8], max_pixels: i64) -> Result<String, String> {
        let img = image_decoder::decode_with_limit(file, max_pixels).map_err(|e| e.to_string())?;
        let id = format!("img-{}", &img.hash()[..12.min(img.hash().len())]);
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == id) {
            // Access-ordered LinkedHashMap.put moves a replaced entry to the end; the byte counter is unchanged.
            let (_, _old) = self.entries.remove(pos);
            self.entries.push((id.clone(), img));
        } else {
            self.bytes += img.data.len();
            self.entries.push((id.clone(), img));
        }
        let mut i = 0usize;
        while self.bytes > MAX_BYTES && self.entries.len() > 1 && i < self.entries.len() {
            if self.entries[i].0 != id {
                let (_, old) = self.entries.remove(i);
                self.bytes -= old.data.len();
            } else {
                i += 1;
            }
        }
        Ok(id)
    }

    /// The picture with this id, or `None` (unknown, or evicted); marks it most recently used.
    pub fn get(&mut self, id: &str) -> Option<Rgb> {
        let pos = self.entries.iter().position(|(k, _)| k == id)?;
        let e = self.entries.remove(pos);
        let out = e.1.clone();
        self.entries.push(e);
        Some(out)
    }

    pub fn size(&self) -> usize {
        self.len()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
