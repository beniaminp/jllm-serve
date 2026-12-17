//! Port of `web/chat/ImageStore.java`: pictures uploaded through `POST /api/images` for the `describe_image` tool.
//! Kept in memory, least recently used first out, bounded in bytes (128 MiB); the id is `"img-"` plus the first 12
//! hex digits of the pixel hash.
#![forbid(unsafe_code)]

use jllm_media::vision::image_decoder::{self, MAX_PIXELS};
use jllm_media::vision::Rgb;
use std::sync::Mutex;

const MAX_BYTES: usize = 128 << 20;

#[derive(Default)]
pub struct ChatImageStore {
    images: Mutex<Vec<(String, Rgb)>>,
    bytes: Mutex<usize>,
}

impl ChatImageStore {
    pub fn new() -> ChatImageStore {
        ChatImageStore::default()
    }

    /// Decodes and keeps a picture; the id is the first 12 hex digits of its pixel hash.
    pub fn put(&self, file: &[u8], max_pixels: i64) -> Result<String, String> {
        let limit = if max_pixels > 0 { max_pixels } else { MAX_PIXELS };
        let img = image_decoder::decode_with_limit(file, limit).map_err(|e| e.to_string())?;
        let id = format!("img-{}", &img.hash()[..12]);
        let mut images = self.images.lock().unwrap_or_else(|e| e.into_inner());
        let mut bytes = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = images.iter().position(|(k, _)| *k == id) {
            *bytes -= images[pos].1.data.len();
            images.remove(pos);
        }
        let len = img.data.len();
        images.push((id.clone(), img));
        *bytes += len;
        let mut i = 0usize;
        while *bytes > MAX_BYTES && images.len() > 1 && i < images.len() {
            if images[i].0 == id {
                i += 1;
                continue;
            }
            let (_, old) = images.remove(i);
            *bytes -= old.data.len();
        }
        Ok(id)
    }

    /// The picture with this id, or `None` (unknown, or evicted).
    pub fn get(&self, id: &str) -> Option<Rgb> {
        let mut images = self.images.lock().unwrap_or_else(|e| e.into_inner());
        let pos = images.iter().position(|(k, _)| k == id)?;
        let item = images.remove(pos);
        images.push(item.clone());
        Some(item.1)
    }

    pub fn size(&self) -> usize {
        self.images.lock().unwrap_or_else(|e| e.into_inner()).len()
    }
}
