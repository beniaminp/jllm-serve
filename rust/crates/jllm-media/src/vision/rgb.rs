//! Port of `vision/Rgb.java`: a decoded picture, 3 bytes (R, G, B) per pixel, row by row.

use jllm_base::{Error, Result};
use sha2::{Digest, Sha256};

/// `width x height` pixels; `data` holds `3 * width * height` bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Rgb {
    /// # Errors
    /// `IllegalArgumentException` in Java: a zero side or a buffer of the wrong size.
    pub fn new(width: usize, height: usize, data: Vec<u8>) -> Result<Rgb> {
        let want = width.checked_mul(height).and_then(|n| n.checked_mul(3));
        if width == 0 || height == 0 || want != Some(data.len()) {
            return Err(Error::invalid(format!(
                "a {width}x{height} RGB image needs {} bytes, got {}",
                (width as u128) * (height as u128) * 3,
                data.len()
            )));
        }
        Ok(Rgb { width, height, data })
    }

    /// SHA-256 of `"<w>x<h>:"` and the pixels (lower-case hex): identifies the picture for caches.
    pub fn hash(&self) -> String {
        let mut h = Sha256::new();
        h.update(format!("{}x{}:", self.width, self.height).as_bytes());
        h.update(&self.data);
        h.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    pub fn r(&self, x: usize, y: usize) -> u8 {
        self.data[3 * (y * self.width + x)]
    }

    pub fn g(&self, x: usize, y: usize) -> u8 {
        self.data[3 * (y * self.width + x) + 1]
    }

    pub fn b(&self, x: usize, y: usize) -> u8 {
        self.data[3 * (y * self.width + x) + 2]
    }
}
