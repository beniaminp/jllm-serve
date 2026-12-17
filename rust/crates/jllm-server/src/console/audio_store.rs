//! Port of `web/audio/AudioStore.java`: short-lived audio clips held in memory for chat tools and the player.
//! Bounded by 512 MB and a 6 h time-to-live, least recently used first out.
#![forbid(unsafe_code)]

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_BYTES: usize = 512 << 20;
const TTL_MS: i64 = 6 * 3_600_000;

/// A stored clip: a complete WAV file.
#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    pub id: String,
    pub wav: Vec<u8>,
    pub sample_rate: i32,
    pub seconds: f64,
    pub label: String,
    pub created: i64,
}

pub struct AudioStore {
    /// Least recently used first (Java access-ordered `LinkedHashMap`).
    entries: Vec<Clip>,
    bytes: usize,
}

impl Default for AudioStore {
    fn default() -> Self {
        AudioStore::new()
    }
}

fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

fn random_id16() -> String {
    use std::io::Read;
    let mut b = [0u8; 8];
    let ok = std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut b))
        .is_ok();
    if !ok {
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let t = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0)
            ^ ((std::process::id() as u64) << 32)
            ^ COUNT.fetch_add(1, Ordering::Relaxed);
        let mut x = t.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for byte in &mut b {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            *byte = (x >> 24) as u8;
        }
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

impl AudioStore {
    pub fn new() -> AudioStore {
        AudioStore { entries: Vec::new(), bytes: 0 }
    }

    pub fn put(&mut self, wav: &[u8], sample_rate: i32, seconds: f64, label: &str) -> Clip {
        let c = Clip {
            id: random_id16(),
            wav: wav.to_vec(),
            sample_rate,
            seconds,
            label: label.to_string(),
            created: now_ms(),
        };
        self.bytes += c.wav.len();
        self.entries.push(c.clone());
        self.evict();
        c
    }

    pub fn get(&mut self, id: &str) -> Result<Clip, String> {
        let Some(pos) = self.entries.iter().position(|c| c.id == id) else {
            return Err(format!("no audio clip {id} (clips are kept for a few hours)"));
        };
        let c = self.entries.remove(pos);
        let out = c.clone();
        self.entries.push(c);
        Ok(out)
    }

    pub fn remove(&mut self, id: &str) -> bool {
        if let Some(pos) = self.entries.iter().position(|c| c.id == id) {
            let c = self.entries.remove(pos);
            self.bytes -= c.wav.len();
            true
        } else {
            false
        }
    }

    pub fn size(&self) -> usize {
        self.entries.len()
    }

    fn evict(&mut self) {
        let now = now_ms();
        let mut i = 0usize;
        while i < self.entries.len() {
            let remove = {
                let c = &self.entries[i];
                now - c.created > TTL_MS || (self.bytes > MAX_BYTES && self.entries.len() > 1)
            };
            if remove {
                let c = self.entries.remove(i);
                self.bytes -= c.wav.len();
            } else if self.bytes <= MAX_BYTES {
                break;
            } else {
                i += 1;
            }
        }
    }
}
