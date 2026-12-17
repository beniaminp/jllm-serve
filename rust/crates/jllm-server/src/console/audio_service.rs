//! A minimal port of `web/audio/AudioService.java` and `AudioStore.java` for work package W4's `transcribe_audio` /
//! `speak` tools: the in-memory audio models (reusing the SV4 `AudioRoutes` `AudioModels` registry and fakes), the
//! clip store the chat tools name by id, and the decoder/audio settings built from the current console settings.
#![forbid(unsafe_code)]

use super::settings_service::SettingsService;
use crate::audio_routes::{AudioKind, AudioModels};
use jllm_base::Settings;
use jllm_media::audio::{AudioDecoder, AudioSettings};
use std::io::Read;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

const MAX_BYTES: usize = 512 << 20;
const TTL_MS: i64 = 6 * 3_600_000;

fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

/// A stored clip: a complete WAV file (`AudioStore.Clip`).
#[derive(Clone, Debug)]
pub struct AudioClip {
    pub id: String,
    pub wav: Vec<u8>,
    pub sample_rate: i32,
    pub seconds: f64,
    pub label: String,
    pub created: i64,
}

/// `web/audio/AudioStore.java`: least-recently-used clips in memory, with a size budget and a time-to-live.
pub struct AudioStore {
    clips: Vec<AudioClip>,
    bytes: usize,
}

impl Default for AudioStore {
    fn default() -> Self {
        AudioStore::new()
    }
}

impl AudioStore {
    pub fn new() -> AudioStore {
        AudioStore { clips: Vec::new(), bytes: 0 }
    }

    fn new_id() -> String {
        let mut b = [0u8; 8];
        let ok = std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut b)).is_ok();
        if !ok {
            let t = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
            let mut s = t ^ (u64::from(std::process::id()) << 32);
            for out in &mut b {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *out = s as u8;
            }
        }
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    pub fn put(&mut self, wav: &[u8], sample_rate: i32, seconds: f64, label: &str) -> AudioClip {
        let c = AudioClip {
            id: AudioStore::new_id(),
            wav: wav.to_vec(),
            sample_rate,
            seconds,
            label: label.to_string(),
            created: now_ms(),
        };
        self.clips.push(c.clone());
        self.bytes += wav.len();
        self.evict();
        c
    }

    /// The clip with this id (and mark it most recently used), or Java's `NoSuchElementException` message.
    pub fn get(&mut self, id: &str) -> Result<AudioClip, String> {
        let Some(pos) = self.clips.iter().position(|c| c.id == id) else {
            return Err(format!("no audio clip {id} (clips are kept for a few hours)"));
        };
        let c = self.clips.remove(pos);
        self.clips.push(c.clone());
        Ok(c)
    }

    pub fn remove(&mut self, id: &str) -> bool {
        if let Some(pos) = self.clips.iter().position(|c| c.id == id) {
            let c = self.clips.remove(pos);
            self.bytes = self.bytes.saturating_sub(c.wav.len());
            true
        } else {
            false
        }
    }

    pub fn size(&self) -> usize {
        self.clips.len()
    }

    fn evict(&mut self) {
        let now = now_ms();
        let mut i = 0usize;
        while i < self.clips.len() {
            let c = &self.clips[i];
            if now - c.created > TTL_MS || (self.bytes > MAX_BYTES && self.clips.len() > 1) {
                let len = self.clips[i].wav.len();
                self.clips.remove(i);
                self.bytes = self.bytes.saturating_sub(len);
            } else if self.bytes <= MAX_BYTES {
                break;
            } else {
                i += 1;
            }
        }
    }
}

/// The console's audio models, clip store and settings (`AudioService`).
pub struct AudioService {
    models: AudioModels,
    store: Mutex<AudioStore>,
    settings: Arc<SettingsService>,
}

impl AudioService {
    pub fn new(settings: Arc<SettingsService>) -> AudioService {
        AudioService {
            models: AudioModels::new(),
            store: Mutex::new(AudioStore::new()),
            settings,
        }
    }

    pub fn models(&self) -> &AudioModels {
        &self.models
    }

    pub fn store(&self) -> &Mutex<AudioStore> {
        &self.store
    }

    /// The typed `audio.*` settings of the current console settings (`AudioService.audioSettings`).
    pub fn audio_settings(&self) -> Result<AudioSettings, String> {
        AudioSettings::of(&self.settings.current()).map_err(|e| e.to_string())
    }

    /// Decoder for uploads with the current `audio.ffmpeg` and `audio.max-seconds` (`AudioService.decoder`).
    pub fn decoder(&self) -> Result<AudioDecoder, String> {
        let a = self.audio_settings()?;
        Ok(AudioDecoder::new(&a.ffmpeg, a.max_seconds))
    }

    /// `AudioService.current()` isn't null in the console; the resolver keeps its Java message for callers that hold no
    /// service. The speech tool's dynamic voices note.
    pub fn voices_note(&self) -> String {
        for e in self.models.list() {
            if let Some(voices) = e.voices {
                return format!(" Voices: {} (omit voice for the default).", voices.join(", "));
            }
        }
        String::new()
    }

    pub fn resolve(&self, kind: AudioKind, id: Option<&str>) -> Result<crate::audio_routes::ResolvedEntry, String> {
        self.models.resolve(kind, id)
    }

    /// Convenience for W6/tests: the effective settings snapshot helper.
    pub fn settings_snapshot(&self) -> Settings {
        self.settings.current()
    }
}
