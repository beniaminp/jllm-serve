//! Port of `web/audio/AudioService.java`: the console's audio models (A5 `AudioModels`: Whisper and OuteTTS), the
//! clip store for chat tools, and the cached `AudioDecoder` built from the current `audio.*` settings.
#![forbid(unsafe_code)]

use super::audio_store::{AudioStore, Clip};
use super::error::ConsoleError;
use super::settings_service::SettingsService;
use jllm_media::audio::audio_api::WhisperDefaults;
use jllm_media::audio::audio_models::{Entry, Kind};
use jllm_media::audio::audio_settings::AudioSettings;
use jllm_media::audio::{wav, AudioDecoder, AudioModels};
use jllm_base::{Error, Settings};
use jllm_model::hub::HuggingFaceHub;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub struct AudioService {
    models: AudioModels,
    store: Mutex<AudioStore>,
    settings: Arc<SettingsService>,
    decoder: Mutex<Option<(String, AudioDecoder)>>,
}

impl AudioService {
    pub fn new(settings: Arc<SettingsService>) -> AudioService {
        AudioService {
            models: AudioModels::new(),
            store: Mutex::new(AudioStore::new()),
            settings,
            decoder: Mutex::new(None),
        }
    }

    pub fn models(&self) -> &AudioModels {
        &self.models
    }

    pub fn store(&self) -> &Mutex<AudioStore> {
        &self.store
    }

    /// Whether `dir` holds an audio checkpoint (checked after a download, before the text-model loader runs).
    pub fn is_audio(&self, dir: &Path) -> bool {
        AudioModels::looks_like_audio(dir)
    }

    /// Loads the audio checkpoint in `dir` as `id`.
    pub fn load(
        &self,
        s: &Settings,
        hub: &HuggingFaceHub,
        id: &str,
        source: &str,
        dir: &Path,
    ) -> Result<Entry, Error> {
        self.models.load(s, hub, id, source, dir)
    }

    pub fn has(&self, id: &str) -> bool {
        self.models.has(id)
    }

    pub fn unload(&self, id: &str) -> Result<(), Error> {
        self.models.unload(id)
    }

    pub fn loaded(&self) -> Vec<Entry> {
        self.models.list()
    }

    pub fn audio_settings(&self) -> Result<AudioSettings, ConsoleError> {
        AudioSettings::of(&self.settings.current()).map_err(ConsoleError::from)
    }

    /// Decoder for uploads with the current `audio.ffmpeg` and `audio.max-seconds`, cached by both values.
    pub fn decoder(&self) -> Result<AudioDecoder, ConsoleError> {
        let a = self.audio_settings()?;
        let key = format!("{}|{}", a.ffmpeg, a.max_seconds);
        let mut cache = self.decoder.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((k, d)) = cache.as_ref()
            && *k == key
        {
            return Ok(d.clone());
        }
        let d = AudioDecoder::new(&a.ffmpeg, a.max_seconds);
        *cache = Some((key, d.clone()));
        Ok(d)
    }

    pub fn store_wav(&self, bytes: &[u8], label: &str) -> Result<Clip, String> {
        let a = wav::read(bytes).map_err(|e| e.to_string())?;
        let mut store = self.store.lock().unwrap_or_else(|e| e.into_inner());
        Ok(store.put(bytes, a.sample_rate, a.seconds(), label))
    }

    pub fn whisper_defaults(&self) -> Result<WhisperDefaults, ConsoleError> {
        Ok(WhisperDefaults::of(&self.audio_settings()?))
    }

    pub fn close(&self) {
        self.models.close();
    }
}

impl Drop for AudioService {
    fn drop(&mut self) {
        self.models.close();
    }
}

/// Kind label used in error messages and `/api/audio/models`.
pub fn kind_label(kind: Kind) -> &'static str {
    kind.label()
}
