//! Port of `audio/AudioModels.java`: the audio models in memory, by the id clients use in the `model` field, and the
//! loader that recognises what a downloaded checkpoint is: a Whisper checkpoint is a speech-to-text model, an OuteTTS
//! language model (a Qwen2 checkpoint whose vocabulary has the `<|audio_start|>` / `<|text_start|>` tokens) a
//! text-to-speech model.

#![forbid(unsafe_code)]

use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use jllm_base::{Error, Result, Settings};
use jllm_model::hub::HuggingFaceHub;

use super::audio_settings::AudioSettings;
use super::outetts::OuteTts;
use super::speech::SpeechModel;
use super::whisper_model::{SpeechToText, WhisperModel};
use super::whisper_weights::is_whisper;

/// `AudioModels.Kind`: what a checkpoint is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    SpeechToText,
    TextToSpeech,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Kind::SpeechToText => "speech-to-text",
            Kind::TextToSpeech => "text-to-speech",
        }
    }
}

/// `AudioModels.Entry`: a loaded model; exactly one of `stt` and `tts` is set.
#[derive(Clone)]
pub struct Entry {
    pub id: String,
    pub kind: Kind,
    pub source: String,
    pub backend: String,
    /// `System.currentTimeMillis()` when the load finished.
    pub loaded_at: i64,
    pub load_seconds: f64,
    pub stt: Option<Arc<dyn SpeechToText>>,
    pub tts: Option<Arc<dyn SpeechModel>>,
}

impl fmt::Debug for Entry {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Entry")
            .field("id", &self.id)
            .field("kind", &self.kind)
            .field("source", &self.source)
            .field("backend", &self.backend)
            .field("loaded_at", &self.loaded_at)
            .field("load_seconds", &self.load_seconds)
            .field("stt", &self.stt.is_some())
            .field("tts", &self.tts.is_some())
            .finish()
    }
}

impl Entry {
    pub fn description(&self) -> String {
        if let Some(stt) = &self.stt {
            stt.description()
        } else if let Some(tts) = &self.tts {
            tts.describe()
        } else {
            String::new()
        }
    }
}

/// A failure of the model registry: Java's `NoSuchElementException` (a model that is not loaded / not of the kind) or
/// `IllegalStateException` (a duplicate id). Wrapped in [`Error::Other`], so a server can downcast it and answer 404
/// for [`AudioModelError::NoSuchModel`].
#[derive(Debug)]
pub enum AudioModelError {
    NoSuchModel(String),
    AlreadyLoaded(String),
}

impl AudioModelError {
    pub fn message(&self) -> &str {
        match self {
            AudioModelError::NoSuchModel(m) | AudioModelError::AlreadyLoaded(m) => m,
        }
    }

    /// The registry error inside `e`, if it is one.
    pub fn of(e: &Error) -> Option<&AudioModelError> {
        match e {
            Error::Other(b) => b.downcast_ref::<AudioModelError>(),
            _ => None,
        }
    }
}

impl fmt::Display for AudioModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for AudioModelError {}

fn no_such_model(msg: impl Into<String>) -> Error {
    Error::other(AudioModelError::NoSuchModel(msg.into()))
}

fn already_loaded(msg: impl Into<String>) -> Error {
    Error::other(AudioModelError::AlreadyLoaded(msg.into()))
}

/// The audio models in memory (`AudioModels`), in insertion order.
pub struct AudioModels {
    models: Mutex<Vec<Entry>>,
}

impl Default for AudioModels {
    fn default() -> Self {
        AudioModels::new()
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl AudioModels {
    pub fn new() -> AudioModels {
        AudioModels { models: Mutex::new(Vec::new()) }
    }

    /// What the checkpoint in `dir` is, or `None` when it is not an audio model.
    pub fn detect(dir: &Path) -> Option<Kind> {
        if is_whisper(dir) {
            return Some(Kind::SpeechToText);
        }
        if OuteTts::is_oute_tts(dir) {
            return Some(Kind::TextToSpeech);
        }
        None
    }

    /// Registers a speech-to-text model directly (tests and in-memory adapters).
    pub fn add_stt(&self, id: &str, source: &str, model: Arc<dyn SpeechToText>) -> Result<()> {
        let mut models = lock(&self.models);
        if models.iter().any(|x| x.id == id) {
            return Err(already_loaded(format!("a model named '{id}' is already loaded")));
        }
        models.push(Entry {
            id: id.to_string(),
            kind: Kind::SpeechToText,
            source: source.to_string(),
            backend: model.backend(),
            loaded_at: now_millis(),
            load_seconds: 0.0,
            stt: Some(model),
            tts: None,
        });
        Ok(())
    }

    /// Registers a text-to-speech model directly (tests and in-memory adapters).
    pub fn add_tts(&self, id: &str, source: &str, backend: &str, model: Arc<dyn SpeechModel>) -> Result<()> {
        let mut models = lock(&self.models);
        if models.iter().any(|x| x.id == id) {
            return Err(already_loaded(format!("a model named '{id}' is already loaded")));
        }
        models.push(Entry {
            id: id.to_string(),
            kind: Kind::TextToSpeech,
            source: source.to_string(),
            backend: backend.to_string(),
            loaded_at: now_millis(),
            load_seconds: 0.0,
            stt: None,
            tts: Some(model),
        });
        Ok(())
    }

    /// Loads the checkpoint in `dir` (its kind is detected) and registers it as `id`.
    pub fn load(
        &self,
        s: &Settings,
        hub: &HuggingFaceHub,
        id: &str,
        source: &str,
        dir: &Path,
    ) -> Result<Entry> {
        let kind = Self::detect(dir).ok_or_else(|| {
            let name = dir.file_name().map_or_else(|| "null".to_string(), |n| n.to_string_lossy().into_owned());
            Error::invalid(format!("{name} is not an audio model"))
        })?;
        let a = AudioSettings::of(s)?;
        let t0 = std::time::Instant::now();
        let e = match kind {
            Kind::SpeechToText => {
                let threads = AudioSettings::cpu_threads(s)?.max(1) as usize;
                let m = WhisperModel::load(dir, &a.backend, threads, a.resident_mb, &a.metal_decoder)?;
                let backend = m.backend_name().to_string();
                let loaded_at = now_millis();
                let load_seconds = t0.elapsed().as_secs_f64();
                Entry {
                    id: id.to_string(),
                    kind,
                    source: source.to_string(),
                    backend,
                    loaded_at,
                    load_seconds,
                    stt: Some(Arc::new(m) as Arc<dyn SpeechToText>),
                    tts: None,
                }
            }
            Kind::TextToSpeech => {
                let m = OuteTts::load(s, hub, dir)?;
                let backend = m.describe();
                let loaded_at = now_millis();
                let load_seconds = t0.elapsed().as_secs_f64();
                Entry {
                    id: id.to_string(),
                    kind,
                    source: source.to_string(),
                    backend,
                    loaded_at,
                    load_seconds,
                    stt: None,
                    tts: Some(Arc::new(m)),
                }
            }
        };
        {
            let mut models = lock(&self.models);
            if models.iter().any(|x| x.id == id) {
                drop(models);
                // Java closes the newly loaded model before throwing
                return Err(already_loaded(format!("a model named '{id}' is already loaded")));
            }
            models.push(e.clone());
        }
        Ok(e)
    }

    pub fn list(&self) -> Vec<Entry> {
        lock(&self.models).clone()
    }

    pub fn has(&self, id: &str) -> bool {
        lock(&self.models).iter().any(|e| e.id == id)
    }

    pub fn get(&self, id: &str) -> Option<Entry> {
        lock(&self.models).iter().find(|e| e.id == id).cloned()
    }

    /// The model of `kind` a request names; with no (or an unknown) name and exactly one of that kind loaded, that one.
    pub fn resolve(&self, kind: Kind, id: Option<&str>) -> Result<Entry> {
        let models = lock(&self.models);
        if let Some(id) = id
            && let Some(e) = models.iter().find(|e| e.id == id)
            && e.kind == kind
        {
            return Ok(e.clone());
        }
        let same: Vec<&Entry> = models.iter().filter(|e| e.kind == kind).collect();
        if same.len() == 1 {
            return Ok(same[0].clone());
        }
        if same.is_empty() {
            return Err(no_such_model(format!(
                "no {} model is loaded: load one (a Whisper checkpoint such as openai/whisper-small for speech-to-text, OuteAI/OuteTTS-0.3-500M for text-to-speech)",
                kind.label()
            )));
        }
        let ids: Vec<&str> = same.iter().map(|e| e.id.as_str()).collect();
        let name = match id {
            Some(id) => id.to_string(),
            None => "null".to_string(),
        };
        Err(no_such_model(format!(
            "model '{name}' is not a loaded {} model; loaded: {}",
            kind.label(),
            ids.join(", ")
        )))
    }

    pub fn unload(&self, id: &str) -> Result<()> {
        let e = {
            let mut models = lock(&self.models);
            let pos = models.iter().position(|x| x.id == id);
            pos.map(|i| models.remove(i))
        };
        match e {
            Some(_) => Ok(()),
            None => Err(no_such_model(format!("model '{id}' is not loaded"))),
        }
    }

    /// Closes every loaded model and forgets them (`AudioModels.close`).
    pub fn close(&self) {
        let all: Vec<Entry> = {
            let mut models = lock(&self.models);
            std::mem::take(&mut *models)
        };
        drop(all);
    }

    /// Whether `dir` holds a checkpoint config naming one of the audio model types (cheap check for listings).
    pub fn looks_like_audio(dir: &Path) -> bool {
        std::panic::catch_unwind(|| dir.join("config.json").is_file() && Self::detect(dir).is_some())
            .unwrap_or(false)
    }
}

impl Drop for AudioModels {
    fn drop(&mut self) {
        self.close();
    }
}

fn now_millis() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0)
}
