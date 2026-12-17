//! A minimal port of `web/images/ImageService.java` for work package W4's `generate_image` / `edit_image` tools: the
//! in-memory image models and their `ImageStore` of recent pictures. The media controllers and loading jobs belong to
//! W6; W6 can register pipelines here through [`ImageService::register`] (as Java's `ModelManager` calls
//! `images.register`), while the tools work and answer Java's status/errors when no model is registered.
#![forbid(unsafe_code)]

use jllm_media::diffusion::{ImagePipeline, ImageStore};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

/// A loaded image pipeline (`ImageService.Loaded`).
pub struct ImageModel {
    id: String,
    source: String,
    pipeline: Mutex<ImagePipeline>,
    settings: BTreeMap<String, String>,
    loaded_at: i64,
    load_seconds: f64,
    requests: AtomicU64,
    images: AtomicU64,
    active: AtomicUsize,
    closing: AtomicBool,
}

impl ImageModel {
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn pipeline(&self) -> &Mutex<ImagePipeline> {
        &self.pipeline
    }

    pub fn settings(&self) -> &BTreeMap<String, String> {
        &self.settings
    }

    pub fn loaded_at(&self) -> i64 {
        self.loaded_at
    }

    pub fn load_seconds(&self) -> f64 {
        self.load_seconds
    }

    pub fn images(&self) -> u64 {
        self.images.load(Ordering::Relaxed)
    }

    pub fn requests(&self) -> u64 {
        self.requests.load(Ordering::Relaxed)
    }

    pub fn active(&self) -> usize {
        self.active.load(Ordering::Relaxed)
    }

    pub fn closing(&self) -> bool {
        self.closing.load(Ordering::Acquire)
    }

    /// Marks the start of a request; fails while the model is being unloaded (`ImageService.Loaded.lease`).
    pub fn lease(self: &Arc<Self>) -> Result<ImageLease, String> {
        if self.closing() {
            return Err(format!("model {} is being unloaded", self.id));
        }
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.active.fetch_add(1, Ordering::Relaxed);
        Ok(ImageLease { model: self.clone() })
    }

    pub fn count_images(&self, n: usize) {
        self.images.fetch_add(n as u64, Ordering::Relaxed);
    }
}

/// A request lease on an [`ImageModel`].
pub struct ImageLease {
    model: Arc<ImageModel>,
}

impl ImageLease {
    pub fn model(&self) -> &Arc<ImageModel> {
        &self.model
    }
}

impl Drop for ImageLease {
    fn drop(&mut self) {
        self.model.active.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The image models in memory and the pictures generated recently (`ImageService`).
pub struct ImageService {
    loaded: Mutex<Vec<Arc<ImageModel>>>,
    store: Mutex<ImageStore>,
}

impl Default for ImageService {
    fn default() -> Self {
        ImageService::new()
    }
}

impl ImageService {
    pub fn new() -> ImageService {
        ImageService {
            loaded: Mutex::new(Vec::new()),
            store: Mutex::new(ImageStore::new(128, 512 << 20)),
        }
    }

    pub fn store(&self) -> &Mutex<ImageStore> {
        &self.store
    }

    pub fn loaded(&self) -> Vec<Arc<ImageModel>> {
        self.loaded.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn has(&self, id: &str) -> bool {
        self.loaded.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|m| m.id == id)
    }

    /// Registers a loaded pipeline under `id` (replacing an existing entry, as Java's `LinkedHashMap.put` does).
    pub fn register(
        &self,
        id: &str,
        source: &str,
        pipeline: ImagePipeline,
        settings: BTreeMap<String, String>,
        load_seconds: f64,
    ) -> Arc<ImageModel> {
        let model = Arc::new(ImageModel {
            id: id.to_string(),
            source: source.to_string(),
            pipeline: Mutex::new(pipeline),
            settings,
            loaded_at: now_ms(),
            load_seconds,
            requests: AtomicU64::new(0),
            images: AtomicU64::new(0),
            active: AtomicUsize::new(0),
            closing: AtomicBool::new(false),
        });
        let mut list = self.loaded.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = list.iter().position(|m| m.id == id) {
            list[pos] = model.clone();
        } else {
            list.push(model.clone());
        }
        model
    }

    /// The model a request names: by id; when the id is unknown or missing and exactly one image model is loaded,
    /// that one. Messages are Java's; the tools turn any failure into the fixed "no image model is loaded" message.
    pub fn resolve(&self, id: Option<&str>) -> Result<Arc<ImageModel>, String> {
        let list = self.loaded.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(id) = id
            && let Some(m) = list.iter().find(|m| m.id == id)
        {
            return Ok(m.clone());
        }
        if list.len() == 1 {
            return Ok(list[0].clone());
        }
        if list.is_empty() {
            return Err("no image model is loaded: load one in the web console (Models tab), e.g. stabilityai/sd-turbo".into());
        }
        let names: Vec<&str> = list.iter().map(|m| m.id.as_str()).collect();
        Err(format!(
            "image model '{}' is not loaded; loaded: {}",
            id.unwrap_or("null"),
            names.join(", ")
        ))
    }

    /// Unloads a model (closes its pipeline by dropping the entry). W6 drives this from `ModelManager`.
    pub fn unload(&self, id: &str) -> Result<(), String> {
        let mut list = self.loaded.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pos) = list.iter().position(|m| m.id == id) else {
            return Err(format!("model '{id}' is not loaded"));
        };
        let m = list.remove(pos);
        m.closing.store(true, Ordering::Release);
        Ok(())
    }
}
