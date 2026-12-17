//! Port of `web/images/ImageService.java`: the image models in memory (Stable Diffusion pipelines of D4) and the
//! generated pictures kept by `ImageStore`. Each request holds a `Lease` so unloading waits for a running generation.
#![forbid(unsafe_code)]

use super::error::ConsoleError;
use super::log_buffer;
use jllm_base::Value;
use jllm_media::diffusion::image_pipeline::{Defaults, ImagePipeline};
use jllm_media::diffusion::image_store::ImageStore;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

/// `ImageService.View` (JSON field order: id, source, description, backend, contextLength, quant, weightBytes,
/// template, loadedAt, loadSeconds, requests, generatedTokens, lastTokensPerSecond, active, settings, slots, busy,
/// kind, defaults, sizeMultiple, inpaintUnet, memoryBytes).
#[derive(Clone, Debug)]
pub struct ImageView {
    pub id: String,
    pub source: String,
    pub description: String,
    pub backend: String,
    pub context_length: i32,
    pub quant: String,
    pub weight_bytes: u64,
    pub template: String,
    pub loaded_at: i64,
    pub load_seconds: f64,
    pub requests: u64,
    pub generated_tokens: u64,
    pub last_tokens_per_second: f64,
    pub active: usize,
    pub settings: BTreeMap<String, String>,
    pub slots: usize,
    pub busy: usize,
    pub kind: String,
    pub defaults: Defaults,
    pub size_multiple: i32,
    pub inpaint_unet: bool,
    pub memory_bytes: u64,
}

impl ImageView {
    pub fn to_value(&self) -> Value {
        let settings: indexmap::IndexMap<String, Value> = self
            .settings
            .iter()
            .map(|(k, v)| (k.clone(), Value::Str(v.clone())))
            .collect();
        Value::obj([
            ("id", Value::Str(self.id.clone())),
            ("source", Value::Str(self.source.clone())),
            ("description", Value::Str(self.description.clone())),
            ("backend", Value::Str(self.backend.clone())),
            ("contextLength", Value::Long(i64::from(self.context_length))),
            ("quant", Value::Str(self.quant.clone())),
            ("weightBytes", Value::Long(self.weight_bytes as i64)),
            ("template", Value::Str(self.template.clone())),
            ("loadedAt", Value::Long(self.loaded_at)),
            ("loadSeconds", Value::Double(self.load_seconds)),
            ("requests", Value::Long(self.requests as i64)),
            ("generatedTokens", Value::Long(self.generated_tokens as i64)),
            ("lastTokensPerSecond", Value::Double(self.last_tokens_per_second)),
            ("active", Value::Long(self.active as i64)),
            ("settings", Value::Object(settings)),
            ("slots", Value::Long(self.slots as i64)),
            ("busy", Value::Long(self.busy as i64)),
            ("kind", Value::Str(self.kind.clone())),
            (
                "defaults",
                Value::obj([
                    ("steps", Value::Long(i64::from(self.defaults.steps))),
                    ("guidance", Value::Double(self.defaults.guidance)),
                    ("size", Value::Long(self.defaults.size as i64)),
                    ("scheduler", Value::Str(self.defaults.scheduler.clone())),
                    ("distilled", Value::Bool(self.defaults.distilled)),
                ]),
            ),
            ("sizeMultiple", Value::Long(i64::from(self.size_multiple))),
            ("inpaintUnet", Value::Bool(self.inpaint_unet)),
            ("memoryBytes", Value::Long(self.memory_bytes as i64)),
        ])
    }
}

struct Gate {
    active: usize,
    closing: bool,
}

/// A loaded image pipeline. Requests hold a lease; unloading waits for them before dropping the pipeline.
pub struct ImageLoaded {
    id: String,
    source: String,
    settings: BTreeMap<String, String>,
    loaded_at: i64,
    load_seconds: f64,
    description: String,
    backend: String,
    quant: String,
    defaults: Defaults,
    size_multiple: i32,
    inpaint_unet: bool,
    weight_bytes: u64,
    memory_bytes: u64,
    pipeline: Mutex<Option<ImagePipeline>>,
    gate: Mutex<Gate>,
    gate_cv: Condvar,
    requests: AtomicU64,
    images: AtomicU64,
    active: AtomicUsize,
    closing: AtomicBool,
}

/// A reserved request (`ImageService.Lease`); dropping it ends the request.
pub struct ImageLease {
    model: Arc<ImageLoaded>,
}

impl Drop for ImageLease {
    fn drop(&mut self) {
        self.model.active.fetch_sub(1, Ordering::AcqRel);
        let mut g = self.model.gate.lock().unwrap_or_else(|e| e.into_inner());
        g.active = g.active.saturating_sub(1);
        if g.active == 0 {
            self.model.gate_cv.notify_all();
        }
    }
}

impl ImageLoaded {
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn closing(&self) -> bool {
        self.closing.load(Ordering::Acquire)
    }

    /// Marks the start of a request; fails when the model is being unloaded.
    pub fn lease(self: &Arc<Self>) -> Result<ImageLease, ConsoleError> {
        let mut g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        if g.closing || self.closing.load(Ordering::Acquire) {
            return Err(ConsoleError::unavailable(format!("model {} is being unloaded", self.id)));
        }
        g.active += 1;
        drop(g);
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.active.fetch_add(1, Ordering::Relaxed);
        Ok(ImageLease { model: self.clone() })
    }

    pub fn count_images(&self, n: usize) {
        self.images.fetch_add(n as u64, Ordering::Relaxed);
    }

    /// Images generated by this model so far (W4 test accessor; same as `view().generated_tokens`).
    pub fn images(&self) -> u64 {
        self.images.load(Ordering::Relaxed)
    }

    /// The pipeline, behind its mutex (one generation at a time, as Java's `synchronized generate`).
    pub(crate) fn pipeline(&self) -> &Mutex<Option<ImagePipeline>> {
        &self.pipeline
    }

    /// `close(timeoutMs)`: stops new requests, waits for running ones, drops the pipeline.
    fn close(&self, timeout_ms: u64) -> bool {
        self.closing.store(true, Ordering::Release);
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        let mut g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        g.closing = true;
        while g.active > 0 {
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (ng, _) = self
                .gate_cv
                .wait_timeout(g, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            g = ng;
        }
        drop(g);
        // Dropping the pipeline releases its devices (Java's pipeline.close()).
        let mut p = self.pipeline.lock().unwrap_or_else(|e| e.into_inner());
        *p = None;
        true
    }

    pub fn view(&self) -> ImageView {
        let active = self.active.load(Ordering::Relaxed);
        ImageView {
            id: self.id.clone(),
            source: self.source.clone(),
            description: self.description.clone(),
            backend: self.backend.clone(),
            context_length: 0,
            quant: self.quant.clone(),
            weight_bytes: self.weight_bytes,
            template: String::new(),
            loaded_at: self.loaded_at,
            load_seconds: self.load_seconds,
            requests: self.requests.load(Ordering::Relaxed),
            generated_tokens: self.images.load(Ordering::Relaxed),
            last_tokens_per_second: 0.0,
            active,
            settings: self.settings.clone(),
            slots: 1,
            busy: usize::from(active > 0),
            kind: "image".into(),
            defaults: self.defaults.clone(),
            size_multiple: self.size_multiple,
            inpaint_unet: self.inpaint_unet,
            memory_bytes: self.memory_bytes,
        }
    }
}

pub struct ImageService {
    loaded: Mutex<Vec<Arc<ImageLoaded>>>,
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
            store: Mutex::new(ImageStore::new(128, 512 * 1024 * 1024)),
        }
    }

    pub fn store(&self) -> &Mutex<ImageStore> {
        &self.store
    }

    pub fn loaded(&self) -> Vec<Arc<ImageLoaded>> {
        self.loaded.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn has(&self, id: &str) -> bool {
        self.loaded
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .any(|m| m.id == id)
    }

    pub fn register(
        &self,
        id: &str,
        source: &str,
        pipeline: ImagePipeline,
        settings: BTreeMap<String, String>,
        load_seconds: f64,
    ) {
        let description = pipeline.description();
        let model = Arc::new(ImageLoaded {
            id: id.to_string(),
            source: source.to_string(),
            settings,
            loaded_at: now_ms(),
            load_seconds,
            backend: if description.contains("Metal") { "metal".into() } else { "cpu".into() },
            quant: if description.contains("float16") { "f16".into() } else { "f32".into() },
            defaults: pipeline.defaults.clone(),
            size_multiple: pipeline.size_multiple() as i32,
            inpaint_unet: pipeline.has_inpaint_unet(),
            weight_bytes: pipeline.weight_bytes(),
            memory_bytes: pipeline.memory_bytes(),
            description,
            pipeline: Mutex::new(Some(pipeline)),
            gate: Mutex::new(Gate { active: 0, closing: false }),
            gate_cv: Condvar::new(),
            requests: AtomicU64::new(0),
            images: AtomicU64::new(0),
            active: AtomicUsize::new(0),
            closing: AtomicBool::new(false),
        });
        let mut list = self.loaded.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = list.iter().position(|m| m.id == id) {
            list[pos] = model;
        } else {
            list.push(model);
        }
    }

    /// The model a request names: by id; when the id is unknown or missing and exactly one image model is loaded,
    /// that one.
    pub fn resolve(&self, id: Option<&str>) -> Result<Arc<ImageLoaded>, ConsoleError> {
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
            return Err(ConsoleError::not_found(
                "no image model is loaded: load one in the web console (Models tab), e.g. stabilityai/sd-turbo",
            ));
        }
        let ids: Vec<&str> = list.iter().map(|m| m.id.as_str()).collect();
        Err(ConsoleError::not_found(format!(
            "image model '{}' is not loaded; loaded: {}",
            id.unwrap_or("null"),
            ids.join(", ")
        )))
    }

    pub fn unload(&self, id: &str) -> Result<(), ConsoleError> {
        let m = {
            let list = self.loaded.lock().unwrap_or_else(|e| e.into_inner());
            list.iter().find(|m| m.id == id).cloned()
        };
        let Some(m) = m else {
            return Err(ConsoleError::not_found(format!("model '{id}' is not loaded")));
        };
        if !m.close(120_000) {
            return Err(ConsoleError::conflict(format!(
                "model {id} is still busy after 120 s; try again"
            )));
        }
        let mut list = self.loaded.lock().unwrap_or_else(|e| e.into_inner());
        list.retain(|x| x.id != id);
        drop(list);
        log_buffer::err(format!("Unloaded {id}"));
        Ok(())
    }

    /// Closes every loaded pipeline (`ImageService.destroy`, 5 s each).
    pub fn destroy(&self) {
        for m in self.loaded() {
            let _ = m.close(5_000);
        }
    }
}

impl Drop for ImageService {
    fn drop(&mut self) {
        self.destroy();
    }
}
