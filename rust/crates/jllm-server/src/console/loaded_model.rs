//! Port of `web/models/LoadedModel.java`: a model in memory — its shared weights, the slot pool, the lease that
//! keeps unloading waiting for running requests, statistics and the `View` of the Models page.
#![forbid(unsafe_code)]

use super::error::ConsoleError;
use super::kv_store::KvStore;
use super::log_buffer;
use jllm_base::Value;
use jllm_engine::engine::admission::Config as AdmissionConfig;
use jllm_engine::engine::priority::Priority;
use jllm_engine::engine::slot_pool::Restorer;
use jllm_engine::engine::{Engine, Lease as SlotLease, SlotPool, Stats};
use jllm_engine::loader::Loaded;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// `LoadedModel.View` (JSON field order: id, source, description, backend, contextLength, quant, weightBytes,
/// template, loadedAt, loadSeconds, requests, generatedTokens, lastTokensPerSecond, active, settings, slots, busy,
/// vision, projector, kind).
#[derive(Clone, Debug, PartialEq)]
pub struct LoadedModelView {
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
    pub vision: bool,
    pub projector: Option<String>,
    pub kind: String,
}

struct Gate {
    active: usize,
    closing: bool,
}

fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

/// A reserved request on a model (`LoadedModel.Lease`): dropping it marks the request finished.
pub struct Lease {
    model: Arc<LoadedModel>,
}

impl Lease {
    pub fn model(&self) -> &Arc<LoadedModel> {
        &self.model
    }

    pub fn engine(&self) -> &Arc<Engine> {
        self.model.engine()
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut g = self.model.gate.lock().unwrap_or_else(|e| e.into_inner());
        g.active -= 1;
        if g.active == 0 {
            self.model.gate_cv.notify_all();
        }
    }
}

pub struct LoadedModel {
    id: String,
    source: String,
    store: Option<Arc<KvStore>>,
    loaded: Option<Loaded>,
    pool: OnceLock<SlotPool>,
    settings: BTreeMap<String, String>,
    loaded_at: i64,
    load_seconds: f64,
    gate: Mutex<Gate>,
    gate_cv: Condvar,
    requests: AtomicU64,
    generated: AtomicU64,
    active: AtomicUsize,
    last_tps_bits: AtomicU64,
    closing: AtomicBool,
}

fn mixed_config(settings: &BTreeMap<String, String>) -> Option<AdmissionConfig> {
    let mixed = settings
        .get("engine.scheduler")
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("mixed"));
    if !mixed {
        return None;
    }
    let int = |k: &str, def: i32| settings.get(k).and_then(|v| v.trim().parse::<i32>().ok()).unwrap_or(def);
    let long = |k: &str, def: i64| settings.get(k).and_then(|v| v.trim().parse::<i64>().ok()).unwrap_or(def);
    let preempt = settings.get("engine.preempt").is_none_or(|v| v.trim().eq_ignore_ascii_case("true"));
    Some(AdmissionConfig {
        max_running: int("engine.max-running", 0).max(0) as usize,
        preempt,
        session_max: int("engine.session-max-running", 0).max(0) as usize,
        age_promote: long("engine.age-promote-ms", 10_000).max(0).saturating_mul(1_000_000),
    })
}

impl LoadedModel {
    /// Java's `new LoadedModel(...)`: the loaded weights/engine from `ModelLoader`, extra slot engines, the load-time
    /// settings snapshot and the optional KV store.
    pub fn new(
        id: String,
        source: String,
        loaded: Loaded,
        extra: Vec<Engine>,
        settings: BTreeMap<String, String>,
        load_seconds: f64,
        store: Option<Arc<KvStore>>,
    ) -> Arc<LoadedModel> {
        let mut engines = vec![loaded.engine_arc().clone()];
        engines.extend(extra.into_iter().map(Arc::new));
        Self::from_parts(id, source, Some(loaded), engines, settings, load_seconds, store)
    }

    /// A model over engines already constructed (tests, fake backends, `registerForTest`).
    pub fn from_engines(
        id: String,
        source: String,
        first: Arc<Engine>,
        extra: Vec<Arc<Engine>>,
        settings: BTreeMap<String, String>,
        load_seconds: f64,
        store: Option<Arc<KvStore>>,
    ) -> Arc<LoadedModel> {
        let mut engines = vec![first];
        engines.extend(extra);
        Self::from_parts(id, source, None, engines, settings, load_seconds, store)
    }

    fn from_parts(
        id: String,
        source: String,
        loaded: Option<Loaded>,
        engines: Vec<Arc<Engine>>,
        settings: BTreeMap<String, String>,
        load_seconds: f64,
        store: Option<Arc<KvStore>>,
    ) -> Arc<LoadedModel> {
        let model = Arc::new(LoadedModel {
            id: id.clone(),
            source,
            store: store.clone(),
            loaded,
            pool: OnceLock::new(),
            settings,
            loaded_at: now_ms(),
            load_seconds,
            gate: Mutex::new(Gate { active: 0, closing: false }),
            gate_cv: Condvar::new(),
            requests: AtomicU64::new(0),
            generated: AtomicU64::new(0),
            active: AtomicUsize::new(0),
            last_tps_bits: AtomicU64::new(0),
            closing: AtomicBool::new(false),
        });
        let mixed = mixed_config(model.settings());
        let restorer = store.map(|st| {
            let weak: Weak<LoadedModel> = Arc::downgrade(&model);
            let r: Restorer = Box::new(move |engine: &Engine, index: usize, prompt: &[i32]| {
                if let Some(m) = weak.upgrade() {
                    st.restore(&m, engine, index, prompt);
                }
            });
            r
        });
        let pool = SlotPool::new(engines, mixed, restorer, &id).expect("a slot pool needs at least one engine");
        let _ = model.pool.set(pool);
        model
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn settings(&self) -> &BTreeMap<String, String> {
        &self.settings
    }

    pub fn store(&self) -> Option<&Arc<KvStore>> {
        self.store.as_ref()
    }

    pub fn pool(&self) -> &SlotPool {
        self.pool.get().expect("pool initialised")
    }

    /// The first slot's engine: tokenizer, template and context are the same for all slots.
    pub fn engine(&self) -> &Arc<Engine> {
        self.pool().first()
    }

    pub fn engine_at(&self, i: usize) -> &Arc<Engine> {
        self.pool().engine(i)
    }

    pub fn slot_count(&self) -> usize {
        self.pool().size()
    }

    pub fn busy_slots(&self) -> usize {
        self.pool().busy()
    }

    /// The queue of the mixed scheduler, or `None`.
    pub fn admission(&self) -> Option<&jllm_engine::engine::Admission<usize>> {
        self.pool().admission()
    }

    pub fn closing(&self) -> bool {
        self.closing.load(Ordering::Acquire)
    }

    /// Enables the paged housekeeping (`SlotPool.enablePagedHousekeeping`).
    pub fn enable_paged_housekeeping(&self, idle_seconds: u64) {
        self.pool().enable_paged_housekeeping(idle_seconds);
    }

    /// `SlotPool.releaseIdle`: releases the blocks of idle slots (`LoadedModel.releaseIdle`).
    pub fn release_idle(&self, min_idle_ms: u64) -> bool {
        self.pool().release_idle(min_idle_ms)
    }

    /// Marks the start of a request; fails with `Unavailable` when the model is being unloaded.
    pub fn lease(self: &Arc<Self>) -> Result<Lease, ConsoleError> {
        let mut g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        if g.closing {
            return Err(ConsoleError::unavailable(format!("model {} is being unloaded", self.id)));
        }
        g.active += 1;
        drop(g);
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.active.fetch_add(1, Ordering::Relaxed);
        Ok(Lease { model: self.clone() })
    }

    /// `pick(prompt)` without a session or disconnect check.
    pub fn pick(&self, prompt: &[i32]) -> Result<SlotLease, jllm_engine::engine::EngineError> {
        self.pick_with(prompt, None, &|| false)
    }

    /// `SlotPool.pick` for a request of `session`; a request queued when unloading starts leaves the queue.
    pub fn pick_with(
        &self,
        prompt: &[i32],
        session: Option<&str>,
        gone: &dyn Fn() -> bool,
    ) -> Result<SlotLease, jllm_engine::engine::EngineError> {
        self.pool().pick(prompt, session, Priority::current(), &|| self.closing() || gone(), 0)
    }

    /// Records a finished request on the first slot (no KV store hook).
    pub fn record(&self, stats: &Stats) {
        self.generated.fetch_add(stats.generated_tokens as u64, Ordering::Relaxed);
        if stats.generated_tokens > 1 {
            self.last_tps_bits.store(stats.tok_per_sec().to_bits(), Ordering::Relaxed);
        }
    }

    /// Records a finished request on `slot`; an expensive prefill gets its cache saved to disk.
    pub fn record_slot(self: &Arc<Self>, slot: &SlotLease, stats: &Stats) {
        self.record(stats);
        if let Some(store) = &self.store {
            store.after_request(self, slot.engine(), slot.index(), stats);
        }
    }

    /// Stops new requests, waits for the running ones and frees the model (Java `close(60_000)`).
    pub fn close(self: &Arc<Self>, timeout_ms: u64) -> bool {
        self.closing.store(true, Ordering::Release);
        self.pool().stop();
        {
            let mut g = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            g.closing = true;
            let deadline = Instant::now() + Duration::from_millis(timeout_ms);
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
        }
        if let Some(store) = &self.store {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| store.save_all(self)));
            if r.is_err() {
                log_buffer::err(format!("kv-cache: saving on unload failed for {}", self.id));
            }
        }
        let size = self.pool().size();
        for i in 1..size {
            self.pool().engine(i).close();
        }
        match &self.loaded {
            Some(loaded) => loaded.close(),
            None => self.pool().first().close(),
        }
        true
    }

    pub fn last_tokens_per_second(&self) -> f64 {
        f64::from_bits(self.last_tps_bits.load(Ordering::Relaxed))
    }

    pub fn view(&self) -> LoadedModelView {
        let e = self.engine();
        let (description, quant, weight_bytes) = match &self.loaded {
            Some(l) => (
                l.weights.arch.to_string(),
                l.weights.quant.to_string(),
                l.weights.byte_size(),
            ),
            None => (String::new(), String::new(), 0),
        };
        let tps = self.last_tokens_per_second();
        let rounded = (tps * 10.0 + 0.5).floor() / 10.0;
        let vision = e.vision().is_some();
        LoadedModelView {
            id: self.id.clone(),
            source: self.source.clone(),
            description,
            backend: e.model().name().to_string(),
            context_length: e.model().context_length() as i32,
            quant,
            weight_bytes,
            template: e.template().name().to_string(),
            loaded_at: self.loaded_at,
            load_seconds: self.load_seconds,
            requests: self.requests.load(Ordering::Relaxed),
            generated_tokens: self.generated.load(Ordering::Relaxed),
            last_tokens_per_second: rounded,
            active: self.active.load(Ordering::Relaxed),
            settings: self.settings.clone(),
            slots: self.pool().size(),
            busy: self.pool().busy(),
            vision,
            projector: None,
            kind: "text".into(),
        }
    }

    /// `/api/models/loaded` as a JSON value.
    pub fn view_value(&self) -> Value {
        let v = self.view();
        let settings: indexmap::IndexMap<String, Value> = v
            .settings
            .iter()
            .map(|(k, val)| (k.clone(), Value::Str(val.clone())))
            .collect();
        Value::obj([
            ("id", Value::Str(v.id)),
            ("source", Value::Str(v.source)),
            ("description", Value::Str(v.description)),
            ("backend", Value::Str(v.backend)),
            ("contextLength", Value::Long(v.context_length as i64)),
            ("quant", Value::Str(v.quant)),
            ("weightBytes", Value::Long(v.weight_bytes as i64)),
            ("template", Value::Str(v.template)),
            ("loadedAt", Value::Long(v.loaded_at)),
            ("loadSeconds", Value::Double(v.load_seconds)),
            ("requests", Value::Long(v.requests as i64)),
            ("generatedTokens", Value::Long(v.generated_tokens as i64)),
            ("lastTokensPerSecond", Value::Double(v.last_tokens_per_second)),
            ("active", Value::Long(v.active as i64)),
            ("settings", Value::Object(settings)),
            ("slots", Value::Long(v.slots as i64)),
            ("busy", Value::Long(v.busy as i64)),
            ("vision", Value::Bool(v.vision)),
            ("projector", v.projector.map(Value::Str).unwrap_or(Value::Null)),
            ("kind", Value::Str(v.kind)),
        ])
    }
}
