//! Port of `web/models/ModelManager.java`: downloads models from the Hugging Face Hub, loads them with per-model
//! settings and unloads them; lists models on disk and on the Hub; runs the two download threads and the one load
//! thread. Image, video and audio models belong to the media controllers (W6) and are refused with an explicit
//! `Unsupported` naming that package.
#![forbid(unsafe_code)]

use super::audio_service::AudioService;
use super::error::ConsoleError;
use super::hf_link::HfLink;
use super::image_service::ImageService;
use super::job::{Job, JobKind, JobState, JobView, WorkerPool};
use super::kv_store::KvStore;
use super::loaded_model::LoadedModel;
use super::log_buffer;
use super::settings_service::{Scope, SettingsService};
use super::video_service::VideoService;
use super::web_properties::WebProperties;
use jllm_media::diffusion::diffusers_repo;
use jllm_media::diffusion::image_models;
use jllm_media::diffusion::video_models;
use indexmap::IndexMap;
use jllm_base::json;
use jllm_base::Value;
use jllm_engine::loader::ModelLoader;
use jllm_formats::QType;
use jllm_model::hub::{self, HuggingFaceHub, RepoFile};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// `ModelManager.LoadRequest`.
#[derive(Clone, Debug, Default)]
pub struct LoadRequest {
    pub source: Option<String>,
    pub id: Option<String>,
    pub revision: Option<String>,
    pub gguf_file: Option<String>,
    pub gguf_quant: Option<String>,
    pub settings: Option<IndexMap<String, String>>,
    pub slots: Option<i32>,
}

/// `ModelManager.DownloadRequest`.
#[derive(Clone, Debug, Default)]
pub struct DownloadRequest {
    pub source: Option<String>,
    pub revision: Option<String>,
    pub gguf_file: Option<String>,
    pub gguf_quant: Option<String>,
    pub settings: Option<IndexMap<String, String>>,
}

/// `ModelManager.LocalModel` (JSON field order: name, format, source, revision, ggufFile, path, bytes, caches,
/// loadedAs, modelDir, mmprojs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalModel {
    pub name: String,
    pub format: String,
    pub source: String,
    pub revision: Option<String>,
    pub gguf_file: Option<String>,
    pub path: String,
    pub bytes: u64,
    pub caches: Vec<String>,
    pub loaded_as: Vec<String>,
    pub model_dir: String,
    pub mmprojs: Vec<String>,
}

/// A file on the Hub as the inspect endpoint lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepoFileView {
    pub name: String,
    pub size: i64,
    pub sha256: Option<String>,
}

/// `ModelManager.RepoInfo` (JSON field order: repo, revision, file, quant, defaultId, gguf, files, ggufFiles,
/// diffusers, imageFiles, video).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepoInfo {
    pub repo: String,
    pub revision: String,
    pub file: Option<String>,
    pub quant: Option<String>,
    pub default_id: String,
    pub gguf: bool,
    pub files: Vec<RepoFileView>,
    pub gguf_files: Vec<RepoFileView>,
    pub diffusers: bool,
    pub image_files: Vec<RepoFileView>,
    pub video: bool,
}

/// Where a request points, after the link and the explicit fields are combined.
#[derive(Clone, Debug)]
struct Target {
    model: String,
    revision: Option<String>,
    file: Option<String>,
    quant: Option<String>,
    local: bool,
    id: String,
}

struct State {
    loaded: Vec<Arc<LoadedModel>>,
    jobs: Vec<Arc<Job>>,
}

const MARKER: &str = ".jllm-web.json";

enum WorkError {
    Cancelled,
    Failed(String),
}

fn work_fail(job: &Job, e: ConsoleError) -> WorkError {
    if job.cancel_requested() {
        WorkError::Cancelled
    } else {
        WorkError::Failed(e.message().to_string())
    }
}

fn check_cancelled(job: &Job) -> Result<(), WorkError> {
    if job.cancel_requested() { Err(WorkError::Cancelled) } else { Ok(()) }
}

pub struct ModelManager {
    settings: Arc<SettingsService>,
    props: WebProperties,
    kv_store: Arc<KvStore>,
    images: Arc<ImageService>,
    videos: Arc<VideoService>,
    audio: Arc<AudioService>,
    state: Arc<Mutex<State>>,
    downloads: WorkerPool,
    loads: WorkerPool,
    job_counter: AtomicU64,
}

fn blank(s: Option<&str>) -> bool {
    match s {
        None => true,
        Some(s) => s.chars().all(char::is_whitespace),
    }
}

fn java_trim(s: &str) -> &str {
    s.trim_matches(|c: char| c <= ' ')
}

fn is_blank(s: &str) -> bool {
    s.chars().all(char::is_whitespace)
}

fn repo_dir(s: &jllm_base::Settings, repo: &str) -> Result<PathBuf, ConsoleError> {
    Ok(PathBuf::from(s.get("model.dir")?).join(repo.replace('/', "_")))
}

fn looks_like_adapter(files: &[RepoFile]) -> bool {
    let has_config = files.iter().any(|f| f.name == "config.json");
    let has_index = files.iter().any(|f| f.name == "model_index.json");
    let has_weights = files.iter().any(|f| {
        f.name.starts_with("diffusion_pytorch_model") && f.name.ends_with(".safetensors")
    });
    has_config && !has_index && has_weights
}

fn is_diffusers_dir(dir: &Path) -> bool {
    dir.join("model_index.json").is_file()
}

fn is_adapter_dir(dir: &Path) -> bool {
    let cfg = dir.join("config.json");
    if !cfg.is_file() {
        return false;
    }
    fs::read_to_string(cfg)
        .ok()
        .and_then(|text| json::parse_object(&text).ok())
        .and_then(|m| m.get("_class_name").and_then(Value::as_str).map(str::to_string))
        .is_some_and(|c| c == "MotionAdapter")
}

fn normalize_abs(p: &str) -> PathBuf {
    let abs = std::path::absolute(Path::new(p)).unwrap_or_else(|_| PathBuf::from(p));
    let mut out = PathBuf::new();
    for c in abs.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn path_list(roots: &[PathBuf]) -> String {
    let items: Vec<String> = roots.iter().map(|p| p.display().to_string()).collect();
    format!("[{}]", items.join(", "))
}

impl ModelManager {
    pub fn new(
        settings: Arc<SettingsService>,
        props: WebProperties,
        kv_store: Arc<KvStore>,
    ) -> Arc<ModelManager> {
        let audio = Arc::new(AudioService::new(settings.clone()));
        Arc::new(ModelManager {
            settings,
            props,
            kv_store,
            images: Arc::new(ImageService::new()),
            videos: Arc::new(VideoService::new()),
            audio,
            state: Arc::new(Mutex::new(State { loaded: Vec::new(), jobs: Vec::new() })),
            downloads: WorkerPool::new(2, "jllm-download-"),
            loads: WorkerPool::new(1, "jllm-load"),
            job_counter: AtomicU64::new(0),
        })
    }

    pub fn settings(&self) -> &Arc<SettingsService> {
        &self.settings
    }

    pub fn props(&self) -> &WebProperties {
        &self.props
    }

    pub fn kv_store(&self) -> &Arc<KvStore> {
        &self.kv_store
    }

    pub fn images(&self) -> &Arc<ImageService> {
        &self.images
    }

    pub fn videos(&self) -> &Arc<VideoService> {
        &self.videos
    }

    pub fn audio(&self) -> &Arc<AudioService> {
        &self.audio
    }

    /// `autoload`: loads the `jllm.web.autoload` models at startup; each call starts a load job.
    pub fn autoload(&self) -> Result<(), ConsoleError> {
        let specs: Vec<String> = self.props.autoload.iter().filter(|s| !is_blank(s)).map(|s| javafmt_trim(s).to_string()).collect();
        for spec in specs {
            self.load(LoadRequest { source: Some(spec), ..Default::default() })?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------ loaded models

    pub fn loaded(&self) -> Vec<Arc<LoadedModel>> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).loaded.clone()
    }

    /// The model a request names: by id; when the id is unknown or missing and exactly one model is loaded, that one.
    pub fn resolve(&self, id: Option<&str>) -> Result<Arc<LoadedModel>, ConsoleError> {
        let loaded = self.loaded();
        if let Some(id) = id
            && let Some(m) = loaded.iter().find(|m| m.id() == id)
        {
            return Ok(m.clone());
        }
        if loaded.len() == 1 {
            return Ok(loaded[0].clone());
        }
        if loaded.is_empty() {
            return Err(ConsoleError::not_found(
                "no model is loaded: load one in the web console (Models tab) or with POST /api/models/load",
            ));
        }
        let names: Vec<&str> = loaded.iter().map(|m| m.id()).collect();
        Err(ConsoleError::not_found(format!(
            "model '{}' is not loaded; loaded: {}",
            id.unwrap_or("null"),
            names.join(", ")
        )))
    }

    pub fn register_for_test(self: &Arc<Self>, id: &str, engine: Arc<jllm_engine::engine::Engine>) {
        let m = LoadedModel::from_engines(
            id.to_string(),
            "test".into(),
            engine,
            Vec::new(),
            BTreeMap::new(),
            0.0,
            None,
        );
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = st.loaded.iter().position(|x| x.id() == id) {
            st.loaded[i] = m;
        } else {
            st.loaded.push(m);
        }
    }

    pub fn remove_for_test(&self, id: &str) -> Option<Arc<LoadedModel>> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let i = st.loaded.iter().position(|x| x.id() == id)?;
        Some(st.loaded.remove(i))
    }

    /// Unloads a model: running requests on it are cancelled first. Image, video and audio models live in their
    /// own services; the rest are the text models of `ModelManager`.
    pub fn unload(&self, id: &str) -> Result<(), ConsoleError> {
        if self.images.has(id) {
            return self.images.unload(id);
        }
        if self.videos.has(id) {
            return self.videos.unload(id);
        }
        if self.audio.has(id) {
            self.audio.unload(id).map_err(|e| match jllm_media::audio::audio_models::AudioModelError::of(&e) {
                Some(jllm_media::audio::audio_models::AudioModelError::NoSuchModel(m)) => ConsoleError::not_found(m),
                _ => ConsoleError::from(e),
            })?;
            log_buffer::err(format!("Unloaded {id}"));
            return Ok(());
        }
        let m = {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.loaded.iter().find(|m| m.id() == id).cloned()
        };
        let Some(m) = m else {
            return Err(ConsoleError::not_found(format!("model '{id}' is not loaded")));
        };
        if !m.close(60_000) {
            return Err(ConsoleError::conflict(format!(
                "model {id} is still busy after 60 s; try again"
            )));
        }
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            st.loaded.retain(|x| x.id() != id);
        }
        log_buffer::err(format!("Unloaded {id}"));
        Ok(())
    }

    // ------------------------------------------------------------------ jobs

    pub fn jobs(&self) -> Vec<JobView> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.jobs.iter().rev().map(|j| j.view()).collect()
    }

    pub fn cancel(&self, job_id: &str) -> Result<(), ConsoleError> {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let Some(j) = st.jobs.iter().find(|j| j.id == job_id).cloned() else {
            return Err(ConsoleError::not_found(format!("no job {job_id}")));
        };
        if !j.finished() {
            j.request_cancel();
            if j.state() == JobState::Queued {
                j.finish(JobState::Cancelled, None);
            } else {
                j.set_phase("cancelling");
            }
        }
        Ok(())
    }

    pub fn clear_finished_jobs(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.jobs.retain(|j| !j.finished());
    }

    fn new_job(&self, kind: JobKind, model: String, source: String) -> Arc<Job> {
        let job = Arc::new(Job::new(
            format!("job-{}", self.job_counter.fetch_add(1, Ordering::AcqRel) + 1),
            kind,
            model,
            source,
        ));
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.jobs.push(job.clone());
        while st.jobs.len() > 100 {
            let pos = st.jobs.iter().position(|j| j.finished());
            match pos {
                Some(i) => {
                    st.jobs.remove(i);
                }
                None => break,
            }
        }
        job
    }

    fn submit_job<F>(&self, pool: &WorkerPool, job: &Arc<Job>, work: F)
    where
        F: FnOnce() -> Result<(), WorkError> + Send + 'static,
    {
        let j = job.clone();
        pool.submit(move || {
            if j.finished() {
                return;
            }
            j.start_running();
            match work() {
                Ok(()) => {
                    if j.cancel_requested() {
                        j.finish(JobState::Cancelled, None);
                    } else {
                        j.finish(JobState::Done, None);
                    }
                }
                Err(WorkError::Cancelled) => j.finish(JobState::Cancelled, None),
                Err(WorkError::Failed(msg)) => {
                    if j.cancel_requested() {
                        j.finish(JobState::Cancelled, None);
                    } else {
                        j.finish(JobState::Failed, Some(msg.clone()));
                        log_buffer::err(format!(
                            "{} of {} failed: {msg}",
                            match j.kind {
                                JobKind::Download => "download",
                                JobKind::Load => "load",
                            },
                            j.model
                        ));
                    }
                }
            }
        });
    }

    // ------------------------------------------------------------------ download and load

    /// Starts downloading a model without loading it.
    pub fn download(&self, r: DownloadRequest) -> Result<JobView, ConsoleError> {
        let t = self.target(r.source.as_deref(), r.revision.as_deref(), r.gguf_file.as_deref(), r.gguf_quant.as_deref(), None)?;
        if t.local {
            return Err(ConsoleError::bad_request("a local file needs no download: load it"));
        }
        let mut extra = settings_for(&t, r.settings.as_ref())?;
        self.locate(&t, &mut extra)?;
        let s = self.settings.with(&extra)?;
        if self.is_video_model(&t, &s)? {
            let job = self.new_job(JobKind::Download, t.id.clone(), r.source.clone().unwrap_or_default());
            let j = job.clone();
            let tt = t.clone();
            let ss = s.clone();
            self.submit_job(&self.downloads, &job, move || {
                j.set_phase("downloading");
                download_video_model(&j, &ss, &tt)
            });
            return Ok(job.view());
        }
        if self.is_image_model(&t, &s)? {
            let job = self.new_job(JobKind::Download, t.id.clone(), r.source.clone().unwrap_or_default());
            let j = job.clone();
            let tt = t.clone();
            let ss = s.clone();
            self.submit_job(&self.downloads, &job, move || {
                j.set_phase("downloading");
                download_image_model(&j, &ss, &tt)
            });
            return Ok(job.view());
        }
        let job = self.new_job(JobKind::Download, t.id.clone(), r.source.clone().unwrap_or_default());
        let j = job.clone();
        let tt = t.clone();
        let ss = s.clone();
        self.submit_job(&self.downloads, &job, move || {
            let hub = ModelLoader::hub(&ss).map_err(|e| work_fail(&j, e.into()))?;
            plan_progress(&j, &ss, &hub, &tt);
            check_cancelled(&j)?;
            j.set_phase("downloading");
            ModelLoader::download(&ss, &hub, &tt.model).map_err(|e| work_fail(&j, e.into()))?;
            write_marker(&ss, &tt);
            Ok(())
        });
        Ok(job.view())
    }

    /// Starts loading a model (downloading what is missing first).
    pub fn load(&self, r: LoadRequest) -> Result<JobView, ConsoleError> {
        let t = self.target(r.source.as_deref(), r.revision.as_deref(), r.gguf_file.as_deref(), r.gguf_quant.as_deref(), r.id.as_deref())?;
        let mut extra = settings_for(&t, r.settings.as_ref())?;
        self.locate(&t, &mut extra)?;
        let s = self.settings.with(&extra)?;
        if self.is_video_model(&t, &s)? {
            return self.load_video_model(t, &s);
        }
        if self.is_image_model(&t, &s)? {
            return self.load_image_model(t, &s);
        }
        let slots = r.slots.unwrap_or(1);
        if !(1..=16).contains(&slots) {
            return Err(ConsoleError::bad_request("slots must be 1 to 16"));
        }
        {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.loaded.iter().any(|m| m.id() == t.id) || self.images.has(&t.id) || self.videos.has(&t.id) {
                return Err(ConsoleError::conflict(format!(
                    "a model named '{}' is already loaded: unload it first or choose another id",
                    t.id
                )));
            }
            if let Some(j) = st.jobs.iter().find(|j| j.kind == JobKind::Load && !j.finished() && j.model == t.id) {
                return Err(ConsoleError::conflict(format!(
                    "'{}' is already being loaded (job {})",
                    t.id, j.id
                )));
            }
        }
        let job = self.new_job(JobKind::Load, t.id.clone(), r.source.clone().unwrap_or_default());
        let j = job.clone();
        let tt = t.clone();
        let ss = s.clone();
        let state = self.state.clone();
        let kv_store = self.kv_store.clone();
        let audio = self.audio.clone();
        let idle_release = self.props.kv_idle_release_seconds.max(0) as u64;
        self.submit_job(&self.loads, &job, move || {
            let hub = ModelLoader::hub(&ss).map_err(|e| work_fail(&j, e.into()))?;
            let t0 = Instant::now();
            if !tt.local && !ss.get_bool("model.low-disk").map_err(|e| work_fail(&j, e.into()))? && !cache_ready(&ss, &tt) {
                plan_progress(&j, &ss, &hub, &tt);
                check_cancelled(&j)?;
                j.set_phase("downloading");
                ModelLoader::download(&ss, &hub, &tt.model).map_err(|e| work_fail(&j, e.into()))?;
                write_marker(&ss, &tt);
            }
            check_cancelled(&j)?;
            j.set_phase("loading");
            if !tt.local {
                let dir = repo_dir(&ss, &tt.model).map_err(|e| work_fail(&j, e))?;
                if audio.is_audio(&dir) {
                    log_buffer::err(format!("Loading {} ({}) as an audio model", tt.id, tt.model));
                    let a = audio
                        .load(&ss, &hub, &tt.id, &tt.model, &dir)
                        .map_err(|e| work_fail(&j, e.into()))?;
                    write_marker(&ss, &tt);
                    log_buffer::err(format!("Loaded {}: {}, {}", tt.id, a.kind.label(), a.backend));
                    return Ok(());
                }
            }
            log_buffer::err(format!("Loading {} ({})", tt.id, tt.model));
            jllm_media::vision::vision_context::install_loader();
            let loaded = ModelLoader::load_slots(&ss, &hub, &tt.model, slots).map_err(|e| work_fail(&j, e.into()))?;
            if j.cancel_requested() {
                loaded.close();
                return Err(WorkError::Cancelled);
            }
            if !tt.local {
                write_marker(&ss, &tt);
            }
            let mut extra_slots = Vec::new();
            for i in 1..slots {
                j.set_phase(&format!("creating slot {} of {slots}", i + 1));
                match ModelLoader::extra_engine(&ss, &loaded) {
                    Ok(e) => extra_slots.push(e),
                    Err(e) => {
                        for x in &extra_slots {
                            x.close();
                        }
                        loaded.close();
                        return Err(work_fail(&j, e.into()));
                    }
                }
            }
            let mut snapshot = BTreeMap::new();
            for k in ss.keys() {
                if SettingsService::scope_of(k) == Scope::Load {
                    let v = ss.get(k).unwrap_or_default();
                    if !v.is_empty() {
                        snapshot.insert(k.to_string(), v.to_string());
                    }
                }
            }
            snapshot.insert("slots".into(), slots.to_string());
            let backend_name = loaded.engine().model().name().to_string();
            let ctx = loaded.engine().model().context_length();
            let m = LoadedModel::new(
                tt.id.clone(),
                tt.model.clone(),
                loaded,
                extra_slots,
                snapshot,
                t0.elapsed().as_secs_f64(),
                Some(kv_store.clone()),
            );
            kv_store.attach_spill(&m);
            m.enable_paged_housekeeping(idle_release);
            {
                let mut st = state.lock().unwrap_or_else(|e| e.into_inner());
                st.loaded.push(m);
            }
            log_buffer::err(format!(
                "Loaded {}: {backend_name}, ctx={ctx}{}",
                tt.id,
                if slots > 1 { format!(", {slots} slots") } else { String::new() }
            ));
            Ok(())
        });
        Ok(job.view())
    }

    // ------------------------------------------------------------------ image and video models

    fn load_video_model(&self, t: Target, s: &jllm_base::Settings) -> Result<JobView, ConsoleError> {
        {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.loaded.iter().any(|m| m.id() == t.id) || self.images.has(&t.id) || self.videos.has(&t.id) {
                return Err(ConsoleError::conflict(format!(
                    "a model named '{}' is already loaded: unload it first or choose another id",
                    t.id
                )));
            }
            if let Some(j) = st.jobs.iter().find(|j| j.kind == JobKind::Load && !j.finished() && j.model == t.id) {
                return Err(ConsoleError::conflict(format!(
                    "'{}' is already being loaded (job {})",
                    t.id, j.id
                )));
            }
        }
        if !s.get_bool("video.enabled").map_err(ConsoleError::from)? {
            return Err(ConsoleError::conflict(
                "video generation is switched off (video.enabled=false)",
            ));
        }
        let job = self.new_job(JobKind::Load, t.id.clone(), t.model.clone());
        let j = job.clone();
        let tt = t.clone();
        let ss = s.clone();
        let videos = self.videos.clone();
        self.submit_job(&self.loads, &job, move || {
            let t0 = Instant::now();
            j.set_phase("downloading");
            download_video_model(&j, &ss, &tt)?;
            check_cancelled(&j)?;
            j.set_phase("loading");
            let base = ss.get("video.base-model").unwrap_or("").to_string();
            log_buffer::err(format!(
                "Loading video model {} ({} on {})",
                tt.id, tt.model, base
            ));
            let hub = ModelLoader::hub(&ss).map_err(|e| work_fail(&j, e.into()))?;
            let p = video_models::load(&ss, &hub, &tt.model).map_err(|e| work_fail(&j, e.into()))?;
            if j.cancel_requested() {
                drop(p);
                return Err(WorkError::Cancelled);
            }
            let desc = p.description();
            let snapshot = snapshot_prefix(&ss, "video.");
            videos.register(
                &tt.id,
                &tt.model,
                &base,
                p,
                snapshot,
                t0.elapsed().as_secs_f64(),
            );
            log_buffer::err(format!("Loaded video model {}: {desc}", tt.id));
            Ok(())
        });
        Ok(job.view())
    }

    fn load_image_model(&self, t: Target, s: &jllm_base::Settings) -> Result<JobView, ConsoleError> {
        {
            let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if st.loaded.iter().any(|m| m.id() == t.id) || self.images.has(&t.id) {
                return Err(ConsoleError::conflict(format!(
                    "a model named '{}' is already loaded: unload it first or choose another id",
                    t.id
                )));
            }
            if let Some(j) = st.jobs.iter().find(|j| j.kind == JobKind::Load && !j.finished() && j.model == t.id) {
                return Err(ConsoleError::conflict(format!(
                    "'{}' is already being loaded (job {})",
                    t.id, j.id
                )));
            }
        }
        let job = self.new_job(JobKind::Load, t.id.clone(), t.model.clone());
        let j = job.clone();
        let tt = t.clone();
        let ss = s.clone();
        let images = self.images.clone();
        self.submit_job(&self.loads, &job, move || {
            let t0 = Instant::now();
            let dir = repo_dir(&ss, &tt.model).map_err(|e| work_fail(&j, e))?;
            let ready = diffusers_repo::is_diffusers_dir(&dir)
                && diffusers_repo::missing_weights(&dir)
                    .map_err(|e| work_fail(&j, ConsoleError::from(e)))?
                    .is_empty();
            if !ready {
                j.set_phase("downloading");
                download_image_model(&j, &ss, &tt)?;
            }
            check_cancelled(&j)?;
            j.set_phase("loading");
            log_buffer::err(format!("Loading image model {} ({})", tt.id, tt.model));
            let hub = ModelLoader::hub(&ss).map_err(|e| work_fail(&j, e.into()))?;
            let p = image_models::load(&ss, &hub, &tt.model).map_err(|e| work_fail(&j, e.into()))?;
            if j.cancel_requested() {
                drop(p);
                return Err(WorkError::Cancelled);
            }
            let desc = p.description();
            let snapshot = snapshot_prefix(&ss, "image.");
            images.register(
                &tt.id,
                &tt.model,
                p,
                snapshot,
                t0.elapsed().as_secs_f64(),
            );
            log_buffer::err(format!("Loaded image model {}: {desc}", tt.id));
            Ok(())
        });
        Ok(job.view())
    }

    // ------------------------------------------------------------------ hub and disk

    pub fn inspect(&self, source: Option<&str>, revision: Option<&str>) -> Result<RepoInfo, ConsoleError> {
        let t = self.target(source, revision, None, None, None)?;
        if t.local {
            return Err(ConsoleError::bad_request("a local file: nothing to look up on the Hub"));
        }
        let link = HfLink::parse(source)?;
        let s = self.settings.current();
        let rev = t.revision.clone().unwrap_or_else(|| "main".to_string());
        let files = ModelLoader::hub(&s)?.list_files(&t.model, &rev)?;
        let diffusers = diffusers_repo::is_diffusers(&files);
        let mut image_files: Vec<RepoFile> = Vec::new();
        let mut adapter = false;
        if !diffusers && looks_like_adapter(&files) {
            let tmp = unique_temp("jllm-adapter");
            let r = (|| -> Result<bool, ConsoleError> {
                fs::create_dir_all(&tmp)?;
                let hub = ModelLoader::hub(&s)?;
                hub.ensure(&t.model, &rev, &tmp, "config.json")?;
                Ok(video_models::is_adapter_dir(&tmp))
            })();
            let _ = fs::remove_dir_all(&tmp);
            adapter = r.unwrap_or(false);
            if adapter {
                let half = files
                    .iter()
                    .any(|f| f.name == "diffusion_pytorch_model.fp16.safetensors");
                let want = if half {
                    "diffusion_pytorch_model.fp16.safetensors"
                } else {
                    "diffusion_pytorch_model.safetensors"
                };
                image_files = files
                    .iter()
                    .filter(|f| f.name == "config.json" || f.name == want)
                    .cloned()
                    .collect();
            }
        }
        if diffusers {
            let tmp = unique_temp("jllm-index");
            let r = (|| -> Result<Vec<RepoFile>, ConsoleError> {
                fs::create_dir_all(&tmp)?;
                let hub = ModelLoader::hub(&s)?;
                hub.ensure(&t.model, &rev, &tmp, "model_index.json")?;
                let text = fs::read_to_string(tmp.join("model_index.json"))?;
                let index = json::parse_object(&text)?;
                Ok(diffusers_repo::select(&files, &index).into_values().collect())
            })();
            let _ = fs::remove_dir_all(&tmp);
            image_files = r.unwrap_or_default();
        }
        let gguf = !diffusers
            && !adapter
            && (link.file.is_some() || link.quant.is_some() || hub::is_gguf_repo(&files));
        let gguf_files: Vec<RepoFileView> = files
            .iter()
            .filter(|f| hub::is_gguf_model_file(&f.name))
            .filter(|f| !is_split_part_after_first(&f.name))
            .map(repo_file_view)
            .collect();
        Ok(RepoInfo {
            repo: t.model.clone(),
            revision: rev,
            file: link.file,
            quant: link.quant,
            default_id: t.id,
            gguf,
            files: files.iter().map(repo_file_view).collect(),
            gguf_files,
            diffusers,
            image_files: image_files.iter().map(repo_file_view).collect(),
            video: adapter,
        })
    }

    /// The models in `model.dir` and `jllm.web.model-dirs`: safetensors checkpoints and GGUF files.
    pub fn local_models(&self) -> Result<Vec<LocalModel>, ConsoleError> {
        let mut users: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for m in self.loaded() {
            users.entry(m.source().to_string()).or_default().push(m.id().to_string());
        }
        for m in self.images.loaded() {
            users.entry(m.source().to_string()).or_default().push(m.id().to_string());
        }
        for m in self.videos.loaded() {
            users.entry(m.source().to_string()).or_default().push(m.id().to_string());
        }
        for a in self.audio.loaded() {
            users.entry(a.source.clone()).or_default().push(a.id);
        }
        let mut out = Vec::new();
        for root in self.model_roots()? {
            self.list_models(&root, &users, &mut out)?;
        }
        Ok(out)
    }

    fn list_models(
        &self,
        root: &Path,
        users: &BTreeMap<String, Vec<String>>,
        out: &mut Vec<LocalModel>,
    ) -> Result<(), ConsoleError> {
        let root_name = root.display().to_string();
        let mut entries: Vec<PathBuf> = fs::read_dir(root)?.flatten().map(|e| e.path()).collect();
        entries.sort();
        for p in entries {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_string();
            if p.is_file() && is_first_gguf(&name) {
                let abs = p.display().to_string();
                let bytes = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                out.push(LocalModel {
                    name,
                    format: "gguf".into(),
                    source: abs.clone(),
                    revision: None,
                    gguf_file: None,
                    path: abs.clone(),
                    bytes,
                    caches: Vec::new(),
                    loaded_as: users.get(&abs).cloned().unwrap_or_default(),
                    model_dir: root_name.clone(),
                    mmprojs: Vec::new(),
                });
                continue;
            }
            if !p.is_dir() || name == "tokenizers" || name.starts_with('.') {
                continue;
            }
            let (repo, rev) = repo_of(&p);
            let loaded_as = users.get(&repo).cloned().unwrap_or_default();
            if is_diffusers_dir(&p) {
                out.push(LocalModel {
                    name: repo.clone(),
                    format: "diffusers".into(),
                    source: repo.clone(),
                    revision: rev.clone(),
                    gguf_file: None,
                    path: p.display().to_string(),
                    bytes: dir_size(&p),
                    caches: Vec::new(),
                    loaded_as,
                    model_dir: root_name.clone(),
                    mmprojs: Vec::new(),
                });
                continue;
            }
            if is_adapter_dir(&p) {
                out.push(LocalModel {
                    name: repo.clone(),
                    format: "video-adapter".into(),
                    source: repo.clone(),
                    revision: rev.clone(),
                    gguf_file: None,
                    path: p.display().to_string(),
                    bytes: dir_size(&p),
                    caches: Vec::new(),
                    loaded_as,
                    model_dir: root_name.clone(),
                    mmprojs: Vec::new(),
                });
                continue;
            }
            if p.join("config.json").is_file() {
                let mut caches: Vec<String> = fs::read_dir(&p)
                    .map(|rd| {
                        rd.flatten()
                            .filter_map(|e| e.file_name().into_string().ok())
                            .filter(|n| n.starts_with("jllm-") && n.ends_with(".bin"))
                            .collect()
                    })
                    .unwrap_or_default();
                caches.sort();
                out.push(LocalModel {
                    name: repo.clone(),
                    format: "safetensors".into(),
                    source: repo.clone(),
                    revision: rev.clone(),
                    gguf_file: None,
                    path: p.display().to_string(),
                    bytes: dir_size(&p),
                    caches,
                    loaded_as: loaded_as.clone(),
                    model_dir: root_name.clone(),
                    mmprojs: Vec::new(),
                });
            }
            let mut projectors: Vec<String> = fs::read_dir(&p)
                .map(|rd| {
                    rd.flatten()
                        .filter_map(|e| e.file_name().into_string().ok())
                        .filter(|n| is_mmproj(n) && !n.ends_with(".incomplete"))
                        .collect()
                })
                .unwrap_or_default();
            projectors.sort();
            let gguf_names = hub::local_gguf_names(&p)?;
            for g in gguf_names {
                let file_name = Path::new(&g).file_name().and_then(|n| n.to_str()).unwrap_or(&g);
                if !is_first_gguf(file_name) {
                    continue;
                }
                let mut bytes = 0u64;
                for part in gguf_parts(&p.join(&g)) {
                    if let Ok(m) = fs::metadata(&part) {
                        bytes += m.len();
                    }
                }
                out.push(LocalModel {
                    name: format!("{repo} / {g}"),
                    format: "gguf".into(),
                    source: repo.clone(),
                    revision: rev.clone(),
                    gguf_file: Some(g.clone()),
                    path: p.join(&g).display().to_string(),
                    bytes,
                    caches: Vec::new(),
                    loaded_as: loaded_as.clone(),
                    model_dir: root_name.clone(),
                    mmprojs: projectors.clone(),
                });
            }
        }
        Ok(())
    }

    /// Deletes a model from disk: a whole checkpoint directory, or one GGUF file (with its split parts).
    pub fn delete_local(&self, path: &str) -> Result<(), ConsoleError> {
        let p = normalize_abs(path);
        let roots = self.model_roots()?;
        if !roots.iter().any(|r| p.starts_with(r) && p != *r) {
            return Err(ConsoleError::bad_request(format!(
                "only models inside {} can be deleted",
                path_list(&roots)
            )));
        }
        for m in self.local_models()? {
            if normalize_abs(&m.path) == p && !m.loaded_as.is_empty() {
                return Err(ConsoleError::conflict(format!(
                    "{} is loaded as {}: unload it first",
                    m.name,
                    m.loaded_as.join(", ")
                )));
            }
        }
        if p.is_dir() {
            delete_tree(&p)?;
        } else if p.is_file() && p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.to_lowercase().ends_with(".gguf")) {
            for part in gguf_parts(&p) {
                let _ = fs::remove_file(&part);
            }
        } else {
            return Err(ConsoleError::not_found(format!("no model at {}", p.display())));
        }
        log_buffer::err(format!("Deleted {}", p.display()));
        Ok(())
    }

    /// The folders models are listed from: `model.dir` first, then `jllm.web.model-dirs`; existing ones, each once
    /// (by real path).
    pub fn model_roots(&self) -> Result<Vec<PathBuf>, ConsoleError> {
        let mut names: Vec<String> = Vec::new();
        names.push(self.settings.current().get("model.dir").unwrap_or("").to_string());
        names.extend(self.props.model_dirs.iter().cloned());
        let mut seen: BTreeSet<PathBuf> = BTreeSet::new();
        let mut out = Vec::new();
        for n in names {
            if is_blank(&n) {
                continue;
            }
            let p = normalize_abs(n.trim());
            if !p.is_dir() {
                continue;
            }
            if let Ok(real) = fs::canonicalize(&p)
                && seen.insert(real)
            {
                out.push(p);
            }
        }
        Ok(out)
    }

    // ------------------------------------------------------------------ target resolution

    fn target(
        &self,
        source: Option<&str>,
        revision: Option<&str>,
        file: Option<&str>,
        quant: Option<&str>,
        id: Option<&str>,
    ) -> Result<Target, ConsoleError> {
        let link = HfLink::parse(source)?;
        let rev = if blank(revision) { link.revision.clone() } else { Some(java_trim(revision.unwrap()).to_string()) };
        let f = if blank(file) { link.file.clone() } else { Some(java_trim(file.unwrap()).to_string()) };
        let mut q = if blank(quant) { link.quant.clone() } else { Some(java_trim(quant.unwrap()).to_string()) };
        if f.is_some() {
            q = None; // an exact file wins over a label
        }
        let effective = HfLink { repo: link.repo.clone(), revision: rev.clone(), file: f.clone(), quant: q.clone(), local: link.local };
        let name = if blank(id) { effective.default_id() } else { java_trim(id.unwrap()).to_string() };
        Ok(Target { model: link.repo, revision: rev, file: f, quant: q, local: link.local, id: name })
    }

    fn locate(&self, t: &Target, extra: &mut BTreeMap<String, String>) -> Result<(), ConsoleError> {
        if t.local || extra.contains_key("model.dir") {
            return Ok(());
        }
        let s = self.settings.with(extra)?;
        let name = t.model.replace('/', "_");
        let mut partial: Option<PathBuf> = None;
        for root in self.model_roots()? {
            let dir = root.join(&name);
            let checked: Result<(bool, bool), ConsoleError> = (|| {
                let st = dir.join("config.json").is_file();
                let adapter_weights = dir.join("diffusion_pytorch_model.fp16.safetensors").is_file()
                    || dir.join("diffusion_pytorch_model.safetensors").is_file();
                let diffusers = dir.join("model_index.json").is_file() || (is_adapter_dir(&dir) && adapter_weights);
                let gguf = hub::local_gguf_names(&dir)?;
                if !st && !diffusers && gguf.is_empty() {
                    return Ok((false, false));
                }
                let usable = diffusers
                    || match &t.file {
                        Some(file) => dir.join(file).is_file(),
                        None => {
                            (!gguf.is_empty() && (t.quant.is_some() || !st))
                                || (st
                                    && (jllm_model::quant_file::exists(
                                        &dir,
                                        QType::parse(s.get("model.quant")?)?,
                                        QType::parse_head(s.get("model.head-quant")?)?,
                                    ) || all_weights(&dir)?))
                        }
                    };
                Ok((true, usable))
            })();
            match checked {
                Ok((false, _)) => continue,
                Ok((true, true)) => {
                    extra.insert("model.dir".into(), root.display().to_string());
                    return Ok(());
                }
                Ok((true, false)) => {
                    if partial.is_none() {
                        partial = Some(root);
                    }
                }
                Err(_) => {
                    // unreadable: look further
                }
            }
        }
        if let Some(root) = partial {
            extra.insert("model.dir".into(), root.display().to_string()); // finish the download where it started
        }
        Ok(())
    }

    fn is_image_model(&self, t: &Target, s: &jllm_base::Settings) -> Result<bool, ConsoleError> {
        if t.local {
            return Ok(false);
        }
        let dir = repo_dir(s, &t.model)?;
        if diffusers_repo::is_diffusers_dir(&dir) {
            return Ok(true);
        }
        if dir.is_dir() {
            return Ok(false);
        }
        let hub = match ModelLoader::hub(s) {
            Ok(h) => h,
            Err(_) => return Ok(false),
        };
        let rev = s.get("model.revision").unwrap_or("main");
        match hub.list_files(&t.model, rev) {
            Ok(files) => Ok(diffusers_repo::is_diffusers(&files)),
            Err(_) => Ok(false),
        }
    }

    fn is_video_model(&self, t: &Target, s: &jllm_base::Settings) -> Result<bool, ConsoleError> {
        if t.local {
            return Ok(false);
        }
        let dir = repo_dir(s, &t.model)?;
        if video_models::is_adapter_dir(&dir) {
            return Ok(true);
        }
        if dir.is_dir() {
            return Ok(false);
        }
        let hub = match ModelLoader::hub(s) {
            Ok(h) => h,
            Err(_) => return Ok(false),
        };
        let rev = s.get("model.revision").unwrap_or("main");
        let listing = match hub.list_files(&t.model, rev) {
            Ok(l) => l,
            Err(_) => return Ok(false),
        };
        if !looks_like_adapter(&listing) {
            return Ok(false);
        }
        let tmp = unique_temp("jllm-adapter");
        let r = (|| -> Result<bool, ConsoleError> {
            fs::create_dir_all(&tmp)?;
            hub.ensure(&t.model, rev, &tmp, "config.json")?;
            Ok(video_models::is_adapter_dir(&tmp))
        })();
        let _ = fs::remove_dir_all(&tmp);
        Ok(r.unwrap_or(false))
    }
}

fn unique_temp(prefix: &str) -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!("{prefix}-{}-{t}-{n}", std::process::id()))
}

fn snapshot_prefix(s: &jllm_base::Settings, prefix: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for k in s.keys() {
        if k.starts_with(prefix) && SettingsService::scope_of(k) == Scope::Load {
            let v = s.get(k).unwrap_or_default();
            if !v.is_empty() {
                out.insert(k.to_string(), v.to_string());
            }
        }
    }
    out
}

fn download_video_model(job: &Job, s: &jllm_base::Settings, t: &Target) -> Result<(), WorkError> {
    let hub = ModelLoader::hub(s).map_err(|e| work_fail(job, e.into()))?;
    let dir = repo_dir(s, &t.model).map_err(|e| work_fail(job, e))?;
    let adapter_ready = video_models::is_adapter_dir(&dir)
        && (dir.join("diffusion_pytorch_model.fp16.safetensors").is_file()
            || dir.join("diffusion_pytorch_model.safetensors").is_file());
    let rev = s.get("model.revision").map_err(|e| work_fail(job, e.into()))?.to_string();
    if !adapter_ready {
        let listing = hub.list_files(&t.model, &rev).map_err(|e| work_fail(job, e.into()))?;
        let mut sizes = Vec::new();
        for f in listing.iter() {
            if f.name == "config.json" || f.name == "diffusion_pytorch_model.fp16.safetensors" {
                sizes.push((f.name.clone(), f.size));
            }
        }
        job.expect(&dir, sizes);
        video_models::resolve_adapter(s, &hub, &t.model).map_err(|e| work_fail(job, e.into()))?;
    }
    check_cancelled(job)?;
    let base = s.get("video.base-model").map_err(|e| work_fail(job, e.into()))?.to_string();
    let base_dir = image_models::folder(s, &base).map_err(|e| work_fail(job, e.into()))?;
    let base_ready = diffusers_repo::is_diffusers_dir(&base_dir)
        && diffusers_repo::missing_weights(&base_dir)
            .map_err(|e| work_fail(job, ConsoleError::from(e)))?
            .is_empty();
    if !base_ready {
        let listing = hub.list_files(&base, &rev).map_err(|e| work_fail(job, e.into()))?;
        fs::create_dir_all(&base_dir).map_err(|e| work_fail(job, ConsoleError::from(e)))?;
        hub.ensure(&base, &rev, &base_dir, "model_index.json")
            .map_err(|e| work_fail(job, e.into()))?;
        let text = fs::read_to_string(base_dir.join("model_index.json"))
            .map_err(|e| work_fail(job, ConsoleError::from(e)))?;
        let index = json::parse_object(&text).map_err(|e| work_fail(job, ConsoleError::from(e)))?;
        let sizes: Vec<(String, i64)> = diffusers_repo::select(&listing, &index)
            .iter()
            .map(|(n, f)| (n.clone(), f.size))
            .collect();
        job.expect(&base_dir, sizes);
        image_models::resolve(s, &hub, &base).map_err(|e| work_fail(job, e.into()))?;
    }
    write_marker(s, t);
    Ok(())
}

fn download_image_model(job: &Job, s: &jllm_base::Settings, t: &Target) -> Result<(), WorkError> {
    let hub = ModelLoader::hub(s).map_err(|e| work_fail(job, e.into()))?;
    let dir = repo_dir(s, &t.model).map_err(|e| work_fail(job, e))?;
    let ready = diffusers_repo::is_diffusers_dir(&dir)
        && diffusers_repo::missing_weights(&dir)
            .map_err(|e| work_fail(job, ConsoleError::from(e)))?
            .is_empty();
    if ready {
        return Ok(());
    }
    let rev = s.get("model.revision").map_err(|e| work_fail(job, e.into()))?.to_string();
    let listing = hub.list_files(&t.model, &rev).map_err(|e| work_fail(job, e.into()))?;
    hub.ensure(&t.model, &rev, &dir, "model_index.json")
        .map_err(|e| work_fail(job, e.into()))?;
    let text = fs::read_to_string(dir.join("model_index.json"))
        .map_err(|e| work_fail(job, ConsoleError::from(e)))?;
    let index = json::parse_object(&text).map_err(|e| work_fail(job, ConsoleError::from(e)))?;
    let sizes: Vec<(String, i64)> = diffusers_repo::select(&listing, &index)
        .iter()
        .map(|(n, f)| (n.clone(), f.size))
        .collect();
    job.expect(&dir, sizes);
    diffusers_repo::download(&hub, &t.model, &rev, &dir).map_err(|e| work_fail(job, e.into()))?;
    write_marker(s, t);
    Ok(())
}

impl Drop for ModelManager {
    fn drop(&mut self) {
        for m in self.loaded() {
            let _ = m.close(5_000);
        }
    }
}

fn javafmt_trim(s: &str) -> &str {
    s.trim_matches(|c: char| c <= ' ')
}

fn settings_for(t: &Target, requested: Option<&IndexMap<String, String>>) -> Result<BTreeMap<String, String>, ConsoleError> {
    let mut extra = BTreeMap::new();
    if let Some(requested) = requested {
        for (k, v) in requested {
            if matches!(k.as_str(), "model.repo" | "model.revision" | "model.gguf-file" | "model.gguf-quant") {
                return Err(ConsoleError::bad_request(format!(
                    "{k} is given by the source, revision and GGUF fields"
                )));
            }
            if !is_blank(v) {
                extra.insert(k.clone(), java_trim(v).to_string());
            }
        }
    }
    extra.insert("model.repo".into(), t.model.clone());
    extra.insert("model.revision".into(), t.revision.clone().unwrap_or_else(|| "main".into()));
    extra.insert("model.gguf-file".into(), t.file.clone().unwrap_or_default());
    extra.insert("model.gguf-quant".into(), t.quant.clone().unwrap_or_default());
    Ok(extra)
}

fn all_weights(dir: &Path) -> Result<bool, ConsoleError> {
    let names = hub::weight_file_names(dir).map_err(ConsoleError::from)?;
    if names.is_empty() {
        return Ok(false);
    }
    Ok(names.iter().all(|n| dir.join(n).is_file()))
}

fn cache_ready(s: &jllm_base::Settings, t: &Target) -> bool {
    if t.file.is_some() || t.quant.is_some() {
        return false;
    }
    let Ok(dir) = repo_dir(s, &t.model) else { return false };
    let f = || -> Result<bool, jllm_base::Error> {
        Ok(dir.join("config.json").is_file()
            && dir.join("tokenizer.json").is_file()
            && jllm_model::quant_file::exists(
                &dir,
                QType::parse(s.get("model.quant")?)?,
                QType::parse_head(s.get("model.head-quant")?)?,
            ))
    };
    f().unwrap_or(false)
}

fn repo_file_view(f: &RepoFile) -> RepoFileView {
    RepoFileView { name: f.name.clone(), size: f.size, sha256: f.sha256.clone() }
}

fn is_split_part_after_first(name: &str) -> bool {
    // Java: .*-0000[2-9]-of-.* | .*-000[1-9][0-9]-of-.*
    let b = name.as_bytes();
    let mut i = 0;
    while i + 10 <= b.len() {
        if b[i] == b'-'
            && b[i + 6..i + 10] == *b"-of-"
            && b[i + 1..i + 6].iter().all(u8::is_ascii_digit)
        {
            let d = &b[i + 1..i + 6];
            if d[..4] == *b"0000" && (b'2'..=b'9').contains(&d[4]) {
                return true;
            }
            if d[..3] == *b"000" && (b'1'..=b'9').contains(&d[3]) && d[4].is_ascii_digit() {
                return true;
            }
        }
        i += 1;
    }
    false
}

fn plan_progress(job: &Job, s: &jllm_base::Settings, hub: &HuggingFaceHub, t: &Target) {
    let r: Result<(), ConsoleError> = (|| {
        let dir = repo_dir(s, &t.model)?;
        let forced = t.file.is_some() || t.quant.is_some();
        if !forced && dir.join("config.json").is_file() {
            let mut sizes = Vec::new();
            let mut by_name: BTreeMap<String, i64> = BTreeMap::new();
            let listing = hub.list_files(&t.model, s.get("model.revision")?).map_err(ConsoleError::from)?;
            for f in listing.iter() {
                by_name.insert(f.name.clone(), f.size);
            }
            for n in hub::weight_file_names(&dir).map_err(ConsoleError::from)? {
                sizes.push((n.clone(), *by_name.get(&n).unwrap_or(&-1)));
            }
            job.expect(&dir, sizes);
            return Ok(());
        }
        let listing = hub.list_files(&t.model, s.get("model.revision")?).map_err(ConsoleError::from)?;
        let mut sizes = Vec::new();
        if forced || hub::is_gguf_repo(&listing) {
            let names: Vec<String> = listing.iter().map(|f| f.name.clone()).collect();
            let sel = hub::select_gguf(&names, t.file.as_deref(), t.quant.as_deref())
                .map_err(|e| ConsoleError::bad_request(e.0))?;
            for f in listing.iter() {
                if sel.1.contains(&f.name) {
                    sizes.push((f.name.clone(), f.size));
                }
            }
        } else {
            for f in listing.iter() {
                if hub::is_metadata_file(&f.name) || f.name.ends_with(".safetensors") {
                    sizes.push((f.name.clone(), f.size));
                }
            }
        }
        job.expect(&dir, sizes);
        Ok(())
    })();
    let _ = r;
}

fn write_marker(s: &jllm_base::Settings, t: &Target) {
    let Ok(dir) = repo_dir(s, &t.model) else { return };
    if dir.is_dir() {
        let text = json::write(&Value::obj([
            ("repo", Value::Str(t.model.clone())),
            ("revision", Value::Str(t.revision.clone().unwrap_or_else(|| "main".into()))),
        ]));
        if let Err(e) = fs::write(dir.join(MARKER), text) {
            log_buffer::err(format!("note: cannot write {MARKER}: {e}"));
        }
    }
}

fn read_repo_file(f: &Path) -> Option<(String, Option<String>)> {
    if !f.is_file() {
        return None;
    }
    let text = fs::read_to_string(f).ok()?;
    let o = json::parse_object(&text).ok()?;
    let repo = o.get("repo").and_then(Value::as_str)?;
    if !repo.contains('/') {
        return None;
    }
    let rev = o.get("revision").and_then(Value::as_str).map(str::to_string);
    Some((repo.to_string(), rev))
}

fn repo_of(dir: &Path) -> (String, Option<String>) {
    if let Some(r) = read_repo_file(&dir.join(MARKER)) {
        return r;
    }
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .map(|rd| rd.flatten().map(|e| e.path()).collect())
        .unwrap_or_default();
    files.sort();
    for f in files {
        let name = f.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with("jllm-") && name.ends_with(".json") && !name.contains("partial")
            && let Some(r) = read_repo_file(&f)
        {
            return r;
        }
    }
    let name = dir.file_name().and_then(|n| n.to_str()).unwrap_or("");
    match name.find('_') {
        Some(u) if u > 0 => (format!("{}/{}", &name[..u], &name[u + 1..]), None),
        _ => (name.to_string(), None),
    }
}

fn dir_size(dir: &Path) -> u64 {
    let mut total = 0u64;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        if let Ok(rd) = fs::read_dir(&d) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    stack.push(p);
                } else if let Ok(m) = fs::metadata(&p) {
                    total += m.len();
                }
            }
        }
    }
    total
}

fn is_mmproj(name: &str) -> bool {
    let base = name.rsplit('/').next().unwrap_or(name).to_lowercase();
    base.starts_with("mmproj") && base.ends_with(".gguf")
}


fn is_first_gguf(name: &str) -> bool {
    let low = name.to_lowercase();
    let mut split = false;
    let mut first_part = false;
    if low.ends_with(".gguf") {
        let core = &low[..low.len() - 5];
        if core.len() >= 15 {
            let tail = &core[core.len() - 15..];
            let b = tail.as_bytes();
            if b[0] == b'-'
                && b[1..6].iter().all(u8::is_ascii_digit)
                && &b[6..10] == b"-of-"
                && b[10..15].iter().all(u8::is_ascii_digit)
            {
                split = true;
                if &b[1..6] == b"00001" {
                    first_part = true;
                }
            }
        }
    }
    (hub::is_gguf_model_file(name) && !name.ends_with(".incomplete") && !split) || first_part
}

/// A GGUF file and, for `x-00001-of-0000N.gguf`, its other parts.
fn gguf_parts(first: &Path) -> Vec<PathBuf> {
    let name = first.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let low = name.to_lowercase();
    let bytes = low.as_bytes();
    if !low.ends_with(".gguf") || bytes.len() < 21 {
        return vec![first.to_path_buf()];
    }
    let end = bytes.len() - 5; // before .gguf
    if end < 15 || &bytes[end - 15..end - 9] != b"-00001" || &bytes[end - 9..end - 5] != b"-of-" {
        return vec![first.to_path_buf()];
    }
    let Some(total_s) = std::str::from_utf8(&bytes[end - 5..end]).ok() else { return vec![first.to_path_buf()] };
    if !total_s.bytes().all(|b| b.is_ascii_digit()) {
        return vec![first.to_path_buf()];
    }
    let count: i32 = total_s.parse().unwrap_or(0);
    let stem = &name[..name.len() - 20];
    let mut parts = Vec::new();
    for i in 1..=count {
        let part = first.with_file_name(format!("{stem}-{i:05}-of-{total_s}.gguf"));
        if part.is_file() {
            parts.push(part);
        }
    }
    parts
}

fn delete_tree(dir: &Path) -> Result<(), ConsoleError> {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)?.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries.into_iter().rev() {
        if p.is_dir() {
            delete_tree(&p)?;
        } else {
            fs::remove_file(p)?;
        }
    }
    fs::remove_dir(dir)?;
    Ok(())
}
