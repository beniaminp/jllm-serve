//! A minimal port of `web/video/VideoService.java` for work package W4's `generate_video` tool: the in-memory video
//! models, their clip store and the cached ffmpeg lookup. Media controllers and model loading belong to W6; W6 can
//! register pipelines here through [`VideoService::register`], and the tool answers Java's errors when none is loaded.
#![forbid(unsafe_code)]

use jllm_media::diffusion::video_api::Config as VideoApiConfig;
use jllm_media::diffusion::video_encoder;
use jllm_media::diffusion::{VideoPipeline, VideoStore};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64)
}

/// A loaded video pipeline (`VideoService.Loaded`).
pub struct VideoModel {
    id: String,
    source: String,
    base_source: String,
    pipeline: Mutex<VideoPipeline>,
    settings: BTreeMap<String, String>,
    loaded_at: i64,
    load_seconds: f64,
    requests: AtomicU64,
    videos: AtomicU64,
    active: AtomicUsize,
    closing: AtomicBool,
}

impl VideoModel {
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn source(&self) -> &str {
        &self.source
    }

    pub fn base_source(&self) -> &str {
        &self.base_source
    }

    pub fn pipeline(&self) -> &Mutex<VideoPipeline> {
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

    pub fn videos(&self) -> u64 {
        self.videos.load(Ordering::Relaxed)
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

    pub fn lease(self: &Arc<Self>) -> Result<VideoLease, String> {
        if self.closing() {
            return Err(format!("model {} is being unloaded", self.id));
        }
        self.requests.fetch_add(1, Ordering::Relaxed);
        self.active.fetch_add(1, Ordering::Relaxed);
        Ok(VideoLease { model: self.clone() })
    }

    pub fn count_videos(&self, n: usize) {
        self.videos.fetch_add(n as u64, Ordering::Relaxed);
    }
}

pub struct VideoLease {
    model: Arc<VideoModel>,
}

impl VideoLease {
    pub fn model(&self) -> &Arc<VideoModel> {
        &self.model
    }
}

impl Drop for VideoLease {
    fn drop(&mut self) {
        self.model.active.fetch_sub(1, Ordering::Relaxed);
    }
}

/// The video models in memory and the recent clips (`VideoService`).
pub struct VideoService {
    loaded: Mutex<Vec<Arc<VideoModel>>>,
    store: Mutex<VideoStore>,
    ffmpegs: Mutex<HashMap<String, Option<String>>>,
}

impl Default for VideoService {
    fn default() -> Self {
        VideoService::new()
    }
}

impl VideoService {
    pub fn new() -> VideoService {
        VideoService {
            loaded: Mutex::new(Vec::new()),
            store: Mutex::new(VideoStore::new(32, 512 << 20)),
            ffmpegs: Mutex::new(HashMap::new()),
        }
    }

    pub fn store(&self) -> &Mutex<VideoStore> {
        &self.store
    }

    pub fn loaded(&self) -> Vec<Arc<VideoModel>> {
        self.loaded.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn has(&self, id: &str) -> bool {
        self.loaded.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|m| m.id == id)
    }

    /// `VideoService.config`: the ffmpeg and format settings as `VideoApi` wants them; each ffmpeg setting is resolved
    /// once (running it to see that it works).
    pub fn config(&self, ffmpeg_setting: &str, format_setting: &str) -> VideoApiConfig {
        let exe = {
            let mut cache = self.ffmpegs.lock().unwrap_or_else(|e| e.into_inner());
            cache
                .entry(ffmpeg_setting.to_string())
                .or_insert_with(|| video_encoder::resolve_ffmpeg(Some(ffmpeg_setting)))
                .clone()
        };
        VideoApiConfig { ffmpeg: exe, default_format: format_setting.to_string() }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn register(
        &self,
        id: &str,
        source: &str,
        base_source: &str,
        pipeline: VideoPipeline,
        settings: BTreeMap<String, String>,
        load_seconds: f64,
    ) -> Arc<VideoModel> {
        let model = Arc::new(VideoModel {
            id: id.to_string(),
            source: source.to_string(),
            base_source: base_source.to_string(),
            pipeline: Mutex::new(pipeline),
            settings,
            loaded_at: now_ms(),
            load_seconds,
            requests: AtomicU64::new(0),
            videos: AtomicU64::new(0),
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

    /// `VideoService.resolve`: by id; a single loaded video model answers any name; Java's error texts otherwise.
    pub fn resolve(&self, id: Option<&str>) -> Result<Arc<VideoModel>, String> {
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
            return Err("no video model is loaded: load one in the web console (Models tab), e.g. guoyww/animatediff-motion-adapter-v1-5-2".into());
        }
        let names: Vec<&str> = list.iter().map(|m| m.id.as_str()).collect();
        Err(format!(
            "video model '{}' is not loaded; loaded: {}",
            id.unwrap_or("null"),
            names.join(", ")
        ))
    }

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
