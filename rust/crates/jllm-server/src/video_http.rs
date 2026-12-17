//! Port of `server/VideoHttp.java` and `diffusion/VideoApi.java` (HTTP protocol, validation, routing, status codes,
//! SSE events, response formats, the files store). The video pipeline and the encoders (GIF, WebP, MP4) belong to
//! WP D6 and sit behind [`VideoPipeline`] and [`VideoEncoder`]; [`UnavailableVideoPipeline`] and
//! [`UnavailableVideoEncoder`] name WP D6 at the pipeline boundary, after all request validation.
#![forbid(unsafe_code)]

use crate::media_common::{
    decode_field, error_json, is_blank, jbool, jstr, map_get, num, random_seed, round3, validate_scheduler,
    MediaStore,
};
use crate::request::Request;
use crate::response::Response;
use jllm_base::{json, Value};
use std::io;
use std::sync::Arc;
use std::time::Instant;

use crate::image_http::{base64_encode, ImageEvents};

/// `VideoEncoder.Format`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoFormat {
    Mp4,
    Webp,
    Gif,
}

impl VideoFormat {
    /// `VideoEncoder.Format.parse`.
    pub fn parse(s: Option<&str>, ffmpeg_available: bool) -> Result<VideoFormat, String> {
        let raw = s.unwrap_or("");
        let n = jllm_base::javafmt::trim(raw).to_lowercase();
        match n.as_str() {
            "" | "auto" => Ok(if ffmpeg_available { VideoFormat::Mp4 } else { VideoFormat::Webp }),
            "mp4" | "h264" => Ok(VideoFormat::Mp4),
            "webp" | "awebp" => Ok(VideoFormat::Webp),
            "gif" => Ok(VideoFormat::Gif),
            _ => Err(format!("unknown video format '{raw}' (mp4, webp, gif, auto)")),
        }
    }

    pub fn ext(self) -> &'static str {
        match self {
            VideoFormat::Mp4 => "mp4",
            VideoFormat::Webp => "webp",
            VideoFormat::Gif => "gif",
        }
    }

    pub fn mime(self) -> &'static str {
        match self {
            VideoFormat::Mp4 => "video/mp4",
            VideoFormat::Webp => "image/webp",
            VideoFormat::Gif => "image/gif",
        }
    }
}

/// `VideoApi.Config`.
#[derive(Clone, Debug, Default)]
pub struct VideoConfig {
    /// The ffmpeg executable, or `None` when it is unavailable (`video.ffmpeg`).
    pub ffmpeg: Option<String>,
    /// `video.format`.
    pub default_format: String,
}

impl VideoConfig {
    pub fn ffmpeg_available(&self) -> bool {
        self.ffmpeg.is_some()
    }
}

/// `VideoPipeline.Defaults`.
#[derive(Clone, Debug)]
pub struct VideoDefaults {
    pub frames: i32,
    pub fps: f64,
    pub steps: i32,
    pub guidance: f64,
    pub size: i32,
    pub scheduler: String,
}

/// One frame of a clip. `rgb` is `width * height * 3`; `png` / `jpeg` are optional pre-encoded forms used for
/// previews and `include_frames` (D4 `Imaging.png` / `Imaging.jpeg`).
#[derive(Clone, Debug)]
pub struct ImageFrame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
    pub png: Option<Vec<u8>>,
    pub jpeg: Option<Vec<u8>>,
}

/// `VideoPipeline.Request`.
#[derive(Clone, Debug)]
pub struct VideoRequest {
    pub prompt: String,
    pub negative_prompt: String,
    pub width: i32,
    pub height: i32,
    pub frames: i32,
    pub steps: i32,
    pub guidance: f64,
    pub seed: i64,
    pub scheduler: String,
    pub clip_skip: i32,
}

/// `VideoPipeline.Listener`.
pub trait VideoProgress {
    fn wants_preview(&self) -> bool;
    fn cancelled(&self) -> bool;
    fn progress(&mut self, step: i32, total: i32, preview: Option<&ImageFrame>);
    fn decoded(&mut self, frame: i32, total: i32);
}

/// Seconds of the last clip's stages (Java `pipe.textNs / 1e9`, ...).
#[derive(Clone, Copy, Debug, Default)]
pub struct VideoTimings {
    pub text_s: f64,
    pub unet_s: f64,
    pub vae_s: f64,
}

/// A clip's frames and timings.
#[derive(Clone, Debug)]
pub struct GeneratedClip {
    pub frames: Vec<ImageFrame>,
    pub timings: VideoTimings,
}

/// The D6 seam for the video model (`VideoPipeline`).
pub trait VideoPipeline: Send + Sync {
    fn description(&self) -> String;
    fn defaults(&self) -> VideoDefaults;
    fn max_frames(&self) -> i32;
    fn size_multiple(&self) -> i32;
    fn generate(
        &self,
        req: &VideoRequest,
        listener: &mut dyn VideoProgress,
    ) -> Result<GeneratedClip, crate::image_http::PipelineError>;
}

/// The D6 seam for `VideoEncoder.encode` (GIF / WebP / MP4).
pub trait VideoEncoder: Send + Sync {
    fn encode(
        &self,
        frames: &[ImageFrame],
        fps: f64,
        format: VideoFormat,
        ffmpeg: Option<&str>,
    ) -> Result<Vec<u8>, crate::image_http::PipelineError>;
}

/// Boundary until D6: metadata from the model, generation fails naming WP D6.
#[derive(Clone, Debug)]
pub struct UnavailableVideoPipeline {
    pub description: String,
    pub defaults: VideoDefaults,
    pub max_frames: i32,
    pub size_multiple: i32,
}

impl VideoPipeline for UnavailableVideoPipeline {
    fn description(&self) -> String {
        self.description.clone()
    }
    fn defaults(&self) -> VideoDefaults {
        self.defaults.clone()
    }
    fn max_frames(&self) -> i32 {
        self.max_frames
    }
    fn size_multiple(&self) -> i32 {
        self.size_multiple
    }
    fn generate(
        &self,
        _req: &VideoRequest,
        _listener: &mut dyn VideoProgress,
    ) -> Result<GeneratedClip, crate::image_http::PipelineError> {
        Err(crate::image_http::PipelineError::Unavailable(
            "video generation is not available: VideoPipeline belongs to WP D6".into(),
        ))
    }
}

/// Boundary until D6: encoding fails naming WP D6.
pub struct UnavailableVideoEncoder;

impl VideoEncoder for UnavailableVideoEncoder {
    fn encode(
        &self,
        _frames: &[ImageFrame],
        _fps: f64,
        format: VideoFormat,
        _ffmpeg: Option<&str>,
    ) -> Result<Vec<u8>, crate::image_http::PipelineError> {
        Err(crate::image_http::PipelineError::Unavailable(format!(
            "video encoding ({} / VideoEncoder) is not available: WP D6",
            format.ext()
        )))
    }
}

fn media_format(format: VideoFormat) -> jllm_media::diffusion::video_encoder::Format {
    match format {
        VideoFormat::Mp4 => jllm_media::diffusion::video_encoder::Format::Mp4,
        VideoFormat::Webp => jllm_media::diffusion::video_encoder::Format::Webp,
        VideoFormat::Gif => jllm_media::diffusion::video_encoder::Format::Gif,
    }
}

/// The real D6 video encoder adapter: `VideoHttp::with_encoder(..., Arc::new(MediaVideoEncoder), ...)` calls
/// `jllm_media::diffusion::video_encoder::encode` (GIF, WebP, MP4) for the clip files and `/v1/videos/encode`.
#[derive(Clone, Copy, Debug, Default)]
pub struct MediaVideoEncoder;

impl VideoEncoder for MediaVideoEncoder {
    fn encode(
        &self,
        frames: &[ImageFrame],
        fps: f64,
        format: VideoFormat,
        ffmpeg: Option<&str>,
    ) -> Result<Vec<u8>, crate::image_http::PipelineError> {
        let images: Vec<jllm_media::diffusion::imaging::Image> = frames
            .iter()
            .map(|f| jllm_media::diffusion::imaging::Image {
                width: f.width as usize,
                height: f.height as usize,
                rgb: f.rgb.clone(),
            })
            .collect();
        match jllm_media::diffusion::video_encoder::encode(&images, fps, media_format(format), ffmpeg) {
            Ok(bytes) => Ok(bytes),
            Err(jllm_base::Error::InvalidArgument(m)) => {
                Err(crate::image_http::PipelineError::Invalid(m))
            }
            Err(e) => Err(crate::image_http::PipelineError::Failed(e.to_string())),
        }
    }
}

/// The real D6 video pipeline adapter: wraps `jllm_media::diffusion::VideoPipeline` behind the server's
/// `Send + Sync` [`VideoPipeline`] seam (`Mutex` serializes generation like Java's `synchronized generate`).
/// `VideoHttp::with_encoder(Arc::new(MediaVideoPipeline::new(pipe)), Arc::new(MediaVideoEncoder), id, cfg)`
/// replaces the WP D6 unavailable boundary with the real pipeline and encoders.
pub struct MediaVideoPipeline {
    inner: std::sync::Mutex<jllm_media::diffusion::VideoPipeline>,
}

impl MediaVideoPipeline {
    pub fn new(pipeline: jllm_media::diffusion::VideoPipeline) -> MediaVideoPipeline {
        MediaVideoPipeline { inner: std::sync::Mutex::new(pipeline) }
    }

    /// Resolves and loads an AnimateDiff model from the `video.*` settings (`VideoModels::load`).
    pub fn from_settings(
        s: &jllm_base::Settings,
        hub: &jllm_model::hub::HuggingFaceHub,
        adapter_source: &str,
    ) -> jllm_base::Result<MediaVideoPipeline> {
        Ok(MediaVideoPipeline::new(
            jllm_media::diffusion::video_models::load(s, hub, adapter_source)?,
        ))
    }

    fn lock(
        &self,
    ) -> std::sync::MutexGuard<'_, jllm_media::diffusion::VideoPipeline> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

struct MediaListener<'a> {
    inner: &'a mut dyn VideoProgress,
}

impl jllm_media::diffusion::video_pipeline::Listener for MediaListener<'_> {
    fn progress(
        &mut self,
        step: usize,
        steps: usize,
        preview: Option<&jllm_media::diffusion::imaging::Image>,
    ) {
        let frame = preview.map(|p| ImageFrame {
            width: p.width as u32,
            height: p.height as u32,
            rgb: p.rgb.clone(),
            png: Some(jllm_media::diffusion::imaging::png(p)),
            jpeg: None,
        });
        self.inner.progress(step as i32, steps as i32, frame.as_ref());
    }

    fn decoded(&mut self, frame: usize, frames: usize) {
        self.inner.decoded(frame as i32, frames as i32);
    }

    fn wants_preview(&self) -> bool {
        self.inner.wants_preview()
    }

    fn cancelled(&self) -> bool {
        self.inner.cancelled()
    }
}

impl VideoPipeline for MediaVideoPipeline {
    fn description(&self) -> String {
        self.lock().description()
    }

    fn defaults(&self) -> VideoDefaults {
        let d = self.lock().defaults.clone();
        VideoDefaults {
            frames: d.frames,
            fps: f64::from(d.fps),
            steps: d.steps,
            guidance: d.guidance,
            size: d.size,
            scheduler: d.scheduler,
        }
    }

    fn max_frames(&self) -> i32 {
        self.lock().max_frames()
    }

    fn size_multiple(&self) -> i32 {
        self.lock().size_multiple()
    }

    fn generate(
        &self,
        req: &VideoRequest,
        listener: &mut dyn VideoProgress,
    ) -> Result<GeneratedClip, crate::image_http::PipelineError> {
        let mut pipe = self.lock();
        let media_req = jllm_media::diffusion::video_pipeline::Request {
            prompt: req.prompt.clone(),
            negative_prompt: req.negative_prompt.clone(),
            width: req.width,
            height: req.height,
            frames: req.frames,
            steps: req.steps,
            guidance: req.guidance,
            seed: req.seed,
            scheduler: req.scheduler.clone(),
            clip_skip: req.clip_skip,
        };
        let result = {
            let mut adapter = MediaListener { inner: listener };
            pipe.generate(&media_req, Some(&mut adapter))
        };
        let frames = match result {
            Ok(f) => f,
            Err(jllm_media::diffusion::PipelineError::Invalid(m)) => {
                return Err(crate::image_http::PipelineError::Invalid(m));
            }
            Err(jllm_media::diffusion::PipelineError::Cancelled) => {
                return Err(crate::image_http::PipelineError::Cancelled);
            }
            Err(jllm_media::diffusion::PipelineError::Image(e)) => {
                return Err(crate::image_http::PipelineError::Failed(e.to_string()));
            }
        };
        let mut out_frames = Vec::with_capacity(frames.len());
        for f in frames {
            let jpeg = jllm_media::diffusion::imaging::jpeg(&f, 0.92)
                .map_err(|e| crate::image_http::PipelineError::Failed(e.to_string()))?;
            out_frames.push(ImageFrame {
                width: f.width as u32,
                height: f.height as u32,
                png: Some(jllm_media::diffusion::imaging::png(&f)),
                rgb: f.rgb,
                jpeg: Some(jpeg),
            });
        }
        let timings = VideoTimings {
            text_s: pipe.text_ns as f64 / 1e9,
            unet_s: pipe.unet_ns as f64 / 1e9,
            vae_s: pipe.vae_ns as f64 / 1e9,
        };
        Ok(GeneratedClip { frames: out_frames, timings })
    }
}

struct NullEvents {
    cancel: crate::CancelFlag,
}
impl ImageEvents for NullEvents {
    fn send(&mut self, _event: &Value) -> io::Result<()> {
        Ok(())
    }
    fn cancelled(&self) -> bool {
        self.cancel.is_set()
    }
}

struct SseEvents<'a> {
    res: &'a mut Response,
    started: bool,
}
impl ImageEvents for SseEvents<'_> {
    fn send(&mut self, event: &Value) -> io::Result<()> {
        if !self.started {
            self.res.start_stream(200, "text/event-stream")?;
            self.started = true;
        }
        self.res.write(&format!("data: {}\n\n", json::write(event)))
    }
    fn cancelled(&self) -> bool {
        self.res.cancel_flag().is_set()
    }
}

struct Progress<'a> {
    events: &'a mut dyn ImageEvents,
    stream: bool,
    previews: bool,
    gone: bool,
    clip_index: usize,
}
impl VideoProgress for Progress<'_> {
    fn wants_preview(&self) -> bool {
        self.previews
    }
    fn cancelled(&self) -> bool {
        self.gone || self.events.cancelled()
    }
    fn progress(&mut self, step: i32, total: i32, preview: Option<&ImageFrame>) {
        if !self.stream || self.gone {
            return;
        }
        let ev = Value::obj([
            ("type", Value::Str("video_generation.progress".into())),
            ("video", Value::Long(self.clip_index as i64)),
            ("step", Value::Long(i64::from(step))),
            ("steps", Value::Long(i64::from(total))),
        ]);
        if self.events.send(&ev).is_err() {
            self.gone = true;
            return;
        }
        if let Some(p) = preview {
            let png = p.png.as_deref().unwrap_or(&[]);
            let ev = Value::obj([
                ("type", Value::Str("video_generation.partial_image".into())),
                ("video", Value::Long(self.clip_index as i64)),
                ("step", Value::Long(i64::from(step))),
                ("steps", Value::Long(i64::from(total))),
                ("width", Value::Long(i64::from(p.width))),
                ("height", Value::Long(i64::from(p.height))),
                ("b64_json", Value::Str(base64_encode(png))),
            ]);
            if self.events.send(&ev).is_err() {
                self.gone = true;
            }
        }
    }
    fn decoded(&mut self, frame: i32, total: i32) {
        if !self.stream || self.gone {
            return;
        }
        let ev = Value::obj([
            ("type", Value::Str("video_generation.decoding".into())),
            ("video", Value::Long(self.clip_index as i64)),
            ("frame", Value::Long(i64::from(frame))),
            ("frames", Value::Long(i64::from(total))),
        ]);
        if self.events.send(&ev).is_err() {
            self.gone = true;
        }
    }
}

#[derive(Clone)]
struct Clip {
    data: Vec<u8>,
    mime: &'static str,
}

/// `VideoHttp`.
pub struct VideoHttp {
    pipeline: Arc<dyn VideoPipeline>,
    encoder: Arc<dyn VideoEncoder>,
    model_id: String,
    config: VideoConfig,
    store: std::sync::Mutex<MediaStore<Clip>>,
}

impl VideoHttp {
    /// Java's constructor shape; encoding uses [`UnavailableVideoEncoder`] in this constructor (kept for the SV4
    /// protocol tests). Wire the real D6 pipeline and encoders with
    /// `VideoHttp::with_encoder(Arc::new(MediaVideoPipeline::new(pipe)), Arc::new(MediaVideoEncoder), id, cfg)`.
    pub fn new(pipeline: Arc<dyn VideoPipeline>, model_id: &str, config: VideoConfig) -> VideoHttp {
        VideoHttp::with_encoder(pipeline, Arc::new(UnavailableVideoEncoder), model_id, config)
    }

    pub fn with_encoder(
        pipeline: Arc<dyn VideoPipeline>,
        encoder: Arc<dyn VideoEncoder>,
        model_id: &str,
        config: VideoConfig,
    ) -> VideoHttp {
        VideoHttp {
            pipeline,
            encoder,
            model_id: model_id.to_string(),
            config,
            store: std::sync::Mutex::new(MediaStore::new(16, 256 << 20, |c: &Clip| c.data.len())),
        }
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn pipeline(&self) -> Arc<dyn VideoPipeline> {
        self.pipeline.clone()
    }

    /// The `/v1/models` entry of the video model.
    pub fn model_object(&self) -> Value {
        let d = self.pipeline.defaults();
        let info = Value::obj([
            ("steps", Value::Long(i64::from(d.steps))),
            ("guidance", Value::Double(d.guidance)),
            ("size", Value::Long(i64::from(d.size))),
            ("frames", Value::Long(i64::from(d.frames))),
            ("fps", Value::Double(d.fps)),
            ("scheduler", Value::Str(d.scheduler)),
            ("max_frames", Value::Long(i64::from(self.pipeline.max_frames()))),
        ]);
        let formats = if self.config.ffmpeg_available() {
            vec!["mp4", "webp", "gif"]
        } else {
            vec!["webp", "gif"]
        };
        Value::obj([
            ("id", Value::Str(self.model_id.clone())),
            ("object", Value::Str("model".into())),
            ("owned_by", Value::Str("jllm-serve".into())),
            ("kind", Value::Str("video".into())),
            ("description", Value::Str(self.pipeline.description())),
            ("defaults", info),
            ("size_multiple", Value::Long(i64::from(self.pipeline.size_multiple()))),
            (
                "formats",
                Value::Array(formats.into_iter().map(|s| Value::Str(s.into())).collect()),
            ),
        ])
    }

    /// `@return true if the path was one of ours and has been answered`.
    pub fn handle(&self, path: &str, req: &Request, res: &mut Response) -> io::Result<bool> {
        if let Some(name) = path.strip_prefix("/v1/videos/files/") {
            let id = match name.rfind('.') {
                Some(dot) => &name[..dot],
                None => name,
            };
            let clip = self.store.lock().unwrap_or_else(|e| e.into_inner()).get(id).cloned();
            match clip {
                None => {
                    res.send_str(
                        404,
                        "application/json",
                        &error_json("no such video (it may have been evicted)", "not_found"),
                    )?;
                }
                Some(c) => {
                    res.header("Cache-Control", "private, max-age=3600")
                        .send(200, c.mime, &c.data)?;
                }
            }
            return Ok(true);
        }
        let gen_path = path == "/v1/videos/generations";
        let enc = path == "/v1/videos/encode";
        if !gen_path && !enc {
            return Ok(false);
        }
        if req.method != "POST" {
            res.send_str(405, "application/json", &error_json("use POST", "invalid_request_error"))?;
            return Ok(true);
        }
        let ct = req.headers.get("content-type");
        let body = if ct.is_some_and(|c| c.to_lowercase().starts_with("application/json")) {
            match json::parse_object(&req.body_text()) {
                Ok(b) => b,
                Err(e) => {
                    res.send_str(
                        400,
                        "application/json",
                        &error_json(
                            &format!("invalid request body: {e}"),
                            "invalid_request_error",
                        ),
                    )?;
                    return Ok(true);
                }
            }
        } else {
            res.send_str(
                415,
                "application/json",
                &error_json("Content-Type must be application/json", "invalid_request_error"),
            )?;
            return Ok(true);
        };
        let host = req.headers.get("host").unwrap_or("127.0.0.1");
        let base = format!("http://{host}");
        if enc {
            match run_encode(self, &body, &base) {
                Ok(out) => res.send_str(200, "application/json", &json::write(&out))?,
                Err(e) => send_api_error(res, "video", e)?,
            }
            return Ok(true);
        }
        let stream = jbool(&body, "stream", false);
        if !stream {
            let mut events = NullEvents { cancel: req.cancel.clone() };
            match run_generate(self, &body, &base, &mut events) {
                Ok(out) => res.send_str(200, "application/json", &json::write(&out))?,
                Err(e) => send_api_error(res, "video", e)?,
            }
            return Ok(true);
        }
        let (result, started) = {
            let mut events = SseEvents { res, started: false };
            let r = run_generate(self, &body, &base, &mut events);
            let started = events.started;
            (r, started)
        };
        match result {
            Ok(out) => {
                if !started {
                    res.start_stream(200, "text/event-stream")?;
                }
                let done = Value::obj([
                    ("type", Value::Str("video_generation.done".into())),
                    ("usage", out.get("usage").cloned().unwrap_or(Value::Null)),
                    ("timing", out.get("timing").cloned().unwrap_or(Value::Null)),
                    ("model", Value::Str(self.model_id.clone())),
                ]);
                res.write(&format!(
                    "data: {}\n\ndata: [DONE]\n\n",
                    json::write(&done)
                ))?;
                res.end()?;
            }
            Err(e) => {
                if started {
                    // Java's ImageHttp catches the exception and calls res.send after the stream started, which
                    // throws IllegalStateException in HttpServer: the connection is cut off without a terminator.
                    let (_, message) = error_of(e);
                    return Err(io::Error::other(message));
                } else {
                    send_api_error(res, "video", e)?;
                }
            }
        }
        Ok(true)
    }
}

enum ApiError {
    Api { status: u16, message: String },
    Failed(String),
}
impl From<String> for ApiError {
    fn from(m: String) -> ApiError {
        ApiError::invalid(m)
    }
}

impl ApiError {
    fn invalid(m: impl Into<String>) -> ApiError {
        ApiError::Api { status: 400, message: m.into() }
    }
}
fn error_of(e: ApiError) -> (u16, String) {
    match e {
        ApiError::Api { status, message } => (status, message),
        ApiError::Failed(m) => (500, format!("video generation failed: {m}")),
    }
}
fn send_api_error(res: &mut Response, what: &str, e: ApiError) -> io::Result<()> {
    match e {
        ApiError::Api { status, message } => {
            let kind = if status == 400 { "invalid_request_error" } else { "server_error" };
            res.send_str(status, "application/json", &error_json(&message, kind))
        }
        ApiError::Failed(m) => {
            eprintln!("{what} generation failed: {m}");
            let msg = if what == "video" {
                format!("video generation failed: {m}")
            } else {
                format!("image generation failed: {m}")
            };
            res.send_str(500, "application/json", &error_json(&msg, "server_error"))
        }
    }
}

fn output_format(
    body: &indexmap::IndexMap<String, Value>,
    cfg: &VideoConfig,
) -> Result<VideoFormat, ApiError> {
    let key = if body.contains_key("output_format") { "output_format" } else { "format" };
    let f = jstr(body, key, &cfg.default_format);
    let out = VideoFormat::parse(Some(f), cfg.ffmpeg_available()).map_err(ApiError::invalid)?;
    if out == VideoFormat::Mp4 && !cfg.ffmpeg_available() {
        return Err(ApiError::invalid(
            "mp4 output needs ffmpeg on the server (video.ffmpeg); use webp or gif",
        ));
    }
    Ok(out)
}

fn frame_format(body: &indexmap::IndexMap<String, Value>) -> Result<Option<&'static str>, ApiError> {
    let Some(v) = body.get("include_frames") else { return Ok(None) };
    match v {
        Value::Null => Ok(None),
        Value::Bool(false) => Ok(None),
        Value::Bool(true) => Ok(Some("jpeg")),
        Value::Str(s) if s == "false" || s.is_empty() => Ok(None),
        other => {
            let s = match other {
                Value::Str(s) => s.clone(),
                Value::Long(n) => n.to_string(),
                Value::Double(d) => jllm_base::javafmt::double_to_string(*d),
                _ => String::new(),
            };
            let s = s.to_lowercase();
            match s.as_str() {
                "png" => Ok(Some("png")),
                "jpeg" | "jpg" => Ok(Some("jpeg")),
                _ => Err(ApiError::invalid("include_frames must be png, jpeg or false")),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn file_item(
    http: &VideoHttp,
    frames: &[ImageFrame],
    fps: f64,
    out: VideoFormat,
    response_format: &str,
    base_url: &str,
) -> Result<(Value, usize), ApiError> {
    let bytes = match http.encoder.encode(
        frames,
        fps,
        out,
        http.config.ffmpeg.as_deref(),
    ) {
        Ok(b) => b,
        Err(crate::image_http::PipelineError::Invalid(m)) => return Err(ApiError::invalid(m)),
        Err(crate::image_http::PipelineError::Unavailable(m))
        | Err(crate::image_http::PipelineError::Failed(m)) => {
            return Err(ApiError::Api {
                status: 500,
                message: format!("could not write the {} file: {}", out.ext(), m),
            })
        }
        Err(crate::image_http::PipelineError::Cancelled) => {
            return Err(ApiError::Failed("cancelled".into()))
        }
    };
    let f0 = frames.first();
    let mut item = indexmap::IndexMap::new();
    if response_format == "url" {
        let id = http.store.lock().unwrap_or_else(|e| e.into_inner()).put(Clip {
            data: bytes.clone(),
            mime: out.mime(),
        });
        item.insert(
            "url".into(),
            Value::Str(format!("{base_url}/v1/videos/files/{id}.{}", out.ext())),
        );
    } else {
        item.insert("b64_json".into(), Value::Str(base64_encode(&bytes)));
    }
    item.insert("format".into(), Value::Str(out.ext().into()));
    item.insert("mime_type".into(), Value::Str(out.mime().into()));
    item.insert("width".into(), Value::Long(f0.map_or(0, |f| i64::from(f.width))));
    item.insert("height".into(), Value::Long(f0.map_or(0, |f| i64::from(f.height))));
    item.insert("frames".into(), Value::Long(frames.len() as i64));
    item.insert("fps".into(), Value::Double(fps));
    item.insert(
        "duration".into(),
        Value::Double(round3(frames.len() as f64 / fps)),
    );
    item.insert("bytes".into(), Value::Long(bytes.len() as i64));
    Ok((Value::Object(item), bytes.len()))
}

fn frame_images(frames: &[ImageFrame], format: Option<&str>) -> Result<Option<Value>, ApiError> {
    let Some(format) = format else { return Ok(None) };
    let mut out = Vec::with_capacity(frames.len());
    for f in frames {
        let b = if format == "png" {
            match &f.png {
                Some(b) => b.clone(),
                None => {
                    let img = jllm_media::diffusion::imaging::Image::new(
                        f.width as usize,
                        f.height as usize,
                        f.rgb.clone(),
                    )
                    .map_err(|e| ApiError::Failed(e.to_string()))?;
                    jllm_media::diffusion::imaging::png(&img)
                }
            }
        } else {
            match &f.jpeg {
                Some(b) => b.clone(),
                None => {
                    let img = jllm_media::diffusion::imaging::Image::new(
                        f.width as usize,
                        f.height as usize,
                        f.rgb.clone(),
                    )
                    .map_err(|e| ApiError::Failed(e.to_string()))?;
                    jllm_media::diffusion::imaging::jpeg(&img, 0.92)
                        .map_err(|e| ApiError::Failed(e.to_string()))?
                }
            }
        };
        out.push(Value::Str(base64_encode(&b)));
    }
    Ok(Some(Value::Array(out)))
}

fn run_generate(
    http: &VideoHttp,
    body: &indexmap::IndexMap<String, Value>,
    base_url: &str,
    events: &mut dyn ImageEvents,
) -> Result<Value, ApiError> {
    let pipe = &http.pipeline;
    let prompt = jstr(body, "prompt", "").to_string();
    if is_blank(&prompt) {
        return Err(ApiError::invalid("prompt is required"));
    }
    let n = num(body, "n", 1.0)? as i32;
    if !(1..=4).contains(&n) {
        return Err(ApiError::invalid("n must be 1 to 4"));
    }
    let format = jstr(body, "response_format", "b64_json").to_string();
    if format != "b64_json" && format != "url" {
        return Err(ApiError::invalid("response_format must be b64_json or url"));
    }
    let out = output_format(body, &http.config)?;
    let mult = pipe.size_multiple();
    let size = jstr(body, "size", "auto").to_string();
    let (w, h) = if size == "auto" || is_blank(&size) {
        let s = pipe.defaults().size;
        (s, s)
    } else {
        let lower = size.to_lowercase();
        let p: Vec<&str> = lower.split('x').collect();
        let parse = |s: &str| jllm_base::javafmt::parse_int(jllm_base::javafmt::trim(s));
        let (Some(ww), Some(hh)) = (p.first().and_then(|s| parse(s)), p.get(1).and_then(|s| parse(s))) else {
            return Err(ApiError::invalid("size must look like 512x512"));
        };
        (ww, hh)
    };
    if mult == 0 || w % mult != 0 || h % mult != 0 || w < mult || h < mult {
        return Err(ApiError::invalid(format!(
            "size must be a multiple of {mult} on both sides for this model, got {w}x{h}"
        )));
    }
    let d = pipe.defaults();
    let frames = num(
        body,
        if body.contains_key("num_frames") { "num_frames" } else { "frames" },
        f64::from(d.frames),
    )? as i32;
    if frames < 1 || frames > pipe.max_frames() {
        return Err(ApiError::invalid(format!(
            "num_frames must be 1 to {} for this model",
            pipe.max_frames()
        )));
    }
    let fps = num(body, "fps", d.fps)?;
    if !(fps > 0.0 && fps <= 60.0) {
        return Err(ApiError::invalid("fps must be above 0 and at most 60"));
    }
    let steps = num(body, "steps", f64::from(d.steps))? as i32;
    let guidance = num(
        body,
        if body.contains_key("guidance") { "guidance" } else { "guidance_scale" },
        d.guidance,
    )?;
    let seed = if body.contains_key("seed") && map_get(body, "seed").is_some() {
        num(body, "seed", 0.0)? as i64
    } else {
        random_seed()
    };
    let scheduler = jstr(body, "scheduler", &d.scheduler).to_string();
    let clip_skip = num(body, "clip_skip", 0.0)? as i32;
    let negative = jstr(body, "negative_prompt", "").to_string();
    validate_scheduler(&scheduler).map_err(ApiError::invalid)?;
    let with_frames = frame_format(body)?;
    // VideoPipeline.validate, the checks that do not need the networks
    if (w as i64) * (h as i64) > 1024i64 * 1024 {
        return Err(ApiError::invalid("clips larger than 1024x1024 pixels are not supported"));
    }
    if !(1..=200).contains(&steps) {
        return Err(ApiError::invalid("steps must be 1..200"));
    }
    if !(0.0..=50.0).contains(&guidance) {
        return Err(ApiError::invalid("guidance must be 0..50"));
    }
    let stream = jbool(body, "stream", false);
    let previews = stream && jbool(body, "preview", true);
    let t0 = Instant::now();
    let mut gone = false;
    let mut data: Vec<Value> = Vec::new();
    let mut text_ns = 0f64;
    let mut unet_ns = 0f64;
    let mut vae_ns = 0f64;
    let mut encode_ns = 0f64;
    for i in 0..n {
        let req = VideoRequest {
            prompt: prompt.clone(),
            negative_prompt: negative.clone(),
            width: w,
            height: h,
            frames,
            steps,
            guidance,
            seed: seed + i64::from(i),
            scheduler: scheduler.clone(),
            clip_skip,
        };
        let clip = {
            let mut progress = Progress {
                events,
                stream,
                previews,
                gone: false,
                clip_index: i as usize,
            };
            let r = pipe.generate(&req, &mut progress);
            let g = progress.gone;
            if g {
                gone = true;
            }
            match r {
                Ok(c) => c,
                Err(crate::image_http::PipelineError::Cancelled) => {
                    return Ok(Value::obj([
                        ("created", Value::Long(now_secs())),
                        ("model", Value::Str(http.model_id.clone())),
                        ("data", Value::Array(data)),
                        ("cancelled", Value::Bool(true)),
                    ]));
                }
                Err(crate::image_http::PipelineError::Invalid(m)) => return Err(ApiError::invalid(m)),
                Err(crate::image_http::PipelineError::Unavailable(m))
                | Err(crate::image_http::PipelineError::Failed(m)) => return Err(ApiError::Failed(m)),
            }
        };
        text_ns += clip.timings.text_s;
        unet_ns += clip.timings.unet_s;
        vae_ns += clip.timings.vae_s;
        let e0 = Instant::now();
        let (mut item, _) = file_item(http, &clip.frames, fps, out, &format, base_url)?;
        encode_ns += e0.elapsed().as_secs_f64();
        if let Value::Object(m) = &mut item {
            m.insert("seed".into(), Value::Long(seed + i64::from(i)));
            m.insert("revised_prompt".into(), Value::Str(prompt.clone()));
            if let Some(imgs) = frame_images(&clip.frames, with_frames)? {
                m.insert("frame_images".into(), imgs);
            }
        }
        data.push(item.clone());
        if stream && !gone {
            let mut ev = indexmap::IndexMap::new();
            ev.insert("type".into(), Value::Str("video_generation.completed".into()));
            ev.insert("video".into(), Value::Long(i64::from(i)));
            if let Value::Object(m) = item {
                for (k, v) in m {
                    ev.insert(k, v);
                }
            }
            if events.send(&Value::Object(ev)).is_err() {
                gone = true;
            }
        }
    }
    let seconds = t0.elapsed().as_secs_f64();
    Ok(Value::obj([
        ("created", Value::Long(now_secs())),
        ("model", Value::Str(http.model_id.clone())),
        ("data", Value::Array(data)),
        (
            "usage",
            Value::obj([
                ("videos", Value::Long(i64::from(n))),
                ("frames", Value::Long(i64::from(n) * i64::from(frames))),
                ("steps", Value::Long(i64::from(steps))),
            ]),
        ),
        (
            "timing",
            Value::obj([
                ("seconds", Value::Double(round3(seconds))),
                ("text_s", Value::Double(text_ns)),
                ("unet_s", Value::Double(unet_ns)),
                ("vae_s", Value::Double(vae_ns)),
                ("encode_s", Value::Double(encode_ns)),
            ]),
        ),
    ]))
}

fn run_encode(
    http: &VideoHttp,
    body: &indexmap::IndexMap<String, Value>,
    base_url: &str,
) -> Result<Value, ApiError> {
    let Some(Value::Array(list)) = body.get("frames") else {
        return Err(ApiError::invalid("frames must be a non-empty list of base64 pictures"));
    };
    if list.is_empty() {
        return Err(ApiError::invalid("frames must be a non-empty list of base64 pictures"));
    }
    if list.len() > 256 {
        return Err(ApiError::invalid("at most 256 frames"));
    }
    let fps = num(body, "fps", 8.0)?;
    if !(fps > 0.0 && fps <= 60.0) {
        return Err(ApiError::invalid("fps must be above 0 and at most 60"));
    }
    let format = jstr(body, "response_format", "b64_json").to_string();
    if format != "b64_json" && format != "url" {
        return Err(ApiError::invalid("response_format must be b64_json or url"));
    }
    let out = output_format(body, &http.config)?;
    let mut frames: Vec<ImageFrame> = Vec::with_capacity(list.len());
    for o in list {
        let bytes = decode_field(Some(o), "frames", false).map_err(ApiError::invalid)?;
        let Some(bytes) = bytes else {
            return Err(ApiError::invalid("frames contains an empty entry"));
        };
        let rgb = jllm_media::vision::image_decoder::decode(&bytes)
            .map_err(|e| ApiError::invalid(e.to_string()))?;
        frames.push(ImageFrame {
            width: rgb.width as u32,
            height: rgb.height as u32,
            rgb: rgb.data,
            png: None,
            jpeg: None,
        });
    }
    let (fw, fh) = (frames[0].width, frames[0].height);
    if frames.iter().any(|f| f.width != fw || f.height != fh) {
        // Java resizes with the merged D4 Imaging.resize; the decoded RGB of each frame is resampled to frame 0's size.
        for f in frames.iter_mut().skip(1) {
            if f.width != fw || f.height != fh {
                let src = jllm_media::diffusion::imaging::Image::new(
                    f.width as usize,
                    f.height as usize,
                    f.rgb.clone(),
                )
                .map_err(|e| ApiError::invalid(e.to_string()))?;
                let resized = jllm_media::diffusion::imaging::resize_image(&src, fw as usize, fh as usize)
                    .map_err(|e| ApiError::Failed(e.to_string()))?;
                f.width = resized.width as u32;
                f.height = resized.height as u32;
                f.rgb = resized.rgb;
            }
        }
    }
    if fw > 4096 || fh > 4096 {
        return Err(ApiError::invalid(
            "frames larger than 4096 pixels on a side are not supported",
        ));
    }
    let t0 = Instant::now();
    let (item, _) = file_item(http, &frames, fps, out, &format, base_url)?;
    Ok(Value::obj([
        ("created", Value::Long(now_secs())),
        ("model", Value::Str(http.model_id.clone())),
        ("data", Value::Array(vec![item])),
        (
            "timing",
            Value::obj([("seconds", Value::Double(round3(t0.elapsed().as_secs_f64())))]),
        ),
    ]))
}

fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}
