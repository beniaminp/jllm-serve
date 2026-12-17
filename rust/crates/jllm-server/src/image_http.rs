//! Port of `server/ImageHttp.java` and `diffusion/ImageApi.java` (the HTTP protocol, multipart/JSON parsing,
//! validation, routing, status codes, SSE events, response formats and the files store).
//!
//! The diffusion pipeline itself is the merged D4 [`MediaImagePipeline`] adapter over
//! `jllm_media::diffusion::ImagePipeline` (txt2img, img2img, inpainting, previews and timings); the server talks to it
//! through the [`ImagePipeline`] trait. Tests can also supply a tiny fake pipeline to replay responses and streaming.
#![forbid(unsafe_code)]

use crate::media_common::{
    decode_field, error_json, is_blank, jbool, jstr, map_get, num, parse_field_double, parse_field_long,
    random_seed, round3, validate_scheduler, MediaStore,
};
use crate::multipart;
use crate::request::Request;
use crate::response::Response;
use jllm_base::{json, Value};
use std::io;
use std::sync::Arc;
use std::time::Instant;

/// `ImagePipeline.Defaults`.
#[derive(Clone, Debug)]
pub struct ImageDefaults {
    pub steps: i32,
    pub guidance: f64,
    pub size: i32,
    pub scheduler: String,
    pub distilled: bool,
}

/// A decoded input picture (or mask): `rgb` is `width * height * 3` bytes (Java `Imaging.Image`).
#[derive(Clone, Debug)]
pub struct ImageInput {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
    /// The original encoded bytes, for a pipeline that decodes them itself (e.g. the alpha mask).
    pub bytes: Vec<u8>,
}

/// One output picture: its size and PNG bytes (Java `Imaging.Image` + `Imaging.png`).
#[derive(Clone, Debug)]
pub struct ImageOutput {
    pub width: u32,
    pub height: u32,
    pub png: Vec<u8>,
}

/// `ImagePipeline.Request`.
#[derive(Clone, Debug)]
pub struct ImageRequest {
    pub prompt: String,
    pub negative_prompt: String,
    pub width: i32,
    pub height: i32,
    pub steps: i32,
    pub guidance: f64,
    pub seed: i64,
    pub scheduler: String,
    pub clip_skip: i32,
    pub init: Option<ImageInput>,
    pub mask: Option<ImageInput>,
    pub strength: f64,
}

/// Whether the pipeline should produce previews and whether the client left.
pub trait ImageProgress {
    fn wants_preview(&self) -> bool;
    fn cancelled(&self) -> bool;
    /// `preview` is `None` unless `wants_preview` was true and the step has one.
    fn progress(&mut self, image_index: usize, step: i32, total: i32, preview: Option<&ImageOutput>);
}

/// Timings of one generation (seconds; Java `pipe.textNs / 1e9`, ...).
#[derive(Clone, Copy, Debug, Default)]
pub struct ImageTimings {
    pub text_s: f64,
    pub unet_s: f64,
    pub vae_s: f64,
}

/// What a pipeline returns for one request.
#[derive(Clone, Debug)]
pub struct ImageGeneration {
    pub images: Vec<ImageOutput>,
    pub timings: ImageTimings,
}

/// Errors at the D4 pipeline boundary (validation errors are turned into a 400 before the call).
#[derive(Debug)]
pub enum PipelineError {
    /// Client's fault (`IllegalArgumentException` inside the pipeline): 400.
    Invalid(String),
    /// The client cancelled (`ImagePipeline.CancellationException`).
    Cancelled,
    /// Not ported / unavailable: the route answers 500 naming the work package.
    Unavailable(String),
    /// An unexpected failure.
    Failed(String),
}

/// The D4 seam: `ImagePipeline` and `Imaging.png` of the Java code.
pub trait ImagePipeline: Send + Sync {
    fn description(&self) -> String;
    fn defaults(&self) -> ImageDefaults;
    fn size_multiple(&self) -> i32;
    fn has_inpaint_unet(&self) -> bool;
    fn generate(
        &self,
        req: &ImageRequest,
        n: usize,
        listener: &mut dyn ImageProgress,
    ) -> Result<ImageGeneration, PipelineError>;
}

/// The boundary used until D4 is ported: metadata from the model configuration, `generate` fails explicitly.
#[derive(Clone, Debug)]
pub struct UnavailableImagePipeline {
    pub description: String,
    pub defaults: ImageDefaults,
    pub size_multiple: i32,
    pub has_inpaint_unet: bool,
}

impl ImagePipeline for UnavailableImagePipeline {
    fn description(&self) -> String {
        self.description.clone()
    }
    fn defaults(&self) -> ImageDefaults {
        self.defaults.clone()
    }
    fn size_multiple(&self) -> i32 {
        self.size_multiple
    }
    fn has_inpaint_unet(&self) -> bool {
        self.has_inpaint_unet
    }
    fn generate(
        &self,
        _req: &ImageRequest,
        _n: usize,
        _listener: &mut dyn ImageProgress,
    ) -> Result<ImageGeneration, PipelineError> {
        Err(PipelineError::Unavailable(
            "image generation is not available: the diffusion image pipeline (ImagePipeline, Imaging, ImageApi) \
             belongs to WP D4"
                .into(),
        ))
    }
}

/// The real D4 image pipeline adapter: wraps `jllm_media::diffusion::ImagePipeline` behind the server's
/// `Send + Sync` [`ImagePipeline`] seam (`Mutex` serializes generation like Java's `synchronized generate`), converting
/// requests, pre-decoded inputs/masks, progress previews, timings and PNG outputs. Wire it with
/// `ImageHttp::new(Arc::new(MediaImagePipeline::new(pipe)), id)` or [`MediaImagePipeline::from_settings`].
pub struct MediaImagePipeline {
    inner: std::sync::Mutex<jllm_media::diffusion::ImagePipeline>,
}

impl MediaImagePipeline {
    pub fn new(pipeline: jllm_media::diffusion::ImagePipeline) -> MediaImagePipeline {
        MediaImagePipeline { inner: std::sync::Mutex::new(pipeline) }
    }

    /// Resolves and loads a diffusers model from the `image.*` settings (`ImageModels::load`).
    pub fn from_settings(
        s: &jllm_base::Settings,
        hub: &jllm_model::hub::HuggingFaceHub,
        source: &str,
    ) -> jllm_base::Result<MediaImagePipeline> {
        Ok(MediaImagePipeline::new(
            jllm_media::diffusion::image_models::load(s, hub, source)?,
        ))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, jllm_media::diffusion::ImagePipeline> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

struct MediaImageListener<'a> {
    inner: &'a mut dyn ImageProgress,
}

impl jllm_media::diffusion::image_pipeline::Listener for MediaImageListener<'_> {
    fn progress(
        &mut self,
        image_index: usize,
        step: usize,
        total: usize,
        preview: Option<&jllm_media::diffusion::imaging::Image>,
    ) {
        let out = preview.map(|p| ImageOutput {
            width: p.width as u32,
            height: p.height as u32,
            png: jllm_media::diffusion::imaging::png(p),
        });
        self.inner.progress(image_index, step as i32, total as i32, out.as_ref());
    }

    fn wants_preview(&self) -> bool {
        self.inner.wants_preview()
    }

    fn cancelled(&self) -> bool {
        self.inner.cancelled()
    }
}

impl ImagePipeline for MediaImagePipeline {
    fn description(&self) -> String {
        self.lock().description()
    }

    fn defaults(&self) -> ImageDefaults {
        let d = self.lock().defaults.clone();
        ImageDefaults {
            steps: d.steps,
            guidance: d.guidance,
            size: d.size as i32,
            scheduler: d.scheduler,
            distilled: d.distilled,
        }
    }

    fn size_multiple(&self) -> i32 {
        self.lock().size_multiple() as i32
    }

    fn has_inpaint_unet(&self) -> bool {
        self.lock().has_inpaint_unet()
    }

    fn generate(
        &self,
        req: &ImageRequest,
        n: usize,
        listener: &mut dyn ImageProgress,
    ) -> Result<ImageGeneration, PipelineError> {
        use jllm_media::diffusion::image_pipeline::PipelineError as MediaError;
        let to_image = |i: &ImageInput| -> std::result::Result<jllm_media::diffusion::imaging::Image, PipelineError> {
            jllm_media::diffusion::imaging::Image::new(i.width, i.height, i.rgb.clone())
                .map_err(|e| PipelineError::Invalid(e.to_string()))
        };
        let init = match &req.init {
            Some(i) => Some(to_image(i)?),
            None => None,
        };
        let mut mask = None;
        let mut mask_width = 0usize;
        let mut mask_height = 0usize;
        if let Some(m) = &req.mask {
            let (px, w, h) = jllm_media::diffusion::imaging::decode_mask(&m.bytes)
                .map_err(|e| PipelineError::Invalid(e.to_string()))?;
            mask = Some(px);
            mask_width = w;
            mask_height = h;
        }
        let media_req = jllm_media::diffusion::image_pipeline::Request {
            prompt: req.prompt.clone(),
            negative_prompt: req.negative_prompt.clone(),
            width: req.width.max(0) as usize,
            height: req.height.max(0) as usize,
            steps: req.steps,
            guidance: req.guidance,
            seed: req.seed,
            scheduler: req.scheduler.clone(),
            clip_skip: req.clip_skip.max(0) as usize,
            init,
            mask,
            mask_width,
            mask_height,
            strength: req.strength,
        };
        let mut pipe = self.lock();
        let result = {
            let mut adapter = MediaImageListener { inner: listener };
            pipe.generate(&media_req, n, Some(&mut adapter))
        };
        let images = match result {
            Ok(v) => v,
            Err(MediaError::Invalid(m)) => return Err(PipelineError::Invalid(m)),
            Err(MediaError::Cancelled) => return Err(PipelineError::Cancelled),
            Err(MediaError::Image(e)) => return Err(PipelineError::Failed(e.to_string())),
        };
        let timings = ImageTimings {
            text_s: pipe.text_ns as f64 / 1e9,
            unet_s: pipe.unet_ns as f64 / 1e9,
            vae_s: pipe.vae_ns as f64 / 1e9,
        };
        let outputs = images
            .iter()
            .map(|img| ImageOutput {
                width: img.width as u32,
                height: img.height as u32,
                png: jllm_media::diffusion::imaging::png(img),
            })
            .collect();
        Ok(ImageGeneration { images: outputs, timings })
    }
}

/// Progress events sink (`ImageApi.Events`).
pub trait ImageEvents {
    fn send(&mut self, event: &Value) -> io::Result<()>;
    fn cancelled(&self) -> bool;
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
}
impl ImageProgress for Progress<'_> {
    fn wants_preview(&self) -> bool {
        self.previews
    }
    fn cancelled(&self) -> bool {
        self.gone || self.events.cancelled()
    }
    fn progress(&mut self, image_index: usize, step: i32, total: i32, preview: Option<&ImageOutput>) {
        if !self.stream || self.gone {
            return;
        }
        let ev = Value::obj([
            ("type", Value::Str("image_generation.progress".into())),
            ("image", Value::Long(image_index as i64)),
            ("step", Value::Long(i64::from(step))),
            ("steps", Value::Long(i64::from(total))),
        ]);
        if self.events.send(&ev).is_err() {
            self.gone = true;
            return;
        }
        if let Some(p) = preview {
            let ev = Value::obj([
                ("type", Value::Str("image_generation.partial_image".into())),
                ("image", Value::Long(image_index as i64)),
                ("step", Value::Long(i64::from(step))),
                ("steps", Value::Long(i64::from(total))),
                ("width", Value::Long(i64::from(p.width))),
                ("height", Value::Long(i64::from(p.height))),
                ("b64_json", Value::Str(base64_encode(&p.png))),
            ]);
            if self.events.send(&ev).is_err() {
                self.gone = true;
            }
        }
    }
}

pub(crate) fn base64_encode(bytes: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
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

/// `ImageHttp`.
pub struct ImageHttp {
    pipeline: Arc<dyn ImagePipeline>,
    model_id: String,
    store: std::sync::Mutex<MediaStore<Vec<u8>>>,
}

impl ImageHttp {
    pub fn new(pipeline: Arc<dyn ImagePipeline>, model_id: &str) -> ImageHttp {
        ImageHttp {
            pipeline,
            model_id: model_id.to_string(),
            store: std::sync::Mutex::new(MediaStore::new(64, 256 << 20, |v: &Vec<u8>| v.len())),
        }
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn pipeline(&self) -> Arc<dyn ImagePipeline> {
        self.pipeline.clone()
    }

    /// The `/v1/models` entry of the image model.
    pub fn model_object(&self) -> Value {
        let p = &self.pipeline;
        Value::obj([
            ("id", Value::Str(self.model_id.clone())),
            ("object", Value::Str("model".into())),
            ("owned_by", Value::Str("jllm-serve".into())),
            ("kind", Value::Str("image".into())),
            ("description", Value::Str(p.description())),
            ("defaults", defaults(p.as_ref())),
            ("size_multiple", Value::Long(i64::from(p.size_multiple()))),
            ("inpainting_unet", Value::Bool(p.has_inpaint_unet())),
        ])
    }

    /// For tests and the console: the models list entry in a list.
    pub fn model_list(&self) -> Vec<Value> {
        vec![self.model_object()]
    }

    /// `@return true if the path was one of ours and has been answered`.
    pub fn handle(&self, path: &str, req: &Request, res: &mut Response) -> io::Result<bool> {
        if let Some(rest) = path.strip_prefix("/v1/images/files/") {
            let mut id = rest;
            if let Some(stripped) = id.strip_suffix(".png") {
                id = stripped;
            }
            let png = self.store.lock().unwrap_or_else(|e| e.into_inner()).get(id).cloned();
            match png {
                None => {
                    res.send_str(
                        404,
                        "application/json",
                        &error_json("no such image (it may have been evicted)", "not_found"),
                    )?;
                }
                Some(png) => {
                    res.header("Cache-Control", "private, max-age=3600")
                        .send(200, "image/png", &png)?;
                }
            }
            return Ok(true);
        }
        let gen_path = path == "/v1/images/generations";
        let edit = path == "/v1/images/edits";
        if !gen_path && !edit {
            return Ok(false);
        }
        if req.method != "POST" {
            res.send_str(405, "application/json", &error_json("use POST", "invalid_request_error"))?;
            return Ok(true);
        }
        let mut body: indexmap::IndexMap<String, Value> = indexmap::IndexMap::new();
        let mut image: Option<Vec<u8>> = None;
        let mut mask: Option<Vec<u8>> = None;
        let ct = req.headers.get("content-type");
        let parsed: Result<(), String> = (|| {
            if let Some(boundary) = multipart::boundary(ct) {
                for p in multipart::parse_form(&req.body, &boundary) {
                    let name = p.name.strip_suffix("[]").unwrap_or(&p.name).to_string();
                    if p.filename.is_some() {
                        if name == "image" && image.is_none() {
                            image = Some(p.data.clone());
                        } else if name == "mask" && mask.is_none() {
                            mask = Some(p.data.clone());
                        }
                    } else {
                        body.insert(name.clone(), field(&name, &p.text()));
                    }
                }
            } else if ct.is_some_and(|c| c.to_lowercase().starts_with("application/json")) {
                body = json::parse_object(&req.body_text()).map_err(|e| e.to_string())?;
            } else {
                return Err("__NOT_JSON_OR_MULTIPART__".into());
            }
            Ok(())
        })();
        if let Err(e) = parsed {
            if e == "__NOT_JSON_OR_MULTIPART__" {
                res.send_str(
                    415,
                    "application/json",
                    &error_json(
                        "Content-Type must be application/json or multipart/form-data",
                        "invalid_request_error",
                    ),
                )?;
            } else {
                res.send_str(
                    400,
                    "application/json",
                    &error_json(&format!("invalid request body: {e}"), "invalid_request_error"),
                )?;
            }
            return Ok(true);
        }
        let host = req.headers.get("host").unwrap_or("127.0.0.1");
        let base = format!("http://{host}");
        let stream = jbool(&body, "stream", false);
        if !stream {
            let mut events = NullEvents { cancel: req.cancel.clone() };
            let out = run_api(self, &body, image.as_deref(), mask.as_deref(), edit, &base, &mut events);
            match out {
                Ok(out) => res.send_str(200, "application/json", &json::write(&out))?,
                Err(e) => send_api_error(res, e)?,
            }
            return Ok(true);
        }
        let result = {
            let mut events = SseEvents { res, started: false };
            let out = run_api(self, &body, image.as_deref(), mask.as_deref(), edit, &base, &mut events);
            let started = events.started;
            (out, started)
        };
        match result {
            (Ok(out), started) => {
                if !started {
                    res.start_stream(200, "text/event-stream")?;
                }
                let done = Value::obj([
                    ("type", Value::Str("image_generation.done".into())),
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
            (Err(e), started) => {
                if started {
                    // Java's ImageHttp catches the exception and calls res.send after the stream started, which
                    // throws IllegalStateException in HttpServer: the connection is cut off without a terminator.
                    let message = match &e {
                        ApiError::Api { status, message } => (*status, message.clone()),
                        ApiError::Failed(m) => (500, format!("image generation failed: {m}")),
                    }
                    .1;
                    return Err(io::Error::other(message));
                } else {
                    send_api_error(res, e)?;
                }
            }
        }
        Ok(true)
    }
}

fn send_api_error(res: &mut Response, e: ApiError) -> io::Result<()> {
    match e {
        ApiError::Api { status, message } => {
            let kind = if status == 400 { "invalid_request_error" } else { "server_error" };
            res.send_str(status, "application/json", &error_json(&message, kind))
        }
        ApiError::Failed(m) => {
            eprintln!("image generation failed: {m}");
            res.send_str(
                500,
                "application/json",
                &error_json(&format!("image generation failed: {m}"), "server_error"),
            )
        }
    }
}

fn defaults(p: &dyn ImagePipeline) -> Value {
    let d = p.defaults();
    Value::obj([
        ("steps", Value::Long(i64::from(d.steps))),
        ("guidance", Value::Double(d.guidance)),
        ("size", Value::Long(i64::from(d.size))),
        ("scheduler", Value::Str(d.scheduler)),
        ("distilled", Value::Bool(d.distilled)),
    ])
}

/// Multipart text fields arrive as strings: numbers and booleans are turned back into what the JSON form carries.
fn field(name: &str, text: &str) -> Value {
    let t = jllm_base::javafmt::trim(text);
    match name {
        "n" | "steps" | "seed" | "clip_skip" | "partial_images" => match parse_field_long(t) {
            Some(v) => Value::Long(v),
            None => Value::Str(text.to_string()),
        },
        "guidance" | "guidance_scale" | "strength" => match parse_field_double(t) {
            Some(v) => Value::Double(v),
            None => Value::Str(text.to_string()),
        },
        "stream" | "preview" => Value::Bool(t.eq_ignore_ascii_case("true") || t == "1"),
        _ => Value::Str(text.to_string()),
    }
}

fn round_java(x: f64) -> f64 {
    (x + 0.5).floor()
}

#[allow(clippy::too_many_arguments)]
fn run_api(
    http: &ImageHttp,
    body: &indexmap::IndexMap<String, Value>,
    image: Option<&[u8]>,
    mask: Option<&[u8]>,
    edit: bool,
    base_url: &str,
    events: &mut dyn ImageEvents,
) -> Result<Value, ApiError> {
    let pipe = &http.pipeline;
    let prompt = jstr(body, "prompt", "").to_string();
    if is_blank(&prompt) && !edit {
        return Err(ApiError::invalid("prompt is required"));
    }
    let n = num(body, "n", 1.0)? as i32;
    if !(1..=10).contains(&n) {
        return Err(ApiError::invalid("n must be 1 to 10"));
    }
    let format = jstr(body, "response_format", "b64_json").to_string();
    if format != "b64_json" && format != "url" {
        return Err(ApiError::invalid("response_format must be b64_json or url"));
    }
    let decode = |bytes: &[u8], _name: &str| -> Result<ImageInput, ApiError> {
        let rgb = jllm_media::vision::image_decoder::decode(bytes)
            .map_err(|e| ApiError::invalid(e.to_string()))?;
        Ok(ImageInput { width: rgb.width, height: rgb.height, rgb: rgb.data, bytes: bytes.to_vec() })
    };
    let init_bytes: Option<Vec<u8>> = match image {
        Some(b) => Some(b.to_vec()),
        None => decode_field(map_get(body, "image"), "image", true)
            .map_err(ApiError::invalid)?,
    };
    let init = match init_bytes.as_deref() {
        Some(b) => Some(decode(b, "image")?),
        None => None,
    };
    let mask_bytes: Option<Vec<u8>> = match mask {
        Some(b) => Some(b.to_vec()),
        None => decode_field(map_get(body, "mask"), "mask", true).map_err(ApiError::invalid)?,
    };
    let mask_input = match mask_bytes.as_deref() {
        Some(b) => Some(decode(b, "mask")?),
        None => None,
    };
    let mask_size = mask_input.as_ref().map(|m| [m.width as i32, m.height as i32]).unwrap_or([0, 0]);
    if edit && init.is_none() {
        return Err(ApiError::invalid("image is required"));
    }
    if mask_input.is_some() && init.is_none() {
        return Err(ApiError::invalid("a mask needs an image"));
    }
    let mult = pipe.size_multiple();
    let size = jstr(body, "size", "auto").to_string();
    let upscale = num(body, "upscale", 1.0)?;
    let (w, h): (i32, i32);
    if upscale > 1.0 {
        let Some(init) = &init else {
            return Err(ApiError::invalid("upscale needs an image"));
        };
        if upscale > 4.0 {
            return Err(ApiError::invalid("upscale must be 1 to 4"));
        }
        let rw = round_java(init.width as f64 * upscale / mult as f64) as i32 * mult;
        let rh = round_java(init.height as f64 * upscale / mult as f64) as i32 * mult;
        w = mult.max(rw);
        h = mult.max(rh);
    } else if size == "auto" || is_blank(&size) {
        if let Some(init) = &init {
            let f = 1.0f64.min(1024.0 / init.width.max(init.height) as f64);
            w = mult.max((init.width as f64 * f) as i32 / mult * mult);
            h = mult.max((init.height as f64 * f) as i32 / mult * mult);
        } else {
            w = pipe.defaults().size;
            h = w;
        }
    } else {
        let lower = size.to_lowercase();
        let p: Vec<&str> = lower.split('x').collect();
        let parse = |s: &str| jllm_base::javafmt::parse_int(jllm_base::javafmt::trim(s));
        let (Some(ww), Some(hh)) = (p.first().and_then(|s| parse(s)), p.get(1).and_then(|s| parse(s))) else {
            return Err(ApiError::invalid("size must look like 512x512"));
        };
        w = ww;
        h = hh;
    }
    if mult == 0 || w % mult != 0 || h % mult != 0 || w < mult || h < mult {
        return Err(ApiError::invalid(format!(
            "size must be a multiple of {mult} on both sides for this model, got {w}x{h}"
        )));
    }
    let d = pipe.defaults();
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
    let strength = num(
        body,
        "strength",
        if mask_input.is_some() {
            1.0
        } else if upscale > 1.0 {
            0.35
        } else {
            0.8
        },
    )?;
    let negative = jstr(body, "negative_prompt", "").to_string();
    validate_scheduler(&scheduler).map_err(ApiError::invalid)?;
    // ImagePipeline.validate, the checks that do not need the networks
    if (w as i64) * (h as i64) > 2048i64 * 2048 {
        return Err(ApiError::invalid("images larger than 2048x2048 pixels are not supported"));
    }
    if !(1..=200).contains(&steps) {
        return Err(ApiError::invalid("steps must be 1..200"));
    }
    if !(0.0..=50.0).contains(&guidance) {
        return Err(ApiError::invalid("guidance must be 0..50"));
    }
    if init.is_none() && mask_input.is_some() {
        return Err(ApiError::invalid("a mask needs an input image"));
    }
    if !(0.0..=1.0).contains(&strength) {
        return Err(ApiError::invalid("strength must be 0..1"));
    }
    let stream = jbool(body, "stream", false);
    let previews = stream && jbool(body, "preview", true) && num(body, "partial_images", 1.0)? > 0.0;
    let req = ImageRequest {
        prompt: prompt.clone(),
        negative_prompt: negative,
        width: w,
        height: h,
        steps,
        guidance,
        seed,
        scheduler,
        clip_skip,
        init,
        mask: mask_input,
        strength,
    };
    let _ = mask_size;
    let t0 = Instant::now();
    let (generation, mut gone) = {
        let mut progress = Progress { events, stream, previews, gone: false };
        let r = pipe.generate(&req, n as usize, &mut progress);
        (r, progress.gone)
    };
    let generation = match generation {
        Ok(g) => g,
        Err(PipelineError::Cancelled) => {
            return Ok(Value::obj([
                ("created", Value::Long(now_secs())),
                ("model", Value::Str(http.model_id.clone())),
                ("data", Value::Array(Vec::new())),
                ("cancelled", Value::Bool(true)),
            ]));
        }
        Err(PipelineError::Invalid(m)) => return Err(ApiError::invalid(m)),
        Err(PipelineError::Unavailable(m)) | Err(PipelineError::Failed(m)) => {
            return Err(ApiError::Failed(m))
        }
    };
    let mut data: Vec<Value> = Vec::new();
    for (i, img) in generation.images.iter().enumerate() {
        let first = if format == "url" {
            let id = http.store.lock().unwrap_or_else(|e| e.into_inner()).put(img.png.clone());
            Value::obj([("url", Value::Str(format!("{base_url}/v1/images/files/{id}.png")))])
        } else {
            Value::obj([("b64_json", Value::Str(base64_encode(&img.png)))])
        };
        let Value::Object(mut item) = first else { unreachable!() };
        item.insert("seed".into(), Value::Long(seed + i as i64));
        item.insert("width".into(), Value::Long(i64::from(img.width)));
        item.insert("height".into(), Value::Long(i64::from(img.height)));
        if !is_blank(&prompt) {
            item.insert("revised_prompt".into(), Value::Str(prompt.clone()));
        }
        let item = Value::Object(item);
        data.push(item.clone());
        if stream && !gone {
            let mut ev = indexmap::IndexMap::new();
            ev.insert("type".into(), Value::Str("image_generation.completed".into()));
            ev.insert("image".into(), Value::Long(i as i64));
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
                ("images", Value::Long(generation.images.len() as i64)),
                ("steps", Value::Long(i64::from(steps))),
            ]),
        ),
        (
            "timing",
            Value::obj([
                ("seconds", Value::Double(round3(seconds))),
                ("text_s", Value::Double(generation.timings.text_s)),
                ("unet_s", Value::Double(generation.timings.unet_s)),
                ("vae_s", Value::Double(generation.timings.vae_s)),
            ]),
        ),
    ]))
}

fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}
