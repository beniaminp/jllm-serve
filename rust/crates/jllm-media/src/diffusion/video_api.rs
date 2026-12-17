//! Port of `diffusion/VideoApi.java`: the video endpoints on top of a [`VideoPipeline`], independent of the HTTP
//! server (the engine's own server and the web console both call it).
//!
//! * `POST /v1/videos/generations`: `prompt`, `n` (1 to 4 clips), `size` (`"512x512"`), `num_frames` (or
//!   `frames`, default 16), `fps` (default 8), `output_format` (`mp4`, `webp`, `gif`, `auto`), `response_format`
//!   (`b64_json` or `url`); extras `negative_prompt`, `steps`, `guidance` (or `guidance_scale`), `seed`, `scheduler`,
//!   `clip_skip`, `include_frames` (`png` or `jpeg`: every frame as base64, for editors);
//! * `POST /v1/videos/encode`: `frames` (a list of base64 / data-URL pictures of one size), `fps`,
//!   `output_format`, `response_format`: writes the pictures as a video file (used by the console to export an
//!   edited clip);
//! * `"stream": true`: server-sent events `video_generation.progress` (step n of m),
//!   `video_generation.partial_image` (a small preview of the first frame), `video_generation.decoding` (frame n of
//!   m decoded) and `video_generation.completed`, then `[DONE]` (the HTTP layer writes the frames).
//!
//! The response is `{created, model, data: [{b64_json | url, format, mime_type, width, height, frames, fps,
//! duration, seed, revised_prompt, [frame_images]}], usage, timing}`. Clip k of a request uses seed `seed + k`.

#![forbid(unsafe_code)]

use std::cell::Cell;
use std::io::Read;
use std::rc::Rc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use indexmap::IndexMap;
use jllm_base::javafmt::{parse_double, parse_int};
use jllm_base::{Error, Value};

use super::image_api::{ApiException, Events};
use super::image_pipeline::PipelineError;
use super::imaging::{self, Image};
use super::scheduler::Kind as SchedulerKind;
use super::video_encoder::{self, Format};
use super::video_pipeline::{Listener, Request, VideoPipeline};
use super::video_store::VideoStore;
use crate::javamath::round_f64;
use crate::javastr;
use crate::vision::image_decoder::mime_base64;

/// What the API needs to know about the server's video output (Java `VideoApi.Config`).
#[derive(Clone, Debug, Default)]
pub struct Config {
    /// The ffmpeg executable, or `None` when it is unavailable (`video.ffmpeg`).
    pub ffmpeg: Option<String>,
    /// `video.format`.
    pub default_format: String,
}

impl Config {
    pub fn ffmpeg_available(&self) -> bool {
        self.ffmpeg.is_some()
    }
}

fn obj(pairs: Vec<(&str, Value)>) -> Value {
    let mut m = IndexMap::new();
    for (k, v) in pairs {
        m.insert(k.to_string(), v);
    }
    Value::Object(m)
}

fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn base64_encode(data: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b0 = chunk[0];
        let b1 = chunk.get(1).copied().unwrap_or(0);
        let b2 = chunk.get(2).copied().unwrap_or(0);
        let n = (u32::from(b0) << 16) | (u32::from(b1) << 8) | u32::from(b2);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn random_seed() -> i64 {
    let mut b = [0u8; 8];
    let mut ok = false;
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        ok = f.read_exact(&mut b).is_ok();
    }
    if !ok {
        let t = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        let mut s = t ^ (u64::from(std::process::id()) << 32);
        for byte in &mut b {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *byte = s as u8;
        }
    }
    (u64::from_le_bytes(b) & 0x7fff_ffff) as i64
}

fn bstr(body: &IndexMap<String, Value>, key: &str, def: &str) -> String {
    match body.get(key) {
        Some(Value::Str(s)) => s.clone(),
        _ => def.to_string(),
    }
}

fn bbool(body: &IndexMap<String, Value>, key: &str, def: bool) -> bool {
    match body.get(key) {
        Some(Value::Bool(b)) => *b,
        _ => def,
    }
}

fn num(body: &IndexMap<String, Value>, key: &str, def: f64) -> std::result::Result<f64, ApiException> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(def),
        Some(Value::Long(n)) => Ok(*n as f64),
        Some(Value::Double(d)) => Ok(*d),
        Some(Value::Float(f)) => Ok(f64::from(*f)),
        Some(Value::Str(s)) => parse_double(javastr::trim(s))
            .ok_or_else(|| ApiException::invalid(format!("{key} must be a number"))),
        _ => Err(ApiException::invalid(format!("{key} must be a number"))),
    }
}

struct ApiListener<'e, 'ev> {
    events: Option<&'e mut (dyn Events + 'ev)>,
    stream: bool,
    previews: bool,
    gone: Rc<Cell<bool>>,
    clip: Rc<Cell<usize>>,
}

impl Listener for ApiListener<'_, '_> {
    fn progress(&mut self, step: usize, total: usize, preview: Option<&Image>) {
        if !self.stream || self.gone.get() {
            return;
        }
        let Some(events) = self.events.as_deref_mut() else { return };
        let ev = obj(vec![
            ("type", Value::Str("video_generation.progress".into())),
            ("video", Value::Long(self.clip.get() as i64)),
            ("step", Value::Long(step as i64)),
            ("steps", Value::Long(total as i64)),
        ]);
        if events.send(&ev).is_err() {
            self.gone.set(true);
            return;
        }
        if let Some(p) = preview {
            let png = imaging::png(p);
            let ev = obj(vec![
                ("type", Value::Str("video_generation.partial_image".into())),
                ("video", Value::Long(self.clip.get() as i64)),
                ("step", Value::Long(step as i64)),
                ("steps", Value::Long(total as i64)),
                ("width", Value::Long(p.width as i64)),
                ("height", Value::Long(p.height as i64)),
                ("b64_json", Value::Str(base64_encode(&png))),
            ]);
            if events.send(&ev).is_err() {
                self.gone.set(true);
            }
        }
    }

    fn decoded(&mut self, frame: usize, total: usize) {
        if !self.stream || self.gone.get() {
            return;
        }
        let Some(events) = self.events.as_deref_mut() else { return };
        let ev = obj(vec![
            ("type", Value::Str("video_generation.decoding".into())),
            ("video", Value::Long(self.clip.get() as i64)),
            ("frame", Value::Long(frame as i64)),
            ("frames", Value::Long(total as i64)),
        ]);
        if events.send(&ev).is_err() {
            self.gone.set(true);
        }
    }

    fn wants_preview(&self) -> bool {
        self.previews
    }

    fn cancelled(&self) -> bool {
        self.gone.get() || self.events.as_ref().is_some_and(|e| e.cancelled())
    }
}

/// Runs one generation request.
#[allow(clippy::too_many_arguments)]
pub fn generate<'ev>(
    pipe: &mut VideoPipeline,
    model_id: &str,
    body: &IndexMap<String, Value>,
    store: &mut VideoStore,
    base_url: &str,
    mut events: Option<&mut (dyn Events + 'ev)>,
    cfg: &Config,
) -> std::result::Result<Value, ApiException> {
    let prompt = bstr(body, "prompt", "");
    if javastr::is_blank(&prompt) {
        return Err(ApiException::invalid("prompt is required"));
    }
    let n = num(body, "n", 1.0)? as i32;
    if !(1..=4).contains(&n) {
        return Err(ApiException::invalid("n must be 1 to 4"));
    }
    let format = bstr(body, "response_format", "b64_json");
    if format != "b64_json" && format != "url" {
        return Err(ApiException::invalid("response_format must be b64_json or url"));
    }
    let out = output_format(body, cfg)?;
    let mult = pipe.size_multiple();
    let size = bstr(body, "size", "auto");
    let (w, h) = if size == "auto" || javastr::is_blank(&size) {
        let s = pipe.defaults.size;
        (s, s)
    } else {
        let lower = size.to_lowercase();
        let parts: Vec<&str> = lower.split('x').collect();
        let parsed = match (parts.first(), parts.get(1)) {
            (Some(a), Some(b)) => parse_int(javastr::trim(a)).zip(parse_int(javastr::trim(b))),
            _ => None,
        };
        let Some((pw, ph)) = parsed else {
            return Err(ApiException::invalid("size must look like 512x512"));
        };
        (pw, ph)
    };
    if w % mult != 0 || h % mult != 0 || w < mult || h < mult {
        return Err(ApiException::invalid(format!(
            "size must be a multiple of {mult} on both sides for this model, got {w}x{h}"
        )));
    }
    let frames = num(
        body,
        if body.contains_key("num_frames") { "num_frames" } else { "frames" },
        f64::from(pipe.defaults.frames),
    )? as i32;
    if frames < 1 || frames > pipe.max_frames() {
        return Err(ApiException::invalid(format!(
            "num_frames must be 1 to {} for this model",
            pipe.max_frames()
        )));
    }
    let fps = num(body, "fps", f64::from(pipe.defaults.fps))?;
    if !(fps > 0.0 && fps <= 60.0) {
        return Err(ApiException::invalid("fps must be above 0 and at most 60"));
    }
    let steps = num(body, "steps", f64::from(pipe.defaults.steps))? as i32;
    let guidance = num(
        body,
        if body.contains_key("guidance") { "guidance" } else { "guidance_scale" },
        pipe.defaults.guidance,
    )?;
    let seed = if body.contains_key("seed") && !body.get("seed").is_some_and(Value::is_null) {
        num(body, "seed", 0.0)? as i64
    } else {
        random_seed()
    };
    let scheduler = bstr(body, "scheduler", &pipe.defaults.scheduler);
    let clip_skip = num(body, "clip_skip", 0.0)? as i32;
    let negative = bstr(body, "negative_prompt", "");
    SchedulerKind::parse(&scheduler).map_err(|e| ApiException::invalid(e.to_string()))?;
    let with_frames = frame_format(body)?;
    let stream = events.is_some() && bbool(body, "stream", false);
    let previews = stream && bbool(body, "preview", true);
    let t0 = Instant::now();
    let gone = Rc::new(Cell::new(false));
    let clip_index = Rc::new(Cell::new(0usize));
    let mut data: Vec<Value> = Vec::new();
    let mut text_ns = 0u64;
    let mut unet_ns = 0u64;
    let mut vae_ns = 0u64;
    let mut encode_ns = 0u64;
    for i in 0..n {
        clip_index.set(i as usize);
        let req = Request {
            prompt: prompt.clone(),
            negative_prompt: negative.clone(),
            width: w,
            height: h,
            frames,
            steps,
            guidance,
            seed: seed.wrapping_add(i64::from(i)),
            scheduler: scheduler.clone(),
            clip_skip,
        };
        let result = {
            let reborrow: Option<&mut (dyn Events + 'ev)> = match events.as_mut() {
                Some(e) => Some(&mut **e),
                None => None,
            };
            let mut listener = ApiListener {
                events: reborrow,
                stream,
                previews,
                gone: gone.clone(),
                clip: clip_index.clone(),
            };
            pipe.generate(&req, Some(&mut listener))
        };
        let clip = match result {
            Ok(c) => c,
            Err(PipelineError::Cancelled) => {
                return Ok(obj(vec![
                    ("created", Value::Long(now_secs())),
                    ("model", Value::Str(model_id.to_string())),
                    ("data", Value::Array(data)),
                    ("cancelled", Value::Bool(true)),
                ]));
            }
            Err(PipelineError::Invalid(m)) => return Err(ApiException::invalid(m)),
            Err(PipelineError::Image(e)) => {
                return Err(ApiException::new(
                    500,
                    Some("server_error".to_string()),
                    format!("video generation failed: {e}"),
                ));
            }
        };
        text_ns += pipe.text_ns;
        unet_ns += pipe.unet_ns;
        vae_ns += pipe.vae_ns;
        let e0 = Instant::now();
        let mut item = file(&clip, fps, out, cfg, &format, store, base_url)?;
        encode_ns += e0.elapsed().as_nanos() as u64;
        if let Value::Object(m) = &mut item {
            m.insert("seed".to_string(), Value::Long(seed.wrapping_add(i64::from(i))));
            m.insert("revised_prompt".to_string(), Value::Str(prompt.clone()));
            if let Some(fmt) = with_frames {
                m.insert("frame_images".to_string(), Value::Array(frame_images(&clip, fmt)?));
            }
        }
        data.push(item.clone());
        if stream && !gone.get() {
            let mut ev: IndexMap<String, Value> = IndexMap::new();
            ev.insert("type".to_string(), Value::Str("video_generation.completed".into()));
            ev.insert("video".to_string(), Value::Long(i64::from(i)));
            if let Value::Object(m) = item {
                for (k, v) in m {
                    ev.insert(k, v);
                }
            }
            if events
                .as_mut()
                .is_some_and(|e| (**e).send(&Value::Object(ev)).is_err())
            {
                gone.set(true);
            }
        }
    }
    let seconds = t0.elapsed().as_secs_f64();
    let rounded = round_f64(seconds * 1000.0) as f64 / 1000.0;
    Ok(obj(vec![
        ("created", Value::Long(now_secs())),
        ("model", Value::Str(model_id.to_string())),
        ("data", Value::Array(data)),
        (
            "usage",
            obj(vec![
                ("videos", Value::Long(i64::from(n))),
                ("frames", Value::Long(i64::from(n) * i64::from(frames))),
                ("steps", Value::Long(i64::from(steps))),
            ]),
        ),
        (
            "timing",
            obj(vec![
                ("seconds", Value::Double(rounded)),
                ("text_s", Value::Double(text_ns as f64 / 1e9)),
                ("unet_s", Value::Double(unet_ns as f64 / 1e9)),
                ("vae_s", Value::Double(vae_ns as f64 / 1e9)),
                ("encode_s", Value::Double(encode_ns as f64 / 1e9)),
            ]),
        ),
    ]))
}

/// `POST /v1/videos/encode`: pictures in, a video file out.
pub fn encode(
    model_id: &str,
    body: &IndexMap<String, Value>,
    store: &mut VideoStore,
    base_url: &str,
    cfg: &Config,
) -> std::result::Result<Value, ApiException> {
    let Some(Value::Array(list)) = body.get("frames") else {
        return Err(ApiException::invalid(
            "frames must be a non-empty list of base64 pictures",
        ));
    };
    if list.is_empty() {
        return Err(ApiException::invalid(
            "frames must be a non-empty list of base64 pictures",
        ));
    }
    if list.len() > 256 {
        return Err(ApiException::invalid("at most 256 frames"));
    }
    let fps = num(body, "fps", 8.0)?;
    if !(fps > 0.0 && fps <= 60.0) {
        return Err(ApiException::invalid("fps must be above 0 and at most 60"));
    }
    let format = bstr(body, "response_format", "b64_json");
    if format != "b64_json" && format != "url" {
        return Err(ApiException::invalid("response_format must be b64_json or url"));
    }
    let out = output_format(body, cfg)?;
    let mut frames: Vec<Image> = Vec::new();
    for o in list {
        let bytes = decode_field(Some(o), "frames")?;
        let Some(bytes) = bytes else {
            return Err(ApiException::invalid("frames contains an empty entry"));
        };
        frames.push(imaging::decode(&bytes).map_err(|e| ApiException::invalid(e.to_string()))?);
    }
    let f0w = frames[0].width;
    let f0h = frames[0].height;
    for i in 0..frames.len() {
        if frames[i].width != f0w || frames[i].height != f0h {
            let resized = imaging::resize_image(&frames[i], f0w, f0h)
                .map_err(|e| ApiException::invalid(e.to_string()))?;
            frames[i] = resized;
        }
    }
    if f0w > 4096 || f0h > 4096 {
        return Err(ApiException::invalid(
            "frames larger than 4096 pixels on a side are not supported",
        ));
    }
    let t0 = Instant::now();
    let item = file(&frames, fps, out, cfg, &format, store, base_url)?;
    let seconds = round_f64(t0.elapsed().as_nanos() as f64 / 1e6) as f64 / 1000.0;
    Ok(obj(vec![
        ("created", Value::Long(now_secs())),
        ("model", Value::Str(model_id.to_string())),
        ("data", Value::Array(vec![item])),
        (
            "timing",
            obj(vec![("seconds", Value::Double(seconds))]),
        ),
    ]))
}

// ------------------------------------------------------------------ helpers

#[allow(clippy::too_many_arguments)]
fn file(
    clip: &[Image],
    fps: f64,
    out: Format,
    cfg: &Config,
    response_format: &str,
    store: &mut VideoStore,
    base_url: &str,
) -> std::result::Result<Value, ApiException> {
    let bytes = match video_encoder::encode(clip, fps, out, cfg.ffmpeg.as_deref()) {
        Ok(b) => b,
        Err(Error::InvalidArgument(m)) => return Err(ApiException::invalid(m)),
        Err(e) => {
            return Err(ApiException::new(
                500,
                None,
                format!("could not write the {} file: {e}", out.ext()),
            ));
        }
    };
    let f0 = &clip[0];
    let mut item: IndexMap<String, Value> = IndexMap::new();
    if response_format == "url" {
        let id = store.put(&bytes, out);
        item.insert(
            "url".to_string(),
            Value::Str(format!("{base_url}/v1/videos/files/{id}.{}", out.ext())),
        );
    } else {
        item.insert("b64_json".to_string(), Value::Str(base64_encode(&bytes)));
    }
    item.insert("format".to_string(), Value::Str(out.ext().to_string()));
    item.insert("mime_type".to_string(), Value::Str(out.mime().to_string()));
    item.insert("width".to_string(), Value::Long(f0.width as i64));
    item.insert("height".to_string(), Value::Long(f0.height as i64));
    item.insert("frames".to_string(), Value::Long(clip.len() as i64));
    item.insert("fps".to_string(), Value::Double(fps));
    let duration = round_f64(clip.len() as f64 / fps * 1000.0) as f64 / 1000.0;
    item.insert("duration".to_string(), Value::Double(duration));
    item.insert("bytes".to_string(), Value::Long(bytes.len() as i64));
    Ok(Value::Object(item))
}

fn output_format(
    body: &IndexMap<String, Value>,
    cfg: &Config,
) -> std::result::Result<Format, ApiException> {
    let f = bstr(
        body,
        if body.contains_key("output_format") { "output_format" } else { "format" },
        &cfg.default_format,
    );
    let out = Format::parse(Some(&f), cfg.ffmpeg_available())
        .map_err(|e| ApiException::invalid(e.to_string()))?;
    if out == Format::Mp4 && !cfg.ffmpeg_available() {
        return Err(ApiException::invalid(
            "mp4 output needs ffmpeg on the server (video.ffmpeg); use webp or gif",
        ));
    }
    Ok(out)
}

fn frame_format(
    body: &IndexMap<String, Value>,
) -> std::result::Result<Option<&'static str>, ApiException> {
    let Some(v) = body.get("include_frames") else { return Ok(None) };
    match v {
        Value::Null | Value::Bool(false) => Ok(None),
        Value::Str(s) if s == "false" || s.is_empty() => Ok(None),
        Value::Bool(true) => Ok(Some("jpeg")),
        other => {
            let s = match other {
                Value::Str(s) => s.clone(),
                Value::Long(n) => n.to_string(),
                Value::Double(d) => jllm_base::javafmt::double_to_string(*d),
                Value::Float(f) => jllm_base::javafmt::float_to_string(*f),
                _ => {
                    return Err(ApiException::invalid(
                        "include_frames must be png, jpeg or false",
                    ))
                }
            };
            match s.to_lowercase().as_str() {
                "png" => Ok(Some("png")),
                "jpeg" | "jpg" => Ok(Some("jpeg")),
                _ => Err(ApiException::invalid(
                    "include_frames must be png, jpeg or false",
                )),
            }
        }
    }
}

fn frame_images(clip: &[Image], format: &str) -> std::result::Result<Vec<Value>, ApiException> {
    let mut out = Vec::with_capacity(clip.len());
    for f in clip {
        let b = if format == "png" {
            imaging::png(f)
        } else {
            imaging::jpeg(f, 0.92f32).map_err(|e| {
                ApiException::new(
                    500,
                    Some("server_error".to_string()),
                    format!("could not encode frame images: {e}"),
                )
            })?
        };
        out.push(Value::Str(base64_encode(&b)));
    }
    Ok(out)
}

/// A picture field given as base64 or a data URL (not as a URL: the server does not fetch anything on a
/// client's behalf).
fn decode_field(
    v: Option<&Value>,
    name: &str,
) -> std::result::Result<Option<Vec<u8>>, ApiException> {
    let Some(v) = v else { return Ok(None) };
    if v.is_null() {
        return Ok(None);
    }
    let Value::Str(s) = v else {
        return Err(ApiException::invalid(format!(
            "{name} entries must be base64 strings or data URLs"
        )));
    };
    if javastr::is_blank(s) {
        return Ok(None);
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        return Err(ApiException::invalid(format!(
            "{name} as a URL is not supported: send the pictures as base64 or data URLs"
        )));
    }
    let comma = s.find(',');
    let b64 = match comma {
        Some(c) if s.starts_with("data:") => &s[c + 1..],
        _ => s.as_str(),
    };
    mime_base64(javastr::strip(b64))
        .map(Some)
        .map_err(|_| ApiException::invalid(format!("{name} is not valid base64")))
}
