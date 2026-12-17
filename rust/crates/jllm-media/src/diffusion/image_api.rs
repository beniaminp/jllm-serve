//! Port of `diffusion/ImageApi.java`: the OpenAI-compatible image endpoints on top of an [`ImagePipeline`],
//! independent of the HTTP server (the engine's own server and the web console both call it).
//!
//! * `POST /v1/images/generations`: `prompt`, `n`, `size`, `response_format`, extras `negative_prompt`, `steps`,
//!   `guidance`/`guidance_scale`, `seed`, `scheduler`, `clip_skip`, image-to-image `image` + `strength`, `upscale`;
//! * `POST /v1/images/edits`: `image`, optional `mask` (white / transparent = repaint), `prompt` and the same options;
//! * `"stream": true`: server-sent events `image_generation.progress`, `image_generation.partial_image` and
//!   `image_generation.completed`, then `[DONE]` (the HTTP layer writes the frames).
//!
//! Image `k` of a request is generated with seed `seed + k`; the seeds used are returned.

#![forbid(unsafe_code)]

use std::cell::Cell;
use std::io::Read;
use std::rc::Rc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use indexmap::IndexMap;
use jllm_base::javafmt::{parse_double, parse_int};
use jllm_base::{Result, Value};

use super::image_pipeline::{ImagePipeline, Listener, PipelineError, Request};
use super::image_store::ImageStore;
use super::imaging::{self, Image};
use super::scheduler::Kind as SchedulerKind;
use crate::javamath::round_f64;
use crate::javastr;
use crate::vision::image_decoder::mime_base64;

/// A request the client got wrong: becomes an HTTP 400 (or the given status). Java `ImageApi.ApiException`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ApiException {
    pub status: i32,
    pub code: Option<String>,
    pub message: String,
}

impl ApiException {
    pub fn new(status: i32, code: Option<String>, message: impl Into<String>) -> ApiException {
        ApiException { status, code, message: message.into() }
    }

    pub fn invalid(message: impl Into<String>) -> ApiException {
        ApiException { status: 400, code: None, message: message.into() }
    }
}

impl std::fmt::Display for ApiException {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for ApiException {}

/// Where progress events of a streaming request go.
pub trait Events {
    fn send(&mut self, event: &Value) -> Result<()>;
    /// True once the client has gone away.
    fn cancelled(&self) -> bool;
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

fn dbl(body: &IndexMap<String, Value>, key: &str, def: f64) -> std::result::Result<f64, ApiException> {
    num(body, key, def)
}

/// An image field given as base64 or a data URL (not as a URL: the server does not fetch anything on a client's
/// behalf).
fn decode_field(body: &IndexMap<String, Value>, name: &str) -> std::result::Result<Option<Vec<u8>>, ApiException> {
    decode_value(body.get(name), name)
}

fn decode_value(v: Option<&Value>, name: &str) -> std::result::Result<Option<Vec<u8>>, ApiException> {
    let Some(v) = v else { return Ok(None) };
    if v.is_null() {
        return Ok(None);
    }
    if let Value::Array(l) = v {
        // the SDKs may send a list of images; the first one counts
        return if l.is_empty() { Ok(None) } else { decode_value(l.first(), name) };
    }
    let Value::Str(s) = v else {
        return Err(ApiException::invalid(format!(
            "{name} must be a base64 string or data URL"
        )));
    };
    if javastr::is_blank(s) {
        return Ok(None);
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        return Err(ApiException::invalid(format!(
            "{name} as a URL is not supported: send the picture as base64, a data URL or a multipart file"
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

struct ApiListener<'e, 'ev> {
    events: Option<&'e mut (dyn Events + 'ev)>,
    stream: bool,
    previews: bool,
    gone: Rc<Cell<bool>>,
}

impl Listener for ApiListener<'_, '_> {
    fn progress(&mut self, image_index: usize, step: usize, total: usize, preview: Option<&Image>) {
        if !self.stream || self.gone.get() {
            return;
        }
        let Some(events) = self.events.as_deref_mut() else { return };
        let ev = obj(vec![
            ("type", Value::Str("image_generation.progress".into())),
            ("image", Value::Long(image_index as i64)),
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
                ("type", Value::Str("image_generation.partial_image".into())),
                ("image", Value::Long(image_index as i64)),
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

    fn wants_preview(&self) -> bool {
        self.previews
    }

    fn cancelled(&self) -> bool {
        self.gone.get() || self.events.as_ref().is_some_and(|e| e.cancelled())
    }
}

/// Runs one generation or edit request.
///
/// `body` is the JSON fields (for a multipart request: the text fields); `image` / `mask` are uploaded bytes
/// (otherwise `body.image` / `body.mask` may carry base64 or a data URL); `edit` is `/v1/images/edits` (an input
/// image is required); `store` keeps images for `response_format: "url"` under `base_url`; `events` is the
/// progress sink for `"stream": true`. Returns the response object.
#[allow(clippy::too_many_arguments)]
pub fn run<'ev>(
    pipe: &mut ImagePipeline,
    model_id: &str,
    body: &IndexMap<String, Value>,
    image: Option<&[u8]>,
    mask: Option<&[u8]>,
    edit: bool,
    store: &mut ImageStore,
    base_url: &str,
    mut events: Option<&mut (dyn Events + 'ev)>,
) -> std::result::Result<Value, ApiException> {
    let prompt = bstr(body, "prompt", "");
    if javastr::is_blank(&prompt) && !edit {
        return Err(ApiException::invalid("prompt is required"));
    }
    let n = num(body, "n", 1.0)? as i32;
    if !(1..=10).contains(&n) {
        return Err(ApiException::invalid("n must be 1 to 10"));
    }
    let format = bstr(body, "response_format", "b64_json");
    if format != "b64_json" && format != "url" {
        return Err(ApiException::invalid("response_format must be b64_json or url"));
    }
    let mut init: Option<Image> = None;
    let mut mask_px: Option<Vec<f32>> = None;
    let mut mask_w = 0usize;
    let mut mask_h = 0usize;
    if let Some(bytes) = image {
        init = Some(imaging::decode(bytes).map_err(|e| ApiException::invalid(e.to_string()))?);
    } else if let Some(bytes) = decode_field(body, "image")? {
        init = Some(imaging::decode(&bytes).map_err(|e| ApiException::invalid(e.to_string()))?);
    }
    if let Some(bytes) = mask {
        let (m, w, h) = imaging::decode_mask(bytes).map_err(|e| ApiException::invalid(e.to_string()))?;
        mask_px = Some(m);
        mask_w = w;
        mask_h = h;
    } else if let Some(bytes) = decode_field(body, "mask")? {
        let (m, w, h) = imaging::decode_mask(&bytes).map_err(|e| ApiException::invalid(e.to_string()))?;
        mask_px = Some(m);
        mask_w = w;
        mask_h = h;
    }
    if edit && init.is_none() {
        return Err(ApiException::invalid("image is required"));
    }
    if mask_px.is_some() && init.is_none() {
        return Err(ApiException::invalid("a mask needs an image"));
    }
    let mult = pipe.size_multiple() as i32;
    let size = bstr(body, "size", "auto");
    let upscale = num(body, "upscale", 1.0)?;
    let (w, h): (i32, i32);
    if upscale > 1.0 {
        // upscaling: the picture enlarged (bicubic) and redrawn at a low strength adds the detail
        let Some(init_img) = &init else {
            return Err(ApiException::invalid("upscale needs an image"));
        };
        if upscale > 4.0 {
            return Err(ApiException::invalid("upscale must be 1 to 4"));
        }
        let rw = round_f64(init_img.width as f64 * upscale / mult as f64) as i32;
        let rh = round_f64(init_img.height as f64 * upscale / mult as f64) as i32;
        w = mult.max(rw.wrapping_mul(mult));
        h = mult.max(rh.wrapping_mul(mult));
    } else if size == "auto" || javastr::is_blank(&size) {
        if let Some(init_img) = &init {
            // the input picture's size, rounded down to what the network can take, within 1024 on a side
            let longest = init_img.width.max(init_img.height) as f64;
            let f = 1.0f64.min(1024.0 / longest);
            let iw = (init_img.width as f64 * f) as i32;
            let ih = (init_img.height as f64 * f) as i32;
            w = mult.max((iw / mult).wrapping_mul(mult));
            h = mult.max((ih / mult).wrapping_mul(mult));
        } else {
            w = pipe.defaults.size as i32;
            h = pipe.defaults.size as i32;
        }
    } else {
        let lower = size.to_lowercase();
        let mut parts = lower.split('x');
        let p0 = parts.next();
        let p1 = parts.next();
        let parsed = match (p0, p1) {
            (Some(a), Some(b)) => {
                parse_int(javastr::trim(a)).zip(parse_int(javastr::trim(b)))
            }
            _ => None,
        };
        let Some((pw, ph)) = parsed else {
            return Err(ApiException::invalid("size must look like 512x512"));
        };
        w = pw;
        h = ph;
    }
    if w % mult != 0 || h % mult != 0 || w < mult || h < mult {
        return Err(ApiException::invalid(format!(
            "size must be a multiple of {mult} on both sides for this model, got {w}x{h}"
        )));
    }
    let steps = num(body, "steps", pipe.defaults.steps as f64)? as i32;
    let guidance_key = if body.contains_key("guidance") { "guidance" } else { "guidance_scale" };
    let guidance = dbl(body, guidance_key, pipe.defaults.guidance)?;
    let seed = if body.get("seed").is_some_and(|v| !v.is_null()) {
        num(body, "seed", 0.0)? as i64
    } else {
        random_seed()
    };
    let scheduler = bstr(body, "scheduler", &pipe.defaults.scheduler);
    let clip_skip = num(body, "clip_skip", 0.0)? as i32;
    let strength = dbl(
        body,
        "strength",
        if mask_px.is_some() {
            1.0
        } else if upscale > 1.0 {
            0.35
        } else {
            0.8
        },
    )?;
    let negative = bstr(body, "negative_prompt", "");
    SchedulerKind::parse(&scheduler)
        .map_err(|e| ApiException::invalid(e.to_string()))?;
    let stream = events.is_some() && bbool(body, "stream", false);
    let previews = stream
        && bbool(body, "preview", true)
        && num(body, "partial_images", 1.0)? > 0.0;
    let req = Request {
        prompt: prompt.clone(),
        negative_prompt: negative,
        width: w as usize,
        height: h as usize,
        steps,
        guidance,
        seed,
        scheduler,
        clip_skip: clip_skip.max(0) as usize,
        init,
        mask: mask_px,
        mask_width: mask_w,
        mask_height: mask_h,
        strength,
    };
    let t0 = Instant::now();
    let gone = Rc::new(Cell::new(false));
    let images_result = {
        let reborrow: Option<&mut (dyn Events + 'ev)> = match events.as_mut() {
            Some(e) => Some(&mut **e),
            None => None,
        };
        let mut listener = ApiListener {
            events: reborrow,
            stream,
            previews,
            gone: gone.clone(),
        };
        pipe.generate(&req, n as usize, Some(&mut listener))
    };
    let images = match images_result {
        Ok(v) => v,
        Err(PipelineError::Cancelled) => {
            return Ok(obj(vec![
                ("created", Value::Long(now_secs())),
                ("model", Value::Str(model_id.to_string())),
                ("data", Value::Array(Vec::new())),
                ("cancelled", Value::Bool(true)),
            ]));
        }
        Err(PipelineError::Invalid(m)) => return Err(ApiException::invalid(m)),
        Err(PipelineError::Image(e)) => {
            return Err(ApiException::new(
                500,
                Some("server_error".to_string()),
                format!("image generation failed: {e}"),
            ));
        }
    };
    let mut data: Vec<Value> = Vec::new();
    for (i, img) in images.iter().enumerate() {
        let png = imaging::png(img);
        let mut item = if format == "url" {
            let id = store.put(&png);
            obj(vec![(
                "url",
                Value::Str(format!("{base_url}/v1/images/files/{id}.png")),
            )])
        } else {
            obj(vec![("b64_json", Value::Str(base64_encode(&png)))])
        };
        if let Value::Object(m) = &mut item {
            m.insert("seed".to_string(), Value::Long(seed.wrapping_add(i as i64)));
            m.insert("width".to_string(), Value::Long(img.width as i64));
            m.insert("height".to_string(), Value::Long(img.height as i64));
            if !javastr::is_blank(&prompt) {
                m.insert("revised_prompt".to_string(), Value::Str(prompt.clone()));
            }
        }
        data.push(item.clone());
        if stream && !gone.get() {
            let mut ev = IndexMap::new();
            ev.insert("type".to_string(), Value::Str("image_generation.completed".into()));
            ev.insert("image".to_string(), Value::Long(i as i64));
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
                ("images", Value::Long(images.len() as i64)),
                ("steps", Value::Long(i64::from(req.steps))),
            ]),
        ),
        (
            "timing",
            obj(vec![
                ("seconds", Value::Double(rounded)),
                ("text_s", Value::Double(pipe.text_ns as f64 / 1e9)),
                ("unet_s", Value::Double(pipe.unet_ns as f64 / 1e9)),
                ("vae_s", Value::Double(pipe.vae_ns as f64 / 1e9)),
            ]),
        ),
    ]))
}

