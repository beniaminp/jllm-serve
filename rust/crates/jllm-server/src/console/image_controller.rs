//! Port of `web/images/ImageGenerationController.java`: `POST /v1/images/generations`, `POST /v1/images/edits`
//! (JSON or multipart) and `GET /v1/images/files/<id>.png` on top of the D4 `ImageApi`, `ImagePipeline` and
//! `ImageStore` in `jllm-media`.
#![forbid(unsafe_code)]

use super::chat_support;
use super::media_http::{base_url, error_event, SseState};
use super::routes::{percent_decode, query_pairs};
use super::ConsoleState;
use crate::handler::HandlerError;
use crate::multipart;
use crate::request::{CancelFlag, Request};
use crate::response::Response;
use indexmap::IndexMap;
use jllm_base::javafmt::{parse_double, parse_long};
use jllm_base::{json, Value};
use jllm_media::diffusion::image_api;
use std::io;
use std::sync::Arc;

use super::image_service::ImageLoaded;

/// Handles the console's image routes; `Ok(true)` when the path was one of ours.
pub fn handle(state: &ConsoleState, req: &Request, res: &mut Response) -> Result<bool, HandlerError> {
    let path = req.path.as_str();
    if let Some(rest) = path.strip_prefix("/v1/images/files/") {
        if req.method != "GET" {
            chat_support::send_error(res, 405, "use GET", "invalid_request_error", None)?;
            return Ok(true);
        }
        let name = percent_decode(rest, false);
        let id = name.strip_suffix(".png").unwrap_or(&name).to_string();
        let png = state.models.images().store().lock().unwrap_or_else(|e| e.into_inner()).get(&id);
        match png {
            None => chat_support::send_error(
                res,
                404,
                "no such image (it may have been evicted)",
                "invalid_request_error",
                Some("not_found"),
            )?,
            Some(png) => {
                res.header("Cache-Control", "private, max-age=3600")
                    .send(200, "image/png", &png)?;
            }
        }
        return Ok(true);
    }
    let edit = match path {
        "/v1/images/generations" => false,
        "/v1/images/edits" => true,
        _ => return Ok(false),
    };
    if req.method != "POST" {
        chat_support::send_error(res, 405, "use POST", "invalid_request_error", None)?;
        return Ok(true);
    }

    let mut body: IndexMap<String, Value> = IndexMap::new();
    let mut image: Option<Vec<u8>> = None;
    let mut mask: Option<Vec<u8>> = None;
    let ct = req.header("content-type");
    if ct.is_some_and(|c| c.to_lowercase().starts_with("multipart/form-data")) {
        let max_file = state
            .settings
            .current()
            .get_long("vision.max-image-bytes")
            .unwrap_or(33_554_432);
        let parts = match multipart::parse(ct.unwrap_or(""), &req.body) {
            Ok(p) => p,
            Err(e) => {
                chat_support::send_error(res, 400, &format!("invalid request body: {e}"), "invalid_request_error", None)?;
                return Ok(true);
            }
        };
        for p in parts {
            let name = p.name.strip_suffix("[]").unwrap_or(&p.name).to_string();
            let is_file = p.filename.is_some();
            let limit = if is_file { max_file } else { 1 << 20 };
            if p.data.len() as i64 > limit {
                let msg = if is_file {
                    format!("the file \"{name}\" is larger than the limit of {limit} bytes (vision.max-image-bytes)")
                } else {
                    format!("the field \"{name}\" is larger than {limit} bytes")
                };
                chat_support::send_error(res, 413, &msg, "invalid_request_error", None)?;
                return Ok(true);
            }
            if is_file {
                if name == "image" && image.is_none() {
                    image = Some(p.data);
                } else if name == "mask" && mask.is_none() {
                    mask = Some(p.data);
                }
            } else {
                body.insert(name.clone(), field(&name, &p.text()));
            }
        }
        // Text fields a container exposes as parameters (the query string).
        for (k, v) in query_pairs(req) {
            if !body.contains_key(&k) {
                body.insert(k.clone(), field(&k, &v));
            }
        }
    } else if chat_support::is_json(ct) {
        match json::parse_object(&req.body_text()) {
            Ok(b) => body = b,
            Err(e) => {
                chat_support::send_error(res, 400, &format!("invalid request body: {e}"), "invalid_request_error", None)?;
                return Ok(true);
            }
        }
    } else {
        chat_support::send_error(
            res,
            415,
            "Content-Type must be application/json or multipart/form-data",
            "invalid_request_error",
            None,
        )?;
        return Ok(true);
    }

    let model_name = match body.get("model") {
        Some(Value::Str(s)) => Some(s.as_str()),
        _ => None,
    };
    let model = match state.models.images().resolve(model_name) {
        Ok(m) => m,
        Err(e) => {
            chat_support::send_error(res, 404, e.message(), "invalid_request_error", Some("model_not_found"))?;
            return Ok(true);
        }
    };
    let base = base_url(req);
    let stream = matches!(body.get("stream"), Some(Value::Bool(true)));
    let mut sse = SseState::new();
    let lease = match model.lease() {
        Ok(l) => l,
        Err(e) => {
            fail(res, &mut sse, 503, e.message(), "server_error", Some("model_unavailable"))?;
            return Ok(true);
        }
    };
    let cancel = req.cancel.clone();
    let result = {
        let mut store = state.models.images().store().lock().unwrap_or_else(|e| e.into_inner());
        let mut pipe_guard = model.pipeline().lock().unwrap_or_else(|e| e.into_inner());
        let Some(pipe) = pipe_guard.as_mut() else {
            drop(pipe_guard);
            drop(store);
            drop(lease);
            fail(
                res,
                &mut sse,
                503,
                &format!("model {} is being unloaded", model.id()),
                "server_error",
                Some("model_unavailable"),
            )?;
            return Ok(true);
        };
        if stream {
            let mut ev = StreamEvents {
                res,
                state: &mut sse,
                cancel: &cancel,
                model: model.clone(),
            };
            image_api::run(
                pipe,
                model.id(),
                &body,
                image.as_deref(),
                mask.as_deref(),
                edit,
                &mut store,
                &base,
                Some(&mut ev),
            )
        } else {
            let mut ev = NullEvents { cancel: &cancel, model: model.clone() };
            image_api::run(
                pipe,
                model.id(),
                &body,
                image.as_deref(),
                mask.as_deref(),
                edit,
                &mut store,
                &base,
                Some(&mut ev),
            )
        }
    };
    drop(lease);

    match result {
        Ok(out) => {
            let n = out.get("data").and_then(Value::as_array).map_or(0, Vec::len);
            model.count_images(n);
            if !stream {
                chat_support::send(res, 200, &json::write(&out))?;
            } else {
                let done = Value::obj([
                    ("type", Value::Str("image_generation.done".into())),
                    ("usage", out.get("usage").cloned().unwrap_or(Value::Null)),
                    ("timing", out.get("timing").cloned().unwrap_or(Value::Null)),
                    ("model", Value::Str(model.id().to_string())),
                ]);
                sse.event(res, &done)?;
                sse.raw(res, "data: [DONE]\n\n")?;
            }
        }
        Err(e) => {
            let status = e.status.clamp(0, u16::MAX as i32) as u16;
            let kind = if e.status == 400 { "invalid_request_error" } else { "server_error" };
            fail(res, &mut sse, status, &e.message, kind, e.code.as_deref())?;
        }
    }
    Ok(true)
}

fn fail(
    res: &mut Response,
    sse: &mut SseState,
    status: u16,
    message: &str,
    kind: &str,
    code: Option<&str>,
) -> io::Result<()> {
    if sse.started {
        sse.event(res, &error_event(message, kind))?;
        sse.raw(res, "data: [DONE]\n\n")?;
    } else {
        chat_support::send_error(res, status, message, kind, code)?;
    }
    Ok(())
}

struct NullEvents<'a> {
    cancel: &'a CancelFlag,
    model: Arc<ImageLoaded>,
}

impl image_api::Events for NullEvents<'_> {
    fn send(&mut self, _event: &Value) -> jllm_base::Result<()> {
        Ok(())
    }
    fn cancelled(&self) -> bool {
        self.cancel.is_set() || self.model.closing()
    }
}

struct StreamEvents<'a, 'b> {
    res: &'a mut Response,
    state: &'a mut SseState,
    cancel: &'b CancelFlag,
    model: Arc<ImageLoaded>,
}

impl image_api::Events for StreamEvents<'_, '_> {
    fn send(&mut self, event: &Value) -> jllm_base::Result<()> {
        self.state.event(self.res, event).map_err(jllm_base::Error::from)
    }
    fn cancelled(&self) -> bool {
        self.state.failed || self.cancel.is_set() || self.model.closing()
    }
}

/// Multipart text fields arrive as strings: numbers and booleans become what the JSON form carries.
fn field(name: &str, text: &str) -> Value {
    let t = chat_support::strip_java(text);
    let parsed = match name {
        "n" | "steps" | "seed" | "clip_skip" | "partial_images" => parse_long(t).map(Value::Long),
        "guidance" | "guidance_scale" | "strength" => parse_double(t).map(Value::Double),
        "stream" | "preview" => {
            return Value::Bool(t.eq_ignore_ascii_case("true") || t == "1");
        }
        _ => None,
    };
    parsed.unwrap_or_else(|| Value::Str(text.to_string()))
}
