//! Port of `web/video/VideoGenerationController.java`: `POST /v1/videos/generations`, `POST /v1/videos/encode`
//! and `GET /v1/videos/files/<id>.<ext>` on top of the D6 `VideoApi`, `VideoPipeline` and `VideoStore`.
#![forbid(unsafe_code)]

use super::chat_support;
use super::media_http::{base_url, error_event, SseState};
use super::routes::percent_decode;
use super::ConsoleState;
use super::video_service::VideoLoaded;
use crate::handler::HandlerError;
use crate::request::{CancelFlag, Request};
use crate::response::Response;
use indexmap::IndexMap;
use jllm_base::{json, Value};
use jllm_media::diffusion::video_api;
use std::io;
use std::sync::Arc;

pub fn handle(state: &ConsoleState, req: &Request, res: &mut Response) -> Result<bool, HandlerError> {
    let path = req.path.as_str();
    if let Some(rest) = path.strip_prefix("/v1/videos/files/") {
        if req.method != "GET" {
            chat_support::send_error(res, 405, "use GET", "invalid_request_error", None)?;
            return Ok(true);
        }
        let name = percent_decode(rest, false);
        let id = match name.rfind('.') {
            Some(dot) => name[..dot].to_string(),
            None => name,
        };
        let clip = state.models.videos().store().lock().unwrap_or_else(|e| e.into_inner()).get(&id);
        match clip {
            None => chat_support::send_error(
                res,
                404,
                "no such video (it may have been evicted)",
                "invalid_request_error",
                Some("not_found"),
            )?,
            Some(clip) => {
                res.header("Cache-Control", "private, max-age=3600")
                    .send(200, &clip.mime, &clip.data)?;
            }
        }
        return Ok(true);
    }
    let encode = match path {
        "/v1/videos/generations" => false,
        "/v1/videos/encode" => true,
        _ => return Ok(false),
    };
    if req.method != "POST" {
        chat_support::send_error(res, 405, "use POST", "invalid_request_error", None)?;
        return Ok(true);
    }
    let s = state.settings.current();
    if !s.get_bool("video.enabled").unwrap_or(true) {
        chat_support::send_error(
            res,
            404,
            "video generation is switched off (video.enabled=false)",
            "invalid_request_error",
            Some("disabled"),
        )?;
        return Ok(true);
    }
    let ct = req.header("content-type");
    if !chat_support::is_json(ct) {
        chat_support::send_error(res, 415, "Content-Type must be application/json", "invalid_request_error", None)?;
        return Ok(true);
    }
    let body: IndexMap<String, Value> = match json::parse_object(&req.body_text()) {
        Ok(b) => b,
        Err(e) => {
            chat_support::send_error(res, 400, &format!("invalid request body: {e}"), "invalid_request_error", None)?;
            return Ok(true);
        }
    };
    let cfg = state
        .models
        .videos()
        .config(s.get("video.ffmpeg").ok(), s.get("video.format").ok());
    let base = base_url(req);
    if encode {
        let mut store = state.models.videos().store().lock().unwrap_or_else(|e| e.into_inner());
        match video_api::encode("jllm-video-encoder", &body, &mut store, &base, &cfg) {
            Ok(out) => {
                chat_support::send(res, 200, &json::write(&out))?;
            }
            Err(e) => {
                let kind = if e.status == 400 { "invalid_request_error" } else { "server_error" };
                chat_support::send_error(
                    res,
                    e.status.clamp(0, u16::MAX as i32) as u16,
                    &e.message,
                    kind,
                    e.code.as_deref(),
                )?;
            }
        }
        return Ok(true);
    }
    let model_name = match body.get("model") {
        Some(Value::Str(s)) => Some(s.as_str()),
        _ => None,
    };
    let model = match state.models.videos().resolve(model_name) {
        Ok(m) => m,
        Err(e) => {
            chat_support::send_error(res, 404, e.message(), "invalid_request_error", Some("model_not_found"))?;
            return Ok(true);
        }
    };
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
        let mut store = state.models.videos().store().lock().unwrap_or_else(|e| e.into_inner());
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
            video_api::generate(pipe, model.id(), &body, &mut store, &base, Some(&mut ev), &cfg)
        } else {
            let mut ev = NullEvents { cancel: &cancel, model: model.clone() };
            video_api::generate(pipe, model.id(), &body, &mut store, &base, Some(&mut ev), &cfg)
        }
    };
    drop(lease);
    match result {
        Ok(out) => {
            let n = out.get("data").and_then(Value::as_array).map_or(0, Vec::len);
            model.count_videos(n);
            if !stream {
                chat_support::send(res, 200, &json::write(&out))?;
            } else {
                let done = Value::obj([
                    ("type", Value::Str("video_generation.done".into())),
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
    model: Arc<VideoLoaded>,
}

impl image_events::Events for NullEvents<'_> {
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
    model: Arc<VideoLoaded>,
}

impl image_events::Events for StreamEvents<'_, '_> {
    fn send(&mut self, event: &Value) -> jllm_base::Result<()> {
        self.state.event(self.res, event).map_err(jllm_base::Error::from)
    }
    fn cancelled(&self) -> bool {
        self.state.failed || self.cancel.is_set() || self.model.closing()
    }
}

use jllm_media::diffusion::image_api as image_events;
