//! The console's HTTP routes: `/api/*` management endpoints (W1/W2), `/v1/models`, the W3–W5 controllers' routes
//! (`/api/chat`, `/api/tools*`, `/api/images`, integrations) and explicit `Unsupported(...)` stubs for endpoints
//! owned by W6, plus the static console files.
#![forbid(unsafe_code)]

use super::api_key;
use super::error::ConsoleError;
use super::job::JobState;
use super::kv_store::{KvStoreView, SavedView};
use super::loaded_model::LoadedModel;
use super::log_buffer::LogBuffer;
use super::model_manager::{DownloadRequest, LoadRequest, LocalModel, RepoFileView, RepoInfo};
use super::settings_service::View as SettingsView;
use super::static_assets;
use super::tools::{General, GeneralInput};
use super::ConsoleState;
use crate::request::Request;
use crate::response::{error_json, Response};
use indexmap::IndexMap;
use jllm_base::javafmt;
use jllm_base::{Error as BaseError, Value, json};
use std::io;

pub(crate) fn percent_decode(s: &str, plus_space: bool) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'%' && i + 2 < bytes.len() {
            let hex = |c: u8| -> Option<u8> {
                match c {
                    b'0'..=b'9' => Some(c - b'0'),
                    b'a'..=b'f' => Some(c - b'a' + 10),
                    b'A'..=b'F' => Some(c - b'A' + 10),
                    _ => None,
                }
            };
            if let (Some(h), Some(l)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push(h * 16 + l);
                i += 3;
                continue;
            }
        }
        out.push(if plus_space && b == b'+' { b' ' } else { b });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub(crate) fn query_pairs(req: &Request) -> Vec<(String, String)> {
    let Some(q) = &req.query else { return Vec::new() };
    q.split('&')
        .filter(|p| !p.is_empty())
        .map(|p| match p.find('=') {
            Some(eq) => (percent_decode(&p[..eq], true), percent_decode(&p[eq + 1..], true)),
            None => (percent_decode(p, true), String::new()),
        })
        .collect()
}

pub(crate) fn query_get(req: &Request, name: &str) -> Option<String> {
    query_pairs(req).into_iter().find(|(k, _)| k == name).map(|(_, v)| v)
}

fn send_json(res: &mut Response, status: u16, value: &Value) -> io::Result<()> {
    res.send_str(status, "application/json", &json::write(value))
}

fn send_error(res: &mut Response, e: &ConsoleError) -> io::Result<()> {
    let body = Value::obj([("error", Value::Str(e.message().to_string()))]);
    send_json(res, e.status(), &body)
}

fn send_unsupported(res: &mut Response, what: &str, wp: &str) -> io::Result<()> {
    let msg = format!("Unsupported({what} — WP {wp})");
    send_error(res, &ConsoleError::unsupported(msg))
}

fn openai_error(msg: &str, kind: &str, code: Option<&str>) -> Value {
    let mut e = vec![("message", Value::Str(msg.to_string())), ("type", Value::Str(kind.to_string()))];
    if let Some(c) = code {
        e.push(("code", Value::Str(c.to_string())));
    }
    Value::obj([("error", Value::obj(e))])
}

fn send_openai_error(res: &mut Response, status: u16, msg: &str, kind: &str, code: Option<&str>) -> io::Result<()> {
    send_json(res, status, &openai_error(msg, kind, code))
}

fn parse_body_object(req: &Request) -> Result<IndexMap<String, Value>, ConsoleError> {
    let text = req.body_text();
    json::parse_object(&text).map_err(|e| match e {
        BaseError::Json(m) | BaseError::InvalidArgument(m) => ConsoleError::bad_request(format!("invalid JSON: {m}")),
        other => ConsoleError::bad_request(format!("invalid JSON: {other}")),
    })
}

fn deep_copy_object(m: &IndexMap<String, Value>) -> IndexMap<String, Value> {
    m.iter()
        .map(|(k, v)| {
            let copied = match v {
                Value::Object(mm) => Value::Object(deep_copy_object(mm)),
                Value::Array(l) => Value::Array(l.clone()),
                other => other.clone(),
            };
            (k.clone(), copied)
        })
        .collect()
}

fn str_field(o: &IndexMap<String, Value>, key: &str) -> Option<String> {
    o.get(key).and_then(Value::as_str).map(str::to_string)
}

fn settings_map(o: &IndexMap<String, Value>, key: &str) -> Option<IndexMap<String, String>> {
    let m = o.get(key)?.as_object()?;
    let mut out = IndexMap::new();
    for (k, v) in m {
        let s = match v {
            Value::Str(s) => s.clone(),
            Value::Null => String::new(),
            Value::Long(n) => n.to_string(),
            Value::Double(d) => javafmt::double_to_string(*d),
            Value::Float(f) => javafmt::float_to_string(*f),
            Value::Bool(b) => b.to_string(),
            other => json::write(other),
        };
        out.insert(k.clone(), s);
    }
    Some(out)
}

fn parse_load_request(req: &Request) -> Result<LoadRequest, ConsoleError> {
    let o = parse_body_object(req)?;
    let slots = match o.get("slots") {
        Some(Value::Long(n)) => Some(*n as i32),
        Some(Value::Double(d)) => Some(*d as i32),
        Some(Value::Float(f)) => Some(*f as i32),
        Some(Value::Null) | None => None,
        _ => return Err(ConsoleError::bad_request("'slots' must be an integer")),
    };
    Ok(LoadRequest {
        source: str_field(&o, "source"),
        id: str_field(&o, "id"),
        revision: str_field(&o, "revision"),
        gguf_file: str_field(&o, "ggufFile"),
        gguf_quant: str_field(&o, "ggufQuant"),
        settings: settings_map(&o, "settings"),
        slots,
    })
}

fn parse_download_request(req: &Request) -> Result<DownloadRequest, ConsoleError> {
    let o = parse_body_object(req)?;
    Ok(DownloadRequest {
        source: str_field(&o, "source"),
        revision: str_field(&o, "revision"),
        gguf_file: str_field(&o, "ggufFile"),
        gguf_quant: str_field(&o, "ggufQuant"),
        settings: settings_map(&o, "settings"),
    })
}

fn job_value(j: &super::job::JobView) -> Value {
    Value::obj([
        ("id", Value::Str(j.id.clone())),
        ("kind", Value::Str(j.kind.name().into())),
        ("model", Value::Str(j.model.clone())),
        ("source", Value::Str(j.source.clone())),
        ("state", Value::Str(j.state.name().into())),
        ("phase", Value::Str(j.phase.clone())),
        ("error", j.error.clone().map(Value::Str).unwrap_or(Value::Null)),
        ("created", Value::Long(j.created)),
        ("finished", Value::Long(j.finished)),
        ("downloadedBytes", Value::Long(j.downloaded_bytes)),
        ("totalBytes", Value::Long(j.total_bytes)),
    ])
}

fn saved_value(s: &SavedView) -> Value {
    Value::obj([
        ("model", Value::Str(s.model.clone())),
        ("tokens", Value::Long(s.tokens as i64)),
        ("bytes", Value::Long(s.bytes as i64)),
        ("usedAt", Value::Long(s.used_at)),
    ])
}

fn kv_view_value(v: &KvStoreView) -> Value {
    Value::obj([
        ("enabled", Value::Bool(v.enabled)),
        ("dir", Value::Str(v.dir.clone())),
        ("files", Value::Long(v.files as i64)),
        ("bytes", Value::Long(v.bytes as i64)),
        ("maxBytes", Value::Long(v.max_bytes)),
        ("minTokens", Value::Long(v.min_tokens as i64)),
        ("saveAfterMs", Value::Long(v.save_after_ms)),
        ("saved", Value::Array(v.saved.iter().map(saved_value).collect())),
    ])
}

fn general_value(g: &General) -> Value {
    Value::obj([
        (
            "search",
            Value::obj([
                ("provider", Value::Str(g.search.provider.clone())),
                ("searxngUrl", Value::Str(g.search.searxng_url.clone())),
                ("braveApiKey", Value::Str(g.search.brave_api_key.clone())),
                ("maxResults", Value::Long(i64::from(g.search.max_results))),
            ]),
        ),
        (
            "fetch",
            Value::obj([
                ("allowPrivateAddresses", Value::Bool(g.fetch.allow_private_addresses)),
                ("maxChars", Value::Long(i64::from(g.fetch.max_chars))),
            ]),
        ),
        (
            "agent",
            Value::obj([
                ("maxRounds", Value::Long(i64::from(g.agent.max_rounds))),
                ("maxResultChars", Value::Long(i64::from(g.agent.max_result_chars))),
                ("timeoutSeconds", Value::Long(i64::from(g.agent.timeout_seconds))),
            ]),
        ),
        (
            "disabledBuiltins",
            Value::Array(g.disabled_builtins.iter().cloned().map(Value::Str).collect()),
        ),
    ])
}

fn tools_overview(state: &ConsoleState) -> Value {
    let registry = state.tool_registry();
    let tools: Vec<Value> = registry.describe().iter().map(|t| t.to_value()).collect();
    Value::obj([
        ("tools", Value::Array(tools)),
        ("settings", general_value(&state.tools_config.general())),
        (
            "servers",
            Value::Array(state.mcp.list().iter().map(|s| s.to_value()).collect()),
        ),
        ("file", Value::Str(state.tools_config.file().display().to_string())),
    ])
}

fn send_integration(res: &mut Response, reply: super::IntegrationReply) -> io::Result<()> {
    for (k, v) in &reply.headers {
        res.header(k, v);
    }
    res.send(reply.status, &reply.content_type, &reply.body)
}

fn settings_view_value(v: &SettingsView) -> Value {
    Value::obj([
        ("key", Value::Str(v.key.clone())),
        ("value", Value::Str(v.value.clone())),
        ("defaultValue", Value::Str(v.default_value.clone())),
        ("source", Value::Str(v.source.clone())),
        ("group", Value::Str(v.group.clone())),
        ("scope", Value::Str(v.scope.name().into())),
        ("help", Value::Str(v.help.clone())),
    ])
}

fn local_model_value(m: &LocalModel) -> Value {
    Value::obj([
        ("name", Value::Str(m.name.clone())),
        ("format", Value::Str(m.format.clone())),
        ("source", Value::Str(m.source.clone())),
        ("revision", m.revision.clone().map(Value::Str).unwrap_or(Value::Null)),
        ("ggufFile", m.gguf_file.clone().map(Value::Str).unwrap_or(Value::Null)),
        ("path", Value::Str(m.path.clone())),
        ("bytes", Value::Long(m.bytes as i64)),
        ("caches", Value::Array(m.caches.iter().cloned().map(Value::Str).collect())),
        ("loadedAs", Value::Array(m.loaded_as.iter().cloned().map(Value::Str).collect())),
        ("modelDir", Value::Str(m.model_dir.clone())),
        ("mmprojs", Value::Array(m.mmprojs.iter().cloned().map(Value::Str).collect())),
    ])
}

fn repo_file_value(f: &RepoFileView) -> Value {
    Value::obj([
        ("name", Value::Str(f.name.clone())),
        ("size", Value::Long(f.size)),
        ("sha256", f.sha256.clone().map(Value::Str).unwrap_or(Value::Null)),
    ])
}

fn repo_info_value(r: &RepoInfo) -> Value {
    Value::obj([
        ("repo", Value::Str(r.repo.clone())),
        ("revision", Value::Str(r.revision.clone())),
        ("file", r.file.clone().map(Value::Str).unwrap_or(Value::Null)),
        ("quant", r.quant.clone().map(Value::Str).unwrap_or(Value::Null)),
        ("defaultId", Value::Str(r.default_id.clone())),
        ("gguf", Value::Bool(r.gguf)),
        ("files", Value::Array(r.files.iter().map(repo_file_value).collect())),
        ("ggufFiles", Value::Array(r.gguf_files.iter().map(repo_file_value).collect())),
        ("diffusers", Value::Bool(r.diffusers)),
        ("imageFiles", Value::Array(r.image_files.iter().map(repo_file_value).collect())),
        ("video", Value::Bool(r.video)),
    ])
}

fn model_object_value(m: &LoadedModel) -> Value {
    let v = m.view();
    Value::obj([
        ("id", Value::Str(v.id)),
        ("object", Value::Str("model".into())),
        ("created", Value::Long(v.loaded_at / 1000)),
        ("owned_by", Value::Str("jllm-serve".into())),
        ("kind", Value::Str("text".into())),
        ("contextLength", Value::Long(v.context_length as i64)),
        ("backend", Value::Str(v.backend)),
        ("quant", Value::Str(v.quant)),
    ])
}

fn status_value(state: &ConsoleState) -> Value {
    let loaded = state.models.loaded();
    let images = state.models.images().loaded();
    let videos = state.models.videos().loaded();
    let mut weight_bytes = 0i64;
    let mut thermal = -1i32;
    for m in &loaded {
        weight_bytes += m.view().weight_bytes as i64;
        thermal = thermal.max(m.engine().model().thermal_state());
    }
    for m in &images {
        weight_bytes += m.view().weight_bytes as i64;
    }
    for m in &videos {
        weight_bytes += m.view().weight_bytes as i64;
    }
    let running = state.models.jobs().iter().filter(|j| j.state == JobState::Running).count() as i64;
    let heap_max = jllm_engine::context_budget::ContextBudget::heap_free();
    let processors = std::thread::available_parallelism().map_or(1, |n| n.get()) as i64;
    Value::obj([
        ("uptimeMs", Value::Long(state.started.elapsed().as_millis() as i64)),
        ("java", Value::Str(format!("Rust {}", env!("CARGO_PKG_VERSION")))),
        ("processors", Value::Long(processors)),
        ("heapUsed", Value::Long(0)),
        ("heapMax", Value::Long(heap_max)),
        ("weightBytes", Value::Long(weight_bytes)),
        ("loadedModels", Value::Long((loaded.len() + images.len() + videos.len()) as i64)),
        ("runningJobs", Value::Long(running)),
        ("apiKeyRequired", Value::Bool(state.props.api_key_required())),
        ("settingsFile", Value::Str(state.settings.file().display().to_string())),
        ("thermalState", Value::Long(thermal as i64)),
    ])
}

fn handle_options(req: &Request, res: &mut Response) -> Result<(), crate::HandlerError> {
    if res.cors() {
        res.header("Access-Control-Allow-Methods", "GET, POST, PUT, DELETE, OPTIONS")
            .header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            .header("Access-Control-Max-Age", "86400");
    }
    res.send(204, "text/plain", b"")?;
    let _ = req;
    Ok(())
}

/// Entry point of the console's handler (`Handler::handle`).
pub fn handle(state: &ConsoleState, req: &Request, res: &mut Response) -> Result<(), crate::HandlerError> {
    if api_key::check(&state.props, req, res)? {
        return Ok(());
    }
    if req.method == "OPTIONS" {
        return handle_options(req, res);
    }
    let path = req.path.as_str();
    // W6: image, video and audio controllers (both the OpenAI media routes and the console's /api/audio and
    // /api/images endpoints).
    if super::image_controller::handle(state, req, res)? {
        return Ok(());
    }
    if super::video_controller::handle(state, req, res)? {
        return Ok(());
    }
    if super::audio_controller::handle(state, req, res)? {
        return Ok(());
    }
    if super::images_controller::handle(state, req, res)? {
        return Ok(());
    }
    // W3: the chat loop and the console's OpenAI completion endpoints stream to the response themselves.
    if path == "/api/chat" {
        if req.method != "POST" {
            send_openai_error(res, 405, "use POST", "invalid_request_error", None)?;
            return Ok(());
        }
        return super::chat::handle(state, req, res);
    }
    if matches!(path, "/v1/chat/completions" | "/v1/completions") {
        return super::openai_controller::handle(state, req, res, path == "/v1/chat/completions");
    }
    if path.starts_with("/api/") {
        match handle_api(state, req, res, path) {
            Ok(()) => {}
            Err(e) => {
                if let Err(ioe) = send_error(res, &e) {
                    return Err(ioe.into());
                }
            }
        }
        return Ok(());
    }
    if path.starts_with("/v1/") {
        match handle_v1(state, req, res, path) {
            Ok(()) => {}
            Err(e) => {
                if let Err(ioe) = send_error(res, &e) {
                    return Err(ioe.into());
                }
            }
        }
        return Ok(());
    }
    if static_assets::serve(req, res)? {
        return Ok(());
    }
    res.send_str(
        404,
        "application/json",
        &error_json("invalid_request_error", &format!("not found: {path}")),
    )?;
    Ok(())
}

fn handle_v1(state: &ConsoleState, req: &Request, res: &mut Response, path: &str) -> Result<(), ConsoleError> {
    if path == "/v1/models" {
        if req.method != "GET" {
            res.send_str(405, "application/json", &error_json("invalid_request_error", "use GET"))?;
            return Ok(());
        }
        let mut data: Vec<Value> = state.models.loaded().iter().map(|m| model_object_value(m)).collect();
        for m in state.models.images().loaded() {
            let v = m.view();
            let defaults = Value::obj([
                ("steps", Value::Long(i64::from(v.defaults.steps))),
                ("guidance", Value::Double(v.defaults.guidance)),
                ("size", Value::Long(v.defaults.size as i64)),
                ("scheduler", Value::Str(v.defaults.scheduler)),
                ("distilled", Value::Bool(v.defaults.distilled)),
            ]);
            data.push(Value::obj([
                ("id", Value::Str(v.id)),
                ("object", Value::Str("model".into())),
                ("created", Value::Long(v.loaded_at / 1000)),
                ("owned_by", Value::Str("jllm-serve".into())),
                ("kind", Value::Str("image".into())),
                ("backend", Value::Str(v.backend)),
                ("defaults", defaults),
                ("size_multiple", Value::Long(i64::from(v.size_multiple))),
                ("inpainting_unet", Value::Bool(v.inpaint_unet)),
            ]));
        }
        for m in state.models.videos().loaded() {
            let v = m.view();
            data.push(Value::obj([
                ("id", Value::Str(v.id)),
                ("object", Value::Str("model".into())),
                ("created", Value::Long(v.loaded_at / 1000)),
                ("owned_by", Value::Str("jllm-serve".into())),
                ("kind", Value::Str("video".into())),
                ("backend", Value::Str(v.backend)),
                ("defaults", v.defaults),
                ("size_multiple", Value::Long(i64::from(v.size_multiple))),
            ]));
        }
        data.extend(jllm_media::audio::audio_api::model_objects(state.models.audio().models()));
        let body = Value::obj([("object", Value::Str("list".into())), ("data", Value::Array(data))]);
        send_json(res, 200, &body)?;
        return Ok(());
    }
    if let Some(rest) = path.strip_prefix("/v1/models/") {
        if req.method != "GET" {
            res.send_str(405, "application/json", &error_json("invalid_request_error", "use GET"))?;
            return Ok(());
        }
        let name = percent_decode(rest, false);
        if let Some(m) = state.models.loaded().into_iter().find(|m| m.id() == name) {
            send_json(res, 200, &model_object_value(&m))?;
        } else {
            send_openai_error(
                res,
                404,
                &format!("model '{name}' is not loaded"),
                "invalid_request_error",
                Some("model_not_found"),
            )?;
        }
        return Ok(());
    }
    send_openai_error(res, 404, &format!("not found: {path}"), "invalid_request_error", None)?;
    Ok(())
}

fn handle_api(state: &ConsoleState, req: &Request, res: &mut Response, path: &str) -> Result<(), ConsoleError> {
    match (req.method.as_str(), path) {
        ("GET", "/api/status") => {
            send_json(res, 200, &status_value(state))?;
        }
        ("GET", "/api/models/loaded") => {
            let mut list: Vec<Value> = state.models.loaded().iter().map(|m| m.view_value()).collect();
            for m in state.models.images().loaded() {
                list.push(m.view().to_value());
            }
            for m in state.models.videos().loaded() {
                list.push(m.view().to_value());
            }
            send_json(res, 200, &Value::Array(list))?;
        }
        ("DELETE", "/api/models/loaded") => {
            let id = query_get(req, "id")
                .ok_or_else(|| ConsoleError::bad_request("Required parameter 'id' is not present"))?;
            state.models.unload(&id)?;
            send_json(res, 200, &Value::obj([("unloaded", Value::Str(id))]))?;
        }
        ("GET", "/api/memory") => {
            let mut out = Vec::new();
            for m in state.models.loaded() {
                let report = m
                    .engine()
                    .with_backend(|b| b.memory_report())
                    .ok()
                    .flatten()
                    .unwrap_or(Value::Null);
                out.push(Value::obj([
                    ("model", Value::Str(m.id().to_string())),
                    ("slots", Value::Long(m.slot_count() as i64)),
                    ("report", report),
                ]));
            }
            send_json(res, 200, &Value::Array(out))?;
        }
        ("POST", "/api/models/load") => {
            let r = parse_load_request(req)?;
            let job = state.models.load(r)?;
            send_json(res, 200, &job_value(&job))?;
        }
        ("POST", "/api/models/download") => {
            let r = parse_download_request(req)?;
            let job = state.models.download(r)?;
            send_json(res, 200, &job_value(&job))?;
        }
        ("GET", "/api/jobs") => {
            let jobs: Vec<Value> = state.models.jobs().iter().map(job_value).collect();
            send_json(res, 200, &Value::Array(jobs))?;
        }
        ("DELETE", "/api/jobs") => {
            state.models.clear_finished_jobs();
            send_json(res, 200, &Value::obj([("cleared", Value::Bool(true))]))?;
        }
        ("GET", "/api/models/local") => {
            let list: Vec<Value> = state.models.local_models()?.iter().map(local_model_value).collect();
            send_json(res, 200, &Value::Array(list))?;
        }
        ("DELETE", "/api/models/local") => {
            let path_q = query_get(req, "path")
                .ok_or_else(|| ConsoleError::bad_request("Required parameter 'path' is not present"))?;
            state.models.delete_local(&path_q)?;
            send_json(res, 200, &Value::obj([("deleted", Value::Str(path_q))]))?;
        }
        ("GET", "/api/hub/inspect") => {
            let source = query_get(req, "source")
                .ok_or_else(|| ConsoleError::bad_request("Required parameter 'source' is not present"))?;
            let revision = query_get(req, "revision");
            let info = state.models.inspect(Some(&source), revision.as_deref())?;
            send_json(res, 200, &repo_info_value(&info))?;
        }
        ("GET", "/api/kv-cache") => {
            send_json(res, 200, &kv_view_value(&state.kv_store.view()))?;
        }
        ("POST", "/api/kv-cache/save") => {
            let loaded = state.models.loaded();
            for m in &loaded {
                state.kv_store.save_all(m);
            }
            send_json(res, 200, &kv_view_value(&state.kv_store.view()))?;
        }
        ("DELETE", "/api/kv-cache") => {
            let deleted = state.kv_store.clear()?;
            send_json(res, 200, &Value::obj([("deleted", Value::Long(deleted as i64))]))?;
        }
        ("GET", "/api/settings") => {
            let views: Vec<Value> = state.settings.views().iter().map(settings_view_value).collect();
            send_json(res, 200, &Value::Array(views))?;
        }
        ("PUT", "/api/settings") => {
            let o = parse_body_object(req)?;
            let mut changes: Option<IndexMap<String, String>> = None;
            if let Some(Value::Object(m)) = o.get("changes") {
                let mut c = IndexMap::new();
                for (k, v) in m {
                    let s = match v {
                        Value::Str(s) => s.clone(),
                        Value::Null => String::new(),
                        other => return Err(ConsoleError::bad_request(format!("setting {k} must be a string, got {}", json::write(other)))),
                    };
                    c.insert(k.clone(), s);
                }
                changes = Some(c);
            }
            let reset: Option<Vec<String>> = match o.get("reset") {
                Some(Value::Array(a)) => Some(
                    a.iter()
                        .map(|v| v.as_str().map(str::to_string).ok_or_else(|| ConsoleError::bad_request("reset must be a list of setting names")))
                        .collect::<Result<Vec<_>, _>>()?,
                ),
                Some(Value::Null) | None => None,
                _ => return Err(ConsoleError::bad_request("reset must be a list of setting names")),
            };
            state.settings.update(changes.as_ref(), reset.as_deref())?;
            let views: Vec<Value> = state.settings.views().iter().map(settings_view_value).collect();
            send_json(res, 200, &Value::Array(views))?;
        }
        ("GET", "/api/tools") => {
            send_json(res, 200, &tools_overview(state))?;
        }
        ("PUT", "/api/tools/settings") => {
            let o = parse_body_object(req)?;
            let input = GeneralInput::from_json(&o)?;
            state.tools_config.set_general(&input)?;
            send_json(res, 200, &tools_overview(state))?;
        }
        ("POST", "/api/tools/mcp") => {
            let body = parse_body_object(req)?;
            let entries = match body.get("mcpServers") {
                Some(Value::Object(m)) => m.clone(),
                _ => body.clone(),
            };
            if entries.is_empty() {
                return Err(ConsoleError::bad_request("no servers given"));
            }
            let mut out = Vec::new();
            for (name, v) in entries {
                let Value::Object(entry) = v else {
                    return Err(ConsoleError::bad_request(format!(
                        "{name}: the entry must be an object"
                    )));
                };
                let copy = deep_copy_object(&entry);
                let view = state.mcp.put(&name, copy)?;
                out.push(view.to_value());
            }
            send_json(res, 200, &Value::Array(out))?;
        }
        ("POST", "/api/tools/call") => {
            let o = parse_body_object(req)?;
            let name = match o.get("name") {
                Some(Value::Str(s)) => s.clone(),
                _ => "null".to_string(),
            };
            let arguments = match o.get("arguments") {
                None | Some(Value::Null) => IndexMap::new(),
                Some(Value::Object(m)) => m.clone(),
                Some(_) => return Err(ConsoleError::bad_request("invalid JSON: arguments must be an object")),
            };
            let registry = state.tool_registry();
            let tool = registry.find(&name)?;
            let out = registry.call(&tool, &arguments);
            let body = Value::obj([
                ("content", Value::Str(out.content)),
                ("error", Value::Bool(out.error)),
                ("millis", Value::Long(out.millis)),
            ]);
            send_json(res, 200, &body)?;
        }
        ("POST", "/api/images") => {
            let s = state.settings.current();
            let max = s.get_long("vision.max-image-bytes").map_err(ConsoleError::from)?;
            if req.body.len() as i64 > max {
                let msg = format!("the picture is larger than the limit of {max} bytes (vision.max-image-bytes)");
                res.send_str(413, "application/json", &error_json("invalid_request_error", &msg))?;
                return Ok(());
            }
            let max_pixels = s.get_long("vision.max-image-pixels").map_err(ConsoleError::from)?;
            match state.chat_images.lock().unwrap_or_else(|e| e.into_inner()).put(&req.body, max_pixels) {
                Ok(id) => {
                    let body = Value::obj([
                        ("id", Value::Str(id)),
                        ("bytes", Value::Long(req.body.len() as i64)),
                    ]);
                    send_json(res, 200, &body)?;
                }
                Err(e) => {
                    res.send_str(400, "application/json", &error_json("invalid_request_error", &e))?;
                }
            }
        }
        ("GET", "/api/logs") => {
            let after = query_get(req, "after")
                .map(|s| javafmt::parse_long(&s).ok_or_else(|| ConsoleError::bad_request(format!("after must be an integer, got '{s}'"))))
                .transpose()?
                .unwrap_or(0);
            let b = LogBuffer::global();
            let lines: Vec<Value> = b
                .after(after)
                .iter()
                .map(|l| {
                    Value::obj([
                        ("seq", Value::Long(l.seq)),
                        ("time", Value::Long(l.time)),
                        ("stream", Value::Str(l.stream.clone())),
                        ("text", Value::Str(l.text.clone())),
                    ])
                })
                .collect();
            let body = Value::obj([
                ("lines", Value::Array(lines)),
                ("pending", Value::Str(b.pending())),
                ("last", Value::Long(b.last_seq())),
            ]);
            send_json(res, 200, &body)?;
        }
        _ => {
            if req.method == "POST" && path.starts_with("/api/jobs/") && path.ends_with("/cancel") {
                let id = percent_decode(&path["/api/jobs/".len()..path.len() - "/cancel".len()], false);
                state.models.cancel(&id)?;
                send_json(res, 200, &Value::obj([("cancelled", Value::Str(id))]))?;
                return Ok(());
            }
            if matches!(
                path,
                "/api/integrations/opencode"
                    | "/api/integrations/continue"
                    | "/api/integrations/aider"
                    | "/api/integrations/cline"
            ) {
                if req.method != "GET" {
                    res.send_str(
                        405,
                        "application/json",
                        &error_json("invalid_request_error", "use GET"),
                    )?;
                    return Ok(());
                }
                let reply = super::integrations::handle(state, req, path)?;
                send_integration(res, reply)?;
                return Ok(());
            }
            if let Some(rest) = path.strip_prefix("/api/tools/mcp/") {
                if let Some(name_enc) = rest.strip_suffix("/reconnect")
                    && req.method == "POST"
                {
                    let name = percent_decode(name_enc, false);
                    let view = state.mcp.reconnect(&name)?;
                    send_json(res, 200, &view.to_value())?;
                    return Ok(());
                }
                if let Some(name_enc) = rest.strip_suffix("/enabled")
                    && req.method == "POST"
                {
                    let name = percent_decode(name_enc, false);
                    let o = parse_body_object(req)?;
                    let mut entry = state
                        .tools_config
                        .mcp_servers()
                        .get(&name)
                        .cloned()
                        .unwrap_or_default();
                    if entry.is_empty() {
                        return Err(ConsoleError::not_found(format!(
                            "no MCP server {name}"
                        )));
                    }
                    if matches!(o.get("enabled"), Some(Value::Bool(true))) {
                        entry.shift_remove("disabled");
                    } else {
                        entry.insert("disabled".to_string(), Value::Bool(true));
                    }
                    let view = state.mcp.put(&name, entry)?;
                    send_json(res, 200, &view.to_value())?;
                    return Ok(());
                }
                if req.method == "DELETE" {
                    let name = percent_decode(rest, false);
                    state.mcp.remove(&name)?;
                    send_json(res, 200, &Value::obj([("removed", Value::Str(name))]))?;
                    return Ok(());
                }
            }
            if path == "/api/tools" || path.starts_with("/api/tools/") {
                res.send_str(
                    404,
                    "application/json",
                    &error_json("invalid_request_error", &format!("not found: {path}")),
                )?;
                return Ok(());
            }
            res.send_str(
                404,
                "application/json",
                &error_json("invalid_request_error", &format!("not found: {path}")),
            )?;
        }
    }
    Ok(())
}
