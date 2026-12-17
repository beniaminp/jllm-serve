//! Port of `web/api/IntegrationsController.java`: the generated configuration for coding agents (opencode, Continue,
//! aider, Cline) built for the loaded text models, with the same file formats, warnings, headers, query parameters and
//! error responses. Work package W4.
#![forbid(unsafe_code)]

use super::chat_support::is_java_blank;
use super::error::ConsoleError;
use super::loaded_model::LoadedModelView;
use super::tools::ToolsConfig;
use super::ConsoleState;
use crate::request::Request;
use indexmap::IndexMap;
use jllm_base::{json, Value};

/// `IntegrationsController.OPENCODE_PROMPT_TOKENS`.
pub const OPENCODE_PROMPT_TOKENS: i32 = 11_000;
/// `IntegrationsController.PROVIDER`.
pub const PROVIDER: &str = "jllm";
/// `IntegrationsController.CONTINUE_PROMPT_TOKENS`.
pub const CONTINUE_PROMPT_TOKENS: i32 = 5_000;
/// `IntegrationsController.AIDER_PROMPT_TOKENS`.
pub const AIDER_PROMPT_TOKENS: i32 = 4_000;
/// `IntegrationsController.CLINE_PROMPT_TOKENS`.
pub const CLINE_PROMPT_TOKENS: i32 = 12_000;

const NO_MODEL: &str = "no model is loaded: load one first (Models page; for coding use a context of 32768 and 2 slots)";

/// A prepared HTTP answer.
#[derive(Clone, Debug)]
pub struct IntegrationReply {
    pub status: u16,
    pub content_type: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl IntegrationReply {
    fn json(v: &Value) -> IntegrationReply {
        IntegrationReply {
            status: 200,
            content_type: "application/json".into(),
            headers: Vec::new(),
            body: json::write(v).into_bytes(),
        }
    }

    fn raw(name: &str, media_type: &str, body: String) -> IntegrationReply {
        IntegrationReply {
            status: 200,
            content_type: format!("{media_type};charset=UTF-8"),
            headers: vec![("Content-Disposition".into(), format!("inline; filename=\"{name}\""))],
            body: body.into_bytes(),
        }
    }
}

fn percent_decode(s: &str, plus_space: bool) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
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

fn query_get(req: &Request, name: &str) -> Option<String> {
    let q = req.query.as_deref()?;
    for p in q.split('&').filter(|p| !p.is_empty()) {
        let (k, v) = match p.find('=') {
            Some(eq) => (percent_decode(&p[..eq], true), percent_decode(&p[eq + 1..], true)),
            None => (percent_decode(p, true), String::new()),
        };
        if k == name {
            return Some(v);
        }
    }
    None
}

fn parse_bool_param(req: &Request, name: &str, default: bool) -> Result<bool, ConsoleError> {
    match query_get(req, name) {
        None => Ok(default),
        Some(v) if v.trim().is_empty() => Ok(default),
        Some(v) => match v.to_ascii_lowercase().as_str() {
            "true" | "on" | "yes" | "1" => Ok(true),
            "false" | "off" | "no" | "0" => Ok(false),
            _ => Err(ConsoleError::bad_request(format!(
                "Failed to convert value of parameter '{name}' ('{v}') to required type 'boolean'"
            ))),
        },
    }
}

/// `IntegrationsController.origin`: scheme and host from `X-Forwarded-*` or the request's Host header.
pub fn origin(req: &Request) -> String {
    let scheme = match req.header("x-forwarded-proto") {
        Some(v) => v.to_string(),
        None => "http".to_string(),
    };
    let host = if let Some(h) = req.header("x-forwarded-host") {
        h.to_string()
    } else {
        let host_header = req.header("host").unwrap_or("localhost");
        let (server_name, server_port) = if let Some(rest) = host_header.strip_prefix('[') {
            match rest.find(']') {
                Some(i) => {
                    let name = &host_header[..=i + 1];
                    let port = host_header[i + 2..]
                        .strip_prefix(':')
                        .and_then(|p| p.parse::<u16>().ok())
                        .unwrap_or(80);
                    (name.to_string(), port)
                }
                None => (host_header.to_string(), 80),
            }
        } else if let Some((name, port)) = host_header.rsplit_once(':')
            && port.chars().all(|c| c.is_ascii_digit())
            && !port.is_empty()
        {
            (name.to_string(), port.parse::<u16>().unwrap_or(80))
        } else {
            (host_header.to_string(), 80)
        };
        let default_port = (server_port == 80 && scheme == "http") || (server_port == 443 && scheme == "https");
        if default_port {
            server_name
        } else {
            format!("{server_name}:{server_port}")
        }
    };
    format!("{scheme}://{host}")
}

/// A YAML scalar: plain when safe, else double-quoted with JSON escapes (valid YAML).
pub fn yaml(s: &str) -> String {
    let safe_chars = !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || "_./:@-".contains(c));
    let lower = s.to_ascii_lowercase();
    let reserved_word = matches!(lower.as_str(), "true" | "false" | "null" | "yes" | "no" | "on" | "off" | "~");
    let numeric = !s.is_empty() && s.chars().all(|c| c.is_ascii_digit() || ".e+-".contains(c));
    if safe_chars && !reserved_word && !numeric {
        s.to_string()
    } else {
        json::write(&Value::Str(s.to_string()))
    }
}

fn max_output(v: &LoadedModelView) -> i32 {
    256.max(8192.min(v.context_length / 4))
}

fn views(state: &ConsoleState, model: Option<&str>) -> Result<Vec<LoadedModelView>, ConsoleError> {
    let loaded = state.models.loaded();
    if loaded.is_empty() {
        return Err(ConsoleError::conflict(NO_MODEL));
    }
    let mut views: Vec<LoadedModelView> = loaded.iter().map(|m| m.view()).collect();
    if let Some(model) = model
        && !is_java_blank(model)
    {
        let Some(pos) = views.iter().position(|v| v.id == model) else {
            return Err(ConsoleError::not_found(format!("model '{model}' is not loaded")));
        };
        let chosen = views.remove(pos);
        views.insert(0, chosen);
    }
    Ok(views)
}

fn base_url(base_url: Option<&str>, req: &Request) -> String {
    match base_url {
        Some(b) if !is_java_blank(b) => b.trim_end_matches('/').to_string(),
        _ => format!("{}/v1", origin(req)),
    }
}

fn warnings(views: &[LoadedModelView], agent: &str, prompt_tokens: i32, slots_matter: bool) -> Vec<String> {
    let mut w = Vec::new();
    for v in views {
        if v.context_length < 2 * prompt_tokens {
            w.push(format!(
                "{}: context is {} tokens; {}'s instructions alone take about {}. Load it with a context of 32768.",
                v.id, v.context_length, agent, prompt_tokens
            ));
        }
        if slots_matter && v.slots < 2 {
            w.push(format!(
                "{}: 1 slot. A side request (autocomplete, a title) pushes the conversation out of the KV cache, so the next step prefills everything again. Load it with 2 slots.",
                v.id
            ));
        }
        if !v.template.starts_with("chatml-qwen") {
            w.push(format!(
                "{}: {} models follow tool and edit formats less reliably than Qwen2.5 / Qwen3 (4B or larger), which work best for coding.",
                v.id, v.template
            ));
        }
    }
    w
}

fn json_str(s: &str) -> Value {
    Value::Str(s.to_string())
}

fn opencode(state: &ConsoleState, req: &Request) -> Result<IntegrationReply, ConsoleError> {
    let raw = parse_bool_param(req, "raw", false)?;
    let loaded = state.models.loaded();
    if loaded.is_empty() {
        return Err(ConsoleError::conflict(NO_MODEL));
    }
    let base = base_url(query_get(req, "baseUrl").as_deref(), req);
    let model = query_get(req, "model");
    let api_key_required = state.props.api_key_required();

    let mut options = IndexMap::new();
    options.insert("baseURL".into(), json_str(&base));
    options.insert("timeout".into(), Value::Bool(false));
    if api_key_required {
        options.insert("apiKey".into(), json_str("{env:JLLM_API_KEY}"));
    }
    let mut model_map = IndexMap::new();
    let mut warnings: Vec<String> = Vec::new();
    let mut main: Option<String> = None;
    for m in &loaded {
        let v = m.view();
        let template = v.template.clone();
        let qwen3 = template == "chatml-qwen3";
        let reasoning = qwen3 || template.starts_with("deepseek");
        let mut entry = IndexMap::new();
        entry.insert("name".into(), json_str(&format!("{} (jllm)", v.id)));
        entry.insert(
            "limit".into(),
            Value::obj([
                ("context", Value::Long(i64::from(v.context_length))),
                ("output", Value::Long(i64::from(max_output(&v)))),
            ]),
        );
        entry.insert("tool_call".into(), Value::Bool(true));
        entry.insert("reasoning".into(), Value::Bool(reasoning));
        if qwen3 {
            entry.insert("options".into(), Value::obj([("enable_thinking", Value::Bool(false))]));
        }
        model_map.insert(v.id.clone(), Value::Object(entry));
        if main.is_none() && (model.is_none() || model.as_deref() == Some(v.id.as_str())) {
            main = Some(v.id.clone());
        }
        if v.context_length < 16_384 {
            warnings.push(format!(
                "{}: context is {} tokens; opencode's instructions and tool definitions alone take about {}. Load it with a context of 32768.",
                v.id, v.context_length, OPENCODE_PROMPT_TOKENS
            ));
        }
        if v.slots < 2 {
            warnings.push(format!(
                "{}: 1 slot. opencode sends a title request with each message, which pushes the conversation out of the KV cache, so the next step prefills everything again. Load it with 2 slots.",
                v.id
            ));
        }
        if !template.starts_with("chatml-qwen") {
            warnings.push(format!(
                "{}: tool calls use the Qwen / Hermes format, which {} models follow less reliably; Qwen2.5 / Qwen3 (4B or larger) work best for coding.",
                v.id, template
            ));
        }
    }
    let Some(main) = main else {
        return Err(ConsoleError::not_found(format!(
            "model '{}' is not loaded",
            model.as_deref().unwrap_or("null")
        )));
    };
    let config = Value::obj([
        ("$schema", json_str("https://opencode.ai/config.json")),
        (
            "provider",
            Value::obj([(
                PROVIDER,
                Value::obj([
                    ("npm", json_str("@ai-sdk/openai-compatible")),
                    ("name", json_str("jllm-serve (local)")),
                    ("options", Value::Object(options)),
                    ("models", Value::Object(model_map)),
                ]),
            )]),
        ),
        ("model", json_str(&format!("{PROVIDER}/{main}"))),
        ("small_model", json_str(&format!("{PROVIDER}/{main}"))),
    ]);
    let file = format!("{}\n", ToolsConfig::pretty(&config, 0));
    if raw {
        return Ok(IntegrationReply {
            status: 200,
            content_type: "application/json".into(),
            headers: vec![("Content-Disposition".into(), "inline; filename=\"opencode.json\"".into())],
            body: file.into_bytes(),
        });
    }
    Ok(IntegrationReply::json(&Value::obj([
        ("file", json_str(&file)),
        ("warnings", Value::Array(warnings.into_iter().map(Value::Str).collect())),
        ("baseUrl", json_str(&base)),
        ("apiKeyRequired", Value::Bool(api_key_required)),
    ])))
}

fn continue_config(state: &ConsoleState, req: &Request) -> Result<IntegrationReply, ConsoleError> {
    let raw = parse_bool_param(req, "raw", false)?;
    let model = query_get(req, "model");
    let views = views(state, model.as_deref())?;
    let base = base_url(query_get(req, "baseUrl").as_deref(), req);
    let api_key_required = state.props.api_key_required();
    let mut y = String::new();
    y.push_str(&format!("# Continue configuration for jllm-serve ({base})\n"));
    y.push_str("# Save as ~/.continue/config.yaml, or copy the models into the one you have.\n");
    y.push_str("name: jllm-serve\nversion: 1.0.0\nschema: v1\nmodels:\n");
    for v in &views {
        y.push_str(&format!("  - name: {}\n", yaml(&format!("{} (jllm)", v.id))));
        y.push_str("    provider: openai\n");
        y.push_str(&format!("    model: {}\n", yaml(&v.id)));
        y.push_str(&format!("    apiBase: {}\n", yaml(&base)));
        y.push_str(&format!(
            "    apiKey: {}\n",
            if api_key_required {
                "REPLACE_WITH_JLLM_API_KEY # the console's jllm.web.api-key"
            } else {
                "jllm"
            }
        ));
        y.push_str("    roles:\n      - chat\n      - edit\n      - apply\n");
        y.push_str("    capabilities:\n      - tool_use\n");
        y.push_str("    defaultCompletionOptions:\n");
        y.push_str(&format!("      contextLength: {}\n", v.context_length));
        y.push_str(&format!("      maxTokens: {}\n", max_output(v)));
        y.push_str("    requestOptions:\n");
        y.push_str("      timeout: 3600 # seconds: a long first prefill on a CPU takes minutes\n");
        if v.template == "chatml-qwen3" {
            y.push_str("      extraBodyProperties:\n        enable_thinking: false # true for hard problems (much slower)\n");
        }
    }
    if raw {
        return Ok(IntegrationReply::raw("config.yaml", "application/yaml", y));
    }
    let w = warnings(&views, "Continue's agent mode", CONTINUE_PROMPT_TOKENS, true);
    Ok(IntegrationReply::json(&Value::obj([
        ("file", json_str(&y)),
        ("warnings", Value::Array(w.into_iter().map(Value::Str).collect())),
        ("baseUrl", json_str(&base)),
        ("apiKeyRequired", Value::Bool(api_key_required)),
    ])))
}

fn aider(state: &ConsoleState, req: &Request) -> Result<IntegrationReply, ConsoleError> {
    let model = query_get(req, "model");
    let views = views(state, model.as_deref())?;
    let base = base_url(query_get(req, "baseUrl").as_deref(), req);
    let file_param = query_get(req, "file");
    let api_key_required = state.props.api_key_required();
    let main = &views[0];
    let mut conf = String::new();
    conf.push_str(&format!(
        "# aider configuration for jllm-serve ({base}): save in your repository as .aider.conf.yml\n"
    ));
    conf.push_str(&format!("model: {}\n", yaml(&format!("openai/{}", main.id))));
    conf.push_str(&format!("weak-model: {}\n", yaml(&format!("openai/{}", main.id))));
    conf.push_str(&format!("openai-api-base: {}\n", yaml(&base)));
    if api_key_required {
        conf.push_str(
            "# the key comes from the OPENAI_API_KEY environment variable (export OPENAI_API_KEY=<jllm key>)\n",
        );
    } else {
        conf.push_str("openai-api-key: jllm\n");
    }
    conf.push_str("model-metadata-file: .aider.model.metadata.json\n");
    conf.push_str("model-settings-file: .aider.model.settings.yml\n");
    conf.push_str("timeout: 3600 # seconds: a long first prefill on a CPU takes minutes\n");
    conf.push_str("show-model-warnings: false\n");
    conf.push_str("map-tokens: 1024\n");

    let mut meta = IndexMap::new();
    let mut settings = String::new();
    settings.push_str("# aider model settings for jllm-serve: save in your repository as .aider.model.settings.yml\n");
    for v in &views {
        let name = format!("openai/{}", v.id);
        let out = max_output(v);
        meta.insert(
            name.clone(),
            Value::obj([
                ("max_tokens", Value::Long(i64::from(out))),
                ("max_input_tokens", Value::Long(i64::from(v.context_length))),
                ("max_output_tokens", Value::Long(i64::from(out))),
                ("input_cost_per_token", Value::Long(0)),
                ("output_cost_per_token", Value::Long(0)),
                ("litellm_provider", json_str("openai")),
                ("mode", json_str("chat")),
            ]),
        );
        let small = v.weight_bytes < 4_000_000_000;
        settings.push_str(&format!("- name: {}\n", yaml(&name)));
        settings.push_str(&format!("  edit_format: {}\n", if small { "whole" } else { "diff" }));
        settings.push_str("  use_repo_map: true\n");
        settings.push_str("  examples_as_sys_msg: true\n");
        settings.push_str(&format!("  extra_params:\n    max_tokens: {out}\n"));
        if v.template == "chatml-qwen3" {
            settings.push_str("    extra_body:\n      enable_thinking: false # true for hard problems (much slower)\n");
        }
    }
    let metadata = format!("{}\n", ToolsConfig::pretty(&Value::Object(meta), 0));
    if let Some(file) = file_param {
        return match file.as_str() {
            "conf" => Ok(IntegrationReply::raw(".aider.conf.yml", "application/yaml", conf)),
            "metadata" => Ok(IntegrationReply::raw(".aider.model.metadata.json", "application/json", metadata)),
            "settings" => Ok(IntegrationReply::raw(".aider.model.settings.yml", "application/yaml", settings)),
            _ => Err(ConsoleError::bad_request("file must be conf, metadata or settings")),
        };
    }
    let w = warnings(&views, "aider", AIDER_PROMPT_TOKENS, false);
    let files = Value::obj([
        (".aider.conf.yml", json_str(&conf)),
        (".aider.model.metadata.json", json_str(&metadata)),
        (".aider.model.settings.yml", json_str(&settings)),
    ]);
    Ok(IntegrationReply::json(&Value::obj([
        ("files", files),
        ("warnings", Value::Array(w.into_iter().map(Value::Str).collect())),
        ("baseUrl", json_str(&base)),
        ("apiKeyRequired", Value::Bool(api_key_required)),
    ])))
}

fn cline(state: &ConsoleState, req: &Request) -> Result<IntegrationReply, ConsoleError> {
    let model = query_get(req, "model");
    let views = views(state, model.as_deref())?;
    let base = base_url(query_get(req, "baseUrl").as_deref(), req);
    let api_key_required = state.props.api_key_required();
    let mut list = Vec::new();
    for v in &views {
        list.push(Value::obj([
            ("modelId", json_str(&v.id)),
            ("contextWindow", Value::Long(i64::from(v.context_length))),
            ("maxOutputTokens", Value::Long(i64::from(max_output(v)))),
            ("thinkingTemplate", Value::Bool(v.template == "chatml-qwen3")),
        ]));
    }
    let mut w = warnings(&views, "Cline", CLINE_PROMPT_TOKENS, true);
    if views.iter().any(|v| v.template == "chatml-qwen3") {
        w.push(
            "Cline cannot send enable_thinking: Qwen3 thinks unless chat.thinking is false (Settings page), which makes every step several times slower on a CPU."
                .to_string(),
        );
    }
    Ok(IntegrationReply::json(&Value::obj([
        ("provider", json_str("OpenAI Compatible")),
        ("baseUrl", json_str(&base)),
        (
            "apiKey",
            json_str(if api_key_required { "(your jllm.web.api-key)" } else { "jllm" }),
        ),
        ("models", Value::Array(list)),
        ("supportsImages", Value::Bool(false)),
        ("supportsComputerUse", Value::Bool(false)),
        ("warnings", Value::Array(w.into_iter().map(Value::Str).collect())),
        ("apiKeyRequired", Value::Bool(api_key_required)),
    ])))
}

/// Handles `/api/integrations/{opencode|continue|aider|cline}`.
pub fn handle(state: &ConsoleState, req: &Request, path: &str) -> Result<IntegrationReply, ConsoleError> {
    match path {
        "/api/integrations/opencode" => opencode(state, req),
        "/api/integrations/continue" => continue_config(state, req),
        "/api/integrations/aider" => aider(state, req),
        "/api/integrations/cline" => cline(state, req),
        _ => Err(ConsoleError::not_found(format!("not found: {path}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn view(id: &str, context_length: i32, template: &str, slots: usize) -> LoadedModelView {
        LoadedModelView {
            id: id.into(),
            source: id.into(),
            description: String::new(),
            backend: "cpu".into(),
            context_length,
            quant: String::new(),
            weight_bytes: 5_000_000_000,
            template: template.into(),
            loaded_at: 0,
            load_seconds: 0.0,
            requests: 0,
            generated_tokens: 0,
            last_tokens_per_second: 0.0,
            active: 0,
            settings: BTreeMap::new(),
            slots,
            busy: 0,
            vision: false,
            projector: None,
            kind: "text".into(),
        }
    }

    #[test]
    fn warnings_cover_context_slots_and_template() {
        let v = view("llama", 4096, "chatml-llama", 1);
        let w = warnings(&[v], "aider", 4000, false);
        assert_eq!(
            w,
            vec![
                "llama: context is 4096 tokens; aider's instructions alone take about 4000. Load it with a context of 32768.",
                "llama: chatml-llama models follow tool and edit formats less reliably than Qwen2.5 / Qwen3 (4B or larger), which work best for coding.",
            ]
        );
        let w = warnings(&[view("llama", 4096, "chatml-llama", 1)], "Cline", 12_000, true);
        assert_eq!(w.len(), 3);
        assert_eq!(w[1], "llama: 1 slot. A side request (autocomplete, a title) pushes the conversation out of the KV cache, so the next step prefills everything again. Load it with 2 slots.");
        let ok = view("qwen", 32768, "chatml-qwen3", 2);
        assert!(warnings(&[ok], "Cline", 12_000, true).is_empty());
    }

    #[test]
    fn yaml_scalars_match_integrations_yaml_test() {
        assert_eq!(yaml("qwen3-0.6b"), "qwen3-0.6b");
        assert_eq!(yaml("openai/qwen3-0.6b"), "openai/qwen3-0.6b");
        assert_eq!(yaml("http://127.0.0.1:8090/v1"), "http://127.0.0.1:8090/v1");
        assert_eq!(yaml("qwen3 (jllm)"), "\"qwen3 (jllm)\"");
        assert_eq!(yaml("true"), "\"true\"");
        assert_eq!(yaml("1.5"), "\"1.5\"");
        assert_eq!(yaml("a: b # c"), "\"a: b # c\"");
        assert_eq!(yaml(""), "\"\"");
        assert_eq!(yaml("NULL"), "\"NULL\"");
        assert_eq!(yaml("1e3"), "\"1e3\"");
        assert_eq!(yaml("-foo"), "-foo");
    }
}
