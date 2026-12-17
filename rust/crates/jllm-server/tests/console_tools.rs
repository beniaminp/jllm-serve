//! W4 console tests: the built-in tools, `/api/tools*`, `/api/images`, the default tool registry in the chat loop,
//! the generated coding-agent configs (`/api/integrations/*`), and the media tool seams with tiny fixtures or fakes
//! (image/video/audio/vision models are registered by the tests when their fixtures are present).

mod chat_common;
use chat_common::*;

use indexmap::IndexMap;
use jllm_base::{json, Value};
use jllm_engine::engine::{Engine, MediaVision};
use jllm_model::backend::{Backend, Model, SlotState};
use jllm_model::gguf::GgufModel;
use jllm_model::Core;
use jllm_server::audio_routes::SpeechToText;
use jllm_server::console::tools::ToolsConfig;
use jllm_server::{ConsoleServer, Options, WebProperties};
use jllm_media::audio::speech::{SpeechHooks, SpeechModel, SpeechOptions};
use jllm_media::audio::wav;
use jllm_media::audio::whisper_transcriber::Options as TranscribeOptions;
use jllm_media::audio::Transcript;
use jllm_media::diffusion::{Devices, ImagePipeline, VideoPipeline};
use jllm_media::vision::preprocess::Limits;
use jllm_media::vision::vision_context::{Options as VisionOptions, VisionContext};
use jllm_tokenizer::chat_template::ChatTemplate;
use std::any::Any;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

fn fixture_media(rel: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures").join(rel)
}

fn call_tool(server: &TestServer, name: &str, args: Value) -> (u16, Value) {
    let body = json::write(&Value::obj([("name", Value::Str(name.into())), ("arguments", args)]));
    let r = server.post_json("/api/tools/call", &body);
    let status = r.status;
    (status, r.json())
}

fn tool_error(v: &Value) -> &str {
    assert_eq!(v.get("error").and_then(Value::as_bool), Some(true), "expected tool error: {}", json::write(v));
    v.str("content", "")
}

fn tool_ok(v: &Value) -> &str {
    assert_eq!(v.get("error").and_then(Value::as_bool), Some(false), "expected tool ok: {}", json::write(v));
    v.str("content", "")
}

// ------------------------------------------------------------------ /api/tools, settings, upload

#[test]
fn web_api_tools_matches_java_web_api_test() {
    let server = TestServer::start(None);
    let r = server.get("/api/tools");
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    let keys: Vec<String> = v.as_object().unwrap().keys().cloned().collect();
    assert_eq!(keys, ["tools", "settings", "servers", "file"]);
    let names: Vec<&str> = v
        .list("tools")
        .unwrap()
        .iter()
        .map(|t| t.str("name", ""))
        .collect();
    assert_eq!(
        names,
        [
            "web_search",
            "fetch_url",
            "calculator",
            "current_time",
            "describe_image",
            "transcribe_audio",
            "speak",
            "generate_image",
            "edit_image",
            "generate_video"
        ]
    );
    assert_eq!(v.get("settings").unwrap().get("search").unwrap().str("provider", ""), "auto");
    assert_eq!(v.str("file", ""), server.server.tools_config().file().display().to_string());
    let web = v.list("tools").unwrap().iter().find(|t| t.str("name", "") == "web_search").unwrap();
    assert_eq!(web.str("source", ""), "builtin");
    assert_eq!(web.get("enabled").and_then(Value::as_bool), Some(true));
    assert!(web.get("parameters").unwrap().map("properties").unwrap().contains_key("query"));

    let r = server.post_json("/api/tools/call", "{\"name\":\"calculator\",\"arguments\":{\"expression\":\"6*7\"}}");
    assert_eq!(r.status, 200, "{}", r.text());
    let cv = r.json();
    assert_eq!(cv.str("content", ""), "6*7 = 42");
    assert_eq!(cv.get("error").and_then(Value::as_bool), Some(false));
    assert!(cv.get("millis").and_then(Value::as_i64).is_some());

    let r = server.post_json("/api/tools/call", "{\"name\":\"nope\",\"arguments\":{}}");
    assert_eq!(r.status, 404, "{}", r.text());
    assert_eq!(r.json().str("error", ""), "no tool nope");

    let bad = server.request(
        "PUT",
        "/api/tools/settings",
        Some("{\"search\":{\"provider\":\"bing\",\"maxResults\":5},\"fetch\":{\"maxChars\":8000},\"agent\":{\"maxRounds\":4,\"maxResultChars\":8000,\"timeoutSeconds\":60}}"),
        &[("Content-Type", "application/json")],
    );
    assert_eq!(bad.status, 400, "{}", bad.text());
    assert!(bad.text().contains("search provider must be auto, duckduckgo, searxng or brave"), "{}", bad.text());

    let missing = server.request("PUT", "/api/tools/settings", Some("{}"), &[("Content-Type", "application/json")]);
    assert_eq!(missing.status, 400);
    assert!(missing.text().contains("search, fetch and agent are required"), "{}", missing.text());

    let ok = server.request(
        "PUT",
        "/api/tools/settings",
        Some("{\"search\":{\"provider\":\"auto\",\"maxResults\":5},\"fetch\":{\"maxChars\":8000},\"agent\":{\"maxRounds\":4,\"maxResultChars\":8000,\"timeoutSeconds\":60},\"disabledBuiltins\":[\"calculator\"]}"),
        &[("Content-Type", "application/json")],
    );
    assert_eq!(ok.status, 200, "{}", ok.text());
    let ov = ok.json();
    assert_eq!(ov.get("settings").unwrap().get("agent").unwrap().num("maxRounds", 0), 4);
    let calc = ov.list("tools").unwrap().iter().find(|t| t.str("name", "") == "calculator").unwrap();
    assert_eq!(calc.get("enabled").and_then(Value::as_bool), Some(false));
    let stored = std::fs::read_to_string(server.server.tools_config().file()).unwrap();
    assert!(stored.contains("\"disabledBuiltins\": [\"calculator\"]"), "{stored}");
    let r = server.post_json("/api/tools/call", "{\"name\":\"calculator\",\"arguments\":{\"expression\":\"1+1\"}}");
    assert_eq!(r.status, 404, "disabled builtin is not findable: {}", r.text());

    // re-enable
    let ok = server.request(
        "PUT",
        "/api/tools/settings",
        Some("{\"search\":{\"provider\":\"auto\",\"maxResults\":5},\"fetch\":{\"maxChars\":8000},\"agent\":{\"maxRounds\":6,\"maxResultChars\":8000,\"timeoutSeconds\":60},\"disabledBuiltins\":[]}"),
        &[("Content-Type", "application/json")],
    );
    assert_eq!(ok.status, 200);
    assert_eq!(tool_ok(&call_tool(&server, "calculator", Value::obj([("expression", Value::Str("1+1".into()))])).1), "1+1 = 2");

    // W5 owns /api/tools/mcp* now; an empty request is the controller's 400
    let mcp = server.post_json("/api/tools/mcp", "{}");
    assert_eq!(mcp.status, 400);
    assert_eq!(mcp.json().str("error", ""), "no servers given");
    let mcp2 = server.request("DELETE", "/api/tools/mcp/ghost", None, &[]);
    assert_eq!(mcp2.status, 404);
    assert_eq!(mcp2.json().str("error", ""), "no MCP server ghost");
    let unknown = server.get("/api/tools/nope");
    assert_eq!(unknown.status, 404);
}

#[test]
fn builtin_tools_and_local_http_fetch() {
    let server = TestServer::start(None);
    // web_search validates its argument before any network call
    let (status, v) = call_tool(&server, "web_search", Value::obj([("query", Value::Str("  ".into()))]));
    assert_eq!(status, 200);
    assert_eq!(tool_error(&v), "query is required");

    // current_time formats a valid zone and rejects an unknown one
    let (_, v) = call_tool(&server, "current_time", Value::obj([("timezone", Value::Str("UTC".into()))]));
    let t = tool_ok(&v);
    assert!(t.contains(" (UTC, UTCZ)"), "{t}");
    let (_, v) = call_tool(&server, "current_time", Value::obj([("timezone", Value::Str("Mars/Olympus".into()))]));
    assert_eq!(tool_error(&v), "unknown time zone Mars/Olympus");

    // local HTTP site: /page -> 302 -> /final HTML, /long text, /bin unsupported
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = stop.clone();
    let site = thread::spawn(move || {
        while !stop2.load(Ordering::SeqCst) {
            match listener.accept() {
                Ok((mut s, _)) => {
                    let mut buf = [0u8; 4096];
                    let n = s.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let path = req.lines().next().unwrap_or("").split_whitespace().nth(1).unwrap_or("/");
                    let resp = match path {
                        "/page" => "HTTP/1.1 302 Found\r\nLocation: /final\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string(),
                        "/final" => {
                            let body = "<html><head><title>Test &amp; Page</title></head><body><main><h1>Hello</h1><p>One&nbsp;two<br>three</p><script>bad()</script></main></body></html>";
                            format!("HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
                        }
                        "/long" => {
                            let body = "x".repeat(300);
                            format!("HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
                        }
                        "/bin" => {
                            let body = "binary";
                            format!("HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())
                        }
                        _ => "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string(),
                    };
                    let _ = s.write_all(resp.as_bytes());
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(5)),
                Err(_) => break,
            }
        }
    });

    // default: private addresses refused
    let url = format!("http://127.0.0.1:{port}/page");
    let (_, v) = call_tool(&server, "fetch_url", Value::obj([("url", Value::Str(url.clone()))]));
    let msg = tool_error(&v);
    assert!(msg.contains("is a private address; fetching it is turned off"), "{msg}");
    let (_, v) = call_tool(&server, "fetch_url", Value::obj([("url", Value::Str("file:///etc/passwd".into()))]));
    assert_eq!(tool_error(&v), "only http and https URLs can be fetched");

    // turn private addresses on via the settings endpoint
    let ok = server.request(
        "PUT",
        "/api/tools/settings",
        Some("{\"search\":{\"provider\":\"auto\",\"maxResults\":5},\"fetch\":{\"allowPrivateAddresses\":true,\"maxChars\":8000},\"agent\":{\"maxRounds\":6,\"maxResultChars\":8000,\"timeoutSeconds\":60}}"),
        &[("Content-Type", "application/json")],
    );
    assert_eq!(ok.status, 200, "{}", ok.text());

    let (_, v) = call_tool(&server, "fetch_url", Value::obj([("url", Value::Str(url.clone()))]));
    let text = tool_ok(&v);
    assert_eq!(
        text,
        format!("Title: Test & Page\nURL: http://127.0.0.1:{port}/final\n\nHello\nOne two\nthree")
    );
    let (_, v) = call_tool(
        &server,
        "fetch_url",
        Value::obj([
            ("url", Value::Str(format!("http://127.0.0.1:{port}/long"))),
            ("max_chars", Value::Long(200)),
        ]),
    );
    let text = tool_ok(&v);
    assert!(text.contains(&format!("URL: http://127.0.0.1:{port}/long")), "{text}");
    assert!(text.ends_with("\n\n[truncated at 200 characters]"), "{text}");
    assert!(text.contains(&"x".repeat(200)) && !text.contains(&"x".repeat(201)));
    let (_, v) = call_tool(&server, "fetch_url", Value::obj([("url", Value::Str(format!("http://127.0.0.1:{port}/bin")))]));
    let msg = tool_error(&v);
    assert!(msg.contains("unsupported content type application/octet-stream at"), "{msg}");
    let (_, v) = call_tool(&server, "fetch_url", Value::obj([("url", Value::Str(format!("http://127.0.0.1:{port}/missing")))]));
    assert_eq!(tool_error(&v), format!("HTTP 404 from http://127.0.0.1:{port}/missing"));

    stop.store(true, Ordering::SeqCst);
    let _ = TcpStream::connect(("127.0.0.1", port));
    let _ = site.join();
}

// ------------------------------------------------------------------ chat tool loop with the default registry

#[test]
fn console_chat_uses_the_builtin_registry_by_default() {
    let Some(tok) = tokenizer() else { return };
    let server = TestServer::start(None);
    let call = "<tool_call>\n{\"name\": \"calculator\", \"arguments\": {\"expression\": \"6*7\"}}\n</tool_call>";
    let model = script_model(tok.clone(), 8192, move |prompt| {
        if prompt.contains("42") {
            "It is 42.".to_string()
        } else {
            call.to_string()
        }
    });
    register_model(&server, "fake", &tok, model);
    let r = server.post_json(
        "/api/chat",
        "{\"model\":\"fake\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 6*7?\"}],\"tools\":[\"calculator\",\"web_search\"],\"temperature\":0,\"max_tokens\":128}",
    );
    assert_eq!(r.status, 200, "{}", r.text());
    let events = sse_events(&r.text());
    assert_eq!(
        events[0].list("tools").unwrap().iter().filter_map(Value::as_str).collect::<Vec<_>>(),
        vec!["web_search", "calculator"],
        "available tools in registry order"
    );
    let tool_call = events.iter().find(|e| e.str("type", "") == "tool_call").expect("tool_call event");
    assert_eq!(tool_call.str("name", ""), "calculator");
    let result = events.iter().find(|e| e.str("type", "") == "tool_result").expect("tool_result event");
    assert_eq!(result.str("content", ""), "6*7 = 42");
    assert_eq!(result.get("error").and_then(Value::as_bool), Some(false));
    let deltas: String = events
        .iter()
        .filter(|e| e.str("type", "") == "delta")
        .map(|e| e.str("content", ""))
        .collect();
    assert_eq!(deltas, "It is 42.");
    assert_eq!(events.last().unwrap().str("finish_reason", ""), "stop");

    // disabling calculator removes it from the offered tools
    server
        .request(
            "PUT",
            "/api/tools/settings",
            Some("{\"search\":{\"provider\":\"auto\",\"maxResults\":5},\"fetch\":{\"maxChars\":8000},\"agent\":{\"maxRounds\":6,\"maxResultChars\":8000,\"timeoutSeconds\":60},\"disabledBuiltins\":[\"calculator\"]}"),
            &[("Content-Type", "application/json")],
        );
    let r = server.post_json(
        "/api/chat",
        "{\"model\":\"fake\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[\"calculator\"],\"temperature\":0,\"max_tokens\":16}",
    );
    assert_eq!(r.status, 200);
    let events = sse_events(&r.text());
    assert_eq!(events[0].list("tools").unwrap().len(), 0);
}

// ------------------------------------------------------------------ integrations

#[test]
fn integrations_match_java_configs() {
    let Some(tok) = tokenizer() else { return };
    // no model -> 409 with Java's message
    let server = TestServer::start(None);
    for agent in ["opencode", "continue", "aider", "cline"] {
        let r = server.get(&format!("/api/integrations/{agent}"));
        assert_eq!(r.status, 409, "{agent}: {}", r.text());
        assert!(r.text().contains("no model is loaded: load one first (Models page; for coding use a context of 32768 and 2 slots)"), "{}", r.text());
    }
    let model = script_model(tok.clone(), 8192, |_| "ok".to_string());
    register_model(&server, "fake", &tok, model);

    // opencode
    let r = server.get("/api/integrations/opencode");
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    assert_eq!(v.str("baseUrl", ""), "http://localhost/v1");
    assert_eq!(v.get("apiKeyRequired").and_then(Value::as_bool), Some(false));
    let file = v.str("file", "");
    let expected_file = "{\n  \"$schema\": \"https://opencode.ai/config.json\",\n  \"provider\": {\n    \"jllm\": {\n      \"npm\": \"@ai-sdk/openai-compatible\",\n      \"name\": \"jllm-serve (local)\",\n      \"options\": {\n        \"baseURL\": \"http://localhost/v1\",\n        \"timeout\": false\n      },\n      \"models\": {\n        \"fake\": {\n          \"name\": \"fake (jllm)\",\n          \"limit\": {\n            \"context\": 8192,\n            \"output\": 2048\n          },\n          \"tool_call\": true,\n          \"reasoning\": true,\n          \"options\": {\n            \"enable_thinking\": false\n          }\n        }\n      }\n    }\n  },\n  \"model\": \"jllm/fake\",\n  \"small_model\": \"jllm/fake\"\n}\n";
    assert_eq!(file, expected_file);
    let warnings: Vec<&str> = v.list("warnings").unwrap().iter().map(|w| w.as_str().unwrap()).collect();
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert_eq!(warnings[0], "fake: context is 8192 tokens; opencode's instructions and tool definitions alone take about 11000. Load it with a context of 32768.");
    assert_eq!(warnings[1], "fake: 1 slot. opencode sends a title request with each message, which pushes the conversation out of the KV cache, so the next step prefills everything again. Load it with 2 slots.");

    let raw = server.request(
        "GET",
        "/api/integrations/opencode?raw=true&baseUrl=http%3A%2F%2Fexample.test%2Fv1%2F%2F&model=fake",
        None,
        &[("Host", "example.test:8090"), ("X-Forwarded-Proto", "https"), ("X-Forwarded-Host", "public.test")],
    );
    assert_eq!(raw.status, 200);
    assert_eq!(raw.header("content-type"), "application/json");
    assert_eq!(raw.header("content-disposition"), "inline; filename=\"opencode.json\"");
    assert!(raw.text().contains("\"baseURL\": \"http://example.test/v1\""), "{}", raw.text());
    let unknown = server.get("/api/integrations/opencode?model=nope");
    assert_eq!(unknown.status, 404);
    assert_eq!(unknown.json().str("error", ""), "model 'nope' is not loaded");
    let proxied = server.request(
        "GET",
        "/api/integrations/opencode",
        None,
        &[("Host", "example.test:8090"), ("X-Forwarded-Proto", "https"), ("X-Forwarded-Host", "public.test")],
    );
    assert!(proxied.json().str("baseUrl", "").starts_with("https://public.test/v1") || proxied.json().str("baseUrl", "") == "https://public.test/v1");

    // Continue
    let r = server.get("/api/integrations/continue");
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    let file = v.str("file", "");
    let expected = "# Continue configuration for jllm-serve (http://localhost/v1)\n# Save as ~/.continue/config.yaml, or copy the models into the one you have.\nname: jllm-serve\nversion: 1.0.0\nschema: v1\nmodels:\n  - name: \"fake (jllm)\"\n    provider: openai\n    model: fake\n    apiBase: http://localhost/v1\n    apiKey: jllm\n    roles:\n      - chat\n      - edit\n      - apply\n    capabilities:\n      - tool_use\n    defaultCompletionOptions:\n      contextLength: 8192\n      maxTokens: 2048\n    requestOptions:\n      timeout: 3600 # seconds: a long first prefill on a CPU takes minutes\n      extraBodyProperties:\n        enable_thinking: false # true for hard problems (much slower)\n";
    assert_eq!(file, expected);
    let warnings: Vec<&str> = v.list("warnings").unwrap().iter().map(|w| w.as_str().unwrap()).collect();
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    assert_eq!(warnings[0], "fake: context is 8192 tokens; Continue's agent mode's instructions alone take about 5000. Load it with a context of 32768.");
    assert_eq!(warnings[1], "fake: 1 slot. A side request (autocomplete, a title) pushes the conversation out of the KV cache, so the next step prefills everything again. Load it with 2 slots.");
    let raw = server.request("GET", "/api/integrations/continue?raw=true", None, &[]);
    assert_eq!(raw.status, 200);
    assert_eq!(raw.header("content-type"), "application/yaml;charset=UTF-8");
    assert_eq!(raw.header("content-disposition"), "inline; filename=\"config.yaml\"");
    assert_eq!(raw.text(), expected);

    // aider
    let r = server.get("/api/integrations/aider?file=conf");
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.header("content-type"), "application/yaml;charset=UTF-8");
    assert_eq!(r.header("content-disposition"), "inline; filename=\".aider.conf.yml\"");
    let conf = r.text();
    let expected_conf = "# aider configuration for jllm-serve (http://localhost/v1): save in your repository as .aider.conf.yml\nmodel: openai/fake\nweak-model: openai/fake\nopenai-api-base: http://localhost/v1\nopenai-api-key: jllm\nmodel-metadata-file: .aider.model.metadata.json\nmodel-settings-file: .aider.model.settings.yml\ntimeout: 3600 # seconds: a long first prefill on a CPU takes minutes\nshow-model-warnings: false\nmap-tokens: 1024\n";
    assert_eq!(conf, expected_conf);
    let meta = server.get("/api/integrations/aider?file=metadata");
    assert_eq!(meta.status, 200);
    assert_eq!(meta.header("content-type"), "application/json;charset=UTF-8");
    assert_eq!(meta.header("content-disposition"), "inline; filename=\".aider.model.metadata.json\"");
    let meta_v = json::parse(&meta.text()).unwrap();
    let m = meta_v.get("openai/fake").unwrap();
    assert_eq!(m.num("max_tokens", 0), 2048);
    assert_eq!(m.num("max_input_tokens", 0), 8192);
    assert_eq!(m.num("max_output_tokens", 0), 2048);
    assert_eq!(m.num("input_cost_per_token", 1), 0);
    assert_eq!(m.str("litellm_provider", ""), "openai");
    assert_eq!(m.str("mode", ""), "chat");
    let settings = server.get("/api/integrations/aider?file=settings");
    assert_eq!(settings.header("content-type"), "application/yaml;charset=UTF-8");
    assert_eq!(settings.header("content-disposition"), "inline; filename=\".aider.model.settings.yml\"");
    let expected_settings = "# aider model settings for jllm-serve: save in your repository as .aider.model.settings.yml\n- name: openai/fake\n  edit_format: whole\n  use_repo_map: true\n  examples_as_sys_msg: true\n  extra_params:\n    max_tokens: 2048\n    extra_body:\n      enable_thinking: false # true for hard problems (much slower)\n";
    assert_eq!(settings.text(), expected_settings);
    let all = server.get("/api/integrations/aider");
    let av = all.json();
    let files = av.get("files").unwrap();
    assert_eq!(files.str(".aider.conf.yml", ""), expected_conf);
    assert_eq!(files.str(".aider.model.metadata.json", ""), format!("{}\n", ToolsConfig::pretty(&meta_v, 0)));
    assert_eq!(files.str(".aider.model.settings.yml", ""), expected_settings);
    assert_eq!(av.list("warnings").unwrap().len(), 0);
    let cont_raw = server.get("/api/integrations/continue?raw=true");
    assert_eq!(cont_raw.status, 200);
    assert!(cont_raw.text().starts_with("# Continue configuration for jllm-serve"));
    let bad = server.get("/api/integrations/aider?file=bogus");
    assert_eq!(bad.status, 400);
    assert_eq!(bad.json().str("error", ""), "file must be conf, metadata or settings");

    // Cline
    let r = server.get("/api/integrations/cline");
    assert_eq!(r.status, 200, "{}", r.text());
    let v = r.json();
    assert_eq!(v.str("provider", ""), "OpenAI Compatible");
    assert_eq!(v.str("baseUrl", ""), "http://localhost/v1");
    assert_eq!(v.str("apiKey", ""), "jllm");
    assert_eq!(v.get("supportsImages").and_then(Value::as_bool), Some(false));
    let m = &v.list("models").unwrap()[0];
    assert_eq!(m.str("modelId", ""), "fake");
    assert_eq!(m.num("contextWindow", 0), 8192);
    assert_eq!(m.num("maxOutputTokens", 0), 2048);
    assert_eq!(m.get("thinkingTemplate").and_then(Value::as_bool), Some(true));
    let warnings: Vec<&str> = v.list("warnings").unwrap().iter().map(|w| w.as_str().unwrap()).collect();
    assert_eq!(warnings.len(), 3, "{warnings:?}");
    assert_eq!(warnings[0], "fake: context is 8192 tokens; Cline's instructions alone take about 12000. Load it with a context of 32768.");
    assert_eq!(warnings[2], "Cline cannot send enable_thinking: Qwen3 thinks unless chat.thinking is false (Settings page), which makes every step several times slower on a CPU.");

    // API key changes the generated key and options
    let dir = tempfile::tempdir().unwrap();
    let props = WebProperties {
        settings_file: dir.path().join("jllm-web.properties").display().to_string(),
        tools_file: dir.path().join("jllm-web-tools.json").display().to_string(),
        api_key: "secret".into(),
        kv_cache: false,
        kv_cache_dir: dir.path().join("kv-cache").display().to_string(),
        model_dirs: Vec::new(),
        ..WebProperties::defaults()
    };
    let server2 = Arc::new(ConsoleServer::new(props, "127.0.0.1", 0, Options::defaults()).unwrap());
    let port = server2.port();
    let s2 = server2.clone();
    thread::spawn(move || s2.serve());
    let eos = tok.token_id("<|im_end|>");
    let m2 = script_model(tok.clone(), 20000, |_| "ok".to_string());
    let eng = engine_for(tok.clone(), m2, eos);
    server2.models().register_for_test("big", eng);
    let get = |path: &str| {
        let mut raw = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret\r\nConnection: close\r\n\r\n");
        let _ = &mut raw;
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        s.write_all(raw.as_bytes()).unwrap();
        read_response(&mut s).unwrap()
    };
    let oc = json::parse(&get("/api/integrations/opencode").text()).unwrap();
    let file = oc.str("file", "");
    assert!(file.contains("\"apiKey\": \"{env:JLLM_API_KEY}\""), "{file}");
    assert_eq!(file.lines().filter(|l| l.contains("apiKey")).count(), 1);
    assert_eq!(oc.get("apiKeyRequired").and_then(Value::as_bool), Some(true));
    let raw_cont = get("/api/integrations/continue?raw=true");
    assert_eq!(raw_cont.status, 200);
    let raw_text = raw_cont.text();
    assert!(raw_text.contains("apiKey: REPLACE_WITH_JLLM_API_KEY # the console's jllm.web.api-key"), "{raw_text}");
    let cline2 = json::parse(&get("/api/integrations/cline").text()).unwrap();
    assert_eq!(cline2.str("apiKey", ""), "(your jllm.web.api-key)");
    server2.close();
}

// ------------------------------------------------------------------ /api/images and image tools

struct ByteResp {
    status: u16,
    body: Vec<u8>,
}

fn post_bytes(port: u16, path: &str, body: &[u8]) -> ByteResp {
    let mut raw = format!("POST {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: {}\r\n\r\n", body.len()).into_bytes();
    raw.extend_from_slice(body);
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.write_all(&raw).unwrap();
    let r = read_response(&mut s).unwrap();
    ByteResp { status: r.status, body: r.body }
}

#[test]
fn image_upload_and_image_tools() {
    let server = TestServer::start(None);
    let png = std::fs::read(fixture_media("media/vision/png_rgb8_1x1.png"));
    let png = match png {
        Ok(p) => p,
        Err(_) => {
            eprintln!("SKIPPED: media/vision/png_rgb8_1x1.png is absent");
            return;
        }
    };
    let r = post_bytes(server.port, "/api/images", &png);
    assert_eq!(r.status, 200, "{}", String::from_utf8_lossy(&r.body));
    let v = json::parse(&String::from_utf8_lossy(&r.body)).unwrap();
    let id = v.str("id", "").to_string();
    assert!(id.starts_with("img-") && id.len() == 16, "{id}");
    assert_eq!(v.num("bytes", 0), png.len() as i64);
    let r2 = post_bytes(server.port, "/api/images", &png);
    assert_eq!(r2.status, 200);
    let v2 = json::parse(&String::from_utf8_lossy(&r2.body)).unwrap();
    assert_eq!(v2.str("id", ""), id, "the same picture keeps its id");
    assert_eq!(server.server.chat_images().lock().unwrap().size(), 1);

    let r = post_bytes(server.port, "/api/images", b"not a picture");
    assert_eq!(r.status, 400);
    let v = json::parse(&String::from_utf8_lossy(&r.body)).unwrap();
    assert!(v.get("error").unwrap().str("type", "") == "invalid_request_error");

    server.update_setting("vision.max-image-bytes", "10");
    let r = post_bytes(server.port, "/api/images", &png);
    assert_eq!(r.status, 413);
    let v = json::parse(&String::from_utf8_lossy(&r.body)).unwrap();
    assert!(v.get("error").unwrap().str("message", "").contains("the picture is larger than the limit of 10 bytes (vision.max-image-bytes)"), "{:?}", v);
    server.reset_setting("vision.max-image-bytes");

    // image tools without a model
    let (status, v) = call_tool(&server, "generate_image", Value::obj([("prompt", Value::Str("a cat".into()))]));
    assert_eq!(status, 200);
    assert_eq!(
        tool_error(&v),
        "no image model is loaded; ask the user to load one on the Models page (for example stabilityai/sd-turbo)"
    );
    let (_, v) = call_tool(&server, "edit_image", Value::obj([("image", Value::Str("x".into()))]));
    assert_eq!(tool_error(&v), "prompt is required");
    let (_, v) = call_tool(
        &server,
        "edit_image",
        Value::obj([("prompt", Value::Str("make it blue".into())), ("image", Value::Str("nope".into()))]),
    );
    assert_eq!(
        tool_error(&v),
        "image must be the link of a picture generated earlier (/v1/images/files/<id>.png)"
    );
    let (_, v) = call_tool(&server, "describe_image", Value::obj([("image", Value::Str("x".into()))]));
    assert_eq!(
        tool_error(&v),
        "no vision model is loaded: load a vision-language GGUF model together with its mmproj file (Models tab) and try again"
    );
    let (_, v) = call_tool(&server, "describe_image", Value::obj([("image", Value::Str(" ".into()))]));
    assert_eq!(
        tool_error(&v),
        "the argument \"image\" is required (a URL or an uploaded image id)"
    );

    // tiny-sd image model from the committed fixtures
    let model_dir = fixture_media("media/diffusion/repo/tiny-sd");
    if !model_dir.join("unet").is_dir() {
        eprintln!("SKIPPED: tiny-sd diffusion fixture is absent");
        return;
    }
    let pipe = ImagePipeline::new(&model_dir, Devices::cpu_with_threads(2), None).unwrap();
    server
        .server
        .image_service()
        .register("tiny-sd", "tiny-sd", pipe, std::collections::BTreeMap::new(), 0.0);

    let (_, v) = call_tool(
        &server,
        "generate_image",
        Value::obj([
            ("prompt", Value::Str("a cat".into())),
            ("size", Value::Str("64x64".into())),
            ("steps", Value::Long(2)),
            ("seed", Value::Long(7)),
        ]),
    );
    let text = tool_ok(&v).to_string();
    assert!(text.starts_with("Generated 1 image with tiny-sd (64x64, seed 7, "), "{text}");
    assert!(text.contains("):\n![generated image 1](/v1/images/files/"), "{text}");
    assert!(text.ends_with("The picture is shown to the user in the chat. Pass its link as `image` to edit_image to change it."), "{text}");
    let link = text.split("](").nth(1).unwrap().split(')').next().unwrap().to_string();
    assert!(link.starts_with("/v1/images/files/") && link.ends_with(".png"), "{link}");

    let (_, v) = call_tool(
        &server,
        "edit_image",
        Value::obj([
            ("image", Value::Str(link.clone())),
            ("prompt", Value::Str("a blue cat".into())),
            ("steps", Value::Long(1)),
            ("seed", Value::Long(7)),
            (
                "region",
                Value::obj([
                    ("x", Value::Double(0.0)),
                    ("y", Value::Double(0.0)),
                    ("width", Value::Double(0.5)),
                    ("height", Value::Double(0.5)),
                ]),
            ),
        ]),
    );
    let text = tool_ok(&v).to_string();
    assert!(text.starts_with("Generated 1 image with tiny-sd (64x64, seed 7, "), "{text}");
    assert!(text.contains("![generated image 1](/v1/images/files/"), "{text}");
    assert_eq!(server.server.image_service().loaded()[0].images(), 2);
}

// ------------------------------------------------------------------ describe_image with the tiny vision projector and a scripted model

struct VisionSlot {
    generated: usize,
}

impl SlotState for VisionSlot {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct VisionScriptModel {
    vocab: usize,
    tokens: Vec<i32>,
}

impl Model for VisionScriptModel {
    fn name(&self) -> &str {
        "vision-script"
    }
    fn context_length(&self) -> usize {
        4096
    }
    fn max_batch(&self) -> usize {
        64
    }
    fn new_slot(&self) -> jllm_base::Result<Box<dyn SlotState>> {
        Ok(Box::new(VisionSlot { generated: 0 }))
    }
    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> jllm_base::Result<()> {
        let s = slot.as_any_mut().downcast_mut::<VisionSlot>().unwrap();
        if pos == 0 || tokens.len() > 1 {
            s.generated = 0;
        }
        self.emit(s, logits);
        Ok(())
    }
    fn supports_embeds(&self) -> bool {
        true
    }
    fn forward_embeds(
        &self,
        slot: &mut dyn SlotState,
        _embeds: &[f32],
        _n: usize,
        _pos: usize,
        _deepstack: Option<&[&[f32]]>,
        logits: Option<&mut [f32]>,
    ) -> jllm_base::Result<()> {
        let s = slot.as_any_mut().downcast_mut::<VisionSlot>().unwrap();
        self.emit(s, logits);
        Ok(())
    }
    fn set_rope_positions(
        &self,
        _slot: &mut dyn SlotState,
        _from: usize,
        _p: Option<&jllm_model::rope::RopePositions>,
    ) -> jllm_base::Result<bool> {
        Ok(true)
    }
}

impl VisionScriptModel {
    fn emit(&self, s: &mut VisionSlot, logits: Option<&mut [f32]>) {
        if let Some(out) = logits {
            out.fill(0.0);
            let id = if s.generated < self.tokens.len() {
                let id = self.tokens[s.generated];
                s.generated += 1;
                id
            } else {
                0
            };
            if id >= 0 && (id as usize) < out.len() && id < self.vocab as i32 {
                out[id as usize] = 1.0;
            } else if self.vocab > 1 {
                out[1] = 1.0;
            }
        }
    }
}

#[test]
fn describe_image_uses_a_vision_projector_and_media_chat() {
    let tiny_dir = fixture_media("media/vision/tiny");
    let text_gguf = tiny_dir.join("tiny-vl.gguf");
    let proj = tiny_dir.join("mmproj-tiny-vl.gguf");
    let img_rgb = tiny_dir.join("tiny-vl-image.rgb");
    if !text_gguf.is_file() || !proj.is_file() || !img_rgb.is_file() {
        eprintln!("SKIPPED: tiny vision fixtures are absent");
        return;
    }
    let gm = GgufModel::open(&text_gguf).unwrap();
    let arch = gm.architecture().clone();
    let tok = Arc::new(gm.tokenizer().unwrap());
    let vc = Arc::new(
        VisionContext::open(&proj, tok.clone(), &arch, VisionOptions::new("cpu", 2, Limits::NONE, 16)).unwrap(),
    );
    let mut out_ids = tok.encode("cat");
    if out_ids.is_empty() || out_ids[0] == 0 {
        out_ids = vec![1];
    }
    let model = Arc::new(VisionScriptModel { vocab: tok.vocab_size(), tokens: out_ids });
    let core = Core {
        architecture: arch.core().architecture.clone(),
        model_type: arch.core().model_type.clone(),
        dim: 64,
        layers: 1,
        vocab_size: tok.vocab_size(),
        norm_eps: 1e-5,
        tied_embeddings: false,
        bos_token_id: -1,
        eos_token_ids: vec![0],
        max_positions: 4096,
        embed_scale: 1.0,
        final_softcap: 0.0,
        norm_plus_one: false,
        description: String::new(),
    };
    let template = ChatTemplate::for_model_type_with(&arch.core().model_type, Some(&tok)).unwrap();
    let engine = Arc::new(
        Engine::builder(Backend::new(model).unwrap(), tok.clone(), &core, &[0])
            .template(template)
            .build()
            .unwrap(),
    );
    engine.set_vision(Some(vc as Arc<dyn MediaVision>), false);
    let server = TestServer::start(None);
    server.server.models().register_for_test("vision", engine.clone());

    // upload a PNG built from the tiny RGB fixture
    let rgb = std::fs::read(&img_rgb).unwrap();
    let img = jllm_media::diffusion::imaging::Image::new(20, 12, rgb).unwrap();
    let png = jllm_media::diffusion::imaging::png(&img);
    let up = post_bytes(server.port, "/api/images", &png);
    assert_eq!(up.status, 200);
    let upv = json::parse(&String::from_utf8_lossy(&up.body)).unwrap();
    let id = upv.str("id", "").to_string();

    let (status, v) = call_tool(
        &server,
        "describe_image",
        Value::obj([
            ("image", Value::Str(id)),
            ("question", Value::Str("What is in the picture?".into())),
            ("model", Value::Str("vision".into())),
        ]),
    );
    assert_eq!(status, 200);
    let content = tool_ok(&v);
    assert_eq!(content, "cat");
}

// ------------------------------------------------------------------ audio tools with fake models

struct Tone;

impl SpeechModel for Tone {
    fn sample_rate(&self) -> i32 {
        24000
    }
    fn voices(&self) -> Vec<String> {
        vec!["a".into(), "b".into()]
    }
    fn describe(&self) -> String {
        "tone".into()
    }
    fn synthesize(&self, text: &str, _voice: Option<&str>, _o: &SpeechOptions, _hooks: &mut dyn SpeechHooks) -> jllm_base::Result<Vec<f32>> {
        let n = text.chars().count() * 1200;
        let hz = if _voice.is_none() { 300.0 } else { 500.0 };
        Ok((0..n)
            .map(|i| (0.3 * (2.0 * std::f64::consts::PI * hz * i as f64 / 24000.0).sin()) as f32)
            .collect())
    }
}

struct FakeStt;

impl SpeechToText for FakeStt {
    fn backend(&self) -> String {
        "fake".into()
    }
    fn description(&self) -> String {
        "fake stt".into()
    }
    fn transcribe(
        &self,
        audio: &[f32],
        o: &TranscribeOptions,
        _hooks: &mut dyn jllm_media::audio::whisper_transcriber::TranscribeHooks,
    ) -> jllm_base::Result<Transcript> {
        Ok(Transcript {
            language: "en".into(),
            task: if o.translate { "translate".into() } else { "transcribe".into() },
            duration: audio.len() as f64 / 16000.0,
            text: "Hello there".into(),
            segments: vec![jllm_media::audio::Segment {
                id: 0,
                seek: 0,
                start: 0.0,
                end: 1.25,
                text: " Hello there".into(),
                tokens: vec![],
                temperature: 0.0,
                avg_logprob: 0.0,
                compression_ratio: 1.0,
                no_speech_prob: 0.0,
                words: vec![],
            }],
            language_probs: vec![],
        })
    }
}

#[test]
fn audio_tools_transcribe_and_speak_with_fakes() {
    let server = TestServer::start(None);
    // no audio models yet: Java's "no ... model is loaded" errors are tool errors
    let (_, v) = call_tool(&server, "speak", Value::obj([("text", Value::Str("hello".into()))]));
    assert!(tool_error(&v).starts_with("no text-to-speech model is loaded: load one"), "{}", tool_error(&v));
    let (_, v) = call_tool(&server, "transcribe_audio", Value::obj([("audio_id", Value::Str("nope".into()))]));
    assert_eq!(tool_error(&v), "no audio clip nope (clips are kept for a few hours)");
    let audio = server.server.audio_service();
    audio.models().add_stt("stt", "fake", Arc::new(FakeStt)).unwrap();
    audio.models().add_tts("tts", "fake", "fake", Arc::new(Tone)).unwrap();
    let wav_bytes = wav::write16(&[0.0f32; 16000], 16000);
    let clip = audio.store().lock().unwrap().put(&wav_bytes, 16000, 1.0, "upload");

    let (status, v) = call_tool(&server, "transcribe_audio", Value::obj([("audio_id", Value::Str(format!("[audio:{}]", clip.id)))]));
    assert_eq!(status, 200);
    assert_eq!(tool_ok(&v), "Hello there");
    let (_, v) = call_tool(
        &server,
        "transcribe_audio",
        Value::obj([
            ("audio_id", Value::Str(clip.id.clone())),
            ("timestamps", Value::Bool(true)),
        ]),
    );
    assert_eq!(tool_ok(&v), "[00:00.00] Hello there");
    let (_, v) = call_tool(&server, "transcribe_audio", Value::obj([("audio_id", Value::Str("".into()))]));
    assert_eq!(tool_error(&v), "audio_id is required");
    let (_, v) = call_tool(&server, "transcribe_audio", Value::obj([("audio_id", Value::Str("missing".into()))]));
    assert_eq!(tool_error(&v), "no audio clip missing (clips are kept for a few hours)");

    let (_, v) = call_tool(&server, "speak", Value::obj([("text", Value::Str("hello".into()))]));
    let text = tool_ok(&v).to_string();
    assert!(text.starts_with("Spoke 5 characters (0.3 s of audio). [audio:"), "{text}");
    assert!(text.ends_with(']'));
    let id = text.split("[audio:").nth(1).unwrap().trim_end_matches(']').to_string();
    assert_eq!(id.len(), 16);
    assert_eq!(audio.store().lock().unwrap().get(&id).unwrap().sample_rate, 24000);
    let (_, v) = call_tool(&server, "speak", Value::obj([("text", Value::Str("hello".into())), ("voice", Value::Str("default".into()))]));
    assert!(tool_ok(&v).starts_with("Spoke 5 characters"));
    let (_, v) = call_tool(&server, "speak", Value::obj([("text", Value::Str("hello".into())), ("voice", Value::Str("zz".into()))]));
    assert_eq!(tool_error(&v), "unknown voice 'zz'; available: [a, b]");
    let (_, v) = call_tool(&server, "speak", Value::obj([("text", Value::Str("hello".into())), ("speed", Value::Long(9))]));
    assert_eq!(tool_error(&v), "speed must be between 0.25 and 4");
    let (_, v) = call_tool(&server, "speak", Value::obj([("text", Value::Str(" ".into()))]));
    assert_eq!(tool_error(&v), "text is required");

    // the dynamic voices note in the tool description
    let ov = server.get("/api/tools").json();
    let speak = ov.list("tools").unwrap().iter().find(|t| t.str("name", "") == "speak").unwrap();
    assert!(speak.str("description", "").ends_with(" Voices: a, b (omit voice for the default)."), "{}", speak.str("description", ""));
}

// ------------------------------------------------------------------ video tool with the tiny AnimateDiff fixtures

#[test]
fn generate_video_tool_with_tiny_pipeline_and_disabled_switch() {
    let server = TestServer::start(None);
    let (status, v) = call_tool(&server, "generate_video", Value::obj([("prompt", Value::Str("a cat".into()))]));
    assert_eq!(status, 200);
    assert_eq!(
        tool_error(&v),
        "no video model is loaded; ask the user to load one on the Models page (for example guoyww/animatediff-motion-adapter-v1-5-2)"
    );
    let base = fixture_media("media/diffusion/repo/tiny-sd");
    let adapter = fixture_media("media/diffusion/repo/tiny-motion-adapter");
    if !base.join("unet").is_dir() || !adapter.is_dir() {
        eprintln!("SKIPPED: tiny-sd / tiny-motion-adapter diffusion fixtures are absent");
        return;
    }
    let pipe = VideoPipeline::new(&base, &adapter, Devices::cpu_with_threads(2)).unwrap();
    server.server.video_service().register(
        "tiny-video",
        "tiny-video",
        "tiny-sd",
        pipe,
        std::collections::BTreeMap::new(),
        0.0,
    );
    server.update_setting("video.format", "webp");
    let (_, v) = call_tool(
        &server,
        "generate_video",
        Value::obj([
            ("prompt", Value::Str("a cat".into())),
            ("size", Value::Str("64x64".into())),
            ("num_frames", Value::Long(1)),
            ("steps", Value::Long(1)),
            ("seed", Value::Long(7)),
        ]),
    );
    let text = tool_ok(&v).to_string();
    assert!(text.starts_with("Generated a video with tiny-video (64x64, 1 frames at 8.0 fps, seed 7, "), "{text}");
    assert!(text.contains("):\n![generated video](/v1/videos/files/"), "{text}");
    assert!(text.ends_with(".webp)\nThe clip is shown to the user in the chat."), "{text}");
    let url = text.split("](").nth(1).unwrap().split(')').next().unwrap();
    let id = url.rsplit('/').next().unwrap().trim_end_matches(".webp");
    assert!(server.server.video_service().store().lock().unwrap().get(id).is_some());
    assert_eq!(server.server.video_service().loaded()[0].videos(), 1);
    let (_, v) = call_tool(
        &server,
        "generate_video",
        Value::obj([
            ("prompt", Value::Str("x".into())),
            ("size", Value::Str("65x65".into())),
        ]),
    );
    assert!(tool_error(&v).contains("multiple of"), "{}", tool_error(&v));

    // video.enabled=false hides the tool from /api/tools and the registry; the tool itself also refuses
    server.update_setting("video.enabled", "false");
    let ov = server.get("/api/tools").json();
    assert!(ov.list("tools").unwrap().iter().all(|t| t.str("name", "") != "generate_video"));
    let r = server.post_json("/api/tools/call", "{\"name\":\"generate_video\",\"arguments\":{\"prompt\":\"x\"}}");
    assert_eq!(r.status, 404);
    assert_eq!(r.json().str("error", ""), "no tool generate_video");
    let tool = jllm_server::console::media_tools::video_tool(
        server.server.video_service().clone(),
        server.server.settings().clone(),
    );
    let mut args = IndexMap::new();
    args.insert("prompt".into(), Value::Str("x".into()));
    use jllm_server::console::Tool;
    assert_eq!(
        tool.call(&args).unwrap_err(),
        "video generation is switched off (video.enabled=false)"
    );
}
