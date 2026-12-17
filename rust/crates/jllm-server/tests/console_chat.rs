//! W3 console chat tests: `/api/chat` streaming event order, the tool loop seam (`ToolRegistry`), `<think>` splitting
//! through the real engine, validation errors, and the recorded `/api/chat` stream replay.

mod chat_common;
use chat_common::*;

use indexmap::IndexMap;
use jllm_base::{json, Value};
use jllm_server::console::{Agent, Tool, ToolOutcome, ToolRegistry};
use std::sync::{Arc, Mutex};

struct WeatherTool;

impl Tool for WeatherTool {
    fn name(&self) -> &str {
        "weather"
    }
    fn description(&self) -> &str {
        "Weather lookup"
    }
    fn parameters(&self) -> Value {
        Value::obj([
            ("type", Value::Str("object".into())),
            (
                "properties",
                Value::obj([("city", Value::obj([("type", Value::Str("string".into()))]))]),
            ),
            ("required", Value::Array(vec![Value::Str("city".into())])),
        ])
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn call(&self, arguments: &IndexMap<String, Value>) -> Result<String, String> {
        let city = arguments.get("city").and_then(Value::as_str).unwrap_or("?");
        Ok(format!("sunny in {city}"))
    }
}

struct FakeRegistry {
    tools: Vec<Arc<dyn Tool>>,
    calls: Mutex<Vec<(String, IndexMap<String, Value>)>>,
}

impl FakeRegistry {
    fn new(tools: Vec<Arc<dyn Tool>>) -> Arc<FakeRegistry> {
        Arc::new(FakeRegistry { tools, calls: Mutex::new(Vec::new()) })
    }
    fn calls(&self) -> Vec<(String, IndexMap<String, Value>)> {
        self.calls.lock().unwrap().clone()
    }
}

impl ToolRegistry for FakeRegistry {
    fn available(&self) -> Vec<Arc<dyn Tool>> {
        self.tools.clone()
    }
    fn call(&self, tool: &Arc<dyn Tool>, arguments: &IndexMap<String, Value>) -> ToolOutcome {
        self.calls.lock().unwrap().push((tool.name().to_string(), arguments.clone()));
        let agent = Agent { max_rounds: 6, max_result_chars: 8000, timeout_seconds: 60 };
        jllm_server::console::tools::call_with_limits(tool.clone(), arguments.clone(), &agent)
    }
}

fn keys_in_order(v: &Value) -> Vec<String> {
    v.as_object().map(|m| m.keys().cloned().collect()).unwrap_or_default()
}

#[test]
fn console_chat_streams_the_tool_loop_like_java() {
    let Some(tok) = tokenizer() else { return };
    let server = TestServer::start(None);
    let call = "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
    let model = script_model(tok.clone(), 8192, move |prompt| {
        if prompt.contains("sunny") {
            "It is sunny.".to_string()
        } else {
            call.to_string()
        }
    });
    register_model(&server, "fake", &tok, model);
    let registry = FakeRegistry::new(vec![Arc::new(WeatherTool)]);
    server.server.set_tool_registry(registry.clone());
    let r = server.post_json(
        "/api/chat",
        "{\"model\":\"fake\",\"messages\":[{\"role\":\"user\",\"content\":\"Weather in Paris?\"}],\"tools\":[\"weather\"],\"temperature\":0,\"max_tokens\":120}",
    );
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.header("content-type"), "text/event-stream;charset=UTF-8");
    assert_eq!(r.header("cache-control"), "no-cache");
    assert_eq!(r.header("x-accel-buffering"), "no");
    let events = sse_events(&r.text());
    assert!(!events.is_empty(), "events: {}", r.text());
    assert_eq!(keys_in_order(&events[0]), ["type", "model", "tools"]);
    assert_json_eq(&events[0], &json::parse("{\"type\":\"start\",\"model\":\"fake\",\"tools\":[\"weather\"]}").unwrap(), "start event");

    let kinds: Vec<&str> = events.iter().map(|e| e.str("type", "")).collect();
    let pos = |k: &str| kinds.iter().position(|x| *x == k).unwrap_or_else(|| panic!("missing {k} in {kinds:?}"));
    assert!(pos("start") == 0);
    assert!(pos("usage") < pos("tool_call"));
    assert!(pos("tool_call") < pos("tool_result"));
    assert!(pos("tool_result") < pos("done"));
    assert_eq!(kinds.iter().filter(|x| **x == "usage").count(), 2, "{kinds:?}");

    let tool_call = events.iter().find(|e| e.str("type", "") == "tool_call").unwrap();
    assert_eq!(keys_in_order(tool_call), ["type", "id", "name", "arguments"]);
    assert!(tool_call.str("id", "").starts_with("call_"));
    assert_eq!(tool_call.str("name", ""), "weather");
    assert_eq!(json::write(tool_call.get("arguments").unwrap()), "{\"city\":\"Paris\"}");

    let tool_result = events.iter().find(|e| e.str("type", "") == "tool_result").unwrap();
    assert_eq!(keys_in_order(tool_result), ["type", "id", "name", "content", "error", "ms"]);
    assert_eq!(tool_result.str("content", ""), "sunny in Paris");
    assert_eq!(tool_result.get("error").unwrap().as_bool(), Some(false));

    // the assistant tool-call message is an OpenAI message before the tool result message
    let messages: Vec<&Value> = events
        .iter()
        .filter(|e| e.str("type", "") == "message")
        .map(|e| e.get("message").unwrap())
        .collect();
    assert_eq!(messages.len(), 3, "{messages:?}");
    assert_eq!(messages[0].str("role", ""), "assistant");
    assert!(messages[0].list("tool_calls").unwrap().len() == 1);
    assert_eq!(messages[1].str("role", ""), "tool");
    assert_eq!(messages[1].str("content", ""), "sunny in Paris");
    assert_eq!(messages[2].str("role", ""), "assistant");
    assert_eq!(messages[2].str("content", ""), "It is sunny.");

    let deltas: String = events
        .iter()
        .filter(|e| e.str("type", "") == "delta")
        .map(|e| e.str("content", ""))
        .collect();
    assert_eq!(deltas, "It is sunny.", "the raw <tool_call> must never be streamed");
    assert_eq!(events.last().unwrap().str("finish_reason", ""), "stop");
    assert_eq!(registry.calls().len(), 1);
    assert_eq!(registry.calls()[0].0, "weather");
    assert_eq!(registry.calls()[0].1.get("city"), Some(&Value::Str("Paris".into())));
}

#[test]
fn console_chat_with_missing_registry_skips_unknown_tools_like_java() {
    let Some(tok) = tokenizer() else { return };
    let server = TestServer::start(None);
    let call = "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
    let model = script_model(tok.clone(), 8192, move |_| call.to_string());
    register_model(&server, "fake", &tok, model);
    // empty registry (EmptyTools): Java ToolRegistry.select skips unknown names and offers no tools
    server.server.set_tool_registry(Arc::new(jllm_server::console::EmptyTools));
    let r = server.post_json(
        "/api/chat",
        "{\"model\":\"fake\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":[\"web_search\"],\"temperature\":0,\"max_tokens\":128}",
    );
    assert_eq!(r.status, 200, "{}", r.text());
    let events = sse_events(&r.text());
    assert_json_eq(
        &events[0],
        &json::parse("{\"type\":\"start\",\"model\":\"fake\",\"tools\":[]}").unwrap(),
        "start with no offered tools",
    );
    assert!(events.iter().all(|e| e.str("type", "") != "tool_call"), "{events:?}");
    let deltas: String = events
        .iter()
        .filter(|e| e.str("type", "") == "delta")
        .map(|e| e.str("content", ""))
        .collect();
    assert_eq!(deltas, call, "no tools block is added, so the call is plain assistant text");
    assert_eq!(events.last().unwrap().str("finish_reason", ""), "stop");
}

#[test]
fn console_chat_validation_matches_java() {
    let server = TestServer::start(None);
    let r = server.post_json("/api/chat", "{\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    assert_eq!(r.status, 404);
    assert_eq!(r.json().get("error").unwrap().str("code", ""), "model_not_found");

    let r = server.request("POST", "/api/chat", Some("{}"), &[("Content-Type", "text/plain")]);
    assert_eq!(r.status, 415);
    assert_eq!(r.text(), "{\"error\":{\"message\":\"Content-Type must be application/json\",\"type\":\"invalid_request_error\"}}");

    let r = server.post_json("/api/chat", "{nope");
    assert_eq!(r.status, 400);
    assert!(r.text().contains("\"message\":\"invalid JSON:"), "{}", r.text());

    let Some(tok) = tokenizer() else { return };
    let model = script_model(tok.clone(), 8192, |_| " hello".to_string());
    register_model(&server, "fake", &tok, model);

    let r = server.post_json("/api/chat", "{\"model\":\"fake\"}");
    assert_eq!(r.status, 400);
    assert_eq!(r.text(), "{\"error\":{\"message\":\"'messages' is required\",\"type\":\"invalid_request_error\"}}");

    let r = server.post_json(
        "/api/chat",
        "{\"model\":\"fake\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":0}",
    );
    assert_eq!(r.status, 400);
    assert_eq!(r.text(), "{\"error\":{\"message\":\"max_tokens must be at least 1\",\"type\":\"invalid_request_error\"}}");

    let r = server.post_json(
        "/api/chat",
        "{\"model\":\"fake\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"priority\":\"urgent\"}",
    );
    assert_eq!(r.status, 400);
    assert!(r.text().contains("priority must be 'interactive' or 'background'"), "{}", r.text());

    let r = server.post_json(
        "/api/chat",
        "{\"model\":\"fake\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"tools\":\"not-an-array\"}",
    );
    // Json.list returns null for a non-array: Java ignores it (no tools) and the request runs
    assert_eq!(r.status, 200, "{}", r.text());
}

#[test]
fn console_chat_replays_recorded_streams() {
    let Some(tok) = tokenizer() else { return };
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/console/chat_streams.json");
    if !path.is_file() {
        eprintln!("SKIPPED: fixture {} not present", path.display());
        return;
    }
    let text = std::fs::read_to_string(&path).unwrap();
    let fixture = json::parse(&text).unwrap();
    for case in fixture.as_array().expect("fixture array") {
        let name = case.str("name", "case");
        let server = TestServer::start(None);
        let script = case.str("script", "").to_string();
        let model = script_model(tok.clone(), 8192, move |_| script.clone());
        register_model(&server, "fake", &tok, model);
        let r = server.post_json("/api/chat", case.str("request", ""));
        assert_eq!(r.status, 200, "{name}: {}", r.text());
        if let Some(body) = case.get("response").and_then(Value::as_str) {
            assert_eq!(r.text(), body, "{name}: recorded raw response");
            continue;
        }
        let got: Vec<Value> = sse_events(&r.text()).iter().map(normalize_transcript).collect();
        let want: Vec<Value> = case
            .list("events")
            .unwrap_or_else(|| panic!("{name}: events"))
            .iter()
            .map(normalize_transcript)
            .collect();
        assert_eq!(
            got.len(),
            want.len(),
            "{name}: event count; got {}\nwant {}",
            json::write(&Value::Array(got.clone())),
            json::write(&Value::Array(want.clone()))
        );
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            assert_eq!(json::write(g), json::write(w), "{name}: event {i}");
        }
    }
}
