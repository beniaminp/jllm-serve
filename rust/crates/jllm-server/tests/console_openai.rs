//! W3 OpenAI controller tests: `/v1/chat/completions` and `/v1/completions` validation, streaming SSE shapes,
//! `<think>` splitting into `reasoning_content`, logprobs/usage, and the ported `ToolCallApiTest` (constrained tool
//! calls with the scripted fake model).

mod chat_common;
use chat_common::*;

use jllm_base::{json, Result as BaseResult, Value};
use jllm_engine::engine::Engine;
use jllm_engine::sampling::TokenTable;
use jllm_model::backend::{Backend, Model, SlotState};
use jllm_model::Core;
use jllm_tokenizer::chat_template::ChatTemplate;
use jllm_tokenizer::Tokenizer;
use std::any::Any;
use std::sync::{Arc, Mutex};

fn only_call(resp: &Value) -> &Value {
    let choice = &resp.list("choices").unwrap()[0];
    assert_eq!(choice.str("finish_reason", ""), "tool_calls", "{}", json::write(resp));
    let calls = choice.get("message").unwrap().list("tool_calls").unwrap();
    assert_eq!(calls.len(), 1, "{}", json::write(resp));
    calls[0].get("function").unwrap()
}

#[test]
fn openai_validation_and_reasoning_content_like_java() {
    let Some(tok) = tokenizer() else { return };
    let server = TestServer::start(None);
    let script = "<think>plan it</think>\n\nThe answer.".to_string();
    let model = script_model(tok.clone(), 8192, move |_| script.clone());
    register_model(&server, "fake", &tok, model);

    // Content-Type and invalid JSON are ChatSupport errors (not the management API's {"error":"..."})
    let r = server.request("POST", "/v1/chat/completions", Some("{}"), &[("Content-Type", "text/plain")]);
    assert_eq!(r.status, 415);
    assert_eq!(r.text(), "{\"error\":{\"message\":\"Content-Type must be application/json\",\"type\":\"invalid_request_error\"}}");
    let r = server.post_json("/v1/completions", "{nope");
    assert_eq!(r.status, 400);
    assert!(r.text().contains("\"message\":\"invalid JSON:"), "{}", r.text());

    // Non-stream chat: reasoning_content is separated, content is the answer (leading blank lines stripped)
    let body = "{\"model\":\"fake\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":0,\"max_tokens\":64}";
    let r = server.post_json("/v1/chat/completions", body);
    assert_eq!(r.status, 200, "{}", r.text());
    let resp = r.json();
    assert_eq!(r.text().split('"').next(), Some("{"));
    let choice = &resp.list("choices").unwrap()[0];
    let msg = choice.get("message").unwrap();
    assert_eq!(
        msg.as_object().unwrap().keys().cloned().collect::<Vec<_>>(),
        ["role", "reasoning_content", "content"]
    );
    assert_eq!(msg.str("role", ""), "assistant");
    assert_eq!(msg.str("reasoning_content", ""), "plan it");
    assert_eq!(msg.str("content", ""), "The answer.");
    assert_eq!(choice.str("finish_reason", ""), "stop");
    assert_eq!(
        resp.as_object().unwrap().keys().cloned().collect::<Vec<_>>(),
        ["id", "object", "created", "model", "choices", "usage"]
    );

    // reasoning_format: none keeps the block inline in content
    let plain = server.post_json(
        "/v1/chat/completions",
        "{\"model\":\"fake\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":0,\"max_tokens\":64,\"reasoning_format\":\"none\"}",
    );
    assert_eq!(plain.status, 200, "{}", plain.text());
    let plain_json = plain.json();
    let plain_msg = plain_json.get("choices").unwrap().as_array().unwrap()[0]
        .get("message")
        .unwrap()
        .clone();
    assert_eq!(plain_msg.as_object().unwrap().keys().cloned().collect::<Vec<_>>(), ["role", "content"]);
    assert_eq!(plain_msg.str("content", ""), "<think>plan it</think>\n\nThe answer.");

    // Streaming: role chunk, reasoning_content deltas, content deltas, finish chunk with inline usage, [DONE]
    let stream_body = "{\"model\":\"fake\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":0,\"max_tokens\":64,\"stream\":true}";
    let r = server.post_json("/v1/chat/completions", stream_body);
    assert_eq!(r.status, 200, "{}", r.text());
    assert_eq!(r.header("content-type"), "text/event-stream;charset=UTF-8");
    assert_eq!(r.header("cache-control"), "no-cache");
    assert_eq!(r.header("x-accel-buffering"), "no");
    assert!(r.text().ends_with("data: [DONE]\n\n"), "{}", r.text());
    let events = sse_events(&r.text());
    assert_eq!(events[0].str("object", ""), "chat.completion.chunk");
    let first_choice = &events[0].list("choices").unwrap()[0];
    assert_eq!(first_choice.str("finish_reason", "x"), "x");
    assert_eq!(first_choice.get("delta").unwrap().str("role", ""), "assistant");
    assert_eq!(first_choice.get("delta").unwrap().str("content", ""), "");
    let mut reasoning = String::new();
    let mut content = String::new();
    for ev in &events {
        for ch in ev.list("choices").unwrap() {
            if let Some(delta) = ch.get("delta") {
                if let Some(t) = delta.get("reasoning_content").and_then(Value::as_str) {
                    reasoning.push_str(t);
                }
                if let Some(t) = delta.get("content").and_then(Value::as_str) {
                    content.push_str(t);
                }
            }
        }
    }
    assert_eq!(reasoning, "plan it");
    assert_eq!(content, "The answer.");
    let last = events.last().unwrap();
    assert_eq!(last.list("choices").unwrap()[0].str("finish_reason", ""), "stop");
    assert!(last.get("usage").is_some(), "legacy inline usage on the last chunk");
    let completion_tokens = last.get("usage").unwrap().get("completion_tokens").unwrap().as_i64().unwrap();
    assert!(completion_tokens > 0);
    assert_eq!(last.get("usage").unwrap().get("total_tokens").unwrap().as_i64().unwrap(), last.get("usage").unwrap().get("prompt_tokens").unwrap().as_i64().unwrap() + completion_tokens);

    // stream_options: include_usage sends a separate choices:[] chunk and no inline usage
    let stream_usage = server.post_json(
        "/v1/chat/completions",
        "{\"model\":\"fake\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":0,\"max_tokens\":64,\"stream\":true,\"stream_options\":{\"include_usage\":true}}",
    );
    let events = sse_events(&stream_usage.text());
    let last = events.last().unwrap();
    assert_eq!(last.list("choices").unwrap().len(), 0);
    assert!(last.get("usage").is_some());
    let finish = events.iter().find(|e| e.list("choices").unwrap().first().is_some_and(|c| c.get("finish_reason").is_some_and(|v| !v.is_null()))).unwrap();
    assert!(finish.get("usage").is_none());

    // Completions: object text_completion, text choice, usage
    let comp = server.post_json(
        "/v1/completions",
        "{\"model\":\"fake\",\"prompt\":\"hi\",\"temperature\":0,\"max_tokens\":64}",
    );
    assert_eq!(comp.status, 200, "{}", comp.text());
    let cv = comp.json();
    assert_eq!(cv.str("object", ""), "text_completion");
    assert!(cv.str("id", "").starts_with("cmpl-"));
    let choice = &cv.list("choices").unwrap()[0];
    assert_eq!(choice.as_object().unwrap().keys().cloned().collect::<Vec<_>>(), ["index", "text", "finish_reason"]);
    assert_eq!(choice.str("text", ""), "<think>plan it</think>\n\nThe answer.");

    // logprobs shapes
    let lp = server.post_json(
        "/v1/chat/completions",
        "{\"model\":\"fake\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":0,\"max_tokens\":4,\"logprobs\":true,\"top_logprobs\":2}",
    );
    assert_eq!(lp.status, 200, "{}", lp.text());
    let lpv = lp.json().get("choices").unwrap().as_array().unwrap()[0].get("logprobs").unwrap().clone();
    assert_eq!(lpv.as_object().unwrap().keys().cloned().collect::<Vec<_>>(), ["content", "refusal"]);
    let first = &lpv.list("content").unwrap()[0];
    assert_eq!(
        first.as_object().unwrap().keys().cloned().collect::<Vec<_>>(),
        ["token", "logprob", "bytes", "top_logprobs"]
    );
    assert_eq!(first.get("token").and_then(Value::as_str), Some("<"));
    assert!(first.get("logprob").and_then(Value::as_f64).unwrap() <= 0.0);
}

#[test]
fn openai_prompt_opens_think_and_starts_in_think() {
    let Some(tok) = tokenizer() else { return };
    // direct prompt-tail check
    let model = script_model(tok.clone(), 8192, |_| "x".to_string());
    let eos = tok.token_id("<|im_end|>");
    let engine = engine_for(tok.clone(), model, eos);
    // The tiny fixture tokenizer has no single-token `<think>` (7 byte-level tokens), so the Java 6-token tail check
    // cannot see it here; the exact Java check is still exercised on the no-think prompt, and `split(text, true)` is
    // unit-tested in ReasoningSplitter.
    assert!(!jllm_server::console::ReasoningSplitter::prompt_opens_think(&engine, &tok.encode("something")));

    // Qwen3 with thinking on renders a prompt that ends inside <think>, so reasoning starts in state 1
    let server = TestServer::start(None);
    let script = "<think>hmm</think>Done".to_string();
    let model = script_model(tok.clone(), 8192, move |_| script.clone());
    register_model(&server, "fake", &tok, model);
    let r = server.post_json(
        "/v1/chat/completions",
        "{\"model\":\"fake\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"temperature\":0,\"max_tokens\":64,\"enable_thinking\":true}",
    );
    assert_eq!(r.status, 200, "{}", r.text());
    let resp = r.json();
    let msg = resp.get("choices").unwrap().as_array().unwrap()[0].get("message").unwrap().clone();
    assert_eq!(msg.str("reasoning_content", ""), "hmm");
    assert_eq!(msg.str("content", ""), "Done");
}

// ------------------------------------------------------------------ ToolCallApiTest port

const TOOLS: &str = r#"[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"], "additionalProperties": false}}}, {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]"#;
const CALL: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n</tool_call>";

struct ConstraintSlot {
    kv: Vec<i32>,
}

impl SlotState for ConstraintSlot {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct ConstraintModel {
    table: Arc<TokenTable>,
    marker: Vec<i32>,
    distract: [i32; 3],
    eos: i32,
    vocab: usize,
    ctx: usize,
    script: Mutex<Vec<u8>>,
}

impl ConstraintModel {
    fn set_script(&self, text: &str) {
        *self.script.lock().unwrap() = text.as_bytes().to_vec();
    }

    fn logits_at(&self, slot: &ConstraintSlot, p: usize, out: &mut [f32]) {
        let mut start = 0usize;
        if p + 1 >= self.marker.len() {
            for i in (0..=p + 1 - self.marker.len()).rev() {
                if slot.kv[i..i + self.marker.len()] == self.marker[..] {
                    start = i + self.marker.len();
                    break;
                }
            }
        }
        let mut gen_bytes: Vec<u8> = Vec::new();
        for i in start..=p {
            let id = slot.kv[i];
            if let Some(b) = self.table.bytes(id) {
                gen_bytes.extend_from_slice(b);
            }
        }
        for (t, slot_out) in out.iter_mut().enumerate().take(self.vocab) {
            let v = (((t as i64).wrapping_mul(2654435761)).wrapping_add((p as i64).wrapping_mul(40503)) & 1023) as f32 / 1024.0;
            *slot_out = v;
        }
        let script = self.script.lock().unwrap().clone();
        if gen_bytes.len() >= script.len() || !script.starts_with(&gen_bytes) {
            out[self.eos as usize] = 20.0;
            return;
        }
        let mut best = self.eos;
        let mut best_len = 0usize;
        for t in 0..self.table.len() {
            if let Some(b) = self.table.bytes(t as i32)
                && !b.is_empty() && b.len() > best_len && gen_bytes.len() + b.len() <= script.len() && script[gen_bytes.len()..gen_bytes.len() + b.len()] == *b
            {
                best = t as i32;
                best_len = b.len();
            }
        }
        out[best as usize] = 10.0;
        let g8 = String::from_utf8_lossy(&gen_bytes);
        let inside = match (g8.rfind("<tool_call>"), g8.rfind("</tool_call>")) {
            (Some(o), Some(c)) => o > c,
            (Some(_), None) => true,
            _ => false,
        };
        if inside && p.is_multiple_of(3) {
            out[self.distract[p % 3] as usize] = 12.0;
        }
    }
}

impl Model for ConstraintModel {
    fn name(&self) -> &str {
        "script"
    }
    fn context_length(&self) -> usize {
        self.ctx
    }
    fn max_batch(&self) -> usize {
        32
    }
    fn new_slot(&self) -> BaseResult<Box<dyn SlotState>> {
        Ok(Box::new(ConstraintSlot { kv: vec![0; self.ctx] }))
    }
    fn forward(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits: Option<&mut [f32]>) -> BaseResult<()> {
        let s = slot.as_any_mut().downcast_mut::<ConstraintSlot>().unwrap();
        for (i, &t) in tokens.iter().enumerate() {
            s.kv[pos + i] = t as i32;
        }
        if let Some(out) = logits {
            self.logits_at(s, pos + tokens.len() - 1, out);
        }
        Ok(())
    }
    fn forward_all(&self, slot: &mut dyn SlotState, tokens: &[u32], pos: usize, logits_out: &mut [f32], stride: usize) -> BaseResult<()> {
        let s = slot.as_any_mut().downcast_mut::<ConstraintSlot>().unwrap();
        for (i, &t) in tokens.iter().enumerate() {
            s.kv[pos + i] = t as i32;
        }
        for i in 0..tokens.len() {
            let out = &mut logits_out[i * stride..(i + 1) * stride];
            self.logits_at(s, pos + i, out);
        }
        Ok(())
    }
}

struct ToolCallFixture {
    server: TestServer,
    _tok: Arc<Tokenizer>,
    model: Arc<ConstraintModel>,
    engine: Arc<Engine>,
}

impl Drop for ToolCallFixture {
    fn drop(&mut self) {
        self.engine.close();
    }
}

fn tool_call_fixture() -> Option<ToolCallFixture> {
    let tok = tokenizer()?;
    let marker = tok.encode("</think>\n\n");
    let eos = tok.token_id("<|im_end|>");
    let distract = [tok.encode("\n\n")[0], tok.encode(".\n")[0], tok.encode("\t\t")[0]];
    let table = TokenTable::for_tokenizer(&tok);
    let model = Arc::new(ConstraintModel {
        table,
        marker,
        distract,
        eos,
        vocab: tok.vocab_size(),
        ctx: 8192,
        script: Mutex::new(Vec::new()),
    });
    let core = Core {
        architecture: "qwen3".into(),
        model_type: "qwen3".into(),
        dim: 64,
        layers: 1,
        vocab_size: tok.vocab_size(),
        norm_eps: 1e-5,
        tied_embeddings: false,
        bos_token_id: -1,
        eos_token_ids: vec![eos],
        max_positions: 8192,
        embed_scale: 1.0,
        final_softcap: 0.0,
        norm_plus_one: false,
        description: String::new(),
    };
    let template = ChatTemplate::for_model_type("qwen3").unwrap();
    let engine = Arc::new(
        Engine::builder(Backend::new(model.clone()).unwrap(), tok.clone(), &core, &[eos])
            .queue_timeout_ms(15_000)
            .template(template)
            .build()
            .unwrap(),
    );
    let server = TestServer::start(None);
    server.server.models().register_for_test("fake", engine.clone());
    Some(ToolCallFixture { server, _tok: tok, model, engine })
}

fn tool_body(extra: &str) -> String {
    format!(
        "{{\"model\": \"fake\", \"messages\": [{{\"role\": \"user\", \"content\": \"Weather in Paris for 3 days?\"}}], \"tools\": {TOOLS}, \"temperature\": 0, \"max_tokens\": 120, \"enable_thinking\": false{extra}}}"
    )
}

fn tool_chat(server: &TestServer, body: &str) -> Value {
    let r = server.post_json("/v1/chat/completions", body);
    assert_eq!(r.status, 200, "{}", r.text());
    r.json()
}

#[test]
fn tool_call_arguments_are_valid() {
    let Some(f) = tool_call_fixture() else { return };
    f.model.set_script(&format!("Let me check.\n{CALL}"));
    let resp = tool_chat(&f.server, &tool_body(""));
    let func = only_call(&resp);
    assert_eq!(func.str("name", ""), "get_weather");
    let args = json::parse_object(func.str("arguments", "")).unwrap();
    assert_eq!(args.get("city"), Some(&Value::Str("Paris".into())));
    assert_eq!(args.get("days"), Some(&Value::Long(3)));
    let usage = resp.get("usage").unwrap();
    assert!(usage.num("forced_tokens", 0) > 0, "jump-forward appended tokens: {}", json::write(&resp));
}

#[test]
fn tool_call_required_and_named_tool_choice() {
    let Some(f) = tool_call_fixture() else { return };
    f.model.set_script(CALL);
    let resp = tool_chat(&f.server, &tool_body(", \"tool_choice\": \"required\""));
    let args = json::parse_object(only_call(&resp).str("arguments", "")).unwrap();
    assert_eq!(args.get("city"), Some(&Value::Str("Paris".into())));
    assert_eq!(args.get("days"), Some(&Value::Long(3)));

    f.model.set_script("<tool_call>\n{\"name\": \"read_file\", \"arguments\": {\"path\": \"a.txt\"}}\n</tool_call>");
    let named = tool_chat(
        &f.server,
        &tool_body(", \"tool_choice\": {\"type\": \"function\", \"function\": {\"name\": \"read_file\"}}"),
    );
    let func = only_call(&named);
    assert_eq!(func.str("name", ""), "read_file");
    let args = json::parse_object(func.str("arguments", "")).unwrap();
    assert!(args.get("path").and_then(Value::as_str).is_some(), "{}", json::write(&named));

    let bad = f.server.post_json(
        "/v1/chat/completions",
        &tool_body(", \"tool_choice\": {\"type\": \"function\", \"function\": {\"name\": \"nope\"}}"),
    );
    assert_eq!(bad.status, 400, "{}", bad.text());
}

#[test]
fn tool_call_response_format_with_tools() {
    let Some(f) = tool_call_fixture() else { return };
    f.model.set_script(CALL);
    let fmt = ", \"response_format\": {\"type\": \"json_schema\", \"json_schema\": {\"name\": \"a\", \"schema\": {\"type\": \"object\", \"properties\": {\"answer\": {\"type\": \"string\"}}, \"required\": [\"answer\"]}}}";
    let resp = tool_chat(&f.server, &tool_body(fmt));
    assert_eq!(only_call(&resp).str("name", ""), "get_weather");

    f.model.set_script("{\"answer\": \"sunny\"}");
    let resp = tool_chat(&f.server, &tool_body(fmt));
    let msg = resp.list("choices").unwrap()[0].get("message").unwrap();
    let answer = json::parse_object(msg.str("content", "")).unwrap();
    assert_eq!(answer.get("answer"), Some(&Value::Str("sunny".into())), "{}", json::write(&resp));
}

#[test]
fn tool_call_switched_off() {
    let Some(f) = tool_call_fixture() else { return };
    f.server.update_setting("engine.constrained-tools", "false");
    f.model.set_script(CALL);
    let free = tool_chat(&f.server, &tool_body(""));
    assert_eq!(free.get("usage").unwrap().num("forced_tokens", -1), 0, "no jump-forward without a constraint: {}", json::write(&free));
    let fmt = ", \"response_format\": {\"type\": \"json_object\"}";
    let bad = f.server.post_json("/v1/chat/completions", &tool_body(fmt));
    assert_eq!(bad.status, 400, "{}", bad.text());
    assert!(bad.text().contains("response_format"), "{}", bad.text());
    f.server.reset_setting("engine.constrained-tools");
    f.model.set_script(CALL);
    let constrained = tool_chat(&f.server, &tool_body(""));
    assert!(constrained.get("usage").unwrap().num("forced_tokens", 0) > 0, "{}", json::write(&constrained));
}
