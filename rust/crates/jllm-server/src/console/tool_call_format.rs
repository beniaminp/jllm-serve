//! Port of `web/tools/ToolCallFormat.java`: function calling on top of the plain chat templates in the Hermes /
//! Qwen format (tools block in the system prompt, `<tool_call>` blocks parsed from the answer, results rendered as
//! `<tool_response>` blocks for other families, constrained decoding when tools are offered, and the `Holdback`
//! sink that hides a streamed call until it is complete). Work package W4 reuses this module for its built-in tools.
#![forbid(unsafe_code)]

/// Namespace of the static helpers (the Java class's name).
pub struct ToolCallFormat;

use super::chat_support::{is_java_blank, jstr, strip_java, utf8_length, RequestError};
use super::reasoning::ReasoningSplitter;
use indexmap::IndexMap;
use jllm_base::{json, Result, Value};
use jllm_engine::engine::{ConstraintFactory, Decoding, Engine};
use jllm_engine::sampling::{Schema, TokenConstraint, TokenTable, ToolCallConstraint, ToolCallSpec};
use jllm_tokenizer::chat_template::Message;
use jllm_tokenizer::Tokenizer;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub const OPEN: &str = "<tool_call>";
pub const CLOSE: &str = "</tool_call>";

static IDS: AtomicU64 = AtomicU64::new(0);

/// One call the model made. `error` says why the call could not be read (`name` may then be `None`).
#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: Option<String>,
    pub arguments: IndexMap<String, Value>,
    pub error: Option<String>,
}

impl Call {
    pub fn arguments_json(&self) -> String {
        json::write(&Value::Object(self.arguments.clone()))
    }
}

/// `ToolCallFormat.Parsed`: `content` is the text outside the tool calls.
#[derive(Clone, Debug, PartialEq)]
pub struct Parsed {
    pub content: String,
    pub calls: Vec<Call>,
}

/// The system prompt section describing `tools` (OpenAI `{"type": "function", "function": ...}` entries).
pub fn tools_block(tools: &[Value], instruction: Option<&str>) -> String {
    let mut sb = String::new();
    sb.push_str("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n");
    sb.push_str("You are provided with function signatures within <tools></tools> XML tags:\n<tools>");
    for t in tools {
        sb.push('\n');
        sb.push_str(&json::write(t));
    }
    sb.push_str(
        "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
    );
    if let Some(i) = instruction
        && !is_java_blank(i)
    {
        sb.push_str("\n\n");
        sb.push_str(i);
    }
    sb
}

/// `ToolCallFormat.canonical`: JSON in the layout of the chat templates' `tojson` (Python's `json.dumps`): `": "`
/// after keys and `", "` between items, non-ASCII as it is.
pub fn canonical(v: &Value) -> String {
    let mut sb = String::new();
    canonical_into(v, &mut sb);
    sb
}

fn canonical_into(v: &Value, sb: &mut String) {
    match v {
        Value::Object(m) => {
            sb.push('{');
            let mut first = true;
            for (k, val) in m {
                if !first {
                    sb.push_str(", ");
                }
                json::write_string(k, sb);
                sb.push_str(": ");
                canonical_into(val, sb);
                first = false;
            }
            sb.push('}');
        }
        Value::Array(l) => {
            sb.push('[');
            for (i, item) in l.iter().enumerate() {
                if i > 0 {
                    sb.push_str(", ");
                }
                canonical_into(item, sb);
            }
            sb.push(']');
        }
        other => sb.push_str(&json::write(other)),
    }
}

/// A message's text: a string, or the text parts of a multi-part content array.
pub fn text(content: Option<&Value>) -> std::result::Result<String, RequestError> {
    match content {
        Some(Value::Str(s)) => Ok(s.clone()),
        Some(Value::Array(parts)) => {
            let mut sb = String::new();
            for p in parts {
                let ty = match p {
                    Value::Object(pm) => match pm.get("type") {
                        Some(Value::Str(s)) => s.as_str(),
                        _ => "text",
                    },
                    _ => "?",
                };
                if ty != "text" {
                    return Err(RequestError::invalid(format!(
                        "message content parts must be of type \"text\" (got \"{ty}\"); images and audio are not supported"
                    )));
                }
                if let Value::Object(pm) = p
                    && let Some(Value::Str(t)) = pm.get("text")
                {
                    sb.push_str(t);
                }
            }
            Ok(sb)
        }
        _ => Ok(String::new()),
    }
}

/// Converts OpenAI chat messages (with `tool_calls` on assistant messages and `tool` results) to the template's
/// messages; `tools_block`, when not null, is appended to the system prompt (one is created).
pub fn to_template(messages: &[Value], tools_block: Option<&str>, template: &str) -> Vec<Message> {
    let qwen = template.starts_with("chatml-qwen");
    let mut out: Vec<Message> = Vec::new();
    let mut system_seen = false;
    for m in messages {
        let role = m.str("role", "user");
        let content_value = m.get("content");
        let mut content = text(content_value).unwrap_or_default();
        match role {
            "system" | "developer" => {
                if let Some(block) = tools_block
                    && !system_seen
                {
                    content = if content.is_empty() { block.to_string() } else { format!("{content}\n\n{block}") };
                }
                system_seen = true;
                out.push(Message::new("system", content));
            }
            "assistant" => {
                let mut sb = content;
                if let Some(calls) = m.list("tool_calls") {
                    for c in calls {
                        let function = c.map("function");
                        let name = function.map_or("", |f| jstr(f, "name", "")).to_string();
                        let mut args: Option<Value> = function.and_then(|f| f.get("arguments")).cloned();
                        if let Some(Value::Str(s)) = &args
                            && let Ok(parsed) = json::parse(s)
                        {
                            args = Some(parsed);
                        }
                        if !sb.is_empty() {
                            sb.push('\n');
                        }
                        let obj = Value::obj([
                            ("name", Value::Str(name)),
                            (
                                "arguments",
                                match args {
                                    None => Value::Object(IndexMap::new()),
                                    Some(Value::Null) => Value::Object(IndexMap::new()),
                                    Some(v) => v,
                                },
                            ),
                        ]);
                        sb.push_str(OPEN);
                        sb.push('\n');
                        sb.push_str(&canonical(&obj));
                        sb.push('\n');
                        sb.push_str(CLOSE);
                    }
                }
                out.push(Message::new("assistant", sb));
            }
            "tool" | "function" => {
                if qwen {
                    out.push(Message::new("tool", content));
                } else {
                    let block = format!("<tool_response>\n{content}\n</tool_response>");
                    if let Some(prev) = out.last()
                        && prev.role == "user"
                        && prev.content.ends_with("</tool_response>")
                    {
                        let joined = format!("{}\n{block}", prev.content);
                        out.pop();
                        out.push(Message::new("user", joined));
                    } else {
                        out.push(Message::new("user", block));
                    }
                }
            }
            other => out.push(Message::new(other, content)),
        }
    }
    if let Some(block) = tools_block
        && !system_seen
    {
        out.insert(0, Message::new("system", block));
    }
    out
}

/// Splits generated text into the answer and the tool calls. Calls inside an unfinished `<think>` block do not
/// count; a reply that is only a JSON object naming one of `known` is a call as well.
pub fn parse(text: &str, known: &HashSet<String>) -> Parsed {
    let think_end = text.rfind("</think>");
    let search_from = match think_end {
        Some(e) => e + "</think>".len(),
        None => {
            if text.contains("<think>") {
                text.len()
            } else {
                0
            }
        }
    };
    let first = text[search_from..].find(OPEN).map(|i| search_from + i);
    let Some(first) = first else {
        let tail = strip_java(&text[search_from..]);
        if tail.starts_with('{') && tail.ends_with('}') {
            let c = read_call(tail);
            if c.error.is_none() && c.name.as_ref().is_some_and(|n| known.contains(n)) {
                return Parsed {
                    content: strip_java(&text[..search_from]).to_string(),
                    calls: vec![c],
                };
            }
        }
        return Parsed { content: text.to_string(), calls: Vec::new() };
    };
    let mut content = String::from(&text[..first]);
    let mut calls: Vec<Call> = Vec::new();
    let mut pos = first;
    while pos < text.len() {
        let Some(rel) = text[pos..].find(OPEN) else {
            content.push_str(&text[pos..]);
            break;
        };
        let open = pos + rel;
        content.push_str(&text[pos..open]);
        let close = text[open..].find(CLOSE).map(|i| open + i);
        let body_start = open + OPEN.len();
        let body_end = close.unwrap_or(text.len());
        let body = strip_java(&text[body_start..body_end]);
        calls.push(read_call(body));
        match close {
            Some(c) => pos = c + CLOSE.len(),
            None => break,
        }
    }
    Parsed { content: strip_java(&content).to_string(), calls }
}

fn invalid_json_call(id: String, message: String) -> Call {
    Call {
        id,
        name: None,
        arguments: IndexMap::new(),
        error: Some(format!("the tool call is not valid JSON: {message}")),
    }
}

fn read_call(body: &str) -> Call {
    let id = format!("call_{:x}{}", (super::chat_support::now_nanos() & 0xffffff) as u64, IDS.fetch_add(1, Ordering::SeqCst) + 1);
    let value: Value = match json::parse(body) {
        Ok(v) => v,
        Err(e) => {
            let first_error = e.to_string();
            let a = body.find('{');
            let b = body.rfind('}');
            match (a, b) {
                (Some(a), Some(b)) if b > a => match json::parse(&body[a..=b]) {
                    Ok(v) if !v.is_null() => v,
                    Ok(_) => return invalid_json_call(id, first_error),
                    Err(_) => return invalid_json_call(id, first_error),
                },
                _ => return invalid_json_call(id, first_error),
            }
        }
    };
    let Value::Object(o) = value else {
        return Call {
            id,
            name: None,
            arguments: IndexMap::new(),
            error: Some("the tool call must be a JSON object with \"name\" and \"arguments\"".into()),
        };
    };
    let name = o.get("name").and_then(Value::as_str).map(str::to_string);
    let mut args: Option<Value> = o
        .get("arguments")
        .filter(|v| !v.is_null())
        .or_else(|| o.get("parameters").filter(|v| !v.is_null()))
        .cloned();
    if let Some(Value::Str(s)) = &args {
        match json::parse(s) {
            Ok(parsed) => args = Some(parsed),
            Err(_) => {
                return Call {
                    id,
                    name: name.clone(),
                    arguments: IndexMap::new(),
                    error: Some(format!(
                        "the arguments of {} are not valid JSON",
                        name.as_deref().unwrap_or("null")
                    )),
                };
            }
        }
    }
    if name.as_deref().is_none_or(is_java_blank) {
        return Call {
            id,
            name: None,
            arguments: IndexMap::new(),
            error: Some("the tool call has no \"name\"".into()),
        };
    }
    let arguments = match args {
        Some(Value::Object(m)) => m,
        _ => IndexMap::new(),
    };
    Call { id, name, arguments, error: None }
}

/// The constraint for a chat request's tool calls (OpenAI `tools` / `tool_choice`), or `None` when no tools are in
/// play.
pub fn constraint(
    body: &IndexMap<String, Value>,
    tok: &Tokenizer,
    answer: Option<&Schema>,
    thinking: bool,
    prompt_in_think: bool,
) -> Result<Option<ConstraintFactory>> {
    let tools = match body.get("tools") {
        Some(Value::Array(l)) => l,
        _ => return Ok(None),
    };
    let choice = body.get("tool_choice").filter(|v| !v.is_null());
    if tools.is_empty() || matches!(choice, Some(Value::Str(s)) if s == "none") {
        return Ok(None);
    }
    let mut spec = ToolCallSpec::compile(tools)?;
    if let Some(Value::Object(_)) = choice {
        let name = choice
            .and_then(|c| c.map("function"))
            .map_or("", |f| jstr(f, "name", ""));
        spec = spec.only(name)?;
    } else if matches!(choice, Some(Value::Str(s)) if s == "required") {
        spec = spec.required(true);
    }
    let spec = spec.thinking(thinking).answer(answer);
    let table = TokenTable::for_tokenizer(tok);
    Ok(Some(Arc::new(move || {
        Box::new(ToolCallConstraint::new(&spec, table.clone(), prompt_in_think)) as Box<dyn TokenConstraint>
    })))
}

/// `decoding` with the tool-call constraint of the request in place of its `response_format` one (which the tool
/// constraint takes over as the answer schema); unchanged when no tools are in play.
pub fn decoding(
    decoding: Decoding,
    body: &IndexMap<String, Value>,
    engine: &Engine,
    prompt: &[i32],
    answer: Option<&Schema>,
    thinking: bool,
) -> Result<Decoding> {
    let c = constraint(
        body,
        engine.tokenizer(),
        answer,
        thinking && engine.template().name() == "chatml-qwen3",
        ReasoningSplitter::prompt_opens_think(engine, prompt),
    )?;
    Ok(match c {
        Some(f) => decoding.with_constraint(Some(f)),
        None => decoding,
    })
}

/// Passes generated text on until a tool call starts (outside a `<think>` block); from there on it holds
/// everything back, so a client streaming the answer never sees the raw call. Text that could be the start of
/// `<tool_call>` waits until it is decided. Equivalent to Java's `Holdback(TextSink)`: each method returns the text
/// Java would pass to the wrapped sink (`None` when it passes nothing).
#[derive(Clone, Debug, Default)]
pub struct Holdback {
    all: String,
    emitted: usize,
    held: bool,
}

impl Holdback {
    pub fn new() -> Holdback {
        Holdback::default()
    }

    pub fn accept(&mut self, text: &str) -> Option<String> {
        self.all.push_str(text);
        if self.held {
            return None;
        }
        let think = self.all.rfind("<think>");
        let think_end = self.all.rfind("</think>");
        let thinking = think.is_some_and(|t| think_end.is_none_or(|e| e < t));
        let from = self
            .emitted
            .saturating_sub(OPEN.len())
            .max(think_end.map_or(0, |e| e + "</think>".len()));
        let call = if thinking { None } else { find_bytes(self.all.as_bytes(), OPEN.as_bytes(), from) };
        if let Some(call) = call {
            self.held = true;
            return self.flush_to(call);
        }
        let mut safe = self.all.len();
        if !thinking {
            let max = (OPEN.len() - 1).min(self.all.len());
            let bytes = self.all.as_bytes();
            for k in (1..=max).rev() {
                if bytes[bytes.len() - k..] == OPEN.as_bytes()[..k] {
                    safe = bytes.len() - k;
                    break;
                }
            }
        }
        self.flush_to(safe)
    }

    /// Releases what is still held back unless a call started.
    pub fn finish(&mut self) -> Option<String> {
        if !self.held {
            return self.flush_to(self.all.len());
        }
        None
    }

    pub fn call_started(&self) -> bool {
        self.held
    }

    fn flush_to(&mut self, end: usize) -> Option<String> {
        if end > self.emitted {
            let s = self.all[self.emitted..end].to_string();
            self.emitted = end;
            Some(s)
        } else {
            None
        }
    }
}

fn find_bytes(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if from > haystack.len() || needle.is_empty() {
        return None;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|i| from + i)
}

/// `utf8_length` is re-exported for callers of `ChatSupport::messages` that used `ToolCallFormat.text`.
pub fn text_length(content: Option<&Value>) -> i64 {
    text(content).map_or(0, |s| utf8_length(&s))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::console::chat_support::is_java_whitespace;

    fn known(names: &[&str]) -> HashSet<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn parses_calls_matches_java_tool_call_format_test() {
        let p = parse(
            "Let me check.\n<tool_call>\n{\"name\": \"web_search\", \"arguments\": {\"query\": \"x\"}}\n</tool_call>\n<tool_call>{\"name\":\"calculator\",\"arguments\":\"{\\\"expression\\\":\\\"1+1\\\"}\"}</tool_call>",
            &known(&[]),
        );
        assert_eq!(p.content, "Let me check.");
        assert_eq!(p.calls.len(), 2);
        assert_eq!(p.calls[0].name.as_deref(), Some("web_search"));
        assert_eq!(p.calls[0].arguments.get("query"), Some(&Value::Str("x".into())));
        assert_eq!(p.calls[1].arguments.get("expression"), Some(&Value::Str("1+1".into())));
    }

    #[test]
    fn thinking_and_bare_json_match_java_tool_call_format_test() {
        let thinking = parse("<think>maybe <tool_call>{\"name\":\"a\"}</tool_call></think>\n\nNo tools needed.", &known(&["a"]));
        assert!(thinking.calls.is_empty());
        let unfinished = parse("<think>I could use <tool_call>", &known(&["a"]));
        assert!(unfinished.calls.is_empty());
        let after = parse("<think>ok</think>\n<tool_call>{\"name\":\"a\",\"arguments\":{}}", &known(&[]));
        assert_eq!(after.calls.len(), 1);
        assert_eq!(after.content, "<think>ok</think>");
        let bare = parse("{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}", &known(&["get_weather"]));
        assert_eq!(bare.calls[0].arguments.get("city"), Some(&Value::Str("Paris".into())));
        let unknown = parse("{\"name\": \"other\", \"parameters\": {}}", &known(&["get_weather"]));
        assert!(unknown.calls.is_empty());
        let broken = parse("<tool_call>{name: oops</tool_call>", &known(&[]));
        assert!(broken.calls[0].error.is_some());
        assert!(broken.calls[0].name.is_none());
    }

    #[test]
    fn holdback_stops_at_the_call_matches_java_tool_call_format_test() {
        let mut out = String::new();
        let mut h = Holdback::new();
        for piece in ["Sure", ", <", "tool", "_call>\n{\"name\"", ": \"a\"}</tool_call>"] {
            if let Some(s) = h.accept(piece) {
                out.push_str(&s);
            }
        }
        if let Some(s) = h.finish() {
            out.push_str(&s);
        }
        assert_eq!(out, "Sure, ");
        assert!(h.call_started());

        let mut out2 = String::new();
        let mut h2 = Holdback::new();
        if let Some(s) = h2.accept("a < b and <tool") {
            out2.push_str(&s);
        }
        assert_eq!(out2, "a < b and ");
        if let Some(s) = h2.accept("s>") {
            out2.push_str(&s);
        }
        if let Some(s) = h2.finish() {
            out2.push_str(&s);
        }
        assert_eq!(out2, "a < b and <tools>");

        let mut out3 = String::new();
        let mut h3 = Holdback::new();
        if let Some(s) = h3.accept("<think>about <tool_call> syntax</think>") {
            out3.push_str(&s);
        }
        if let Some(s) = h3.finish() {
            out3.push_str(&s);
        }
        assert_eq!(out3, "<think>about <tool_call> syntax</think>");
    }

    #[test]
    fn canonical_json_matches_java() {
        let v = json::parse_object("{\"a\":[1,2.5,\"x\\n\"],\"b\":{\"c\":null,\"d\":true},\"e\":{},\"f\":[]}").unwrap();
        assert_eq!(
            canonical(&Value::Object(v)),
            "{\"a\": [1, 2.5, \"x\\n\"], \"b\": {\"c\": null, \"d\": true}, \"e\": {}, \"f\": []}"
        );
    }

    #[test]
    fn template_messages_match_java() {
        let msgs = vec![
            Value::obj([("role", Value::Str("user".into())), ("content", Value::Str("weather?".into()))]),
            Value::obj([
                ("role", Value::Str("assistant".into())),
                ("content", Value::Null),
                (
                    "tool_calls",
                    Value::Array(vec![Value::obj([
                        ("id", Value::Str("c1".into())),
                        ("type", Value::Str("function".into())),
                        (
                            "function",
                            Value::obj([
                                ("name", Value::Str("w".into())),
                                ("arguments", Value::Str("{\"city\":\"Paris\"}".into())),
                            ]),
                        ),
                    ])]),
                ),
            ]),
            Value::obj([
                ("role", Value::Str("tool".into())),
                ("tool_call_id", Value::Str("c1".into())),
                ("content", Value::Str("sunny".into())),
            ]),
            Value::obj([
                ("role", Value::Str("tool".into())),
                ("tool_call_id", Value::Str("c2".into())),
                ("content", Value::Str("warm".into())),
            ]),
        ];
        let qwen = to_template(&msgs, Some("TOOLS"), "chatml-qwen3");
        assert_eq!(qwen[0].role, "system");
        assert_eq!(qwen[0].content, "TOOLS");
        assert_eq!(qwen[2].content, "<tool_call>\n{\"name\": \"w\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>");
        assert_eq!(qwen[3].role, "tool");
        let llama = to_template(&msgs, None, "llama3");
        assert_eq!(llama.len(), 3);
        assert_eq!(llama[2].role, "user");
        assert_eq!(
            llama[2].content,
            "<tool_response>\nsunny\n</tool_response>\n<tool_response>\nwarm\n</tool_response>"
        );
        let with_system = to_template(
            &[
                Value::obj([("role", Value::Str("system".into())), ("content", Value::Str("Be brief.".into()))]),
                Value::obj([("role", Value::Str("user".into())), ("content", Value::Str("hi".into()))]),
            ],
            Some("TOOLS"),
            "chatml-qwen3",
        );
        assert_eq!(with_system[0].content, "Be brief.\n\nTOOLS");
    }

    #[test]
    fn tools_block_lists_functions_matches_java() {
        let spec = Value::obj([
            ("type", Value::Str("function".into())),
            ("function", Value::obj([("name", Value::Str("f".into()))])),
        ]);
        let b = tools_block(&[spec], Some("extra"));
        assert!(b.contains("<tools>\n{"));
        assert!(b.ends_with("extra"));
    }

    #[test]
    fn text_parts_match_java() {
        assert_eq!(text(Some(&Value::Str("hi".into()))).unwrap(), "hi");
        assert_eq!(text(None).unwrap(), "");
        let parts = Value::Array(vec![Value::obj([
            ("type", Value::Str("text".into())),
            ("text", Value::Str("a".into())),
        ])]);
        assert_eq!(text(Some(&parts)).unwrap(), "a");
        let bad = Value::Array(vec![Value::obj([("type", Value::Str("image_url".into()))])]);
        assert!(text(Some(&bad)).unwrap_err().message.contains("images and audio are not supported"));
        let _ = (is_java_whitespace(' '), text_length(Some(&Value::Str("é".into()))));
    }
}
