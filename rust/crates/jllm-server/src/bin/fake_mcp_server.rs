//! A minimal MCP stdio server for the W5 tests (port of `src/test/resources/mcp/FakeMcpServer.java`): tools
//! `echo(text)` and `fail()`; it pings the client once while listing tools to check that server requests are
//! answered. Run with no arguments; it speaks newline-delimited JSON-RPC on stdin / stdout.

use jllm_base::{json, Value};
use std::io::{BufRead, Write};

const INIT: &str = "{\"protocolVersion\":\"2025-06-18\",\"capabilities\":{\"tools\":{}},\"serverInfo\":{\"name\":\"fake\",\"version\":\"0.1\"},\"instructions\":\"for tests\"}";
const TOOLS: &str = "{\"tools\":[{\"name\":\"echo\",\"description\":\"Echo the text\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"}},\"required\":[\"text\"]}},{\"name\":\"fail\",\"description\":\"Always fails\",\"inputSchema\":{\"type\":\"object\"}}]}";
const TOOLS_CHANGED: &str = "{\"tools\":[{\"name\":\"echo\",\"description\":\"Echo the text\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"text\":{\"type\":\"string\"}},\"required\":[\"text\"]}},{\"name\":\"fail\",\"description\":\"Always fails\",\"inputSchema\":{\"type\":\"object\"}},{\"name\":\"added\",\"description\":\"Added later\",\"inputSchema\":{\"type\":\"object\"}}]}";

fn text_field(line: &str) -> String {
    // Java's FakeMcpServer reads the first "text" field with a regex on the raw line.
    let pattern = "\"text\"";
    if let Some(i) = line.find(pattern) {
        let rest = &line[i + pattern.len()..];
        if let Some(colon) = rest.find(':') {
            let after = rest[colon + 1..].trim_start();
            if let Some(s) = after.strip_prefix('"') {
                let mut out = String::new();
                let mut chars = s.chars();
                while let Some(c) = chars.next() {
                    if c == '\\' {
                        if let Some(n) = chars.next() {
                            out.push(n);
                        }
                    } else if c == '"' {
                        break;
                    } else {
                        out.push(c);
                    }
                }
                return out;
            }
            let num: String = after.chars().take_while(|c| *c == '-' || c.is_ascii_digit()).collect();
            if !num.is_empty() {
                return num;
            }
        }
    }
    "null".to_string()
}

fn main() {
    let refresh_test = std::env::args().any(|a| a == "--refresh-test");
    let mut list_count = 0usize;
    eprintln!("fake server starting");
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let msg = match json::parse(&line) {
            Ok(Value::Object(m)) => m,
            _ => continue,
        };
        let method = match msg.get("method") {
            Some(Value::Str(s)) => s.clone(),
            _ => continue,
        };
        let Some(id) = msg.get("id").filter(|v| !v.is_null()).cloned() else {
            continue; // a notification or the answer to our ping
        };
        let mut notify_changed = false;
        let result: Option<Value> = match method.as_str() {
            "initialize" => Some(json::parse(INIT).unwrap()),
            "tools/list" => {
                list_count += 1;
                if refresh_test && list_count >= 2 {
                    Some(json::parse(TOOLS_CHANGED).unwrap())
                } else {
                    Some(json::parse(TOOLS).unwrap())
                }
            }
            "tools/call" => {
                if refresh_test && line.contains("\"trigger\"") {
                    notify_changed = true;
                }
                if line.contains("\"fail\"") {
                    Some(Value::obj([
                        (
                            "content",
                            Value::Array(vec![Value::obj([
                                ("type", Value::Str("text".into())),
                                ("text", Value::Str("it failed".into())),
                            ])]),
                        ),
                        ("isError", Value::Bool(true)),
                    ]))
                } else {
                    let text = text_field(&line);
                    Some(Value::obj([(
                        "content",
                        Value::Array(vec![Value::obj([
                            ("type", Value::Str("text".into())),
                            ("text", Value::Str(format!("echo: {text}"))),
                        ])]),
                    )]))
                }
            }
            _ => None,
        };
        if method == "tools/list" {
            let _ = writeln!(out, "{{\"jsonrpc\":\"2.0\",\"id\":\"srv-1\",\"method\":\"ping\"}}");
        }
        let response = match result {
            Some(r) => Value::obj([
                ("jsonrpc", Value::Str("2.0".into())),
                ("id", id),
                ("result", r),
            ]),
            None => Value::obj([
                ("jsonrpc", Value::Str("2.0".into())),
                ("id", id),
                (
                    "error",
                    Value::obj([
                        ("code", Value::Long(-32601)),
                        ("message", Value::Str(format!("no {method}"))),
                    ]),
                ),
            ]),
        };
        let _ = writeln!(out, "{}", json::write(&response));
        if notify_changed {
            let _ = writeln!(
                out,
                "{{\"jsonrpc\":\"2.0\",\"method\":\"notifications/tools/list_changed\"}}"
            );
        }
        let _ = out.flush();
    }
}
