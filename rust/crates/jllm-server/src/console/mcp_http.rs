//! Port of `web/mcp/HttpTransport.java`: the Streamable HTTP transport (MCP 2025-03-26 and later). Every message
//! is a POST; the answer is either a JSON body or an event stream that carries it. The session id the server
//! assigns at initialization goes with every later request.
#![forbid(unsafe_code)]

use super::chat_support::strip_java;
use super::mcp_transport::{parse_json, JavaLines, McpError, McpTransport, TransportCore};
use indexmap::IndexMap;
use jllm_base::{json, Value};
use std::io::Read;
use std::sync::Mutex;
use std::time::Duration;

fn http_agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .max_redirects(10)
        .http_status_as_error(false)
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_global(Some(timeout))
        .build()
        .into()
}

fn header_value(headers: &ureq::http::HeaderMap, name: &str) -> Option<String> {
    headers.get(name).and_then(|v| v.to_str().ok()).map(str::to_string)
}

/// The Streamable HTTP transport (MCP 2025-03-26 and later).
pub struct HttpTransport {
    core: TransportCore,
    url: String,
    headers: IndexMap<String, String>,
    session: Mutex<Option<String>>,
    protocol_version: Mutex<Option<String>>,
}

impl HttpTransport {
    pub fn new(url: String, headers: IndexMap<String, String>) -> HttpTransport {
        HttpTransport {
            core: TransportCore::new(),
            url,
            headers,
            session: Mutex::new(None),
            protocol_version: Mutex::new(None),
        }
    }

    fn read_events<R: Read>(&self, reader: R, id: i64) -> Result<(), McpError> {
        let mut lines = JavaLines::new(reader);
        let mut data = String::new();
        while let Some(line) = lines.next_line().map_err(|e| McpError::Io(e.to_string()))? {
            if line.is_empty() {
                if !data.is_empty() {
                    let msg = parse_json(&data)?;
                    data.clear();
                    let done = match &msg {
                        Value::Object(m) => {
                            m.get("id").and_then(Value::as_i64) == Some(id)
                                && matches!(m.get("method"), None | Some(Value::Null))
                        }
                        _ => false,
                    };
                    self.dispatch(msg);
                    if done {
                        return Ok(());
                    }
                }
            } else if let Some(rest) = line.strip_prefix("data:") {
                if !data.is_empty() {
                    data.push('\n');
                }
                data.push_str(strip_leading_java(rest));
            }
        }
        if !data.is_empty() {
            let msg = parse_json(&data)?;
            self.dispatch(msg);
        }
        Ok(())
    }
}

fn strip_leading_java(s: &str) -> &str {
    super::chat_support::strip_leading_java(s)
}

impl McpTransport for HttpTransport {
    fn core(&self) -> &TransportCore {
        &self.core
    }

    fn set_protocol_version(&self, version: &str) {
        *self.protocol_version.lock().unwrap_or_else(|e| e.into_inner()) = Some(version.to_string());
    }

    fn send(&self, message: &Value, id: i64) -> Result<(), McpError> {
        let agent = http_agent(Duration::from_secs(600));
        let mut req = agent
            .post(&self.url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream");
        for (k, v) in &self.headers {
            req = req.header(k.as_str(), v.as_str());
        }
        let session = self.session.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(s) = &session {
            req = req.header("Mcp-Session-Id", s.as_str());
        }
        let protocol = self.protocol_version.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(p) = &protocol {
            req = req.header("MCP-Protocol-Version", p.as_str());
        }
        let body = json::write(message);
        let mut r = req.send(body.as_bytes()).map_err(|e| McpError::Io(e.to_string()))?;
        let status = r.status().as_u16();
        let (content_type, new_session) = {
            let headers = r.headers();
            (
                header_value(headers, "content-type").unwrap_or_default(),
                header_value(headers, "mcp-session-id"),
            )
        };
        if let Some(s) = new_session {
            *self.session.lock().unwrap_or_else(|e| e.into_inner()) = Some(s);
        }
        let session_now = self.session.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if status == 202 || status == 204 {
            return Ok(());
        }
        if status >= 400 {
            let mut bytes = Vec::new();
            r.body_mut()
                .as_reader()
                .take(2000)
                .read_to_end(&mut bytes)
                .map_err(|e| McpError::Io(e.to_string()))?;
            let body = String::from_utf8_lossy(&bytes);
            let mut msg = format!("HTTP {status}");
            if status == 401 || status == 403 {
                msg.push_str(" (check the server's authorization header)");
            }
            if status == 404 && session_now.is_some() {
                msg.push_str(" (session expired: reconnect)");
            }
            let stripped = strip_java(&body);
            if !stripped.is_empty() {
                msg.push_str(": ");
                msg.push_str(stripped);
            }
            return Err(McpError::Io(msg));
        }
        if content_type.starts_with("text/event-stream") {
            let reader = r.into_body().into_reader();
            self.read_events(reader, id)
        } else {
            let mut bytes = Vec::new();
            r.body_mut()
                .as_reader()
                .read_to_end(&mut bytes)
                .map_err(|e| McpError::Io(e.to_string()))?;
            let body = String::from_utf8_lossy(&bytes);
            if !super::chat_support::is_java_blank(&body) {
                let msg = parse_json(&body)?;
                self.dispatch(msg);
            }
            Ok(())
        }
    }

    fn close(&self) {
        let session = self.session.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(s) = session {
            let agent = http_agent(Duration::from_secs(5));
            let mut req = agent.delete(&self.url).header("Mcp-Session-Id", s.as_str());
            for (k, v) in &self.headers {
                req = req.header(k.as_str(), v.as_str());
            }
            let _ = req.call();
        }
        self.core.mark_closed("closed");
    }
}
