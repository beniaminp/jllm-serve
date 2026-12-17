//! Port of `web/mcp/SseTransport.java`: the older HTTP+SSE transport (MCP 2024-11-05), still common. A long-lived
//! GET event stream announces the URL to POST messages to (the `endpoint` event) and carries every response.
#![forbid(unsafe_code)]

use super::chat_support::{strip_java, strip_leading_java};
use super::mcp_transport::{parse_json, JavaLines, McpError, McpTransport, TransportCore};
use indexmap::IndexMap;
use jllm_base::{json, Value};
use std::io::Read;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread;
use std::time::{Duration, Instant};

struct EndpointCell {
    value: Mutex<Option<String>>,
    ready: Condvar,
}

impl EndpointCell {
    fn new() -> EndpointCell {
        EndpointCell { value: Mutex::new(None), ready: Condvar::new() }
    }

    fn complete(&self, url: String) {
        let mut g = self.value.lock().unwrap_or_else(|e| e.into_inner());
        if g.is_none() {
            *g = Some(url);
            self.ready.notify_all();
        }
    }

    fn wait(&self, timeout: Duration) -> Option<String> {
        let deadline = Instant::now() + timeout;
        let mut g = self.value.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(v) = g.clone() {
                return Some(v);
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (ng, _) = self
                .ready
                .wait_timeout(g, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            g = ng;
        }
    }
}

fn has_scheme(s: &str) -> bool {
    let Some(i) = s.find(':') else { return false };
    if i == 0 {
        return false;
    }
    let b = s.as_bytes();
    if !b[0].is_ascii_alphabetic() {
        return false;
    }
    b[1..i]
        .iter()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.'))
}

fn normalize_path(path: &str) -> String {
    let leading = path.starts_with('/');
    let trailing = path.ends_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for p in path.split('/') {
        match p {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    let mut out = String::new();
    if leading {
        out.push('/');
    }
    out.push_str(&parts.join("/"));
    if trailing && !out.ends_with('/') {
        out.push('/');
    }
    out
}

/// `java.net.URI.resolve` for the forms an MCP SSE endpoint event uses (absolute URL, absolute path, relative path,
/// `//authority`, `?query`, `#fragment`).
pub fn resolve_uri(base: &str, reference: &str) -> String {
    let r = reference;
    if has_scheme(r) {
        return r.to_string();
    }
    let Some((scheme, after_scheme)) = base.split_once(':') else {
        return r.to_string();
    };
    if let Some(rest) = r.strip_prefix("//") {
        return format!("{scheme}://{rest}");
    }
    if !after_scheme.starts_with("//") {
        return r.to_string();
    }
    let after = &after_scheme[2..];
    let auth_end = after.find(['/', '?', '#']).unwrap_or(after.len());
    let authority = &after[..auth_end];
    let rest = &after[auth_end..];
    let (base_path, base_query_frag_at) = match rest.find(['?', '#']) {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    let base_path = if base_path.is_empty() { "/" } else { base_path };
    if r.is_empty() {
        return format!("{scheme}://{authority}{base_path}{base_query_frag_at}");
    }
    if r.starts_with('#') {
        let base_no_frag = base.split('#').next().unwrap_or(base);
        return format!("{base_no_frag}{r}");
    }
    if let Some(q) = r.strip_prefix('?') {
        return format!("{scheme}://{authority}{base_path}?{q}");
    }
    let (ref_path, ref_tail) = match r.find(['?', '#']) {
        Some(i) => (&r[..i], &r[i..]),
        None => (r, ""),
    };
    if ref_path.starts_with('/') {
        return format!("{scheme}://{authority}{}{ref_tail}", normalize_path(ref_path));
    }
    let base_dir = match base_path.rfind('/') {
        Some(i) => &base_path[..=i],
        None => "/",
    };
    let merged = format!("{base_dir}{ref_path}");
    format!("{scheme}://{authority}{}{ref_tail}", normalize_path(&merged))
}

/// The older HTTP+SSE transport (MCP 2024-11-05).
pub struct SseTransport {
    core: Arc<TransportCore>,
    headers: IndexMap<String, String>,
    endpoint: Arc<EndpointCell>,
    agent: ureq::Agent,
}

impl SseTransport {
    pub fn new(
        url: String,
        headers: IndexMap<String, String>,
    ) -> Result<Arc<SseTransport>, McpError> {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .max_redirects(10)
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(15)))
            .build()
            .into();
        let mut req = agent.get(&url).header("Accept", "text/event-stream");
        for (k, v) in &headers {
            req = req.header(k.as_str(), v.as_str());
        }
        let r = req.call().map_err(|e| McpError::Io(e.to_string()))?;
        let status = r.status().as_u16();
        if status != 200 {
            drop(r);
            return Err(McpError::Io(format!("HTTP {status} from {url}")));
        }
        let reader = r.into_body().into_reader();
        let core = Arc::new(TransportCore::new());
        let endpoint = Arc::new(EndpointCell::new());
        let transport = Arc::new(SseTransport {
            core: core.clone(),
            headers,
            endpoint: endpoint.clone(),
            agent,
        });
        let weak = Arc::downgrade(&transport);
        let base_url = url.clone();
        let thread_core = core.clone();
        let thread_endpoint = endpoint.clone();
        let _ = thread::Builder::new()
            .name("mcp-sse".into())
            .spawn(move || read_stream(weak, thread_core, thread_endpoint, base_url, reader));
        match endpoint.wait(Duration::from_secs(15)) {
            Some(_) => Ok(transport),
            None => {
                transport.close();
                Err(McpError::Io(
                    "the server sent no endpoint event (is this an SSE MCP server? try the http type)"
                        .into(),
                ))
            }
        }
    }

    fn endpoint_url(&self) -> Option<String> {
        self.endpoint.value.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

fn read_stream<R: Read + Send + 'static>(
    weak: Weak<SseTransport>,
    core: Arc<TransportCore>,
    endpoint: Arc<EndpointCell>,
    base_url: String,
    reader: R,
) {
    let mut lines = JavaLines::new(reader);
    let mut event = "message".to_string();
    let mut data = String::new();
    loop {
        match lines.next_line() {
            Ok(Some(line)) => {
                if line.is_empty() {
                    if !data.is_empty() {
                        if event == "endpoint" {
                            endpoint.complete(resolve_uri(&base_url, strip_java(&data)));
                        } else if let Ok(msg) = parse_json(&data)
                            && let Some(t) = weak.upgrade()
                        {
                            t.dispatch(msg);
                        }
                    }
                    event = "message".to_string();
                    data.clear();
                } else if let Some(rest) = line.strip_prefix("event:") {
                    event = strip_java(rest).to_string();
                } else if let Some(rest) = line.strip_prefix("data:") {
                    if !data.is_empty() {
                        data.push('\n');
                    }
                    data.push_str(strip_leading_java(rest));
                }
            }
            Ok(None) => {
                core.mark_closed("the server closed the event stream");
                break;
            }
            Err(e) => {
                core.mark_closed(e.to_string());
                break;
            }
        }
    }
}

impl McpTransport for SseTransport {
    fn core(&self) -> &TransportCore {
        &self.core
    }

    fn send(&self, message: &Value, _id: i64) -> Result<(), McpError> {
        let url = self
            .endpoint_url()
            .ok_or_else(|| McpError::Io("the server sent no endpoint event".into()))?;
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .max_redirects(10)
            .http_status_as_error(false)
            .timeout_connect(Some(Duration::from_secs(15)))
            .timeout_global(Some(Duration::from_secs(60)))
            .build()
            .into();
        let mut req = agent
            .post(&url)
            .header("Content-Type", "application/json");
        for (k, v) in &self.headers {
            req = req.header(k.as_str(), v.as_str());
        }
        let body = json::write(message);
        let mut r = req.send(body.as_bytes()).map_err(|e| McpError::Io(e.to_string()))?;
        let status = r.status().as_u16();
        if status >= 400 {
            let mut bytes = Vec::new();
            let _ = r.body_mut().as_reader().read_to_end(&mut bytes);
            let text = String::from_utf8_lossy(&bytes);
            return Err(McpError::Io(format!("HTTP {status}: {text}")));
        }
        Ok(())
    }

    fn close(&self) {
        self.agent.clone().shutdown();
        self.core.mark_closed("closed");
    }
}

impl Drop for SseTransport {
    fn drop(&mut self) {
        if !self.core.is_closed() {
            self.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_uri_matches_java_uri_resolve() {
        assert_eq!(
            resolve_uri("http://127.0.0.1:9/sse", "/messages?sessionId=abc"),
            "http://127.0.0.1:9/messages?sessionId=abc"
        );
        assert_eq!(
            resolve_uri("http://127.0.0.1:9/sse", "messages?a=1"),
            "http://127.0.0.1:9/messages?a=1"
        );
        assert_eq!(
            resolve_uri("http://host/api/sse", "msg"),
            "http://host/api/msg"
        );
        assert_eq!(
            resolve_uri("http://host/sse", "https://other.example/x"),
            "https://other.example/x"
        );
        assert_eq!(
            resolve_uri("http://host/sse", "//other.example/x"),
            "http://other.example/x"
        );
        assert_eq!(
            resolve_uri("http://host/sse?q=1", "?r=2"),
            "http://host/sse?r=2"
        );
    }
}
