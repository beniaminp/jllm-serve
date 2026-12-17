//! Port of `web/mcp/McpManager.java`: the MCP servers of the tool settings. Connects them at startup, keeps their
//! tool lists and exposes their tools as `<server>__<tool>` functions. A server whose connection drops shows as
//! failed until reconnected.
#![forbid(unsafe_code)]

use super::chat_support::{is_java_blank, java_string_of_value, jstr};
use super::log_buffer;
use super::mcp_http::HttpTransport;
use super::mcp_sse::SseTransport;
use super::mcp_stdio::StdioTransport;
use super::mcp_transport::{json_list, json_map, McpError, McpTransport};
use super::tools::{Tool, ToolsConfig};
use super::error::ConsoleError;
use indexmap::IndexMap;
use jllm_base::{json, Value};
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const PROTOCOL_VERSION: &str = "2025-06-18";
pub const MASK: &str = "••••••";
const INIT_TIMEOUT: Duration = Duration::from_secs(60); // npx / uvx may download the server first

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Disabled,
    Connecting,
    Connected,
    Failed,
}

impl State {
    pub fn name(self) -> &'static str {
        match self {
            State::Disabled => "DISABLED",
            State::Connecting => "CONNECTING",
            State::Connected => "CONNECTED",
            State::Failed => "FAILED",
        }
    }
}

/// A tool as the server describes it.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolInfo {
    pub name: String,
    pub function: String,
    pub description: String,
    pub input_schema: Value,
}

impl ToolInfo {
    pub fn to_value(&self) -> Value {
        Value::obj([
            ("name", Value::Str(self.name.clone())),
            ("function", Value::Str(self.function.clone())),
            ("description", Value::Str(self.description.clone())),
            ("inputSchema", self.input_schema.clone()),
        ])
    }
}

/// One configured server and its connection, as `McpManager.ServerView` shows it.
#[derive(Clone, Debug)]
pub struct ServerView {
    pub name: String,
    pub kind: String,
    pub config: IndexMap<String, Value>,
    pub state: State,
    pub error: Option<String>,
    pub server_name: String,
    pub server_version: String,
    pub instructions: String,
    pub tools: Vec<ToolInfo>,
    pub connected_at: i64,
}

impl ServerView {
    pub fn to_value(&self) -> Value {
        Value::obj([
            ("name", Value::Str(self.name.clone())),
            ("type", Value::Str(self.kind.clone())),
            ("config", Value::Object(self.config.clone())),
            ("state", Value::Str(self.state.name().into())),
            (
                "error",
                self.error.as_ref().map(|e| Value::Str(e.clone())).unwrap_or(Value::Null),
            ),
            ("serverName", Value::Str(self.server_name.clone())),
            ("serverVersion", Value::Str(self.server_version.clone())),
            ("instructions", Value::Str(self.instructions.clone())),
            ("tools", Value::Array(self.tools.iter().map(ToolInfo::to_value).collect())),
            ("connectedAt", Value::Long(self.connected_at)),
        ])
    }
}

struct ConnInner {
    state: State,
    error: Option<String>,
    transport: Option<Arc<dyn McpTransport>>,
    server_name: String,
    server_version: String,
    instructions: String,
    tools: Vec<ToolInfo>,
    connected_at: i64,
}

struct Connection {
    name: String,
    config: IndexMap<String, Value>,
    inner: Mutex<ConnInner>,
}

impl Connection {
    fn new(name: String, config: IndexMap<String, Value>) -> Connection {
        Connection {
            name,
            config,
            inner: Mutex::new(ConnInner {
                state: State::Disabled,
                error: None,
                transport: None,
                server_name: String::new(),
                server_version: String::new(),
                instructions: String::new(),
                tools: Vec::new(),
                connected_at: 0,
            }),
        }
    }

    fn view(&self) -> ServerView {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = inner.state;
        let mut error = inner.error.clone();
        if state == State::Connected
            && let Some(t) = &inner.transport
            && t.is_closed()
        {
            state = State::Failed;
            error = t.closed_reason();
        }
        ServerView {
            name: self.name.clone(),
            kind: server_type(&self.config),
            config: redact(&self.config),
            state,
            error,
            server_name: inner.server_name.clone(),
            server_version: inner.server_version.clone(),
            instructions: inner.instructions.clone(),
            tools: inner.tools.clone(),
            connected_at: inner.connected_at,
        }
    }

    fn connected(&self) -> Option<(Arc<dyn McpTransport>, Vec<ToolInfo>)> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if inner.state != State::Connected {
            return None;
        }
        let t = inner.transport.clone()?;
        if t.is_closed() {
            return None;
        }
        Some((t, inner.tools.clone()))
    }

    fn transport(&self) -> Option<Arc<dyn McpTransport>> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).transport.clone()
    }
}

/// Port of `web/mcp/McpManager.java`: the configured MCP servers, their connections and their tools.
pub struct McpManager {
    config: Arc<ToolsConfig>,
    servers: Mutex<IndexMap<String, Arc<Connection>>>,
}

fn spawn_named(name: String, f: impl FnOnce() + Send + 'static) {
    let safe: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .take(64)
        .collect();
    if let Err(e) = thread::Builder::new().name(safe).spawn(f) {
        log_buffer::err(format!("MCP thread could not start: {e}"));
    }
}

impl Drop for McpManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl McpManager {
    pub fn new(config: Arc<ToolsConfig>) -> McpManager {
        McpManager { config, servers: Mutex::new(IndexMap::new()) }
    }

    /// Java's `ApplicationReadyEvent` listener: starts connecting every non-disabled configured server.
    pub fn start(&self) {
        for (name, entry) in self.config.mcp_servers() {
            let c = Arc::new(Connection::new(name.clone(), entry.clone()));
            self.servers
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(name.clone(), c.clone());
            if !entry.get("disabled").and_then(Value::as_bool).unwrap_or(false) {
                let thread_name = format!("mcp-connect-{name}");
                spawn_named(thread_name, move || connect(c));
            }
        }
    }

    pub fn list(&self) -> Vec<ServerView> {
        let servers: Vec<Arc<Connection>> = self
            .servers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        servers.iter().map(|c| c.view()).collect()
    }

    pub fn get(&self, name: &str) -> Result<ServerView, ConsoleError> {
        let c = self
            .servers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .cloned();
        match c {
            Some(c) => Ok(c.view()),
            None => Err(ConsoleError::not_found(format!("no MCP server {name}"))),
        }
    }

    /// Adds or replaces a server (Claude Desktop format) and connects it unless disabled.
    pub fn put(
        &self,
        name: &str,
        mut entry: IndexMap<String, Value>,
    ) -> Result<ServerView, ConsoleError> {
        validate(name, &entry)?;
        let previous = self.config.mcp_servers().get(name).cloned();
        for k in ["env", "headers"] {
            // masked values the UI sent back keep their stored value
            let was = previous.as_ref().and_then(|p| p.get(k)).and_then(Value::as_object).cloned();
            if let Some(was) = was
                && let Some(Value::Object(now)) = entry.get_mut(k)
            {
                for (kk, v) in now.iter_mut() {
                    if matches!(v, Value::Str(s) if s == MASK)
                        && let Some(old) = was.get(kk)
                    {
                        *v = old.clone();
                    }
                }
            }
        }
        self.config.put_mcp_server(name, entry.clone())?;
        let c = Arc::new(Connection::new(name.to_string(), entry.clone()));
        let old = self
            .servers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(name.to_string(), c.clone());
        if let Some(old) = old {
            disconnect(&old);
        }
        if !entry.get("disabled").and_then(Value::as_bool).unwrap_or(false) {
            connect(c.clone());
        }
        Ok(c.view())
    }

    pub fn remove(&self, name: &str) -> Result<(), ConsoleError> {
        let c = self
            .servers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .shift_remove(name);
        let Some(c) = c else {
            return Err(ConsoleError::not_found(format!("no MCP server {name}")));
        };
        disconnect(&c);
        self.config.remove_mcp_server(name)?;
        Ok(())
    }

    pub fn reconnect(&self, name: &str) -> Result<ServerView, ConsoleError> {
        let c = self
            .servers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(name)
            .cloned();
        let Some(c) = c else {
            return Err(ConsoleError::not_found(format!("no MCP server {name}")));
        };
        disconnect(&c);
        connect(c.clone());
        Ok(c.view())
    }

    /// The tools of the connected servers.
    pub fn tools(&self) -> Vec<Arc<dyn Tool>> {
        let servers: Vec<Arc<Connection>> = self
            .servers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        let mut out: Vec<Arc<dyn Tool>> = Vec::new();
        for c in servers {
            let Some((_t, tools)) = c.connected() else { continue };
            for info in tools {
                out.push(Arc::new(McpTool::new(c.clone(), info)));
            }
        }
        out
    }

    /// Java `DisposableBean.destroy`: disconnect every server.
    pub fn shutdown(&self) {
        let servers: Vec<Arc<Connection>> = self
            .servers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .cloned()
            .collect();
        for c in servers {
            disconnect(&c);
        }
    }
}

fn disconnect(c: &Connection) {
    let t = {
        let mut inner = c.inner.lock().unwrap_or_else(|e| e.into_inner());
        let t = inner.transport.take();
        inner.tools = Vec::new();
        inner.state = State::Disabled;
        t
    };
    if let Some(t) = t {
        t.close();
    }
}

fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn connect(c: Arc<Connection>) {
    {
        let mut inner = c.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.state = State::Connecting;
        inner.error = None;
    }
    let mut transport: Option<Arc<dyn McpTransport>> = None;
    let result: Result<(), McpError> = (|| {
        let t = open(&c.name, &c.config)?;
        transport = Some(t.clone());
        {
            let mut inner = c.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.transport = Some(t.clone());
        }
        let init = t.request(
            "initialize",
            Some(Value::obj([
                ("protocolVersion", Value::Str(PROTOCOL_VERSION.into())),
                ("capabilities", Value::obj(std::iter::empty::<(&str, Value)>())),
                (
                    "clientInfo",
                    Value::obj([
                        ("name", Value::Str("jllm-web".into())),
                        ("version", Value::Str("1.0".into())),
                    ]),
                ),
            ])),
            INIT_TIMEOUT,
        )?;
        let version = init
            .get("protocolVersion")
            .and_then(Value::as_str)
            .unwrap_or(PROTOCOL_VERSION)
            .to_string();
        t.set_protocol_version(&version);
        let info = init.get("serverInfo").and_then(Value::as_object);
        let server_name = info
            .and_then(|m| m.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let server_version = info
            .and_then(|m| m.get("version"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let instructions = init
            .get("instructions")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        {
            let mut inner = c.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.server_name = server_name.clone();
            inner.server_version = server_version.clone();
            inner.instructions = instructions;
        }
        t.notify("notifications/initialized", None)?;
        let refresh_conn = c.clone();
        t.on_notification(Arc::new(move |method: String| {
            if method == "notifications/tools/list_changed" {
                let c = refresh_conn.clone();
                spawn_named(format!("mcp-refresh-{}", c.name), move || {
                    let Some(tt) = c.transport() else { return };
                    match list_tools(&c.name, tt.as_ref()) {
                        Ok(tools) => {
                            c.inner.lock().unwrap_or_else(|e| e.into_inner()).tools = tools;
                        }
                        Err(e) => {
                            log_buffer::err(format!(
                                "[mcp {}] refreshing tools: {}",
                                c.name,
                                e.message()
                            ));
                        }
                    }
                });
            }
        }));
        let tools = list_tools(&c.name, t.as_ref())?;
        let count = tools.len();
        {
            let mut inner = c.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.tools = tools;
            inner.connected_at = now_millis();
            inner.state = State::Connected;
        }
        log_buffer::err(format!(
            "MCP server {} connected ({} {}, {} tools)",
            c.name, server_name, server_version, count
        ));
        Ok(())
    })();
    if let Err(e) = result {
        let msg = e.message().to_string();
        {
            let mut inner = c.inner.lock().unwrap_or_else(|e| e.into_inner());
            inner.state = State::Failed;
            inner.error = Some(msg.clone());
        }
        log_buffer::err(format!("MCP server {}: {}", c.name, msg));
        if let Some(t) = transport {
            t.close();
        }
        c.inner.lock().unwrap_or_else(|e| e.into_inner()).transport = None;
    }
}

fn open(name: &str, entry: &IndexMap<String, Value>) -> Result<Arc<dyn McpTransport>, McpError> {
    let mut headers = IndexMap::new();
    if let Some(h) = entry.get("headers").and_then(Value::as_object) {
        for (k, v) in h {
            headers.insert(k.clone(), java_string_of_value(Some(v)));
        }
    }
    match server_type(entry).as_str() {
        "stdio" => {
            let mut args = Vec::new();
            if let Some(a) = entry.get("args").and_then(Value::as_array) {
                for x in a {
                    args.push(java_string_of_value(Some(x)));
                }
            }
            let mut env = IndexMap::new();
            if let Some(e) = entry.get("env").and_then(Value::as_object) {
                for (k, v) in e {
                    env.insert(k.clone(), java_string_of_value(Some(v)));
                }
            }
            let cwd = entry.get("cwd").and_then(Value::as_str).map(str::to_string);
            let command = jstr(entry, "command", "");
            let t = StdioTransport::new(name, command, args, env, cwd)?;
            Ok(t as Arc<dyn McpTransport>)
        }
        "sse" => {
            let url = jstr(entry, "url", "").to_string();
            let t = SseTransport::new(url, headers)?;
            Ok(t as Arc<dyn McpTransport>)
        }
        _ => {
            let url = jstr(entry, "url", "").to_string();
            Ok(Arc::new(HttpTransport::new(url, headers)))
        }
    }
}

/// The tools of one server, with cursor paging, Java's `<prefix>__<tool>` naming and collision suffixes.
pub fn list_tools(server: &str, t: &dyn McpTransport) -> Result<Vec<ToolInfo>, McpError> {
    let mut out = Vec::new();
    let mut used: HashSet<String> = HashSet::new();
    let mut cursor: Option<String> = None;
    let prefix: String = server
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .collect();
    loop {
        let params = match &cursor {
            None => Value::obj(std::iter::empty::<(&str, Value)>()),
            Some(c) => Value::obj([("cursor", Value::Str(c.clone()))]),
        };
        let r = t.request("tools/list", Some(params), Duration::from_secs(30))?;
        let r_value = Value::Object(r);
        if let Some(tools) = json_list(&r_value, "tools") {
            for o in tools {
                let name = o.str("name", "").to_string();
                if name.is_empty() {
                    continue;
                }
                let sanitized: String = name
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
                    .collect();
                let mut function = format!("{prefix}__{sanitized}");
                if function.len() > 64 {
                    function.truncate(64);
                }
                let mut i = 2;
                while !used.insert(function.clone()) {
                    let cut: String = function.chars().take(function.len().min(60)).collect();
                    function = format!("{cut}_{i}");
                    i += 1;
                }
                let schema = json_map(o, "inputSchema")
                    .map(|m| Value::Object(m.clone()))
                    .unwrap_or_else(|| {
                        Value::obj([
                            ("type", Value::Str("object".into())),
                            ("properties", Value::obj(std::iter::empty::<(&str, Value)>())),
                        ])
                    });
                out.push(ToolInfo {
                    name,
                    function,
                    description: o.str("description", "").to_string(),
                    input_schema: schema,
                });
            }
        }
        match r_value
            .get("nextCursor")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            Some(c) => cursor = Some(c.to_string()),
            None => break,
        }
    }
    Ok(out)
}

/// `McpManager.validate`.
pub fn validate(name: &str, entry: &IndexMap<String, Value>) -> Result<(), ConsoleError> {
    if !valid_server_name(name) {
        return Err(ConsoleError::bad_request(
            "server names are 1 to 32 letters, digits, '_' or '-'",
        ));
    }
    let kind = server_type(entry);
    match kind.as_str() {
        "stdio" => {
            if is_java_blank(jstr(entry, "command", "")) {
                return Err(ConsoleError::bad_request(format!(
                    "{name}: a stdio server needs a \"command\""
                )));
            }
        }
        "http" | "sse" => {
            let url = jstr(entry, "url", "");
            if !valid_http_url(url) {
                return Err(ConsoleError::bad_request(format!(
                    "{name}: \"url\" must be an http(s) URL"
                )));
            }
        }
        _ => {
            return Err(ConsoleError::bad_request(format!(
                "{name}: type must be stdio, http or sse"
            )));
        }
    }
    Ok(())
}

fn valid_server_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 32
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn valid_http_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    let rest = if lower.starts_with("http://") {
        &url[7..]
    } else if lower.starts_with("https://") {
        &url[8..]
    } else {
        return false;
    };
    !rest.is_empty() && !rest.chars().any(|c| c == '\n' || c == '\r')
}

/// `type`, else stdio for a command, sse for a URL ending in /sse, else http.
pub fn server_type(entry: &IndexMap<String, Value>) -> String {
    let raw = match entry.get("type") {
        Some(Value::Str(s)) => s.as_str(),
        _ => match entry.get("transport") {
            Some(Value::Str(s)) => s.as_str(),
            _ => "",
        },
    };
    let t = raw.to_lowercase();
    if matches!(
        t.as_str(),
        "streamable-http" | "streamablehttp" | "streamable_http"
    ) {
        return "http".to_string();
    }
    if !t.is_empty() {
        return t;
    }
    if !is_java_blank(jstr(entry, "command", "")) {
        return "stdio".to_string();
    }
    let url = jstr(entry, "url", "");
    let without_query = url.split(['?', '#']).next().unwrap_or("");
    if without_query.ends_with("/sse") {
        "sse".to_string()
    } else {
        "http".to_string()
    }
}

/// The configuration without secret values (env and header values are masked).
pub fn redact(entry: &IndexMap<String, Value>) -> IndexMap<String, Value> {
    let mut out = entry.clone();
    for k in ["env", "headers"] {
        if let Some(m) = entry.get(k).and_then(Value::as_object) {
            let mut masked = IndexMap::new();
            for (kk, v) in m {
                let value = if java_string_of_value(Some(v)).is_empty() {
                    ""
                } else {
                    MASK
                };
                masked.insert(kk.clone(), Value::Str(value.to_string()));
            }
            out.insert(k.to_string(), Value::Object(masked));
        }
    }
    out
}

/// An MCP tool as a function the model can call.
struct McpTool {
    c: Arc<Connection>,
    info: ToolInfo,
    description: String,
}

impl McpTool {
    fn new(c: Arc<Connection>, info: ToolInfo) -> McpTool {
        let d = if is_java_blank(&info.description) {
            info.name.clone()
        } else {
            info.description.clone()
        };
        let description = format!("{d} (MCP server {})", c.name);
        McpTool { c, info, description }
    }
}

impl Tool for McpTool {
    #[allow(clippy::misnamed_getters)] // Java McpTool.name() returns ToolInfo.function(), not ToolInfo.name()
    fn name(&self) -> &str {
        &self.info.function
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters(&self) -> Value {
        self.info.input_schema.clone()
    }

    fn source(&self) -> &str {
        &self.c.name
    }

    fn call(&self, arguments: &IndexMap<String, Value>) -> Result<String, String> {
        let t = self.c.transport();
        let Some(t) = t else {
            return Err(format!("MCP server {} is not connected", self.c.name));
        };
        if t.is_closed() {
            return Err(format!("MCP server {} is not connected", self.c.name));
        }
        let r = t
            .request(
                "tools/call",
                Some(Value::obj([
                    ("name", Value::Str(self.info.name.clone())),
                    ("arguments", Value::Object(arguments.clone())),
                ])),
                Duration::from_secs(300),
            )
            .map_err(|e| e.message().to_string())?;
        let result = Value::Object(r);
        let text = content_text(&result);
        if result.bool("isError", false) {
            if is_java_blank(&text) {
                Err("the tool reported an error".to_string())
            } else {
                Err(text)
            }
        } else {
            Ok(text)
        }
    }
}

/// The text of a `tools/call` result: text parts, resource text, and placeholders for binary content.
pub fn content_text(result: &Value) -> String {
    let mut sb = String::new();
    if let Some(content) = result.list("content") {
        for p in content {
            let kind = p.str("type", "text");
            let piece = match kind {
                "text" => p.str("text", "").to_string(),
                "image" | "audio" => {
                    format!("[{kind}: {}, not shown]", p.str("mimeType", ""))
                }
                "resource" => {
                    let res = p.get("resource");
                    let text = match res.and_then(|r| r.get("text")) {
                        Some(Value::Str(s)) => Some(s.clone()),
                        _ => None,
                    };
                    match text {
                        Some(t) => t,
                        None => format!(
                            "[resource {}]",
                            res.map(|r| r.str("uri", "")).unwrap_or("")
                        ),
                    }
                }
                "resource_link" => {
                    format!("[{}: {}]", p.str("name", "resource"), p.str("uri", ""))
                }
                _ => String::new(),
            };
            if !piece.is_empty() {
                if !sb.is_empty() {
                    sb.push('\n');
                }
                sb.push_str(&piece);
            }
        }
    }
    if sb.is_empty()
        && let Some(sc) = result.get("structuredContent").filter(|v| !v.is_null())
    {
        sb.push_str(&json::write(sc));
    }
    sb
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_shapes_match_java() {
        let entry = |pairs: &[(&str, Value)]| -> IndexMap<String, Value> {
            pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
        };
        assert_eq!(
            server_type(&entry(&[("command", Value::Str("npx".into()))])),
            "stdio"
        );
        assert_eq!(
            server_type(&entry(&[("url", Value::Str("https://x/sse".into()))])),
            "sse"
        );
        assert_eq!(
            server_type(&entry(&[("url", Value::Str("https://x/mcp".into()))])),
            "http"
        );
        assert_eq!(
            server_type(&entry(&[
                ("url", Value::Str("https://x/sse".into())),
                ("type", Value::Str("streamable-http".into())),
            ])),
            "http"
        );
        assert_eq!(
            server_type(&entry(&[
                ("url", Value::Str("https://x/sse?x=1".into())),
            ])),
            "sse"
        );
        assert!(validate("bad name", &entry(&[("command", Value::Str("x".into()))])).is_err());
        assert_eq!(
            validate("bad name", &entry(&[("command", Value::Str("x".into()))]))
                .unwrap_err()
                .message(),
            "server names are 1 to 32 letters, digits, '_' or '-'"
        );
        assert!(validate("ok", &entry(&[("url", Value::Str("ftp://x".into()))])).is_err());
        assert_eq!(
            validate("ok", &entry(&[("url", Value::Str("ftp://x".into()))]))
                .unwrap_err()
                .message(),
            "ok: \"url\" must be an http(s) URL"
        );
        assert_eq!(
            validate("ok", &entry(&[("type", Value::Str("bogus".into()))]))
                .unwrap_err()
                .message(),
            "ok: type must be stdio, http or sse"
        );
        assert_eq!(
            validate("ok", &entry(&[("type", Value::Str("stdio".into()))]))
                .unwrap_err()
                .message(),
            "ok: a stdio server needs a \"command\""
        );
        let red = redact(&entry(&[
            ("command", Value::Str("x".into())),
            (
                "env",
                Value::obj([
                    ("TOKEN", Value::Str("secret".into())),
                    ("EMPTY", Value::Str(String::new())),
                ]),
            ),
        ]));
        let env = red.get("env").unwrap().as_object().unwrap();
        assert_eq!(env.get("TOKEN").unwrap().as_str(), Some(MASK));
        assert_eq!(env.get("EMPTY").unwrap().as_str(), Some(""));
    }

    #[test]
    fn content_text_matches_java() {
        let v = json::parse(
            "{\"content\":[{\"type\":\"text\",\"text\":\"a\"},{\"type\":\"image\",\"mimeType\":\"image/png\",\"data\":\"...\"},{\"type\":\"resource\",\"resource\":{\"uri\":\"x://y\",\"text\":\"res\"}}]}",
        )
        .unwrap();
        assert_eq!(content_text(&v), "a\n[image: image/png, not shown]\nres");
        let v = json::parse(
            "{\"content\":[{\"type\":\"audio\",\"mimeType\":\"audio/wav\"},{\"type\":\"resource\",\"resource\":{\"uri\":\"x://y\"}},{\"type\":\"resource_link\",\"uri\":\"u://z\"}]}",
        )
        .unwrap();
        assert_eq!(
            content_text(&v),
            "[audio: audio/wav, not shown]\n[resource x://y]\n[resource: u://z]"
        );
        let v = json::parse("{\"structuredContent\":{\"a\":1}}").unwrap();
        assert_eq!(content_text(&v), "{\"a\":1}");
        let v = json::parse("{\"content\":[],\"structuredContent\":{\"a\":1}}").unwrap();
        assert_eq!(content_text(&v), "{\"a\":1}");
    }
    #[test]
    fn list_tools_pages_names_and_resolves_collisions() {
        use crate::console::mcp_transport::TransportCore;
        struct Fake {
            core: TransportCore,
            responses: Mutex<Vec<IndexMap<String, Value>>>,
            seen: Mutex<Vec<Option<Value>>>,
        }
        impl McpTransport for Fake {
            fn core(&self) -> &TransportCore {
                &self.core
            }
            fn send(&self, _message: &Value, _id: i64) -> Result<(), McpError> {
                Ok(())
            }
            fn close(&self) {}
            fn request(
                &self,
                method: &str,
                params: Option<Value>,
                _timeout: Duration,
            ) -> Result<IndexMap<String, Value>, McpError> {
                assert_eq!(method, "tools/list");
                self.seen.lock().unwrap().push(params);
                let mut r = self.responses.lock().unwrap();
                if r.is_empty() {
                    return Ok(IndexMap::new());
                }
                Ok(r.remove(0))
            }
        }
        let long1 = "a".repeat(70);
        let long2 = format!("{}b", "a".repeat(69));
        let page1 = IndexMap::from([
            (
                "tools".to_string(),
                Value::Array(vec![
                    Value::obj([("name", Value::Str("a.b".into()))]),
                    Value::obj([("name", Value::Str("a.b".into()))]),
                    Value::obj([
                        ("name", Value::Str("x!y".into())),
                        ("description", Value::Str("d".into())),
                        (
                            "inputSchema",
                            json::parse("{\"type\":\"object\",\"properties\":{\"x\":{}}}").unwrap(),
                        ),
                    ]),
                ]),
            ),
            ("nextCursor".to_string(), Value::Str("c1".into())),
        ]);
        let page2 = IndexMap::from([(
            "tools".to_string(),
            Value::Array(vec![
                Value::obj([("name", Value::Str(long1))]),
                Value::obj([("name", Value::Str(long2))]),
            ]),
        )]);
        let fake = Fake {
            core: TransportCore::new(),
            responses: Mutex::new(vec![page1, page2]),
            seen: Mutex::new(Vec::new()),
        };
        let out = list_tools("my srv!", &fake).unwrap();
        assert_eq!(out.len(), 5);
        assert_eq!(out[0].function, "my_srv___a_b");
        assert_eq!(out[1].function, "my_srv___a_b_2");
        assert_eq!(out[2].function, "my_srv___x_y");
        assert_eq!(out[2].description, "d");
        assert!(out[2].input_schema.map("properties").unwrap().contains_key("x"));
        assert!(out[0].input_schema.map("properties").unwrap().is_empty());
        assert_eq!(out[0].input_schema.str("type", ""), "object");
        assert_eq!(out[3].function.len(), 64);
        assert_eq!(out[4].function.len(), 62);
        assert!(out[4].function.ends_with("_2"));
        assert_ne!(out[3].function, out[4].function);
        let seen = fake.seen.lock().unwrap();
        assert_eq!(seen[0], Some(Value::obj(std::iter::empty::<(&str, Value)>())));
        assert_eq!(
            seen[1],
            Some(Value::obj([("cursor", Value::Str("c1".into()))]))
        );
    }

}
