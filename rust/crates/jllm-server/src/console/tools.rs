//! Port of `web/tools/ToolsConfig.java`, `Tool.java` and `ToolRegistry.java` (work packages W3 and W4): the tool
//! settings file (`jllm.web.tools-file`), the `Tool` / `ToolRegistry` seams, the timeout / truncation helper of
//! `ToolRegistry.call`, and the full settings editing API (`set_general`, `mcp_servers`, `pretty`). The built-in tools
//! themselves live in `builtin_tools.rs`, `image_tools.rs`, `describe_image.rs`, `audio_tools.rs` and `video_tool.rs`;
//! the MCP client is W5 (its routes answer `Unsupported(... WP W5)`), but the `mcpServers` entries of the file are
//! already readable and writable here as Java does.
#![forbid(unsafe_code)]

use super::chat_support::{java_string_of_value, jbool};
use super::error::ConsoleError;
use super::web_properties::WebProperties;
use indexmap::IndexMap;
use jllm_base::{json, javafmt, Value};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Mutex};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// `ToolsConfig.Search`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Search {
    pub provider: String,
    pub searxng_url: String,
    pub brave_api_key: String,
    pub max_results: i32,
}

/// `ToolsConfig.Fetch`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fetch {
    pub allow_private_addresses: bool,
    pub max_chars: i32,
}

/// `ToolsConfig.Agent`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Agent {
    pub max_rounds: i32,
    pub max_result_chars: i32,
    pub timeout_seconds: i32,
}

/// `ToolsConfig.General`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct General {
    pub search: Search,
    pub fetch: Fetch,
    pub agent: Agent,
    pub disabled_builtins: Vec<String>,
}

/// The nullable request record of `PUT /api/tools/settings` (the Java boxed fields of `ToolsConfig.General`).
#[derive(Clone, Debug, Default)]
pub struct GeneralInput {
    pub search: Option<SearchInput>,
    pub fetch: Option<FetchInput>,
    pub agent: Option<AgentInput>,
    pub disabled_builtins: Option<Vec<String>>,
}

#[derive(Clone, Debug, Default)]
pub struct SearchInput {
    pub provider: Option<String>,
    pub searxng_url: Option<String>,
    pub brave_api_key: Option<String>,
    pub max_results: Option<i32>,
}

#[derive(Clone, Debug, Default)]
pub struct FetchInput {
    pub allow_private_addresses: Option<bool>,
    pub max_chars: Option<i32>,
}

#[derive(Clone, Debug, Default)]
pub struct AgentInput {
    pub max_rounds: Option<i32>,
    pub max_result_chars: Option<i32>,
    pub timeout_seconds: Option<i32>,
}

fn json_str_opt(o: &IndexMap<String, Value>, key: &str) -> Result<Option<String>, ConsoleError> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Str(s)) => Ok(Some(s.clone())),
        Some(other) => Err(ConsoleError::bad_request(format!(
            "invalid JSON: {key} must be a string, got {}",
            java_string_of_value(Some(other))
        ))),
    }
}

fn json_int_opt(o: &IndexMap<String, Value>, key: &str) -> Result<Option<i32>, ConsoleError> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Long(n)) => {
            Ok(Some(i32::try_from(*n).map_err(|_| ConsoleError::bad_request(format!("{key} is out of range")))?))
        }
        Some(Value::Double(d)) => Ok(Some(*d as i32)),
        Some(Value::Float(f)) => Ok(Some(*f as i32)),
        Some(Value::Str(s)) => javafmt::parse_int(s).map(Some).ok_or_else(|| ConsoleError::bad_request(format!("{key} must be an integer"))),
        Some(other) => Err(ConsoleError::bad_request(format!(
            "invalid JSON: {key} must be an integer, got {}",
            java_string_of_value(Some(other))
        ))),
    }
}

fn json_bool_opt(o: &IndexMap<String, Value>, key: &str) -> Result<Option<bool>, ConsoleError> {
    match o.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(other) => Err(ConsoleError::bad_request(format!(
            "invalid JSON: {key} must be true or false, got {}",
            java_string_of_value(Some(other))
        ))),
    }
}

impl GeneralInput {
    /// Parses the JSON body of `PUT /api/tools/settings`. Missing/null `search`, `fetch` or `agent` is Java's
    /// `"search, fetch and agent are required"` error.
    pub fn from_json(body: &IndexMap<String, Value>) -> Result<GeneralInput, ConsoleError> {
        let obj = |key: &str| -> Result<&IndexMap<String, Value>, ConsoleError> {
            match body.get(key) {
                Some(Value::Object(m)) => Ok(m),
                _ => Err(ConsoleError::bad_request("search, fetch and agent are required")),
            }
        };
        let s = obj("search")?;
        let f = obj("fetch")?;
        let a = obj("agent")?;
        let disabled = match body.get("disabledBuiltins") {
            None | Some(Value::Null) => None,
            Some(Value::Array(l)) => Some(l.iter().map(|v| java_string_of_value(Some(v))).collect()),
            Some(_) => return Err(ConsoleError::bad_request("disabledBuiltins must be a list of names")),
        };
        Ok(GeneralInput {
            search: Some(SearchInput {
                provider: json_str_opt(s, "provider")?,
                searxng_url: json_str_opt(s, "searxngUrl")?,
                brave_api_key: json_str_opt(s, "braveApiKey")?,
                max_results: json_int_opt(s, "maxResults")?,
            }),
            fetch: Some(FetchInput {
                allow_private_addresses: json_bool_opt(f, "allowPrivateAddresses")?,
                max_chars: json_int_opt(f, "maxChars")?,
            }),
            agent: Some(AgentInput {
                max_rounds: json_int_opt(a, "maxRounds")?,
                max_result_chars: json_int_opt(a, "maxResultChars")?,
                timeout_seconds: json_int_opt(a, "timeoutSeconds")?,
            }),
            disabled_builtins: disabled,
        })
    }
}

/// Port of `web/tools/ToolsConfig.java`: the JSON tool settings and MCP server entries of `jllm.web.tools-file`.
pub struct ToolsConfig {
    file: PathBuf,
    root: Mutex<IndexMap<String, Value>>,
}

fn clamp(v: i64, lo: i64, hi: i64) -> i64 {
    v.max(lo).min(hi)
}

fn num_or(v: Option<&Value>, def: i64) -> i64 {
    match v {
        Some(Value::Long(n)) => *n,
        Some(Value::Double(d)) => *d as i64,
        Some(Value::Float(f)) => *f as i64,
        _ => def,
    }
}

fn java_trim(s: &str) -> &str {
    javafmt::trim(s)
}

fn add_numbers(map: &mut IndexMap<String, Value>, key: &str, v: i64) {
    map.insert(key.to_string(), Value::Long(v));
}

impl ToolsConfig {
    /// Reads `props.tools_file` if it exists; a malformed file fails the same way Java's constructor does.
    pub fn load(props: &WebProperties) -> Result<ToolsConfig, ConsoleError> {
        let file = std::path::absolute(Path::new(&props.tools_file))
            .unwrap_or_else(|_| PathBuf::from(&props.tools_file));
        let root = if file.is_file() {
            let text = std::fs::read_to_string(&file)
                .map_err(|e| ConsoleError::internal(format!("cannot read {}: {e}", file.display())))?;
            json::parse_object(&text)
                .map_err(|e| ConsoleError::internal(format!("{}: {e}", file.display())))?
        } else {
            IndexMap::new()
        };
        Ok(ToolsConfig { file, root: Mutex::new(root) })
    }

    pub fn file(&self) -> &Path {
        &self.file
    }

    /// A copy of the `root` tool settings (like Java `general()`, which clamps and defaults on every call).
    pub fn general(&self) -> General {
        let root = self.root.lock().unwrap_or_else(|e| e.into_inner());
        let empty = IndexMap::new();
        let section = |key: &str| -> &IndexMap<String, Value> {
            match root.get(key) {
                Some(Value::Object(m)) => m,
                _ => &empty,
            }
        };
        let s = section("search");
        let f = section("fetch");
        let a = section("agent");
        let disabled: Vec<String> = match root.get("disabledBuiltins") {
            Some(Value::Array(d)) => d.iter().map(|x| java_string_of_value(Some(x))).collect(),
            _ => Vec::new(),
        };
        General {
            search: Search {
                provider: super::chat_support::jstr(s, "provider", "auto").to_string(),
                searxng_url: super::chat_support::jstr(s, "searxngUrl", "").to_string(),
                brave_api_key: super::chat_support::jstr(s, "braveApiKey", "").to_string(),
                max_results: clamp(num_or(s.get("maxResults"), 5), 1, 20) as i32,
            },
            fetch: Fetch {
                allow_private_addresses: jbool(f, "allowPrivateAddresses", false),
                max_chars: clamp(num_or(f.get("maxChars"), 8000), 500, 200_000) as i32,
            },
            agent: Agent {
                max_rounds: clamp(num_or(a.get("maxRounds"), 6), 1, 50) as i32,
                max_result_chars: clamp(num_or(a.get("maxResultChars"), 8000), 200, 200_000) as i32,
                timeout_seconds: clamp(num_or(a.get("timeoutSeconds"), 60), 1, 3600) as i32,
            },
            disabled_builtins: disabled,
        }
    }

    /// `ToolsConfig.setGeneral`: validates and writes the file, keeping MCP server entries and unknown top-level keys.
    pub fn set_general(&self, g: &GeneralInput) -> Result<(), ConsoleError> {
        let (search_in, fetch_in, agent_in) = match (&g.search, &g.fetch, &g.agent) {
            (Some(s), Some(f), Some(a)) => (s, f, a),
            _ => return Err(ConsoleError::bad_request("search, fetch and agent are required")),
        };
        let provider = search_in.provider.clone().unwrap_or_else(|| "auto".to_string());
        if !["auto", "duckduckgo", "searxng", "brave"].contains(&provider.as_str()) {
            return Err(ConsoleError::bad_request(
                "search provider must be auto, duckduckgo, searxng or brave",
            ));
        }
        let searx = java_trim(search_in.searxng_url.as_deref().unwrap_or("")).to_string();
        if !searx.is_empty() {
            let lower = searx.to_ascii_lowercase();
            let rest = lower.strip_prefix("http://").or_else(|| lower.strip_prefix("https://"));
            if rest.is_none_or(|r| r.is_empty()) {
                return Err(ConsoleError::bad_request(
                    "the SearXNG URL must start with http:// or https://",
                ));
            }
        }
        let cur = self.general();
        let brave = java_trim(search_in.brave_api_key.as_deref().unwrap_or("")).to_string();
        let mut root = self.root.lock().unwrap_or_else(|e| e.into_inner());
        let mut search = IndexMap::new();
        search.insert("provider".into(), Value::Str(provider));
        search.insert("searxngUrl".into(), Value::Str(searx));
        search.insert("braveApiKey".into(), Value::Str(brave));
        add_numbers(&mut search, "maxResults", i64::from(search_in.max_results.unwrap_or(cur.search.max_results)));
        let mut fetch = IndexMap::new();
        fetch.insert(
            "allowPrivateAddresses".into(),
            Value::Bool(fetch_in.allow_private_addresses.unwrap_or(cur.fetch.allow_private_addresses)),
        );
        add_numbers(&mut fetch, "maxChars", i64::from(fetch_in.max_chars.unwrap_or(cur.fetch.max_chars)));
        let mut agent = IndexMap::new();
        add_numbers(&mut agent, "maxRounds", i64::from(agent_in.max_rounds.unwrap_or(cur.agent.max_rounds)));
        add_numbers(
            &mut agent,
            "maxResultChars",
            i64::from(agent_in.max_result_chars.unwrap_or(cur.agent.max_result_chars)),
        );
        add_numbers(
            &mut agent,
            "timeoutSeconds",
            i64::from(agent_in.timeout_seconds.unwrap_or(cur.agent.timeout_seconds)),
        );
        root.insert("search".into(), Value::Object(search));
        root.insert("fetch".into(), Value::Object(fetch));
        root.insert("agent".into(), Value::Object(agent));
        let disabled: Vec<Value> = g
            .disabled_builtins
            .as_ref()
            .map(|l| l.iter().cloned().map(Value::Str).collect())
            .unwrap_or_default();
        root.insert("disabledBuiltins".into(), Value::Array(disabled));
        self.save_locked(&root)
    }

    /// The `mcpServers` entries, by name (copies; Java `mcpServers()`).
    pub fn mcp_servers(&self) -> IndexMap<String, IndexMap<String, Value>> {
        let root = self.root.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = IndexMap::new();
        if let Some(Value::Object(m)) = root.get("mcpServers") {
            for (k, v) in m {
                if let Value::Object(mm) = v {
                    out.insert(k.clone(), mm.clone());
                }
            }
        }
        out
    }

    /// `ToolsConfig.putMcpServer`: adds or replaces one entry and writes the file.
    pub fn put_mcp_server(&self, name: &str, entry: IndexMap<String, Value>) -> Result<(), ConsoleError> {
        let mut root = self.root.lock().unwrap_or_else(|e| e.into_inner());
        let servers = root
            .entry("mcpServers".to_string())
            .or_insert_with(|| Value::Object(IndexMap::new()));
        if !matches!(servers, Value::Object(_)) {
            *servers = Value::Object(IndexMap::new());
        }
        if let Value::Object(m) = servers {
            m.insert(name.to_string(), Value::Object(entry));
        }
        self.save_locked(&root)
    }

    /// `ToolsConfig.removeMcpServer`: removes one entry (and writes only when it existed).
    pub fn remove_mcp_server(&self, name: &str) -> Result<(), ConsoleError> {
        let mut root = self.root.lock().unwrap_or_else(|e| e.into_inner());
        let changed = match root.get_mut("mcpServers") {
            Some(Value::Object(m)) => m.shift_remove(name).is_some(),
            _ => false,
        };
        if changed {
            self.save_locked(&root)?;
        }
        Ok(())
    }

    fn save_locked(&self, root: &IndexMap<String, Value>) -> Result<(), ConsoleError> {
        let write = || -> std::io::Result<()> {
            if let Some(parent) = self.file.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            let name = self.file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let tmp = self.file.with_file_name(format!("{name}.tmp"));
            let text = format!("{}\n", ToolsConfig::pretty(&Value::Object(root.clone()), 0));
            std::fs::write(&tmp, text.as_bytes())?;
            std::fs::rename(&tmp, &self.file)
        };
        write().map_err(|_| ConsoleError::internal(format!("cannot write {}", self.file.display())))
    }

    /// Indented JSON, so the file stays pleasant to edit by hand (Java `ToolsConfig.pretty`).
    pub fn pretty(v: &Value, indent: usize) -> String {
        let pad = "  ".repeat(indent + 1);
        let end = "  ".repeat(indent);
        match v {
            Value::Object(m) => {
                if m.is_empty() {
                    return "{}".to_string();
                }
                let mut sb = String::from("{\n");
                let n = m.len();
                for (i, (k, val)) in m.iter().enumerate() {
                    sb.push_str(&pad);
                    json::write_string(k, &mut sb);
                    sb.push_str(": ");
                    sb.push_str(&ToolsConfig::pretty(val, indent + 1));
                    if i + 1 < n {
                        sb.push_str(",\n");
                    } else {
                        sb.push('\n');
                    }
                }
                sb.push_str(&end);
                sb.push('}');
                sb
            }
            Value::Array(l) if !l.is_empty() && l.iter().any(|x| matches!(x, Value::Object(_) | Value::Array(_))) => {
                let mut sb = String::from("[\n");
                for (i, val) in l.iter().enumerate() {
                    sb.push_str(&pad);
                    sb.push_str(&ToolsConfig::pretty(val, indent + 1));
                    if i + 1 < l.len() {
                        sb.push_str(",\n");
                    } else {
                        sb.push('\n');
                    }
                }
                sb.push_str(&end);
                sb.push(']');
                sb
            }
            other => json::write(other),
        }
    }
}

/// `ToolRegistry.Info`: a tool for the UI.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolInfo {
    pub name: String,
    pub description: String,
    pub source: String,
    pub enabled: bool,
    pub parameters: Value,
}

impl ToolInfo {
    pub fn to_value(&self) -> Value {
        Value::obj([
            ("name", Value::Str(self.name.clone())),
            ("description", Value::Str(self.description.clone())),
            ("source", Value::Str(self.source.clone())),
            ("enabled", Value::Bool(self.enabled)),
            ("parameters", self.parameters.clone()),
        ])
    }
}

/// `web/tools/Tool.java`: a function the model can call.
pub trait Tool: Send + Sync {
    /// The function name the model uses (`[A-Za-z0-9_-]{1,64}`).
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    /// The description seen by the UI and the model. `Speak` builds its `Voices: ...` suffix per call, as Java's
    /// `description()` does.
    fn description_dynamic(&self) -> String {
        self.description().to_string()
    }
    /// JSON schema of the arguments object.
    fn parameters(&self) -> Value;
    /// `builtin`, or the MCP server's name.
    fn source(&self) -> &str;
    /// Time limit of a call in seconds, given the configured one.
    fn timeout_seconds(&self, configured: i32) -> i32 {
        configured
    }
    /// Runs the tool; the text goes back to the model. `Err(message)` is the model-readable failure.
    fn call(&self, arguments: &IndexMap<String, Value>) -> Result<String, String>;
    /// The OpenAI `tools` entry.
    fn spec(&self) -> Value {
        Value::obj([
            ("type", Value::Str("function".into())),
            (
                "function",
                Value::obj([
                    ("name", Value::Str(self.name().to_string())),
                    ("description", Value::Str(self.description_dynamic())),
                    ("parameters", self.parameters()),
                ]),
            ),
        ])
    }
}

/// `ToolRegistry.Outcome`: the text sent to the model, whether it was an error and how long the call took.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolOutcome {
    pub content: String,
    pub error: bool,
    pub millis: i64,
}

impl ToolOutcome {
    pub fn new(content: impl Into<String>, error: bool, millis: i64) -> ToolOutcome {
        ToolOutcome { content: content.into(), error, millis }
    }
}

/// `web/tools/ToolRegistry.java`: the tools the chat can offer. W4 installs `BuiltinToolRegistry` by default; tests
/// can still replace it with a fake registry or `EmptyTools`.
pub trait ToolRegistry: Send + Sync {
    fn available(&self) -> Vec<Arc<dyn Tool>>;

    /// All tools, including switched-off built-ins, as the Tools tab lists them. The trait default describes the
    /// available tools as enabled; `BuiltinToolRegistry` overrides it to include disabled built-ins.
    fn describe(&self) -> Vec<ToolInfo> {
        self.available()
            .into_iter()
            .map(|t| ToolInfo {
                name: t.name().to_string(),
                description: t.description_dynamic(),
                source: t.source().to_string(),
                enabled: true,
                parameters: t.parameters(),
            })
            .collect()
    }

    /// `ToolRegistry.find`: the usable tool with this name, or Java's `NoSuchElementException("no tool " + name)`.
    fn find(&self, name: &str) -> Result<Arc<dyn Tool>, ConsoleError> {
        self.available()
            .into_iter()
            .find(|t| t.name() == name)
            .ok_or_else(|| ConsoleError::not_found(format!("no tool {name}")))
    }

    fn select(&self, names: &[String]) -> Vec<Arc<dyn Tool>> {
        if names.is_empty() {
            return Vec::new();
        }
        self.available()
            .into_iter()
            .filter(|t| names.iter().any(|n| n == t.name()))
            .collect()
    }

    fn call(&self, tool: &Arc<dyn Tool>, arguments: &IndexMap<String, Value>) -> ToolOutcome;
}

/// The default registry before W4/W5 are attached (and the tests' "no tools" registry).
#[derive(Default)]
pub struct EmptyTools;

impl ToolRegistry for EmptyTools {
    fn available(&self) -> Vec<Arc<dyn Tool>> {
        Vec::new()
    }

    fn call(&self, _tool: &Arc<dyn Tool>, _arguments: &IndexMap<String, Value>) -> ToolOutcome {
        ToolOutcome::new("no tool registry is attached", true, 0)
    }
}

/// The timeout / exception / truncation behaviour of Java `ToolRegistry.call`, usable by a registry implementation.
pub fn call_with_limits(tool: Arc<dyn Tool>, arguments: IndexMap<String, Value>, agent: &Agent) -> ToolOutcome {
    let t0 = Instant::now();
    let limit = tool.timeout_seconds(agent.timeout_seconds);
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| tool.call(&arguments)));
        let out = match result {
            Ok(r) => r,
            Err(_) => Err("tool panicked".to_string()),
        };
        let _ = tx.send(out);
    });
    let mut text;
    let mut error = false;
    match rx.recv_timeout(Duration::from_secs(limit.max(0) as u64)) {
        Ok(Ok(s)) => text = s,
        Ok(Err(msg)) => {
            text = msg;
            error = true;
        }
        Err(mpsc::RecvTimeoutError::Timeout) => {
            text = format!("the tool did not finish within {limit} s");
            error = true;
        }
        Err(mpsc::RecvTimeoutError::Disconnected) => {
            text = "cancelled".to_string();
            error = true;
        }
    }
    if text.is_empty() {
        text = String::new();
    }
    let max = agent.max_result_chars.max(0) as usize;
    if text.encode_utf16().count() > max {
        let mut cut = String::new();
        let mut units = 0usize;
        for c in text.chars() {
            let n = c.len_utf16();
            if units + n > max {
                break;
            }
            cut.push(c);
            units += n;
        }
        text = format!("{cut}\n[truncated at {max} characters]");
    }
    let millis = t0.elapsed().as_millis() as i64;
    ToolOutcome { content: text, error, millis }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn props_at(dir: &Path) -> WebProperties {
        WebProperties {
            tools_file: dir.join("tools.json").display().to_string(),
            ..WebProperties::defaults()
        }
    }

    #[test]
    fn general_defaults_and_clamps_like_java() {
        let dir = tempfile::tempdir().unwrap();
        let props = props_at(dir.path());
        let c = ToolsConfig::load(&props).unwrap();
        let g = c.general();
        assert_eq!(g.search.provider, "auto");
        assert_eq!(g.fetch.max_chars, 8000);
        assert!(!g.fetch.allow_private_addresses);
        assert_eq!(g.agent.max_rounds, 6);
        assert_eq!(g.agent.max_result_chars, 8000);
        assert_eq!(g.agent.timeout_seconds, 60);
        assert!(g.disabled_builtins.is_empty());

        std::fs::write(
            &props.tools_file,
            "{\"fetch\":{\"allowPrivateAddresses\":true,\"maxChars\":10},\"agent\":{\"maxRounds\":99},\"disabledBuiltins\":[\"calculator\",3]}",
        )
        .unwrap();
        let c = ToolsConfig::load(&props).unwrap();
        let g = c.general();
        assert!(g.fetch.allow_private_addresses);
        assert_eq!(g.fetch.max_chars, 500);
        assert_eq!(g.agent.max_rounds, 50);
        assert_eq!(g.disabled_builtins, vec!["calculator".to_string(), "3".to_string()]);
    }

    #[test]
    fn set_general_validates_and_writes_like_java() {
        let dir = tempfile::tempdir().unwrap();
        let props = props_at(dir.path());
        let c = ToolsConfig::load(&props).unwrap();
        let input = GeneralInput {
            search: Some(SearchInput {
                provider: Some("bing".into()),
                max_results: Some(5),
                ..Default::default()
            }),
            fetch: Some(FetchInput { max_chars: Some(8000), ..Default::default() }),
            agent: Some(AgentInput { max_rounds: Some(4), max_result_chars: Some(8000), timeout_seconds: Some(60) }),
            disabled_builtins: None,
        };
        let e = c.set_general(&input).unwrap_err();
        assert_eq!(e.message(), "search provider must be auto, duckduckgo, searxng or brave");
        assert_eq!(e.status(), 400);

        let bad_searx = GeneralInput {
            search: Some(SearchInput { provider: Some("auto".into()), searxng_url: Some("ftp://x".into()), ..Default::default() }),
            fetch: Some(FetchInput::default()),
            agent: Some(AgentInput::default()),
            disabled_builtins: None,
        };
        assert_eq!(c.set_general(&bad_searx).unwrap_err().message(), "the SearXNG URL must start with http:// or https://");

        let good = GeneralInput {
            search: Some(SearchInput {
                provider: Some("auto".into()),
                searxng_url: Some("  http://127.0.0.1:8080  ".into()),
                brave_api_key: Some(" key ".into()),
                max_results: Some(5),
            }),
            fetch: Some(FetchInput { allow_private_addresses: Some(false), max_chars: Some(8000) }),
            agent: Some(AgentInput { max_rounds: Some(4), max_result_chars: Some(8000), timeout_seconds: Some(60) }),
            disabled_builtins: Some(vec!["calculator".into()]),
        };
        c.set_general(&good).unwrap();
        let stored = std::fs::read_to_string(&props.tools_file).unwrap();
        assert_eq!(
            stored,
            "{\n  \"search\": {\n    \"provider\": \"auto\",\n    \"searxngUrl\": \"http://127.0.0.1:8080\",\n    \"braveApiKey\": \"key\",\n    \"maxResults\": 5\n  },\n  \"fetch\": {\n    \"allowPrivateAddresses\": false,\n    \"maxChars\": 8000\n  },\n  \"agent\": {\n    \"maxRounds\": 4,\n    \"maxResultChars\": 8000,\n    \"timeoutSeconds\": 60\n  },\n  \"disabledBuiltins\": [\"calculator\"]\n}\n"
        );
        let g = c.general();
        assert_eq!(g.agent.max_rounds, 4);
        assert_eq!(g.disabled_builtins, vec!["calculator".to_string()]);
        assert_eq!(g.search.searxng_url, "http://127.0.0.1:8080");

        // missing sections -> Java's message
        let e = GeneralInput::from_json(&json::parse_object("{}").unwrap()).unwrap_err();
        assert_eq!(e.message(), "search, fetch and agent are required");
    }

    #[test]
    fn mcp_servers_round_trip_and_pretty_matches_java() {
        let dir = tempfile::tempdir().unwrap();
        let props = props_at(dir.path());
        let c = ToolsConfig::load(&props).unwrap();
        let mut entry = IndexMap::new();
        entry.insert("command".into(), Value::Str("npx".into()));
        entry.insert("args".into(), Value::Array(vec![Value::Str("-y".into()), Value::Str("srv".into())]));
        c.put_mcp_server("files", entry.clone()).unwrap();
        assert_eq!(c.mcp_servers().get("files"), Some(&entry));
        let stored = std::fs::read_to_string(&props.tools_file).unwrap();
        assert_eq!(
            stored,
            "{\n  \"mcpServers\": {\n    \"files\": {\n      \"command\": \"npx\",\n      \"args\": [\"-y\",\"srv\"]\n    }\n  }\n}\n"
        );
        c.remove_mcp_server("files").unwrap();
        assert!(c.mcp_servers().is_empty());
        assert_eq!(ToolsConfig::pretty(&Value::obj([("a", Value::Long(1))]), 0), "{\n  \"a\": 1\n}");
        assert_eq!(ToolsConfig::pretty(&Value::Array(vec![Value::Long(1), Value::Long(2)]), 0), "[1,2]");
    }
}
