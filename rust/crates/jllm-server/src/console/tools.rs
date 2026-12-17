//! The tool seam of work package W3: the read-only `ToolsConfig.general()` fields the chat loop and image fetching
//! use, the `Tool` / `ToolRegistry` traits (`web/tools/Tool.java`, `ToolRegistry.java`), an empty registry for a fresh
//! server, and the timeout / truncation helper of `ToolRegistry.call`. The built-in tools, MCP client and the tools
//! controller belong to work packages W4 and W5 and plug a registry in through `ConsoleServer::set_tool_registry`;
//! until then `/api/chat` behaves as Java when none of the requested tool names is available (the request still runs
//! without a tools block, and `/api/tools*` stays `501 Unsupported(... WP W4/W5)`).
#![forbid(unsafe_code)]

use super::chat_support::{java_string_of_value, jbool};
use super::error::ConsoleError;
use super::web_properties::WebProperties;
use indexmap::IndexMap;
use jllm_base::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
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

/// Read-only port of `web/tools/ToolsConfig.java` for the fields W3 needs (the W4 `ToolsController` will grow the
/// editing and MCP parts).
pub struct ToolsConfig {
    file: PathBuf,
    root: IndexMap<String, Value>,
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
        Ok(ToolsConfig { file, root })
    }

    pub fn file(&self) -> &Path {
        &self.file
    }

    /// A copy of the `root` tool settings (like Java `general()`, which clamps and defaults on every call).
    pub fn general(&self) -> General {
        let empty = IndexMap::new();
        let section = |key: &str| -> &IndexMap<String, Value> {
            match self.root.get(key) {
                Some(Value::Object(m)) => m,
                _ => &empty,
            }
        };
        let s = section("search");
        let f = section("fetch");
        let a = section("agent");
        let disabled: Vec<String> = match self.root.get("disabledBuiltins") {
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
}

/// `web/tools/Tool.java`: a function the model can call.
pub trait Tool: Send + Sync {
    /// The function name the model uses (`[A-Za-z0-9_-]{1,64}`).
    fn name(&self) -> &str;
    fn description(&self) -> &str;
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
                    ("description", Value::Str(self.description().to_string())),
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

/// `web/tools/ToolRegistry.java`: the tools the chat can offer. W4/W5 supply the real implementation (built-ins and
/// MCP servers); `EmptyTools` is the fresh server's registry: no tools are available.
///
/// `select` has the Java default: the available tools whose names are in `names`, in `available()` order, so
/// unknown names are skipped (a server may have gone away).
pub trait ToolRegistry: Send + Sync {
    fn available(&self) -> Vec<Arc<dyn Tool>>;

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

/// The default registry before W4/W5 are attached.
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
        let _ = tx.send(tool.call(&arguments));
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

    #[test]
    fn general_defaults_and_clamps_like_java() {
        let dir = tempfile::tempdir().unwrap();
        let props = WebProperties {
            tools_file: dir.path().join("tools.json").display().to_string(),
            ..WebProperties::defaults()
        };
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
}
