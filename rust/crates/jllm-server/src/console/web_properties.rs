//! Port of `web/WebProperties.java`: the `jllm.web.*` application properties and their validation.
#![forbid(unsafe_code)]

use jllm_base::{Error, Result, javafmt};

/// `jllm.web.*` properties (a record in Java; public fields here).
#[derive(Clone, Debug, PartialEq)]
pub struct WebProperties {
    /// Where the engine settings changed in the UI are stored (a properties file of overrides).
    pub settings_file: String,
    /// When set, `/v1/**` and `/api/**` require `Authorization: Bearer <key>`.
    pub api_key: String,
    /// Models (Hub repositories, links or local .gguf paths) loaded at startup.
    pub autoload: Vec<String>,
    /// How many log lines the console keeps.
    pub log_lines: i32,
    /// Tool settings and MCP servers (JSON).
    pub tools_file: String,
    /// How `/v1/chat/completions` returns a `<think>` block: `deepseek` or `none`.
    pub reasoning_format: String,
    /// Save conversation KV caches to disk and restore them (`KvStore`).
    pub kv_cache: bool,
    /// Where the saved caches live.
    pub kv_cache_dir: String,
    /// Disk budget; the least recently used caches are deleted beyond it.
    pub kv_cache_max_gb: f64,
    /// Shorter caches are not saved (also the least growth that saves a conversation again).
    pub kv_cache_min_tokens: i32,
    /// A request whose prefill took at least this long saves its slot's cache.
    pub kv_cache_save_after_ms: i64,
    /// More folders whose models the Models page lists and loads in place.
    pub model_dirs: Vec<String>,
    /// A paged KV cache model writes evicted blocks to `<kv-cache-dir>/blocks`.
    pub kv_spill: bool,
    /// Disk budget of those block files.
    pub kv_spill_max_gb: f64,
    /// A paged model's idle slot gives its blocks back after this long (0 = never).
    pub kv_idle_release_seconds: i64,
}

impl WebProperties {
    /// The record's compact constructor: the same four checks and messages.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        settings_file: &str,
        api_key: &str,
        autoload: Vec<String>,
        log_lines: i32,
        tools_file: &str,
        reasoning_format: &str,
        kv_cache: bool,
        kv_cache_dir: &str,
        kv_cache_max_gb: f64,
        kv_cache_min_tokens: i32,
        kv_cache_save_after_ms: i64,
        model_dirs: Vec<String>,
        kv_spill: bool,
        kv_spill_max_gb: f64,
        kv_idle_release_seconds: i64,
    ) -> Result<WebProperties> {
        if kv_cache_max_gb.is_nan() || kv_cache_max_gb < 0.0 {
            return Err(Error::invalid(format!(
                "jllm.web.kv-cache-max-gb must be 0 or more, got {}",
                javafmt::double_to_string(kv_cache_max_gb)
            )));
        }
        if kv_cache_min_tokens < 1 {
            return Err(Error::invalid(format!(
                "jllm.web.kv-cache-min-tokens must be at least 1, got {kv_cache_min_tokens}"
            )));
        }
        if kv_spill_max_gb.is_nan() || kv_spill_max_gb < 0.0 {
            return Err(Error::invalid(format!(
                "jllm.web.kv-spill-max-gb must be 0 or more, got {}",
                javafmt::double_to_string(kv_spill_max_gb)
            )));
        }
        if kv_cache_save_after_ms < 0 {
            return Err(Error::invalid(format!(
                "jllm.web.kv-cache-save-after-ms must be 0 or more, got {kv_cache_save_after_ms}"
            )));
        }
        Ok(WebProperties {
            settings_file: settings_file.to_string(),
            api_key: api_key.to_string(),
            autoload,
            log_lines,
            tools_file: tools_file.to_string(),
            reasoning_format: reasoning_format.to_string(),
            kv_cache,
            kv_cache_dir: kv_cache_dir.to_string(),
            kv_cache_max_gb,
            kv_cache_min_tokens,
            kv_cache_save_after_ms,
            model_dirs,
            kv_spill,
            kv_spill_max_gb,
            kv_idle_release_seconds,
        })
    }

    /// The defaults of `WebProperties` / `application.properties`.
    pub fn defaults() -> WebProperties {
        WebProperties {
            settings_file: "jllm-web.properties".into(),
            api_key: String::new(),
            autoload: Vec::new(),
            log_lines: 2000,
            tools_file: "jllm-web-tools.json".into(),
            reasoning_format: "deepseek".into(),
            kv_cache: true,
            kv_cache_dir: "kv-cache".into(),
            kv_cache_max_gb: 10.0,
            kv_cache_min_tokens: 512,
            kv_cache_save_after_ms: 2000,
            model_dirs: vec!["../models".into()],
            kv_spill: true,
            kv_spill_max_gb: 10.0,
            kv_idle_release_seconds: 120,
        }
    }

    pub fn api_key_required(&self) -> bool {
        !self.api_key.trim().is_empty()
    }
}

impl Default for WebProperties {
    fn default() -> Self {
        WebProperties::defaults()
    }
}

fn parse_bool(key: &str, value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Ok(true),
        "false" | "no" | "off" | "0" => Ok(false),
        _ => Err(Error::invalid(format!("{key} must be true or false, got '{value}'"))),
    }
}

/// The canonical `jllm.web.*` key for a Spring-style option, relaxed environment name or camel-case key.
///
/// Spring Boot relaxed binding maps `jllm.web.api-key` to `JLLM_WEB_APIKEY`; accept also `JLLM_WEB_API_KEY`,
/// camel-case (`jllm.web.apiKey`) and underscores for compatibility. Returns `None` for any other key.
pub fn canonical_key(key: &str) -> Option<&'static str> {
    let prefix = key.get(..9)?;
    if !(prefix.eq_ignore_ascii_case("jllm.web.") || prefix.eq_ignore_ascii_case("jllm_web_")) {
        return None;
    }
    let suffix = &key[9..];
    let norm: String = suffix
        .chars()
        .filter(|c| *c != '-' && *c != '_' && *c != '.')
        .flat_map(char::to_lowercase)
        .collect();
    match norm.as_str() {
        "settingsfile" => Some("jllm.web.settings-file"),
        "apikey" => Some("jllm.web.api-key"),
        "autoload" => Some("jllm.web.autoload"),
        "loglines" => Some("jllm.web.log-lines"),
        "toolsfile" => Some("jllm.web.tools-file"),
        "reasoningformat" => Some("jllm.web.reasoning-format"),
        "kvcache" => Some("jllm.web.kv-cache"),
        "kvcachedir" => Some("jllm.web.kv-cache-dir"),
        "kvcachemaxgb" => Some("jllm.web.kv-cache-max-gb"),
        "kvcachemintokens" => Some("jllm.web.kv-cache-min-tokens"),
        "kvcachesaveafterms" => Some("jllm.web.kv-cache-save-after-ms"),
        "modeldirs" => Some("jllm.web.model-dirs"),
        "kvspill" => Some("jllm.web.kv-spill"),
        "kvspillmaxgb" => Some("jllm.web.kv-spill-max-gb"),
        "kvidlereleaseseconds" => Some("jllm.web.kv-idle-release-seconds"),
        _ => None,
    }
}

fn comma_list(v: &str) -> Vec<String> {
    v.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

impl WebProperties {
    /// Applies one canonical `jllm.web.*` key (see [`canonical_key`]). Returns `Ok(false)` for a non-web key.
    pub fn set_property(&mut self, key: &str, value: &str) -> Result<bool> {
        let Some(canon) = canonical_key(key) else { return Ok(false) };
        let v = value.trim();
        match canon {
            "jllm.web.settings-file" => self.settings_file = v.to_string(),
            "jllm.web.api-key" => self.api_key = v.to_string(),
            "jllm.web.autoload" => self.autoload = comma_list(value),
            "jllm.web.log-lines" => {
                self.log_lines = jllm_base::javafmt::parse_int(v)
                    .ok_or_else(|| Error::invalid(format!("{canon} must be an integer, got '{value}'")))?;
            }
            "jllm.web.tools-file" => self.tools_file = v.to_string(),
            "jllm.web.reasoning-format" => self.reasoning_format = v.to_string(),
            "jllm.web.kv-cache" => self.kv_cache = parse_bool(canon, value)?,
            "jllm.web.kv-cache-dir" => self.kv_cache_dir = v.to_string(),
            "jllm.web.kv-cache-max-gb" => {
                self.kv_cache_max_gb = jllm_base::javafmt::parse_double(v)
                    .ok_or_else(|| Error::invalid(format!("{canon} must be a number, got '{value}'")))?;
            }
            "jllm.web.kv-cache-min-tokens" => {
                self.kv_cache_min_tokens = jllm_base::javafmt::parse_int(v)
                    .ok_or_else(|| Error::invalid(format!("{canon} must be an integer, got '{value}'")))?;
            }
            "jllm.web.kv-cache-save-after-ms" => {
                self.kv_cache_save_after_ms = jllm_base::javafmt::parse_long(v)
                    .ok_or_else(|| Error::invalid(format!("{canon} must be an integer, got '{value}'")))?;
            }
            "jllm.web.model-dirs" => self.model_dirs = comma_list(value),
            "jllm.web.kv-spill" => self.kv_spill = parse_bool(canon, value)?,
            "jllm.web.kv-spill-max-gb" => {
                self.kv_spill_max_gb = jllm_base::javafmt::parse_double(v)
                    .ok_or_else(|| Error::invalid(format!("{canon} must be a number, got '{value}'")))?;
            }
            "jllm.web.kv-idle-release-seconds" => {
                self.kv_idle_release_seconds = jllm_base::javafmt::parse_long(v)
                    .ok_or_else(|| Error::invalid(format!("{canon} must be an integer, got '{value}'")))?;
            }
            _ => unreachable!("canonical_key returns a key from the table above"),
        }
        Ok(true)
    }

    /// Validates and returns a copy, with the record constructor's checks and messages.
    pub fn validate(&self) -> Result<WebProperties> {
        WebProperties::new(
            &self.settings_file,
            &self.api_key,
            self.autoload.clone(),
            self.log_lines,
            &self.tools_file,
            &self.reasoning_format,
            self.kv_cache,
            &self.kv_cache_dir,
            self.kv_cache_max_gb,
            self.kv_cache_min_tokens,
            self.kv_cache_save_after_ms,
            self.model_dirs.clone(),
            self.kv_spill,
            self.kv_spill_max_gb,
            self.kv_idle_release_seconds,
        )
    }
}

/// Parses `--jllm.web.*` (and `jllm.web.*`) flags: `--key=value`, `--key value`, or a bare `key=value` as Spring Boot
/// accepts. Other flags are ignored (server.port etc. are the launcher's business). This is kept for callers that
/// only need the web properties; the console launcher layers files and the environment on top first.
pub fn from_args<I, S>(args: I) -> Result<WebProperties>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut p = WebProperties::defaults();
    let args: Vec<String> = args.into_iter().map(|s| s.as_ref().to_string()).collect();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let stripped = a.strip_prefix("--").unwrap_or(a);
        let (key, mut value) = if let Some((k, v)) = stripped.split_once('=') {
            (k.to_string(), Some(v.to_string()))
        } else if a.starts_with("--") && i + 1 < args.len() && !args[i + 1].starts_with("--") {
            (stripped.to_string(), Some(args[i + 1].clone()))
        } else {
            (stripped.to_string(), None)
        };
        if canonical_key(&key).is_none() {
            i += 1;
            continue;
        }
        if value.is_none() && args.get(i + 1).is_some_and(|n| !n.starts_with("--")) {
            value = Some(args[i + 1].clone());
            i += 1;
        }
        let v = value.unwrap_or_default();
        p.set_property(&key, &v)?;
        i += 1;
    }
    p.validate()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_api_key() {
        let p = WebProperties::defaults();
        assert_eq!(p.settings_file, "jllm-web.properties");
        assert!(!p.api_key_required());
        assert_eq!(p.log_lines, 2000);
        assert!(p.kv_cache);
        assert_eq!(p.kv_cache_max_gb, 10.0);
        assert_eq!(p.kv_cache_min_tokens, 512);
        assert_eq!(p.kv_cache_save_after_ms, 2000);
        assert_eq!(p.model_dirs, vec!["../models".to_string()]);
        assert_eq!(p.kv_idle_release_seconds, 120);
        let p2 = WebProperties { api_key: "  ".into(), ..p.clone() };
        assert!(!p2.api_key_required());
        let p3 = WebProperties { api_key: "secret".into(), ..p };
        assert!(p3.api_key_required());
    }

    #[test]
    fn validation_messages_match_java() {
        let base = WebProperties::defaults();
        let bad = |f: fn(&mut WebProperties)| {
            let mut p = base.clone();
            f(&mut p);
            WebProperties::new(
                &p.settings_file, &p.api_key, p.autoload.clone(), p.log_lines, &p.tools_file,
                &p.reasoning_format, p.kv_cache, &p.kv_cache_dir, p.kv_cache_max_gb,
                p.kv_cache_min_tokens, p.kv_cache_save_after_ms, p.model_dirs.clone(), p.kv_spill,
                p.kv_spill_max_gb, p.kv_idle_release_seconds,
            ).err().unwrap().to_string()
        };
        assert_eq!(bad(|p| p.kv_cache_max_gb = -1.0), "jllm.web.kv-cache-max-gb must be 0 or more, got -1.0");
        assert_eq!(bad(|p| p.kv_cache_min_tokens = 0), "jllm.web.kv-cache-min-tokens must be at least 1, got 0");
        assert_eq!(bad(|p| p.kv_spill_max_gb = -0.5), "jllm.web.kv-spill-max-gb must be 0 or more, got -0.5");
        assert_eq!(bad(|p| p.kv_cache_save_after_ms = -1), "jllm.web.kv-cache-save-after-ms must be 0 or more, got -1");
        assert!(bad(|p| p.kv_cache_max_gb = f64::NAN).contains("must be 0 or more, got NaN"));
        assert!(WebProperties::new(
            "x", "", vec![], 100, "y", "deepseek", true, "d", 0.0, 1, 0, vec![], false, 0.0, 0
        ).is_ok());
    }

    #[test]
    fn from_args_parses_web_keys() {
        let p = from_args([
            "--server.port=9000",
            "--jllm.web.api-key= secret ",
            "--jllm.web.log-lines=500",
            "--jllm.web.kv-cache=false",
            "--jllm.web.kv-cache-max-gb=2.5",
            "--jllm.web.model-dirs=a, b",
            "--jllm.web.autoload= Qwen/Qwen3-0.6B , ",
        ])
        .unwrap();
        assert_eq!(p.api_key, "secret");
        assert_eq!(p.log_lines, 500);
        assert!(!p.kv_cache);
        assert_eq!(p.kv_cache_max_gb, 2.5);
        assert_eq!(p.model_dirs, vec!["a".to_string(), "b".to_string()]);
        assert_eq!(p.autoload, vec!["Qwen/Qwen3-0.6B".to_string()]);
        assert_eq!(from_args(["--jllm.web.kv-cache=false", "--jllm.web.kv-cache-min-tokens=0"]).unwrap_err().to_string(),
            "jllm.web.kv-cache-min-tokens must be at least 1, got 0");
    }
}
