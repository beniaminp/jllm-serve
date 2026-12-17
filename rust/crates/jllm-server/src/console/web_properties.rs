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

/// Parses `--jllm.web.*` (and `jllm.web.*`) flags: `--key=value`, `--key value`, or a bare `key=value` as Spring Boot
/// accepts. Other flags are ignored (server.port etc. are the launcher's business).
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
        if !key.starts_with("jllm.web.") {
            i += 1;
            continue;
        }
        if value.is_none() && args.get(i + 1).is_some_and(|n| !n.starts_with("--")) {
            value = Some(args[i + 1].clone());
            i += 1;
        }
        let v = value.unwrap_or_default();
        match key.as_str() {
            "jllm.web.settings-file" => p.settings_file = v.trim().to_string(),
            "jllm.web.api-key" => p.api_key = v.trim().to_string(),
            "jllm.web.autoload" => {
                p.autoload = v.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect()
            }
            "jllm.web.log-lines" => {
                p.log_lines = javafmt::parse_int(v.trim())
                    .ok_or_else(|| Error::invalid(format!("jllm.web.log-lines must be an integer, got '{v}'")))?;
            }
            "jllm.web.tools-file" => p.tools_file = v.trim().to_string(),
            "jllm.web.reasoning-format" => p.reasoning_format = v.trim().to_string(),
            "jllm.web.kv-cache" => p.kv_cache = parse_bool(&key, &v)?,
            "jllm.web.kv-cache-dir" => p.kv_cache_dir = v.trim().to_string(),
            "jllm.web.kv-cache-max-gb" => {
                p.kv_cache_max_gb = javafmt::parse_double(v.trim())
                    .ok_or_else(|| Error::invalid(format!("{key} must be a number, got '{v}'")))?;
            }
            "jllm.web.kv-cache-min-tokens" => {
                p.kv_cache_min_tokens = javafmt::parse_int(v.trim())
                    .ok_or_else(|| Error::invalid(format!("{key} must be an integer, got '{v}'")))?;
            }
            "jllm.web.kv-cache-save-after-ms" => {
                p.kv_cache_save_after_ms = javafmt::parse_long(v.trim())
                    .ok_or_else(|| Error::invalid(format!("{key} must be an integer, got '{v}'")))?;
            }
            "jllm.web.model-dirs" => {
                p.model_dirs = v.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect()
            }
            "jllm.web.kv-spill" => p.kv_spill = parse_bool(&key, &v)?,
            "jllm.web.kv-spill-max-gb" => {
                p.kv_spill_max_gb = javafmt::parse_double(v.trim())
                    .ok_or_else(|| Error::invalid(format!("{key} must be a number, got '{v}'")))?;
            }
            "jllm.web.kv-idle-release-seconds" => {
                p.kv_idle_release_seconds = javafmt::parse_long(v.trim())
                    .ok_or_else(|| Error::invalid(format!("{key} must be an integer, got '{v}'")))?;
            }
            _ => {}
        }
        i += 1;
    }
    WebProperties::new(
        &p.settings_file,
        &p.api_key,
        p.autoload,
        p.log_lines,
        &p.tools_file,
        &p.reasoning_format,
        p.kv_cache,
        &p.kv_cache_dir,
        p.kv_cache_max_gb,
        p.kv_cache_min_tokens,
        p.kv_cache_save_after_ms,
        p.model_dirs,
        p.kv_spill,
        p.kv_spill_max_gb,
        p.kv_idle_release_seconds,
    )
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
