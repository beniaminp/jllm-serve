//! Launch configuration for the standalone `jllm-console` binary: the Spring Boot properties of
//! `jllm-web/src/main/resources/application.properties`, `WebProperties` (`jllm.web.*`), Spring Boot-style command line
//! options and relaxed environment variables.
//!
//! Layers, later wins:
//! 1. `application.properties` defaults (`server.port=8090`, `server.address=127.0.0.1`, web properties defaults);
//! 2. optional `./application.properties` and `./config/application.properties` (only server / `jllm.web.*` keys);
//! 3. environment variables with Spring relaxed binding (`SERVER_PORT`, `SERVER_ADDRESS`, `JLLM_WEB_*`);
//! 4. `--server.port`, `--server.address` and `--jllm.web.*` command-line options (`--key=value` or `--key value`).
//!
//! Engine settings (`jllm.properties`, `$JLLM_CONFIG`, `jllm.web.settings-file`) are read by `SettingsService` as in
//! Java; this module only owns the console server's Spring configuration.
#![forbid(unsafe_code)]

use super::web_properties::{self, WebProperties};
use super::{ConsoleError, ConsoleServer};
use crate::Options;
use std::path::Path;
use std::sync::Arc;

/// The bundled `application.properties` values.
pub const DEFAULT_PORT: u16 = 8090;
pub const DEFAULT_ADDRESS: &str = "127.0.0.1";

pub const USAGE: &str = "\
usage: jllm-console [options]
  --server.port <port>             HTTP port (default 8090; 0 picks a free port)
  --server.address <host>          bind address (default 127.0.0.1; 0.0.0.0 for all interfaces)
  --jllm.web.<key>=<value>         console property (for example --jllm.web.api-key=secret)
  --jllm.web.autoload <links>      comma-separated models loaded at startup
  --jllm.web.settings-file <file>  engine settings overrides (default jllm-web.properties)
  -h, --help                       show this help and exit
Every jllm.web.* key is accepted; JLLM_WEB_* environment variables use Spring relaxed binding, and
application.properties in the working directory (or config/) supplies overrides to the defaults.";

/// The parsed console server configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct ConsoleConfig {
    pub host: String,
    pub port: u16,
    pub props: WebProperties,
}

/// The `jllm.web.*` keys in a stable order (used to read relaxed environment names deterministically).
const WEB_KEYS: [&str; 15] = [
    "jllm.web.settings-file",
    "jllm.web.api-key",
    "jllm.web.autoload",
    "jllm.web.log-lines",
    "jllm.web.tools-file",
    "jllm.web.reasoning-format",
    "jllm.web.kv-cache",
    "jllm.web.kv-cache-dir",
    "jllm.web.kv-cache-max-gb",
    "jllm.web.kv-cache-min-tokens",
    "jllm.web.kv-cache-save-after-ms",
    "jllm.web.model-dirs",
    "jllm.web.kv-spill",
    "jllm.web.kv-spill-max-gb",
    "jllm.web.kv-idle-release-seconds",
];

impl ConsoleConfig {
    /// The `application.properties` defaults.
    pub fn defaults() -> ConsoleConfig {
        ConsoleConfig {
            host: DEFAULT_ADDRESS.to_string(),
            port: DEFAULT_PORT,
            props: WebProperties::defaults(),
        }
    }

    fn apply_property(&mut self, key: &str, value: &str, from_file: bool) -> jllm_base::Result<()> {
        let key = key.trim();
        if key.eq_ignore_ascii_case("server.port") {
            let v = value.trim();
            let port = jllm_base::javafmt::parse_int(v)
                .ok_or_else(|| jllm_base::Error::invalid(format!("server.port must be an integer, got '{value}'")))?;
            if !(0..=65535).contains(&port) {
                return Err(jllm_base::Error::invalid(format!(
                    "server.port must be 0..65535, got '{value}'"
                )));
            }
            self.port = port as u16;
            return Ok(());
        }
        if key.eq_ignore_ascii_case("server.address") {
            let v = value.trim();
            self.host = if v.is_empty() { "0.0.0.0".to_string() } else { v.to_string() };
            return Ok(());
        }
        if let Some(canon) = web_properties::canonical_key(key) {
            self.props.set_property(canon, value)?;
            return Ok(());
        }
        if from_file {
            // application.properties carries Spring's own keys (compression, multipart, logging, ...). They are
            // implemented by the server/static asset code or irrelevant to the Rust console, not binding errors.
            return Ok(());
        }
        if key.to_ascii_lowercase().starts_with("jllm.web.") || key.to_ascii_lowercase().starts_with("jllm.web") {
            return Err(jllm_base::Error::invalid(format!("unknown setting {key}")));
        }
        Err(jllm_base::Error::invalid(format!("unknown option --{key}")))
    }

    fn apply_file(&mut self, path: &Path) -> jllm_base::Result<()> {
        if !path.is_file() {
            return Ok(());
        }
        let text = std::fs::read_to_string(path).map_err(jllm_base::Error::Io)?;
        for (k, v) in jllm_base::properties::parse(&text)? {
            self.apply_property(&k, &v, true)?;
        }
        Ok(())
    }

    fn apply_env(&mut self, env: &dyn Fn(&str) -> Option<String>) -> jllm_base::Result<()> {
        if let Some(v) = env("SERVER_PORT")
            && !v.trim().is_empty()
        {
            self.apply_property("server.port", &v, false)?;
        }
        if let Some(v) = env("SERVER_ADDRESS") {
            self.apply_property("server.address", &v, false)?;
        }
        for canon in WEB_KEYS {
            let suffix = canon.strip_prefix("jllm.web.").expect("web key prefix");
            let compact = format!("JLLM_WEB_{}", suffix.replace('-', "").to_uppercase());
            let snake = format!("JLLM_WEB_{}", suffix.replace('-', "_").to_uppercase());
            let mut found = None;
            for name in [compact, snake] {
                if let Some(v) = env(&name) {
                    found = Some(v);
                    break;
                }
            }
            if found.is_none() {
                match canon {
                    "jllm.web.api-key" => {
                        if let Some(v) = env("JLLM_API_KEY") {
                            found = Some(if v.trim().eq_ignore_ascii_case("none") { String::new() } else { v });
                        }
                    }
                    "jllm.web.autoload" => found = env("JLLM_AUTOLOAD"),
                    _ => {}
                }
            }
            if let Some(v) = found {
                self.props.set_property(canon, &v)?;
            }
        }
        Ok(())
    }

    fn apply_args(&mut self, args: &[String]) -> jllm_base::Result<()> {
        let mut i = 0;
        while i < args.len() {
            let a = &args[i];
            if !a.starts_with("--") {
                return Err(jllm_base::Error::invalid(format!(
                    "unexpected argument '{a}' (options are --key=value or --key value)"
                )));
            }
            let body = &a[2..];
            let (key, value, used_next) = match body.split_once('=') {
                Some((k, v)) => (k.to_string(), v.to_string(), false),
                None => {
                    let Some(next) = args.get(i + 1) else {
                        return Err(jllm_base::Error::invalid(format!("option --{body} needs a value")));
                    };
                    if next.starts_with("--") {
                        return Err(jllm_base::Error::invalid(format!("option --{body} needs a value")));
                    }
                    (body.to_string(), next.clone(), true)
                }
            };
            self.apply_property(&key, &value, false)?;
            i += if used_next { 2 } else { 1 };
        }
        Ok(())
    }

    /// Parses the layered configuration from explicit arguments, environment and working directory.
    pub fn from_parts(
        args: &[String],
        env: &dyn Fn(&str) -> Option<String>,
        cwd: &Path,
    ) -> jllm_base::Result<ConsoleConfig> {
        let mut c = ConsoleConfig::defaults();
        c.apply_file(&cwd.join("application.properties"))?;
        c.apply_file(&cwd.join("config").join("application.properties"))?;
        c.apply_env(env)?;
        c.apply_args(args)?;
        c.props = c.props.validate()?;
        Ok(c)
    }

    /// Parses using the process environment and current working directory.
    pub fn from_env(args: &[String]) -> jllm_base::Result<ConsoleConfig> {
        let cwd = std::env::current_dir().map_err(jllm_base::Error::Io)?;
        ConsoleConfig::from_parts(args, &|k| std::env::var(k).ok(), &cwd)
    }

    /// Builds and binds the console server (autoload starts its jobs as in `ConsoleServer::new`).
    pub fn start(&self) -> Result<Arc<ConsoleServer>, ConsoleError> {
        ConsoleServer::new(self.props.clone(), &self.host, self.port, Options::defaults()).map(Arc::new)
    }
}

/// The startup line printed once the console socket is bound.
pub fn listening_line(host: &str, port: u16) -> String {
    format!("Listening on http://{host}:{port}/  (web console at /, API at /v1, status at /api/status)")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: BTreeMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        move |k: &str| map.get(k).cloned()
    }

    #[test]
    fn defaults_match_application_properties() {
        let c = ConsoleConfig::defaults();
        assert_eq!(c.host, "127.0.0.1");
        assert_eq!(c.port, 8090);
        assert_eq!(c.props.settings_file, "jllm-web.properties");
        assert_eq!(c.props.log_lines, 2000);
        assert!(c.props.api_key.is_empty());
    }

    #[test]
    fn files_env_and_args_layer_in_spring_order() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("config")).unwrap();
        std::fs::write(dir.path().join("application.properties"), "spring.application.name=x\nserver.port=9001\njllm.web.log-lines=300\n").unwrap();
        std::fs::write(dir.path().join("config/application.properties"), "server.port=9002\njllm.web.api-key=file-key\n").unwrap();
        let env = env_of(&[
            ("JLLM_WEB_APIKEY", "env-key"),
            ("JLLM_WEB_AUTOLOAD", " Qwen/Qwen3-0.6B , /tmp/a.gguf "),
            ("JLLM_WEB_KV_CACHE_MAX_GB", "2.5"),
            ("SERVER_PORT", "9003"),
        ]);
        let c = ConsoleConfig::from_parts(
            &[
                "--server.port=9004".to_string(),
                "--server.address=0.0.0.0".to_string(),
                "--jllm.web.api-key".to_string(),
                "arg-key".to_string(),
                "--jllm.web.apiKey=arg-key".to_string(),
            ],
            &env,
            dir.path(),
        )
        .unwrap();
        assert_eq!(c.port, 9004);
        assert_eq!(c.host, "0.0.0.0");
        assert_eq!(c.props.api_key, "arg-key");
        assert_eq!(c.props.log_lines, 300);
        assert_eq!(c.props.kv_cache_max_gb, 2.5);
        assert_eq!(c.props.autoload, vec!["Qwen/Qwen3-0.6B", "/tmp/a.gguf"]);
        // environment alone
        let c2 = ConsoleConfig::from_parts(&[], &env, dir.path()).unwrap();
        assert_eq!(c2.port, 9003);
        assert_eq!(c2.props.api_key, "env-key");
    }

    #[test]
    fn java_env_names_and_errors() {
        let dir = tempfile::tempdir().unwrap();
        let env = env_of(&[
            ("JLLM_API_KEY", "none"),
            ("JLLM_AUTOLOAD", "org/repo"),
            ("JLLM_WEB_KV_SPILL", "false"),
        ]);
        let c = ConsoleConfig::from_parts(&[], &env, dir.path()).unwrap();
        assert!(!c.props.api_key_required());
        assert_eq!(c.props.autoload, vec!["org/repo"]);
        assert!(!c.props.kv_spill);
        assert_eq!(
            ConsoleConfig::from_parts(&["--server.port=abc".to_string()], &env, dir.path()).unwrap_err().to_string(),
            "server.port must be an integer, got 'abc'"
        );
        assert_eq!(
            ConsoleConfig::from_parts(&["--server.port=70000".to_string()], &env, dir.path()).unwrap_err().to_string(),
            "server.port must be 0..65535, got '70000'"
        );
        assert!(ConsoleConfig::from_parts(&["--bogus".to_string()], &env, dir.path()).is_err());
        assert!(ConsoleConfig::from_parts(&["--jllm.web.bogus=1".to_string()], &env, dir.path()).is_err());
        assert_eq!(
            ConsoleConfig::from_parts(&["--jllm.web.kv-cache-min-tokens=0".to_string()], &env, dir.path()).unwrap_err().to_string(),
            "jllm.web.kv-cache-min-tokens must be at least 1, got 0"
        );
    }
}
