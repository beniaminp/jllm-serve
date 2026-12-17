//! Port of `web/settings/SettingsService.java`: the engine settings (`jllm.properties`) as the web console sees
//! them — bundled defaults, the external file the command line would read, and the UI's overrides stored in
//! `jllm.web.settings-file`.
#![forbid(unsafe_code)]

use super::error::ConsoleError;
use super::web_properties::WebProperties;
use indexmap::IndexMap;
use jllm_base::settings::BUNDLED;
use jllm_base::{Settings, javafmt};
use jllm_engine::settings::SettingsExt;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// When a changed value takes effect (JSON: `"LIVE"`, `"LOAD"`, `"CLI"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    /// The next request (sampling defaults, chat, request limits, the Hub client of the next download).
    Live,
    /// The next model load (weights, backend, context, speculation).
    Load,
    /// Only the command line tools use it (the CLI's own HTTP server, bench).
    Cli,
}

impl Scope {
    pub fn name(self) -> &'static str {
        match self {
            Scope::Live => "LIVE",
            Scope::Load => "LOAD",
            Scope::Cli => "CLI",
        }
    }
}

/// One setting for the UI (`SettingsService.View`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct View {
    pub key: String,
    pub value: String,
    pub default_value: String,
    /// `default`, the external file's path or `web`.
    pub source: String,
    pub group: String,
    pub scope: Scope,
    pub help: String,
}

struct Inner {
    overrides: BTreeMap<String, String>,
    current: Settings,
}

#[derive(Clone, Debug)]
struct Bundled {
    defaults: BTreeMap<String, String>,
    help: BTreeMap<String, String>,
}

pub struct SettingsService {
    file: PathBuf,
    inner: Mutex<Inner>,
    bundled: Bundled,
}

fn read_bundled() -> Bundled {
    let mut defaults = BTreeMap::new();
    let mut help = BTreeMap::new();
    let mut comment = String::new();
    for line in BUNDLED.lines() {
        let t = javafmt::trim(line);
        if let Some(rest) = t.strip_prefix('#') {
            let mut hashes = 1;
            for c in rest.chars() {
                if c == '#' {
                    hashes += 1;
                } else {
                    break;
                }
            }
            let after = &rest[hashes - 1..];
            let mut chars = after.chars();
            let c: String = match chars.next() {
                Some(ch) if ch.is_ascii_whitespace() => chars.as_str().to_string(),
                Some(_) => after.to_string(),
                None => String::new(),
            };
            if c.starts_with("---") {
                comment.clear();
            } else {
                if !comment.is_empty() {
                    comment.push(' ');
                }
                comment.push_str(&c);
            }
        } else if t.is_empty() {
            comment.clear();
        } else {
            if let Some(eq) = t.find('=')
                && eq > 0
            {
                let k = javafmt::trim(&t[..eq]).to_string();
                let v = javafmt::trim(&t[eq + 1..]).to_string();
                defaults.insert(k.clone(), v);
                help.insert(k, comment.clone());
            }
            comment.clear();
        }
    }
    Bundled { defaults, help }
}

impl SettingsService {
    /// `new SettingsService(WebProperties)`: reads the bundled defaults and the overrides file; validates.
    pub fn new(props: &WebProperties) -> Result<SettingsService, ConsoleError> {
        let file = std::path::absolute(Path::new(&props.settings_file))
            .map_err(|e| ConsoleError::internal(format!("cannot read {}: {e}", props.settings_file)))?;
        let bundled = read_bundled();
        let mut overrides = BTreeMap::new();
        if file.is_file() {
            let text = fs::read_to_string(&file)
                .map_err(|e| ConsoleError::internal(format!("cannot read {}: {e}", file.display())))?;
            let parsed = jllm_base::properties::parse(&text)
                .map_err(|e| ConsoleError::internal(format!("cannot read {}: {e}", file.display())))?;
            for (k, v) in parsed {
                overrides.insert(k, v);
            }
        }
        let svc = SettingsService {
            file,
            inner: Mutex::new(Inner { overrides, current: Settings::defaults() }),
            bundled,
        };
        let current = svc.build(&svc.overrides_snapshot(), &BTreeMap::new()).map_err(|e| {
            ConsoleError::internal(format!("{}: {}", svc.file.display(), e.message()))
        })?;
        svc.inner.lock().unwrap_or_else(|e| e.into_inner()).current = current;
        Ok(svc)
    }

    fn overrides_snapshot(&self) -> BTreeMap<String, String> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).overrides.clone()
    }

    /// The effective settings (validated).
    pub fn current(&self) -> Settings {
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).current.clone()
    }

    pub fn file(&self) -> &Path {
        &self.file
    }

    /// The current settings with `extra` (per-model load options) on top; validated.
    pub fn with(&self, extra: &BTreeMap<String, String>) -> Result<Settings, ConsoleError> {
        let base = self.overrides_snapshot();
        self.build(&base, extra)
    }

    pub fn views(&self) -> Vec<View> {
        let s = self.current();
        let mut out = Vec::new();
        for k in s.keys() {
            let src = s.source(k).map(str::to_string).unwrap_or_default();
            let source = if src == "command line" { "web".to_string() } else { src };
            let value = s.get(k).unwrap_or_default().to_string();
            out.push(View {
                key: k.to_string(),
                value,
                default_value: self.bundled.defaults.get(k).cloned().unwrap_or_default(),
                source,
                group: group(k).to_string(),
                scope: scope(k),
                help: self.bundled.help.get(k).cloned().unwrap_or_default(),
            });
        }
        out
    }

    /// Applies `changes` (key to new value) and removes the overrides of `reset`, validating the result as a whole
    /// before anything is stored.
    pub fn update(
        &self,
        changes: Option<&IndexMap<String, String>>,
        reset: Option<&[String]>,
    ) -> Result<(), ConsoleError> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        let mut next = inner.overrides.clone();
        if let Some(reset) = reset {
            for k in reset {
                next.remove(k);
            }
        }
        if let Some(changes) = changes {
            for (k, v) in changes {
                if !self.bundled.defaults.contains_key(k) {
                    return Err(ConsoleError::bad_request(format!("unknown setting {k}")));
                }
                next.insert(k.clone(), javafmt::trim(v).to_string());
            }
        }
        // an override equal to the default that no external file contradicts is just noise
        let plain = self.build(&BTreeMap::new(), &BTreeMap::new())?;
        next.retain(|k, v| plain.get(k).ok() != Some(v.as_str()));
        let s = self.build(&next, &BTreeMap::new())?;
        self.store(&next)?;
        inner.overrides = next;
        inner.current = s;
        Ok(())
    }

    fn build(&self, base: &BTreeMap<String, String>, extra: &BTreeMap<String, String>) -> Result<Settings, ConsoleError> {
        let mut all = base.clone();
        all.extend(extra.clone());
        let mut args = vec!["web".to_string()];
        for (k, v) in &all {
            args.push(format!("--{k}={v}"));
        }
        let s = Settings::load(&args).map_err(ConsoleError::from)?;
        s.validate_all().map_err(ConsoleError::from)?;
        Ok(s)
    }

    fn store(&self, values: &BTreeMap<String, String>) -> Result<(), ConsoleError> {
        let write = || -> std::io::Result<()> {
            if let Some(parent) = self.file.parent() {
                fs::create_dir_all(parent)?;
            }
            let mut content = String::from(
                "#jllm-web: engine settings changed in the web console (overrides jllm.properties)\n",
            );
            for (k, v) in values {
                content.push_str(&escape_property(k, true));
                content.push('=');
                content.push_str(&escape_property(v, false));
                content.push('\n');
            }
            fs::write(&self.file, content)
        };
        write().map_err(|e| ConsoleError::internal(format!("cannot write {}: {e}", self.file.display())))
    }

    /// `SettingsService.group`.
    pub fn group_of(key: &str) -> &str {
        group(key)
    }

    /// `SettingsService.scope`.
    pub fn scope_of(key: &str) -> Scope {
        scope(key)
    }
}

fn group(key: &str) -> &str {
    match key.find('.') {
        Some(dot) => &key[..dot],
        None => key,
    }
}

fn scope(key: &str) -> Scope {
    if key.starts_with("image.") {
        return if key == "image.backend" || key == "image.precision" || key == "image.turbo" || key.starts_with("image.vae-tile") {
            Scope::Load
        } else {
            Scope::Cli
        };
    }
    if key.starts_with("video.") {
        return if key == "video.backend" || key == "video.precision" || key == "video.decode-chunk" || key == "video.base-model" {
            Scope::Load
        } else if key == "video.ffmpeg" || key == "video.format" || key == "video.enabled" {
            Scope::Live
        } else {
            Scope::Cli
        };
    }
    if key == "audio.stt-model" || key == "audio.tts-model" {
        return Scope::Cli;
    }
    if key.starts_with("audio.stt.")
        || key == "audio.ffmpeg"
        || key == "audio.max-seconds"
        || key == "audio.max-upload-mb"
        || key == "audio.tts.max-chars"
    {
        return Scope::Live;
    }
    if key.starts_with("sampling.")
        || key.starts_with("chat.")
        || key.starts_with("hub.")
        || key == "server.request-timeout-ms"
        || key == "engine.max-prompt-bytes"
        || key == "vision.max-image-bytes"
        || key == "vision.max-image-pixels"
        || key == "engine.constrained-tools"
    {
        return Scope::Live;
    }
    if key.starts_with("bench.") || (key.starts_with("server.") && key != "server.queue-timeout-ms") {
        return Scope::Cli;
    }
    Scope::Load
}

/// `java.util.Properties.store` escaping for one key or value (ASCII output; non-ASCII as `\uXXXX`).
fn escape_property(s: &str, key: bool) -> String {
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        match c {
            ' ' if i == 0 => out.push_str("\\ "),
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\u{c}' => out.push_str("\\f"),
            '=' | ':' | '#' | '!' if key => {
                out.push('\\');
                out.push(c);
            }
            c if !(' '..='~').contains(&c) => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn props_at(dir: &Path) -> WebProperties {
        WebProperties { settings_file: dir.join("jllm-web.properties").display().to_string(), ..WebProperties::defaults() }
    }

    #[test]
    fn group_and_scope_match_java() {
        assert_eq!(group("backend.ctx"), "backend");
        assert_eq!(group("backend"), "backend");
        assert_eq!(scope("image.backend"), Scope::Load);
        assert_eq!(scope("image.vae-tile"), Scope::Load);
        assert_eq!(scope("image.vae-tile-overlap"), Scope::Load);
        assert_eq!(scope("image.steps"), Scope::Cli);
        assert_eq!(scope("video.backend"), Scope::Load);
        assert_eq!(scope("video.base-model"), Scope::Load);
        assert_eq!(scope("video.ffmpeg"), Scope::Live);
        assert_eq!(scope("video.format"), Scope::Live);
        assert_eq!(scope("video.frames"), Scope::Cli);
        assert_eq!(scope("audio.stt-model"), Scope::Cli);
        assert_eq!(scope("audio.stt.fallback"), Scope::Live);
        assert_eq!(scope("audio.ffmpeg"), Scope::Live);
        assert_eq!(scope("audio.tts.max-chars"), Scope::Live);
        assert_eq!(scope("audio.tts.voice"), Scope::Load);
        assert_eq!(scope("sampling.temperature"), Scope::Live);
        assert_eq!(scope("chat.thinking"), Scope::Live);
        assert_eq!(scope("hub.token"), Scope::Live);
        assert_eq!(scope("server.request-timeout-ms"), Scope::Live);
        assert_eq!(scope("server.queue-timeout-ms"), Scope::Load);
        assert_eq!(scope("server.port"), Scope::Cli);
        assert_eq!(scope("engine.max-prompt-bytes"), Scope::Live);
        assert_eq!(scope("engine.constrained-tools"), Scope::Live);
        assert_eq!(scope("engine.speculative"), Scope::Load);
        assert_eq!(scope("bench.max-tokens"), Scope::Cli);
        assert_eq!(scope("vision.max-image-bytes"), Scope::Live);
        assert_eq!(scope("vision.max-image-pixels"), Scope::Live);
        assert_eq!(scope("backend.ctx"), Scope::Load);
    }

    #[test]
    fn views_have_bundled_defaults_and_help() {
        let dir = tempfile::tempdir().unwrap();
        let svc = SettingsService::new(&props_at(dir.path())).unwrap();
        let views = svc.views();
        let keys: Vec<&str> = views.iter().map(|v| v.key.as_str()).collect();
        assert!(keys.windows(2).all(|w| w[0] < w[1]), "sorted keys");
        let ctx = views.iter().find(|v| v.key == "backend.ctx").unwrap();
        assert_eq!(ctx.value, "auto");
        assert_eq!(ctx.default_value, "auto");
        assert_eq!(ctx.source, "default");
        assert_eq!(ctx.group, "backend");
        assert_eq!(ctx.scope, Scope::Load);
        assert!(!ctx.help.is_empty());
        assert!(ctx.help.contains("context length"), "{}", ctx.help);
        let temp = views.iter().find(|v| v.key == "sampling.temperature").unwrap();
        assert_eq!(temp.scope, Scope::Live);
        assert_eq!(temp.default_value, "0.6");
        assert_eq!(temp.source, "default");
    }

    #[test]
    fn update_round_trip_validation_and_store() {
        let dir = tempfile::tempdir().unwrap();
        let props = props_at(dir.path());
        let svc = SettingsService::new(&props).unwrap();
        let mut changes = IndexMap::new();
        changes.insert("sampling.temperature".to_string(), " 0.3 ".to_string());
        svc.update(Some(&changes), None).unwrap();
        let stored = fs::read_to_string(svc.file()).unwrap();
        assert!(stored.contains("sampling.temperature=0.3"), "{stored}");
        let views = svc.views();
        let temp = views.iter().find(|v| v.key == "sampling.temperature").unwrap();
        assert_eq!(temp.value, "0.3");
        assert_eq!(temp.source, "web");

        let mut bad = IndexMap::new();
        bad.insert("backend.ctx".to_string(), "0".to_string());
        bad.insert("sampling.top-k".to_string(), "5".to_string());
        let e = svc.update(Some(&bad), None).unwrap_err();
        assert_eq!(e.status(), 400);
        assert!(e.message().contains("backend.ctx"), "{}", e.message());
        let stored2 = fs::read_to_string(svc.file()).unwrap();
        assert_eq!(stored2, stored);

        let mut unknown = IndexMap::new();
        unknown.insert("no.such.key".to_string(), "1".to_string());
        let e = svc.update(Some(&unknown), None).unwrap_err();
        assert_eq!(e.message(), "unknown setting no.such.key");

        svc.update(None, Some(&["sampling.temperature".to_string()])).unwrap();
        let stored3 = fs::read_to_string(svc.file()).unwrap();
        assert!(!stored3.contains("sampling.temperature"), "{stored3}");
        assert_eq!(svc.views().iter().find(|v| v.key == "sampling.temperature").unwrap().value, "0.6");

        let mut c2 = IndexMap::new();
        c2.insert("backend.threads".to_string(), "3".to_string());
        svc.update(Some(&c2), None).unwrap();
        let svc2 = SettingsService::new(&props).unwrap();
        assert_eq!(svc2.current().get("backend.threads").unwrap(), "3");
        assert_eq!(svc2.views().iter().find(|v| v.key == "backend.threads").unwrap().source, "web");
    }

    #[test]
    fn with_extra_override_does_not_change_overrides() {
        let dir = tempfile::tempdir().unwrap();
        let svc = SettingsService::new(&props_at(dir.path())).unwrap();
        let mut extra = BTreeMap::new();
        extra.insert("backend.ctx".to_string(), "2048".to_string());
        assert_eq!(svc.with(&extra).unwrap().get("backend.ctx").unwrap(), "2048");
        assert_eq!(svc.current().get("backend.ctx").unwrap(), "auto");
    }
}
