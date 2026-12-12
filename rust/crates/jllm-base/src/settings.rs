//! Port of `config/Settings.java`: configuration, layered: bundled `jllm.properties` < external properties file
//! < command line.
//!
//! Command line flags are either short aliases (`--ctx 2048`, see [`ALIASES`]) or property keys used directly
//! (`--server.port 9000`). Boolean flags may omit the value (`--think`).
//!
//! # What lives here and what does not (docs/30 §30.9.2)
//!
//! The Java class also builds typed objects (`Speculator.Config`, `SamplingParams`, `QType`, `KvDtype`,
//! `KvBlockCodec.Format`, `KvTierConfig.Stream`, `MoeSplit`, `AudioSettings`). Those types live in crates above
//! this one, which would be an import cycle, so this crate keeps only the raw key/value settings, the aliases, the
//! sources and the generic checks. **Other crates must add their typed views as extension traits on
//! [`Settings`]**, calling [`Settings::get`] and the generic getters:
//!
//! | Java member | belongs in | Reads keys |
//! |---|---|---|
//! | `speculation()` -> `Speculator.Config` (and its range checks: draft-tokens 1..32, ngram-max 1..16, ngram-min 1..max, ngram-window >= 0, draft-model required for `draft`) | `jllm-engine` | `engine.speculative`, `engine.draft-tokens`, `engine.ngram-max`, `engine.ngram-min`, `engine.ngram-window`, `engine.draft-model` |
//! | `sampling()` -> `SamplingParams` (its range checks wrap into `sampling.*: <message>`) | `jllm-engine` | `sampling.temperature`, `top-k`, `top-p`, `min-p`, `repetition-penalty`, `presence-penalty`, `frequency-penalty`, `seed`, `max-tokens` |
//! | `QType.parse(model.quant)`, `QType.parseHead(model.head-quant)` (messages prefixed with the key) | `jllm-formats` (or model) | `model.quant`, `model.head-quant` |
//! | `KvDtype.parse(backend.kv-dtype)` | `jllm-kv` | `backend.kv-dtype` |
//! | `KvBlockCodec.Format.parse(backend.kv-disk-format)`, `KvTierConfig.Stream.parse(backend.kv-stream)` (messages `"<key> <message>"`) | `jllm-kv` | `backend.kv-disk-format`, `backend.kv-stream` |
//! | `MoeSplit.parseLayers(backend.metal.cpu-moe)` | `jllm-metal` | `backend.metal.cpu-moe` |
//! | `AudioSettings.of(settings)` and every `audio.*` check | `jllm-media` | `audio.*` |
//!
//! Each of those crates should also expose a `validate_<area>(&Settings) -> Result<()>` that the CLI calls right
//! after [`Settings::validate`], in the Java order where it matters (Java reports the first failing check; the
//! generic checks here run before all the typed ones, so a file with two mistakes can name the other one first).

use crate::error::{Error, Result};
use crate::javafmt;
use crate::properties;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

/// The bundled defaults (`/jllm.properties` in the Java jar). A byte-for-byte copy of
/// `src/main/resources/jllm.properties`; a test fails when they differ.
pub const BUNDLED: &str = include_str!("../resources/jllm.properties");

/// Short command line flag -> property key.
pub const ALIASES: [(&str, &str); 44] = [
    ("model", "model.repo"),
    ("revision", "model.revision"),
    ("dir", "model.dir"),
    ("quant", "model.quant"),
    ("head-quant", "model.head-quant"),
    ("low-disk", "model.low-disk"),
    ("gguf-file", "model.gguf-file"),
    ("gguf-quant", "model.gguf-quant"),
    ("mmproj", "model.mmproj"),
    ("backend", "backend"),
    ("ctx", "backend.ctx"),
    ("batch", "backend.batch"),
    ("threads", "backend.threads"),
    ("temp", "sampling.temperature"),
    ("temperature", "sampling.temperature"),
    ("top-k", "sampling.top-k"),
    ("top-p", "sampling.top-p"),
    ("min-p", "sampling.min-p"),
    ("rep-penalty", "sampling.repetition-penalty"),
    ("seed", "sampling.seed"),
    ("max-tokens", "sampling.max-tokens"),
    ("speculative", "engine.speculative"),
    ("draft-model", "engine.draft-model"),
    ("draft-tokens", "engine.draft-tokens"),
    ("think", "chat.thinking"),
    ("system", "chat.system"),
    ("image-model", "image.model"),
    ("steps", "image.steps"),
    ("guidance", "image.guidance"),
    ("width", "image.width"),
    ("height", "image.height"),
    ("scheduler", "image.scheduler"),
    ("negative", "image.negative"),
    ("out", "image.out"),
    ("init", "image.init"),
    ("mask", "image.mask"),
    ("strength", "image.strength"),
    ("video-model", "video.model"),
    ("base-model", "video.base-model"),
    ("frames", "video.frames"),
    ("fps", "video.fps"),
    ("video-format", "video.format"),
    ("host", "server.host"),
    ("port", "server.port"),
];

/// Flags that are not properties: per-invocation inputs. (The last seven serve `transcribe` and `speak`.)
const CLI_ONLY: [&str; 12] = [
    "prompt",
    "raw",
    "config",
    "image",
    "audio",
    "out",
    "voice",
    "language",
    "translate",
    "words",
    "format",
    "speed",
];

/// The property key a flag stands for (`ALIASES.getOrDefault(key, key)`).
pub fn resolve_alias(flag: &str) -> &str {
    ALIASES
        .iter()
        .find(|(a, _)| *a == flag)
        .map_or(flag, |(_, k)| k)
}

/// Layered raw settings with the source of every value.
#[derive(Debug, Clone)]
pub struct Settings {
    props: BTreeMap<String, String>,
    sources: BTreeMap<String, String>,
}

impl Settings {
    /// Loads defaults, the external file (if any) and the flags in `args` (a leading command word is ignored).
    /// The external file is `--config <path>`, else `$JLLM_CONFIG`, else `./jllm.properties` when it exists.
    pub fn load<S: AsRef<str>>(args: &[S]) -> Result<Settings> {
        let env = std::env::var("JLLM_CONFIG").ok();
        Settings::load_from(BUNDLED, args, env.as_deref(), Path::new("jllm.properties"))
    }

    /// [`load`](Self::load) with the environment made explicit: `bundled` is the defaults text, `env_config` the
    /// value of `$JLLM_CONFIG` and `local` the path probed when neither names a file.
    pub fn load_from<S: AsRef<str>>(
        bundled: &str,
        args: &[S],
        env_config: Option<&str>,
        local: &Path,
    ) -> Result<Settings> {
        let mut s = Settings {
            props: properties::parse(bundled)?,
            sources: BTreeMap::new(),
        };
        for k in s.props.keys() {
            s.sources.insert(k.clone(), "default".to_string());
        }

        // keys whose flag may stand alone (--think) and whose value is only consumed when it is a boolean literal
        let mut boolean_keys: Vec<&str> = vec!["raw"];
        for (k, v) in &s.props {
            if v == "true" || v == "false" {
                boolean_keys.push(k);
            }
        }
        let cli = parse_args(args, &boolean_keys)?;
        let external = find_external(
            cli.iter()
                .find(|(k, _)| k == "config")
                .map(|(_, v)| v.as_str()),
            env_config,
            local,
        );
        if let Some(external) = external {
            let bytes = std::fs::read(&external).map_err(|e| Error::Io(with_path(e, &external)))?;
            let text = String::from_utf8(bytes).map_err(|_| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("{}: Input length = 1", external.display()),
                ))
            })?;
            // Java iterates a hash set here, so which bad key is reported first is unspecified there; sorted here
            for (k, v) in properties::parse(&text)? {
                if CLI_ONLY.contains(&k.as_str()) {
                    return Err(Error::invalid(format!(
                        "{k} is a command line flag (--{k}), not a setting: remove it from {}",
                        external.display()
                    )));
                }
                s.put(&k, &v, &external.display().to_string())?;
            }
        }
        for (k, v) in &cli {
            if k != "config" {
                s.put(k, v, "command line")?;
            }
        }
        Ok(s)
    }

    /// Settings made of `text` only (no flags, no external file): for tests and for crates that need a
    /// [`Settings`] value without the command line.
    pub fn from_properties(text: &str) -> Result<Settings> {
        let props = properties::parse(text)?;
        let sources = props
            .keys()
            .map(|k| (k.clone(), "default".to_string()))
            .collect();
        Ok(Settings { props, sources })
    }

    /// The bundled defaults alone.
    pub fn defaults() -> Settings {
        Settings::from_properties(BUNDLED).expect("bundled jllm.properties parses")
    }

    /// A copy with some values replaced (a model loaded with its own context length, say); the keys must exist.
    pub fn with<K: AsRef<str>, V: AsRef<str>>(&self, overrides: &[(K, V)]) -> Result<Settings> {
        let mut s = self.clone();
        for (k, v) in overrides {
            s.put(k.as_ref(), v.as_ref(), "override")?;
        }
        Ok(s)
    }

    fn put(&mut self, key: &str, value: &str, source: &str) -> Result<()> {
        if !self.props.contains_key(key) && !CLI_ONLY.contains(&key) {
            return Err(Error::invalid(format!(
                "unknown option --{key} (see jllm.properties for valid keys)"
            )));
        }
        self.props
            .insert(key.to_string(), javafmt::trim(value).to_string());
        self.sources.insert(key.to_string(), source.to_string());
        Ok(())
    }

    // ------------------------------------------------------------------ generic typed access

    /// The raw value; an unknown key is an error.
    pub fn get(&self, key: &str) -> Result<&str> {
        self.props
            .get(key)
            .map(String::as_str)
            .ok_or_else(|| Error::invalid(format!("unknown setting {key}")))
    }

    /// Whether `key` is set (a bundled key, or a CLI-only flag that was given).
    pub fn has(&self, key: &str) -> bool {
        self.props.contains_key(key)
    }

    /// Value, or `None` when empty.
    pub fn opt(&self, key: &str) -> Result<Option<&str>> {
        let v = self.get(key)?;
        Ok(if v.is_empty() { None } else { Some(v) })
    }

    /// `getInt`: `Integer.parseInt` of the raw value.
    pub fn get_int(&self, key: &str) -> Result<i32> {
        let v = self.get(key)?;
        javafmt::parse_int(v)
            .ok_or_else(|| Error::invalid(format!("{key} must be an integer, got '{v}'")))
    }

    /// `getLong`.
    pub fn get_long(&self, key: &str) -> Result<i64> {
        let v = self.get(key)?;
        javafmt::parse_long(v)
            .ok_or_else(|| Error::invalid(format!("{key} must be an integer, got '{v}'")))
    }

    /// `getFloat`: `Float.parseFloat` syntax.
    pub fn get_float(&self, key: &str) -> Result<f32> {
        let v = self.get(key)?;
        javafmt::parse_float(v)
            .ok_or_else(|| Error::invalid(format!("{key} must be a number, got '{v}'")))
    }

    /// Like [`get_float`](Self::get_float) for a double (`Double.parseDouble` syntax).
    pub fn get_double(&self, key: &str) -> Result<f64> {
        let v = self.get(key)?;
        javafmt::parse_double(v)
            .ok_or_else(|| Error::invalid(format!("{key} must be a number, got '{v}'")))
    }

    /// `getBool`: true/false, yes/no, on/off and 1/0 (case-insensitive); anything else is an error, not false.
    pub fn get_bool(&self, key: &str) -> Result<bool> {
        let v = self.get(key)?;
        match v.to_lowercase().as_str() {
            "true" | "yes" | "on" | "1" => Ok(true),
            "false" | "no" | "off" | "0" => Ok(false),
            _ => Err(Error::invalid(format!(
                "{key} must be true or false, got '{v}'"
            ))),
        }
    }

    /// An enum chosen by name: the trimmed value, compared ASCII-case-insensitively with the names of `variants`.
    /// (New in the port; the Java parsers `Speculator.Mode.parse`, `KvDtype.parse`, ... each do this by hand.)
    pub fn get_enum<T: Copy>(&self, key: &str, variants: &[(&str, T)]) -> Result<T> {
        let v = self.get(key)?;
        let t = javafmt::trim(v);
        variants
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(t))
            .map(|(_, x)| *x)
            .ok_or_else(|| {
                let names: Vec<&str> = variants.iter().map(|(n, _)| *n).collect();
                Error::invalid(format!(
                    "{key} must be one of {}, got '{v}'",
                    names.join(", ")
                ))
            })
    }

    /// Every setting key, sorted (the bundled defaults plus any command line flag such as `prompt`).
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.props.keys().map(String::as_str)
    }

    /// Where the value of `key` came from: `default`, the external file's path, `command line` or `override`.
    pub fn source(&self, key: &str) -> Result<&str> {
        self.get(key)?; // unknown keys are an error, as everywhere else
        Ok(self.sources.get(key).map_or("", String::as_str))
    }

    /// Human readable dump of every setting and where it came from (what `jllm config` prints).
    pub fn describe(&self) -> String {
        let mut sb = String::new();
        for (k, src) in &self.sources {
            let v = self.props.get(k).map_or("", String::as_str);
            let _ = writeln!(sb, "  {k:<30} = {v:<40} ({src})");
        }
        sb
    }

    // ------------------------------------------------------------------ validation

    /// Parses every generic setting once, so that a typo fails here, before the (slow) weight load, instead of
    /// minutes later when the value is first used. The CLI prints the message and exits with status 2.
    ///
    /// This is the part of Java's `validate()` that needs no type from a higher crate; the typed checks are
    /// listed in the module documentation and must be run by the caller afterwards.
    pub fn validate(&self) -> Result<&Self> {
        for k in [
            "bench.max-tokens",
            "bench.rounds",
            "bench.prompt-repeat",
            "server.max-connections",
        ] {
            self.require(self.get_int(k)? >= 1, k, "must be at least 1")?;
        }
        if !javafmt::trim(self.get("backend.ctx")?).eq_ignore_ascii_case("auto") {
            self.require(
                self.get_int("backend.ctx")? >= 1,
                "backend.ctx",
                "must be auto or at least 1",
            )?;
        }
        self.require(
            self.get_int("backend.ctx-max")? >= 1024,
            "backend.ctx-max",
            "must be at least 1024",
        )?;
        if !javafmt::trim(self.get("backend.batch")?).eq_ignore_ascii_case("auto") {
            self.require(
                self.get_int("backend.batch")? >= 1,
                "backend.batch",
                "must be auto or at least 1",
            )?;
        }
        self.require(
            self.get_int("backend.threads")? >= 0,
            "backend.threads",
            "must be 0 (= all processors) or positive",
        )?;
        let port = self.get_int("server.port")?;
        self.require(
            (0..=65535).contains(&port),
            "server.port",
            "must be 0..65535",
        )?;
        let slots = self.get_int("server.slots")?;
        self.require((1..=64).contains(&slots), "server.slots", "must be 1..64")?;
        self.require(
            self.get_long("server.kv-idle-release-seconds")? >= 0,
            "server.kv-idle-release-seconds",
            "must be 0 (never) or positive",
        )?;
        for k in ["server.read-timeout-ms", "server.write-timeout-ms"] {
            self.require(self.get_int(k)? >= 0, k, "must be 0 (= none) or positive")?;
        }
        for k in [
            "server.max-body-bytes",
            "server.queue-timeout-ms",
            "server.request-timeout-ms",
            "engine.max-prompt-bytes",
        ] {
            self.require(self.get_long(k)? >= 0, k, "must be 0 or positive")?;
        }
        self.require_tristate("backend.cpu.int8-activations")?;
        let pc = self.get_long("engine.prompt-cache-mb")?;
        self.require(
            (0..=1 << 20).contains(&pc),
            "engine.prompt-cache-mb",
            "must be 0 (off) .. 1048576",
        )?;
        self.require_tristate("backend.cpu.native")?;
        let rows = javafmt::trim(self.get("backend.cpu.batch-int8-rows")?);
        let rows_ok = rows.eq_ignore_ascii_case("auto")
            || (is_digits(rows, 1, 2) && self.get_int("backend.cpu.batch-int8-rows")? <= 64);
        self.require(
            rows_ok,
            "backend.cpu.batch-int8-rows",
            "must be auto or 0 (off) .. 64",
        )?;
        let sched = javafmt::trim(self.get("engine.scheduler")?);
        self.require(
            sched.eq_ignore_ascii_case("slots") || sched.eq_ignore_ascii_case("mixed"),
            "engine.scheduler",
            "must be slots or mixed",
        )?;
        for k in [
            "engine.pass-budget",
            "engine.mixed-reserve",
            "engine.background-chunk-cap",
            "engine.max-running",
            "engine.session-max-running",
        ] {
            self.require(self.get_int(k)? >= 0, k, "must be 0 or positive")?;
        }
        self.require(
            self.get_long("engine.age-promote-ms")? >= 0,
            "engine.age-promote-ms",
            "must be 0 (no aging) or positive",
        )?;
        self.get_bool("engine.preempt")?;
        // typed: speculation() -> jllm-engine
        self.require(
            self.get_long("hub.timeout-ms")? > 0,
            "hub.timeout-ms",
            "must be positive",
        )?;
        for k in [
            "model.low-disk",
            "chat.thinking",
            "raw",
            "backend.kv-q8-rotate",
            "engine.batch-decode",
            "engine.priority-order",
            "engine.constrained-tools",
            "engine.jump-forward",
            "engine.constraint-masks",
        ] {
            if self.has(k) {
                self.get_bool(k)?;
            }
        }
        // typed: sampling(), QType.parse(model.quant) -> jllm-engine, jllm-formats
        let gguf_file = self.get("model.gguf-file")?;
        self.require(
            gguf_file.is_empty() || gguf_file.to_lowercase().ends_with(".gguf"),
            "model.gguf-file",
            "must be the exact name of a .gguf file in the repository (or empty)",
        )?;
        self.require(
            self.get("model.gguf-quant")?
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')),
            "model.gguf-quant",
            "must be a quantization label such as Q4_K_M or Q8_0 (or empty)",
        )?;
        // typed: QType.parseHead(model.head-quant), KvDtype.parse(backend.kv-dtype) -> jllm-formats, jllm-kv
        self.require(
            self.get_int("backend.kv-q4-recent")? >= 0,
            "backend.kv-q4-recent",
            "must be 0 (= none) or positive",
        )?;
        self.require_tristate("backend.kv-paged")?;
        self.get_bool("backend.kv-sparse")?;
        self.require(
            self.get_int("backend.kv-sparse-blocks")? >= 1,
            "backend.kv-sparse-blocks",
            "must be at least 1",
        )?;
        self.require(
            self.get_int("backend.kv-sparse-sink")? >= 0,
            "backend.kv-sparse-sink",
            "must be 0 or positive",
        )?;
        self.require(
            self.get_int("backend.kv-sparse-window")? >= 0,
            "backend.kv-sparse-window",
            "must be 0 or positive",
        )?;
        self.require(
            self.get_int("backend.kv-sparse-dense-layers")? >= 0,
            "backend.kv-sparse-dense-layers",
            "must be 0 or positive",
        )?;
        self.get_bool("backend.kv-prefix-share")?;
        let block = self.get_int("backend.kv-block")?;
        self.require(
            block >= 16 && block.count_ones() == 1,
            "backend.kv-block",
            "must be a power of two of at least 16",
        )?;
        self.require(
            self.get_long("backend.kv-pool-tokens")? >= 0,
            "backend.kv-pool-tokens",
            "must be 0 (= every slot's context) or positive",
        )?;
        self.get_bool("backend.kv-tier")?;
        self.get_bool("backend.kv-prefetch")?;
        self.get_bool("backend.memory-plan")?;
        self.require(
            self.get_long("backend.kv-hot-mb")? >= 0,
            "backend.kv-hot-mb",
            "must be 0 (= the planner decides) or positive",
        )?;
        self.require(
            self.get_long("backend.kv-host-mb")? >= 0,
            "backend.kv-host-mb",
            "must be 0 (= straight to the SSD) or positive",
        )?;
        self.require(
            self.get_long("backend.kv-tier-max-gb")? >= 0,
            "backend.kv-tier-max-gb",
            "must be 0 or positive",
        )?;
        // typed: KvBlockCodec.Format, KvTierConfig.Stream -> jllm-kv; MoeSplit.parseLayers -> jllm-metal
        self.require_one_of(
            "backend",
            &["cpu", "metal", "auto"],
            "must be cpu, metal or auto",
        )?;
        self.require_one_of(
            "image.backend",
            &["cpu", "metal", "auto"],
            "must be cpu, metal or auto",
        )?;
        self.require_one_of(
            "image.precision",
            &["auto", "f16", "f32"],
            "must be auto, f16 or f32",
        )?;
        self.require_tristate("image.turbo")?;
        let steps = self.get_int("image.steps")?;
        self.require(
            (0..=200).contains(&steps),
            "image.steps",
            "must be 0 (model default) .. 200",
        )?;
        self.require(
            self.get_int("image.width")? >= 0 && self.get_int("image.height")? >= 0,
            "image.width",
            "and image.height must be 0 (model default) or positive",
        )?;
        let count = self.get_int("image.count")?;
        self.require((1..=64).contains(&count), "image.count", "must be 1..64")?;
        let strength = self.get_float("image.strength")?;
        self.require(
            (0.0..=1.0).contains(&strength),
            "image.strength",
            "must be 0..1",
        )?;
        self.get_long("image.seed")?;
        self.get_float("image.guidance")?;
        let tile = self.get_int("image.vae-tile")?;
        self.require(
            (8..=512).contains(&tile),
            "image.vae-tile",
            "must be 8..512",
        )?;
        let overlap = self.get_int("image.vae-tile-overlap")?;
        self.require(
            overlap >= 1 && overlap < tile,
            "image.vae-tile-overlap",
            "must be at least 1 and below image.vae-tile",
        )?;
        self.get_bool("video.enabled")?;
        self.require(
            !is_java_blank(self.get("video.base-model")?),
            "video.base-model",
            "must be a Stable Diffusion 1.x repository or local diffusers folder",
        )?;
        self.require_one_of(
            "video.backend",
            &["cpu", "metal", "auto"],
            "must be cpu, metal or auto",
        )?;
        self.require_one_of(
            "video.precision",
            &["auto", "f16", "f32"],
            "must be auto, f16 or f32",
        )?;
        let fmt = self.get("video.format")?;
        self.require(
            ["auto", "mp4", "webp", "gif"]
                .iter()
                .any(|o| o.eq_ignore_ascii_case(fmt)),
            "video.format",
            "must be auto, mp4, webp or gif",
        )?;
        self.require(
            !javafmt::trim(self.get("video.ffmpeg")?).is_empty(),
            "video.ffmpeg",
            "must be auto, off or a path",
        )?;
        let frames = self.get_int("video.frames")?;
        self.require(
            (1..=128).contains(&frames),
            "video.frames",
            "must be 1..128",
        )?;
        let fps = self.get_float("video.fps")?;
        self.require(
            fps > 0.0 && fps <= 60.0,
            "video.fps",
            "must be above 0 and at most 60",
        )?;
        let vsteps = self.get_int("video.steps")?;
        self.require(
            (0..=200).contains(&vsteps),
            "video.steps",
            "must be 0 (model default) .. 200",
        )?;
        self.require(
            self.get_int("video.width")? >= 0 && self.get_int("video.height")? >= 0,
            "video.width",
            "and video.height must be 0 (model default) or positive",
        )?;
        let chunk = self.get_int("video.decode-chunk")?;
        self.require(
            (1..=32).contains(&chunk),
            "video.decode-chunk",
            "must be 1..32",
        )?;
        self.get_bool("video.text-encoder-cache")?;
        self.get_long("video.seed")?;
        self.get_float("video.guidance")?;
        self.require_one_of(
            "vision.backend",
            &["cpu", "metal", "auto"],
            "must be cpu, metal or auto",
        )?;
        for k in [
            "vision.enabled",
            "vision.auto-download",
            "vision.allow-private-urls",
        ] {
            self.get_bool(k)?;
        }
        for k in [
            "vision.image-min-tokens",
            "vision.image-max-tokens",
            "vision.cache-mb",
            "vision.max-image-bytes",
            "vision.max-image-pixels",
        ] {
            self.require(self.get_long(k)? >= 0, k, "must be 0 or positive")?;
        }
        self.require(
            self.get_int("vision.image-max-tokens")? == 0
                || self.get_int("vision.image-min-tokens")?
                    <= self.get_int("vision.image-max-tokens")?,
            "vision.image-min-tokens",
            "must not exceed vision.image-max-tokens",
        )?;
        // typed: AudioSettings.of(settings) -> jllm-media
        Ok(self)
    }

    fn require(&self, ok: bool, key: &str, what: &str) -> Result<()> {
        if ok {
            Ok(())
        } else {
            Err(Error::invalid(format!(
                "{key} {what}, got '{}'",
                self.get(key)?
            )))
        }
    }

    /// `get(key).trim().matches("(?i)auto|true|false")`.
    fn require_tristate(&self, key: &str) -> Result<()> {
        let v = javafmt::trim(self.get(key)?);
        self.require(
            ["auto", "true", "false"]
                .iter()
                .any(|o| o.eq_ignore_ascii_case(v)),
            key,
            "must be auto, true or false",
        )
    }

    /// `get(key).matches("a|b|c")`: exact, case-sensitive, untrimmed.
    fn require_one_of(&self, key: &str, options: &[&str], what: &str) -> Result<()> {
        let v = self.get(key)?;
        self.require(options.contains(&v), key, what)
    }
}

fn is_digits(s: &str, min: usize, max: usize) -> bool {
    (min..=max).contains(&s.len()) && s.bytes().all(|b| b.is_ascii_digit())
}

fn is_java_blank(s: &str) -> bool {
    s.chars().all(char::is_whitespace)
}

/// Java's `NoSuchFileException` message is the bare path; other failures get the path in front.
fn with_path(e: std::io::Error, p: &Path) -> std::io::Error {
    if e.kind() == std::io::ErrorKind::NotFound {
        std::io::Error::new(e.kind(), p.display().to_string())
    } else {
        std::io::Error::new(e.kind(), format!("{}: {e}", p.display()))
    }
}

fn find_external(
    from_cli: Option<&str>,
    env: Option<&str>,
    local: &Path,
) -> Option<std::path::PathBuf> {
    if let Some(p) = from_cli {
        return Some(p.into());
    }
    if let Some(e) = env
        && !is_java_blank(e)
    {
        return Some(e.into());
    }
    local.is_file().then(|| local.to_path_buf())
}

fn is_boolean_literal(v: &str) -> bool {
    matches!(
        v.to_lowercase().as_str(),
        "true" | "false" | "yes" | "no" | "on" | "off" | "1" | "0"
    )
}

/// `--key value`, `--key=value` (the only way to pass a value that itself starts with `--`) or, for a boolean
/// key, a bare `--flag`: it consumes the next argument only when that is a boolean literal, so `--raw` never
/// swallows what follows it. Nothing takes positional arguments after the command word, so a stray one (a typo
/// such as `--think flase`) is an error rather than ignored. Insertion order is kept; a repeated key keeps its
/// first position and takes the last value (`LinkedHashMap.put`).
fn parse_args<S: AsRef<str>>(args: &[S], boolean_keys: &[&str]) -> Result<Vec<(String, String)>> {
    let mut m: Vec<(String, String)> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_ref();
        let Some(rest) = a.strip_prefix("--") else {
            if i == 0 {
                i += 1;
                continue; // the command word
            }
            return Err(Error::invalid(format!(
                "unexpected argument '{a}' (options are --key value or --key=value; boolean flags take true/false or stand alone)"
            )));
        };
        let mut key = rest.to_string();
        let value;
        if let Some(eq) = key.find('=') {
            value = key[eq + 1..].to_string();
            key.truncate(eq);
        } else {
            key = resolve_alias(&key).to_string();
            let next = args.get(i + 1).map(AsRef::as_ref);
            match next {
                None => value = "true".to_string(),
                Some(n) if n.starts_with("--") => value = "true".to_string(),
                Some(n) if boolean_keys.contains(&key.as_str()) && !is_boolean_literal(n) => {
                    value = "true".to_string()
                }
                Some(n) => {
                    value = n.to_string();
                    i += 1;
                }
            }
        }
        let key = resolve_alias(&key).to_string();
        match m.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = value,
            None => m.push((key, value)),
        }
        i += 1;
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(args: &[&str]) -> Result<Settings> {
        // no external file: an env value of None and a probe path that does not exist
        Settings::load_from(
            BUNDLED,
            args,
            None,
            Path::new("/nonexistent/jllm.properties"),
        )
    }

    fn msg<T>(r: Result<T>) -> String {
        match r {
            Ok(_) => panic!("expected an error"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn bundled_equals_the_java_resource() {
        let java = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../src/main/resources/jllm.properties");
        match std::fs::read(&java) {
            Ok(bytes) => assert_eq!(
                bytes,
                BUNDLED.as_bytes(),
                "resources/jllm.properties drifted from the Java resource"
            ),
            Err(e) => eprintln!("skipped: {} not readable ({e})", java.display()),
        }
    }

    #[test]
    fn defaults_load_and_validate() {
        let s = load(&[]).unwrap();
        assert_eq!(s.get("model.repo").unwrap(), "Qwen/Qwen3-0.6B");
        assert_eq!(s.source("model.repo").unwrap(), "default");
        s.validate().unwrap();
        assert!(s.keys().count() >= 150);
    }

    #[test]
    fn every_alias_targets_a_key() {
        let s = load(&[]).unwrap();
        assert_eq!(ALIASES.len(), 44);
        for (a, k) in ALIASES {
            assert!(s.has(k), "alias --{a} -> {k} is not a bundled key");
        }
    }

    #[test]
    fn flags_layer_over_defaults() {
        let s = load(&[
            "serve",
            "--ctx",
            "2048",
            "--server.port=9000",
            "--model",
            "a/b",
            "--think",
            "--temp",
            "0.5",
        ])
        .unwrap();
        assert_eq!(s.get_int("backend.ctx").unwrap(), 2048);
        assert_eq!(s.get_int("server.port").unwrap(), 9000);
        assert_eq!(s.get("model.repo").unwrap(), "a/b");
        assert_eq!(s.source("model.repo").unwrap(), "command line");
        assert!(s.get_bool("chat.thinking").unwrap());
        assert_eq!(s.get_float("sampling.temperature").unwrap(), 0.5);
        assert_eq!(s.source("backend.batch").unwrap(), "default");
    }

    #[test]
    fn bare_boolean_flags() {
        // --think is a boolean key: it takes only a boolean literal as its value
        let s = load(&["run", "--think", "false", "--low-disk", "--prompt", "hi"]).unwrap();
        assert!(!s.get_bool("chat.thinking").unwrap());
        assert!(s.get_bool("model.low-disk").unwrap());
        assert_eq!(s.get("prompt").unwrap(), "hi");
        // a bare boolean flag followed by a non-literal leaves the word as a stray argument
        assert!(msg(load(&["run", "--think", "flase"])).starts_with("unexpected argument 'flase'"));
        // --raw never swallows what follows
        assert!(msg(load(&["run", "--raw", "text"])).starts_with("unexpected argument 'text'"));
        // a value that starts with -- needs the = form
        let s = load(&["run", "--system=--x"]).unwrap();
        assert_eq!(s.get("chat.system").unwrap(), "--x");
        // last flag with no value is true
        assert_eq!(
            load(&["run", "--prompt"]).unwrap().get("prompt").unwrap(),
            "true"
        );
    }

    #[test]
    fn errors() {
        assert_eq!(
            msg(load(&["run", "--nope", "1"])),
            "unknown option --nope (see jllm.properties for valid keys)"
        );
        assert_eq!(
            msg(load(&["run", "--nope=1"])),
            "unknown option --nope (see jllm.properties for valid keys)"
        );
        assert!(msg(load(&["run", "stray"])).starts_with("unexpected argument 'stray' ("));
        // the first word is the command, wherever it is not a flag
        assert!(load(&["config"]).is_ok());
        assert_eq!(
            load(&["--ctx", "8"]).unwrap().get("backend.ctx").unwrap(),
            "8"
        );
        let s = load(&[]).unwrap();
        assert_eq!(msg(s.get("zzz").map(str::to_string)), "unknown setting zzz");
        assert_eq!(
            msg(s.source("zzz").map(str::to_string)),
            "unknown setting zzz"
        );
    }

    #[test]
    fn last_flag_wins() {
        let s = load(&["run", "--ctx", "1", "--ctx=2"]).unwrap();
        assert_eq!(s.get("backend.ctx").unwrap(), "2");
    }

    #[test]
    fn values_are_trimmed_on_put() {
        let s = load(&["run", "--system=  hi \u{1}"]).unwrap();
        assert_eq!(s.get("chat.system").unwrap(), "hi");
    }

    #[test]
    fn typed_getters() {
        let s = load(&[
            "run",
            "--ctx=abc",
            "--top-p=1.5f",
            "--seed",
            "-3",
            "--think=YES",
        ])
        .unwrap();
        assert_eq!(
            msg(s.get_int("backend.ctx")),
            "backend.ctx must be an integer, got 'abc'"
        );
        assert_eq!(s.get_float("sampling.top-p").unwrap(), 1.5);
        assert_eq!(s.get_long("sampling.seed").unwrap(), -3);
        assert!(s.get_bool("chat.thinking").unwrap());
        assert_eq!(
            msg(s.get_float("backend.ctx")),
            "backend.ctx must be a number, got 'abc'"
        );
        let s = load(&["run", "--think=maybe"]).unwrap();
        assert_eq!(
            msg(s.get_bool("chat.thinking")),
            "chat.thinking must be true or false, got 'maybe'"
        );
        let s = load(&["run", "--backend=Metal"]).unwrap();
        #[derive(Clone, Copy, PartialEq, Debug)]
        enum B {
            Cpu,
            Metal,
        }
        assert_eq!(
            s.get_enum("backend", &[("cpu", B::Cpu), ("metal", B::Metal)])
                .unwrap(),
            B::Metal
        );
        assert_eq!(
            msg(s.get_enum("backend", &[("cpu", B::Cpu)])),
            "backend must be one of cpu, got 'Metal'"
        );
        assert_eq!(s.opt("model.gguf-file").unwrap(), None);
        assert_eq!(s.opt("model.dir").unwrap(), Some("models"));
    }

    #[test]
    fn validate_messages() {
        let bad = |args: &[&str]| msg(load(args).and_then(|s| s.validate().map(|_| ())));
        assert_eq!(
            bad(&["run", "--port", "70000"]),
            "server.port must be 0..65535, got '70000'"
        );
        assert_eq!(
            bad(&["run", "--ctx", "0"]),
            "backend.ctx must be auto or at least 1, got '0'"
        );
        assert_eq!(
            bad(&["run", "--ctx", "x"]),
            "backend.ctx must be an integer, got 'x'"
        );
        assert_eq!(
            bad(&["run", "--backend", "gpu"]),
            "backend must be cpu, metal or auto, got 'gpu'"
        );
        assert_eq!(
            bad(&["run", "--strength", "2"]),
            "image.strength must be 0..1, got '2'"
        );
        assert_eq!(
            bad(&["run", "--strength", "NaN"]),
            "image.strength must be 0..1, got 'NaN'"
        );
        assert_eq!(
            bad(&["run", "--think=maybe"]),
            "chat.thinking must be true or false, got 'maybe'"
        );
        assert_eq!(
            bad(&["run", "--backend.kv-block=24"]),
            "backend.kv-block must be a power of two of at least 16, got '24'"
        );
        assert_eq!(
            bad(&["run", "--gguf-file=x.bin"]),
            "model.gguf-file must be the exact name of a .gguf file in the repository (or empty), got 'x.bin'"
        );
        assert_eq!(
            bad(&["run", "--gguf-quant=a b"]),
            "model.gguf-quant must be a quantization label such as Q4_K_M or Q8_0 (or empty), got 'a b'"
        );
        assert_eq!(
            bad(&["run", "--backend.cpu.batch-int8-rows=65"]),
            "backend.cpu.batch-int8-rows must be auto or 0 (off) .. 64, got '65'"
        );
        assert!(
            load(&["run", "--ctx=AUTO", "--backend.cpu.batch-int8-rows=Auto"])
                .unwrap()
                .validate()
                .is_ok()
        );
        assert_eq!(
            bad(&["run", "--video-format", "avi"]),
            "video.format must be auto, mp4, webp or gif, got 'avi'"
        );
        assert_eq!(
            bad(&["run", "--fps", "0"]),
            "video.fps must be above 0 and at most 60, got '0'"
        );
    }

    #[test]
    fn describe_format() {
        let s = load(&["run", "--ctx", "99"]).unwrap();
        let d = s.describe();
        assert!(d.contains("  backend.ctx                    = 99                                       (command line)\n"), "{d}");
        assert!(d.contains("  model.repo                     = Qwen/Qwen3-0.6B                          (default)\n"));
        let keys: Vec<&str> = d
            .lines()
            .map(|l| l[2..].split(' ').next().unwrap())
            .collect();
        let mut sorted = keys.clone();
        sorted.sort_unstable();
        assert_eq!(keys, sorted);
    }

    #[test]
    fn with_overrides_need_existing_keys() {
        let s = load(&[]).unwrap();
        let t = s.with(&[("backend.ctx", " 512 ")]).unwrap();
        assert_eq!(t.get("backend.ctx").unwrap(), "512");
        assert_eq!(t.source("backend.ctx").unwrap(), "override");
        assert!(s.with(&[("nope", "1")]).is_err());
    }
}
