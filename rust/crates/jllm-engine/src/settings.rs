//! Typed settings and the typed half of `Settings.validate()` owned by this crate:
//! port of the typed parts of `config/Settings.java` (`speculation()`, `sampling()`, and the
//! validation calls into `Speculator`, `QType`, `KvDtype`, `KvBlockCodec.Format`, `KvTierConfig.Stream`,
//! `MoeSplit` and `AudioSettings`) plus the records those return.
//!
//! The raw key/value store and the generic checks live in `jllm-base` (docs/30 §30.9.2: no cycle from
//! `config` up into the consumers of settings). Callers run [`SettingsExt::validate_all`], which calls
//! [`Settings::validate`] and then the checks below; `jllm_base::Settings` notes that the order of two
//! mistakes can differ from Java's single `validate()`.
#![forbid(unsafe_code)]

use std::fmt;

use jllm_base::{Error, Result, Settings, javafmt};
use jllm_formats::QType;
use jllm_kv::{Format, KvDtype, Stream};

use crate::sampling::SamplingParams;

/// `Speculator.Mode`: what proposes speculative tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeculationMode {
    /// No speculation.
    Off,
    /// Prompt lookup (the longest suffix n-gram found in the history).
    Ngram,
    /// A draft model that shares the tokenizer.
    Draft,
    /// The model's own multi-token-prediction head.
    Mtp,
}

impl SpeculationMode {
    /// `Speculator.Mode.parse`: lower-case, no trimming (`off`, `false`, `no`, `0`; `ngram`,
    /// `prompt-lookup`; `draft`; `mtp`).
    pub fn parse(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "off" | "false" | "no" | "0" => Ok(SpeculationMode::Off),
            "ngram" | "prompt-lookup" => Ok(SpeculationMode::Ngram),
            "draft" => Ok(SpeculationMode::Draft),
            "mtp" => Ok(SpeculationMode::Mtp),
            _ => Err(Error::invalid(format!(
                "engine.speculative must be off, ngram, draft or mtp, got '{s}'"
            ))),
        }
    }

    /// The Java enum constant name (`OFF`, `NGRAM`, `DRAFT`, `MTP`).
    pub fn name(self) -> &'static str {
        match self {
            SpeculationMode::Off => "OFF",
            SpeculationMode::Ngram => "NGRAM",
            SpeculationMode::Draft => "DRAFT",
            SpeculationMode::Mtp => "MTP",
        }
    }
}

impl fmt::Display for SpeculationMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// `NgramIndex.MAX_N`: the longest suffix n-gram prompt lookup may look up.
pub const MAX_N: i32 = 16;

/// `Speculator.Config`: the speculation settings, validated by the compact constructor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeculationConfig {
    pub mode: SpeculationMode,
    /// Most tokens proposed per pass.
    pub k: i32,
    /// Longest suffix n-gram looked up.
    pub ngram_max: i32,
    /// Shortest suffix n-gram that may propose.
    pub ngram_min: i32,
    /// How many recent tokens may be copied from; 0 = all.
    pub window: i32,
}

impl SpeculationConfig {
    /// The compact constructor of `Speculator.Config`.
    pub fn new(mode: SpeculationMode, k: i32, ngram_max: i32, ngram_min: i32, window: i32) -> Result<Self> {
        if k < 1 || ngram_max < 1 || ngram_min < 1 || ngram_min > ngram_max || window < 0 || ngram_max > MAX_N {
            return Err(Error::invalid(format!(
                "invalid speculation settings: {} k={} ngram {}..{} window={}",
                mode, k, ngram_min, ngram_max, window
            )));
        }
        Ok(SpeculationConfig { mode, k, ngram_max, ngram_min, window })
    }
}

/// `AudioSettings`: the `audio.*` settings, validated once. The Rust port of the audio models (A5) will read
/// the same record; keeping the validation here lets `Settings.validate_all()` check the same keys.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioSettings {
    pub backend: String,
    pub metal_decoder: String,
    pub threads: i32,
    pub resident_mb: i64,
    pub ffmpeg: String,
    pub max_seconds: f64,
    pub max_upload_bytes: i64,
    pub tts_max_chars: i32,
    pub tts_quant: String,
    pub tts_ctx: i32,
    pub tts_model: String,
    pub stt_model: String,
    pub codec_repo: String,
    pub codec_file: String,
    pub tts_voice: String,
    pub tts_trim: bool,
    pub tts_temperature: f64,
    pub tts_top_k: i32,
    pub tts_top_p: f64,
    pub tts_repetition_penalty: f64,
    pub stt_fallback: bool,
    pub stt_condition_on_previous: bool,
}

fn require(s: &Settings, ok: bool, key: &str, what: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(Error::invalid(format!("{key} {what}, got '{}'", s.get(key)?)))
    }
}

fn is_java_blank(s: &str) -> bool {
    s.chars().all(char::is_whitespace)
}

impl AudioSettings {
    /// `AudioSettings.of(Settings)`: parses and validates every `audio.*` key, messages naming the keys.
    pub fn of(s: &Settings) -> Result<AudioSettings> {
        let backend = javafmt::trim(s.get("audio.backend")?).to_lowercase();
        require(s, backend == "cpu" || backend == "metal" || backend == "auto", "audio.backend", "must be cpu, metal or auto")?;
        // a server started with --backend cpu keeps the audio models off the GPU too
        let backend = if backend == "auto" && javafmt::trim(s.get("backend")?).eq_ignore_ascii_case("cpu") {
            "cpu".to_string()
        } else {
            backend
        };
        let metal_decoder = javafmt::trim(s.get("audio.metal.decoder")?).to_lowercase();
        require(
            s,
            metal_decoder == "auto" || metal_decoder == "on" || metal_decoder == "off",
            "audio.metal.decoder",
            "must be auto, on or off",
        )?;
        let threads = s.get_int("audio.threads")?;
        require(s, threads >= 0, "audio.threads", "must be 0 (= backend.threads) or positive")?;
        let resident = s.get_long("audio.resident-mb")?;
        require(s, resident >= 0, "audio.resident-mb", "must be 0 or positive")?;
        let max_seconds = s.get_float("audio.max-seconds")?;
        require(s, max_seconds > 0.0, "audio.max-seconds", "must be positive")?;
        let upload = s.get_long("audio.max-upload-mb")?;
        require(s, (1..=4096).contains(&upload), "audio.max-upload-mb", "must be 1..4096")?;
        let chars = s.get_int("audio.tts.max-chars")?;
        require(s, (16..=100_000).contains(&chars), "audio.tts.max-chars", "must be 16..100000")?;
        let quant = javafmt::trim(s.get("audio.tts.quant")?).to_string();
        if let Err(e) = QType::parse(&quant) {
            return Err(Error::invalid(format!("audio.tts.quant: {e}")));
        }
        let tts_ctx = s.get_int("audio.tts.ctx")?;
        require(s, tts_ctx >= 1024, "audio.tts.ctx", "must be at least 1024")?;
        let temp = s.get_float("audio.tts.temperature")?;
        require(s, (0.0..=2.0).contains(&temp), "audio.tts.temperature", "must be 0..2")?;
        let top_k = s.get_int("audio.tts.top-k")?;
        require(s, top_k >= 0, "audio.tts.top-k", "must be 0 (off) or positive")?;
        let top_p = s.get_float("audio.tts.top-p")?;
        require(s, top_p > 0.0 && top_p <= 1.0, "audio.tts.top-p", "must be in (0, 1]")?;
        let rep = s.get_float("audio.tts.repetition-penalty")?;
        require(s, rep > 0.0 && rep <= 5.0, "audio.tts.repetition-penalty", "must be in (0, 5]")?;
        let ffmpeg = javafmt::trim(s.get("audio.ffmpeg")?).to_string();
        require(s, !ffmpeg.is_empty(), "audio.ffmpeg", "must be auto, off or a path")?;
        let codec_file = javafmt::trim(s.get("audio.codec-file")?).to_string();
        require(
            s,
            codec_file.is_empty() || codec_file.to_lowercase().ends_with(".gguf"),
            "audio.codec-file",
            "must be the name of a .gguf file",
        )?;
        Ok(AudioSettings {
            backend,
            metal_decoder,
            threads,
            resident_mb: resident,
            ffmpeg,
            max_seconds: f64::from(max_seconds),
            max_upload_bytes: upload << 20,
            tts_max_chars: chars,
            tts_quant: quant,
            tts_ctx,
            tts_model: javafmt::trim(s.get("audio.tts-model")?).to_string(),
            stt_model: javafmt::trim(s.get("audio.stt-model")?).to_string(),
            codec_repo: javafmt::trim(s.get("audio.codec-repo")?).to_string(),
            codec_file,
            tts_voice: javafmt::trim(s.get("audio.tts.voice")?).to_string(),
            tts_trim: s.get_bool("audio.tts.trim-silence")?,
            tts_temperature: f64::from(temp),
            tts_top_k: top_k,
            tts_top_p: f64::from(top_p),
            tts_repetition_penalty: f64::from(rep),
            stt_fallback: s.get_bool("audio.stt.fallback")?,
            stt_condition_on_previous: s.get_bool("audio.stt.condition-on-previous")?,
        })
    }

    /// CPU threads for the audio models: `audio.threads`, else `backend.threads`, else all processors.
    pub fn cpu_threads(s: &Settings) -> Result<i32> {
        let mut t = s.get_int("audio.threads")?;
        if t == 0 {
            t = s.get_int("backend.threads")?;
        }
        Ok(if t == 0 {
            std::thread::available_parallelism().map_or(1, |n| n.get()) as i32
        } else {
            t
        })
    }
}

/// `MoeSplit.parseLayers(backend.metal.cpu-moe)`: `auto`, `off` (= 0), `all` or a number of layers.
pub fn parse_moe_layers(s: &str) -> Result<i32> {
    match javafmt::trim(s).to_lowercase().as_str() {
        "auto" => Ok(-1),
        "off" => Ok(0),
        "all" => Ok(i32::MAX),
        _ => {
            let n = javafmt::parse_int(javafmt::trim(s)).unwrap_or(-1);
            if n < 0 {
                Err(Error::invalid(format!(
                    "must be auto, off, all or a number of layers, got '{s}'"
                )))
            } else {
                Ok(n)
            }
        }
    }
}

/// The typed views and full validation of Java's `Settings` for this crate's keys.
pub trait SettingsExt {
    /// `Settings.speculation()`: the speculative decoding settings.
    fn speculation(&self) -> Result<SpeculationConfig>;

    /// `Settings.sampling()`: the decoding parameters of the bundled defaults.
    fn sampling(&self) -> Result<SamplingParams>;

    /// `Settings.validate()` including the typed checks that belong to this and the typed values of
    /// `jllm-formats` / `jllm-kv` / `jllm-metal` / `jllm-media`. Runs the generic part first.
    fn validate_all(&self) -> Result<&Self>;
}

impl SettingsExt for Settings {
    fn speculation(&self) -> Result<SpeculationConfig> {
        let mode = SpeculationMode::parse(self.get("engine.speculative")?)?;
        let k = self.get_int("engine.draft-tokens")?;
        let max = self.get_int("engine.ngram-max")?;
        let min = self.get_int("engine.ngram-min")?;
        let window = self.get_int("engine.ngram-window")?;
        require(self, (1..=32).contains(&k), "engine.draft-tokens", "must be 1..32")?;
        require(self, (1..=16).contains(&max), "engine.ngram-max", "must be 1..16")?;
        require(self, min >= 1 && min <= max, "engine.ngram-min", "must be 1..engine.ngram-max")?;
        require(self, window >= 0, "engine.ngram-window", "must be 0 (the whole text) or more")?;
        if mode == SpeculationMode::Draft {
            require(
                self,
                !is_java_blank(self.get("engine.draft-model")?),
                "engine.draft-model",
                "is required when engine.speculative=draft",
            )?;
        }
        SpeculationConfig::new(mode, k, max, min, window)
    }

    fn sampling(&self) -> Result<SamplingParams> {
        SamplingParams::new(
            self.get_float("sampling.temperature")?,
            self.get_int("sampling.top-k")?,
            self.get_float("sampling.top-p")?,
            self.get_float("sampling.min-p")?,
            self.get_float("sampling.repetition-penalty")?,
            self.get_float("sampling.presence-penalty")?,
            self.get_float("sampling.frequency-penalty")?,
            self.get_long("sampling.seed")?,
            self.get_int("sampling.max-tokens")?,
            Vec::new(),
        )
    }

    fn validate_all(&self) -> Result<&Self> {
        self.validate()?;
        // the remaining typed checks of Java's validate(), in the order they follow the generic checks there
        self.speculation()?;
        if let Err(e) = self.sampling() {
            return Err(Error::invalid(format!("sampling.*: {e}")));
        }
        if let Err(e) = QType::parse(self.get("model.quant")?) {
            return Err(Error::invalid(format!("model.quant: {e}")));
        }
        if let Err(e) = QType::parse_head(self.get("model.head-quant")?) {
            return Err(Error::invalid(format!("model.head-quant: {e}")));
        }
        KvDtype::parse(self.get("backend.kv-dtype")?)?;
        if let Err(e) = Format::parse(self.get("backend.kv-disk-format")?) {
            return Err(Error::invalid(format!("backend.kv-disk-format {e}")));
        }
        if let Err(e) = Stream::parse(self.get("backend.kv-stream")?) {
            return Err(Error::invalid(format!("backend.kv-stream {e}")));
        }
        if let Err(e) = parse_moe_layers(self.get("backend.metal.cpu-moe")?) {
            return Err(Error::invalid(format!("backend.metal.cpu-moe {e}")));
        }
        AudioSettings::of(self)?;
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load(args: &[&str]) -> Settings {
        Settings::load_from(
            jllm_base::settings::BUNDLED,
            args,
            None,
            std::path::Path::new("/nonexistent/jllm.properties"),
        )
        .unwrap()
    }

    fn msg<T>(r: Result<T>) -> String {
        match r {
            Ok(_) => panic!("expected an error"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn speculation_parses_modes_and_checks_ranges() {
        let s = load(&[]);
        let c = s.speculation().unwrap();
        assert_eq!(c.mode, SpeculationMode::Ngram);
        assert_eq!((c.k, c.ngram_max, c.ngram_min, c.window), (16, 8, 3, 0));
        for (v, m) in [
            ("off", SpeculationMode::Off),
            ("false", SpeculationMode::Off),
            ("no", SpeculationMode::Off),
            ("0", SpeculationMode::Off),
            ("ngram", SpeculationMode::Ngram),
            ("prompt-lookup", SpeculationMode::Ngram),
            ("draft", SpeculationMode::Draft),
            ("mtp", SpeculationMode::Mtp),
        ] {
            assert_eq!(SpeculationMode::parse(v).unwrap(), m);
        }
        assert_eq!(
            msg(SpeculationMode::parse("soon")),
            "engine.speculative must be off, ngram, draft or mtp, got 'soon'"
        );
        assert_eq!(
            msg(load(&["run", "--speculative", "draft"]).speculation()),
            "engine.draft-model is required when engine.speculative=draft, got ''"
        );
        assert_eq!(
            msg(load(&["run", "--draft-tokens", "33"]).speculation()),
            "engine.draft-tokens must be 1..32, got '33'"
        );
        assert_eq!(
            msg(load(&["run", "--engine.ngram-max", "17"]).speculation()),
            "engine.ngram-max must be 1..16, got '17'"
        );
        assert_eq!(
            msg(load(&["run", "--engine.ngram-min", "9"]).speculation()),
            "engine.ngram-min must be 1..engine.ngram-max, got '9'"
        );
        assert_eq!(
            msg(load(&["run", "--engine.ngram-window", "-1"]).speculation()),
            "engine.ngram-window must be 0 (the whole text) or more, got '-1'"
        );
        assert_eq!(
            msg(SpeculationConfig::new(SpeculationMode::Ngram, 16, 17, 3, 0)),
            "invalid speculation settings: NGRAM k=16 ngram 3..17 window=0"
        );
    }

    #[test]
    fn sampling_reads_the_bundled_defaults_and_wraps_errors() {
        let s = load(&[]);
        let p = s.sampling().unwrap();
        assert_eq!(p, SamplingParams { max_tokens: 1024, ..SamplingParams::defaults() });
        assert_eq!(
            msg(load(&["run", "--sampling.top-p", "0"]).sampling()),
            "invalid sampling parameters (temperature >= 0, top_k >= 0, 0 < top_p <= 1, 0 <= min_p <= 1, repetition_penalty > 0): temperature=0.6, top_k=20, top_p=0.0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0"
        );
        assert_eq!(
            msg(load(&["run", "--sampling.top-p", "0"]).validate_all()),
            "sampling.*: invalid sampling parameters (temperature >= 0, top_k >= 0, 0 < top_p <= 1, 0 <= min_p <= 1, repetition_penalty > 0): temperature=0.6, top_k=20, top_p=0.0, min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0"
        );
    }

    #[test]
    fn typed_validation_messages() {
        let bad = |args: &[&str]| msg(load(args).validate_all().map(|_| ()));
        assert_eq!(bad(&["run", "--model.quant", "q3"]), "model.quant: unknown quantization 'q3' (use q4, q8, q2k or q6k)");
        assert_eq!(
            bad(&["run", "--head-quant", "q4"]),
            "model.head-quant: unknown head quantization 'q4' (use q8 or q6k)"
        );
        assert_eq!(
            bad(&["run", "--backend.kv-dtype", "f64"]),
            "backend.kv-dtype must be f32, f16, q8 or q4, got 'f64'"
        );
        assert_eq!(
            bad(&["run", "--backend.kv-disk-format", "zip"]),
            "backend.kv-disk-format must be native, q8 or q4, got 'zip'"
        );
        assert_eq!(
            bad(&["run", "--backend.kv-stream", "never"]),
            "backend.kv-stream must be auto, off or force, got 'never'"
        );
        assert_eq!(
            bad(&["run", "--backend.metal.cpu-moe", "many"]),
            "backend.metal.cpu-moe must be auto, off, all or a number of layers, got 'many'"
        );
        assert_eq!(
            bad(&["run", "--audio.backend", "gpu"]),
            "audio.backend must be cpu, metal or auto, got 'gpu'"
        );
        assert_eq!(
            bad(&["run", "--audio.tts.quant", "q3"]),
            "audio.tts.quant: unknown quantization 'q3' (use q4, q8, q2k or q6k)"
        );
        assert_eq!(
            bad(&["run", "--audio.max-seconds", "0"]),
            "audio.max-seconds must be positive, got '0'"
        );
        load(&["run", "--speculative", "off"]).validate_all().unwrap();
        load(&["run", "--speculative", "draft", "--draft-model", "a/b"]).validate_all().unwrap();
        assert_eq!(parse_moe_layers(" auto ").unwrap(), -1);
        assert_eq!(parse_moe_layers("off").unwrap(), 0);
        assert_eq!(parse_moe_layers("all").unwrap(), i32::MAX);
        assert_eq!(parse_moe_layers("3").unwrap(), 3);
    }
}
