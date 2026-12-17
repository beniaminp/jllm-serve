//! Port of `audio/AudioSettings.java`: the `audio.*` settings, validated once (`Settings.validate` calls
//! `AudioSettings.of` in Java; in Rust the CLI/server calls [`validate_audio`]) so a typo fails at start-up instead of at
//! the first request.

#![forbid(unsafe_code)]

use jllm_base::{Error, Result, Settings};

use crate::javastr;

/// The typed `audio.*` settings (`AudioSettings` record).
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

impl AudioSettings {
    /// `AudioSettings.of`: reads and validates every `audio.*` key. The messages are Java's.
    pub fn of(s: &Settings) -> Result<AudioSettings> {
        let mut backend = javastr::trim(s.get("audio.backend")?).to_lowercase();
        require(
            backend == "cpu" || backend == "metal" || backend == "auto",
            s,
            "audio.backend",
            "must be cpu, metal or auto",
        )?;
        if backend == "auto" && javastr::trim(s.get("backend")?).eq_ignore_ascii_case("cpu") {
            backend = "cpu".to_string(); // a server started with --backend cpu keeps the audio models off the GPU too
        }
        let metal_decoder = javastr::trim(s.get("audio.metal.decoder")?).to_lowercase();
        require(
            metal_decoder == "auto" || metal_decoder == "on" || metal_decoder == "off",
            s,
            "audio.metal.decoder",
            "must be auto, on or off",
        )?;
        let threads = s.get_int("audio.threads")?;
        require(threads >= 0, s, "audio.threads", "must be 0 (= backend.threads) or positive")?;
        let resident_mb = s.get_long("audio.resident-mb")?;
        require(resident_mb >= 0, s, "audio.resident-mb", "must be 0 or positive")?;
        let max_seconds = s.get_float("audio.max-seconds")?;
        require(max_seconds > 0.0, s, "audio.max-seconds", "must be positive")?;
        let upload = s.get_long("audio.max-upload-mb")?;
        require((1..=4096).contains(&upload), s, "audio.max-upload-mb", "must be 1..4096")?;
        let chars = s.get_int("audio.tts.max-chars")?;
        require((16..=100_000).contains(&chars), s, "audio.tts.max-chars", "must be 16..100000")?;
        let tts_quant = javastr::trim(s.get("audio.tts.quant")?).to_string();
        if let Err(e) = jllm_formats::QType::parse(&tts_quant) {
            return Err(Error::invalid(format!("audio.tts.quant: {e}")));
        }
        let tts_ctx = s.get_int("audio.tts.ctx")?;
        require(tts_ctx >= 1024, s, "audio.tts.ctx", "must be at least 1024")?;
        let temp = s.get_float("audio.tts.temperature")?;
        require((0.0..=2.0).contains(&temp), s, "audio.tts.temperature", "must be 0..2")?;
        let top_k = s.get_int("audio.tts.top-k")?;
        require(top_k >= 0, s, "audio.tts.top-k", "must be 0 (off) or positive")?;
        let top_p = s.get_float("audio.tts.top-p")?;
        require(top_p > 0.0 && top_p <= 1.0, s, "audio.tts.top-p", "must be in (0, 1]")?;
        let rep = s.get_float("audio.tts.repetition-penalty")?;
        require(rep > 0.0 && rep <= 5.0, s, "audio.tts.repetition-penalty", "must be in (0, 5]")?;
        let ffmpeg = javastr::trim(s.get("audio.ffmpeg")?).to_string();
        require(!ffmpeg.is_empty(), s, "audio.ffmpeg", "must be auto, off or a path")?;
        let codec_file = javastr::trim(s.get("audio.codec-file")?).to_string();
        require(
            codec_file.is_empty() || codec_file.to_lowercase().ends_with(".gguf"),
            s,
            "audio.codec-file",
            "must be the name of a .gguf file",
        )?;
        Ok(AudioSettings {
            backend,
            metal_decoder,
            threads,
            resident_mb,
            ffmpeg,
            max_seconds: f64::from(max_seconds),
            max_upload_bytes: upload << 20,
            tts_max_chars: chars,
            tts_quant,
            tts_ctx,
            tts_model: javastr::trim(s.get("audio.tts-model")?).to_string(),
            stt_model: javastr::trim(s.get("audio.stt-model")?).to_string(),
            codec_repo: javastr::trim(s.get("audio.codec-repo")?).to_string(),
            codec_file,
            tts_voice: javastr::trim(s.get("audio.tts.voice")?).to_string(),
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
        if t == 0 {
            t = std::thread::available_parallelism().map_or(1, |n| n.get() as i32);
        }
        Ok(t)
    }
}

fn require(ok: bool, s: &Settings, key: &str, what: &str) -> Result<()> {
    if !ok {
        let raw = s.get(key).unwrap_or("");
        return Err(Error::invalid(format!("{key} {what}, got '{raw}'")));
    }
    Ok(())
}

/// The `audio.*` half of `Settings.validate` in the Rust workspace (where typed settings live in the owning crate).
pub fn validate_audio(s: &Settings) -> Result<()> {
    AudioSettings::of(s).map(|_| ())
}
