//! Port of `audio/AudioEncoder.java`: speech output for `POST /v1/audio/speech`.
//!
//! `wav` (16-bit PCM) and `pcm` (raw 16-bit little-endian, the OpenAI name) are written in Rust; `mp3`, `opus`,
//! `aac` and `flac` need an ffmpeg executable (`audio.ffmpeg`).

use super::{decoder::run_ffmpeg, wav, AudioDecoder};
use crate::javamath::{io_err, max_f32, min_f32, round_f32};
use jllm_base::Result;

pub const FORMATS: [&str; 6] = ["wav", "pcm", "mp3", "opus", "aac", "flac"];

/// The `Content-Type` of a response format.
pub fn content_type(format: &str) -> &'static str {
    match format {
        "wav" => "audio/wav",
        "pcm" => "audio/L16; rate=24000; channels=1",
        "mp3" => "audio/mpeg",
        "opus" => "audio/ogg",
        "aac" => "audio/aac",
        "flac" => "audio/flac",
        _ => "application/octet-stream",
    }
}

/// Encodes `samples` (mono, `rate` Hz) as `format`.
///
/// # Errors
/// When the format needs ffmpeg and there is none (or it fails).
pub fn encode(format: &str, samples: &[f32], rate: i32, tools: &AudioDecoder) -> Result<Vec<u8>> {
    match format {
        "wav" => return Ok(wav::write16(samples, rate)),
        "pcm" => {
            let mut out = Vec::with_capacity(samples.len() * 2);
            for &v in samples {
                out.extend_from_slice(&(round_f32(max_f32(-1.0, min_f32(1.0, v)) * 32767.0) as i16).to_le_bytes());
            }
            return Ok(out);
        }
        _ => {}
    }
    let Some(ffmpeg) = tools.ffmpeg_path() else {
        return Err(io_err(format!("response_format {format} needs ffmpeg (audio.ffmpeg); use wav or pcm")));
    };
    let codec: &[&str] = match format {
        "mp3" => &["-f", "mp3", "-c:a", "libmp3lame"],
        "opus" => &["-f", "ogg", "-c:a", "libopus"],
        "aac" => &["-f", "adts", "-c:a", "aac"],
        "flac" => &["-f", "flac"],
        _ => return Err(io_err(format!("unsupported response_format {format}"))),
    };
    let mut tmp = tempfile::Builder::new().prefix("jllm-speech-").suffix(".wav").tempfile().map_err(jllm_base::Error::Io)?;
    std::io::Write::write_all(&mut tmp, &wav::write16(samples, rate))?;
    let mut args: Vec<String> = ["-nostdin", "-hide_banner", "-loglevel", "error", "-i"].iter().map(|s| (*s).to_string()).collect();
    args.push(tmp.path().to_string_lossy().into_owned());
    args.extend(codec.iter().map(|s| (*s).to_string()));
    args.push("pipe:1".into());
    // no output cap in Java; a generous one here keeps a runaway encoder from filling the memory
    let run = run_ffmpeg(ffmpeg, &args, 1 << 30)?;
    if run.exit != 0 || run.stdout.is_empty() {
        return Err(io_err(format!("ffmpeg could not encode {format} (exit {})", run.exit)));
    }
    Ok(run.stdout)
}
