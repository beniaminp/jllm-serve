//! Port of `audio/AudioDecoder.java`: an uploaded audio file as 16 kHz mono floats.
//!
//! WAV, AIFF and AU are decoded in Rust ([`super::wav`]); anything else (MP3, FLAC, Ogg, M4A, WebM, video files)
//! goes through an `ffmpeg` executable when one is installed (`audio.ffmpeg`: `auto` looks it up on the PATH,
//! `off` never runs it, or a path). Without ffmpeg those formats are refused with a message saying so.
//!
//! ffmpeg runs with the Java arguments, with its output read through a pipe and a 60 s wait for it to exit once the
//! pipe is closed. Two differences from Java, both about not hanging: the read itself is also bounded (a 15 minute
//! watchdog, [`READ_LIMIT`]), and the output is capped at the longest accepted recording instead of growing without
//! limit before the length check.

use super::{log_mel::SAMPLE_RATE, resampler, wav};
use crate::javamath::io_err;
use jllm_base::Result;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// The demuxers an upload may use (ffmpeg's names).
pub const DEMUXERS: &str = "wav,w64,aiff,au,caf,mp3,flac,ogg,aac,ac3,eac3,amr,asf,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mpegts,mpeg,avi,wv,ape,tta,s16le,mp2";

/// Highest sample rate of a WAV / AIFF / AU upload accepted (48 times 16 kHz; DXD and DSD-as-PCM rates fit).
const MAX_SAMPLE_RATE: i32 = 768_000;
/// How long ffmpeg may take to exit once its output is closed (Java: `waitFor(60, SECONDS)`).
const EXIT_WAIT: Duration = Duration::from_secs(60);
/// A hard stop for the whole read (not in Java, which waits for ever on a hung ffmpeg).
const READ_LIMIT: Duration = Duration::from_secs(15 * 60);

/// Decodes uploads to 16 kHz mono and holds the `audio.ffmpeg` / `audio.max-seconds` settings.
#[derive(Debug, Clone)]
pub struct AudioDecoder {
    ffmpeg: Option<PathBuf>,
    max_samples: i64, // samples at 16 kHz
}

impl AudioDecoder {
    /// `ffmpeg` is `"auto"`, `"off"` or a path to the executable; `max_seconds` the longest accepted recording
    /// (after decoding).
    pub fn new(ffmpeg: &str, max_seconds: f64) -> AudioDecoder {
        AudioDecoder { ffmpeg: resolve(ffmpeg), max_samples: (max_seconds * f64::from(SAMPLE_RATE)) as i64 }
    }

    pub fn defaults() -> AudioDecoder {
        AudioDecoder::new("auto", 4.0 * 3600.0)
    }

    pub fn has_ffmpeg(&self) -> bool {
        self.ffmpeg.is_some()
    }

    /// The ffmpeg executable in use, if any.
    pub fn ffmpeg_path(&self) -> Option<&Path> {
        self.ffmpeg.as_deref()
    }

    /// Longest accepted recording in seconds.
    pub fn max_seconds(&self) -> f64 {
        self.max_samples as f64 / f64::from(SAMPLE_RATE)
    }

    fn too_long(&self) -> jllm_base::Error {
        io_err(format!("audio longer than {} s", self.max_samples / i64::from(SAMPLE_RATE)))
    }

    /// The file as 16 kHz mono samples in [-1, 1].
    pub fn decode16k(&self, file: &[u8]) -> Result<Vec<f32>> {
        let out = if wav::recognizes(file) {
            let a = wav::read(file)?;
            // not in Java: the resampler's filter table grows with the rate (a 2^31-1 Hz header is over 100 GB, an
            // OutOfMemoryError in Java but an abort of the whole process here)
            if a.sample_rate > MAX_SAMPLE_RATE {
                return Err(io_err(format!("sample rate {} Hz is above the limit of {MAX_SAMPLE_RATE} Hz", a.sample_rate)));
            }
            if a.length() as i64 > self.max_samples * i64::from(a.sample_rate) / i64::from(SAMPLE_RATE) {
                return Err(self.too_long());
            }
            resampler::resample(&a.mono(), a.sample_rate, SAMPLE_RATE)
        } else if let Some(ff) = &self.ffmpeg {
            self.via_ffmpeg(ff, file)?
        } else {
            return Err(io_err(
                "unsupported audio format: only WAV, AIFF and AU are decoded without ffmpeg (install ffmpeg, or send WAV; the web console converts in the browser)",
            ));
        };
        if out.len() as i64 > self.max_samples {
            return Err(self.too_long());
        }
        Ok(out)
    }

    fn via_ffmpeg(&self, ffmpeg: &Path, file: &[u8]) -> Result<Vec<f32>> {
        let mut tmp = tempfile::Builder::new().prefix("jllm-audio-").suffix(".bin").tempfile().map_err(jllm_base::Error::Io)?;
        std::io::Write::write_all(&mut tmp, file)?;
        // an upload is untrusted: only plain files, and only the audio / media containers, never a playlist or a
        // network-reaching demuxer (concat, hls, sdp ...) that could read other files or addresses
        let args: Vec<String> = [
            "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file,pipe", "-format_whitelist", DEMUXERS, "-i",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .chain([
            tmp.path().to_string_lossy().into_owned(),
            "-vn".into(),
            "-f".into(),
            "f32le".into(),
            "-acodec".into(),
            "pcm_f32le".into(),
            "-ac".into(),
            "1".into(),
            "-ar".into(),
            SAMPLE_RATE.to_string(),
            "pipe:1".into(),
        ])
        .collect();
        let cap = (self.max_samples.max(0) as usize).saturating_add(1).saturating_mul(4);
        let run = run_ffmpeg(ffmpeg, &args, cap)?;
        if run.truncated {
            return Err(self.too_long());
        }
        if run.exit != 0 || run.stdout.is_empty() {
            return Err(io_err(format!("ffmpeg could not decode the file (exit {})", run.exit)));
        }
        Ok(run.stdout.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}

fn is_executable(p: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::metadata(p).map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0).unwrap_or(false)
}

fn resolve(spec: &str) -> Option<PathBuf> {
    if spec.is_empty() || spec.eq_ignore_ascii_case("off") || spec.eq_ignore_ascii_case("false") {
        return None;
    }
    if !spec.eq_ignore_ascii_case("auto") {
        let p = PathBuf::from(spec);
        return is_executable(&p).then_some(p);
    }
    if let Some(path) = std::env::var_os("PATH") {
        for d in std::env::split_paths(&path) {
            if d.as_os_str().is_empty() {
                continue; // Java would look in the working directory; not an upload-facing default
            }
            let p = d.join("ffmpeg");
            if is_executable(&p) {
                return Some(p);
            }
        }
    }
    ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"].iter().map(PathBuf::from).find(|p| is_executable(p))
}

/// What a finished ffmpeg run left.
pub(crate) struct FfmpegRun {
    pub stdout: Vec<u8>,
    /// The exit status code (-1 when killed by a signal).
    pub exit: i32,
    /// The output reached `cap` bytes and ffmpeg was stopped.
    pub truncated: bool,
}

/// Runs `ffmpeg args...` with stdin closed and stderr discarded, collects at most `cap` bytes of stdout, and waits
/// for the exit (60 s after the output closed). A process that outlives its limits is killed.
pub(crate) fn run_ffmpeg(ffmpeg: &Path, args: &[String], cap: usize) -> Result<FfmpegRun> {
    let mut child = Command::new(ffmpeg).args(args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn()?;
    let mut stdout = child.stdout.take().expect("stdout is piped");
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        let r = (&mut stdout).take(cap as u64 + 1).read_to_end(&mut buf).map(|_| buf);
        let _ = tx.send(r);
    });
    let data = match rx.recv_timeout(READ_LIMIT) {
        Ok(Ok(d)) => d,
        Ok(Err(e)) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(e.into());
        }
        Err(_) => {
            let _ = child.kill();
            let _ = child.wait();
            return Err(io_err("ffmpeg timed out"));
        }
    };
    let truncated = data.len() > cap;
    if truncated {
        let _ = child.kill();
    }
    let deadline = Instant::now() + EXIT_WAIT;
    let status = loop {
        match child.try_wait()? {
            Some(s) => break s,
            None if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(io_err("ffmpeg timed out"));
            }
            None => std::thread::sleep(Duration::from_millis(5)),
        }
    };
    let mut stdout = data;
    stdout.truncate(cap);
    Ok(FfmpegRun { stdout, exit: status.code().unwrap_or(-1), truncated })
}
