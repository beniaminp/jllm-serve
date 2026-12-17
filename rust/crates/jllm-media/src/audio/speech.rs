//! Port of `audio/Speech.java` and `audio/SpeechModel.java`: the text-to-speech model seam (`SpeechModel`,
//! `Options`) and text-to-speech for texts of any length: sentence-sized pieces, joined with short pauses, then the
//! speed change.

#![forbid(unsafe_code)]
#![allow(clippy::needless_range_loop)]

use jllm_base::{Error, Result};

use super::time_stretch::stretch;
use super::wav;
use super::whisper_transcriber::Cancelled;
use crate::javastr;

/// `SpeechModel.Options`: speed 0.25..4, sampling temperature, seed (-1 random), max codec frames (0 = model limit).
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechOptions {
    pub speed: f64,
    pub temperature: f64,
    pub seed: i64,
    pub max_frames: i32,
}

impl Default for SpeechOptions {
    /// `SpeechModel.Options.defaults()`.
    fn default() -> SpeechOptions {
        SpeechOptions { speed: 1.0, temperature: 0.1, seed: -1, max_frames: 0 }
    }
}

impl SpeechOptions {
    pub fn with_speed(mut self, speed: f64) -> SpeechOptions {
        self.speed = speed;
        self
    }

    pub fn with_temperature(mut self, temperature: f64) -> SpeechOptions {
        self.temperature = temperature;
        self
    }

    pub fn with_seed(mut self, seed: i64) -> SpeechOptions {
        self.seed = seed;
        self
    }

    pub fn with_max_frames(mut self, max_frames: i32) -> SpeechOptions {
        self.max_frames = max_frames;
        self
    }
}

/// Cancellation and progress callbacks (the Java `Options` lambdas `cancelled` and `progress`).
pub trait SpeechHooks {
    /// Polled between tokens and pieces; `true` stops with [`Cancelled`].
    fn cancelled(&self) -> bool {
        false
    }
    /// Receives the number of codec frames generated so far.
    fn progress(&mut self, _frames: i32) {}
}

/// Hooks that never cancel and ignore progress.
pub struct NoSpeechHooks;

impl SpeechHooks for NoSpeechHooks {}

/// A text-to-speech model (`SpeechModel`).
pub trait SpeechModel: Send + Sync {
    /// Output sample rate in Hz (24000 for OuteTTS / WavTokenizer).
    fn sample_rate(&self) -> i32;
    /// The voices `synthesize` accepts.
    fn voices(&self) -> Vec<String>;
    /// A description for the UI: model family, codec, device.
    fn describe(&self) -> String;
    /// Speech for `text` in `voice` (`None`: the default voice) as mono samples in [-1, 1] at [`Self::sample_rate`].
    fn synthesize(&self, text: &str, voice: Option<&str>, o: &SpeechOptions, hooks: &mut dyn SpeechHooks) -> Result<Vec<f32>>;
}

/// About this many characters per piece: the models are trained on utterances of a few seconds to a few tens of seconds.
const PIECE_CHARS: usize = 220;

/// `Speech.synthesizeLong`: total speech for `text`, split into sentence-sized pieces joined with 250 ms of silence,
/// then stretched to `o.speed`.
pub fn synthesize_long(
    model: &dyn SpeechModel,
    text: &str,
    voice: Option<&str>,
    o: &SpeechOptions,
    max_chars: usize,
    hooks: &mut dyn SpeechHooks,
) -> Result<Vec<f32>> {
    let len = text.encode_utf16().count();
    if len > max_chars {
        return Err(Error::invalid(format!(
            "input is {len} characters; at most {max_chars} per request (audio.tts.max-chars)"
        )));
    }
    let pieces = split(text, PIECE_CHARS);
    let mut parts: Vec<Vec<f32>> = Vec::new();
    let plain = o.clone().with_speed(1.0);
    let pause = model.sample_rate() * 25 / 100; // 250 ms between sentences
    let pause = pause.max(0) as usize;
    for (i, piece) in pieces.iter().enumerate() {
        if hooks.cancelled() {
            return Err(Error::other(Cancelled));
        }
        let p = model.synthesize(piece, voice, &plain, hooks)?;
        parts.push(p);
        if i + 1 < pieces.len() {
            parts.push(vec![0f32; pause]);
        }
    }
    let pcm = wav::concat(&parts);
    Ok(stretch(&pcm, model.sample_rate(), o.speed))
}

/// `Speech.trimSilence`: cuts the silence around speech. Windows of 10 ms whose RMS is below 8 % of the loudest
/// window's (and 0.003) are silence; 0.12 s before the first speech window and 0.2 s after the last stay, with a 5 ms
/// fade at both ends.
pub fn trim_silence(pcm: &[f32], rate: i32) -> Vec<f32> {
    let w = (rate / 100).max(1) as usize;
    let n = pcm.len() / w;
    if n < 4 {
        return pcm.to_vec();
    }
    let mut rms = vec![0f64; n];
    let mut max = 0f64;
    for i in 0..n {
        let mut s = 0f64;
        for j in 0..w {
            let v = pcm[i * w + j];
            s += f64::from(v) * f64::from(v);
        }
        rms[i] = (s / w as f64).sqrt();
        max = max.max(rms[i]);
    }
    let thr = 0.003f64.max(0.08 * max);
    let mut first: isize = -1;
    let mut last: isize = -1;
    for i in 0..n {
        if rms[i] >= thr {
            if first < 0 {
                first = i as isize;
            }
            last = i as isize;
        }
    }
    if first < 0 {
        return pcm.to_vec();
    }
    let start = ((first - 12) * w as isize).max(0) as usize;
    let end = (((last + 1 + 20) as usize) * w).min(pcm.len());
    let mut out = pcm[start..end].to_vec();
    let fade = (out.len() / 2).min((rate / 200).max(0) as usize);
    if fade > 0 {
        for i in 0..fade {
            let g = i as f32 / fade as f32;
            out[i] *= g;
            let k = out.len() - 1 - i;
            out[k] *= g;
        }
    }
    out
}

/// `Speech.split`: splits at sentence ends, then at commas and spaces, into pieces of at most `max` characters.
pub fn split(text: &str, max: usize) -> Vec<String> {
    let stripped = javastr::strip(text);
    // Java: .replaceAll("\\s+", " ") with the default (ASCII) \s: space, tab, LF, VT, FF, CR
    let t: String = {
        let mut s = String::new();
        let mut ws = false;
        for c in stripped.chars() {
            if matches!(c, ' ' | '\t' | '\n' | '\u{0B}' | '\u{0C}' | '\r') {
                if !ws {
                    s.push(' ');
                    ws = true;
                }
            } else {
                s.push(c);
                ws = false;
            }
        }
        s
    };
    let chars: Vec<char> = t.chars().collect();
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut i = 0usize;
    let n = chars.len();
    while i < n {
        let mut end = i;
        while end < n {
            let c = chars[end];
            end += 1;
            if matches!(c, '.' | '!' | '?' | '。' | '！' | '？' | '\n') && (end >= n || chars[end] == ' ') {
                break;
            }
        }
        let raw: String = chars[i..end].iter().collect();
        let sentence = javastr::strip(&raw).to_string();
        i = end;
        if sentence.is_empty() {
            continue;
        }
        let slen = sentence.chars().count();
        if slen > max {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            split_long(&sentence, max, &mut out);
        } else if cur.chars().count() + 1 + slen > max && !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
            cur.push_str(&sentence);
        } else {
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(&sentence);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    if out.is_empty() {
        out.push(t);
    }
    out
}

fn split_long(s: &str, max: usize, out: &mut Vec<String>) {
    let mut rest: Vec<char> = s.chars().collect();
    while rest.len() > max {
        let mut cut = last_index_before(&rest, ",;:", max);
        if cut < (max / 3) as isize {
            // Java lastIndexOf(' ', max) searches up to index max inclusive
            cut = rest
                .iter()
                .take(max + 1)
                .enumerate()
                .rev()
                .find(|(_, c)| **c == ' ')
                .map(|(i, _)| i as isize)
                .unwrap_or(-1);
        }
        let mut cut_usize = if cut <= 0 { max } else { cut as usize };
        if cut_usize > rest.len() {
            cut_usize = rest.len();
        }
        let take = cut_usize
            + if cut_usize < rest.len() && matches!(rest[cut_usize], ',' | ';' | ':') { 1 } else { 0 };
        let piece: String = rest[..rest.len().min(take)].iter().collect();
        out.push(javastr::strip(&piece).to_string());
        let next = (cut_usize + 1).min(rest.len());
        let tail: String = rest[next..].iter().collect();
        rest = javastr::strip(&tail).chars().collect();
    }
    if !rest.is_empty() {
        out.push(rest.iter().collect());
    }
}

fn last_index_before(chars: &[char], set: &str, limit: usize) -> isize {
    let mut best: isize = -1;
    for (i, &c) in chars.iter().take(limit.min(chars.len())).enumerate() {
        if set.contains(c) {
            best = i as isize;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_is_trimmed_with_margins_and_fades() {
        let rate = 24000i32;
        let mut padded = vec![0f32; rate as usize * 3];
        for i in 0..480 {
            padded[i] = 0.007f32 * (1.0 - i as f32 / 480.0);
        }
        for i in rate as usize * 3 / 2..rate as usize * 5 / 2 {
            padded[i] = (0.3 * (2.0 * std::f64::consts::PI * 300.0 * i as f64 / rate as f64).sin()) as f32;
        }
        let trimmed = trim_silence(&padded, rate);
        let want = rate as usize + rate as usize * 32 / 100;
        assert!((trimmed.len() as isize - want as isize).abs() <= rate as isize / 50, "len {}", trimmed.len());
        assert!(trimmed[0].abs() < 1e-6);
    }

    #[test]
    fn long_text_is_split_into_pieces() {
        let text = format!("First sentence. Second one is here! Third? {}", "word ".repeat(100));
        let pieces = split(&text, 60);
        assert!(pieces.iter().all(|p| p.chars().count() <= 60), "{pieces:?}");
        assert!(pieces.len() > 3, "{} pieces", pieces.len());
    }
}
