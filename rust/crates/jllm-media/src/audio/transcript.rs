//! Port of `audio/Transcript.java`: a transcription (the text, its language and the timed segments) and its renderings
//! for the OpenAI audio API: `json`, `text`, `srt`, `vtt` and `verbose_json`. The bytes are those of the Java code: the
//! numbers go through Java's `Math.round` (ties up, toward +infinity), the JSON numbers through `Double.toString`
//! (`jllm_base::json`), and the timestamps through `String.format("%02d:...")`.

use jllm_base::{json, Error, Result, Value};

use super::languages;
use crate::javamath::round_f64;
use crate::javastr;

/// One segment: a run of text tokens with its times in seconds (from the start of the recording).
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub id: usize,
    /// Start of the 30-second window the segment came from, in 10 ms frames.
    pub seek: usize,
    pub start: f64,
    pub end: f64,
    pub text: String,
    /// The text token ids (without timestamps).
    pub tokens: Vec<i32>,
    pub temperature: f64,
    pub avg_logprob: f64,
    pub compression_ratio: f64,
    pub no_speech_prob: f64,
    pub words: Vec<Word>,
}

/// A word with its start and end in seconds (from word-level timestamps).
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

/// The whole transcription (`Transcript` record).
#[derive(Clone, Debug, PartialEq)]
pub struct Transcript {
    /// The language code ("en"); the detected one when none was requested.
    pub language: String,
    /// "transcribe" or "translate".
    pub task: String,
    /// Seconds of audio.
    pub duration: f64,
    pub text: String,
    pub segments: Vec<Segment>,
    /// The detection's probabilities of the most likely languages, most likely first; empty when the language was given.
    pub language_probs: Vec<(String, f64)>,
}

/// `Transcript.FORMATS`.
pub const FORMATS: [&str; 5] = ["json", "text", "srt", "vtt", "verbose_json"];

impl Transcript {
    /// The body for `response_format` (`None` is `json`). An unknown format is an argument error.
    pub fn render(&self, format: Option<&str>) -> Result<String> {
        Ok(match format.unwrap_or("json") {
            "json" => json::write(&Value::obj([("text", self.text.as_str())])),
            "text" => format!("{}\n", self.text),
            "srt" => self.srt(),
            "vtt" => self.vtt(),
            "verbose_json" => json::write(&self.verbose()),
            _ => {
                return Err(Error::invalid(format!(
                    "response_format must be one of [{}]",
                    FORMATS.join(", ")
                )));
            }
        })
    }

    /// `Transcript.contentType`.
    pub fn content_type(format: Option<&str>) -> &'static str {
        match format.unwrap_or("json") {
            "text" | "srt" | "vtt" => "text/plain; charset=utf-8",
            _ => "application/json",
        }
    }

    /// `Transcript.verbose()`: the `verbose_json` object, keys in Java's insertion order.
    pub fn verbose(&self) -> Value {
        let segs: Vec<Value> = self
            .segments
            .iter()
            .map(|s| {
                let mut seg = vec![
                    ("id", Value::Long(s.id as i64)),
                    ("seek", Value::Long(s.seek as i64)),
                    ("start", Value::Double(round(s.start))),
                    ("end", Value::Double(round(s.end))),
                    ("text", Value::Str(s.text.clone())),
                    ("tokens", Value::Array(s.tokens.iter().map(|&t| Value::Long(i64::from(t))).collect())),
                    ("temperature", Value::Double(s.temperature)),
                    ("avg_logprob", Value::Double(round(s.avg_logprob))),
                    ("compression_ratio", Value::Double(round(s.compression_ratio))),
                    ("no_speech_prob", Value::Double(round(s.no_speech_prob))),
                ];
                if !s.words.is_empty() {
                    seg.push(("words", word_list(&s.words)));
                }
                Value::obj(seg)
            })
            .collect();
        let mut m: Vec<(&str, Value)> = vec![
            ("task", Value::Str(self.task.clone())),
            (
                "language",
                Value::Str(languages::name(&self.language).unwrap_or(&self.language).to_string()),
            ),
            ("duration", Value::Double(round(self.duration))),
            ("text", Value::Str(self.text.clone())),
            ("segments", Value::Array(segs)),
        ];
        if !self.language_probs.is_empty() {
            m.push((
                "language_probabilities",
                Value::obj(self.language_probs.iter().map(|(k, p)| (k.clone(), Value::Double(*p)))),
            ));
        }
        // OpenAI's timestamp_granularities[]=word puts the words of every segment at the top level as well
        let all: Vec<Word> = self.segments.iter().flat_map(|s| s.words.iter().cloned()).collect();
        if !all.is_empty() {
            m.push(("words", word_list(&all)));
        }
        Value::obj(m)
    }

    /// `Transcript.srt()`: numbered cues with `HH:MM:SS,mmm` times.
    pub fn srt(&self) -> String {
        let mut sb = String::new();
        for (i, s) in self.segments.iter().enumerate() {
            sb.push_str(&format!(
                "{}\n{} --> {}\n{}\n\n",
                i + 1,
                stamp(s.start, ','),
                stamp(s.end, ','),
                javastr::strip(&s.text)
            ));
        }
        sb
    }

    /// `Transcript.vtt()`: a `WEBVTT` file with `HH:MM:SS.mmm` cues.
    pub fn vtt(&self) -> String {
        let mut sb = String::from("WEBVTT\n\n");
        for s in &self.segments {
            sb.push_str(&format!(
                "{} --> {}\n{}\n\n",
                stamp(s.start, '.'),
                stamp(s.end, '.'),
                javastr::strip(&s.text)
            ));
        }
        sb
    }
}

fn word_list(words: &[Word]) -> Value {
    Value::Array(
        words
            .iter()
            .map(|w| {
                Value::obj([
                    ("word", Value::Str(javastr::strip(&w.word).to_string())),
                    ("start", Value::Double(round(w.start))),
                    ("end", Value::Double(round(w.end))),
                ])
            })
            .collect(),
    )
}

/// `Transcript.round`: five decimals, `Math.round(v * 100000) / 100000`.
fn round(v: f64) -> f64 {
    round_f64(v * 100_000.0) as f64 / 100_000.0
}

/// `Transcript.stamp(seconds, sep)`: `HH:MM:SS<sep>mmm` from `Math.round(seconds * 1000)`. Hours have at least two
/// digits and more when needed; a negative input prints the way Java's formatter does.
pub(crate) fn stamp(seconds: f64, sep: char) -> String {
    let mut ms = round_f64(seconds * 1000.0);
    let h = ms / 3_600_000;
    ms %= 3_600_000;
    let m = ms / 60_000;
    ms %= 60_000;
    format!(
        "{}:{}:{}{}{}",
        javastr::zero_pad(h, 2),
        javastr::zero_pad(m, 2),
        javastr::zero_pad(ms / 1000, 2),
        sep,
        javastr::zero_pad(ms % 1000, 3)
    )
}
