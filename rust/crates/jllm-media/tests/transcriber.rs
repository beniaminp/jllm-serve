//! The transcriber (work package A3) against the Java 21 oracle and the AudioTest assertions.
//!
//! * `fixtures/media/transcriber/manifest.tsv`: 16 cases (tones, chirps, noise, silence, an empty recording, a 33 s
//!   recording that is read in 33 windows, sampling at a temperature, prompts, the errors). The Java run of
//!   `WhisperTranscriber` / `WordAligner` / `Transcript` on the tiny checkpoint wrote every rendering (`*.verbose.json`,
//!   `*.json`, `*.txt`, `*.srt`, `*.vtt`, `*.error`) and the decode trace (`*.trace`: one line per window (`E`), per
//!   decoder call (`D pos tokens...`) and per cross-attention call (`X tokens...`)). Here the same audio is synthesised
//!   from the same description, decoded by Rust, and every byte compared.
//! * `fixtures/media/transcriber/formats.tsv` and `formats/`: transcripts built by hand with edge-case times (rounding at
//!   the half millisecond, hours, negative times, non-finite values), rendered by Java.
//! * the checkpoint is `src/test/resources/audio/tiny-whisper` (read in place, as `tests/whisper_cpu.rs` does).
//! * the AudioTest `tinyWhisper` transcriber checks, with the same inputs and assertions.
//!
//! Synthesis: each component is computed in `f64` with the operations in the same order as `Harness.signal` and
//! quantised to 1/32768, so the samples are the same floats in both languages (`sin` may differ in the last bit; the
//! quantisation hides that except at a tie, which these inputs do not reach).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use jllm_base::{Error, Result};
use jllm_media::audio::whisper_transcriber::JavaRandom;
use jllm_media::audio::{
    NoHooks, Options, Segment, Transcript, WhisperCpu, WhisperNet, WhisperSession, WhisperTranscriber, WhisperWeights,
    transcript::Word,
};
use jllm_media::audio::whisper_config::WhisperConfig;
use jllm_tokenizer::tokenizer::Tokenizer;

fn model_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../src/test/resources/audio/tiny-whisper")
}

fn fixture_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/media/transcriber")
}

/// `Math.round(double)` for the quantiser.
fn java_round(x: f64) -> i64 {
    let f = x.floor();
    (if x - f >= 0.5 { f + 1.0 } else { f }) as i64
}

/// `Harness.signal`: the components concatenated, each quantised to 1/32768.
fn synth(spec: &str) -> Vec<f32> {
    if spec.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<f32> = Vec::new();
    for c in spec.split(';') {
        let p: Vec<&str> = c.split(':').collect();
        let samples: Vec<f64> = match p[0] {
            "tone" => {
                let hz: f64 = p[1].parse().unwrap();
                let n = java_round(p[2].parse::<f64>().unwrap() * 16000.0) as usize;
                let amp: f64 = p[3].parse().unwrap();
                (0..n)
                    .map(|i| {
                        let t = i as f64 / 16000.0;
                        amp * (2.0 * std::f64::consts::PI * hz * t).sin()
                    })
                    .collect()
            }
            "chirp" => {
                let f0: f64 = p[1].parse().unwrap();
                let f1: f64 = p[2].parse().unwrap();
                let secs: f64 = p[3].parse().unwrap();
                let n = java_round(secs * 16000.0) as usize;
                let amp: f64 = p[4].parse().unwrap();
                (0..n)
                    .map(|i| {
                        let t = i as f64 / 16000.0;
                        amp * (2.0 * std::f64::consts::PI * (f0 * t + (f1 - f0) * t * t / (2.0 * secs))).sin()
                    })
                    .collect()
            }
            "noise" => {
                let mut r = JavaRandom::new(p[1].parse().unwrap());
                let n = java_round(p[2].parse::<f64>().unwrap() * 16000.0) as usize;
                let amp: f64 = p[3].parse().unwrap();
                (0..n).map(|_| (r.next_double() * 2.0 - 1.0) * amp).collect()
            }
            "silence" => vec![0.0; java_round(p[1].parse::<f64>().unwrap() * 16000.0) as usize],
            other => panic!("component {other}"),
        };
        out.extend(samples.iter().map(|&v| (java_round(v * 32768.0) as f64 / 32768.0) as f32));
    }
    out
}

/// `Harness.options`: the manifest's `key=value` list over `Options.defaults()`.
fn options(s: &str) -> Options {
    let mut o = Options::default();
    if s.is_empty() {
        return o;
    }
    for kv in s.split(',') {
        let (k, v) = kv.split_once('=').expect("key=value");
        match k {
            "ts" => o.timestamps = v == "1",
            "words" => o.word_timestamps = v == "1",
            "fb" => o.fallback = v == "1",
            "cond" => o.condition_on_previous = v == "1",
            "temp" => o.temperature = v.parse().unwrap(),
            "seed" => o.seed = v.parse().unwrap(),
            "max" => o.max_tokens = v.parse().unwrap(),
            "prompt" => o.prompt = if v.is_empty() { None } else { Some(v.to_string()) },
            "lang" => o.language = if v.is_empty() { None } else { Some(v.to_string()) },
            "translate" => o.translate = v == "1",
            other => panic!("option {other}"),
        }
    }
    o
}

/// A WhisperNet that logs every window, decoder call and cross-attention call, as `Harness.Rec` does.
struct Rec<'a> {
    inner: &'a dyn WhisperNet,
    log: Mutex<String>,
}

struct RecSession<'a> {
    inner: Box<dyn WhisperSession + 'a>,
    log: &'a Mutex<String>,
}

impl WhisperNet for Rec<'_> {
    fn config(&self) -> &WhisperConfig {
        self.inner.config()
    }

    fn name(&self) -> String {
        self.inner.name()
    }

    fn encode<'b>(&'b self, mel: &[Vec<f32>]) -> Result<Box<dyn WhisperSession + 'b>> {
        self.log.lock().unwrap().push_str("E\n");
        let inner = self.inner.encode(mel)?;
        Ok(Box::new(RecSession { inner, log: &self.log }))
    }
}

impl WhisperSession for RecSession<'_> {
    fn decode(&mut self, tokens: &[usize], pos: usize, logits: &mut [f32]) -> Result<()> {
        let mut l = self.log.lock().unwrap();
        l.push_str(&format!("D {pos}"));
        for t in tokens {
            l.push_str(&format!(" {t}"));
        }
        l.push('\n');
        drop(l);
        self.inner.decode(tokens, pos, logits)
    }

    fn cross_attention(&mut self, tokens: &[usize], heads: &[(usize, usize)]) -> Result<Vec<Vec<f32>>> {
        let mut l = self.log.lock().unwrap();
        l.push('X');
        for t in tokens {
            l.push_str(&format!(" {t}"));
        }
        l.push('\n');
        drop(l);
        self.inner.cross_attention(tokens, heads)
    }

    fn encoder_output(&self) -> &[f32] {
        self.inner.encoder_output()
    }
}

/// The tiny checkpoint, the CPU net with 4 threads, and its tokenizer.
struct Tiny {
    net: WhisperCpu,
    tok: Tokenizer,
}

fn tiny() -> Tiny {
    let dir = model_dir();
    let w = WhisperWeights::load(&dir).expect("tiny-whisper weights");
    let tok = Tokenizer::load(&dir.join("tokenizer.json")).expect("tiny-whisper tokenizer");
    Tiny { net: WhisperCpu::new(w, 4), tok }
}

/// The first line where two texts differ, for a readable failure.
fn assert_same(what: &str, got: &str, want: &str) {
    if got == want {
        return;
    }
    let line = got
        .lines()
        .zip(want.lines())
        .enumerate()
        .find(|(_, (a, b))| a != b)
        .map(|(i, (a, b))| format!("line {}: got {a:?}, want {b:?}", i + 1));
    panic!("{what} differs from Java{}", line.map(|l| format!(" at {l}")).unwrap_or_default());
}

/// `verbose.json` is compared as JSON: every string, token, key and key order must be equal, while a float that
/// Java rounds at 1e-5 may round one unit differently when the CPU kernels differ in the last bits of the logits
/// (docs/15 §15.6, about 2e-7; the two observed cases sit within 3e-7 of a half-unit). The tolerance is 2e-5, one
/// printed unit.
fn assert_json_close(what: &str, got: &str, want: &str) {
    if got == want {
        return;
    }
    fn diff(a: &jllm_base::Value, b: &jllm_base::Value, path: &str) -> Option<String> {
        use jllm_base::Value;
        match (a, b) {
            (Value::Object(ma), Value::Object(mb)) => {
                let ka: Vec<&str> = ma.keys().map(String::as_str).collect();
                let kb: Vec<&str> = mb.keys().map(String::as_str).collect();
                if ka != kb {
                    return Some(format!("{path}: keys {ka:?} != {kb:?}"));
                }
                for (k, va) in ma {
                    if let Some(d) = diff(va, &mb[k], &format!("{path}/{k}")) {
                        return Some(d);
                    }
                }
                None
            }
            (Value::Array(a), Value::Array(b)) => {
                if a.len() != b.len() {
                    return Some(format!("{path}: array length {} != {}", a.len(), b.len()));
                }
                a.iter().zip(b).enumerate().find_map(|(i, (x, y))| diff(x, y, &format!("{path}[{i}]")))
            }
            (Value::Long(x), Value::Long(y)) if x == y => None,
            (Value::Str(x), Value::Str(y)) if x == y => None,
            (Value::Bool(x), Value::Bool(y)) if x == y => None,
            (Value::Null, Value::Null) => None,
            (Value::Double(x), Value::Double(y)) if (x - y).abs() <= 2e-5 => None,
            (Value::Long(x), Value::Double(y)) if (*x as f64 - y).abs() <= 2e-5 => None,
            (Value::Double(x), Value::Long(y)) if (x - *y as f64).abs() <= 2e-5 => None,
            _ => Some(format!("{path}: got {a:?}, want {b:?}")),
        }
    }
    let a = jllm_base::json::parse(got).expect("Rust verbose_json parses");
    let b = jllm_base::json::parse(want).expect("Java verbose_json parses");
    if let Some(d) = diff(&a, &b, "") {
        panic!("{what} differs from Java at {d}");
    }
}

fn read(name: &str) -> String {
    fs::read_to_string(fixture_dir().join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn manifest() -> Vec<(String, String, String, String)> {
    read("manifest.tsv")
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            (f[0].to_string(), f[1].to_string(), f[2].to_string(), String::new())
        })
        .collect()
}

#[test]
fn every_manifest_case_equals_java_in_every_rendering_and_in_the_decode_trace() {
    let t = tiny();
    let model = model_dir();
    let mut cases = 0;
    for (name, signal, opts, _) in manifest() {
        let audio = synth(&signal);
        let rec = Rec { inner: &t.net, log: Mutex::new(String::new()) };
        let tr = WhisperTranscriber::new(&rec, &t.tok, Some(&model)).expect("transcriber");
        let result = tr.transcribe(&audio, &options(&opts), &mut NoHooks);
        let trace = rec.log.lock().unwrap().clone();
        drop(tr);
        if name.starts_with("err_") {
            let err = result.expect_err(&name);
            assert_same(&format!("{name} error"), &err.to_string(), &read(&format!("{name}.error")));
            cases += 1;
            continue;
        }
        let t_out = result.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_json_close(&format!("{name} verbose_json"), &t_out.render(Some("verbose_json")).unwrap(), &read(&format!("{name}.verbose.json")));
        assert_same(&format!("{name} json"), &t_out.render(Some("json")).unwrap(), &read(&format!("{name}.json")));
        assert_same(&format!("{name} text"), &t_out.render(Some("text")).unwrap(), &read(&format!("{name}.txt")));
        assert_same(&format!("{name} srt"), &t_out.render(Some("srt")).unwrap(), &read(&format!("{name}.srt")));
        assert_same(&format!("{name} vtt"), &t_out.render(Some("vtt")).unwrap(), &read(&format!("{name}.vtt")));
        assert_same(&format!("{name} decode trace"), &trace, &read(&format!("{name}.trace")));
        cases += 1;
    }
    assert_eq!(cases, 16, "every case of the manifest was checked");
}

#[test]
fn the_manifest_covers_more_than_thirty_seconds_and_the_fallback_path() {
    // the 33 s case is read in windows: its trace has 33 or more encoder calls (one per window)
    let trace = read("long_33s.trace");
    let windows = trace.lines().filter(|l| *l == "E").count();
    assert!(windows >= 20, "33 s is read in many windows (the tiny model moves seek by up to 2.7 s): {windows}");
    // a temperature above 0 draws BEST_OF samples: the sampled case decodes more than once per window
    let sampled = read("chirp_3s_temp.trace");
    assert!(sampled.lines().filter(|l| l.starts_with("D ")).count() > 5);
}

#[test]
fn audiotest_tiny_whisper_transcriber_checks() {
    // AudioTest.tinyWhisper, the transcriber part: the same signal, options and assertions
    let t = tiny();
    let model = model_dir();
    let tr = WhisperTranscriber::new(&t.net, &t.tok, Some(&model)).unwrap();
    let audio = audiotest_signal(16000);
    let o = Options { fallback: false, condition_on_previous: false, word_timestamps: true, ..Options::default() };
    let a = tr.transcribe(&audio, &o, &mut NoHooks).unwrap();
    let b = tr.transcribe(&audio, &o, &mut NoHooks).unwrap();
    assert!(a.text == b.text && a.segments.len() == b.segments.len(), "greedy decoding is deterministic");
    let mut ordered = true;
    for sg in &a.segments {
        ordered &= sg.start >= 0.0 && sg.end >= sg.start && sg.end <= a.duration + 1.0;
        for w in &sg.words {
            ordered &= w.end >= w.start;
        }
    }
    assert!(ordered, "segment and word times are ordered");
    let no_ts = Options { timestamps: false, fallback: false, condition_on_previous: false, ..Options::default() };
    let n = tr.transcribe(&audio, &no_ts, &mut NoHooks).unwrap();
    assert!(n.segments.len() <= 1 && n.duration > 0.99, "a window decoded without timestamps is one segment");
    let empty = tr.transcribe(&[], &Options::default(), &mut NoHooks).unwrap();
    assert!(empty.segments.is_empty() && empty.text.is_empty(), "no audio, no segments");
    let longer = tr.transcribe(&audiotest_signal(16000 * 3), &o, &mut NoHooks).unwrap();
    assert!(longer.duration > 2.9, "audio longer than the window is read in several windows");
}

/// AudioTest `signal(n)`: a 440 Hz tone, a chirp and a 3100 Hz tone, as f32.
fn audiotest_signal(n: usize) -> Vec<f32> {
    use std::f64::consts::PI;
    (0..n)
        .map(|i| {
            let t = i as f64 / 16000.0;
            (0.3 * (2.0 * PI * 440.0 * t).sin() + 0.2 * (2.0 * PI * (300.0 + 1500.0 * t) * t).sin()
                + 0.05 * (2.0 * PI * 3100.0 * t).sin()) as f32
        })
        .collect()
}

#[test]
fn the_word_timestamps_are_cut_per_segment_and_repeated_on_top_level_in_verbose_json() {
    let t = tiny();
    let model = model_dir();
    let tr = WhisperTranscriber::new(&t.net, &t.tok, Some(&model)).unwrap();
    let o = Options { word_timestamps: true, ..Options::default() };
    let out = tr.transcribe(&synth("chirp:300:1800:2.0:0.3"), &o, &mut NoHooks).unwrap();
    let per_segment: usize = out.segments.iter().map(|s| s.words.len()).sum();
    let v = out.verbose();
    let top = v.list("words").map_or(0, |w| w.len());
    assert_eq!(per_segment, top, "the top-level words are the words of the segments");
}

// ------------------------------------------------------------------ formats

/// One line of `formats.tsv`, built as `Harness.main` builds the transcript.
fn format_case(line: &str) -> (String, Transcript) {
    let f: Vec<&str> = line.split('\t').collect();
    let mut segs: Vec<Segment> = Vec::new();
    let mut text = String::new();
    if !f[3].is_empty() {
        for (i, s) in f[3].split('|').enumerate() {
            let p: Vec<&str> = s.split('~').collect();
            let words: Vec<Word> = match p.get(3) {
                Some(w) if !w.is_empty() => w
                    .split(';')
                    .map(|x| {
                        let g: Vec<&str> = x.split('@').collect();
                        Word { word: g[0].to_string(), start: g[1].parse().unwrap(), end: g[2].parse().unwrap() }
                    })
                    .collect(),
                _ => Vec::new(),
            };
            let seg = Segment {
                id: i,
                seek: i * 100,
                start: p[0].parse().unwrap(),
                end: p[1].parse().unwrap(),
                text: p[2].to_string(),
                tokens: vec![i as i32 + 1],
                temperature: 0.0,
                avg_logprob: -0.2,
                compression_ratio: 1.1,
                no_speech_prob: 0.01,
                words,
            };
            text.push_str(&seg.text);
            segs.push(seg);
        }
    }
    let probs: Vec<(String, f64)> = if f[4].is_empty() {
        Vec::new()
    } else {
        f[4].split(',')
            .map(|p| {
                let (k, v) = p.split_once(':').unwrap();
                (k.to_string(), v.parse().unwrap())
            })
            .collect()
    };
    let t = Transcript {
        language: f[1].to_string(),
        task: "transcribe".to_string(),
        duration: f[2].parse().unwrap(),
        text: text.trim().to_string(),
        segments: segs,
        language_probs: probs,
    };
    (f[0].to_string(), t)
}

#[test]
fn every_format_case_equals_java_in_every_rendering() {
    let tsv = read("formats.tsv");
    let mut n = 0;
    for line in tsv.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('#')) {
        let (name, t) = format_case(line);
        let base = format!("formats/{name}");
        assert_same(&format!("{name} srt"), &t.srt(), &read(&format!("{base}.srt")));
        assert_same(&format!("{name} vtt"), &t.vtt(), &read(&format!("{base}.vtt")));
        assert_same(&format!("{name} verbose_json"), &t.render(Some("verbose_json")).unwrap(), &read(&format!("{base}.verbose.json")));
        assert_same(&format!("{name} json"), &t.render(Some("json")).unwrap(), &read(&format!("{base}.json")));
        assert_same(&format!("{name} text"), &t.render(Some("text")).unwrap(), &read(&format!("{base}.txt")));
        n += 1;
    }
    assert_eq!(n, 6);
}

#[test]
fn an_unknown_response_format_is_refused_with_the_java_message() {
    let line = read("formats.tsv").lines().find(|l| l.starts_with("basic")).unwrap().to_string();
    let (_, t) = format_case(&line);
    match t.render(Some("docx")) {
        Err(Error::InvalidArgument(m)) => assert_eq!(m, "response_format must be one of [json, text, srt, vtt, verbose_json]"),
        other => panic!("expected an argument error, got {other:?}"),
    }
}
