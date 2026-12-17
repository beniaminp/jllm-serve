//! The API-level audio types and settings (work package A5) without the HTTP layer:
//!
//! * the `AudioTest` `api()` speech cases with the fake `Tone` model (`AudioApi.speech`);
//! * the `AudioTest` transcription cases on the tiny Whisper (`AudioApi.transcribe`, `transcribeStream`, model
//!   resolution and `AudioModels`), and `AudioSettings` defaults and validation;
//! * `AudioModels.detect` / `resolve` / `load` / `unload` and `AudioApi.modelObjects`.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use jllm_base::{Value, json};
use jllm_media::audio::audio_api::{self, Reply, WhisperDefaults};
use jllm_media::audio::audio_cli;
use jllm_media::audio::audio_models::{AudioModels, Kind};
use jllm_media::audio::audio_settings::AudioSettings;
use jllm_media::audio::speech::{SpeechHooks, SpeechModel, SpeechOptions};
use jllm_media::audio::{AudioDecoder, WhisperModel, encoder, wav};
use jllm_model::hub::HuggingFaceHub;

fn tiny_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../src/test/resources/audio/tiny-whisper")
}

/// A fake speech model: a tone whose length is 50 ms per character (`AudioTest.Tone`).
struct Tone;

impl SpeechModel for Tone {
    fn sample_rate(&self) -> i32 {
        24000
    }
    fn voices(&self) -> Vec<String> {
        vec!["a".into(), "b".into()]
    }
    fn describe(&self) -> String {
        "tone".into()
    }
    fn synthesize(
        &self,
        text: &str,
        voice: Option<&str>,
        _o: &SpeechOptions,
        _hooks: &mut dyn SpeechHooks,
    ) -> jllm_base::Result<Vec<f32>> {
        let n = text.chars().count() * 1200;
        let hz = if voice.is_none() { 300.0 } else { 500.0 };
        Ok((0..n)
            .map(|i| (0.3 * (2.0 * std::f64::consts::PI * hz * i as f64 / 24000.0).sin()) as f32)
            .collect())
    }
}

fn body(text: &str) -> Value {
    json::parse(text).expect("JSON body")
}

fn body_text(r: &Reply) -> String {
    String::from_utf8(r.body.clone()).expect("UTF-8 body")
}

#[test]
fn audiotest_speech_api_cases() {
    let dec = AudioDecoder::new("off", 600.0);
    let tone = Tone;
    let r = audio_api::speech(
        &tone,
        &dec,
        &body(r#"{"input":"hello","voice":"a"}"#),
        4096,
        &|| false,
    );
    assert_eq!(r.status, 200);
    assert_eq!(r.content_type, "audio/wav");
    assert_eq!(wav::read(&r.body).unwrap().length(), 6000, "speech: wav of the model's audio");
    let r = audio_api::speech(
        &tone,
        &dec,
        &body(r#"{"input":"hello","response_format":"pcm"}"#),
        4096,
        &|| false,
    );
    assert_eq!(r.status, 200);
    assert_eq!(r.body.len(), 12000, "speech: raw 16-bit pcm");
    let r = audio_api::speech(
        &tone,
        &dec,
        &body(r#"{"input":"hello","speed":2}"#),
        4096,
        &|| false,
    );
    assert_eq!(r.status, 200);
    let n = wav::read(&r.body).unwrap().length();
    assert!((n as isize - 3000).abs() < 5, "speech: speed 2 halves the length: {n}");
    for bad in [
        "{}",
        r#"{"input":"x","voice":"zz"}"#,
        r#"{"input":"x","speed":9}"#,
        r#"{"input":"x","response_format":"ogg"}"#,
        &format!(r#"{{"input":"{}"}}"#, "x".repeat(50)),
    ] {
        let r = audio_api::speech(&tone, &dec, &body(bad), 40, &|| false);
        assert_eq!(r.status, 400, "speech: 400 for {bad}");
        assert!(body_text(&r).contains("\"error\""), "speech: OpenAI error object for {bad}");
    }
    let r = audio_api::speech(
        &tone,
        &dec,
        &body(r#"{"input":"hello","response_format":"mp3"}"#),
        4096,
        &|| false,
    );
    assert_eq!(
        r.status,
        if dec.has_ffmpeg() { 200 } else { 400 },
        "speech: mp3 needs ffmpeg (here: {})",
        if dec.has_ffmpeg() { "available" } else { "absent" }
    );
    assert!(encoder::FORMATS.contains(&"wav"));
    assert_eq!(encoder::content_type("flac"), "audio/flac");

    // cancellation turns the reply into OpenAI's 499 "cancelled" error
    let r = audio_api::speech(
        &tone,
        &dec,
        &body(r#"{"input":"hello"}"#),
        4096,
        &|| true,
    );
    assert_eq!(r.status, 499);
    assert_eq!(body_text(&r), r#"{"error":{"message":"cancelled","type":"invalid_request_error","param":null,"code":"cancelled"}}"#);
}

fn signal(n: usize) -> Vec<f32> {
    use std::f64::consts::PI;
    (0..n)
        .map(|i| {
            let t = i as f64 / 16000.0;
            (0.3 * (2.0 * PI * 440.0 * t).sin()
                + 0.2 * (2.0 * PI * (300.0 + 1500.0 * t) * t).sin()
                + 0.05 * (2.0 * PI * 3100.0 * t).sin()) as f32
        })
        .collect()
}

#[test]
fn audiotest_transcription_and_streaming_api_cases() {
    let dir = tiny_dir();
    let wm = WhisperModel::load(&dir, "cpu", 2, 100, "auto").expect("tiny-whisper");
    let dec = AudioDecoder::new("off", 600.0);
    let wav_bytes = wav::write16(&signal(16000), 16000);
    let mut f: HashMap<String, String> = HashMap::new();
    let wd = WhisperDefaults::new(false, false);
    let call = |f: &HashMap<String, String>, file: Option<&[u8]>, translate: bool| {
        let field = |k: &str| f.get(k).cloned();
        audio_api::transcribe(&wm, &dec, file, &field, translate, wd, &|| false)
    };
    let r = call(&f, Some(&wav_bytes), false);
    assert_eq!(r.status, 200, "transcriptions: json by default: {}", body_text(&r));
    let v = json::parse(&body_text(&r)).unwrap();
    assert!(v.as_object().is_some_and(|m| m.contains_key("text")), "transcriptions: json by default");

    f.insert("response_format".into(), "verbose_json".into());
    f.insert("timestamp_granularities[]".into(), "word,segment".into());
    let r = call(&f, Some(&wav_bytes), false);
    assert_eq!(r.status, 200);
    let v = json::parse(&body_text(&r)).unwrap();
    assert!(v.get("segments").is_some(), "transcriptions: verbose_json has segments");
    assert_eq!(v.str("task", ""), "transcribe");

    f.insert("response_format".into(), "srt".into());
    let r = call(&f, Some(&wav_bytes), false);
    assert_eq!(r.status, 200);
    assert!(r.content_type.starts_with("text/plain"), "transcriptions: srt is plain text");
    assert!(body_text(&r).starts_with("1\n") || body_text(&r).is_empty());

    let r = call(&f, None, false);
    assert_eq!(r.status, 400, "transcriptions: no file is a 400");
    f.insert("response_format".into(), "yaml".into());
    let r = call(&f, Some(&wav_bytes), false);
    assert_eq!(r.status, 400, "transcriptions: unknown format is a 400");
    f.insert("response_format".into(), "json".into());
    f.insert("temperature".into(), "3".into());
    let r = call(&f, Some(&wav_bytes), false);
    assert_eq!(r.status, 400, "transcriptions: temperature above 1 is a 400");
    f.remove("temperature");
    let r = call(&f, Some(b"not audio"), false);
    assert_eq!(r.status, 400, "transcriptions: an unreadable file is a 400");

    f.insert("stream".into(), "true".into());
    let three = wav::write16(&signal(16000 * 3), 16000);
    let mut events: Vec<Value> = Vec::new();
    let field = |k: &str| f.get(k).cloned();
    let mut emit = |e: Value| events.push(e);
    let streamed = audio_api::transcribe_stream(
        &wm,
        &dec,
        Some(&three),
        &field,
        false,
        wd,
        &|| false,
        &mut emit,
    );
    assert!(streamed.is_none(), "transcriptions with stream: no plain reply");
    assert!(!events.is_empty());
    let last = events.last().unwrap();
    assert_eq!(last.str("type", ""), "transcript.text.done");
    assert!(events.iter().any(|e| e.str("type", "") == "transcript.progress"));
    assert!(last.map("transcript").is_some_and(|m| m.contains_key("segments")));

    let mut emit = |_e: Value| {};
    let field = |k: &str| f.get(k).cloned();
    let bad = audio_api::transcribe_stream(
        &wm, &dec, None, &field, false, wd, &|| false, &mut emit,
    );
    assert_eq!(bad.map(|r| r.status), Some(400), "transcriptions with stream: bad request is still 400");

    f.insert("language".into(), "klingon".into());
    let r = call(&f, Some(&wav_bytes), false);
    assert_eq!(r.status, 400, "transcriptions: an unknown language is a 400");
    f.insert("language".into(), "en".into());
    let r = call(&f, Some(&wav_bytes), true);
    assert_eq!(r.status, 400, "translations: an English-only model cannot translate");

    let field = |k: &str| f.get(k).cloned();
    let cancelled = audio_api::transcribe(&wm, &dec, Some(&wav_bytes), &field, false, wd, &|| true);
    assert_eq!(cancelled.status, 499, "a cancelled transcription is OpenAI's 499");
    let v = json::parse(&body_text(&cancelled)).unwrap();
    assert_eq!(v.map("error").and_then(|m| m.get("code")).and_then(Value::as_str), Some("cancelled"));
}

#[test]
fn audiotest_models_and_settings_cases() {
    let dir = tiny_dir();
    assert_eq!(AudioModels::detect(&dir), Some(Kind::SpeechToText), "the tiny Whisper is recognised as speech-to-text");
    assert!(AudioModels::looks_like_audio(&dir));
    let hub = HuggingFaceHub::with(Some("http://127.0.0.1:9"), None, 1000).unwrap();
    let s = jllm_base::Settings::load(&["x"]).unwrap();
    let models = AudioModels::new();
    let err = models.resolve(Kind::TextToSpeech, None).unwrap_err();
    assert!(
        err.to_string().contains("no text-to-speech model is loaded"),
        "resolving a model of a kind that is not loaded explains what to load: {err}"
    );
    let e = models.load(&s, &hub, "tiny-stt", "tiny-stt", &dir).expect("load tiny whisper");
    assert_eq!(e.kind, Kind::SpeechToText);
    assert!(e.description().contains("Whisper 32-wide, 2+2 layers"));
    assert!(models.has("tiny-stt"));
    let resolved = models.resolve(Kind::SpeechToText, None).unwrap();
    assert_eq!(resolved.id, "tiny-stt");
    let objs = audio_api::model_objects(&models);
    assert_eq!(objs.len(), 1);
    assert_eq!(objs[0].str("id", ""), "tiny-stt");
    assert_eq!(objs[0].str("kind", ""), "speech-to-text");
    assert_eq!(objs[0].str("object", ""), "model");
    assert_eq!(objs[0].str("owned_by", ""), "jllm-serve");
    let err = models.load(&s, &hub, "tiny-stt", "tiny-stt", &dir).unwrap_err();
    assert_eq!(err.to_string(), "a model named 'tiny-stt' is already loaded");
    models.unload("tiny-stt").unwrap();
    let err = models.unload("tiny-stt").unwrap_err();
    assert_eq!(err.to_string(), "model 'tiny-stt' is not loaded");

    let s = jllm_base::Settings::load(&["x"]).unwrap();
    let a = AudioSettings::of(&s).unwrap();
    assert_eq!(a.backend, "auto");
    assert_eq!(a.tts_max_chars, 4096);
    assert_eq!(a.max_upload_bytes, 100i64 << 20);
    assert_eq!(a.tts_quant, "q8");
    for bad in ["--audio.backend=gpu", "--audio.max-upload-mb=0", "--audio.tts.top-p=2", "--audio.tts.quant=q5"] {
        let s = jllm_base::Settings::load(&["x", bad]).unwrap();
        let e = s.validate().and_then(|_| AudioSettings::of(&s)).unwrap_err();
        assert!(e.to_string().contains("audio."), "validation rejects {bad}: {e}");
    }
}

#[test]
fn audio_cli_transcribe_uses_a_local_model_folder() {
    let dir = tiny_dir();
    let parent = dir.parent().unwrap().to_string_lossy().into_owned();
    let s = jllm_base::Settings::load(&["x", &format!("--model.dir={parent}"), "--audio.backend=cpu"]).unwrap();
    let hub = HuggingFaceHub::with(Some("http://127.0.0.1:9"), None, 1000).unwrap();
    let err = audio_cli::transcribe(&s, &hub, "tiny-whisper", None, None, false, Some("json"), false).unwrap_err();
    assert_eq!(err.to_string(), "transcribe needs --audio <file>");
    let file = std::env::temp_dir().join(format!("jllm-audio-cli-{}.wav", std::process::id()));
    std::fs::write(&file, wav::write16(&signal(16000), 16000)).unwrap();
    let res = audio_cli::transcribe(
        &s,
        &hub,
        "tiny-whisper",
        Some(file.to_string_lossy().as_ref()),
        Some("en"),
        false,
        Some("json"),
        false,
    );
    let _ = std::fs::remove_file(&file);
    res.expect("tiny-whisper transcription through the CLI glue");
}

#[test]
fn whisper_model_selects_metal_and_falls_back_like_java() {
    let dir = tiny_dir();
    if !dir.join("model.safetensors").is_file() {
        eprintln!("SKIPPED: tiny-whisper checkpoint not present");
        return;
    }
    let cpu = WhisperModel::load(&dir, "cpu", 2, 100, "auto").expect("CPU tiny-whisper");
    assert!(cpu.backend_name().starts_with("cpu"), "cpu backend: {}", cpu.backend_name());
    let available = jllm_media::audio::metal_loader::metal_available();
    let auto = WhisperModel::load(&dir, "auto", 2, 100, "auto").expect("auto always loads");
    if available {
        assert!(auto.backend_name().starts_with("metal"), "auto picks Metal when available: {}", auto.backend_name());
    } else {
        assert!(auto.backend_name().starts_with("cpu"), "auto falls back to the CPU: {}", auto.backend_name());
    }
    match WhisperModel::load(&dir, "metal", 2, 100, "auto") {
        Ok(m) => {
            assert!(available, "metal load without a Metal device must fail");
            assert!(m.backend_name().starts_with("metal"), "metal backend: {}", m.backend_name());
        }
        Err(e) => {
            assert!(!available, "metal load should succeed when Metal is available: {e}");
            assert_eq!(e.to_string(), "the Metal backend is not available");
        }
    }
}

#[test]
fn outetts_load_resolves_a_local_codec_before_the_language_model() {
    // A tiny committed GGUF stands in for the WavTokenizer file: OuteTts.load must find it in the codec folder next
    // to the model directory (findCodec's first candidate), open it with WavTokenizerDecoder and report the decoder's
    // architecture error — not the old "needs ModelLoader (WP L1)" placeholder.
    let tiny = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/golden/tiny/tiny-qwen3-f32.gguf");
    if !tiny.is_file() {
        eprintln!("SKIPPED: {} not present", tiny.display());
        return;
    }
    let root = std::env::temp_dir().join(format!("jllm-outetts-load-{}", std::process::id()));
    let models = root.join("models");
    let model = models.join("OuteTTS-test");
    let codec_dir = models.join("unittest_codec");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&model).unwrap();
    std::fs::create_dir_all(&codec_dir).unwrap();
    std::fs::write(model.join("config.json"), "{}").unwrap();
    std::fs::write(model.join("tokenizer_config.json"), "{}").unwrap();
    std::fs::write(model.join("tokenizer.json"), "{}").unwrap();
    std::fs::copy(&tiny, codec_dir.join("codec-test.gguf")).unwrap();
    let s = jllm_base::Settings::load(&[
        "x",
        &format!("--model.dir={}", models.display()),
        "--audio.backend=cpu",
        "--audio.codec-repo=unittest/codec",
        "--audio.codec-file=codec-test.gguf",
    ])
    .unwrap();
    let hub = HuggingFaceHub::with(Some("http://127.0.0.1:9"), None, 1000).unwrap();
    let err = jllm_media::audio::OuteTts::load(&s, &hub, &model).err().expect("not a WavTokenizer file");
    let msg = err.to_string();
    let _ = std::fs::remove_dir_all(&root);
    assert!(
        msg.contains("codec-test.gguf is not a WavTokenizer decoder (architecture 'qwen3')"),
        "OuteTts.load reaches WavTokenizerDecoder with the local codec: {msg}"
    );
    assert!(!msg.contains("WP L1"), "the L1 placeholder is gone: {msg}");
}

fn outetts_fixture_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("JLLM_OUTETTS_DIR") {
        let p = PathBuf::from(p);
        if p.join("config.json").is_file() {
            return Some(p);
        }
    }
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in [
        "models/OuteAI_OuteTTS-0.3-500M",
        "../models/OuteAI_OuteTTS-0.3-500M",
        "../../models/OuteAI_OuteTTS-0.3-500M",
        "../../../models/OuteAI_OuteTTS-0.3-500M",
    ] {
        let p = crate_dir.join(rel);
        if p.join("config.json").is_file() && p.join("tokenizer.json").is_file() {
            return Some(p);
        }
    }
    None
}

#[test]
fn outetts_load_and_cli_speak_end_to_end_when_the_model_is_present() {
    let Some(dir) = outetts_fixture_dir() else {
        eprintln!(
            "SKIPPED: no OuteTTS checkpoint under JLLM_OUTETTS_DIR or models/OuteAI_OuteTTS-0.3-500M (and the WavTokenizer GGUF is a 130 MB download)"
        );
        return;
    };
    let parent = dir.parent().unwrap();
    let codec = parent
        .join("ggml-org_WavTokenizer")
        .join("WavTokenizer-Large-75-F16.gguf");
    if !codec.is_file() {
        eprintln!(
            "SKIPPED: OuteTTS checkpoint found but the WavTokenizer codec {} is not present",
            codec.display()
        );
        return;
    }
    let name = dir.file_name().unwrap().to_string_lossy().into_owned();
    let s = jllm_base::Settings::load(&[
        "x",
        &format!("--model.dir={}", parent.display()),
        "--backend=cpu",
        "--audio.backend=cpu",
        "--audio.tts.quant=q8",
    ])
    .unwrap();
    let hub = HuggingFaceHub::with(Some("http://127.0.0.1:9"), None, 1000).unwrap();
    let tts = jllm_media::audio::OuteTts::load(&s, &hub, &dir).expect("OuteTTS load");
    assert_eq!(tts.voices().len(), 10);
    assert!(tts.describe().contains("OuteTTS (") && tts.describe().contains("10 voices"));
    assert!(tts.prompt_ids("Hello", Some("en_male_1")).unwrap().len() > 10);
    let out = std::env::temp_dir().join(format!("jllm-cli-speak-{}.wav", std::process::id()));
    audio_cli::speak(&s, &hub, &name, Some("Hello"), Some("en_male_1"), 1.0, Some(out.to_str().unwrap()))
        .expect("speak end to end");
    let bytes = std::fs::read(&out).unwrap();
    let _ = std::fs::remove_file(&out);
    assert!(bytes.len() > 44, "speech.wav has audio");
}

#[test]
fn audio_cli_speak_validates_the_prompt_and_model_kind() {
    let dir = tiny_dir();
    if !dir.join("model.safetensors").is_file() {
        eprintln!("SKIPPED: tiny-whisper checkpoint not present");
        return;
    }
    let parent = dir.parent().unwrap().to_string_lossy().into_owned();
    let s = jllm_base::Settings::load(&["x", &format!("--model.dir={parent}"), "--audio.backend=cpu"]).unwrap();
    let hub = HuggingFaceHub::with(Some("http://127.0.0.1:9"), None, 1000).unwrap();
    let err = audio_cli::speak(&s, &hub, "tiny-whisper", None, None, 1.0, None).unwrap_err();
    assert_eq!(err.to_string(), "speak needs --prompt \"text\"");
    let err = audio_cli::speak(&s, &hub, "tiny-whisper", Some("hello"), None, 1.0, None).unwrap_err();
    assert_eq!(err.to_string(), "tiny-whisper is not a text-to-speech model");
}
