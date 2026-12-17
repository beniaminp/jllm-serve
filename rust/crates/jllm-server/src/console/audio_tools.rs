//! Port of `web/tools/AudioTools.java`: the `transcribe_audio` (speech-to-text) and `speak` (text-to-speech) built-in
//! tools. The clips are referred to by the id the console's `AudioStore` gave them (`[audio:ID]` in a message); the
//! models come from the shared `AudioService` (Whisper / OuteTTS, or fakes registered by tests/W6).
#![forbid(unsafe_code)]

use super::audio_service::AudioService;
use super::builtin_tools::{arg_bool, arg_dbl, arg_str};
use super::chat_support::strip_java;
use super::tools::Tool;
use crate::audio_routes::AudioKind;
use indexmap::IndexMap;
use jllm_base::Value;
use jllm_media::audio::speech::{self, NoSpeechHooks, SpeechOptions};
use jllm_media::audio::whisper_transcriber::NoHooks;
use jllm_media::audio::wav;
use std::sync::Arc;

/// The two tools of `AudioTools.all` in Java's order.
pub fn audio_tools(audio: Arc<AudioService>) -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(TranscribeAudio { audio: audio.clone() }),
        Arc::new(Speak { audio }),
    ]
}

/// Speech to text (`AudioTools.TranscribeAudio`).
pub struct TranscribeAudio {
    audio: Arc<AudioService>,
}

impl Tool for TranscribeAudio {
    fn name(&self) -> &str {
        "transcribe_audio"
    }
    fn description(&self) -> &str {
        "Transcribe a recording to text with the loaded speech-to-text (Whisper) model. Give the audio_id of a clip the user recorded or attached (messages mention it as [audio:ID]). Optionally translate to English or ask for timestamps."
    }
    fn parameters(&self) -> Value {
        Value::obj([
            ("type", Value::Str("object".into())),
            (
                "properties",
                Value::obj([
                    (
                        "audio_id",
                        Value::obj([
                            ("type", Value::Str("string".into())),
                            ("description", Value::Str("id of the clip, from [audio:ID]".into())),
                        ]),
                    ),
                    (
                        "language",
                        Value::obj([
                            ("type", Value::Str("string".into())),
                            (
                                "description",
                                Value::Str("spoken language code such as en or de (default: detect)".into()),
                            ),
                        ]),
                    ),
                    (
                        "translate",
                        Value::obj([
                            ("type", Value::Str("boolean".into())),
                            ("description", Value::Str("translate the speech into English".into())),
                        ]),
                    ),
                    (
                        "timestamps",
                        Value::obj([
                            ("type", Value::Str("boolean".into())),
                            ("description", Value::Str("prefix every segment with its start time".into())),
                        ]),
                    ),
                ]),
            ),
            ("required", Value::Array(vec![Value::Str("audio_id".into())])),
        ])
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn call(&self, args: &IndexMap<String, Value>) -> Result<String, String> {
        let mut id = strip_java(arg_str(args, "audio_id", "")).to_string();
        if id.starts_with("[audio:") && id.ends_with(']') {
            id = id[7..id.len() - 1].to_string();
        }
        if id.is_empty() {
            return Err("audio_id is required".into());
        }
        let clip = self.audio.store().lock().unwrap_or_else(|e| e.into_inner()).get(&id)?;
        let entry = self.audio.resolve(AudioKind::SpeechToText, None)?;
        let stt = entry.stt.ok_or_else(|| "audio is not available".to_string())?;
        let decoder = self.audio.decoder()?;
        let pcm = decoder.decode16k(&clip.wav).map_err(|e| e.to_string())?;
        let mut o = jllm_media::audio::Options::default();
        let lang = strip_java(arg_str(args, "language", "")).to_string();
        if !lang.is_empty() {
            o = o.with_language(Some(&lang));
        }
        o = o.with_translate(arg_bool(args, "translate", false));
        let mut hooks = NoHooks;
        let t = stt.transcribe(&pcm, &o, &mut hooks).map_err(|e| e.to_string())?;
        if !arg_bool(args, "timestamps", false) {
            return Ok(if t.text.is_empty() { "(no speech detected)".to_string() } else { t.text });
        }
        let mut sb = String::new();
        for s in &t.segments {
            sb.push_str(&format!(
                "[{:02}:{:05.2}] {}\n",
                (s.start / 60.0) as i64,
                s.start % 60.0,
                strip_java(&s.text)
            ));
        }
        if sb.is_empty() {
            Ok("(no speech detected)".into())
        } else {
            Ok(strip_java(&sb).to_string())
        }
    }
}

/// Text to speech (`AudioTools.Speak`).
pub struct Speak {
    audio: Arc<AudioService>,
}

impl Tool for Speak {
    fn name(&self) -> &str {
        "speak"
    }
    fn description(&self) -> &str {
        "Say text aloud with the loaded text-to-speech model. Returns an audio clip id; the chat shows a player for it, so just mention that you spoke it. Use for short passages (a few sentences)."
    }
    fn description_dynamic(&self) -> String {
        format!("{}{}", self.description(), self.audio.voices_note())
    }
    fn parameters(&self) -> Value {
        Value::obj([
            ("type", Value::Str("object".into())),
            (
                "properties",
                Value::obj([
                    (
                        "text",
                        Value::obj([
                            ("type", Value::Str("string".into())),
                            ("description", Value::Str("the text to speak".into())),
                        ]),
                    ),
                    (
                        "voice",
                        Value::obj([
                            ("type", Value::Str("string".into())),
                            ("description", Value::Str("voice name (default: the model's default voice)".into())),
                        ]),
                    ),
                    (
                        "speed",
                        Value::obj([
                            ("type", Value::Str("number".into())),
                            ("description", Value::Str("speaking speed, 0.25 to 4 (default 1)".into())),
                        ]),
                    ),
                ]),
            ),
            ("required", Value::Array(vec![Value::Str("text".into())])),
        ])
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn call(&self, args: &IndexMap<String, Value>) -> Result<String, String> {
        let text = strip_java(arg_str(args, "text", "")).to_string();
        if text.is_empty() {
            return Err("text is required".into());
        }
        let entry = self.audio.resolve(AudioKind::TextToSpeech, None)?;
        let mut voice = strip_java(arg_str(args, "voice", "")).to_string();
        if voice.eq_ignore_ascii_case("default") {
            voice.clear();
        }
        let speed = arg_dbl(args, "speed", 1.0);
        if !(0.25..=4.0).contains(&speed) {
            return Err("speed must be between 0.25 and 4".into());
        }
        let tts = entry.tts.ok_or_else(|| "audio is not available".to_string())?;
        let voices = tts.voices();
        if !voice.is_empty() && !voices.iter().any(|v| v == &voice) {
            return Err(format!("unknown voice '{voice}'; available: [{}]", voices.join(", ")));
        }
        let max_chars = self.audio.audio_settings()?.tts_max_chars.max(0) as usize;
        let mut hooks = NoSpeechHooks;
        let pcm = speech::synthesize_long(
            tts.as_ref(),
            &text,
            if voice.is_empty() { None } else { Some(voice.as_str()) },
            &SpeechOptions::default().with_speed(speed),
            max_chars,
            &mut hooks,
        )
        .map_err(|e| e.to_string())?;
        let rate = tts.sample_rate();
        let wav_bytes = wav::write16(&pcm, rate);
        let seconds = pcm.len() as f64 / f64::from(rate);
        let c = self
            .audio
            .store()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put(&wav_bytes, rate, seconds, "speech");
        let rounded = (c.seconds * 10.0 + 0.5).floor() / 10.0;
        Ok(format!(
            "Spoke {} characters ({rounded:.1} s of audio). [audio:{}]",
            text.encode_utf16().count(),
            c.id
        ))
    }
}
