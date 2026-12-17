//! Ports of the media tool classes of `jllm-web`: `tools/ImageToolSupport.java`, `GenerateImageTool.java`,
//! `EditImageTool.java`, `GenerateVideoTool.java`, `AudioTools.java` and `DescribeImageTool.java`.
//!
//! W4/W5 own the tool registry and `/api/tools*`; these types implement the W3 [`Tool`] seam and can be registered
//! with `image_tools`, `video_tool`, `audio_tools` and `describe_image_tool`.
#![forbid(unsafe_code)]

use super::chat_support::strip_java;
use super::image_service::ImageService;
use super::tools::{Tool, ToolsConfig};
use super::video_service::VideoService;
use jllm_media::diffusion::imaging::Image;
use crate::console::image_store::ImageStore;
use super::settings_service::SettingsService;
use super::model_manager::ModelManager;
use indexmap::IndexMap;
use jllm_base::javafmt;
use jllm_base::Value;
use jllm_engine::engine::Decoding;
use jllm_media::audio::speech::{self, SpeechOptions};
use jllm_engine::sampling::SamplingParams;
use jllm_media::audio::wav;
use jllm_media::audio::whisper_transcriber::{NoHooks, Options as TranscribeOptions};
use jllm_media::diffusion::image_api;
use jllm_media::diffusion::imaging;
use jllm_media::diffusion::video_api;
use jllm_media::vision::media_chat::{self, MARK};
use jllm_media::vision::{image_parts, ImageFetcher};
use jllm_tokenizer::chat_template::Message;
use std::sync::{Arc, Mutex};

fn str_arg(args: &IndexMap<String, Value>, key: &str, def: &str) -> String {
    match args.get(key) {
        Some(Value::Str(s)) => s.clone(),
        _ => def.to_string(),
    }
}

fn opt_str_arg(args: &IndexMap<String, Value>, key: &str) -> Option<String> {
    match args.get(key) {
        Some(Value::Str(s)) => Some(s.clone()),
        _ => None,
    }
}

fn bool_arg(args: &IndexMap<String, Value>, key: &str, def: bool) -> bool {
    match args.get(key) {
        Some(Value::Bool(b)) => *b,
        _ => def,
    }
}

fn dbl_arg(args: &IndexMap<String, Value>, key: &str, def: f64) -> f64 {
    match args.get(key) {
        Some(Value::Long(n)) => *n as f64,
        Some(Value::Double(d)) => *d,
        Some(Value::Float(f)) => f64::from(*f),
        _ => def,
    }
}

fn dbl_map(args: &IndexMap<String, Value>, key: &str, def: f64) -> f64 {
    match args.get(key) {
        Some(Value::Long(n)) => *n as f64,
        Some(Value::Double(d)) => *d,
        Some(Value::Float(f)) => f64::from(*f),
        _ => def,
    }
}


// ------------------------------------------------------------------ ImageToolSupport

fn schema(props: &[(&str, &str, &str, bool)]) -> Value {
    let mut properties = IndexMap::new();
    let mut required: Vec<Value> = Vec::new();
    for (name, ty, description, req) in props {
        properties.insert(
            (*name).to_string(),
            Value::obj([
                ("type", Value::Str((*ty).to_string())),
                ("description", Value::Str((*description).to_string())),
            ]),
        );
        if *req {
            required.push(Value::Str((*name).to_string()));
        }
    }
    Value::obj([
        ("type", Value::Str("object".into())),
        ("properties", Value::Object(properties)),
        ("required", Value::Array(required)),
    ])
}

pub fn image_tools(images: Arc<ImageService>) -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(GenerateImageTool { images: images.clone() }),
        Arc::new(EditImageTool { images }),
    ]
}

struct GenerateImageTool {
    images: Arc<ImageService>,
}

impl Tool for GenerateImageTool {
    fn name(&self) -> &str {
        "generate_image"
    }
    fn description(&self) -> &str {
        "Draw a picture from a text description with the image model that is loaded (Stable Diffusion). The picture is shown to the user in the chat. Write the prompt in English as a short list of what the picture shows, its style and lighting, e.g. 'a red fox in a snowy forest, golden hour, detailed fur, photo'. Returns the link of the picture."
    }
    fn parameters(&self) -> Value {
        schema(&[
            ("prompt", "string", "what the picture should show (English works best)", true),
            ("negative_prompt", "string", "what it should not show, e.g. 'blurry, low quality' (optional)", false),
            ("size", "string", "width x height in pixels, e.g. 512x512 (optional; a multiple of 64)", false),
            ("steps", "integer", "denoising steps (optional; the model's default is used when left out)", false),
            ("seed", "integer", "random seed for a reproducible picture (optional)", false),
        ])
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn call(&self, arguments: &IndexMap<String, Value>) -> Result<String, String> {
        let prompt = strip_java(&str_arg(arguments, "prompt", "")).to_string();
        if prompt.is_empty() {
            return Err("prompt is required".into());
        }
        let mut body = IndexMap::new();
        body.insert("prompt".into(), Value::Str(prompt));
        body.insert("n".into(), Value::Long(1));
        copy_options(arguments, &mut body);
        body.insert("n".into(), Value::Long(1));
        image_tool_run(&self.images, &mut body, None, None, false)
    }
}

struct EditImageTool {
    images: Arc<ImageService>,
}

impl Tool for EditImageTool {
    fn name(&self) -> &str {
        "edit_image"
    }
    fn description(&self) -> &str {
        "Change a picture that generate_image (or an earlier edit_image) made: give its link as `image` and describe how it should look now. Without `region` the whole picture is redrawn, `strength` telling how much (0.3 keeps most of it, 0.8 changes a lot). With `region` (a rectangle in fractions of the width and height, x and y of its top-left corner) only that part is repainted and the rest stays as it is. The result is shown to the user in the chat."
    }
    fn parameters(&self) -> Value {
        let mut v = schema(&[
            ("image", "string", "link of the picture to change, as returned by generate_image: /v1/images/files/<id>.png", true),
            ("prompt", "string", "how the picture (or the region) should look now", true),
            ("strength", "number", "0..1, how much of the picture is redrawn (optional, default 0.6; 1 for a region)", false),
            ("negative_prompt", "string", "what it should not show (optional)", false),
            ("steps", "integer", "denoising steps (optional)", false),
            ("seed", "integer", "random seed (optional)", false),
        ]);
        if let Value::Object(m) = &mut v
            && let Some(Value::Object(props)) = m.get_mut("properties")
        {
            let region_props = IndexMap::from([
                ("x".to_string(), Value::obj([("type", Value::Str("number".into()))])),
                ("y".to_string(), Value::obj([("type", Value::Str("number".into()))])),
                ("width".to_string(), Value::obj([("type", Value::Str("number".into()))])),
                ("height".to_string(), Value::obj([("type", Value::Str("number".into()))])),
            ]);
            props.insert(
                "region".into(),
                Value::obj([
                    (
                        "type",
                        Value::Str("object".into()),
                    ),
                    (
                        "description",
                        Value::Str(
                            "optional rectangle to repaint, fractions of the picture: x, y (top-left corner), width, height, each 0..1".into(),
                        ),
                    ),
                    ("properties", Value::Object(region_props)),
                ]),
            );
        }
        v
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn call(&self, arguments: &IndexMap<String, Value>) -> Result<String, String> {
        let prompt = strip_java(&str_arg(arguments, "prompt", "")).to_string();
        if prompt.is_empty() {
            return Err("prompt is required".into());
        }
        let png = stored_picture(&self.images, &str_arg(arguments, "image", ""))?;
        let mut body = IndexMap::new();
        body.insert("prompt".into(), Value::Str(prompt));
        copy_options(arguments, &mut body);
        body.insert("n".into(), Value::Long(1));
        body.shift_remove("size");
        body.insert("size".into(), Value::Str("auto".into()));
        let mut mask: Option<Vec<u8>> = None;
        if let Some(Value::Object(region)) = arguments.get("region") {
            mask = Some(region_mask(&png, region)?);
        }
        let strength = dbl_arg(arguments, "strength", if mask.is_some() { 1.0 } else { 0.6 });
        body.insert(
            "strength".into(),
            Value::Double(strength.clamp(0.05, 1.0)),
        );
        image_tool_run(&self.images, &mut body, Some(&png), mask.as_deref(), true)
    }
}

fn copy_options(args: &IndexMap<String, Value>, body: &mut IndexMap<String, Value>) {
    for k in ["negative_prompt", "steps", "guidance", "seed", "size", "scheduler", "n"] {
        match args.get(k) {
            Some(Value::Null) | None => {}
            Some(v) => {
                body.insert(k.to_string(), v.clone());
            }
        }
    }
}

fn image_tool_run(
    images: &ImageService,
    body: &mut IndexMap<String, Value>,
    image: Option<&[u8]>,
    mask: Option<&[u8]>,
    edit: bool,
) -> Result<String, String> {
    let model_name = match body.get("model") {
        Some(Value::Str(s)) => Some(s.as_str()),
        _ => None,
    };
    let model = images.resolve(model_name).map_err(|_| {
        "no image model is loaded; ask the user to load one on the Models page (for example stabilityai/sd-turbo)".to_string()
    })?;
    body.insert("response_format".into(), Value::Str("url".into()));
    let lease = model.lease().map_err(|e| e.message().to_string())?;
    let out = {
        let mut store = images.store().lock().unwrap_or_else(|e| e.into_inner());
        let mut pipe_guard = model.pipeline().lock().unwrap_or_else(|e| e.into_inner());
        let Some(pipe) = pipe_guard.as_mut() else {
            return Err(format!("model {} is being unloaded", model.id()));
        };
        image_api::run(
            pipe,
            model.id(),
            body,
            image,
            mask,
            edit,
            &mut store,
            "",
            None,
        )
        .map_err(|e| e.message)?
    };
    drop(lease);
    let data = out
        .get("data")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    model.count_images(data.len());
    let mut sb = String::new();
    let timing = out.get("timing");
    let seconds = timing.map(|t| t.dbl("seconds", 0.0)).unwrap_or(0.0);
    sb.push_str(&format!(
        "Generated {} with {}",
        if data.len() == 1 {
            "1 image".to_string()
        } else {
            format!("{} images", data.len())
        },
        model.id()
    ));
    if let Some(first) = data.first() {
        sb.push_str(&format!(
            " ({}x{}, seed {}, {:.1} s):\n",
            first.num("width", 0),
            first.num("height", 0),
            first.num("seed", 0),
            seconds
        ));
    } else {
        sb.push_str(":\n");
    }
    for (i, d) in data.iter().enumerate() {
        sb.push_str(&format!(
            "![generated image {}]({})\n",
            i + 1,
            d.str("url", "")
        ));
    }
    sb.push_str("The picture is shown to the user in the chat. Pass its link as `image` to edit_image to change it.");
    Ok(sb)
}

fn stored_picture(images: &ImageService, reference: &str) -> Result<Vec<u8>, String> {
    let bytes = reference.as_bytes();
    let is_hex = |b: u8| b.is_ascii_digit() || (b'a'..=b'f').contains(&b);
    let mut id: Option<&str> = None;
    if bytes.len() >= 24 {
        for i in 0..=bytes.len() - 24 {
            if bytes[i..i + 24].iter().all(|b| is_hex(*b)) {
                id = Some(&reference[i..i + 24]);
                break;
            }
        }
    }
    let Some(id) = id else {
        return Err(
            "image must be the link of a picture generated earlier (/v1/images/files/<id>.png)".into(),
        );
    };
    let png = images.store().lock().unwrap_or_else(|e| e.into_inner()).get(id);
    png.ok_or_else(|| {
        "that picture is no longer available (the server keeps the latest ones): generate it again".into()
    })
}

fn region_mask(png: &[u8], region: &IndexMap<String, Value>) -> Result<Vec<u8>, String> {
    let img = imaging::decode(png).map_err(|e| e.to_string())?;
    let w = img.width;
    let h = img.height;
    let clamp = |v: f64| v.clamp(0.0, 1.0);
    let x = clamp(dbl_map(region, "x", 0.0));
    let y = clamp(dbl_map(region, "y", 0.0));
    let rw = clamp(dbl_map(region, "width", 1.0));
    let rh = clamp(dbl_map(region, "height", 1.0));
    let round = |v: f64| (v + 0.5).floor() as i64;
    let x0 = round(x * w as f64);
    let y0 = round(y * h as f64);
    let x1 = round((x + rw).min(1.0) * w as f64);
    let y1 = round((y + rh).min(1.0) * h as f64);
    let mut rgb = vec![0u8; w * h * 3];
    for yy in y0.max(0)..y1.min(h as i64) {
        for xx in x0.max(0)..x1.min(w as i64) {
            let o = ((yy as usize) * w + xx as usize) * 3;
            rgb[o] = 255;
            rgb[o + 1] = 255;
            rgb[o + 2] = 255;
        }
    }
    Ok(imaging::png(&Image { width: w, height: h, rgb }))
}

// ------------------------------------------------------------------ GenerateVideoTool

pub fn video_tool(videos: Arc<VideoService>, settings: Arc<SettingsService>) -> Arc<dyn Tool> {
    Arc::new(GenerateVideoTool { videos, settings })
}

struct GenerateVideoTool {
    videos: Arc<VideoService>,
    settings: Arc<SettingsService>,
}

impl Tool for GenerateVideoTool {
    fn name(&self) -> &str {
        "generate_video"
    }
    fn description(&self) -> &str {
        "Make a short video clip (a few seconds, no sound) from a text description with the video model that is loaded (AnimateDiff on Stable Diffusion). The clip is shown to the user in the chat. Describe one scene and its motion in English as a short list, e.g. 'a red balloon floating over a green hill, white clouds moving, photo'. Generation takes minutes: call it once. Returns the link of the clip."
    }
    fn parameters(&self) -> Value {
        let props = IndexMap::from([
            ("prompt".to_string(), Value::obj([("type", Value::Str("string".into())), ("description", Value::Str("the scene and its motion (English works best)".into()))])),
            ("negative_prompt".to_string(), Value::obj([("type", Value::Str("string".into())), ("description", Value::Str("what it should not show, e.g. 'blurry, low quality' (optional)".into()))])),
            ("num_frames".to_string(), Value::obj([("type", Value::Str("integer".into())), ("description", Value::Str("number of frames, 8 to 32 (optional, default 16; at fps 8 that is 2 seconds)".into()))])),
            ("fps".to_string(), Value::obj([("type", Value::Str("integer".into())), ("description", Value::Str("frames per second of playback (optional, default 8)".into()))])),
            ("size".to_string(), Value::obj([("type", Value::Str("string".into())), ("description", Value::Str("width x height in pixels, e.g. 512x512 (optional; a multiple of 64; smaller is faster)".into()))])),
            ("steps".to_string(), Value::obj([("type", Value::Str("integer".into())), ("description", Value::Str("denoising steps (optional; the model's default is used when left out)".into()))])),
            ("seed".to_string(), Value::obj([("type", Value::Str("integer".into())), ("description", Value::Str("random seed for a reproducible clip (optional)".into()))])),
        ]);
        Value::obj([
            ("type", Value::Str("object".into())),
            ("properties", Value::Object(props)),
            ("required", Value::Array(vec![Value::Str("prompt".into())])),
        ])
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn timeout_seconds(&self, configured: i32) -> i32 {
        configured.max(1800)
    }
    fn call(&self, arguments: &IndexMap<String, Value>) -> Result<String, String> {
        let s = self.settings.current();
        if !s.get_bool("video.enabled").unwrap_or(true) {
            return Err("video generation is switched off (video.enabled=false)".into());
        }
        let prompt = strip_java(&str_arg(arguments, "prompt", "")).to_string();
        if prompt.is_empty() {
            return Err("prompt is required".into());
        }
        let mut body = IndexMap::new();
        body.insert("prompt".into(), Value::Str(prompt));
        for k in ["negative_prompt", "num_frames", "fps", "size", "steps", "seed"] {
            match arguments.get(k) {
                Some(Value::Null) | None => {}
                Some(v) => {
                    body.insert(k.to_string(), v.clone());
                }
            }
        }
        body.insert("n".into(), Value::Long(1));
        body.insert("response_format".into(), Value::Str("url".into()));
        let model_name = match body.get("model") {
            Some(Value::Str(x)) => Some(x.as_str()),
            _ => None,
        };
        let model = self.videos.resolve(model_name).map_err(|_| {
            "no video model is loaded; ask the user to load one on the Models page (for example guoyww/animatediff-motion-adapter-v1-5-2)".to_string()
        })?;
        let cfg = self.videos.config(s.get("video.ffmpeg").ok(), s.get("video.format").ok());
        let lease = model.lease().map_err(|e| e.message().to_string())?;
        let out = {
            let mut store = self.videos.store().lock().unwrap_or_else(|e| e.into_inner());
            let mut pipe_guard = model.pipeline().lock().unwrap_or_else(|e| e.into_inner());
            let Some(pipe) = pipe_guard.as_mut() else {
                return Err(format!("model {} is being unloaded", model.id()));
            };
            video_api::generate(pipe, model.id(), &body, &mut store, "", None, &cfg)
                .map_err(|e| e.message)?
        };
        drop(lease);
        let data = out.get("data").and_then(Value::as_array).cloned().unwrap_or_default();
        model.count_videos(data.len());
        let first = data.first().cloned().unwrap_or(Value::Null);
        let timing = out.get("timing");
        let seconds = timing.map(|t| t.dbl("seconds", 0.0)).unwrap_or(0.0);
        Ok(format!(
            "Generated a video with {} ({}x{}, {} frames at {} fps, seed {}, {:.0} s):\n![generated video]({})\nThe clip is shown to the user in the chat.",
            model.id(),
            first.num("width", 0),
            first.num("height", 0),
            first.num("frames", 0),
            javafmt::double_to_string(first.dbl("fps", 0.0)),
            first.num("seed", 0),
            seconds,
            first.str("url", "")
        ))
    }
}

// ------------------------------------------------------------------ AudioTools

pub fn audio_tools(audio: Arc<super::audio_service::AudioService>) -> Vec<Arc<dyn Tool>> {
    vec![
        Arc::new(TranscribeAudio { audio: audio.clone() }),
        Arc::new(Speak {
            audio,
            description: std::sync::Mutex::new(None),
        }),
    ]
}

struct TranscribeAudio {
    audio: Arc<super::audio_service::AudioService>,
}

impl Tool for TranscribeAudio {
    fn name(&self) -> &str {
        "transcribe_audio"
    }
    fn description(&self) -> &str {
        "Transcribe a recording to text with the loaded speech-to-text (Whisper) model. Give the audio_id of a clip the user recorded or attached (messages mention it as [audio:ID]). Optionally translate to English or ask for timestamps."
    }
    fn parameters(&self) -> Value {
        let props = IndexMap::from([
            ("audio_id".to_string(), Value::obj([("type", Value::Str("string".into())), ("description", Value::Str("id of the clip, from [audio:ID]".into()))])),
            ("language".to_string(), Value::obj([("type", Value::Str("string".into())), ("description", Value::Str("spoken language code such as en or de (default: detect)".into()))])),
            ("translate".to_string(), Value::obj([("type", Value::Str("boolean".into())), ("description", Value::Str("translate the speech into English".into()))])),
            ("timestamps".to_string(), Value::obj([("type", Value::Str("boolean".into())), ("description", Value::Str("prefix every segment with its start time".into()))])),
        ]);
        Value::obj([
            ("type", Value::Str("object".into())),
            ("properties", Value::Object(props)),
            ("required", Value::Array(vec![Value::Str("audio_id".into())])),
        ])
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn call(&self, arguments: &IndexMap<String, Value>) -> Result<String, String> {
        let svc = &self.audio;
        let mut id = strip_java(&str_arg(arguments, "audio_id", "")).to_string();
        if id.starts_with("[audio:") && id.ends_with(']') && id.len() >= 8 {
            id = id[7..id.len() - 1].to_string();
        }
        if id.is_empty() {
            return Err("audio_id is required".into());
        }
        let clip = {
            let mut store = svc.store().lock().unwrap_or_else(|e| e.into_inner());
            store.get(&id)?
        };
        let entry = svc
            .models()
            .resolve(jllm_media::audio::audio_models::Kind::SpeechToText, None)
            .map_err(|e| e.to_string())?;
        let stt = entry.stt.ok_or_else(|| "no speech-to-text model is loaded".to_string())?;
        let decoder = svc.decoder().map_err(|e| e.message().to_string())?;
        let pcm = decoder.decode16k(&clip.wav).map_err(|e| e.to_string())?;
        let mut opts = TranscribeOptions::default();
        let lang = strip_java(&str_arg(arguments, "language", "")).to_string();
        if !lang.is_empty() {
            opts = opts.with_language(Some(&lang));
        }
        opts = opts.with_translate(bool_arg(arguments, "translate", false));
        let trans = stt.transcriber().map_err(|e| e.to_string())?;
        let t = trans
            .transcribe(&pcm, &opts, &mut NoHooks)
            .map_err(|e| e.to_string())?;
        if !bool_arg(arguments, "timestamps", false) {
            return Ok(if t.text.is_empty() {
                "(no speech detected)".to_string()
            } else {
                t.text.clone()
            });
        }
        let mut sb = String::new();
        for s in &t.segments {
            let mins = (s.start / 60.0) as i64;
            let secs = s.start % 60.0;
            sb.push_str(&format!(
                "[{:02}:{:05.2}] {}\n",
                mins,
                secs,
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

struct Speak {
    audio: Arc<super::audio_service::AudioService>,
    description: std::sync::Mutex<Option<&'static str>>,
}

fn speak_description(audio: &super::audio_service::AudioService) -> String {
    let base = "Say text aloud with the loaded text-to-speech model. Returns an audio clip id; the chat shows a player for it, so just mention that you spoke it. Use for short passages (a few sentences).";
    for e in audio.loaded() {
        if let Some(tts) = &e.tts {
            return format!(
                "{base} Voices: {} (omit voice for the default).",
                tts.voices().join(", ")
            );
        }
    }
    base.to_string()
}

impl Tool for Speak {
    fn name(&self) -> &str {
        "speak"
    }
    fn description(&self) -> &str {
        let desired = speak_description(&self.audio);
        let mut cache = self.description.lock().unwrap_or_else(|e| e.into_inner());
        if cache.is_none_or(|c| c != desired) {
            *cache = Some(Box::leak(desired.into_boxed_str()));
        }
        cache.expect("description cached")
    }
    fn parameters(&self) -> Value {
        let props = IndexMap::from([
            ("text".to_string(), Value::obj([("type", Value::Str("string".into())), ("description", Value::Str("the text to speak".into()))])),
            ("voice".to_string(), Value::obj([("type", Value::Str("string".into())), ("description", Value::Str("voice name (default: the model's default voice)".into()))])),
            ("speed".to_string(), Value::obj([("type", Value::Str("number".into())), ("description", Value::Str("speaking speed, 0.25 to 4 (default 1)".into()))])),
        ]);
        Value::obj([
            ("type", Value::Str("object".into())),
            ("properties", Value::Object(props)),
            ("required", Value::Array(vec![Value::Str("text".into())])),
        ])
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn call(&self, arguments: &IndexMap<String, Value>) -> Result<String, String> {
        let svc = &self.audio;
        let text = strip_java(&str_arg(arguments, "text", "")).to_string();
        if text.is_empty() {
            return Err("text is required".into());
        }
        let entry = svc
            .models()
            .resolve(jllm_media::audio::audio_models::Kind::TextToSpeech, None)
            .map_err(|e| e.to_string())?;
        let mut voice = strip_java(&str_arg(arguments, "voice", "")).to_string();
        if voice.eq_ignore_ascii_case("default") {
            voice.clear();
        }
        let speed = dbl_arg(arguments, "speed", 1.0);
        if !(0.25..=4.0).contains(&speed) {
            return Err("speed must be between 0.25 and 4".into());
        }
        let tts = entry.tts.ok_or_else(|| "no text-to-speech model is loaded".to_string())?;
        let voices = tts.voices();
        if !voice.is_empty() && !voices.iter().any(|v| v == &voice) {
            return Err(format!(
                "unknown voice '{}'; available: [{}]",
                voice,
                voices.join(", ")
            ));
        }
        let settings = svc.audio_settings().map_err(|e| e.message().to_string())?;
        let opts = SpeechOptions::default().with_speed(speed);
        let mut hooks = jllm_media::audio::speech::NoSpeechHooks;
        let pcm = speech::synthesize_long(
            tts.as_ref(),
            &text,
            if voice.is_empty() { None } else { Some(&voice) },
            &opts,
            settings.tts_max_chars.max(0) as usize,
            &mut hooks,
        )
        .map_err(|e| e.to_string())?;
        let rate = tts.sample_rate();
        let wav_bytes = wav::write16(&pcm, rate);
        let clip = {
            let mut store = svc.store().lock().unwrap_or_else(|e| e.into_inner());
            store.put(
                &wav_bytes,
                rate,
                pcm.len() as f64 / f64::from(rate),
                "speech",
            )
        };
        Ok(format!(
            "Spoke {} characters ({:.1} s of audio). [audio:{}]",
            text.encode_utf16().count(),
            clip.seconds,
            clip.id
        ))
    }
}

// ------------------------------------------------------------------ DescribeImageTool

const DEFAULT_QUESTION: &str = "Describe this image in detail.";

pub fn describe_image_tool(
    models: Arc<ModelManager>,
    settings: Arc<SettingsService>,
    chat_images: Arc<Mutex<ImageStore>>,
    config: Arc<ToolsConfig>,
) -> Arc<dyn Tool> {
    Arc::new(DescribeImageTool {
        models,
        settings,
        chat_images,
        config,
    })
}

struct DescribeImageTool {
    models: Arc<ModelManager>,
    settings: Arc<SettingsService>,
    chat_images: Arc<Mutex<ImageStore>>,
    config: Arc<ToolsConfig>,
}

impl Tool for DescribeImageTool {
    fn name(&self) -> &str {
        "describe_image"
    }
    fn description(&self) -> &str {
        "Look at an image with a vision model and answer a question about it (read text in it, describe it, count things). The image is an http(s) URL, a data: URL or the id of an uploaded image. Needs a vision-language model to be loaded."
    }
    fn parameters(&self) -> Value {
        let props = IndexMap::from([
            ("image".to_string(), Value::obj([("type", Value::Str("string".into())), ("description", Value::Str("the image: an http(s) URL, a data: URL or an uploaded image id (img-...)".into()))])),
            ("question".to_string(), Value::obj([("type", Value::Str("string".into())), ("description", Value::Str("what to find out about the image (default: describe it)".into()))])),
            ("model".to_string(), Value::obj([("type", Value::Str("string".into())), ("description", Value::Str("id of the loaded vision model to ask (default: any that can see)".into()))])),
        ]);
        Value::obj([
            ("type", Value::Str("object".into())),
            ("properties", Value::Object(props)),
            ("required", Value::Array(vec![Value::Str("image".into())])),
        ])
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn call(&self, arguments: &IndexMap<String, Value>) -> Result<String, String> {
        let reference = strip_java(&str_arg(arguments, "image", "")).to_string();
        if reference.is_empty() {
            return Err("the argument \"image\" is required (a URL or an uploaded image id)".into());
        }
        let mut question = strip_java(&str_arg(arguments, "question", DEFAULT_QUESTION)).to_string();
        if question.is_empty() {
            question = DEFAULT_QUESTION.to_string();
        }
        let s = self.settings.current();
        let model_id = opt_str_arg(arguments, "model");
        let model = self.pick_model(model_id.as_deref())?;
        let max_bytes = s.get_long("vision.max-image-bytes").unwrap_or(33_554_432);
        let max_pixels = s.get_long("vision.max-image-pixels").unwrap_or(100_000_000);
        let img = if reference.starts_with("img-") {
            let mut store = self.chat_images.lock().unwrap_or_else(|e| e.into_inner());
            store.get(&reference).ok_or_else(|| {
                format!(
                    "no uploaded image {} (unknown or evicted: upload it again)",
                    reference
                )
            })?
        } else {
            let allow_private = self.config.general().fetch.allow_private_addresses;
            let fetcher = ImageFetcher::new(allow_private, max_bytes);
            image_parts::load(&reference, Some(&fetcher), max_bytes, max_pixels)
                .map_err(|e| e.0)?
        };
        let lease = model.lease().map_err(|e| e.message().to_string())?;
        let engine = model.engine();
        let messages = vec![Message::new(
            "user",
            format!("{MARK}{}", media_chat::strip_marks(&question)),
        )];
        let mp = media_chat::render(engine, &messages, false, &[img]).map_err(|e| e.to_string())?;
        let room = engine.model().context_length() as i64 - mp.len() as i64 - 1;
        let max_tokens = room.clamp(1, 512) as i32;
        let params = SamplingParams::new(
            0.2,
            20,
            0.9,
            0.0,
            1.05,
            0.0,
            0.0,
            -1,
            max_tokens,
            Vec::new(),
        )
        .map_err(|e| e.to_string())?;
        let slot = model.pick(mp.identity()).map_err(|e| e.to_string())?;
        let closing = || model.closing();
        let completions = slot
            .engine()
            .generate_media(&mp, &params, &Decoding::none(), 1, None, &closing)
            .map_err(|e| e.to_string())?;
        let r = completions
            .into_iter()
            .next()
            .ok_or_else(|| "the model returned no completion".to_string())?;
        model.record_slot(&slot, &r.stats);
        drop(slot);
        drop(lease);
        let text = strip_java(&r.text).to_string();
        Ok(if text.is_empty() {
            "(the vision model returned no text)".to_string()
        } else {
            text
        })
    }
}

impl DescribeImageTool {
    fn pick_model(&self, id: Option<&str>) -> Result<Arc<super::loaded_model::LoadedModel>, String> {
        if let Some(id) = id
            && !id.trim().is_empty()
        {
            let name = id.trim();
            let m = self
                .models
                .loaded()
                .into_iter()
                .find(|x| x.id() == name)
                .ok_or_else(|| format!("model '{id}' is not loaded"))?;
            if m.engine().vision().is_none() {
                return Err(format!(
                    "model '{id}' cannot see images: it was loaded without a vision projector"
                ));
            }
            return Ok(m);
        }
        for m in self.models.loaded() {
            if m.engine().vision().is_some() {
                return Ok(m);
            }
        }
        Err("no vision model is loaded: load a vision-language GGUF model together with its mmproj file (Models tab) and try again".into())
    }
}

