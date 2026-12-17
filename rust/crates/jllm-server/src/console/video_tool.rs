//! Port of `web/tools/GenerateVideoTool.java`: `generate_video` makes a clip from a text prompt with the loaded
//! AnimateDiff video model (through D6's `VideoApi`), gated by `video.enabled`, and returns the inline
//! `![generated video](/v1/videos/files/<id>.<ext>)` markdown link.
#![forbid(unsafe_code)]

use super::builtin_tools::arg_str;
use super::chat_support::strip_java;
use super::settings_service::SettingsService;
use super::tools::Tool;
use super::video_service::VideoService;
use indexmap::IndexMap;
use jllm_base::{javafmt, Value};
use jllm_media::diffusion::video_api;
use std::sync::Arc;

fn format_fixed_0(v: f64) -> String {
    let v = if v.is_nan() { f64::NAN } else { (v.abs() + 0.5).floor() * v.signum() };
    if v.is_nan() { "NaN".into() } else { format!("{v:.0}") }
}

/// `GenerateVideoTool`.
pub struct GenerateVideoTool {
    videos: Arc<VideoService>,
    settings: Arc<SettingsService>,
}

impl GenerateVideoTool {
    pub fn new(videos: Arc<VideoService>, settings: Arc<SettingsService>) -> GenerateVideoTool {
        GenerateVideoTool { videos, settings }
    }
}

impl Tool for GenerateVideoTool {
    fn name(&self) -> &str {
        "generate_video"
    }
    fn description(&self) -> &str {
        "Make a short video clip (a few seconds, no sound) from a text description with the video model that is loaded (AnimateDiff on Stable Diffusion). The clip is shown to the user in the chat. Describe one scene and its motion in English as a short list, e.g. 'a red balloon floating over a green hill, white clouds moving, photo'. Generation takes minutes: call it once. Returns the link of the clip."
    }
    fn parameters(&self) -> Value {
        Value::obj([
            ("type", Value::Str("object".into())),
            (
                "properties",
                Value::obj([
                    (
                        "prompt",
                        Value::obj([
                            ("type", Value::Str("string".into())),
                            ("description", Value::Str("the scene and its motion (English works best)".into())),
                        ]),
                    ),
                    (
                        "negative_prompt",
                        Value::obj([
                            ("type", Value::Str("string".into())),
                            (
                                "description",
                                Value::Str("what it should not show, e.g. 'blurry, low quality' (optional)".into()),
                            ),
                        ]),
                    ),
                    (
                        "num_frames",
                        Value::obj([
                            ("type", Value::Str("integer".into())),
                            (
                                "description",
                                Value::Str("number of frames, 8 to 32 (optional, default 16; at fps 8 that is 2 seconds)".into()),
                            ),
                        ]),
                    ),
                    (
                        "fps",
                        Value::obj([
                            ("type", Value::Str("integer".into())),
                            ("description", Value::Str("frames per second of playback (optional, default 8)".into())),
                        ]),
                    ),
                    (
                        "size",
                        Value::obj([
                            ("type", Value::Str("string".into())),
                            (
                                "description",
                                Value::Str("width x height in pixels, e.g. 512x512 (optional; a multiple of 64; smaller is faster)".into()),
                            ),
                        ]),
                    ),
                    (
                        "steps",
                        Value::obj([
                            ("type", Value::Str("integer".into())),
                            (
                                "description",
                                Value::Str("denoising steps (optional; the model's default is used when left out)".into()),
                            ),
                        ]),
                    ),
                    (
                        "seed",
                        Value::obj([
                            ("type", Value::Str("integer".into())),
                            ("description", Value::Str("random seed for a reproducible clip (optional)".into())),
                        ]),
                    ),
                ]),
            ),
            ("required", Value::Array(vec![Value::Str("prompt".into())])),
        ])
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn timeout_seconds(&self, configured: i32) -> i32 {
        configured.max(1800)
    }
    fn call(&self, args: &IndexMap<String, Value>) -> Result<String, String> {
        let s = self.settings.current();
        if !s.get_bool("video.enabled").map_err(|e| e.to_string())? {
            return Err("video generation is switched off (video.enabled=false)".into());
        }
        let prompt = strip_java(arg_str(args, "prompt", "")).to_string();
        if prompt.is_empty() {
            return Err("prompt is required".into());
        }
        let mut body = IndexMap::new();
        body.insert("prompt".into(), Value::Str(prompt));
        for k in ["negative_prompt", "num_frames", "fps", "size", "steps", "seed"] {
            if let Some(v) = args.get(k)
                && !v.is_null()
            {
                body.insert(k.to_string(), v.clone());
            }
        }
        body.insert("n".into(), Value::Long(1));
        body.insert("response_format".into(), Value::Str("url".into()));
        let model = self.videos.resolve(None).map_err(|_| {
            "no video model is loaded; ask the user to load one on the Models page (for example guoyww/animatediff-motion-adapter-v1-5-2)".to_string()
        })?;
        let ffmpeg = s.get("video.ffmpeg").map_err(|e| e.to_string())?;
        let format = s.get("video.format").map_err(|e| e.to_string())?;
        let cfg = self.videos.config(ffmpeg, format);
        let _lease = model.lease()?;
        let out = {
            let mut pipe = model.pipeline().lock().unwrap_or_else(|e| e.into_inner());
            let mut store = self.videos.store().lock().unwrap_or_else(|e| e.into_inner());
            video_api::generate(&mut pipe, model.id(), &body, &mut store, "", None, &cfg)
        };
        let out = match out {
            Ok(v) => v,
            Err(e) => return Err(e.message),
        };
        let data = out.get("data").and_then(Value::as_array).cloned().unwrap_or_default();
        model.count_videos(data.len());
        let first = data.first().cloned().unwrap_or(Value::Null);
        let timing = out.get("timing").and_then(Value::as_object).cloned().unwrap_or_default();
        let seconds = timing.get("seconds").and_then(Value::as_f64).unwrap_or(0.0);
        Ok(format!(
            "Generated a video with {} ({}x{}, {} frames at {} fps, seed {}, {} s):\n![generated video]({})\nThe clip is shown to the user in the chat.",
            model.id(),
            first.num("width", 0),
            first.num("height", 0),
            first.num("frames", 0),
            javafmt::double_to_string(first.dbl("fps", 0.0)),
            first.num("seed", 0),
            format_fixed_0(seconds),
            first.str("url", "")
        ))
    }
}
