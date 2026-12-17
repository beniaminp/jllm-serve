//! Port of `web/tools/DescribeImageTool.java`: `describe_image` lets a text-only model ask a loaded vision-language
//! model about a picture (an http(s) URL, a `data:` URL, or an id from `POST /api/images`). Uses V3's `MediaChat`
//! renderer and the engine's `generate_media`.
#![forbid(unsafe_code)]

use super::builtin_tools::{arg_str, arg_str_null};
use super::chat_images::ChatImageStore;
use super::chat_support::{is_java_blank, strip_java};
use super::loaded_model::LoadedModel;
use super::model_manager::ModelManager;
use super::settings_service::SettingsService;
use super::tools::{Tool, ToolsConfig};
use indexmap::IndexMap;
use jllm_base::Value;
use jllm_engine::engine::Decoding;
use jllm_engine::sampling::SamplingParams;
use jllm_media::vision::image_parts;
use jllm_media::vision::media_chat::{self, MARK};
use jllm_media::vision::{ImageFetcher, Rgb};
use jllm_tokenizer::chat_template::Message;
use std::sync::Arc;

const DEFAULT_QUESTION: &str = "Describe this image in detail.";

/// `DescribeImageTool`.
pub struct DescribeImageTool {
    models: Arc<ModelManager>,
    settings: Arc<SettingsService>,
    store: Arc<ChatImageStore>,
    config: Arc<ToolsConfig>,
}

impl DescribeImageTool {
    pub fn new(
        models: Arc<ModelManager>,
        settings: Arc<SettingsService>,
        store: Arc<ChatImageStore>,
        config: Arc<ToolsConfig>,
    ) -> DescribeImageTool {
        DescribeImageTool { models, settings, store, config }
    }

    fn pick_model(&self, id: Option<String>) -> Result<Arc<LoadedModel>, String> {
        if let Some(id) = id
            && !is_java_blank(&id)
        {
            let stripped = strip_java(&id);
            let Some(m) = self.models.loaded().into_iter().find(|x| x.id() == stripped) else {
                return Err(format!("model '{id}' is not loaded"));
            };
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

    fn load_image(&self, reference: &str, max_bytes: i64, max_pixels: i64) -> Result<Rgb, String> {
        if reference.starts_with("img-") {
            return self.store.get(reference).ok_or_else(|| {
                format!("no uploaded image {reference} (unknown or evicted: upload it again)")
            });
        }
        let allow_private = self.config.general().fetch.allow_private_addresses;
        let fetcher = ImageFetcher::new(allow_private, max_bytes);
        image_parts::load(reference, Some(&fetcher), max_bytes, max_pixels).map_err(|e| e.0)
    }
}

impl Tool for DescribeImageTool {
    fn name(&self) -> &str {
        "describe_image"
    }
    fn description(&self) -> &str {
        "Look at an image with a vision model and answer a question about it (read text in it, describe it, count things). The image is an http(s) URL, a data: URL or the id of an uploaded image. Needs a vision-language model to be loaded."
    }
    fn parameters(&self) -> Value {
        Value::obj([
            ("type", Value::Str("object".into())),
            (
                "properties",
                Value::obj([
                    (
                        "image",
                        Value::obj([
                            ("type", Value::Str("string".into())),
                            (
                                "description",
                                Value::Str("the image: an http(s) URL, a data: URL or an uploaded image id (img-...)".into()),
                            ),
                        ]),
                    ),
                    (
                        "question",
                        Value::obj([
                            ("type", Value::Str("string".into())),
                            (
                                "description",
                                Value::Str("what to find out about the image (default: describe it)".into()),
                            ),
                        ]),
                    ),
                    (
                        "model",
                        Value::obj([
                            ("type", Value::Str("string".into())),
                            (
                                "description",
                                Value::Str("id of the loaded vision model to ask (default: any that can see)".into()),
                            ),
                        ]),
                    ),
                ]),
            ),
            ("required", Value::Array(vec![Value::Str("image".into())])),
        ])
    }
    fn source(&self) -> &str {
        "builtin"
    }
    fn call(&self, args: &IndexMap<String, Value>) -> Result<String, String> {
        let reference = strip_java(arg_str(args, "image", "")).to_string();
        if reference.is_empty() {
            return Err("the argument \"image\" is required (a URL or an uploaded image id)".into());
        }
        let mut question = strip_java(arg_str(args, "question", DEFAULT_QUESTION)).to_string();
        if question.is_empty() {
            question = DEFAULT_QUESTION.to_string();
        }
        let s = self.settings.current();
        let model = self.pick_model(arg_str_null(args, "model"))?;
        let max_bytes = s.get_long("vision.max-image-bytes").map_err(|e| e.to_string())?;
        let max_pixels = s.get_long("vision.max-image-pixels").map_err(|e| e.to_string())?;
        let img = self.load_image(&reference, max_bytes, max_pixels)?;
        let lease = model.lease().map_err(|e| e.message().to_string())?;
        let engine = model.engine();
        let messages = [Message::new(
            "user",
            format!("{MARK}{}", media_chat::strip_marks(&question)),
        )];
        let mp = media_chat::render(engine, &messages, false, std::slice::from_ref(&img)).map_err(|e| e.to_string())?;
        let ctx = engine.model().context_length() as i32;
        let max_new = 1i32.max(512i32.min(ctx - mp.len() as i32 - 1));
        let p = SamplingParams::new(0.2, 20, 0.9, 0.0, 1.05, 0.0, 0.0, -1, max_new, Vec::new())
            .map_err(|e| e.to_string())?;
        let slot = model.pick(mp.identity()).map_err(|e| e.to_string())?;
        let r = slot
            .engine()
            .generate_media(&mp, &p, &Decoding::none(), 1, None, &|| model.closing())
            .map_err(|e| e.to_string())?
            .into_iter()
            .next()
            .ok_or_else(|| "the vision model returned no completion".to_string())?;
        model.record_slot(&slot, &r.stats);
        drop(slot);
        drop(lease);
        let text = strip_java(&r.text).to_string();
        if text.is_empty() {
            Ok("(the vision model returned no text)".into())
        } else {
            Ok(text)
        }
    }
}
