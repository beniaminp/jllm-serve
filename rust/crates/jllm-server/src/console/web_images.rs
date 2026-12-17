//! Port of `web/chat/WebImages.java`: pictures in the console's chat requests (`image_url` / `input_image` content
//! parts decoded or fetched under the Tools tab's fetch rules, checked against the loaded model, and expanded into
//! the prompt's picture spans).
#![forbid(unsafe_code)]

use super::chat_support::RequestError;
use indexmap::IndexMap;
use jllm_base::{Settings, Value};
use jllm_engine::engine::{Engine, MediaPrompt, VisionImage};
use jllm_media::vision::image_parts;
use jllm_media::vision::{BadImage, Extracted, ImageFetcher, Rgb};

const NO_VISION: &str = "this model cannot see images: it was loaded without a vision projector (mmproj). Load a vision-language GGUF model together with its mmproj file (Models tab: projector)";

/// Replaces the picture parts of `messages` by marks and returns the decoded pictures.
pub fn extract(
    messages: &[Value],
    engine: &Engine,
    s: &Settings,
    allow_private: bool,
) -> Result<Extracted, RequestError> {
    if engine.vision().is_none() {
        return Err(RequestError::invalid(NO_VISION));
    }
    let max_bytes = s.get_long("vision.max-image-bytes").unwrap_or(33_554_432);
    let max_pixels = s.get_long("vision.max-image-pixels").unwrap_or(100_000_000);
    let fetcher = ImageFetcher::new(allow_private, max_bytes);
    image_parts::extract(messages, Some(&fetcher), max_bytes, max_pixels)
        .map_err(|BadImage(m)| RequestError::invalid(m))
}

/// The request body with its messages replaced (the other fields are shared).
pub fn with_messages(body: &IndexMap<String, Value>, messages: Vec<Value>) -> IndexMap<String, Value> {
    let mut copy = body.clone();
    copy.insert("messages".into(), Value::Array(messages));
    copy
}

/// The prompt for the engine: `ids` (rendered by the chat template, with one mark per picture) expanded with the
/// pictures' tokens, after checking that the context has room for it and for at least one answer token.
pub fn prompt(engine: &Engine, ids: &[i32], images: &[Rgb]) -> Result<MediaPrompt, RequestError> {
    let vision = engine.vision().ok_or_else(|| RequestError::invalid(NO_VISION))?;
    let prepared = engine
        .prepare_prompt(ids)
        .map_err(|e| RequestError::invalid(e.to_string()))?;
    let views: Vec<VisionImage<'_>> = images
        .iter()
        .map(|r| VisionImage { width: r.width, height: r.height, data: &r.data })
        .collect();
    let mp = vision
        .build(&prepared, &views)
        .map_err(|e| RequestError::invalid(e.to_string()))?;
    let ctx = engine.model().context_length();
    if mp.len() >= ctx {
        return Err(RequestError::context_exceeded(format!(
            "prompt has {} tokens (with the pictures), context is {ctx} (at least one token must be left for the completion); send smaller pictures, lower vision.image-max-tokens or load the model with a larger context",
            mp.len()
        )));
    }
    Ok(mp)
}

/// `ImageParts.hasImages(messages)` (re-exported so controllers need only this module and `value`).
pub fn has_images(messages: &[Value]) -> bool {
    image_parts::has_images(messages)
}
