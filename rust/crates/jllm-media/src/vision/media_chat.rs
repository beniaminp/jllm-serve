//! Port of `vision/MediaChat.java`: a message's content is text in which every picture stands for itself as [`MARK`]
//! (U+FFFC, `Tokenizer.IMAGE_MARK_TEXT`), in reading order; [`render`] applies the engine's chat template and expands
//! the pictures through the engine's vision context.
#![forbid(unsafe_code)]

use super::rgb::Rgb;
use jllm_base::{Error, Result};
use jllm_engine::engine::{Engine, EngineError, MediaPrompt, VisionImage};
use jllm_tokenizer::chat_template::Message;

/// What stands for one picture in a message's content.
pub const MARK: &str = "\u{FFFC}";

/// Text typed by a user or a client can contain U+FFFC itself; it must not become a picture.
pub fn strip_marks(text: &str) -> String {
    text.replace(MARK, "")
}

fn engine_err(e: EngineError) -> Error {
    match e {
        EngineError::InvalidArgument(m) => Error::invalid(m),
        EngineError::Base(e) => e,
        EngineError::Io(e) => Error::Io(e),
        EngineError::Overloaded(m) => Error::Io(std::io::Error::other(m)),
        EngineError::Abandoned => Error::Io(std::io::Error::other("abandoned")),
    }
}

/// Renders `messages` with the engine's chat template and expands the pictures.
///
/// `images` are the pictures in the order their marks appear in the messages. Errors when the model has no vision
/// projector or the marks and pictures do not match (`IllegalArgumentException` in Java).
pub fn render(engine: &Engine, messages: &[Message], thinking: bool, images: &[Rgb]) -> Result<MediaPrompt> {
    let v = engine
        .vision()
        .ok_or_else(|| Error::invalid("this model cannot see images: no vision projector (mmproj) is loaded with it"))?;
    let rendered = engine.render_chat(messages, thinking, None).map_err(engine_err)?;
    let ids = engine.prepare_prompt(&rendered).map_err(engine_err)?;
    let refs: Vec<VisionImage<'_>> = images
        .iter()
        .map(|r| VisionImage { width: r.width, height: r.height, data: &r.data })
        .collect();
    v.build(&ids, &refs).map_err(engine_err)
}
