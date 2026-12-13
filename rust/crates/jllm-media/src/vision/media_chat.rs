//! Port of the engine-free part of `vision/MediaChat.java`.
//!
//! A chat message's content is text in which every picture stands for itself as [`MARK`] (U+FFFC,
//! `Tokenizer.IMAGE_MARK_TEXT`), in reading order. `MediaChat.render` (chat template + the engine's vision context)
//! needs the engine and is a later work package (V2/E*): `unimplemented` here by being absent.

/// What stands for one picture in a message's content.
pub const MARK: &str = "\u{FFFC}";

/// Text typed by a user or a client can contain U+FFFC itself; it must not become a picture.
pub fn strip_marks(text: &str) -> String {
    text.replace(MARK, "")
}
