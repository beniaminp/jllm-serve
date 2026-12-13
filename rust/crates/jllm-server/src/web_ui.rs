//! Port of `server/WebUi.java`: the single-file chat page served at `/`.
//!
//! The page is not copied: `build.rs` extracts the text block from the Java source, so the two servers cannot
//! drift apart.

/// The page, byte for byte `WebUi.HTML`.
pub const HTML: &str = include_str!(concat!(env!("OUT_DIR"), "/webui.html"));
