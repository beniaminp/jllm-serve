//! Port of `vision/ImageParts.java`: the picture parts of an OpenAI chat request.
//!
//! A message's `content` may be an array of parts: `{"type":"text","text":...}` and
//! `{"type":"image_url","image_url":{"url":...}}` (a `data:` URL with base64, or an `http(s)` URL the server
//! fetches). [`extract`] turns each message with parts into a plain string content in which every picture is a
//! [`MARK`], in reading order, and returns the decoded pictures; the rest of the request handling is unchanged.
//!
//! Messages are [`jllm_base::Value`]s (the Java code uses `Map<String, Object>` / `List<Object>` from `Json`).

use super::image_decoder::{self, MAX_PIXELS};
use super::image_fetcher::{FetchError, ImageFetcher};
use super::media_chat::{strip_marks, MARK};
use super::rgb::Rgb;
use jllm_base::{javafmt, json, Value};
use std::fmt;

/// Pictures one request may carry.
pub const MAX_IMAGES: usize = 16;

/// A request error that is the client's to fix (the servers answer it with HTTP 400).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BadImage(pub String);

impl fmt::Display for BadImage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BadImage {}

/// The request's messages with picture parts replaced by marks, and the pictures in the order of the marks.
#[derive(Debug, Clone, PartialEq)]
pub struct Extracted {
    pub messages: Vec<Value>,
    pub images: Vec<Rgb>,
}

fn is_image_part(p: &Value) -> bool {
    matches!(p.get("type"), Some(Value::Str(t)) if t == "image_url" || t == "input_image")
}

/// Whether any message has an `image_url` part (checked without decoding).
pub fn has_images(messages: &[Value]) -> bool {
    messages.iter().any(|m| matches!(m.get("content"), Some(Value::Array(parts)) if parts.iter().any(is_image_part)))
}

/// `String.valueOf(object)` for a JSON value.
fn java_string_of(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "null".to_string(),
        Some(Value::Str(s)) => s.clone(),
        Some(Value::Bool(b)) => b.to_string(),
        Some(Value::Long(n)) => n.to_string(),
        Some(Value::Double(d)) => javafmt::double_to_string(*d),
        Some(Value::Float(f)) => javafmt::float_to_string(*f),
        Some(other) => json::write(other),
    }
}

/// `String.strip()`: Java's `Character.isWhitespace` (no no-break spaces, plus the ASCII controls 1C..1F).
fn is_java_whitespace(c: char) -> bool {
    match c {
        '\u{00A0}' | '\u{2007}' | '\u{202F}' => false,
        '\t' | '\n' | '\u{0B}' | '\u{0C}' | '\r' | '\u{1C}'..='\u{1F}' => true,
        c => c.is_whitespace() && c != '\u{85}',
    }
}

fn strip(s: &str) -> &str {
    s.trim_matches(is_java_whitespace)
}

/// Extracts the pictures of `messages`.
///
/// `fetcher` downloads `http(s)` URLs; `None` refuses them. `max_bytes` is the largest picture file accepted,
/// `max_pixels` the largest decoded picture (0 = the default of 100 megapixels, for both Java checks).
///
/// # Errors
/// [`BadImage`] for an unreadable picture, a URL that cannot be fetched, an image in a message that is not the user's,
/// too many pictures, or an unknown content part type.
pub fn extract(messages: &[Value], fetcher: Option<&ImageFetcher>, max_bytes: i64, max_pixels: i64) -> Result<Extracted, BadImage> {
    let mut out = Vec::with_capacity(messages.len());
    let mut images: Vec<Rgb> = Vec::new();
    for m in messages {
        let Value::Object(mm) = m else {
            out.push(m.clone());
            continue;
        };
        match mm.get("content") {
            Some(Value::Str(s)) => {
                if s.contains(MARK) {
                    // a client cannot forge a picture
                    let mut copy = mm.clone();
                    copy.insert("content".into(), Value::Str(strip_marks(s)));
                    out.push(Value::Object(copy));
                } else {
                    out.push(m.clone());
                }
            }
            Some(Value::Array(parts)) => {
                let mut sb = String::new();
                let role = java_string_of(mm.get("role"));
                for p in parts {
                    let ty = if matches!(p, Value::Object(_)) { p.str("type", "text") } else { "?" };
                    match ty {
                        "text" => sb.push_str(&strip_marks(p.str("text", ""))),
                        "image_url" | "input_image" => {
                            if role != "user" {
                                return Err(BadImage(format!("images can only be sent in user messages (got one in a \"{role}\" message)")));
                            }
                            if images.len() >= MAX_IMAGES {
                                return Err(BadImage(format!("at most {MAX_IMAGES} images per request")));
                            }
                            images.push(load(&url(p)?, fetcher, max_bytes, max_pixels)?);
                            sb.push_str(MARK);
                        }
                        other => {
                            return Err(BadImage(format!(
                                "message content parts must be of type \"text\" or \"image_url\" (got \"{other}\"); audio and files are not supported"
                            )));
                        }
                    }
                }
                let mut copy = mm.clone();
                copy.insert("content".into(), Value::Str(sb));
                out.push(Value::Object(copy));
            }
            _ => out.push(m.clone()),
        }
    }
    Ok(Extracted { messages: out, images })
}

/// `image_url` is a string or `{"url": ..., "detail": ...}`.
fn url(part: &Value) -> Result<String, BadImage> {
    let mut v = part.get("image_url").filter(|v| !v.is_null());
    if v.is_none() {
        v = part.get("url").filter(|v| !v.is_null());
    }
    if let Some(inner @ Value::Object(_)) = v {
        v = inner.get("url").filter(|v| !v.is_null());
    }
    match v {
        Some(Value::Str(s)) if !strip(s).is_empty() => Ok(strip(s).to_string()),
        _ => Err(BadImage("an image_url part needs a \"url\"".into())),
    }
}

/// Decodes a `data:` URL or fetches an `http(s)` one.
pub fn load(url: &str, fetcher: Option<&ImageFetcher>, max_bytes: i64, max_pixels: i64) -> Result<Rgb, BadImage> {
    let cannot = |msg: String| BadImage(format!("cannot load the image{}: {msg}", if url.starts_with("data:") { String::new() } else { format!(" {url}") }));
    let bytes = if url.len() >= 5 && url.as_bytes()[..5].eq_ignore_ascii_case(b"data:") {
        image_decoder::data_url_bytes(url).map_err(|e| cannot(e.to_string()))?
    } else if let Some(f) = fetcher {
        match f.fetch(url) {
            Ok(b) => b,
            Err(FetchError::Io(m)) => return Err(cannot(m)),
            // the Java `IllegalArgumentException` of the address and scheme rules reaches the caller as it is
            Err(FetchError::Refused(m)) => return Err(BadImage(m)),
        }
    } else {
        return Err(BadImage("this server does not fetch image URLs; send the picture as a data: URL".into()));
    };
    if max_bytes > 0 && bytes.len() as i64 > max_bytes {
        return Err(BadImage(format!("the image is {} bytes, the limit is {max_bytes}", bytes.len())));
    }
    image_decoder::decode_with_limit(&bytes, if max_pixels > 0 { max_pixels } else { MAX_PIXELS }).map_err(|e| cannot(e.to_string()))
}
