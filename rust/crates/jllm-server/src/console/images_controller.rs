//! Port of `web/api/ImagesController.java`: `POST /api/images` takes a picture file (PNG, JPEG, GIF, BMP), keeps
//! it for the `describe_image` tool and answers with the clip id and size.
#![forbid(unsafe_code)]

use super::chat_support;
use super::ConsoleState;
use crate::request::Request;
use crate::response::Response;
use jllm_base::{json, Value};
use std::io;

/// Handles `/api/images`; returns `Ok(true)` when the path was answered.
pub fn handle(state: &ConsoleState, req: &Request, res: &mut Response) -> io::Result<bool> {
    if req.path != "/api/images" {
        return Ok(false);
    }
    if req.method != "POST" {
        chat_support::send_error(res, 405, "use POST", "invalid_request_error", None)?;
        return Ok(true);
    }
    let s = state.settings.current();
    let max = s.get_long("vision.max-image-bytes").unwrap_or(33_554_432);
    let bytes = &req.body;
    if bytes.len() as i64 > max {
        chat_support::send_error(
            res,
            413,
            &format!("the picture is larger than the limit of {max} bytes (vision.max-image-bytes)"),
            "invalid_request_error",
            None,
        )?;
        return Ok(true);
    }
    let max_pixels = s.get_long("vision.max-image-pixels").unwrap_or(100_000_000);
    let mut store = state.chat_images.lock().unwrap_or_else(|e| e.into_inner());
    match store.put(bytes, max_pixels) {
        Ok(id) => {
            let body = Value::obj([
                ("id", Value::Str(id)),
                ("bytes", Value::Long(bytes.len() as i64)),
            ]);
            chat_support::send(res, 200, &json::write(&body))?;
        }
        Err(message) => {
            chat_support::send_error(res, 400, &message, "invalid_request_error", None)?;
        }
    }
    Ok(true)
}
