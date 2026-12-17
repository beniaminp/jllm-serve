//! Port of `web/api/ApiKeyFilter.java`: with `jllm.web.api-key` set, `/v1/**` and `/api/**` need
//! `Authorization: Bearer <key>`; the static console stays public and picture / video files fetched by `<img>` /
//! `<video>` tags are a GET capability.
#![forbid(unsafe_code)]

use super::web_properties::WebProperties;
use crate::request::Request;
use crate::response::Response;
use std::io;

const BODY: &str = "{\"error\":{\"message\":\"missing or invalid API key\",\"type\":\"invalid_request_error\",\"code\":\"invalid_api_key\"}}";

/// `ApiKeyFilter.shouldNotFilter` inverted: true when the request needs (and must present) the key.
pub fn requires_key(props: &WebProperties, req: &Request) -> bool {
    if !props.api_key_required() {
        return false;
    }
    if req.method == "OPTIONS" {
        return false;
    }
    let p = req.path.as_str();
    if !(p.starts_with("/v1/") || p.starts_with("/api/")) {
        return false;
    }
    if req.method == "GET" && (p.starts_with("/v1/images/files/") || p.starts_with("/v1/videos/files/")) {
        return false;
    }
    true
}

/// `MessageDigest.isEqual`: same length and every byte equal, with no early exit on the first mismatch.
fn key_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// The key from an `Authorization` header: `Bearer ` in any case, then Java `trim()`.
fn bearer(header: Option<&str>) -> String {
    let Some(auth) = header else { return String::new() };
    if auth.len() >= 7 && auth.as_bytes()[..7].eq_ignore_ascii_case(b"Bearer ") {
        let rest = &auth[7..];
        // Java String.trim(): characters <= U+0020
        rest.trim_matches(|c: char| c <= ' ')
            .to_string()
    } else {
        String::new()
    }
}

/// Applies the filter. Returns `Ok(true)` when the request was refused (401 written), `Ok(false)` when it may
/// continue.
pub fn check(props: &WebProperties, req: &Request, res: &mut Response) -> io::Result<bool> {
    if !requires_key(props, req) {
        return Ok(false);
    }
    let given = bearer(req.header("authorization"));
    if key_eq(props.api_key.as_bytes(), given.as_bytes()) {
        return Ok(false);
    }
    res.header("WWW-Authenticate", "Bearer");
    res.send_str(401, "application/json", BODY)?;
    Ok(true)
}
