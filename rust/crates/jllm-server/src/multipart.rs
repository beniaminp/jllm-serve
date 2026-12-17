//! One shared `multipart/form-data` reader replacing the two Java classes `diffusion/Multipart.java` and
//! `audio/Multipart.java`.
//!
//! Both are small in-memory readers with slightly different rules, which are kept exactly:
//!
//! * the audio variant ([`is`], [`parse`], [`find`], [`field`]) validates (missing boundary, missing part headers,
//!   unterminated part), keeps repeated names in order, accepts LF-only line endings and escaped `name="..."` values;
//! * the diffusion variant ([`boundary`], [`parse_form`]) is lenient (no errors), returns the first part of each
//!   name and only accepts CRLF, as `POST /v1/images/edits` of the OpenAI SDKs needs.
//!
//! A part is kept in memory; the whole body is bounded by the HTTP server's body limit.
#![forbid(unsafe_code)]

use jllm_base::javafmt::trim;
use jllm_tokenizer::javatext::decode_utf8;

/// One part: a text field (`filename == None`) or an uploaded file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub name: String,
    pub filename: Option<String>,
    pub content_type: Option<String>,
    pub data: Vec<u8>,
}

impl Part {
    /// The part's bytes as UTF-8 (malformed bytes become U+FFFD, as Java's `new String(data, UTF_8)`).
    pub fn text(&self) -> String {
        decode_utf8(&self.data)
    }
}

fn index_of(a: &[u8], b: &[u8], from: usize) -> Option<usize> {
    if b.is_empty() {
        return Some(from.min(a.len()));
    }
    if from > a.len() || b.len() > a.len() - from {
        return None;
    }
    (from..=a.len() - b.len()).find(|&i| &a[i..i + b.len()] == b)
}

fn latin1(s: &str) -> Vec<u8> {
    s.chars().map(|c| if (c as u32) < 256 { c as u32 as u8 } else { b'?' }).collect()
}

/// The boundary of a `multipart/form-data; boundary=...` content type, or `None` if it is not one
/// (`diffusion/Multipart.boundary`).
pub fn boundary(content_type: Option<&str>) -> Option<String> {
    let ct = content_type?;
    if !ct.to_lowercase().starts_with("multipart/form-data") {
        return None;
    }
    for p in ct.split(';') {
        let t = trim(p);
        if t.to_lowercase().starts_with("boundary=") {
            let mut b = trim(&t[9..]).to_string();
            if b.chars().count() >= 2 && b.starts_with('"') && b.ends_with('"') {
                b = b[1..b.len() - 1].to_string();
            }
            return Some(b);
        }
    }
    None
}

/// True for a `Content-Type` header value of `multipart/form-data` (`audio/Multipart.is`).
pub fn is(content_type: Option<&str>) -> bool {
    content_type.is_some_and(|ct| ct.to_lowercase().starts_with("multipart/form-data"))
}

/// `diffusion/Multipart.parse`: lenient, the first part of each name (insertion order kept).
pub fn parse_form(body: &[u8], boundary: &str) -> Vec<Part> {
    let delim = latin1(&format!("--{boundary}"));
    let mut out: Vec<Part> = Vec::new();
    let mut pos = index_of(body, &delim, 0);
    while let Some(p) = pos {
        let mut start = p + delim.len();
        if start + 1 < body.len() && body[start] == b'-' && body[start + 1] == b'-' {
            break; // closing delimiter
        }
        if start + 1 < body.len() && body[start] == b'\r' && body[start + 1] == b'\n' {
            start += 2;
        }
        let Some(next) = index_of(body, &delim, start) else {
            break;
        };
        let mut end = next;
        if end >= 2 && body[end - 2] == b'\r' && body[end - 1] == b'\n' {
            end -= 2;
        }
        if let Some(header_end) = index_of(body, b"\r\n\r\n", start)
            && header_end < end {
                let headers = String::from_utf8_lossy(&body[start..header_end]).into_owned();
                let mut name: Option<String> = None;
                let mut filename: Option<String> = None;
                let mut ctype: Option<String> = None;
                for line in headers.split("\r\n") {
                    let lower = line.to_lowercase();
                    if lower.starts_with("content-disposition:") {
                        name = param_diffusion(line, "name");
                        filename = param_diffusion(line, "filename");
                    } else if lower.starts_with("content-type:") {
                        ctype = Some(trim(&line[13..]).to_string());
                    }
                }
                if let Some(name) = name
                    && !out.iter().any(|p| p.name == name) {
                        out.push(Part {
                            name,
                            filename,
                            content_type: ctype,
                            data: body[header_end + 4..end].to_vec(),
                        });
                    }
            }
        pos = Some(next);
    }
    out
}

fn param_diffusion(header: &str, key: &str) -> Option<String> {
    let k = format!("{key}=");
    let mut i = 0usize;
    loop {
        let rel = header[i..].find(&k)?;
        let at = i + rel;
        // whole word: the previous character is a space or a semicolon (so "name=" does not match "filename=")
        if at == 0 || header[..at].ends_with(' ') || header[..at].ends_with(';') {
            i = at;
            break;
        }
        i = at + k.len();
    }
    i += k.len();
    if header[i..].starts_with('"') {
        let j = header[i + 1..].find('"')?;
        return Some(header[i + 1..i + 1 + j].to_string());
    }
    let rest = &header[i..];
    let end = rest.find(';').unwrap_or(rest.len());
    Some(trim(&rest[..end]).to_string())
}

/// `audio/Multipart.parse`: validates and keeps every part in order.
pub fn parse(content_type: &str, body: &[u8]) -> Result<Vec<Part>, String> {
    let mut boundary: Option<String> = None;
    for p in content_type.split(';') {
        let t = trim(p);
        if t.to_lowercase().starts_with("boundary=") {
            let mut b = trim(&t[9..]).to_string();
            if b.chars().count() >= 2 && b.starts_with('"') && b.ends_with('"') {
                b = b[1..b.len() - 1].to_string();
            }
            boundary = Some(b);
        }
    }
    let Some(boundary) = boundary else {
        return Err("multipart body without a boundary".into());
    };
    if boundary.is_empty() {
        return Err("multipart body without a boundary".into());
    }
    let delim = latin1(&format!("--{boundary}"));
    let mut parts: Vec<Part> = Vec::new();
    let Some(mut pos) = index_of(body, &delim, 0) else {
        return Err("multipart body: boundary not found".into());
    };
    loop {
        let p = pos;
        let mut start = p + delim.len();
        if start + 1 < body.len() && body[start] == b'-' && body[start + 1] == b'-' {
            break; // the closing delimiter
        }
        if start + 1 >= body.len() {
            break;
        }
        if body[start] == b'\r' && body[start + 1] == b'\n' {
            start += 2;
        } else if body[start] == b'\n' {
            start += 1;
        }
        let (headers_end, skip) = match index_of(body, b"\r\n\r\n", start) {
            Some(h) => (h, 4usize),
            None => match index_of(body, b"\n\n", start) {
                Some(h) => (h, 2usize),
                None => return Err("multipart part without headers".into()),
            },
        };
        let headers = String::from_utf8_lossy(&body[start..headers_end]).into_owned();
        let data_start = headers_end + skip;
        let Some(next) = index_of(body, &delim, data_start) else {
            return Err("multipart part is not terminated".into());
        };
        let mut data_end = next;
        if data_end >= 2 && body[data_end - 2] == b'\r' && body[data_end - 1] == b'\n' {
            data_end -= 2;
        } else if data_end >= 1 && body[data_end - 1] == b'\n' {
            data_end -= 1;
        }
        let mut name: Option<String> = None;
        let mut filename: Option<String> = None;
        let mut ctype: Option<String> = None;
        for line in headers.split('\n') {
            let line = line.strip_suffix('\r').unwrap_or(line);
            let l = line.to_lowercase();
            if l.starts_with("content-disposition:") {
                name = param_audio(line, "name");
                filename = param_audio(line, "filename");
            } else if l.starts_with("content-type:") {
                ctype = Some(trim(&line[13..]).to_string());
            }
        }
        if let Some(name) = name {
            parts.push(Part {
                name,
                filename,
                content_type: ctype,
                data: body[data_start..data_end].to_vec(),
            });
        }
        pos = next;
    }
    Ok(parts)
}

fn param_audio(header: &str, key: &str) -> Option<String> {
    let k = format!("{key}=\"");
    let lower = header.to_lowercase();
    let mut i = lower.find(&format!(" {k}"));
    if i.is_none() {
        i = lower.find(&format!(";{k}"));
    }
    let i = i?;
    let chars: Vec<char> = header.chars().collect();
    let s = i + 1 + k.chars().count();
    let mut sb = String::new();
    let mut j = s;
    while j < chars.len() {
        let c = chars[j];
        if c == '\\' && j + 1 < chars.len() {
            j += 1;
            sb.push(chars[j]);
        } else if c == '"' {
            break;
        } else {
            sb.push(c);
        }
        j += 1;
    }
    Some(sb)
}

/// The first part called `name`, or `None`.
pub fn find<'a>(parts: &'a [Part], name: &str) -> Option<&'a Part> {
    parts.iter().find(|p| p.name == name)
}

/// The text of the field `name`, or `None`.
pub fn field(parts: &[Part], name: &str) -> Option<String> {
    find(parts, name).map(Part::text)
}
