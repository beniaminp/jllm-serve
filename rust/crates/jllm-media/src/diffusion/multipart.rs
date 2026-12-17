//! Port of `diffusion/Multipart.java`: the small `multipart/form-data` reader used by the image edit endpoints
//! (the OpenAI SDKs send the picture and mask as file parts next to text fields). Parts stay in memory; the server
//! bounds the whole body. A repeated field keeps the first part and insertion order is kept.

#![forbid(unsafe_code)]

/// One part: a text field (`filename == None`) or an uploaded file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub name: String,
    pub filename: Option<String>,
    pub content_type: Option<String>,
    pub data: Vec<u8>,
}

impl Part {
    /// Java `Part.text()`: UTF-8 with replacement characters for malformed input.
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.data).into_owned()
    }
}

/// The parts of one body in wire order.
#[derive(Clone, Debug, Default)]
pub struct Parts {
    parts: Vec<Part>,
}

impl Parts {
    pub fn get(&self, name: &str) -> Option<&Part> {
        self.parts.iter().find(|p| p.name == name)
    }

    pub fn values(&self) -> impl Iterator<Item = &Part> {
        self.parts.iter()
    }

    pub fn len(&self) -> usize {
        self.parts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.parts.is_empty()
    }
}

/// The boundary of a `multipart/form-data; boundary=...` content type, or `None` if it is not one.
pub fn boundary(content_type: Option<&str>) -> Option<String> {
    let ct = content_type?;
    if !ct.to_lowercase().starts_with("multipart/form-data") {
        return None;
    }
    for p in ct.split(';') {
        let t = p.trim();
        if t.to_lowercase().starts_with("boundary=") {
            let mut b = t[9..].trim();
            if b.len() >= 2 && b.starts_with('"') && b.ends_with('"') {
                b = &b[1..b.len() - 1];
            }
            return Some(b.to_string());
        }
    }
    None
}

/// Parses a multipart body into parts by field name (a repeated name keeps the first part).
pub fn parse(body: &[u8], boundary: &str) -> Parts {
    let delim = format!("--{boundary}").into_bytes();
    let mut parts: Vec<Part> = Vec::new();
    let mut pos = index_of(body, &delim, 0);
    while let Some(p) = pos {
        let mut start = p + delim.len();
        if start + 1 < body.len() && body[start] == b'-' && body[start + 1] == b'-' {
            break;
        }
        if start + 1 < body.len() && body[start] == b'\r' && body[start + 1] == b'\n' {
            start += 2;
        }
        let Some(next) = index_of(body, &delim, start) else { break };
        let mut end = next;
        if end >= 2 && body[end - 2] == b'\r' && body[end - 1] == b'\n' {
            end -= 2;
        }
        let header_end = index_of(body, b"\r\n\r\n", start);
        if let Some(he) = header_end
            && he < end
        {
            let headers = String::from_utf8_lossy(&body[start..he]);
            let mut name: Option<String> = None;
            let mut filename: Option<String> = None;
            let mut content_type: Option<String> = None;
            for line in headers.split("\r\n") {
                let lower = line.to_lowercase();
                if lower.starts_with("content-disposition:") {
                    name = param(line, "name");
                    filename = param(line, "filename");
                } else if lower.starts_with("content-type:") {
                    content_type = Some(line[13..].trim().to_string());
                }
            }
            if let Some(name) = name
                && !parts.iter().any(|p| p.name == name)
            {
                let data = body[he + 4..end].to_vec();
                parts.push(Part { name, filename, content_type, data });
            }
        }
        pos = Some(next);
    }
    Parts { parts }
}

fn param(header: &str, key: &str) -> Option<String> {
    let k = format!("{key}=");
    let mut i = 0usize;
    loop {
        let found = header[i..].find(&k)?;
        i += found;
        if i == 0 || matches!(header.as_bytes()[i - 1], b' ' | b';') {
            break;
        }
        i += k.len();
    }
    i += k.len();
    let rest = &header[i..];
    if let Some(stripped) = rest.strip_prefix('"') {
        let j = stripped.find('"')?;
        return Some(stripped[..j].to_string());
    }
    let j = rest.find(';').unwrap_or(rest.len());
    Some(rest[..j].trim().to_string())
}

fn index_of(a: &[u8], b: &[u8], from: usize) -> Option<usize> {
    if b.is_empty() || from > a.len() || b.len() > a.len() {
        return None;
    }
    let last = a.len() - b.len();
    for i in from..=last {
        if &a[i..i + b.len()] == b {
            return Some(i);
        }
    }
    None
}
