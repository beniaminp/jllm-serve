//! Port of `web/models/HfLink.java`: what a model link points at (Hub repository, tree revision, blob GGUF file,
//! `owner/name:QUANT`, or local `.gguf`).
#![forbid(unsafe_code)]

use jllm_base::javafmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HfLink {
    /// `owner/name`, or the local file's path when `local`.
    pub repo: String,
    pub revision: Option<String>,
    pub file: Option<String>,
    pub quant: Option<String>,
    pub local: bool,
}

fn name_char_ok(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-')
}

fn valid_name(s: &str) -> bool {
    let mut it = s.chars();
    let Some(first) = it.next() else { return false };
    if !first.is_ascii_alphanumeric() {
        return false;
    }
    it.all(name_char_ok)
}

fn decode(s: &str) -> String {
    // URLDecoder.decode(s.replace("+", "%2B"), UTF_8): '+' stays a plus sign, %XX is a UTF-8 byte.
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = |b: u8| -> Option<u8> {
                match b {
                    b'0'..=b'9' => Some(b - b'0'),
                    b'a'..=b'f' => Some(b - b'a' + 10),
                    b'A'..=b'F' => Some(b - b'A' + 10),
                    _ => None,
                }
            };
            if let (Some(h), Some(l)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push(h * 16 + l);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn is_windows_path(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 3
        && b[0].is_ascii_alphabetic()
        && b[1] == b':'
        && (b[2] == b'\\' || b[2] == b'/')
}

impl HfLink {
    pub fn parse(link: Option<&str>) -> Result<HfLink, jllm_base::Error> {
        let Some(link) = link else {
            return Err(jllm_base::Error::invalid("a Hugging Face link or repository name is required"));
        };
        if link.trim_matches(|c: char| c <= ' ').is_empty() {
            return Err(jllm_base::Error::invalid("a Hugging Face link or repository name is required"));
        }
        let original = link;
        let mut s = javafmt::trim(link).to_string();
        let low = s.to_lowercase();
        if low.ends_with(".gguf")
            && (s.starts_with('/') || s.starts_with("./") || s.starts_with('~') || is_windows_path(&s))
        {
            if let Some(rest) = s.strip_prefix('~') {
                let home = std::env::var("HOME").unwrap_or_default();
                s = format!("{home}{rest}");
            }
            return Ok(HfLink { repo: s, revision: None, file: None, quant: None, local: true });
        }
        for prefix in ["https://", "http://"] {
            if s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix) {
                s = s[prefix.len()..].to_string();
                break;
            }
        }
        let lower = s.to_lowercase();
        for prefix in ["huggingface.co/", "hf.co/"] {
            if lower.starts_with(prefix) {
                s = s[prefix.len()..].to_string();
                break;
            }
            let www = format!("www.{prefix}");
            if lower.starts_with(&www) {
                s = s[www.len()..].to_string();
                break;
            }
        }
        if let Some(q) = s.find('?') {
            s.truncate(q);
        }
        if let Some(hash) = s.find('#') {
            s.truncate(hash);
        }
        while s.ends_with('/') {
            s.pop();
        }
        if s.starts_with("datasets/") || s.starts_with("spaces/") {
            return Err(jllm_base::Error::invalid(format!("not a model repository: {original}")));
        }
        if let Some(rest) = s.strip_prefix("models/") {
            s = rest.to_string();
        }
        let mut parts: Vec<&str> = s.split('/').collect();
        while parts.last().is_some_and(|p| p.is_empty()) {
            parts.pop();
        }
        if parts.len() < 2 {
            return Err(jllm_base::Error::invalid(format!(
                "expected owner/name or a huggingface.co model link, got '{original}'"
            )));
        }
        let owner = parts[0].to_string();
        let mut name = parts[1].to_string();
        let mut quant = None;
        if let Some(colon) = name.find(':')
            && parts.len() == 2
        {
            let q = name[colon + 1..].to_string();
            name.truncate(colon);
            if q.is_empty() || !q.chars().all(name_char_ok) {
                return Err(jllm_base::Error::invalid(format!(
                    "invalid quantization label '{q}' in {original}"
                )));
            }
            quant = Some(q);
        }
        if !valid_name(&owner) || !valid_name(&name) {
            return Err(jllm_base::Error::invalid(format!(
                "invalid repository name '{owner}/{name}' in {original}"
            )));
        }
        let repo = format!("{owner}/{name}");
        let mut revision = None;
        let mut file = None;
        if parts.len() > 2 {
            let kind = parts[2];
            if parts.len() < 4 {
                return Err(jllm_base::Error::invalid(format!("unsupported link: {original}")));
            }
            revision = Some(decode(parts[3]));
            match kind {
                "tree" => {}
                "blob" | "resolve" => {
                    if parts.len() < 5 {
                        return Err(jllm_base::Error::invalid(format!("the link names no file: {original}")));
                    }
                    let f = decode(&parts[4..].join("/"));
                    if f.to_lowercase().ends_with(".gguf") {
                        file = Some(f);
                    }
                }
                _ => {
                    return Err(jllm_base::Error::invalid(format!(
                        "unsupported link: {original} (use the model page, a /tree/<revision> or a /blob/<revision>/<file>.gguf link)"
                    )));
                }
            }
        }
        Ok(HfLink { repo, revision, file, quant, local: false })
    }

    /// The default id of a model loaded from this link.
    pub fn default_id(&self) -> String {
        if self.local {
            let base = self.repo.rsplit('/').next().unwrap_or(&self.repo);
            return strip_gguf(base);
        }
        if let Some(file) = &self.file {
            let base = file.rsplit('/').next().unwrap_or(file);
            return format!("{}:{}", self.repo, strip_gguf(base));
        }
        match &self.quant {
            Some(q) => format!("{}:{q}", self.repo),
            None => self.repo.clone(),
        }
    }
}

fn strip_gguf(s: &str) -> String {
    if s.len() >= 5 && s[s.len() - 5..].eq_ignore_ascii_case(".gguf") {
        s[..s.len() - 5].to_string()
    } else {
        s.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repository_forms() {
        for s in [
            "Qwen/Qwen3-0.6B",
            "https://huggingface.co/Qwen/Qwen3-0.6B",
            "huggingface.co/Qwen/Qwen3-0.6B/",
            "https://hf.co/Qwen/Qwen3-0.6B",
            "https://huggingface.co/Qwen/Qwen3-0.6B?library=transformers",
            "https://huggingface.co/models/Qwen/Qwen3-0.6B",
        ] {
            let l = HfLink::parse(Some(s)).unwrap_or_else(|e| panic!("{s}: {e}"));
            assert_eq!(l.repo, "Qwen/Qwen3-0.6B", "{s}");
            assert_eq!(l.revision, None, "{s}");
            assert_eq!(l.file, None, "{s}");
            assert_eq!(l.quant, None, "{s}");
            assert!(!l.local, "{s}");
            assert_eq!(l.default_id(), "Qwen/Qwen3-0.6B");
        }
    }

    #[test]
    fn revision_and_file() {
        let tree = HfLink::parse(Some("https://huggingface.co/Qwen/Qwen3-0.6B/tree/refs%2Fpr%2F3")).unwrap();
        assert_eq!(tree.revision.as_deref(), Some("refs/pr/3"));

        let blob = HfLink::parse(Some(
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/blob/main/Qwen3-0.6B-Q4_K_M.gguf",
        ))
        .unwrap();
        assert_eq!(blob.repo, "unsloth/Qwen3-0.6B-GGUF");
        assert_eq!(blob.revision.as_deref(), Some("main"));
        assert_eq!(blob.file.as_deref(), Some("Qwen3-0.6B-Q4_K_M.gguf"));
        assert_eq!(blob.default_id(), "unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q4_K_M");

        let resolve = HfLink::parse(Some(
            "https://huggingface.co/a/b-GGUF/resolve/v1/sub/dir/x-Q8_0.gguf?download=true",
        ))
        .unwrap();
        assert_eq!(resolve.file.as_deref(), Some("sub/dir/x-Q8_0.gguf"));
        assert_eq!(resolve.revision.as_deref(), Some("v1"));

        let config = HfLink::parse(Some("https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json")).unwrap();
        assert_eq!(config.file, None);
    }

    #[test]
    fn quant_label_and_local() {
        let q = HfLink::parse(Some("hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M")).unwrap();
        assert_eq!(q.repo, "unsloth/Qwen3-0.6B-GGUF");
        assert_eq!(q.quant.as_deref(), Some("Q4_K_M"));
        assert_eq!(q.default_id(), "unsloth/Qwen3-0.6B-GGUF:Q4_K_M");

        let local = HfLink::parse(Some("/models/Llama-3.2-1B-Q8_0.gguf")).unwrap();
        assert!(local.local);
        assert_eq!(local.default_id(), "Llama-3.2-1B-Q8_0");
    }

    #[test]
    fn rejects() {
        for s in [
            "",
            "just-a-name",
            "https://huggingface.co/datasets/a/b",
            "https://huggingface.co/a/b/discussions/1",
            "a/../b",
        ] {
            assert!(HfLink::parse(Some(s)).is_err(), "{s}");
        }
        assert!(HfLink::parse(None).is_err());
    }
}
