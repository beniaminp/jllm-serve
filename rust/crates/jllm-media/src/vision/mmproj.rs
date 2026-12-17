//! Port of `vision/Mmproj.java`: finds the multimodal projector of a GGUF model: the file named by `model.mmproj`, or
//! else an `mmproj*.gguf` next to the model file or in its Hugging Face repository (downloaded when
//! `vision.auto-download` is on). Several candidates are ranked by how well the name matches the model's and then by
//! precision: F16, BF16, Q8_0, F32.
#![forbid(unsafe_code)]

use jllm_base::{Error, Result, Settings};
use jllm_model::hub::HuggingFaceHub;
use std::path::{Path, PathBuf};

fn io_err(msg: impl Into<String>) -> Error {
    Error::Io(std::io::Error::other(msg.into()))
}

/// `String.compareTo`: lexicographic over UTF-16 code units.
fn java_cmp(a: &str, b: &str) -> std::cmp::Ordering {
    a.encode_utf16().cmp(b.encode_utf16())
}

fn base_name(name: &str) -> &str {
    name.rsplit('/').next().unwrap_or(name)
}

/// The absolute form Java's `Path.toAbsolutePath()` gives (without requiring the path to exist).
fn absolute(p: &Path) -> Result<PathBuf> {
    if p.is_absolute() {
        Ok(p.to_path_buf())
    } else {
        Ok(std::env::current_dir()?.join(p))
    }
}

/// True for a file name that is a projector: `mmproj*.gguf`.
pub fn is_mmproj(name: &str) -> bool {
    let base = base_name(name).to_lowercase();
    base.starts_with("mmproj") && base.ends_with(".gguf")
}

/// The name of the best projector in `names` for the model file `model_file`, or `None` if there is none.
pub fn choose(names: &[String], model_file: Option<&str>) -> Option<String> {
    let cand: Vec<&String> = names
        .iter()
        .filter(|n| is_mmproj(n) && !n.ends_with(".incomplete"))
        .collect();
    if cand.is_empty() {
        return None;
    }
    let stem = model_file.map(stem).unwrap_or_default();
    let mut best: Option<&String> = None;
    let mut best_score = i32::MIN;
    for n in cand {
        let low = n.to_lowercase();
        let mut score = 0;
        if !stem.is_empty() && low.contains(&stem) {
            score += 100;
        }
        if low.contains("f16") && !low.contains("bf16") {
            score += 30;
        } else if low.contains("bf16") {
            score += 20;
        } else if low.contains("q8_0") {
            score += 10;
        } else if low.contains("f32") {
            score += 5;
        }
        if score > best_score || score == best_score && best.is_some_and(|b| java_cmp(n, b) == std::cmp::Ordering::Less) {
            best = Some(n);
            best_score = score;
        }
    }
    best.cloned()
}

fn is_word(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// The quant part after `[-_.]`: `f16|f32|bf16|q\d[\w]*|iq\d\w*` (case-insensitive).
fn is_quant_suffix(s: &str) -> bool {
    let l = s.to_ascii_lowercase();
    if matches!(l.as_str(), "f16" | "f32" | "bf16") {
        return true;
    }
    let b = l.as_bytes();
    if b.len() >= 2 && b[0] == b'q' && b[1].is_ascii_digit() {
        return l.chars().skip(2).all(is_word);
    }
    if b.len() >= 3 && b[0] == b'i' && b[1] == b'q' && b[2].is_ascii_digit() {
        return l.chars().skip(3).all(is_word);
    }
    false
}

/// `SmolVLM-256M-Instruct-Q8_0.gguf` to `smolvlm-256m-instruct`: the name without the quantization.
pub fn stem(model_file: &str) -> String {
    let mut base = base_name(model_file).to_string();
    if base.len() >= 5 && base[base.len() - 5..].eq_ignore_ascii_case(".gguf") {
        base.truncate(base.len() - 5);
    }
    // "-\d{5}-of-\d{5}$"
    if base.len() >= 15 {
        let b = base.as_bytes();
        let n = b.len();
        let tail = &b[n - 15..];
        let digits = |s: &[u8]| s.iter().all(u8::is_ascii_digit);
        if tail[0] == b'-' && digits(&tail[1..6]) && &tail[6..10] == b"-of-" && digits(&tail[10..15]) {
            base.truncate(n - 15);
        }
    }
    loop {
        let cut = base.char_indices().rev().find_map(|(i, c)| {
            (matches!(c, '-' | '_' | '.') && is_quant_suffix(&base[i + c.len_utf8()..])).then_some(i)
        });
        match cut {
            Some(i) => base.truncate(i),
            None => break,
        }
    }
    base.to_lowercase()
}

/// Resolves the projector for a model loaded from `model_file` (a GGUF), or returns `None` when the model has none (a
/// text-only model, or `vision.enabled=false`).
///
/// `model` is the `model.repo` the user gave (a repository id or a local path), for the Hub lookup; `hub` is the Hub
/// client, or `None` to look only on disk. Errors if `model.mmproj` names a file that cannot be found.
pub fn locate(s: &Settings, hub: Option<&HuggingFaceHub>, model: &str, model_file: &Path) -> Result<Option<PathBuf>> {
    if !s.get_bool("vision.enabled")? {
        return Ok(None);
    }
    let abs = absolute(model_file)?;
    let dir = abs.parent().map(Path::to_path_buf);
    let explicit = s.opt("model.mmproj")?.map(str::to_string);
    let revision = s.get("model.revision")?;
    let local = model.to_lowercase().ends_with(".gguf");
    let dir_str = dir.as_ref().map(|d| d.display().to_string()).unwrap_or_else(|| "null".to_string());
    if let Some(explicit) = explicit.as_deref() {
        let p = Path::new(explicit);
        if p.is_file() {
            return Ok(Some(absolute(p)?));
        }
        if let Some(d) = &dir {
            let q = d.join(explicit);
            if q.is_file() {
                return Ok(Some(q));
            }
        }
        if !local && let Some(h) = hub {
            let d = dir.as_deref().unwrap_or_else(|| Path::new("."));
            return match h.ensure(model, revision, d, explicit) {
                Ok(p) => Ok(Some(p)),
                Err(e) => Err(io_err(format!(
                    "model.mmproj={explicit}: not a file, not in {dir_str} and not downloadable ({e})"
                ))),
            };
        }
        return Err(io_err(format!(
            "model.mmproj={explicit} is not a file (looked in the working directory and {dir_str})"
        )));
    }
    let mut names: Vec<String> = Vec::new();
    if let Some(d) = &dir
        && d.is_dir()
    {
        for entry in std::fs::read_dir(d)? {
            let entry = entry?;
            if entry.file_type()?.is_file() {
                names.push(entry.file_name().to_string_lossy().into_owned());
            }
        }
    }
    let model_name = abs.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if let Some(pick) = choose(&names, Some(&model_name)) {
        return Ok(Some(dir.ok_or_else(|| io_err(format!("model.mmproj: {model_file:?} has no parent directory")))?.join(pick)));
    }
    if local || hub.is_none() || !s.get_bool("vision.auto-download")? {
        return Ok(None);
    }
    let h = hub.unwrap();
    let result = (|| -> Result<Option<PathBuf>> {
        // only a listing the download of the model already fetched: a model that is on disk does not go online
        let Some(listing) = h.cached_listing(model, revision) else {
            return Ok(None);
        };
        let remote: Vec<String> = listing.iter().map(|f| f.name.clone()).collect();
        let Some(r) = choose(&remote, Some(&model_name)) else {
            return Ok(None);
        };
        eprintln!("vision: downloading the projector {r} of {model}");
        let d = dir.as_deref().ok_or_else(|| io_err(format!("{model_file:?} has no parent directory")))?;
        Ok(Some(h.ensure(model, revision, d, &r)?))
    })();
    match result {
        Ok(v) => Ok(v),
        Err(e) => {
            eprintln!("note: cannot look for a vision projector of {model}: {e}");
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_stems() {
        assert!(is_mmproj("mmproj-SmolVLM-256M-Instruct-f16.gguf"));
        assert!(is_mmproj("sub/MMPROJ-F16.gguf"));
        assert!(!is_mmproj("SmolVLM-256M-Instruct-Q8_0.gguf"));
        assert_eq!(stem("SmolVLM-256M-Instruct-Q8_0.gguf"), "smolvlm-256m-instruct");
        assert_eq!(stem("model-00002-of-00003.gguf"), "model");
        assert_eq!(stem("model-00002-of-00003-Q4_K_M.gguf"), "model-00002-of-00003");
        assert_eq!(stem("mmproj-model-f16.gguf"), "mmproj-model");
        let files: Vec<String> = ["SmolVLM-256M-Instruct-Q8_0.gguf", "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf", "mmproj-SmolVLM-256M-Instruct-f16.gguf", "mmproj-Other-f16.gguf"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(choose(&files, Some("SmolVLM-256M-Instruct-Q8_0.gguf")).as_deref(), Some("mmproj-SmolVLM-256M-Instruct-f16.gguf"));
        assert_eq!(choose(&["mmproj-X-Q8_0.gguf".into(), "mmproj-X-Q8_0.gguf.incomplete".into()], Some("x.gguf")).as_deref(), Some("mmproj-X-Q8_0.gguf"));
        assert_eq!(choose(&["model.gguf".into()], Some("model.gguf")), None);
    }
}
