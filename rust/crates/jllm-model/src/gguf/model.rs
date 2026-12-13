//! Port of `gguf/GgufModel.java`: a model stored in a GGUF file, ready to run without conversion: its [`Architecture`]
//! resolved from the metadata ([`super::architecture`]), its [`Tokenizer`] built from the `tokenizer.ggml.*` keys and its
//! [`ModelWeights`] reading the file's pages in place ([`super::weights::GgufWeights`]).
//!
//! The Java `weights()` hands the open file over to the returned `ModelWeights`, which unmaps it on close. Here the file
//! is an `Arc` that the weights' tensors share, so the mapping lives exactly as long as something uses it and there is no
//! "transferred" flag.
#![forbid(unsafe_code)]

use super::architecture::{self, Resolved};
use super::weights::GgufWeights;
use crate::arch::Architecture;
use crate::model_weights::ModelWeights;
use crate::weights::STALE_HINT;
use jllm_base::{Error, Result};
use jllm_formats::codec::{RequantizePolicy, TypeSet};
use jllm_formats::{GgmlType, GgufFile, QType};
use jllm_tokenizer::{GgufTokenizerError, Tokenizer, gguf_tokenizer};
use std::path::Path;
use std::sync::Arc;

pub struct GgufModel {
    file: Arc<GgufFile>,
    resolved: Resolved,
    policy: RequantizePolicy,
}

/// `%.0f` of Java's `Formatter` (HALF_UP).
fn f0(x: f64) -> String {
    format!("{}", (x + 0.5).floor())
}

impl GgufModel {
    /// Opens `path` (and the other parts of a split model) and resolves its architecture. The requantize policy starts
    /// from the environment variable `JLLM_GGUF_REQUANTIZE` (Java: `-Djllm.gguf.requantize`).
    ///
    /// Errors if the file is not a valid GGUF or describes a model this build cannot run.
    pub fn open(path: &Path) -> Result<GgufModel> {
        let policy = RequantizePolicy::from_property(std::env::var("JLLM_GGUF_REQUANTIZE").ok().as_deref())?;
        GgufModel::open_with(path, policy)
    }

    pub fn open_with(path: &Path, policy: RequantizePolicy) -> Result<GgufModel> {
        let file = Arc::new(GgufFile::open(path)?);
        let resolved = architecture::parse(&file)?;
        Ok(GgufModel { file, resolved, policy })
    }

    pub fn architecture(&self) -> &Architecture {
        &self.resolved.arch
    }

    /// The family and the mapped Hugging Face config as well (for tests and the dump tools).
    pub fn resolved(&self) -> &Resolved {
        &self.resolved
    }

    pub fn file(&self) -> &Arc<GgufFile> {
        &self.file
    }

    fn mix(&self) -> Vec<(GgmlType, u64)> {
        let mut out: Vec<(GgmlType, u64)> = Vec::new();
        for &ty in GgmlType::ALL {
            let sum: u64 = self.file.tensors().values().filter(|t| t.dims.len() >= 2 && t.ggml_type == ty).map(|t| t.size).sum();
            if self.file.tensors().values().any(|t| t.dims.len() >= 2 && t.ggml_type == ty) {
                out.push((ty, sum));
            }
        }
        out
    }

    /// One line about the file for the log: name, architecture, quantization mix.
    pub fn describe(&self) -> String {
        let mix = self.mix().iter().map(|(t, _)| t.name()).collect::<Vec<_>>().join("+");
        let first = self.file.paths()[0].file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        format!("{} ({}, {mix}, {} MB)", self.file.str("general.name", &first), self.file.str("general.architecture", "?"), f0(self.file.byte_size() as f64 / 1e6))
    }

    /// The tokenizer described by the file.
    ///
    /// Errors with [`GgufTokenizerError::UnsupportedPreTokenizer`] if the file's pre-tokenizer has no regex here (the caller
    /// may fetch the original model's `tokenizer.json`, see [`GgufModel::original_repo`]), or `Invalid` for a file without
    /// usable tokenizer metadata.
    pub fn tokenizer(&self) -> std::result::Result<Tokenizer, GgufTokenizerError> {
        Self::tokenizer_of(&self.file)
    }

    /// The tokenizer described by the `tokenizer.ggml.*` keys of any GGUF file (also a vocabulary-only one).
    pub fn tokenizer_of(file: &GgufFile) -> std::result::Result<Tokenizer, GgufTokenizerError> {
        gguf_tokenizer::from_gguf(file)
    }

    /// `tokenizer.ggml.add_bos_token` of the file, `None` when it does not say.
    pub fn add_bos_token(&self) -> Option<bool> {
        self.file.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_bool())
    }

    /// The Hugging Face repository the model was converted from (`owner/name`), from `general.base_model.0.repo_url`,
    /// `general.source.url` or `general.source.huggingface.repository`; `None` if the file names none.
    pub fn original_repo(&self) -> Option<String> {
        for key in ["general.base_model.0.repo_url", "general.source.url", "general.source.huggingface.repository", "general.source.repo_url"] {
            let Some(v) = self.file.get(key).and_then(|v| v.as_str()) else { continue };
            let v = v.trim_matches(|c: char| c <= ' ');
            if let Some(r) = hf_url_repo(v) {
                return Some(r);
            }
            if is_repo_id(v) {
                return Some(v.to_string());
            }
        }
        None
    }

    /// A warning when the file's Jinja chat template does not look like the built-in template of the model's family (the
    /// engine renders its own and ignores the file's), else `None`.
    pub fn chat_template_warning(&self) -> Option<String> {
        let jinja = self.file.get("tokenizer.chat_template").and_then(|v| v.as_str())?;
        let ty = self.resolved.arch.core().model_type.as_str();
        let marker = match ty {
            "qwen2" | "qwen3" | "qwen3_moe" | "qwen3_next" | "qwen3_5" => "<|im_start|>",
            "llama" => "<|start_header_id|>",
            "mistral" => "[INST]",
            "gemma2" | "gemma3_text" => "<start_of_turn>",
            "phi3" => "<|assistant|>",
            _ => return None,
        };
        if jinja.contains(marker) {
            return None;
        }
        Some(format!("the chat template stored in the GGUF file does not contain {marker}, which the built-in '{ty}' template uses; the engine ignores the stored template and renders its own"))
    }

    /// Chooses which formats the next [`GgufModel::weights`] reads in place for the backend they are loaded for (the CPU
    /// backend requantizes a few formats whose in-place kernels decode more than 25% slower than Q8_0; the environment
    /// variable `JLLM_GGUF_REQUANTIZE` overrides). Returns the formats of this file that the default requantizes, to report
    /// them.
    pub fn for_backend(&mut self, cpu: bool) -> Vec<GgmlType> {
        let types: TypeSet = self.policy.backend_default(cpu);
        let mut here: Vec<GgmlType> = Vec::new();
        for t in self.file.tensors().values() {
            if t.dims.len() >= 2 && types.contains(t.ggml_type) && !here.contains(&t.ggml_type) {
                here.push(t.ggml_type);
            }
        }
        here.sort_by_key(|t| GgmlType::ALL.iter().position(|x| x == t));
        here
    }

    /// The format of most weight bytes, as the engine's [`QType`], for labels.
    fn dominant_type(&self) -> QType {
        let mut best: Option<(GgmlType, u64)> = None;
        for (t, n) in self.mix() {
            if best.is_none_or(|(_, b)| n > b) {
                best = Some((t, n));
            }
        }
        best.and_then(|(t, _)| jllm_formats::codec::native_type(t)).unwrap_or(QType::Q8_0)
    }

    /// The weights, read in place from the file.
    ///
    /// Errors (`Io`) if a tensor is missing, has an unsupported type or does not match the architecture.
    pub fn weights(&self) -> Result<ModelWeights> {
        let src = Arc::new(GgufWeights::new(self.file.clone(), self.policy));
        let first = self.file.paths()[0].file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let w = ModelWeights::of(self.resolved.arch.clone(), self.dominant_type(), &*src, Box::new(src.clone()), self.file.byte_size()).map_err(|e| match e {
            Error::InvalidArgument(m) => Error::Io(std::io::Error::other(format!("{first}: {}", m.replace(STALE_HINT, "")))),
            e => e,
        })?;
        let conv = src.summary();
        if !conv.is_empty() {
            eprintln!("GGUF weights: {conv}");
        }
        Ok(w)
    }
}

/// `^https?://(?:www\.)?huggingface\.co/([^/\s]+/[^/\s?#]+)` found at the start of `v`: the `owner/name`.
fn hf_url_repo(v: &str) -> Option<String> {
    let rest = v.strip_prefix("https://").or_else(|| v.strip_prefix("http://"))?;
    let rest = rest.strip_prefix("www.").unwrap_or(rest);
    let rest = rest.strip_prefix("huggingface.co/")?;
    let ws = |c: char| matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r');
    let owner_len = rest.find(|c: char| c == '/' || ws(c))?;
    if owner_len == 0 || !rest[owner_len..].starts_with('/') {
        return None;
    }
    let tail = &rest[owner_len + 1..];
    let name_len = tail.find(|c: char| c == '/' || c == '?' || c == '#' || ws(c)).unwrap_or(tail.len());
    if name_len == 0 {
        return None;
    }
    Some(rest[..owner_len + 1 + name_len].to_string())
}

/// `^[A-Za-z0-9][\w.-]*/[\w.-]+$`.
fn is_repo_id(v: &str) -> bool {
    let word = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-');
    let Some((owner, name)) = v.split_once('/') else { return false };
    owner.chars().next().is_some_and(|c| c.is_ascii_alphanumeric()) && owner.chars().all(word) && !name.is_empty() && name.chars().all(word)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repo_from_urls_and_ids() {
        assert_eq!(hf_url_repo("https://huggingface.co/Qwen/Qwen3-0.6B"), Some("Qwen/Qwen3-0.6B".into()));
        assert_eq!(hf_url_repo("http://www.huggingface.co/a/b/tree/main"), Some("a/b".into()));
        assert_eq!(hf_url_repo("https://huggingface.co/a/b?x=1"), Some("a/b".into()));
        assert_eq!(hf_url_repo("https://huggingface.co/a b/c"), None);
        assert_eq!(hf_url_repo("https://huggingface.co/a"), None);
        assert_eq!(hf_url_repo("https://github.com/a/b"), None);
        assert!(is_repo_id("Qwen/Qwen3-0.6B") && is_repo_id("a/b_c.d"));
        assert!(!is_repo_id("-a/b") && !is_repo_id("a/") && !is_repo_id("a/b/c") && !is_repo_id("a b/c") && !is_repo_id("plain"));
        assert_eq!(f0(639.5), "640");
        assert_eq!(f0(0.4), "0");
    }
}
