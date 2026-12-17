//! Port of `diffusion/DiffusersRepo.java`: finding and fetching diffusers-format image models (`model_index.json`
//! plus one folder per component) on the Hugging Face Hub. Only what inference needs is fetched: the configs and
//! tokenizer files of the components the pipeline uses and, per weight file, the half-precision variant
//! (`*.fp16.safetensors`) when the repository has one, else the plain safetensors file (or its shards).

#![forbid(unsafe_code)]

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use indexmap::IndexMap;
use jllm_base::{Result, Value, json};
use jllm_model::hub::{HuggingFaceHub, RepoFile};

use crate::javamath::io_err;

const SKIP_COMPONENTS: [&str; 4] = [
    "safety_checker",
    "feature_extractor",
    "image_encoder",
    "watermarker",
];

/// True for a repository (file listing) that is a diffusers pipeline.
pub fn is_diffusers(files: &[RepoFile]) -> bool {
    files.iter().any(|f| f.name == "model_index.json")
}

/// True for a local folder holding a diffusers pipeline.
pub fn is_diffusers_dir(dir: &Path) -> bool {
    dir.join("model_index.json").is_file()
}

/// The component folders a pipeline of this `model_index.json` needs.
pub fn components(model_index: &IndexMap<String, Value>) -> Vec<String> {
    let mut out = Vec::new();
    for (k, v) in model_index {
        if k.starts_with('_') || SKIP_COMPONENTS.contains(&k.as_str()) {
            continue;
        }
        if let Value::Array(l) = v
            && l.len() == 2
            && !l[0].is_null()
            && !l[1].is_null()
        {
            out.push(k.clone());
        }
    }
    out
}

/// The files of `listing` to download for the pipeline described by `model_index` (name → file), in the Java
/// `LinkedHashMap` order.
pub fn select(
    listing: &[RepoFile],
    model_index: &IndexMap<String, Value>,
) -> IndexMap<String, RepoFile> {
    let mut by_name: IndexMap<String, RepoFile> = IndexMap::new();
    for f in listing {
        by_name.insert(f.name.clone(), f.clone());
    }
    let mut out: IndexMap<String, RepoFile> = IndexMap::new();
    if let Some(f) = by_name.get("model_index.json") {
        out.insert("model_index.json".to_string(), f.clone());
    }
    for comp in components(model_index) {
        let prefix = format!("{comp}/");
        // weight files by stem; everything that is not a weight file but small config / tokenizer data is taken
        let mut weights: IndexMap<String, Vec<String>> = IndexMap::new(); // "fp16" / "" -> files
        for f in listing {
            let n = &f.name;
            if !n.starts_with(&prefix) {
                continue;
            }
            let rest = &n[prefix.len()..];
            if rest.contains('/') {
                continue; // a sub-folder (onnx, openvino, ...)
            }
            let leaf = rest;
            if leaf.ends_with(".safetensors")
                || leaf.ends_with(".safetensors.index.json")
                || leaf.ends_with(".safetensors.index.fp16.json")
            {
                let fp16 = leaf.contains(".fp16");
                weights
                    .entry(if fp16 { "fp16".to_string() } else { String::new() })
                    .or_default()
                    .push(n.clone());
            } else if leaf.ends_with(".bin")
                || leaf.ends_with(".ckpt")
                || leaf.ends_with(".onnx")
                || leaf.ends_with(".msgpack")
                || leaf.ends_with(".pt")
                || leaf.ends_with(".h5")
                || leaf.ends_with(".pb")
                || leaf.ends_with(".ot")
            {
                continue; // other weight formats
            } else {
                out.insert(n.clone(), f.clone());
            }
        }
        let chosen = weights
            .get("fp16")
            .or_else(|| weights.get(""))
            .cloned()
            .unwrap_or_default();
        for n in chosen {
            if let Some(f) = by_name.get(&n) {
                out.insert(n, f.clone());
            }
        }
    }
    out
}

/// Downloads the files of a pipeline into `dir` (the folder is created); files already complete are skipped.
/// Returns the files that make the model.
pub fn download(
    hub: &HuggingFaceHub,
    repo: &str,
    revision: &str,
    dir: &Path,
) -> Result<IndexMap<String, RepoFile>> {
    fs::create_dir_all(dir)?;
    let listing = hub.list_files(repo, revision)?;
    hub.ensure(repo, revision, dir, "model_index.json")?;
    let text = fs::read_to_string(dir.join("model_index.json"))?;
    let index = json::parse_object(&text)?;
    let files = select(&listing, &index);
    let mut total = 0u64;
    for f in files.values() {
        let t = dir.join(&f.name);
        let complete = t.is_file() && fs::metadata(&t).map(|m| m.len() as i64).ok() == Some(f.size);
        if !complete {
            total += f.size.max(0) as u64;
        }
    }
    let free = fs4::available_space(dir)?;
    if total > free {
        return Err(io_err(format!(
            "need {:.1} GB for {repo} but only {:.1} GB are free",
            total as f64 / 1e9,
            free as f64 / 1e9
        )));
    }
    eprintln!(
        "Downloading {repo}@{revision} ({} files, {:.1} MB) into {}",
        files.len(),
        total as f64 / 1e6,
        dir.display()
    );
    for f in files.values() {
        hub.ensure(repo, revision, dir, &f.name)?;
    }
    Ok(files)
}

/// The component folders of a downloaded pipeline that lack their weights (a quick completeness check).
pub fn missing_weights(dir: &Path) -> Result<Vec<String>> {
    let text = fs::read_to_string(dir.join("model_index.json"))?;
    let index = json::parse_object(&text)?;
    let mut missing: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for comp in components(&index) {
        let d = dir.join(&comp);
        let miss = if !d.is_dir() {
            true
        } else if comp == "scheduler" || comp.starts_with("tokenizer") {
            false
        } else {
            let mut any = false;
            for e in fs::read_dir(&d)? {
                let name = e?.file_name();
                if name.to_string_lossy().ends_with(".safetensors") {
                    any = true;
                    break;
                }
            }
            !any
        };
        if miss && seen.insert(comp.clone()) {
            missing.push(comp);
        }
    }
    Ok(missing)
}
