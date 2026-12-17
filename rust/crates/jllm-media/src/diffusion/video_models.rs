//! Port of `diffusion/VideoModels.java`: resolving and loading a video model from the settings. A video model is an
//! AnimateDiff motion adapter (a `config.json` of class `MotionAdapter` and one safetensors file) used with a Stable
//! Diffusion 1.x model as its base (`video.base-model`). Both are downloaded once into `model.dir` using the existing
//! `HuggingFaceHub` and `ImageModels` / `DiffusersRepo` helpers.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use jllm_base::{Result, Settings, json};
use jllm_model::hub::{HuggingFaceHub, RepoFile};

use super::devices::Devices;
use super::image_models;
use super::video_pipeline::VideoPipeline;
use crate::javamath::io_err;

/// The name a video model is served under: the adapter repository's name, or a local folder's name.
pub fn default_id(source: &str) -> String {
    image_models::default_id(source)
}

/// True for a folder that holds a motion adapter (`config.json` of class `MotionAdapter`).
pub fn is_adapter_dir(dir: &Path) -> bool {
    let cfg = dir.join("config.json");
    if !cfg.is_file() {
        return false;
    }
    let Ok(text) = fs::read_to_string(&cfg) else { return false };
    let Ok(v) = json::parse_object(&text) else { return false };
    v.get("_class_name").is_some_and(|c| c.as_str() == Some("MotionAdapter"))
}

/// True for the file listing of a motion adapter repository.
pub fn is_adapter_repo(files: &[RepoFile], config_text: Option<&str>) -> bool {
    if !files.iter().any(|f| f.name == "config.json") {
        return false;
    }
    let Some(text) = config_text else { return false };
    let Ok(v) = json::parse_object(text) else { return false };
    v.get("_class_name").is_some_and(|c| c.as_str() == Some("MotionAdapter"))
}

/// Where the adapter's folder is: `source` itself if it is an adapter folder, else `model.dir/owner_name`.
pub fn adapter_folder(s: &Settings, source: &str) -> Result<PathBuf> {
    let local = Path::new(source);
    if local.is_dir() && is_adapter_dir(local) {
        return Ok(local.to_path_buf());
    }
    Ok(PathBuf::from(s.get("model.dir")?).join(source.replace('/', "_")))
}

fn has_weights(dir: &Path) -> bool {
    dir.join("diffusion_pytorch_model.fp16.safetensors").is_file()
        || dir.join("diffusion_pytorch_model.safetensors").is_file()
}

/// The adapter's folder, downloading its config and (half-precision, if the repository has them) weights first when
/// missing.
pub fn resolve_adapter(s: &Settings, hub: &HuggingFaceHub, source: &str) -> Result<PathBuf> {
    let dir = adapter_folder(s, source)?;
    if is_adapter_dir(&dir) && has_weights(&dir) {
        return Ok(dir);
    }
    if Path::new(source).is_dir() {
        return Err(io_err(format!(
            "{source} is not a motion adapter folder (config.json of class MotionAdapter and diffusion_pytorch_model[.fp16].safetensors)"
        )));
    }
    let revision = s.get("model.revision")?.to_string();
    let listing = hub.list_files(source, &revision)?;
    fs::create_dir_all(&dir)?;
    hub.ensure(source, &revision, &dir, "config.json")?;
    if !is_adapter_dir(&dir) {
        return Err(io_err(format!(
            "{source} is not an AnimateDiff motion adapter repository (its config.json is not of class MotionAdapter)"
        )));
    }
    let weights = if listing
        .iter()
        .any(|f| f.name == "diffusion_pytorch_model.fp16.safetensors")
    {
        "diffusion_pytorch_model.fp16.safetensors"
    } else {
        "diffusion_pytorch_model.safetensors"
    };
    let wf = listing
        .iter()
        .find(|f| f.name == weights)
        .ok_or_else(|| {
            io_err(format!(
                "{source} has no diffusion_pytorch_model[.fp16].safetensors"
            ))
        })?;
    let free = fs4::available_space(&dir)?;
    if wf.size > 0 && (wf.size as u128) > (free as u128) {
        return Err(io_err(format!(
            "need {:.1} GB for {source} but only {:.1} GB are free",
            wf.size as f64 / 1e9,
            free as f64 / 1e9
        )));
    }
    eprintln!(
        "Downloading {source}@{revision} ({weights}, {:.1} MB) into {}",
        wf.size as f64 / 1e6,
        dir.display()
    );
    hub.ensure(source, &revision, &dir, weights)?;
    Ok(dir)
}

/// Loads the video pipeline (base model + motion adapter) with the `video.*` settings.
pub fn load(s: &Settings, hub: &HuggingFaceHub, adapter_source: &str) -> Result<VideoPipeline> {
    let base_source = s.get("video.base-model")?.to_string();
    load_with_base(s, hub, adapter_source, &base_source)
}

/// As [`load`], with an explicit base model source (Java's four-argument overload).
pub fn load_with_base(
    s: &Settings,
    hub: &HuggingFaceHub,
    adapter_source: &str,
    base_source: &str,
) -> Result<VideoPipeline> {
    let adapter = resolve_adapter(s, hub, adapter_source)?;
    let base = image_models::resolve(s, hub, base_source)?;
    let dev = Devices::open(s.get("video.backend")?, s.get("video.precision")?, false)?;
    let mut p = VideoPipeline::new(&base, &adapter, dev)?;
    p.set_vae_tiling(
        s.get_int("image.vae-tile")?.max(0) as usize,
        s.get_int("image.vae-tile-overlap")?.max(0) as usize,
    );
    p.set_decode_chunk(s.get_int("video.decode-chunk")?);
    Ok(p)
}
