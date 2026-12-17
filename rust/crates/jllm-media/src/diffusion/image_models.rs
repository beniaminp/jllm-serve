//! Port of `diffusion/ImageModels.java`: resolving and loading an image model from the settings: a local diffusers
//! folder, or a Hub repository downloaded once. Reuses the workspace `Settings` and `HuggingFaceHub` APIs.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use jllm_base::{Result, Settings, json};
use jllm_model::hub::HuggingFaceHub;

use super::devices::Devices;
use super::diffusers_repo;
use super::image_pipeline::ImagePipeline;
use crate::javamath::io_err;

/// The name a model is served under: the repository name, or a local folder's name.
pub fn default_id(source: &str) -> String {
    let s = source.strip_suffix('/').unwrap_or(source);
    match s.rfind('/') {
        Some(i) => s[i + 1..].to_string(),
        None => s.to_string(),
    }
}

/// Where the model's folder is: `source` itself if it is a diffusers folder, else `model.dir/owner_name`.
pub fn folder(s: &Settings, source: &str) -> Result<PathBuf> {
    let local = Path::new(source);
    if local.is_dir() && diffusers_repo::is_diffusers_dir(local) {
        return Ok(local.to_path_buf());
    }
    Ok(PathBuf::from(s.get("model.dir")?).join(source.replace('/', "_")))
}

/// The folder of the model, downloading the missing files from the Hub first.
pub fn resolve(s: &Settings, hub: &HuggingFaceHub, source: &str) -> Result<PathBuf> {
    let dir = folder(s, source)?;
    if diffusers_repo::is_diffusers_dir(&dir)
        && diffusers_repo::missing_weights(&dir)?.is_empty()
    {
        return Ok(dir);
    }
    if Path::new(source).is_dir() {
        return Err(io_err(format!(
            "{source} is not a complete diffusers folder (model_index.json and the components' weights)"
        )));
    }
    diffusers_repo::download(hub, source, s.get("model.revision")?, &dir)?;
    Ok(dir)
}

/// True when the source is (or, for a Hub name, would be) a diffusers pipeline: judged by the local folder only.
pub fn is_local_image_model(s: &Settings, source: &str) -> Result<bool> {
    Ok(diffusers_repo::is_diffusers_dir(&folder(s, source)?))
}

/// `image.turbo`: `auto` keeps the name-based detection, `true` / `false` force the distilled defaults on or off.
fn turbo_override(s: &Settings) -> Result<Option<bool>> {
    Ok(match s.get("image.turbo")?.to_lowercase().as_str() {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    })
}

/// Loads the pipeline with the `image.*` settings.
pub fn load(
    s: &Settings,
    hub: &HuggingFaceHub,
    source: &str,
) -> Result<ImagePipeline> {
    let dir = resolve(s, hub, source)?;
    let text = fs::read_to_string(dir.join("model_index.json"))?;
    let index = json::parse_object(&text)?;
    let xl = index.contains_key("text_encoder_2");
    let dev = Devices::open(s.get("image.backend")?, s.get("image.precision")?, xl)?;
    let mut p = ImagePipeline::new(&dir, dev, turbo_override(s)?)?;
    p.set_vae_tiling(
        s.get_int("image.vae-tile")?.max(0) as usize,
        s.get_int("image.vae-tile-overlap")?.max(0) as usize,
    );
    Ok(p)
}
