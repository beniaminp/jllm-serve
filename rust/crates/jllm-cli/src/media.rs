//! Media-related commands of `Main.java`: `download` (image/video branches), `image`, `video`, `transcribe`, `speak`.
//!
//! The audio commands call the A5 `AudioCli` functions in `jllm-media`. The image and video model loaders/pipelines
//! (`ImageModels`, `DiffusersRepo`, `ImagePipeline`, `VideoModels`, `VideoPipeline`, `VideoEncoder`) belong to work
//! packages D4 / D6, which are not merged in this tree; those commands name the missing package explicitly instead of
//! pretending to run.

use jllm_base::{javafmt, Error, Settings};
use jllm_engine::loader::ModelLoader;
use jllm_model::hub::HuggingFaceHub;

use crate::cli::{cli, DispatchError};

const IMAGE_USAGE: &str = "usage: jllm image --image.model <diffusers repo or folder> --prompt \"...\" [--out file.png] [--steps n --guidance g --seed n --width w --height h --scheduler euler|euler_a|dpmpp_2m|dpmpp_2m_karras --negative \"...\" --init picture.png [--mask mask.png] --strength s]";

const VIDEO_USAGE: &str = "usage: jllm video --video-model <motion adapter repo or folder> --prompt \"...\" [--out clip.mp4|clip.webp|clip.gif] [--base-model <Stable Diffusion 1.x repo or folder> --frames n --fps n --steps n --guidance g --seed n --width w --height h --scheduler ddim|euler|euler_a|dpmpp_2m|dpmpp_2m_karras --negative \"...\" --video-format auto|mp4|webp|gif]";

/// `jllm download`: text/GGUF models load through `ModelLoader.download`; the diffusers branches are D4/D6.
pub fn download(s: &Settings, hub: &HuggingFaceHub, model: &str) -> Result<(), DispatchError> {
    if let Some(source) = s.opt("image.model")? {
        return Err(Error::Unsupported(format!(
            "resolving image model '{source}' (ImageModels, DiffusersRepo) — WP D4"
        ))
        .into());
    }
    if let Some(source) = s.opt("video.model")? {
        return Err(Error::Unsupported(format!(
            "resolving video model '{source}' (VideoModels, motion adapter and base image model) — WP D6/D4"
        ))
        .into());
    }
    let _ = ModelLoader::download(s, hub, model)?;
    Ok(())
}

/// `jllm image`: usage check and the D4 boundary.
pub fn image(s: &Settings, _hub: &HuggingFaceHub) -> Result<(), DispatchError> {
    let Some(source) = s.opt("image.model")? else {
        return Err(DispatchError::usage(IMAGE_USAGE));
    };
    Err(Error::Unsupported(format!(
        "image generation for '{source}' (ImageModels, DiffusersRepo, ImagePipeline, Imaging — WP D4) is not available in this build"
    ))
    .into())
}

/// `jllm video`: usage check, the `video.enabled` switch and the D6 boundary.
pub fn video(s: &Settings, _hub: &HuggingFaceHub) -> Result<(), DispatchError> {
    let Some(source) = s.opt("video.model")? else {
        return Err(DispatchError::usage(VIDEO_USAGE));
    };
    if !s.get_bool("video.enabled")? {
        return Err(DispatchError::usage(
            "video generation is switched off (video.enabled=false)",
        ));
    }
    Err(Error::Unsupported(format!(
        "video generation for '{source}' (VideoModels, VideoPipeline, VideoEncoder — WP D6) is not available in this build"
    ))
    .into())
}

/// `jllm transcribe`: calls `AudioCli.transcribe` (A3/A5).
pub fn transcribe(s: &Settings, hub: &HuggingFaceHub, model: &str) -> Result<(), DispatchError> {
    let audio = cli(s, "audio")?;
    let language = cli(s, "language")?;
    let translate = cli(s, "translate")? == Some("true");
    let format = cli(s, "format")?.unwrap_or("text");
    let words = cli(s, "words")? == Some("true");
    jllm_media::audio::audio_cli::transcribe(
        s,
        hub,
        model,
        audio,
        language,
        translate,
        Some(format),
        words,
    )?;
    Ok(())
}

/// `jllm speak`: calls `AudioCli.speak` (A4/A5).
pub fn speak(s: &Settings, hub: &HuggingFaceHub, model: &str) -> Result<(), DispatchError> {
    let prompt = cli(s, "prompt")?;
    let voice = cli(s, "voice")?;
    let speed = match cli(s, "speed")? {
        None => 1.0,
        Some(v) => javafmt::parse_double(v).ok_or_else(|| {
            DispatchError::from(Error::invalid(format!("For input string: \"{v}\"")))
        })?,
    };
    let out = cli(s, "out")?;
    jllm_media::audio::audio_cli::speak(s, hub, model, prompt, voice, speed, out)?;
    Ok(())
}
