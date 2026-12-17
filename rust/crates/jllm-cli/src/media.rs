//! Media-related commands of `Main.java`: `download` (image/video branches), `image`, `video`, `transcribe`, `speak`.
//!
//! The audio commands call the A5 `AudioCli` functions in `jllm-media`; the image and video commands call the merged
//! D4/D6 `ImageCli` / `VideoCli` and resolvers (`ImageModels`, `VideoModels`) directly, with Java's flags, help lines
//! and exit codes.

use jllm_base::{javafmt, Error, Settings};
use jllm_engine::loader::ModelLoader;
use jllm_model::hub::HuggingFaceHub;

use crate::cli::{cli, DispatchError};

const IMAGE_USAGE: &str = "usage: jllm image --image.model <diffusers repo or folder> --prompt \"...\" [--out file.png] [--steps n --guidance g --seed n --width w --height h --scheduler euler|euler_a|dpmpp_2m|dpmpp_2m_karras --negative \"...\" --init picture.png [--mask mask.png] --strength s]";

const VIDEO_USAGE: &str = "usage: jllm video --video-model <motion adapter repo or folder> --prompt \"...\" [--out clip.mp4|clip.webp|clip.gif] [--base-model <Stable Diffusion 1.x repo or folder> --frames n --fps n --steps n --guidance g --seed n --width w --height h --scheduler ddim|euler|euler_a|dpmpp_2m|dpmpp_2m_karras --negative \"...\" --video-format auto|mp4|webp|gif]";

/// `jllm download`: text/GGUF models load through `ModelLoader.download`; an image or video model resolves (and
/// downloads) the D4/D6 pipeline folder and prints it, as Java `Main`'s media branches do.
pub fn download(s: &Settings, hub: &HuggingFaceHub, model: &str) -> Result<(), DispatchError> {
    if let Some(source) = s.opt("image.model")? {
        let dir = jllm_media::diffusion::image_models::resolve(s, hub, source)?;
        println!("{}", dir.display());
    } else if let Some(source) = s.opt("video.model")? {
        let adapter = jllm_media::diffusion::video_models::resolve_adapter(s, hub, source)?;
        println!("{}", adapter.display());
        let base = jllm_media::diffusion::image_models::resolve(s, hub, s.get("video.base-model")?)?;
        println!("{}", base.display());
    } else {
        let _ = ModelLoader::download(s, hub, model)?;
    }
    Ok(())
}

/// `jllm image`: usage check then `ImageCli.run` (D4).
pub fn image(s: &Settings, hub: &HuggingFaceHub) -> Result<(), DispatchError> {
    let Some(source) = s.opt("image.model")? else {
        return Err(DispatchError::usage(IMAGE_USAGE));
    };
    jllm_media::diffusion::image_cli::run(s, hub, source)?;
    Ok(())
}

/// `jllm video`: usage check, the `video.enabled` switch, then `VideoCli.run` (D6).
pub fn video(s: &Settings, hub: &HuggingFaceHub) -> Result<(), DispatchError> {
    let Some(source) = s.opt("video.model")? else {
        return Err(DispatchError::usage(VIDEO_USAGE));
    };
    if !s.get_bool("video.enabled")? {
        return Err(DispatchError::usage(
            "video generation is switched off (video.enabled=false)",
        ));
    }
    jllm_media::diffusion::video_cli::run(s, hub, source)?;
    Ok(())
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
