//! Port of `audio/WhisperMetalLoader.java`: creates the Metal Whisper net when the machine has a GPU or the emulator
//! and the native library, else returns `Ok(None)` so the caller can fall back to [`super::WhisperCpu`].
//!
//! Java reads the JVM system properties `jllm.audio.metalExact`, `jllm.audio.metalDecoder` and `jllm.metal.lib`. Here
//! the first two are environment variables `JLLM_AUDIO_METAL_EXACT` and `JLLM_AUDIO_METAL_DECODER` (the port's convention,
//! see `jllm.properties` key mappings in the other crates); device selection follows `jllm_metal::OpenOptions`
//! (`JLLM_METAL_EMULATOR`, `JLLM_METAL_EMU_LIB`). [`try_create_with`] takes the options and flags explicitly so tests do
//! not race on the process environment.

#![forbid(unsafe_code)]

use std::sync::Arc;

use jllm_base::{Error, Result};
use jllm_metal::shader::AUDIO;
use jllm_metal::{KernelConfig, Metal, MetalKernels, OpenOptions};

use super::whisper_cpu::WhisperCpu;
use super::whisper_metal::{LN_EPS, WhisperMetal};
use super::whisper_net::WhisperNet;
use super::whisper_weights::WhisperWeights;

/// `-Djllm.audio.metalExact=true`: float weight tiles for the linear layers too (the checkpoint's precision).
pub fn exact() -> bool {
    std::env::var("JLLM_AUDIO_METAL_EXACT").is_ok_and(|v| v.eq_ignore_ascii_case("true"))
}

/// The model-width rule of `WhisperMetalLoader.tryCreate`: `on`, or `auto` for models at least 768 wide (a small
/// model's step costs more in dispatches than the CPU needs to compute it); `off` never.
pub fn decoder_on_gpu(d_model: usize, decoder: &str) -> bool {
    decoder == "on" || (decoder == "auto" && d_model >= 768)
}

/// [`decoder_on_gpu`] with Java's property override `jllm.audio.metalDecoder` (here the environment variable
/// `JLLM_AUDIO_METAL_DECODER`).
pub fn gpu_decoder(w: &WhisperWeights, decoder: &str) -> bool {
    let decoder = std::env::var("JLLM_AUDIO_METAL_DECODER").unwrap_or_else(|_| decoder.to_string());
    decoder_on_gpu(w.cfg.d_model, &decoder)
}

/// Whether Metal (or the configured emulator) is available with the default options: the condition Java's
/// `Metal.available(System.getProperty("jllm.metal.lib"))` tests in `WhisperModel.load`.
pub fn metal_available() -> bool {
    jllm_metal::metal::available(&OpenOptions::default())
}

/// `WhisperMetalLoader.tryCreate`: `Ok(None)` when Metal (or the emulator) is not available on this machine, the net
/// otherwise; errors from compiling `audio.metal` or creating the buffers propagate.
pub fn try_create(w: WhisperWeights, threads: usize, decoder: &str) -> Result<Option<WhisperMetal>> {
    // Java's property overrides the decoder argument; read it before `gpu_decoder` reads it again for the env.
    let opts = OpenOptions::default();
    try_create_with(w, threads, decoder, exact(), &opts)
}

/// [`try_create`] keeping the weights shared: the caller still owns them for the CPU fallback if Metal cannot be
/// built (Java keeps one `WhisperWeights` across the failed `tryCreate` and the CPU net).
pub fn try_create_shared(w: Arc<WhisperWeights>, threads: usize, decoder: &str) -> Result<Option<WhisperMetal>> {
    let opts = OpenOptions::default();
    try_create_with_shared(w, threads, decoder, exact(), &opts)
}

/// [`try_create`] with explicit options and flags (tests, or a caller configured from settings).
pub fn try_create_with(
    w: WhisperWeights,
    threads: usize,
    decoder: &str,
    exact: bool,
    opts: &OpenOptions,
) -> Result<Option<WhisperMetal>> {
    try_create_with_shared(Arc::new(w), threads, decoder, exact, opts)
}

/// [`try_create_with`] with shared weights.
pub fn try_create_with_shared(
    w: Arc<WhisperWeights>,
    threads: usize,
    decoder: &str,
    exact: bool,
    opts: &OpenOptions,
) -> Result<Option<WhisperMetal>> {
    if !jllm_metal::metal::available(opts) {
        return Ok(None);
    }
    let metal = Metal::create_from_source(opts, AUDIO).map_err(Error::other)?;
    let k = MetalKernels::new(metal, LN_EPS, KernelConfig::default()).map_err(Error::other)?;
    let gpu_decoder = gpu_decoder(&w, decoder);
    WhisperMetal::from_shared(w, k, threads, exact, gpu_decoder).map(Some)
}

/// The net selection of Java's `WhisperModel.load(dir, backend, threads, residentMb, metalDecoder)`: `"cpu"` builds
/// `WhisperCpu`; anything else tries `WhisperMetalLoader.tryCreate`, and when Metal is unavailable or fails:
/// `backend == "auto"` prints Java's message and falls back to the CPU, `backend == "metal"` rethrows the build error
/// or reports `the Metal backend is not available`; other names behave like `"metal"` as Java's `!"cpu"` check does.
pub fn select_net(
    weights: Arc<WhisperWeights>,
    backend: &str,
    threads: usize,
    metal_decoder: &str,
) -> Result<Arc<dyn WhisperNet>> {
    if backend != "cpu" {
        match try_create_shared(weights.clone(), threads, metal_decoder) {
            Ok(Some(net)) => return Ok(Arc::new(net)),
            Ok(None) => {}
            Err(e) => {
                if backend == "metal" {
                    return Err(e);
                }
                eprintln!("whisper: Metal not used ({e}), falling back to the CPU");
            }
        }
        if backend == "metal" {
            return Err(Error::format("the Metal backend is not available"));
        }
    }
    Ok(Arc::new(WhisperCpu::from_shared(weights, threads)))
}

#[cfg(test)]
mod tests {
    use super::decoder_on_gpu;

    #[test]
    fn decoder_mode_auto_threshold_is_768_wide() {
        assert!(decoder_on_gpu(1024, "auto"));
        assert!(decoder_on_gpu(768, "auto"));
        assert!(!decoder_on_gpu(767, "auto"));
        assert!(decoder_on_gpu(32, "on"));
        assert!(!decoder_on_gpu(4096, "off"));
        assert!(!decoder_on_gpu(4096, "unknown"));
    }
}
