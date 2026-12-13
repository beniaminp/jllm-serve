//! The embedded `.metal` sources (the Java project's own files, never copied) and the `#define` prefix mechanism.
//!
//! Port of the resource loading in `Metal.create(lib, defines, resource)` / `createFromSource`: the source handed to
//! `jm_create` is `defines + "#line 1\n" + source`, so compiler line numbers still refer to the `.metal` file and the
//! `#define`s select optional kernel instantiations (`#define JLLM_ATTN_GROUPS 1` adds the `attention_g<G>_d<D>`
//! forms). The shaders have no function constants and are compiled at run time, as in Java (docs/30 §30.3).

/// `kernels.metal`: the language-model kernels (dense, MoE, MLA, Mamba, Qwen3-Next, flash attention, q4 KV ...).
pub const KERNELS: &str = include_str!("../../../../src/main/resources/org/robomiri/jllm/metal/kernels.metal");
/// `vision.metal`: the vision encoder (ClipMetal, work package V4).
pub const VISION: &str = include_str!("../../../../src/main/resources/org/robomiri/jllm/metal/vision.metal");
/// `diffusion.metal`: image generation.
pub const DIFFUSION: &str = include_str!("../../../../src/main/resources/org/robomiri/jllm/metal/diffusion.metal");
/// `audio.metal`: Whisper and the audio models' own kernel library.
pub const AUDIO: &str = include_str!("../../../../src/main/resources/org/robomiri/jllm/audio/audio.metal");

/// Which bundled shader file a context compiles (Java: the `resource` argument of `Metal.create`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shader {
    Kernels,
    Vision,
    Diffusion,
    Audio,
}

impl Shader {
    pub fn source(self) -> &'static str {
        match self {
            Shader::Kernels => KERNELS,
            Shader::Vision => VISION,
            Shader::Diffusion => DIFFUSION,
            Shader::Audio => AUDIO,
        }
    }

    pub fn file_name(self) -> &'static str {
        match self {
            Shader::Kernels => "kernels.metal",
            Shader::Vision => "vision.metal",
            Shader::Diffusion => "diffusion.metal",
            Shader::Audio => "audio.metal",
        }
    }
}

/// `defines` (e.g. `"#define X 1\n"`) prepended to `source`, with a `#line 1` so line numbers stay those of the file.
pub fn with_defines(defines: &str, source: &str) -> String {
    if defines.is_empty() {
        source.to_string()
    } else {
        format!("{defines}#line 1\n{source}")
    }
}

/// Java's `String.hashCode()` (UTF-16 code units), which `Metal.sourceHash` prints in hex: MetalTuner caches its
/// decisions per device and source, so the hash must change when the source does. The Rust value equals Java's.
pub fn java_string_hash(s: &str) -> i32 {
    s.encode_utf16().fold(0i32, |h, u| h.wrapping_mul(31).wrapping_add(u as i32))
}
