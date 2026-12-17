//! Port of `Main.java`: help text, settings loading/validation, exit codes and command dispatch.

use jllm_base::{Error, Settings};
use jllm_engine::engine::EngineError;
use jllm_engine::loader::ModelLoader;
use jllm_engine::settings::SettingsExt;
use jllm_model::hub::{GgufSelectionError, HuggingFaceHub};

use crate::{media, serve, text};

/// The Java `Main.usage()` text block, byte for byte (printed to stderr).
pub const USAGE: &str = r#"usage: jllm <command> [options]
  download   fetch the model from the Hugging Face Hub
  chat       interactive chat in the terminal
  run        single prompt completion (--prompt "...")
  serve      OpenAI-compatible HTTP server (--image-model <repo> adds /v1/images; --model none: images only)
  image      generate a picture with a Stable Diffusion model (--image-model <repo|folder> --prompt "...")
  video      generate a clip with AnimateDiff (--video-model <motion adapter repo|folder> --prompt "..." --frames 16 --fps 8 --out clip.mp4)
  transcribe speech to text with a Whisper model (--model <repo> --audio <file> [--language de] [--translate true] [--format text|json|srt|vtt|verbose_json] [--words true])
  speak      text to speech with an OuteTTS model (--model <repo> --prompt "..." [--voice <name>] [--speed 1.0] --out speech.wav)
  bench      measure prefill/decode throughput
  config     print the effective configuration and where each value comes from
options (defaults in src/main/resources/jllm.properties; override with --config <file> or flags):
  --model <repo|file.gguf>  --revision <rev>  --dir <path>  --quant q4|q8|q2k|q6k  --head-quant q8|q6k  --low-disk
  --gguf-file <name>    --gguf-quant <label> (a GGUF repo: pick the file; the file is used as it is)
  --backend cpu|metal   --ctx <n>            --batch <n>         --threads <n>
  --temp <t> --top-k <k> --top-p <p> --min-p <p> --rep-penalty <r> --seed <s> --max-tokens <n>
  --think               --system "..."       --host <h>          --port <p>
  --prompt "..."        --raw (run: no chat template)
  any property key directly, e.g. --server.port 9000 or --bench.rounds=5"#;

/// A command error with the process exit status Main would produce: 2 for the usage/selection paths, 1 for an
/// uncaught exception in Java (the message is printed without a Java stack trace).
#[derive(Debug)]
pub struct DispatchError {
    pub message: String,
    pub code: i32,
}

impl DispatchError {
    pub fn new(message: impl Into<String>, code: i32) -> DispatchError {
        DispatchError { message: message.into(), code }
    }

    pub fn usage(message: impl Into<String>) -> DispatchError {
        DispatchError::new(message, 2)
    }
}

impl From<Error> for DispatchError {
    fn from(e: Error) -> DispatchError {
        let code = if is_gguf_selection(&e) { 2 } else { e.exit_code() };
        DispatchError::new(e.to_string(), code)
    }
}

impl From<EngineError> for DispatchError {
    fn from(e: EngineError) -> DispatchError {
        DispatchError::from(engine_error(e))
    }
}

impl From<std::io::Error> for DispatchError {
    fn from(e: std::io::Error) -> DispatchError {
        DispatchError::from(Error::Io(e))
    }
}

/// `HuggingFaceHub.GgufSelectionException` is a usage problem (exit 2), not a runtime failure.
pub fn is_gguf_selection(e: &Error) -> bool {
    match e {
        Error::Io(io) => io
            .get_ref()
            .is_some_and(|inner| inner.downcast_ref::<GgufSelectionError>().is_some()),
        _ => false,
    }
}

/// Maps an engine error into the workspace error, keeping Java's message text.
pub fn engine_error(e: EngineError) -> Error {
    match e {
        EngineError::InvalidArgument(m) => Error::invalid(m),
        EngineError::Io(e) => Error::Io(e),
        EngineError::Base(e) => e,
        EngineError::Overloaded(m) => Error::Io(std::io::Error::other(m)),
        EngineError::Abandoned => Error::Io(std::io::Error::other("abandoned")),
    }
}

/// `Main.cli(Settings, key)`: a flag only some commands take, or `None`.
pub fn cli<'a>(s: &'a Settings, key: &str) -> jllm_base::Result<Option<&'a str>> {
    if s.has(key) { Ok(Some(s.get(key)?)) } else { Ok(None) }
}

/// Runs the CLI and returns the process exit status.
pub fn run(args: &[String]) -> i32 {
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        eprintln!("{USAGE}");
        return 0;
    }
    let cmd = args[0].as_str();
    let s = match Settings::load(args).and_then(|s| {
        s.validate_all()?;
        Ok(s)
    }) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return e.exit_code();
        }
    };
    let model = match s.get("model.repo") {
        Ok(m) => m,
        Err(e) => {
            eprintln!("{e}");
            return e.exit_code();
        }
    };
    let hub = match ModelLoader::hub(&s) {
        Ok(h) => h,
        Err(e) => {
            eprintln!("{e}");
            return 1;
        }
    };
    match dispatch(cmd, &s, &hub, model) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{}", e.message);
            e.code
        }
    }
}

fn dispatch(cmd: &str, s: &Settings, hub: &HuggingFaceHub, model: &str) -> Result<(), DispatchError> {
    match cmd {
        "config" => {
            print!("{}", s.describe());
            Ok(())
        }
        "download" => media::download(s, hub, model),
        "chat" => text::chat(s, hub, model),
        "run" => text::run(s, hub, model),
        "serve" => serve::serve(s, hub, model),
        "image" => media::image(s, hub),
        "video" => media::video(s, hub),
        "transcribe" => media::transcribe(s, hub, model),
        "speak" => media::speak(s, hub, model),
        "bench" => text::bench(s, hub, model),
        _ => Err(DispatchError::usage(format!("unknown command: {cmd}\n{USAGE}"))),
    }
}
