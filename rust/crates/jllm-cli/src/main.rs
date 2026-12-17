//! The `jllm` command (replaces the `./jllm` launcher and `Main.java` of the Java build).
//!
//! Ten subcommands, the Java help text, layered settings (`jllm-base`), exit codes 0 / 1 / 2 and the wiring to
//! `jllm-engine` (loader, engine, slots), `jllm-server` and `jllm-media`. Chapter: `rust/docs/31-cli.md`.
#![forbid(unsafe_code)]

mod cli;
mod fmt;
mod media;
mod serve;
mod text;

fn main() {
    // The projector opener lives in jllm-media (it depends on jllm-engine, not the reverse); register it before any
    // model is loaded so a GGUF with a multimodal projector attaches its VisionContext as in Java.
    jllm_media::vision::vision_context::install_loader();
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::process::exit(cli::run(&args));
}
