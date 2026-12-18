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
    // `--cpu-pin <spec>` (or `--cpu-pin=<spec>`) is a launcher option, not a Java settings key: strip it before the
    // settings layer sees it and configure the CPU thread pool's best-effort pinning; `JLLM_CPU_PIN` is the env
    // equivalent. The Java usage text stays byte-identical (this option has no Java counterpart).
    let mut pin: Option<String> = std::env::var("JLLM_CPU_PIN").ok().filter(|v| !v.trim().is_empty());
    let mut raw: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == "--cpu-pin" {
            if i + 1 >= raw.len() {
                eprintln!("--cpu-pin needs a value (off, auto or a CPU list like 0,2,4-7)");
                std::process::exit(2);
            }
            pin = Some(raw.remove(i + 1));
            raw.remove(i);
        } else if let Some(v) = raw[i].strip_prefix("--cpu-pin=") {
            pin = Some(v.to_string());
            raw.remove(i);
        } else {
            i += 1;
        }
    }
    if let Some(spec) = pin {
        match jllm_cpu::pinning::configure(&spec) {
            Ok(summary) => eprintln!("CPU pinning: {summary}"),
            Err(e) => {
                eprintln!("--cpu-pin: {e}");
                std::process::exit(2);
            }
        }
    }
    std::process::exit(cli::run(&raw));
}
