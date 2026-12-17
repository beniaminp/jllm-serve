//! Developer tasks: `cargo run -p xtask -- <task> [args]`.
//!
//! `fetch-models` downloads the real-weight GGUF fixtures (scripts/fetch-models.sh);
//! `golden` regenerates `fixtures/golden/` with the numpy/`gguf` oracle (py/make_golden.py).
//! Only those two dispatch to scripts; the tool programs of work package R1 are ported here:
//! `gguf-tokenize`, `gguf-tiny-write`, `hf-to-gguf`, `gguf-greedy`, `gguf-tokenizer-llama-cpp`, `chat-render`,
//! `real-weights-check`, `arch-ref-check`, `tool-call-check`.
#![forbid(unsafe_code)]

mod arch_ref_check;
mod chat_render;
mod gguf_families_check;
mod gguf_greedy;
mod gguf_tiny_write;
mod gguf_tokenize;
mod gguf_tokenizer_llama_cpp;
mod gguf_writer;
mod hf_to_gguf;
mod metal_real;
mod real_weights_check;
mod tok_corpus;
mod tool_call_check;

use std::path::PathBuf;
use std::process::{Command, ExitCode};

fn xtask_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn run(mut cmd: Command) -> ExitCode {
    match cmd.status() {
        Ok(s) if s.success() => ExitCode::SUCCESS,
        Ok(s) => {
            eprintln!("xtask: {cmd:?} failed with {s}");
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("xtask: cannot start {cmd:?}: {e}");
            ExitCode::FAILURE
        }
    }
}

const USAGE: &str = "usage: cargo run -p xtask -- fetch-models | golden [--only real|tiny|dequant]
       | gguf-tokenize <model.gguf> <prompt.txt>...
       | gguf-tiny-write <qwen35|qwen3next> <out.gguf> [q8|f32|deq [ba]] [options]
       | hf-to-gguf <hf-dir> <out.gguf> f32|q8_0|deq-q8_0 [--legacy-mla] [--fuse-qkv] [--fuse-gate-up-exps]
       | gguf-greedy <model.gguf> cpu|metal [-n N] [--ctx N] [--batch N] [--kv f16|f32] [--mtp] [--int8] MODE:prompt...
       | gguf-tokenizer-llama-cpp <gen DIR | check [options] | record FILE.gz | verify FILE.gz | stress DIR>
       | gguf-families-check [--llama-cpp] [--keep DIR] [--hf DIR...] [name...]
       | chat-render <model_type> <cases.json>
       | real-weights-check <model-dir> <ref-dir> [quant]
       | metal-real <model.gguf> [maxTensors]
       | arch-ref-check <model-dir> <metal-lib|-> [quant]
       | tool-call-check [--backend cpu|metal] [--model REPO] [--check-draft A,B] [--check-max N] [--check-rounds N] [--check-table] [settings...]";

fn finish(r: Result<(), (i32, String)>) -> ExitCode {
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err((code, msg)) => {
            if !msg.is_empty() {
                eprintln!("{msg}");
            }
            if code == 0 { ExitCode::SUCCESS } else { ExitCode::from(code as u8) }
        }
    }
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let task = args.next().unwrap_or_default();
    let rest: Vec<String> = args.collect();
    match task.as_str() {
        "fetch-models" => {
            let mut c = Command::new("bash");
            c.arg(xtask_dir().join("scripts/fetch-models.sh")).args(rest);
            run(c)
        }
        "golden" => {
            // -I: isolated mode, so no stray module next to the cwd is imported; the script adds its own dir.
            let mut c = Command::new("python3");
            c.arg("-I").arg(xtask_dir().join("py/make_golden.py")).args(rest);
            run(c)
        }
        "gguf-tokenize" => finish(gguf_tokenize::main(&rest)),
        "gguf-tiny-write" => finish(gguf_tiny_write::main(&rest)),
        "hf-to-gguf" => finish(hf_to_gguf::main(&rest)),
        "gguf-greedy" => finish(gguf_greedy::main(&rest)),
        "gguf-tokenizer-llama-cpp" | "gguf-tokenizer-check" => match gguf_tokenizer_llama_cpp::main(&rest) {
            Ok(c) => ExitCode::from(c as u8),
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        },
        "gguf-families-check" => finish(gguf_families_check::main(&rest)),
        "chat-render" => finish(chat_render::main(&rest)),
        "real-weights-check" => finish(real_weights_check::main(&rest)),
        "metal-real" => finish(metal_real::main(&rest)),
        "arch-ref-check" => finish(arch_ref_check::main(&rest)),
        "tool-call-check" => finish(tool_call_check::main(&rest)),
        "" | "-h" | "--help" | "help" => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
        _ => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
