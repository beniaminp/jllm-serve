//! Developer tasks: `cargo run -p xtask -- <task> [args]`.
//!
//! `fetch-models` downloads the real-weight GGUF fixtures (scripts/fetch-models.sh);
//! `golden` regenerates `fixtures/golden/` with the numpy/`gguf` oracle (py/make_golden.py).
//! Both only dispatch to the scripts, so the same commands work without Cargo (see fixtures/golden/README.md).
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
        _ => {
            eprintln!("usage: cargo run -p xtask -- fetch-models | golden [--only real|tiny|dequant]");
            ExitCode::from(2)
        }
    }
}
