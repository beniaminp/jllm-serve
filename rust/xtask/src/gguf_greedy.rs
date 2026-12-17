//! Port of `GgufGreedy.java`: greedy decoding of a Qwen3-Next / Qwen3.5 GGUF straight from the weights.
//!
//! The Java class runs `Qwen3NextCpuBackend` / `Qwen3NextMetalBackend`; those backends are work packages C7 / X4
//! and are not in this tree yet. This port keeps the exact command line, opens the model, its tokenizer and its
//! weights and prints the first lines Java prints, then returns `Unsupported(... WP C7)` / `WP X4` for the backend
//! boundary instead of pretending to generate.
#![forbid(unsafe_code)]

use std::time::Instant;

pub fn main(args: &[String]) -> Result<(), (i32, String)> {
    if args.len() < 2 {
        return Err((1, "usage: GgufGreedy model.gguf cpu|metal [-n 32] [--ctx 512] [--batch 512] [--kv f16|f32] MODE:prompt ...".to_string()));
    }
    let file = &args[0];
    let backend = &args[1];
    let mut n = 32;
    let mut ctx = 512;
    let mut batch = 512;
    let mut kv = "f16".to_string();
    let mut mtp = false;
    let mut int8 = false;
    let mut prompts: Vec<String> = Vec::new();
    let mut i = 2;
    while i < args.len() {
        match args[i].as_str() {
            "-n" => { i += 1; n = args.get(i).and_then(|s| s.parse().ok()).ok_or((1, "-n".to_string()))?; }
            "--ctx" => { i += 1; ctx = args.get(i).and_then(|s| s.parse().ok()).ok_or((1, "--ctx".to_string()))?; }
            "--batch" => { i += 1; batch = args.get(i).and_then(|s| s.parse().ok()).ok_or((1, "--batch".to_string()))?; }
            "--kv" => { i += 1; kv = args.get(i).cloned().ok_or((1, "--kv".to_string()))?; }
            "--mtp" => mtp = true,
            "--int8" => int8 = true,
            other => prompts.push(other.to_string()),
        }
        i += 1;
    }
    let _ = (n, ctx, batch, kv, mtp, int8, prompts);
    let t0 = Instant::now();
    let g = jllm_model::gguf::GgufModel::open(std::path::Path::new(file)).map_err(|e| (1, e.to_string()))?;
    match g.tokenizer() {
        Ok(_tok) => {}
        Err(e) => {
            println!("no tokenizer: {e}");
        }
    }
    let arch = g.architecture();
    println!("arch: {arch}");
    let w = g.weights().map_err(|e| (1, e.to_string()))?;
    println!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
    drop(w);
    match backend.as_str() {
        "metal" => Err((
            1,
            "Unsupported: GgufGreedy needs Qwen3NextMetalBackend (Qwen3NextMetalBackend / Qwen3NextCpuBackend — WP X4/X3)".to_string(),
        )),
        "cpu" => Err((
            1,
            "Unsupported: GgufGreedy needs Qwen3NextCpuBackend (the Qwen3-Next / Qwen3.5 CPU backend) — WP C7".to_string(),
        )),
        other => Err((1, format!("unknown backend '{other}'"))),
    }
}
