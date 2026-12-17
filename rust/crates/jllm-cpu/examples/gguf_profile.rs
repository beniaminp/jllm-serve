//! Port of `GgufProfile.java`: where the time of a Qwen3.5 decode step with multi-token prediction goes.
//!
//! `gguf_profile model.gguf metal|cpu [reps]`. The Qwen3-Next / Qwen3.5 backends (`Qwen3NextCpuBackend`,
//! `Qwen3NextMetalBackend`) are work packages C7 / X4 and not in this tree; the command line is accepted and the
//! boundary returns a clear `Unsupported`.
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: gguf_profile model.gguf metal|cpu [reps]");
        std::process::exit(1);
    }
    let f = std::path::Path::new(&args[0]);
    if let Err(e) = jllm_model::gguf::GgufModel::open(f) {
        eprintln!("gguf_profile: {e}");
        std::process::exit(1);
    }
    match args[1].as_str() {
        "metal" => eprintln!("Unsupported: GgufProfile needs Qwen3NextMetalBackend (Qwen3NextMetalBackend / Qwen3NextCpuBackend — WP X4/X3)"),
        "cpu" => eprintln!("Unsupported: GgufProfile needs Qwen3NextCpuBackend (the Qwen3-Next / Qwen3.5 CPU backend) — WP C7"),
        other => eprintln!("unknown backend '{other}'"),
    }
    std::process::exit(1);
}
