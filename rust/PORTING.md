# Porting status

One row per work package of [docs/30 §30.9.4](../docs/30-rust-rewrite.md#3094-work-packages). Status: ☐ not
started, ◐ in progress, ☑ done (its acceptance checks pass in `cargo test`), ✗ blocked (with the reason).
"Checked against" names the oracle actually used: the Java build, llama.cpp, a numpy reference, or a test vector.

| ID | Contents | Status | Rust location | Checked against | Notes |
|---|---|---|---|---|---|
| P0 | Oracles and fixtures: numpy/gguf reference forward pass, Qwen3-0.6B GGUF downloads, golden data, tiny GGUF fixtures | ☑ | `xtask/`, `fixtures/` | gguf + numpy | no llama.cpp or Java oracle yet (blocked); no tiny K/IQ fixtures (gguf cannot quantize them) |
