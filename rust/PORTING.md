# Porting status

One row per work package of [docs/30 §30.9.4](../docs/30-rust-rewrite.md#3094-work-packages). Status: ☐ not
started, ◐ in progress, ☑ done (its acceptance checks pass in `cargo test`), ✗ blocked (with the reason).
"Checked against" names the oracle actually used: the Java build, llama.cpp, a numpy reference, or a test vector.

| ID | Contents | Status | Rust location | Checked against | Notes |
|---|---|---|---|---|---|
| P0 | Oracles and fixtures: numpy/gguf reference forward pass, Qwen3-0.6B GGUF downloads, golden data, tiny GGUF fixtures | ☑ | `xtask/`, `fixtures/` | gguf + numpy | no llama.cpp or Java oracle yet (blocked); no tiny K/IQ fixtures (gguf cannot quantize them) |
| F1a | `Json` (JSON half of F1) | ☑ | `crates/jllm-base/src/json.rs`, `javafmt.rs` | Java 21: 13k doubles / 8k floats `toString`, 2,100 parse/write cases | lone UTF-16 surrogates become U+FFFD |
| B1 | `Settings` (raw), bundled `jllm.properties`, `.properties` parsing | ☑ | `crates/jllm-base/src/settings.rs`, `properties.rs` | Java 21 `describe()` for 13 scenarios | typed getters and the typed half of `validate()` belong to the crates that own the types; `jllm config` command waits for the CLI |
