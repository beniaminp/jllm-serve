# Porting status

One row per work package of [docs/30 §30.9.4](../docs/30-rust-rewrite.md#3094-work-packages). Status: ☐ not
started, ◐ in progress, ☑ done (its acceptance checks pass in `cargo test`), ✗ blocked (with the reason).
"Checked against" names the oracle actually used: the Java build, llama.cpp, a numpy reference, or a test vector.

| ID | Contents | Status | Rust location | Checked against | Notes |
|---|---|---|---|---|---|
| P0 | Oracles and fixtures: numpy/gguf reference forward pass, Qwen3-0.6B GGUF downloads, golden data, tiny GGUF fixtures | ☑ | `xtask/`, `fixtures/` | gguf + numpy | no llama.cpp or Java oracle yet (blocked); no tiny K/IQ fixtures (gguf cannot quantize them) |
| F1a | `Json` (JSON half of F1) | ☑ | `crates/jllm-base/src/json.rs`, `javafmt.rs` | Java 21: 13k doubles / 8k floats `toString`, 2,100 parse/write cases | lone UTF-16 surrogates become U+FFFD |
| B1 | `Settings` (raw), bundled `jllm.properties`, `.properties` parsing | ☑ | `crates/jllm-base/src/settings.rs`, `properties.rs` | Java 21 `describe()` for 13 scenarios | typed getters and the typed half of `validate()` belong to the crates that own the types; `jllm config` command waits for the CLI |
| F1b | `SafeTensors` (safetensors half of F1) | ☑ | `crates/jllm-formats/src/safetensors.rs` | numpy-written file; all 256 FP8 codes against reference decoders | `Tensor::computed` hook for M4 |
| F2 | `QType`, `Ggml`, `Q2K`, `Q6K`, `QTensor` | ☑ | `crates/jllm-formats/src/{qtype,ggml,q2k,q6k,qtensor}.rs` | Java quantizer bytes bit-exact (12 cases); `gguf` dequantization of all 15 types bit-exact; real Qwen3 rows | Q2_K / Q6_K quantizer checked against Java only |
| F3 | `GgufFile`, `GgmlType`, `GgmlCodec`, `TensorSource` | ☑ | `crates/jllm-formats/src/{gguf,ggml_type,codec,tensor_source}.rs` | `GgufFileTest`; `gguf_dump.py` on 9 tiny + 4 real files | static requantize set is a `RequantizePolicy` value |
