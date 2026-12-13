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
| T1 | `Tokenizer`, `AddedTokenTrie`, `LongLongMap`, `Normalizers`, `PreTokenizers`, `Unigram`, `SpmGreedy`, `StreamDecoder` | ☑ | `crates/jllm-tokenizer/src/` | Java 21 (1,100 strings on the Qwen3 GGUF vocab, 400 per family × 22 tokenizers); Hugging Face fixtures | `fancy-regex` behind a Java-semantics translator; JDK-exact UTF-8 replacement |
| T2 | `GgufTokenizer`, `GgufPre`, `PromptCache` | ☑ | `crates/jllm-tokenizer/src/{gguf_tokenizer,gguf_pre,prompt_cache}.rs` | Java 21 on Qwen3-0.6B GGUF; all 81 pre-tokenizer names split-checked | llama.cpp comparisons not ported (no llama.cpp build) |
| T3 | `ChatTemplate` (20 formats) | ☑ | `crates/jllm-tokenizer/src/chat_template.rs` | Java 21: 20 formats × 20 conversations × options; Jinja fixtures for 17 families | |
| C1 | `ThreadPool`; int8 kernels, activation quantizer and dispatch of `jllm_cpu.c` (replaces `NativeCpu`) | ☑ (AArch64 compiled, not run) | `crates/jllm-cpu/src/{pool,level,act}.rs`, `int8/` | quantizer bit-exact against Java 21; every level against scalar | NEON / dotprod only `cargo check`ed; dotprod via inline-asm `sdot` on 1.97 |
| C2 | int8 block kernels for all 15 types, incl. new x86 versions of Q4_1, Q5_0, Q5_1, Q3_K, IQ4_NL, IQ4_XS, MXFP4, Q2_K | ☑ | `crates/jllm-cpu/src/int8/` | Java 21 kernel fixtures (tolerance 3e-5 of Σ\|w·x\|); f64 dequantized dot | the 8 new x86 kernels are untuned (12–21 GB/s); Q2_K has no NEON kernel |
| C3 | `VectorKernels`, float GGUF paths, `CpuMatmul`, dense f32 via `gemm` | ☑ | `crates/jllm-cpu/src/{vector,gguf_float,matmul,dense}.rs` | exp / tanh / rope bit-exact against Java; 32 real Qwen3 matvecs | float path for quantized rows is slow (scalar decoders); the auto-probes are not ported |
