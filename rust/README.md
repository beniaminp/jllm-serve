# jllm-serve in Rust

This folder is the Rust port of jllm-serve, built by following the plan in
[docs/30 — Rewriting it in Rust](../docs/30-rust-rewrite.md). The Java code in `../src` stays the specification
until the port passes the same checks.

```
rust/
├─ Cargo.toml              the workspace
├─ crates/
│  ├─ jllm-base            JSON, layered settings, errors
│  ├─ jllm-formats         safetensors, ggml block types, GGUF files, the quantized cache file
│  ├─ jllm-tokenizer       BPE / SentencePiece tokenizers, GGUF vocabularies, chat templates
│  ├─ jllm-kv              KV dtypes, paged block pool with a prefix tree, spill and tiers
│  ├─ jllm-model           Architecture, families, weights, the Backend trait, converter, hub
│  ├─ jllm-cpu             CPU kernels, thread pool, KV caches, CPU backends
│  ├─ jllm-metal           Metal device (ObjC shim or the emulator), kernels, Metal backends
│  ├─ jllm-engine          sampling, constraints, Engine, slots, scheduler, speculation, loader
│  ├─ jllm-media           vision, audio, diffusion, video
│  ├─ jllm-server          HTTP/1.1 server, OpenAI API, media routes, console backend
│  └─ jllm-cli             the `jllm` binary
├─ xtask/                  fixtures, golden comparisons, the emulator build
├─ docs/                   how the Rust port works (same style as ../docs)
└─ PORTING.md              what is ported, what is checked, what is left
```

Build and test:

```sh
cd rust
cargo build --release
cargo test --workspace
```

Read [`docs/`](docs/README.md) for how each part of the Rust code works, and [`PORTING.md`](PORTING.md) for the
status of every work package of docs/30 §30.9.4.
