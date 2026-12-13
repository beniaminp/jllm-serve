# How the Rust port works — a guided tour

These documents explain the Rust code in `rust/`, the same way [`../../docs`](../../docs/README.md) explains the
Java code: in plain words first (🧸), then how it works exactly (📐: formulas, data layouts, a worked example),
why the design is what it is, how it is checked against the Java engine and against llama.cpp, and what is not
done. They assume you have read the matching Java chapter or are willing to follow its link; they do not repeat
the math, they say what is different in Rust and why.

| # | Document | What you will learn |
|---|---|---|
| 00 | [Oracles and fixtures](00-oracles-and-fixtures.md) | the numpy/gguf reference, the downloaded models, the golden files and how to regenerate them |
| 01 | [Base crate: JSON, settings, errors](01-base-json-settings.md) | the Java-exact JSON writer, `Double.toString`, `.properties` parsing, layered raw settings |
| 02 | [Formats: ggml block types, GGUF, safetensors](02-formats.md) | block layouts and dequantizers, the QTensor page layout, the GGUF and safetensors readers, and how each is checked bit for bit |
| 03 | [Tokenizer](03-tokenizer.md) | Java-exact BPE / Unigram / WordPiece, GGUF vocabularies, the 20 chat templates, the prompt cache, and how they are checked against Java and Hugging Face |
| 05 | [CPU kernels](05-cpu-kernels.md) | thread pool, int8 dot products at every SIMD level for 15 block types, float kernels, `CpuMatmul`, speed in GB/s |
| 04 | [Model architecture](04-model-architecture.md) | config.json to Architecture (22 families), layer vocabulary and RoPE, the weight records, the Model / SlotState split of the Backend trait with all 36 methods mapped, the KV dtypes |
| 06 | [Sampling and constrained decoding](06-sampling.md) | `SplittableRandom`, the Java-exact sampler and verify, byte-automaton constraints with trie masks, JSON schemas, tool calls |
| 07 | [Metal device](07-metal-device.md) | the `jm_*` GpuDevice seam (Metal / emulator), parameter structs, kernel writers, decode replay, emulator tests |
| 09 | [KV block pool and tiers](09-kv-pool.md) | blocks, refcounts and the arena prefix tree, copy on write, LRU eviction with spill, the unsafe block store and its protocol, block files, the q8 / q4 disk codec, tiers and prefetch |
| 11 | [HTTP server](11-http-server.md) | `HttpServer` and `WebUi` on OS threads: keep-alive, chunked SSE, timeouts, the disconnect probe, the handler trait and the cancel flag |
| 08 | [Weights, GGUF and the Hub](08-weights-gguf-hub.md) | the quantized cache file (byte-compatible with Java), `ModelWeights`, GGUF metadata and tensor mapping, the Hub downloader |
| 12 | [Media front ends](12-media-front-ends.md) | audio files, log-mel, resampling, picture decoding, resize and preprocessing, URL fetching |
| 10 | [CPU KV caches and attention](10-cpu-kv-cache.md) | f32 / f16 / q8 / q4 layouts with rotated keys and the recent window, the tiled and decode attention kernels, the saved-state format, `CpuKvStorage` slabs, speed |
| 13 | [The converter](13-converter.md) | rules and units, shard release and low-disk mode, FP8 and MLX, byte-identical to Java |
| 15 | [Whisper on the CPU](15-whisper.md) | the encoder, the decoder with its two KV caches, cross-attention, and their checks against Java and numpy |
| 14 | [Engine, slots, scheduler policy, saved conversations](14-engine.md) | the generation loop with stop strings, prefix reuse, jump-forward and background saves; `SlotPool` and `Admission` on an injected clock; `PassPlanner`; byte-compatible cache files |

The plan the port follows is [docs/30](../../docs/30-rust-rewrite.md); the status of every work package is in
[`../PORTING.md`](../PORTING.md).
