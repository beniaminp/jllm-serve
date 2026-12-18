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
| 04 | [Model architecture](04-model-architecture.md) | config.json to Architecture (22 families), layer vocabulary and RoPE, the weight records, the Model / SlotState split of the Backend trait with all 36 methods mapped, the KV dtypes |
| 05 | [CPU kernels](05-cpu-kernels.md) | thread pool, int8 dot products at every SIMD level for 15 block types, float kernels, `CpuMatmul`, speed in GB/s |
| 06 | [Sampling and constrained decoding](06-sampling.md) | `SplittableRandom`, the Java-exact sampler and verify, byte-automaton constraints with trie masks, JSON schemas, tool calls |
| 07 | [Metal device](07-metal-device.md) | the `jm_*` GpuDevice seam (Metal / emulator), parameter structs, kernel writers, decode replay, emulator tests |
| 08 | [Weights, GGUF and the Hub](08-weights-gguf-hub.md) | the quantized cache file (byte-compatible with Java), `ModelWeights`, GGUF metadata and tensor mapping, the Hub downloader |
| 09 | [KV block pool and tiers](09-kv-pool.md) | blocks, refcounts and the arena prefix tree, copy on write, LRU eviction with spill, the unsafe block store and its protocol, block files, the q8 / q4 disk codec, tiers and prefetch |
| 10 | [CPU KV caches and attention](10-cpu-kv-cache.md) | f32 / f16 / q8 / q4 layouts with rotated keys and the recent window, the tiled and decode attention kernels, the saved-state format, `CpuKvStorage` slabs, speed |
| 11 | [HTTP server](11-http-server.md) | `HttpServer` and `WebUi` on OS threads: keep-alive, chunked SSE, timeouts, the disconnect probe, the handler trait and the cancel flag |
| 12 | [Media front ends](12-media-front-ends.md) | audio files, log-mel, resampling, picture decoding, resize and preprocessing, URL fetching |
| 13 | [The converter](13-converter.md) | rules and units, shard release and low-disk mode, FP8 and MLX, byte-identical to Java |
| 14 | [Engine, slots, scheduler policy, saved conversations](14-engine.md) | the generation loop with stop strings, prefix reuse, jump-forward and background saves; `SlotPool` and `Admission` on an injected clock; `PassPlanner`; byte-compatible cache files |
| 15 | [Whisper on the CPU](15-whisper.md) | the encoder, the decoder with its two KV caches, cross-attention, and their checks against Java and numpy |
| 16 | [CPU backend: dense models, families and special attention](16-cpu-backend.md) | `CpuBackend` dense path, `CpuMatmul`, families, special GQA, MoE/MLA and the checks against Java and numpy |
| 17 | [Metal memory planner and device ledger](17-metal-planner.md) | `MemoryPlanner`, `MemoryGovernor`, `DeviceLedger`, `ExpertPlacement` and the Metal tuner, with the Java decisions and emulator checks |
| 18 | [API server: OpenAI endpoints, structured output, media routes](18-api-server.md) | API server routes, OpenAI features, media HTTP protocols, multipart parsing and remaining work-package boundaries |
| 19 | [Batched passes and speculative decoding](19-batch-speculation.md) | `BatchGroup` and `SlotBackend`: device lock, leader window, mixed passes, priorities and pause; `Speculator`, `NgramIndex`, `DraftModel`, cost model, constraint and MTP paths |
| 20 | [Model loading and the context budget](20-loader-and-budget.md) | the loader, context-budget formulas, typed settings validation and remaining packages |
| 21 | [CPU backend: MoE, MLA, paged KV and sparse attention](21-cpu-moe-mla-paged.md) | mixture-of-experts routers/experts, DeepSeek latent attention, Gemma 4 special attention, paged block cache, sparse summaries and decode attention, batched/mixed passes, saved state and rollback, and the real Gemma 4 12B CPU NEON run |
| 22 | [Audio protocol, text-to-speech and the API glue](22-audio-transcriber-tts.md) | Whisper transcriber protocol/word timestamps/transcripts, OuteTTS text front end/prompt/codec/WSOLA/speech, and HTTP-free audio API, CLI, models and settings |
| 23 | [Metal backend: `MetalBackend`, the KV caches and tiered storage](23-metal-backend.md) | the one-model-many-slots Metal backend, flat / paged / streamed caches, sparse decode, deepstack embeds, per-layer head shapes, replay and greedy pipe, batched and mixed passes, saved states, live planner/expert placement and tiered pool storage |
| 24 | [Vision: projector, CPU encoder, vision context](24-vision.md) | `ClipModel`/`Mat`/`Mmproj`/`VMath`/`ClipCpu`, `VisionContext` and `MediaChat.render` wired into `Engine`, with tiny Qwen2.5-VL/Qwen3-VL fixtures and M-RoPE |
| 25 | [Diffusion stack: operations, text encoders, samplers, UNet and VAE](25-diffusion.md) | D1–D3: channels-last CPU ops, CLIP/UMT5 text front ends with the byte-identical q8 cache, RNG and four samplers, UNet with AnimateDiff motion, tiled VAE |
| 26 | [Whisper on Metal](26-whisper-metal.md) | the `audio.metal` kernels, GPU encoder/decoder sessions, weight upload, buffers, and emulator checks |
| 27 | [xtask and the benchmark / study programs](27-xtask-and-benches.md) | R1 tools, study programs, command lines, formulas and remaining backend boundaries |
| 28 | [Vision on Metal: ClipMetal, the vision.metal kernels and VisionEncoders](28-vision-metal.md) | the GPU vision encoder, half weights and buffer layouts, the vision kernel writers, backend selection, and checks against CPU on the emulator and Apple Silicon |
| 29 | [Image pipeline, imaging, image API and WebP](29-image-pipeline.md) | txt2img / img2img / inpainting, masks, resampling, image endpoints and store, model resolution, the VP8L lossless WebP bitstream and its Java-exact bytes |
| 30 | [Wan 2.1 diffusion transformer, VAE and flow pipeline](30-wan.md) | WanTransformer, causal 3-D VAE decoder, FlowScheduler (UniPC/Euler), WanPipeline and settings boundary, checked against diffusers/transformers on tiny fixtures |
| 31 | [CLI: the jllm binary, settings, server and media commands](31-cli.md) | the 10 subcommands of `Main`, Java-exact help/config/errors/exit codes, the launcher mapping, and the media boundaries |
| 32 | [The web console backend](32-console.md) | static asset embedding, cache headers and gzip, settings/logs, model manager, slots, download jobs, saved KV caches and explicit W3–W6 stubs |
| 33 | [Metal diffusion operations](33-metal-ops.md) | MetalOps and Devices on the Metal device seam: diffusion.metal parameter layouts, buffer pool, dispatch grids, f16/f32 storage, and CPU-vs-Metal checks on the tiny diffusion fixtures |
| 34 | [Video pipeline: AnimateDiff, GIF / WebP / MP4 encoders, video API and CLI](34-video-pipeline.md) | AnimateDiff sampling, guidance and previews, bit-exact GIF/WebP and ffmpeg MP4, video API / store / models / CLI, the SV4 server adapters |
| 35 | [Hybrid CPU backends: Mamba, Granite 4 / Nemotron-H / Jamba, Qwen3-Next](35-hybrid-cpu.md) | Mamba-1/2 scans and convs, hybrid layer dispatch, Gated DeltaNet token loop and chunked form, gated attention, MoE + shared expert, MTP feeder, state format/save/load/rollback, Java oracle checks |
| 36 | [Metal model families: MLA, Mamba, hybrids and Qwen3-Next](36-metal-families.md) | MLA absorbed attention, MoE CPU split, Mamba-1/2 and hybrid states, Gated DeltaNet, the Qwen3.5 MTP head, their buffer layouts and checks |
| 37 | [Integration, concurrency stress and soak](37-integration-and-soak.md) | multi-slot chat/completion, mixed scheduler, queue timeout 503, cancellation, priority/preemption, KV sharing, speculation in mixed passes, bounded soak |
| 38 | [Release: the Rust binary, launcher, Docker image and builds](38-release.md) | Native release builds, the `jllm-rust` launcher, `Dockerfile.rust` image and entrypoint, environment variables, worked commands and checks |
| 39 | [Console chat: `/api/chat` streaming, tools, think splitting and the OpenAI controller](39-console-chat.md) | ChatSupport validation, SSE events/keep-alive, tool loop and Holdback, ReasoningSplitter, OpenAI streaming and reasoning_content, cancellation, checks and W4–W6 boundaries |
| 40 | [Media parity harness](40-media-parity.md) | the D8 scripts and examples: parity matrix to diffusers, whisper.cpp and llama.cpp, tolerances, measured results, and what is skipped without external models |
| 41 | [Console tools and coding-agent configs](41-console-tools.md) | built-in tool schemas and registry, web fetch/search/calculator/clock, image/video/audio/vision tools, tool settings, and the OpenCode/Continue/Aider/Cline configs |
| 42 | [Console media: image, video and audio controllers](42-console-media.md) | Image/video/audio HTTP controllers, services and stores, media load/download/inspect jobs, media chat tools, SSE/JSON layouts, tiny fixtures and skipped large models |
| 43 | [Hardware parity and tuning on Apple Silicon](43-hardware-parity.md) | real-Metal parity for dense/families/kernels/vision/diffusion/Whisper, Gemma 4 per-layer/d512 and sparse/planner checks, real Gemma 4 12B CPU NEON and Metal runs, exactness md5 on CPU and Metal, Qwen3-0.6B tok/s against Java, the NEON prefill tile tune, and remaining caveats |
| 44 | [Console MCP client: stdio, Streamable HTTP and legacy SSE transports](44-console-mcp.md) | JSON-RPC 2.0 transport base, stdio/HTTP/SSE transports with worked handshakes, manager lifecycle/namespacing/secret masking, `/api/tools/mcp*`, MCP tools in the registry and chat loop, media result parts |
| 46 | [CPU performance parity, profiling and core pinning](46-cpu-performance.md) | C8 profiling and kernel tuning, auto probes, Rust vs Java Qwen3-0.6B and Gemma 4 12B tables, PGO script and core pinning |
| 45 | [Console front end unchanged](45-console-frontend.md) | static byte parity with jllm-web, HTTP delivery, tab endpoint pass, node JS tests, and what the browser bench needs |

The plan the port follows is [docs/30](../../docs/30-rust-rewrite.md); the status of every work package is in
[`../PORTING.md`](../PORTING.md).
