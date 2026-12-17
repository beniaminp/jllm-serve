# 20. Model loading and the context budget

Work package **L1** of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages): the port of
`ModelLoader.java` and `ContextBudget.java` (with the typed settings pieces of `Settings.java` owned by this crate) in
`crates/jllm-engine`:

| Java | Rust |
|---|---|
| `ModelLoader`, `Loaded`, `Prepared`, `Source` | `src/loader.rs`: `ModelLoader`, `Loaded`, `Prepared`, `Source`, free `hub`, `forget_paged` |
| `ContextBudget`, `ContextBudget.Plan` | `src/context_budget.rs`: `ContextBudget`, `Plan` |
| typed `Settings.validate()` parts, `Speculator.Mode` / `Config`, `AudioSettings` | `src/settings.rs`: `SettingsExt`, `SpeculationMode`, `SpeculationConfig`, `AudioSettings`, `parse_moe_layers` |

The Java side is [docs/10 §10.13](../../docs/10-engine-and-server.md#1013-the-default-context-length-backendctxauto)
(`backend.ctx=auto`), [docs/10 §10.10](../../docs/10-engine-and-server.md#1010-configuration) (settings),
[docs/28](../../docs/28-best-settings.md) (what the settings mean), and the model chapters
[docs/03](../../docs/03-safetensors.md), [docs/16](../../docs/16-gguf.md), [docs/02](../../docs/02-download.md). The crates
this chapter wires together have their own chapters: [01](01-base-json-settings.md) (settings, JSON),
[03](03-tokenizer.md) (tokenizer, chat templates), [04](04-model-architecture.md) (`Architecture`),
[08](08-weights-gguf-hub.md) (`ModelWeights`, `GgufModel`, the Hub), [13](13-converter.md) (`ModelConverter`),
[14](14-engine.md) (`Engine`) and [16](16-cpu-backend.md) (`CpuModel`). Rules: [AGENTS.md](../AGENTS.md).

| | | where |
|---|---|---|
| [20.1](#201-in-plain-words) | the idea | |
| [20.2](#202-from-settings-to-a-model) | resolve, download, prepare, load, extra engines | `loader.rs` |
| [20.3](#203-settings-resolution) | auto batch, backend, speculation, constraints, K/V settings | `loader.rs`, `settings.rs` |
| [20.4](#204-contextbudget-the-formulas) | bytes per token, budget, plan, worked examples | `context_budget.rs` |
| [20.5](#205-memory-sources-in-rust) | heap, direct-memory limit, physical memory, Metal | `context_budget.rs` |
| [20.6](#206-typed-settings-and-validate) | `SettingsExt`, messages, order | `settings.rs` |
| [20.7](#207-saved-conversations) | `saveCache` / `loadCache` through the loader | `engine` + `loader.rs` |
| [20.8](#208-what-is-different-from-java-and-why) | differences and missing packages | |
| [20.9](#209-how-it-is-checked) | tests, counts, real-backend checks | `tests/loader.rs` |
| [20.10](#2010-not-done-and-uncertain) | what is left | |

---

## 20.1 In plain words

🧸 A model is a huge notebook of numbers plus a small recipe card (`config.json` or a GGUF file's metadata). Before the
engine can answer a word it needs to know three things: *which* notebook (a local `.gguf` file, a GGUF repository, or a
Hugging Face safetensors repository that is quantized once into a cache), *how* to read it (CPU or GPU, how many
threads, which KV-cache format, how many rows per prefill pass), and *how long a conversation it may remember*. The
loader is the person who reads the settings, downloads what is missing, opens the notebook, chooses the memory the KV
cache may use, and hands the engine one open slot on the shared weights.

If nobody chose a context length (`backend.ctx=auto`), the loader first measures the desk: how much memory is free after
the weights and the other open models, keeps 60 % of it for the notebook, and chooses the longest context that fits —
never longer than the model was trained for and never above `backend.ctx-max`. It prints the arithmetic so that the
choice is explainable. If you ask for a number, you get exactly that number.

## 20.2 From settings to a model

📐 `ModelLoader` has the static entry points of the Java class (`jllm_engine::loader::ModelLoader`):

| setting / call | what it does |
|---|---|
| `ModelLoader::hub(&settings)` | `HuggingFaceHub::with(hub.endpoint, hub.token, hub.timeout-ms)` |
| `resolve(settings, hub, model, file, quant)` | local `.gguf` suffix → absolute path, error `no such GGUF file: …` if absent; else `model.dir/<repo with / → _>`: an existing `config.json` (unless `gguf-file`/`gguf-quant` forced) is a safetensors directory; a local GGUF selection that is complete wins; otherwise the Hub listing decides GGUF vs safetensors and `download_gguf` fetches only the chosen file and split parts |
| `download(settings, hub, model)` | `resolve` then `hub.download` for safetensors or prints/returns the GGUF path; a locatable `mmproj` is reported, not opened |
| `prepare(settings, hub, model, file, quant)` | safetensors: metadata download, `Architecture::load`, `Tokenizer::load`, `QType::parse`/`parse_head`, `HubShards` (local-first, resumable download, optional low-disk deletion), `ModelWeights::load_with_head(…, ModelConverter, "repo@revision")`; GGUF: `GgufModel::open`, tokenizer from the file (or its original `tokenizer.json` fallback), `for_backend(cpu)`, `weights()`; logs `GGUF: …`, `Model: …`, `Mapped … weights …` |
| `load` / `load_slots(settings, hub, model, slots)` | `prepare`, speculation config, `context_length`, `batch`, one backend, engine with EOS ids and chat format, constraint switches, optional vision attach |
| `extra_engine(settings, loaded)` | another slot of the same shared model for another conversation (`Backend::new(first.model().clone())`, so the shared weights, thread pool, RoPE tables and paged KV pool are reused); joins the same `BatchGroup` when batching is on; same tokenizer, template, stop tokens and queue timeout; prompt-lookup/MTP speculation is re-checked, draft speculation does not carry over; the vision context is shared with `owns=false` (as in Java) |
| `create_backend` / `create_backend_with_ctx` | public backend factory for tests and embedders; a fresh `Backend` (one slot) over the shared model |
| `context_length(settings, arch, weights, slots, draft)` | `backend.ctx` if explicit, else `ContextBudget::for_model` and the `Context:` log line |
| `explicit_ctx`, `explicit_batch`, `batch`, `resolve_backend`, `paged`, `mixed_wanted`, `tier_config`, `sparse`, `eos_ids`, `vision_options`, `int8_activations` | the helper functions of Java's class, public where a later CLI/server needs them |

**EOS ids.** The set is the architecture's `eos_token_ids`, plus `generation_config.json`'s `eos_token_id` (a number or a
list; any other JSON value is an `InvalidArgument` naming the file and `Json.write(value)`), plus the tokenizer's ids
of `<|im_end|>`, `<|endoftext|>`, `<|eot_id|>`, `<|end_of_text|>` and `</s>` when present. No fallback to token 0.

**Chat format.** A GGUF is opened once more for `general.architecture=qwen3vl`, so that family asks for its own
template; every other model asks `ChatTemplate::for_model_type_with(model_type, tokenizer)`.

**GGUF tokenizer fallback.** When the file's pre-tokenizer is unknown, the loader uses the original repository named by
the file (`general.base_model.0.repo_url` etc), caches `tokenizer.json` (and optional `tokenizer_config.json`) under
`model.dir/tokenizers/<repo with / → _>`, and, when the GGUF states `tokenizer.ggml.add_bos_token`, writes that key into
the config before building the tokenizer. No original repository is an `Io` error with the Java message.

**Shared model for extra engines.** Java's `extraEngine` builds another backend on the same `ModelWeights`; the Rust
`Model` / `SlotState` split (docs/30 §30.4) makes the shared `Arc<dyn Model>` the thing to share. `extra_engine` clones
`engine.model()` and takes `Backend::new(model)` (a fresh slot: new flat or paged KV cache and activation buffers), so the
weights, thread pool, RoPE tables and (for a paged model) the shared `KvPool` are reused and `Engine::adopt_prefix`
recognises the same model. The slot joins the weights' `BatchGroup` when `engine.batch-decode` is on.

## 20.3 Settings resolution

📐 `loader.rs` keeps Java's constants and rules:

* **Prefill chunk** (`batch`): `backend.batch` if it is not `auto`; otherwise `256` for a mixture-of-experts architecture
  (`Decoder`, `Qwen3Next` or `Hybrid` with `any_moe()`), `JLLM_METAL_AUTO_BATCH` (default 256, Java
  `-Djllm.metal.autoBatch`) for a dense `Decoder` on the resolved Metal backend, else `64`. A `model_type` starting
  with `gemma3` is raised to at least `256` (`GEMMA3_PICTURE_BATCH`).
* **Backend** (`resolve_backend`): `backend` verbatim unless `auto`; `auto` is `metal` when
  `jllm_metal::metal::available` says so, else `cpu`.
* **Speculation** (`speculation`): `SettingsExt::speculation()` parses `engine.speculative` (`off|false|no|0`, `ngram|prompt-lookup`,
  `draft`, `mtp`; lower-case, untrimmed, as Java), checks `engine.draft-tokens 1..32`, `engine.ngram-max 1..16`,
  `engine.ngram-min 1..ngram-max`, `engine.ngram-window >= 0`, requires `engine.draft-model` for `draft`, and also
  applies `Speculator.Config`'s own check. If the loaded weights have an MTP head (`weights.mtp.is_some()`) and the
  source of `engine.speculative` is `default`, the mode becomes `MTP`.
* **Constraints** (`constraints`): `engine.jump-forward` into the engine, `engine.constraint-masks` into the sampling
  crate's `set_fast_masks`.
* **K/V settings** (`new_backend`): `KvDtype::parse(backend.kv-dtype)`, `set_q4_recent(backend.kv-q4-recent)`,
  `set_q8_rotate(backend.kv-q8-rotate)`, `KvSparse::set(sparse(settings))` (with the one-time note that
  `backend.kv-sparse` turns the paged cache on), then the same notes as Java for Mamba/Qwen3-Next/hybrids and for a
  Mamba model with a non-f32 cache.
* **CPU options** (`new_backend` → `CpuOptions`): `ctx`, `max_batch = batch` (raised by `engine.mixed-reserve` in
  mixed mode, as Java does), threads `backend.threads > 0 ? that : available_parallelism()`, `kv_dtype`,
  `int8 = int8_activations(backend.cpu.int8-activations)`, `deterministic = JLLM_CPU_DETERMINISTIC=true` (Java
  `jllm.cpu.deterministic`). Dense grouped-query decoders use the `KvPool` from `kv_pool` when paged/sparse/tiered
  storage is wanted; hybrids/Mamba/Qwen3-Next keep `CpuModel::new` (`C7` selection).
* **Tier config** (`tier_config`): when `backend.kv-tier` is on: hot/host MB as bytes, `KvBlockCodec.Format.parse`,
  `KvTierConfig.Stream.parse`, prefetch, memory plan, and the directory (`backend.kv-tier-dir`, else
  `$HOME/.cache/jllm/kv-tier`).
* **Batch group and mixed scheduler** (`group` / `batched` / `mixed_config` / `mixed_wanted`): with
  `engine.batch-decode=true` a uniform decoder's slots join one `BatchGroup` (created with
  `engine.priority-order`); `engine.scheduler=mixed` + a uniform grouped-query `Decoder` + `backend.kv-dtype != q4`
  enables mixed passes (`MixedConfig` from `engine.pass-budget`, `engine.mixed-reserve`, `engine.age-promote-ms`,
  `engine.background-chunk-cap`, `min_chunk=16`) and adds the reserve to the slot's batch. Gemma 4's per-layer head
  shapes get no group.
* **Metal stream planning** (`new_backend`): with `backend=metal` and `backend.kv-tier` on, no explicit
  `backend.kv-hot-mb` and no planner, the hot budget is the GPU's free working-set share; the memory planner
  (`plan_streams`, `jllm-metal::planner`) decides streaming versus resident when `backend.memory-plan=true`, and
  `MetalBackend::streams_kv` handles the explicit-hot-budget case. X4's MoE expert split is not ported yet, so the
  dense-decoder planner inputs carry no experts.

## 20.4 ContextBudget: the formulas

📐 `ContextBudget::bytes_per_token(arch, kv)` (KV bytes of one position of the whole model; 0 for Mamba):

```
Decoder, Gqa, uniform    2 · layers · rowBytes(kvDim, kvHeads)
Decoder, Gqa, per-layer  Σ layers with Gqa: 2 · rowBytes(kvDim_l, kvHeads_l)   (Gemma 4)
Decoder, Mla             layers · (q4 ? q8 : kv).rowBytes(kvLoraRank + rope, 1)
Qwen3Next                2 · fullAttentionLayers · rowBytes(kvDim, kvHeads)
Hybrid                   attention == None ? 0 : 2 · attentionLayers · rowBytes(kvDim, kvHeads)
Mamba                    0
```

`rowBytes(width, heads)` is `KvDtype::row_bytes`: `4·width` (f32), `2·width` (f16), `width + 4·heads` (q8, one f32 scale
per head), `width/2 + 2·(width/32)` (q4). Sparse attention (`backend.kv-sparse` on a uniform Gqa decoder) adds
`layers · kvHeads · 2 · headDim · 2 / backend.kv-block` bytes per position (the min/max key summary per block).

`ContextBudget::plan(per_token, max_positions, cap, budget, slots, basis)` is the pure Java function:

```
by_model = max(max_positions, 4096)                    a short-trained model keeps the old 4096
want     = min(cap, by_model)                          cap = backend.ctx-max (default 131072)
fit      = per_token <= 0 ? Long.MAX : max(0, budget) / max(1, slots) / per_token
ctx      = min(want, fit)                              limited_by = ctx-max | max_position_embeddings | the 4096 minimum | memory
ctx      = ctx >= 4096 ? ctx / 1024 * 1024 : max(1024, ctx / 256 * 256)
```

`Plan` carries `ctx`, `per_token`, `budget`, `limited_by`, `basis`; `kv_bytes() = per_token · ctx`;
`describe()` is `"<ctx> tokens (backend.ctx=auto: KV <%.0f perToken/1000> KB/token, <basis>; limited by <limited_by>)"`
with Java's half-up `%.0f` formatting.

**Worked example 1 — `AgentDefaultsTest` (Qwen3-0.6B).** 28 layers, 8 KV heads of 128: `kvDim = 1024`,
`rowBytes = 1024 · 4 = 4096`, `per_token = 2 · 28 · 4096 = 229 376` bytes (229 KB). With `max_position_embeddings =
40 960`, `cap = 131 072`:

| budget | slots | fit | rounded `ctx` | limited by |
|---:|---:|---:|---:|---|
| 12 GB | 1 | 52 315 | 40 960 (want) | `max_position_embeddings` |
| 2 GB | 1 | 8 717 | 8 192 | `memory` |
| 2 GB | 2 | 4 358 → per-slot budget | 4 096 | `memory` |
| 100 MB | 1 | 435 | 1 024 (floor) | `memory` |
| −5 | 1 | 0 | 1 024 (floor) | `memory` |
| 3 GB | 1 | 13 081 | 12 288 | `memory` |

f16 halves the per-token cost (`114 688`), q8 costs `1024 + 4·8 = 1 056` bytes per row (`59 136` bytes per token, just
over a quarter of f32). A model trained on 128 positions has `want = 4096` (`the 4096 minimum`); a model without a KV
cache (`per_token = 0`) gets `fit = MAX` and therefore `4096`.

**Worked example 2 — the docs/10 §10.13 measurement (Qwen3-30B-A3B on a 32 GB M1 Pro).** 48 layers, 4 KV heads of 128:
`kvDim = 512`, `rowBytes = 2048`, `per_token = 2 · 48 · 2048 = 196 608` (192 KiB). Working set 26.8 GB, weights
19.4 GB, reserve `max(512 MB, 26.8/32 = 0.84 GB) = 0.84 GB`, MoE spill `0.10 · 26.8 = 2.68 GB`:
`free = 26.8 − 19.4 − 0.84 + 2.68 = 9.24 GB`, Metal budget `0.6 · 9.24 = 5.54 GB`. The RAM bound is tighter:
`0.6 · (0.75 · 34.36 − 19.4) = 0.6 · 6.37 = 3.82 GB` (32 GiB = 34.36e9 B). `fit = 3.82e9 / 196 608 = 19 430`, rounded
down to 1024: **18 432** positions and a `18 432 · 196 608 = 3.62 GB` cache per slot. With f16 the same budget gives
37 888; with q8 (`50 688` bytes per token) 74 752.

## 20.5 Memory sources in Rust

`ContextBudget::for_model` has Java's four branches and exact `basis` texts:

1. **`tierManaged`** (`backend.kv-tier` on a uniform Gqa decoder, not q4, and streaming not `off` or `backend.memory-plan`
   or a positive `backend.kv-hot-mb`): budget `0.6 · max(0, 0.75·RAM − weights)`; if `backend.kv-stream=off` and
   `0 < hot-mb < budget`, the hot budget wins.
2. **Metal working set** (`ws > 0`): `others = DeviceLedger::global().total()`, `reserve = max(512 MiB, ws/32)`,
   `spill = 0.10·ws` for a MoE `Decoder`/`Qwen3Next` unless `backend.metal.cpu-moe=off`, `free = max(0, ws − others −
   weights − reserve + spill)`, budget `0.6·free`, then the RAM bound if smaller. `ws` is
   `jllm_metal::memory::working_set` (`JLLM_METAL_WORKING_SET_GB`, or the device probe once per process).
3. **Paged CPU cache** (`backend.kv-paged=true`, sparse, mixed scheduler; uniform Gqa, not q4): budget
   `0.6 · max(0, 0.75·RAM − weights)`, capped by `0.9 · direct_free()`.
4. **Flat CPU cache**: budget `0.6 · heap_free()`, then the RAM bound if smaller.

A draft model halves the budget (`; half for the draft model's cache`); `slots > 1` appends `; <n> slots`.

**The numbers Java reads from the JVM are provided by the Rust environment instead:**

| Java | Rust |
|---|---|
| `physicalMemory()`: `OperatingSystemMXBean.getTotalMemorySize()` (container limit) | `/proc/meminfo` `MemTotal` min the cgroup v2/v1 limit on Linux; `sysctl -n hw.memsize` on macOS; 0 if unknown |
| `heapFree()`: old-generation `max − used`, else `Runtime.maxMemory − used` | `JLLM_XMX` (size syntax `4g`, `8192m`, …; default 4 GiB as the Java launcher) with no used part (Rust has no managed heap) |
| `directFree()`: `MaxDirectMemorySize − direct buffers in use` | `JLLM_DIRECT_MEMORY`: a size (`16g`, `8192m`) or `default` (= `JLLM_XMX`); unset = physical memory, which is what the Java launchers set. Slabs in use are a static counter that remains 0: `CpuKvStorage` does not report its slab bytes back into `ContextBudget` yet |
| `-Djllm.ctx.share` | `JLLM_CTX_SHARE` (default 0.6; `ContextBudget::share()`) |
| `-Djllm.metal.workingSetGb` | `JLLM_METAL_WORKING_SET_GB` (already in `jllm-metal`) |

So `ContextBudget::direct_free_with(max, used)` is the pure Java arithmetic and `direct_free()` is its environment
adapter. The helper `physical_memory()` and `heap_free()` are public for tests.

## 20.6 Typed settings and validate

📐 `jllm-base` keeps the raw keys, aliases, sources and generic checks. `settings.rs` adds the pieces that need types
from this crate and the crates above it:

* `SettingsExt::speculation() -> Result<SpeculationConfig>` — the Java `speculation()` (mode parsing, the four range
  checks with Java's texts, draft-model requirement, `Speculator.Config` validation).
* `SettingsExt::sampling() -> Result<SamplingParams>` — the Java `sampling()` (`sampling.*` keys, then
  `SamplingParams::new`'s range checks).
* `AudioSettings::of(&Settings)` and `AudioSettings::cpu_threads(&Settings)` — the Java `AudioSettings` record and every
  `audio.*` check, so `validate_all` can run them without a cycle.
* `parse_moe_layers` — `MoeSplit.parseLayers(backend.metal.cpu-moe)`.
* `SettingsExt::validate_all()` — calls `Settings::validate()` (generic checks), then checks, in Java's message formats:
  speculation; sampling wrapped `sampling.*: <msg>`; `QType::parse(model.quant)` wrapped `model.quant: <msg>`;
  `QType::parse_head(model.head-quant)` wrapped `model.head-quant: <msg>`; `KvDtype::parse(backend.kv-dtype)`;
  `Format::parse(backend.kv-disk-format)` wrapped `backend.kv-disk-format <msg>` (no colon, as Java);
  `Stream::parse(backend.kv-stream)` wrapped `backend.kv-stream <msg>`; `parse_moe_layers` wrapped
  `backend.metal.cpu-moe <msg>`; `AudioSettings::of`.

Each check's message is Java's `<key> <what>, got '<value>'`. Because `jllm-base` runs all generic checks before these,
a settings file with two mistakes can report a different one first than Java's single `validate()` (the base crate's
chapter already records this design constraint). A caller validating the provider's settings should call
`validate_all()`; `validate()` alone leaves the typed keys unchecked.

## 20.7 Saved conversations

The loader itself does not touch cache files, but the loader's engine is what `SmokeTest.persistCache` exercises:
`load` with `backend.ctx=256`, `backend.kv-dtype=f32|f16|q8|q4`, `backend.kv-q4-recent=4`, `engine.speculative=off`;
`Engine::generate`, `save_cache(file, "test-model")`, a fresh engine from `extra_engine` refusing another model's
fingerprint, `load_cache` restoring the same tokens, saving back byte-identically, continuing with the same tokens, and
a third engine `adopt_prefix`ing the original engine's cache (same shared `Arc<dyn Model>`) and continuing identically.
`ModelLoader::load` does not own a `PromptCache`: Java attaches one in the engine from `engine.prompt-cache-mb`; in
Rust `Engine::render_chat` takes `Option<&PromptCache>` from its caller (docs/14), so the loader only validates the
setting.

## 20.8 What is different from Java and why

| Java | Rust | Why |
|---|---|---|
| `newBackend` creates a backend per slot; `extraEngine` builds another `CpuBackend` on the same weights | `Loaded` holds `Arc<ModelWeights>` and `Engine`; `extra_engine` clones `engine.model()` and makes a new slot | the `Model` / `SlotState` split; `Engine::adopt_prefix` compares the shared `Arc<dyn Model>` |
| `Loaded.close()` closes engine then releases `KvPools` and weights | `Loaded::close()` closes the engine; dropping releases the `Arc`s, `Drop` forgets the `paged=auto` decision and the batch-group entry; `KvPools` releases its pools when the last `ModelWeights` `Arc` drops | no `AutoCloseable`; `Arc` lifetime |
| errors are checked Java exceptions | `jllm_base::Error`; loader functions return `Result`; `EngineError` is mapped back | Rust error values |
| `BatchGroup` is a `WeakHashMap<ModelWeights, BatchGroup>` | `GROUPS` is a process map keyed by the weights pointer, removed when `Loaded` drops; each engine holds its `BatchGroup` `Arc` | Rust has no weak-keyed map; same group per loaded weights |
| `kvPool` builds a paged / tiered / sparse pool, or notes why not | `ModelLoader::kv_pool` builds the real CPU `CpuModel::new_kv_pool_with_tier` or Metal `MetalBackend::new_kv_pool` pool into `weights.kv_pools`; shares it across slots, applies `backend.kv-prefix-share`, attaches `KvTier` block spill, and keeps Java's notes/fallbacks | C5/K1/K2/X6 are merged; `CpuModel::new_with_pool` / `MetalBackend::new_kv_pool` consume it |
| `MetalBackend` dense X3, `MambaCpuBackend`, `HybridCpuBackend`, `Qwen3NextCpuBackend` C7 | dense GQA `MetalBackend` is wired for `backend=metal` (and `auto` on macOS), CPU Mamba/hybrid/Qwen3-Next go through `CpuModel`; their Metal backends return `Unsupported(… WP X4)` | X3/C7 merged; X4 families remain |
| `Mmproj.locate` + `VisionContext.open` attaches a projector | `Mmproj` lookup and `attach_vision` follow Java; `VisionContext::open` is called through the `VisionOpener` hook registered by `jllm_media::vision::vision_context::install_loader` (the CLI registers it at startup), then `Engine::set_vision(owns=true)`; `extra_engine` shares it with `owns=false` | breaks the crate cycle (`jllm-media` depends on `jllm-engine`) |
| `ModelLoader` holds `Weights` and `Backend` separately | `Prepared`/`Loaded` own `Arc<ModelWeights>`; `new_backend` builds `Arc<dyn Model>` (CPU dense/paged, Metal dense, or C7 CPU) and `batched` wraps it in a `BatchGroup` member when enabled | `Model`/`SlotState` split of docs/30 §30.4 |
| `int8Activations(auto)` times both paths; `batch-int8-rows=auto` times `CpuMatmul.batchRows` | `auto` int8 is on (native Rust kernels; docs/05 §5.7); numeric `backend.cpu.batch-int8-rows` is passed to `CpuModel::configure_batch_int8_rows` before any matmul, `auto` leaves the default `3` without a timing probe | C6a has no probe; numeric setting is wired, `auto` is not timed |
| `NativeCpu.configure(backend.cpu.native, …)` | setting validated, ignored | the Rust kernels dispatch by CPU feature; no JNI/native library |
| `jllm.ctx.share`, `jllm.metal.autoBatch`, `jllm.cpu.deterministic` JVM properties | `JLLM_CTX_SHARE`, `JLLM_METAL_AUTO_BATCH`, `JLLM_CPU_DETERMINISTIC` | JVM properties have no counterpart in Rust (docs/30 §30.6) |
| GGUF requantize log says `-Djllm.gguf.requantize=none` | same log text; the actual override is `JLLM_GGUF_REQUANTIZE` (owned by `GgufModel`) | keeping Java's log text byte-for-byte |
| `heapFree` / `directFree` read the JVM | `JLLM_XMX` / `JLLM_DIRECT_MEMORY` / physical memory, no used heap part, direct-in-use counter 0 | no JVM; see §20.5 |
| `ModelLoader.newBackend` applies `backend.cpu.batch-int8-rows` and native config before any matmul | `new_backend` calls `CpuModel::configure_batch_int8_rows` (numeric value) before constructing the model; `backend.cpu.native` / `native-lib` are validated only | C6a timing probes / JNI native loader are not ported |

## 20.9 How it is checked

`cargo test -p jllm-engine` (97 tests total):

* **`src/settings.rs`** (3 unit tests): `SpeculationMode` parsing (all synonyms and the error text), ranges
  (`draft-tokens`, `ngram-max`, `ngram-min`, `ngram-window`) and `draft-model` requirement, `Speculator.Config`'s own
  error; `sampling()` equals the bundled properties plus `SamplingParams` validation wrapped by `validate_all()`;
  every typed validation message (`model.quant`, `model.head-quant`, `backend.kv-dtype`, `backend.kv-disk-format`,
  `backend.kv-stream`, `backend.metal.cpu-moe`, `audio.*`), accepted valid settings, `parse_moe_layers`.
* **`src/context_budget.rs`** (2 unit tests): all `AgentDefaultsTest` plan cases, `Plan::describe`, size parsing,
  `direct_free_with`, non-negative `direct_free`/`heap_free`.
* **`src/loader.rs`** (2 unit tests): `Mmproj.choose`/`stem` ranking (including split and quant suffixes, `.incomplete`
  exclusion), explicit `ctx`/`batch`, `resolve_backend`, `int8_activations`, `tier_config`, `mixed_wanted`.
* **`tests/loader.rs`** (10 integration tests):
  * `agent_defaults_context_arithmetic` — the full `ContextBudget` part of `AgentDefaultsTest`: Qwen3-0.6B
    `fixtures/model/arch/hub-qwen3-0.6b.json`, f32/f16/q8 bytes per token, all plan rows, paged-off-heap and mixed
    scheduler cases, `explicitCtx`, and the `--ctx lots` / `--backend.ctx-max 100` rejections. The JVM
    `Arena.ofAuto` 64 MB slab/directFree delta is skipped (there is no automatic arena here; the formula is tested
    purely).
  * `agent_defaults_priority_scope` — `Priority` default/scope/parse; the device-order ordering lives in the
    `jllm-engine` batch-group tests and the `OpenAiFeatures.parse` body/header priority checks in `jllm-server`.
  * `for_model_uses_cpu_heap_direct_memory_and_tier_formulas` — `ContextBudget::for_model` on the committed
    `golden/gguf-families/llama.gguf` weights: flat heap budget with RAM bound, paged direct-memory cap, tiered
    budget, draft halving and `; 2 slots`.
  * `create_backend_and_context_length_use_the_settings` — `create_backend`, explicit context and batch, auto batch
    64 and `context_length` agreeing with `ContextBudget::for_model`.
  * `resolve_local_gguf_and_local_selection` — missing local `.gguf` error, local `.gguf` source, a `config.json`
    safetensors directory without network, a complete local GGUF chosen by `gguf-quant` without network, and
    `prepare` of the small GGUF.
  * `wired_speculation_paging_mixed_and_metal_boundaries` — `engine.speculative=ngram` loads, `backend.kv-paged=true`
    yields a paged slot (`engine.is_paged()`), `engine.scheduler=mixed` yields a batched member with mixed passes and a
    paged cache, and dense `--backend metal` no longer returns a stale `WP X3` gate (on a machine without Metal it
    reports the device error).
  * `smoke_persist_cache_like_smoke_test` — `SmokeTest.persistCache` over all four KV dtypes on the committed
    llama GGUF: save/read header, wrong fingerprint refused with "another model", load, byte-identical re-save,
    restored continuation equal, `extra_engine` + `adopt_prefix` continuation equal.
  * `eos_ids_reads_generation_config_and_family_stop_tokens` — scalar/list `eos_token_id` and both error texts.
  * `gguf_hub_settings_validation` — `GgufHubTest` settings rows through `validate_all()`.
  * `settings_validate_all_matches_java_check_messages` — sample Java messages from `AgentDefaultsTest`/settings.
* Existing tests of the crate (sampling, constraints, engine mock, scheduler, slot pool, Java differentials) are
  unchanged: 23 `engine_mock`, 5 `engine_java`, 8 `constraints_java`, 5 `scheduler_policy`, 5 `slot_pool`,
  5 `toolcall_port`, 4 `sampling_java`, 1 `constraint_bench`, 1 `fast_masks_off`.

The Java checks that need a large Qwen3-0.6B directory (`SmokeTest.main`'s model-dependent checks) are not run; the
tests use the committed `fixtures/golden/gguf-families/llama.gguf` and skip gracefully if a fixture is absent. The
real-backend loader/interaction checks in `jllm-engine/tests/real_backend.rs` (11 tests) and `jllm-server/tests/`
(`real_api.rs`, `console.rs`) load `llama.gguf` through `ModelLoader` with paged/mixed/sparse/tiered settings,
speculation modes (`ngram`, `draft`) and an MTP-head model (`tiny-qwen35-mtp.gguf`, Engine-level) and pass on the
real CPU backend. `cargo build --workspace` and `cargo clippy -p jllm-engine --all-targets` are clean.

## 20.10 Not done and uncertain

* **Metal X4 families**: dense grouped-query-attention `MetalBackend` is wired (`backend=metal`, and `auto` on macOS),
  but `Qwen3NextMetalBackend`, `HybridMetalBackend`, `MambaMetalBackend`, DeepSeek MLA, MoE host routing/CPU split and
  per-layer head shapes still return `Unsupported(… WP X4)`; `backend=auto` on macOS therefore fails cleanly for
  those families. Real Apple Silicon/X8 hardware parity and MoE runtime re-planning remain outside L1.
* **Large checkpoints:** the Qwen3-0.6B and real Qwen3.5/MTP checkpoints used by the Java checks are absent from
  `fixtures/cache`; `real_backend.rs` runs the committed 0.3 MB fixtures, so `tiny-qwen35-mtp.gguf` could not be loaded
  through `ModelLoader` (its 96-token vocab has no byte-level tokenizer; MTP is checked at `Engine` level). The
  paged/mixed/sparse/tiered loader + HTTP checks use the tiny llama GGUF. No 24 h soak or real-model throughput run was
  done here.
* **Paged / sparse / tiered CPU direct-memory accounting**: pools and tiers are created and attached, but
  `ContextBudget::direct_free` still reports no slab usage (the static counter is not wired to `CpuKvStorage`).
* **Vision opener registration**: `attach_vision` opens projectors through the process-wide `VisionOpener` hook;
  `jllm_media::vision::vision_context::install_loader()` must be called before `ModelLoader::load` in a process that
  links the crates separately. The `jllm` CLI and console model manager call it; library callers/tests that load a
  GGUF with an mmproj must call it too. The engine-side picture path is bridged by `Engine::vision` / `MediaVision`.
* **CPU tuning knobs** remain partly unwired (`backend.cpu.native` / `native-lib` validated only;
  `backend.cpu.batch-int8-rows` numeric value wired through `configure_batch_int8_rows`, `auto` uses default 3 without
  a timing probe; `int8=auto` always on).
* **Prompt cache**: `engine.prompt-cache-mb` is validated but not attached to the engine; callers pass a
  `PromptCache` to `render_chat` (the existing engine API).
* **Memory numbers**: `heap_free` uses `JLLM_XMX` without a used-heap part; `physical_memory` reads `/proc`+cgroups or
  `sysctl` (a container path other than the root cgroup is not parsed); no Java `forModel` golden compare of the
  `basis` log strings across machines (the formulas are checked with the public memory probes and pure tests).
* **`ModelLoader.download`** has no test of its network paths (Hub tests live in `jllm-model`); the local resolve and
  the vision-name matching are tested.
* **`AgentDefaultsTest`'s OpenAI request priority fields** (`OpenAiFeatures.parse`, the `X-Jllm-Priority` header) are
  checked in `jllm-server` SV2 tests; this loader test still checks only `Priority`'s scope/parsing.
