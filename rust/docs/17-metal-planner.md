# 17. Metal planner: memory budget, expert placement, device ledger, kernel self-check

The crate `jllm-metal` gets the planning layer of the Metal backend (work package X5 of
[docs/30 §30.9.4](../../docs/30-rust-rewrite.md)): `metal/MemoryPlanner.java`, `MemoryGovernor.java`,
`DeviceLedger.java`, `ExpertPlacement.java` and `MetalTuner.java`. Chapter 07 covers the device seam under them.
The Java side is [docs/26 §26.2.6](../../docs/26-tiered-kv-and-memory-planner.md) (the budget),
[docs/12](../../docs/12-mixture-of-experts.md) (expert placement) and [docs/08 §8.14](../../docs/08-metal-backend.md)
(the start-up self-check). Rules: [AGENTS.md](../AGENTS.md).

## 17.1 In plain words

🧸 The GPU has a fixed amount of memory that it will let us use, and a model wants more than that. Three things compete for
the room: the weights, the KV cache (which grows with every token of the conversation), and everything else. The planner
looks at the numbers and makes two decisions. First, it moves the experts that are picked least often of a mixture-of-experts
model to the CPU, where they are slow but cheap to keep. Second, if even that is not enough and the conversation is very long,
it keeps the KV cache in host memory and copies one layer at a time. It takes whichever costs less per generated token.

The self-check is the other half: before a new GPU kernel is trusted, it is run next to the old one on made-up data. If the
answers differ, it is not used. If the answers agree and the GPU is faster, it is used. The result is saved next to the
user's cache, so the check runs once per machine and kernel source.

## 17.2 The pieces

| Rust | Java | What it holds |
|---|---|---|
| `java.rs` | `String.hashCode`, `java.util.Random`, `Formatter`, `Properties` | the Java library behaviour that names files, seeds data and writes the tuner's cache |
| `expert_placement.rs` | `ExpertPlacement` | `plan` (greedy cost per byte), `cost`, `last_layers`, `shares`, the counts file: `stats_file`, `load`, `add`, `add_later` |
| `planner.rs` | `MemoryPlanner` | `Inputs`, `Plan`, `plan` (resident against streamed), `Hysteresis`, `next_cap`, `describe` |
| `governor.rs` | `MemoryGovernor` | `due`, `back_off`, `record` and the 40-entry history, the hysteresis and the plan lines |
| `ledger.rs` | `DeviceLedger` | `Resident` trait; `add`, `remove`, `total`, `others`; `DeviceLedger::global()` |
| `memory.rs` | `MetalMemory` | the working set (asked once per process); the minimal counter is gone (see §17.4) |
| `tuner.rs` | `MetalTuner` | `Tuner`: the cache file, `decode_attention`, `decide` (flash prefill and flash decoding), `decode_threads` |

## 17.3 How it works

**The budget.** The planner has one number to satisfy: `fixed + experts + KV ≤ budget`, where `fixed` is everything that
is neither experts nor KV. `candidate` computes how far over the budget a mode is (`need`), asks `expert_placement::plan`
to free at least that many bytes, and reports what it moved and what the placement costs. It does this twice, once with
the KV resident and once with the KV streamed (only the two windows on the GPU). `plan` then keeps the resident plan when it
fits and is no more expensive, and otherwise the streamed one. If neither fits, the one that overshoots less wins.

**Worked example** (the input of `MemoryPlannerTest`, 48 layers of 128 experts, top 8, 3.1 MB per expert; budget 22 GB,
fixed 2 GB, 60 000 positions of KV at 98 304 bytes each). The experts take 19.05 GB and the KV 5.90 GB, so `need` =
2 + 19.05 + 5.90 − 22 = 4.94 GB. Without usage counts a layer is only ever moved whole, and a whole layer frees
128 × 3.1 MB = 396.8 MB, so 13 layers go (1 664 experts, 5.16 GB). The expert cost is 13 × 100 µs of round trips plus
1 664 × 3.23 µs of CPU work (one expert's share of a token: 8/128 picks × 3.1 MB / 60 GB/s) = 6 673 µs per token. Streaming
the same context would cost 48 × 100 µs + 60 000 × 98 304 / 30 000 bytes/µs = 201 408 µs per token, so the resident plan
wins. The load log (`describe`) prints it as:

```text
budget 22.0 GB: fixed 2.0 GB, experts 19.0 GB (5.2 GB on the CPU), KV 5.9 GB on the GPU (resident)
cost per token: experts 6673 us + streaming 0 us; 4.9 GB over the budget: 5.2 GB of experts to the CPU
```

**Expert placement.** `plan` greedily frees bytes. It keeps, per layer, the experts sorted by their expected picks per token
`p(l, e) = (count + 1) / Σ(count + 1) × topK` (`shares`), so the least used come first. Each step takes the cheapest move per
byte freed: either the next coldest expert of a layer that already has CPU experts (its cost is only its own picks), or
opening a new layer with its `k` coldest experts, whose one round trip (`SYNC_US`) is shared by the `k` experts. A layer
without counts is uniform, so it is only moved whole; splitting it would cost a packed copy and a remap per step for no saving.
Example from `ExpertPlacementCheck`: layer 1 has counts `[1000 × 6, 0, 0]` and layers 2–4 have counts 100 everywhere. Freeing
200 bytes moves experts 6 and 7 of layer 1 (their share is 1/6008 each), not a whole layer.

**Hysteresis and caps.** `Hysteresis::accept` replaces the current plan only when it no longer fits, or when the new cost is
at least 20 % lower and 30 s have passed since the last change. A demand that flaps by ±10 % around a threshold therefore causes
no re-plan at all (the test runs 1 000 checks). `next_cap` grows a block pool's cap by a factor (at least to hold what is
committed with the same headroom) once 85 % of it is committed, never beyond the pool's full size.

**The device ledger.** `DeviceLedger::total` adds every open backend's own buffers and, once per weights object, the weights'
GPU share. `others(me)` is the same over the other backends, skipping the weights `me` runs (`me` counts those itself). The Java identity
sets are `Vec`s of `Arc<dyn Resident>` compared by pointer. The `weights()` token is a pointer or id of the owner.

**The counts file.** `~/.cache/jllm/expert-usage/<hex hashCode>-<hex length>.txt` holds one line per MoE layer
(`<layer>:<picks per expert, comma-separated>`) and a header naming the model key, because the file name is only a hash of it.
The hash is Java's `String.hashCode` over UTF-16 code units, so the name is the same in both languages. `add` reads, adds the
delta, halves a layer that passes 2³⁰ picks, and replaces the file: it takes an in-process lock, then an exclusive file lock on
`<name>.lock` (`File::lock`, the counterpart of `FileChannel.lock`), writes a temporary file in the same directory and renames it.
`add_later` does the same on a saver thread.

**The self-check.** `Tuner::decode_attention` runs `attention_dec` and `attention_t` on the same synthetic data (Java's
`Random(13)` draws, so the same bytes as Java): a 2048-key context and a 400-key one on the GPU, 600 and 100 keys on the
emulator. It keeps `attention_dec` when the output agrees (`max |a − b| ≤ 1e-3 · max |a| + 1e-5`) and, on a GPU, when it is at
least 3 % faster over 2048 keys and not slower over 400. On the emulator there are no timings, so agreement alone decides.
`Tuner::decide` does the same for the flash prefill forms (`attention_fa`, `attention_fb`, and for a q4 cache
`attention_fa_d{D}_q4`) and for flash decoding; `decode_threads` times the single-token matmul at 64, 128 and 256 threads.
Each decision is cached under a key of device name, source hash, shape and cache type (spaces, `=` and `:` replaced by `_`).

## 17.4 Mapping from the Java classes, and what is different

* **Doubles and the planner's arithmetic.** The Java `double` expressions are kept in the same order, so the bits agree.
  The Java `Formatter` (`%.1f` in the load log) rounds HALF_UP on the shortest decimal (`0.25` → `0.3`, `2.675` → `2.68`);
  `java::fixed` does the same, because C's `printf` gives `0.2` and `2.67`.
* **`String.hashCode`** is the 31-polynomial over UTF-16 code units with wrapping `i32`. `java::string_hash_utf16` takes the
  units, so a lone surrogate hashes as Java does. `shader::java_string_hash` is the same function (kept for the kernel source).
* **`java.util.Random`** is ported (48-bit LCG, `nextInt(bound)`, `nextFloat`, `nextDouble`). The random cases of
  `ExpertPlacementCheck` and the self-check's data come from it, so the inputs are Java's.
* **`Properties`.** The cache file is read with `jllm_base::properties::parse` and written with `java::store_properties`, which
  escapes as `Properties.saveConvert` does (`=`, `:`, `#`, `!` inside values too). Java writes its hash-table order for the
  entries; Rust writes them sorted. The body lines are the same text.
* **Globals and settings.** Java reads `-Djllm.metal.*` in static fields. Here the costs are a `Costs` value
  (`sync_us`, `cpu_bytes_per_us`), the intervals are arguments of `MemoryGovernor::with_intervals`, and the forced choices are a
  `TunerConfig`. The settings layer (`backend.metal.*`) fills them when the backends are wired (X3).
* **Identity.** `DeviceLedger.LIVE` (an `IdentityHashMap` set) becomes a `Vec<Arc<dyn Resident>>` compared with `Arc::ptr_eq`;
  the per-weights set of `counted` becomes a `HashSet<usize>` of the weights token.
* **Exceptions.** A kernel that fails inside the self-check is a verdict (`Verdict::NO`), as the Java `RuntimeException` catch
  does. An allocation failure before the check propagates (`Result`), as it does in Java.
* **The memory counter.** `memory.rs` had a minimal `ledger_add` / `resident_bytes` counter. Nothing in the workspace used it;
  `DeviceLedger` replaces it.
* **The file lock** is `File::lock` (stable since Rust 1.89; the workspace is pinned to 1.97), not a `FileChannel` lock.

## 17.5 How it is checked

* `tests/memory_planner.rs`: `MemoryPlannerTest` ported: the same inputs (48 layers, 3.1 MB experts, 22 GB budget) and the
  same assertions (fits moves nothing, monotone growth, streaming at 1 M positions, usage statistics keep the hot experts,
  hysteresis, flapping, cap growth), 8 tests.
* `tests/expert_placement_check.rs`: `ExpertPlacementCheck` ported, including its 200 random trials from `Random(3)`; `shares`.
* `tests/java_x5.rs`: the differential test. `rust/fixtures/metal/java_x5.txt` (741 KB, under the 1 MB limit) holds scripted
  inputs and Java 21's outputs from unmodified copies of the four classes: 70 plans with their log lines, 200 placements with
  their costs, last-layers and shares, 300 cap steps, 4 000 hysteresis steps, 15 string hashes, the kernel source hash, the
  counts file names, four counts-file scenarios (including a damaged file, CRLF and a foreign model's file), 60 ledger
  operations with totals and `others`, and 300 governor operations. Doubles are compared bit for bit.
  The harness lives in the scratchpad (it never touches `../src`); its source is not committed, only its output.
* `tests/tuner_emu.rs`: the self-check on the CPU emulator (`libjllm_metal_emu.so`, skipped without it). It checks the source
  hash, that `attention_dec` is chosen and cached under the Java key, that a planted cache answer is used, that the answer is
  kept within one process, that forced choices skip the check and write nothing, that `decide` picks `attention_fb` for F32 and
  caches it, the q4 key with its recent window, and `decode_threads`. Java's `Properties.load` reads a Rust-written cache file
  (checked by hand with a scratch `PropsTool`), and `fixtures/metal/java_tuning.properties` (written by Java's
  `Properties.store`) is read here, and Rust's writer produces the same body lines for the same entries.
* `src/java.rs`, `src/tuner.rs`: unit tests for the Java facts (`new Random(42).nextInt()` = −1170105035, the `%.1f` and
  `%.1e` rounding, the escapes), each checked against the JDK.

The emulator tests found one thing about their own inputs: a q4 cache needs its q4 attention kernel
(`attention_g1_d64_q4`); the F32 name runs the F32 kernel on q4 parameters and crashes in the emulator. The caller (the backend,
X3) chooses the name from the cache type, as Java does. Nothing in `MetalTuner` checks it.

## 17.6 What is not done

* **`MetalTuner.prefillMatmuls`** (the half-weight `*_hmma` choice per prefill shape) is `unimplemented!` (WP X5). It walks the
  model's `ModelWeights` and the shapes of every layer (`jllm-model` types). This crate does not depend on `jllm-model` yet.
* **Running the Java `MetalTuner` itself** on the emulator. It needs `MetalKernels` and the model classes, and the FFM API is
  a preview feature on Java 21. The decisions are compared by reading the Java code and by the Java-side file checks, not by
  running Java's tuner end to end.
* **On a real GPU** the timing rules (3 %, 5 %, 97 %, 103 %) have not been measured on Apple Silicon. They are ported as written.
* **Settings.** The `backend.metal.cpu-moe.*` keys and the `-Djllm.metal.*` properties are not read yet; the constructors take
  the values.
* **Who calls the planner.** The backends (`MetalBackend`, the hybrid and Mamba backends) are X3 and X4. Nothing outside this
  crate calls these types yet, and `DeviceLedger::global()` has no users.
