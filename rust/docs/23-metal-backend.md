# 23. Metal backend: `MetalBackend`, the KV caches and tiered storage

This chapter completes the Metal side of the port (work packages X5, X3 and X6 of
[docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages)):

* **X5** — the planner, governor, ledger, expert placement and the tuner's prefill matmul self-check;
* **X3** — `MetalBackend` on top of `Metal` / `MetalKernels` / `DecodeProgram` and the `Model` / `SlotState` split of
  [§30.4](../../docs/30-rust-rewrite.md#304-the-backend-interface-and-who-owns-what), with the flat cache, saved states,
  prefix copy, greedy pipe, batched and mixed passes;
* **X6** — `StreamedKv` (the host-resident cache with two layer windows) and `MetalKvStorage` (the paged pool's GPU
  block memory).

The Java specification is [docs/08](../../docs/08-metal-backend.md) (`MetalBackend`, `MetalKernels` and the kernels),
[docs/24](../../docs/24-paged-kv-cache.md) (the paged cache), [docs/26](../../docs/26-tiered-kv-and-memory-planner.md)
(tiers, streamed KV, planner) and [docs/17](17-metal-planner.md) (the X5 classes in Rust). [Chapter 07](07-metal-device.md)
covers the device seam below this one. Rules: [AGENTS.md](../AGENTS.md).

## 23.1 In plain words

🧸 Imagine a model as a recipe card with two layers of workers. A **camera team** (the GPU) does the arithmetic: it
multiplies every tile, swirls the attention weights and writes the numbers down. A **prompt librarian** (the CPU host
code) tells the camera team what to do, in what order, and where every number lives. Java made a whole librarian for every
conversation; in Rust there is **one librarian per model** (the `Model`), and every conversation is only a **bookmark**
(the `SlotState`) that says where its notes are. That is the design of [§30.4](../../docs/30-rust-rewrite.md#304-the-backend-interface-and-who-owns-what),
and it means the expensive shader compilation, the weight buffers and the workspace are shared by all the conversations
of a model rather than repeated per conversation.

The librarian has three ways to keep a conversation's notes:

1. **A flat notebook** (`SlotKv::Flat`): one page per layer, exactly `ctx` positions long. Simple, always resident, and
   the path Java calls the ordinary cache.
2. **A shared cabinet of loose-leaf pages** (`SlotKv::Paged`): conversations hold a little **table of contents** (the
   block table) into a pool of 16-position pages. Two conversations with the same beginning point at the same pages; a
   page is copied only when one of them wants to scribble in it. Pages that fall out of the cabinet go down to a warm
   shelf (memory) and then to a warehouse (SSD files), and come back when a later prompt asks for the same beginning.
3. **A host notebook with a reading desk** (`SlotKv::Streamed`): the whole notebook stays in ordinary memory (or
   memory-mapped files), and only the few pages of **one layer at a time** are carried to the GPU's desk in one of two
   small windows. The GPU runs exactly the same flat-cache kernels over the same bytes, so the result is bit-identical
   to the flat notebook.

## 23.2 The pieces

| Rust | Java | What it holds |
|---|---|---|
| `crates/jllm-metal/src/backend.rs` | `metal/MetalBackend.java` (3,436 lines) | `MetalOptions`, `MetalBackend` (`Model`), `MetalSlot` (`SlotState`), `FlatReader` / `MemReader` save readers, the layer plans, flat / paged / streamed KV, batched and mixed passes, `MetalPipe` (`GreedyPipe`), `PagedSnapshot` (`StateSnapshot`) |
| `crates/jllm-metal/src/streamed_kv.rs` | `metal/StreamedKv.java` | `StreamedKv`: per-layer host rows (in memory or unlinked memory-mapped files), two K/V GPU windows, stage / write-back / prefetch / counters |
| `crates/jllm-metal/src/kv_storage.rs` | `metal/MetalKvStorage.java` | `MetalKvStorage`: per-layer K/V block buffers, optional per-block key summaries, `KvStorage` (copy / save / load / grow / codec) and the `DeviceLedger` registration |
| `crates/jllm-metal/src/tuner.rs` | `metal/MetalTuner.java` | `prefill_matmuls` (`prefillMatmuls`): probes each distinct prefill matrix shape with the f32 and half-weight `*_hmma` kernels and caches the answer; `decode_attention`, `decide`, `decode_threads`; `JavaRandom` data |
| `crates/jllm-metal/src/{planner,governor,ledger,expert_placement,java}.rs` | `metal/{MemoryPlanner,MemoryGovernor,DeviceLedger,ExpertPlacement}.java` | X5 (see [chapter 17](17-metal-planner.md)); unchanged except for the fixed formatter test expectation (`1.2e-07`) |
| `crates/jllm-metal/src/kernels/writers.rs` | `metal/MetalKernels.java` | the kernel writers used by the backend and by `GgufMetalCheck`: matmul / matmul3 / swiglu / moe up+down / rmsnorm / rope / KV stores (f32, f16, q8, rotated q8, q4, paged) / attention forms / decode attention / argmax / embed token |
| `crates/jllm-kv/src/storage.rs` | `kv/KvStorage.java` | the `KvStorage` trait gained `as_any()`, so the Metal backend can reach a pool's `MetalKvStorage` buffers without a downcast on every trait call |

The kernels themselves are the Java `kernels.metal` source (included with `include_str!`), not a copy — see
[chapter 07](07-metal-device.md).

## 23.3 How it works

### 23.3.1 One model, many slots

`MetalBackend::new(weights, MetalOptions)` builds everything shared:

* one `Metal` context and one `MetalKernels` (behind a `Mutex`, so slots of a model serialise on the device just as the
  Java `BatchGroup` device lock does);
* the wrapped weight buffers (`Metal::wrap_range`, zero-copy) — one `LayerPlan` per decoder layer: attention norm,
  q/k/v/o weights (and optional biases, QK-norms, value norm), rotary table buffers, attention choice
  (`attention_g{group}_d{head}{suffix}`), dense MLP weights and post-norms, layer scalar;
* the activation workspace: `x`, `xb`, `q`, `att`, `hidden`, `scores`, `logits_buf`, `logits_all`, `row_k`, `row_v`,
  `flash_part`, optional `k_stage` / `v_stage` rows;
* the tuner and its cache (`MetalTuner`), the `prefill_matmuls` decision, and the decode threadgroup choice.

`MetalSlot` holds only mutable per-conversation state:

```
MetalSlot
 ├─ id: u64                      unique; mixed into the replay step key
 ├─ rope_custom_from: usize      usize::MAX = no custom rope positions
 ├─ state_row_bytes: usize
 └─ kv: SlotKv
     ├─ Flat     { keys: Vec<Buffer>, vals: Vec<Buffer>, rings: Option<Vec<Q4Ring>> }
     ├─ Paged    { seq: PagedSequence, page_tbl: Buffer, page_shift: i32 }
     └─ Streamed { streamed: StreamedKv, win_k: [Buffer; 2], win_v: [Buffer; 2] }
```

The slot's `KvSequence` is the `PagedSequence` itself (`as_paged` / `as_paged_mut` are implemented by K1), and the
page-table sink mirrors every table change into `page_tbl` (a device buffer of `i32` block ids). The kernels address a
position `p` as `((table[p >> shift] << shift) | (p & (B - 1))) * row_bytes`; `paged` and `streamed` caches are selected
by `MetalOptions` (a `KvPool` or a `KvTierConfig` with `Stream::Force`).

### 23.3.2 A forward pass

For a single-slot pass `run_segment(slot, tokens, pos, logits)`:

1. Check `0 < n <= max_batch` and `pos + n <= ctx`; `slot.begin_write(pos, n)` runs *before* any dispatch so a paged
   cache has private blocks for every row the kernels are about to write.
2. Embeddings are gathered **on the host** from the Q8_0 embedding tensor (`QTensor::dequantize_row`), scaled by
   `embed_scale`, and copied into `x` (Java's `embed` kernel gathers the same rows on the GPU; host gathering lets the
   emulator and a real GPU use the same code and keeps the embedding matrix on the normal path).
3. `k.begin()` records one command buffer. For every layer `l`:

   * `rmsnorm(x -> xb, input_layernorm[l])` (or fused into the first projection when `n == 1` and the kernel supports
     it);
   * q/k/v projections: `matmul3` (or `matmul_qk_eq_v` for attention_k_eq_v), optional biases, optional QK-norms, the
     value norm, and the KV store (`rope` + `kv_store_*` for the flat cache, `kv_store_paged` for the paged cache, or
     `rope` + `kv_store_*` into the current window for the streamed cache);
   * attention: `attention_row` / `attention` (tiled, `ATT_TILE = 32`), `flash_prefill` (`attention_fa`), `flash_attention`
     (`attention_fb`), or `decode_attention` (`attention_dec`), chosen by the tuner's decisions, `n`, `pos` and `ctx`;
   * output projection with optional post-attention norm, residual add;
   * MLP: RMSNorm, `swiglu` (gate/up fused, SiLU or GELU tanh), `down` projection, optional post-MLP norm, residual add;
   * layer scalar, if the family has one.
4. For `SegmentLogits::Last`: RMSNorm of the last row, LM head matmul into `logits_buf`, soft-cap if any; copy to the
   caller's slice. For `Rows`: normalise all `n` rows into `xb`, matmul into `logits_all`, copy rows (with the head's
   row count, not the caller's stride, as in Java). For `None`: no head matmul.
5. `commit_and_wait`; on error `abort` and return the `MetalError` wrapped as `jllm_base::Error`.

The attention arithmetic is the Java kernel, not a reimplementation: `scale = 1/sqrt(head_dim)` (or the layer's own
scale), `att = softmax(q kᵀ · scale) v`, with optional soft-cap `cap·tanh(score/cap)`, sliding window `[pos-window+1,
pos]` when `window > 0`, and the q8 rotation divisor `1/B` (`B = block(head_dim)`, the Walsh-Hadamard block) when
`backend.kv-q8-rotate` is on. Special attention (sinks, chunk, temperature; the gpt-oss / Llama 4 families) passes an
extra `AttnExtra` buffer; q4 is refused for those families at construction, exactly as Java does, and the backend falls back
to q8 with the same note.

### 23.3.3 Flash decisions and replay

The tuner (`tuner.rs`) runs each candidate kernel beside the reference on synthetic Java-`Random` data:

* `decode_attention`: `attention_dec` against `attention_t`, agreement `max|Δ| ≤ 1e-3·max|a| + 1e-5`; on a GPU it must also
  be at least 3 % faster on 2048 keys and not slower on 400 keys; the emulator decides on agreement alone.
* `decide`: flash prefill (`attention_fa`, and the q4 variant) and flash decoding (`attention_fb`) for each head shape and
  KV type, cached under `device|source_hash|...`.
* `prefill_matmuls` (X5): for each distinct prefill matrix shape of the model (`probes`), run the f32 kernel and the
  half-weight `*_hmma` kernel on the same synthetic input, compare `max|Δ| ≤ 1e-3·max|ref| + 1e-5`; on a GPU the half-weight
  form is chosen only when it is at least 3 % faster. On the emulator the agreement is reported but the f32 form is kept
  ("emulator: no timing, f32 kept"), as the same conservative rule as the other timing-based choices. `-Djllm.metal.hmma`
  / `hmma_quants` still force exactness or lossy types as in Java.

Decode replay uses `DecodeProgram` (see chapter 07). A single-token decode with the flat cache records its dispatches once
under a step key:

```
key = (pipelined << 0) | (decode_attn << 1) | (decode_attn || (flash_decode && pos+1 >= min_len) ? 4 : 0)
    | split counts for each distinct attention window
    | mix(slot.id)
```

Java's key is per backend instance, so the slot id is implicit; here one `MetalBackend` can own many slots, so the slot
id is mixed in — without it a second slot would replay a recording whose KV bindings point at the first slot's buffers
(the bug the new `forward_all` test caught). The first replay is checked command-by-command against a fresh recording;
any field the writers did not declare as a step variable (`pos`, KV row offset) turns replay off for that key.

### 23.3.4 Pipelined greedy decoding

`greedy_pipe(slot, vocab)` returns `Some(MetalPipe)` when the emulator/device supports `waitPending` and the slot is a
flat cache. The same pipe state is exposed slot-less through `Model::greedy_pipe_state` and friends, so a lone
`BatchGroup` member runs the GPU run-ahead pipe too (Java `Member.greedyPipe`); `Member` with two or more members
withholds it so the device lock serializes the passes. The pipe keeps a 4-slot ring buffer on the device:
`embed_token` reads the token from ring slot `i`, layers run at `pos`, the LM head writes `argmax` to ring slot `i+1`.
`submit(Some(token), pos)` writes an explicit token (prefill's last token); `submit(None, pos)` continues from the
previous step's argmax; `next()` waits until only the requested step remains pending (`wait_pending(keep)`) and reads its
ring slot; `drain()` commits and waits for everything. Rewinding (a duplicate or mismatched explicit token while steps are
in flight) is rejected with an invalid-argument error, as Java's `Pipe` does. The pipe reuses the replay program when
possible and invalidates it when `vocab` changes.

### 23.3.5 Batched and mixed passes

`forward_batch(rows)` and `forward_mixed(segments)` are accepted only for **paged** slots of the same model (`Ok(false)`
otherwise, so the engine falls back to running the slots one by one). This matches Java's `forwardBatch` / `forwardMixed`
contract: the batch/mixed path writes into the slots' caches, not into the model's own slot. A mixed pass first validates
that all segments' slots are paged, distinct, have no custom rope positions, `tokens` non-empty and fit in `ctx`, and that
the total rows fit `max_batch`; each slot `begin_write`s its own range. All segment tokens are embedded at their `row_start`
in `x`; per layer the projections run over all rows, then RoPE / KV stores per segment, then longer segments' attention
one after another (the same order Java's `MixedPassChecks` expects), then single-token segments. Logits are copied at the
end of the pass using the same row packing (`SegmentLogits::Rows` then `Last` for each segment), and the tests compare
mixed output against the alone script within `1e-4·max|logit| + 1e-5` and equal argmax, as the Java check does.

### 23.3.6 Saved states, prefix loads, snapshots and prefix copy

The state format is Java's text, e.g. `kv q8 rot layers=28 kvDim=1024 headDim=128` or
`kv q4 recent=128 layers=28 kvDim=1024 headDim=128`. The row layout is the flat cache's row layout:
per layer, per position, the K row then the V row (f32 / f16, q8 `kv_dim` int8 + `kv_heads` f32 scales, q4 nibbles +
halves), with the q4 recent window appended per layer as in `KvCache::write`.

* **Flat save/load** reads and writes through `Buffer` views; `load_state_prefix(n, stored, input)` reads `n` rows per
  layer and skips `(stored - n) * 2 * row_bytes` per layer (stream-skipping; the whole input is consumed, as Java's
  `KvStateTest` checks). `state_reader()` returns `FlatReader`, which a background save can write while the slot continues
  (save-while-serving).
* **Paged save/load** uses each logical position's physical row via the block table; `snapshot_state(slot, n)` takes a
  `PagedSequence::snapshot`, retaining the pool blocks and writing the same bytes as `save_state` (`PagedSnapshot`).
  `copy_state_from` on paged slots calls `share_from` (zero-copy prefix sharing).
* **Streamed save/load** writes/reads the host rows per layer; `state_reader()` assembles a `MemReader` copy of the
  streamed host rows. Cross-kind copy (flat <-> streamed) is implemented by row copies, which is what `TierChecks` expects
  when it copies a streamed slot into a flat one.
* **q4 recent rings** are saved and restored in the ring slot layout (tagged positions), matching the flat CPU cache's
  recent-window format.

### 23.3.7 X6: `StreamedKv` and `MetalKvStorage`

`StreamedKv` is created per slot when `KvTierConfig::stream == Force` (and the model is dense GQA, non-q4, non-paged).
For a model with `L` layers, `ctx` positions and `row_bytes = dtype.row_bytes(kv_dim, kv_heads)`:

```
host_k[l] = ctx * row_bytes bytes       host_v[l] = ctx * row_bytes bytes
win_k[0], win_k[1], win_v[0], win_v[1] = ctx * row_bytes GPU buffers (layer l uses window l & 1)
ram_layers = host_bytes == 0 ? L : min(L, host_bytes / (2 * ctx * row_bytes))
layers l < ram_layers are Vec<u8>; the rest are MmapMut files created in dir and unlinked immediately
```

A pass over `[pos, pos+n)` stages layer 0's rows `[0, pos)` into window 0; for layer `l` it runs the ordinary flat
kernels (`rope` writes into window `l&1` at `pos*row_bytes`, attention reads window `l&1`, stores write into it), then
commits the command buffer; while the GPU works on layer `l`, the CPU stages `l+1` into the other window and (when the
async `waitPending` path is available) waits until the previous layer's buffer is done and copies new rows `[pos, pos+n)`
from window `l` back to host memory. Without `waitPending` it commits-and-waits after every layer, writes back, stages the
next and starts a new command buffer (`begin`). `end_pass()` increments the pass counter; `staged_bytes` / `staged_nanos`
/ `written_bytes` are reported in `memory_report`. The Java `TierChecks` invariant is exact: logits and saved bytes are
**bit-identical** to the flat cache, including prefill chunks, decode, a rewind (rewriting position 30 with 4 tokens), a
verification chunk (`forward_all` of 6) and saves/loads/copies.

`MetalKvStorage` is a `KvStorage` for a `KvPool`:

* buffers: per layer `keys[l]`, `vals[l]` of `max_blocks * B * row_bytes` (uninitialised `new_buffer_zeroed(..., false)`
  to avoid committing pages for unused blocks), plus optional `sums[l]` of `kv_heads * 2 * head_dim * 2` bytes per block
  (sparse attention); q4 is rejected ("the paged Metal cache has no q4 blocks").
* rows are addressed as `(block * B + t) * row_bytes`; the flat attention kernels read the pool through `kv_row` with the
  slot's `page_tbl` (the `-D`-free runtime path of Java's `PagedKv`).
* `copy` copies whole blocks and refreshes summaries on the host if only `rows < B` are valid; `save` / `load` use the
  canonical per-layer K/V row order and update summaries; `update_summary` computes exactly the numbers `kv_summary` writes
  (`summary::down` / `summary::up` outward-rounded halves, computed in the same order).
* `register(weights, pool)` adds a `PoolResident` to the global `DeviceLedger` whose `own_bytes` is
  `pool.hot_cap() * resident_bytes()`, so the planner sees the pool's hot share. The pool buffers live in their own Metal
  context; `metal_allocated_bytes` exposes the allocation for reports.
* `new_kv_pool` chooses `blocks` from `pool_tokens` or `slots * ceil(ctx / B) + 2`, sets the hot cap from
  `tier.hot_bytes` (when > 0), and attaches tiered storage through `jllm-kv`'s `tier::attach`.

### 23.3.8 Worked example (tiny Qwen3, `ctx = 64`, `kv_dtype = f32`)

`rust/fixtures/golden/tiny/tiny-qwen3-q8_0.gguf` has 2 layers, `dim = 64`, 4 q heads / 2 kv heads of `head_dim = 32`,
`n_ff = 128`, `vocab = 256`, 5-token prompt `[245, 130, 194, 145, 47]`. For a prefill of 5 tokens:

| quantity | value |
|---|---|
| KV row bytes per layer | `32 * 2 * 4 = 256` bytes (f32) |
| KV bytes per position (both layers) | `2 * 2 * 256 = 1024` bytes |
| `q` buffer row | `4 * 32 = 128` floats |
| `row_k` / `row_v` row | `2 * 32 = 64` floats |
| attention scores slice | `ATT_TILE * heads * ctx = 32 * 4 * 64` floats (the first 5 rows used) |
| mixed / batched rows | `max_batch = 40` in the golden test, `64` in the Tier tests |
| q4 ring capacities | `q4_recent = 128` (default) clipped to `ctx = 64`; ring slot count `min(ctx, recent + max_batch)` |

The first decode step at `pos = 5` with token `2` gives the golden top logit id `2` at `12.628542` (in the q8 file;
Metal differs from the numpy f32 golden by at most one Q8 quantisation step, as on the CPU). With the flat `f32` cache the
logits match the CPU `CpuModel` within `1e-3·scale + 2e-4` (the test checks this), and every greedy id is exact for
the eight formats tested (`q8_0`, `q4_0`, `f16`, `bf16`, `q4_1`, `q5_0`, `q5_1`; `f32` is requantized to `Q8_0` at load,
so its golden is intentionally not compared).

## 23.4 Java mapping and Rust differences

| Java | Rust | Why it differs |
|---|---|---|
| `new MetalBackend(weights, ctx, maxBatch, lib, dtype, split[, pool, tier])` | `MetalBackend::new(Arc<ModelWeights>, MetalOptions)` | one `Model` per weights object, shared by all slots ([§30.4](../../docs/30-rust-rewrite.md#304-the-backend-interface-and-who-owns-what)); `MetalOptions` carries the `OpenOptions`, kernel tuner config, cache path, tier config and pool |
| `MetalBackend` owns slots / caches itself | `MetalBackend` (`Model`) + `MetalSlot` (`SlotState`) | the borrow checker makes fresh slots, clone/copy and batched passes explicit; the device is a `Mutex<MetalKernels>` |
| `newSlot()` returns a `Backend` clone | `Model::new_slot() -> Box<dyn SlotState>`; the backend type itself implements `Model` | trait has no `&mut self`; every pass locks the model's device briefly |
| `MetalBackend.saveState` throws on a failed format | `save_state` / `load_state` return `Result`; `state_reader()` is the save-while-serving path | the Rust trait separates reading (`&dyn SlotState`) from writing the bytes; `FlatReader` / `MemReader` own the device handles/copies |
| `new MetalBackend(...)` per slot compiles a context | one `Metal` context and pipeline cache per model | avoids recompiling the shader per slot; `Metal::wrap` caches weight buffers |
| `DecodeProgram` key per backend | step key includes `slot.id` | one model owns many slots; bindings are per slot |
| `GreedyPipe` inner class | `MetalPipe<'a>` borrows the slot and backend; returns `Box<dyn GreedyPipe + 'a>` | lifetimes make the one-pipe-per-slot rule explicit |
| `MetalBackend.forwardBatch(Backend[] members)` | `Model::forward_batch(&mut [BatchRow<'_>])` | slots are `&mut` fields of `BatchRow`, the model is `&self` |
| `MetalBackend.forwardMixed(Segment[])` | `Model::forward_mixed(&mut [Segment<'_>])` | same split; a mixed pass only accepts paged slots of this model |
| `StreamedKv` uses `FileChannel.map` + `Arena` | `StreamedKv` uses `memmap2::MmapMut` over an unlinked `create_new` file, `Vec<u8>` for the RAM layers | `unsafe` stays in `map_file` with a SAFETY note (the file is private and unlinked); no Arena is needed |
| `MetalKvStorage.metal` context | `Mutex<Metal>` inside `MetalKvStorage`; `KvStorage: Send + Sync` requires it | Java `synchronized` around the pool; Rust uses interior mutability |
| `KvStorage` downcasts in Java (`instanceof MetalKvStorage`) | `KvStorage::as_any()` added to the K0 trait | trait objects can be reached from `jllm-kv` without naming the Metal crate |
| `saveStateWhileServing` | `SlotState::state_reader()` returning `Arc<dyn StateReader>` | the K0 trait's save-while-serving contract; `MemReader` for streamed caches |
| `-Djllm.metal.*` system properties | `KernelConfig` / `TunerConfig` / `MetalOptions` fields (`JLLM_METAL_*` env where the device layer needs it) | explicit values instead of global static properties; the settings layer fills them at L1 |
| `Attention` special cases (sinks/chunk/temp) | `AttnExtra` buffer + `special` flag; q4 falls back to q8 with the Java note | matches Java's fallback and avoids a q4 special kernel that does not exist |
| `MetalKernels` is a class that compiles per slot | `MetalKernels` owns `Metal`; `Metal::source_hash` keys the tuner cache | `MetalTuner` decisions are cached per device+shader source, exactly as before |
| Java `GgufMetalCheck` uses `MemorySegment` at offset 96 | Rust test places a slice at byte 96 inside a page-aligned `AlignedBuf` with spare pages | `Metal::wrap_range` page rounding needs the whole touched pages mapped |
| X5 `prefillMatmuls` uses Java `Random(7)` and `key` strings | `Tuner::prefill_matmuls` uses `JavaRandom::new(7)`, probes with `n = 37` on the emulator and `n = 128` on a GPU, and the same per-shape cache keys | same decisions, quantities and logs; the emulator path reports agreement and keeps the exact f32 form because there are no GPU timings |
| `java::Formatter` rounding issue in X5 unit test | expected value fixed to Java's `1.2e-07` (the formatter itself already matched Java) | the test had a wrong hand-written constant, not a code bug |
| `MetalBackend.java` 3,436 lines including MLA/MoE/hybrid | `backend.rs` GQA + MLA decoders, per-layer head shapes, MoE with `MoeSplit` CPU experts, live expert re-placement and the memory planner, sparse decode attention, deepstack `forward_embeds`, flat / paged / streamed caches, wired by `ModelLoader.new_backend` for `backend=metal` / `auto` on macOS; the family backends are separate modules | the Rust model / slot split keeps shared buffers and weights in `MetalBackend`; Java-only q4 special-attention kernels and MLA mixed passes remain as in Java (see §23.6) |

**Safety.** `backend.rs`, `streamed_kv.rs`, `kv_storage.rs` and `tuner.rs` contain no `unsafe` blocks. The only `unsafe`
is in `device.rs` (`JMCmd: Send` with a SAFETY note: the command struct is only used with the context's mutex),
`metal.rs` (the `wrap` / `wrap_range` / `dispatch` / `run` calls) and the device modules, as required by
[docs/30 §30.9.7](../../docs/30-rust-rewrite.md#3097-rules-for-every-package). `streamed_kv.rs`'s `map_file` has its own
SAFETY note: the file is created by us, immediately unlinked, and never truncated or mapped elsewhere.

## 23.5 How it is checked

All checks run through the CPU emulator; every test prints `SKIP: libjllm_metal_emu not found ...` and returns when the
library is absent (build with `scripts/build-metal-emu.sh`, copy `libjllm_metal_emu.*` to `rust/fixtures/cache/metal-emu/`).

* **X5**: `cargo test -p jllm-metal` runs `memory_planner` (8 tests), `expert_placement_check` (200 random trials),
  `java_x5` (bit-exact Java 21 decisions against `fixtures/metal/java_x5.txt`: 70 plans, 200 placements, 300 cap steps,
  4,000 hysteresis steps, 15 hashes, 4 counts-file scenarios, 60 ledger operations, 300 governor operations), and the
  tuner tests. `prefill_matmuls` is exercised by `metal_backend` (the emulator's `Metal prefill matmuls` log line shows
  each shape's agreement and `f32 kept`); `tuner`'s formatting test now expects `1.2e-07` (Java's `e1` output).
* **X2 extension**: `tests/gguf_metal_check.rs` (port of `GgufMetalCheck`): all 11 GGUF block formats from
  `src/test/resources/gguf/*.{blocks,ref}` plus synthetic F16/BF16, at a 32-byte-aligned offset 96 inside a page-aligned
  buffer, against double references for `matmul` at `n = 1, 3, 9, 40`, `matmul` + RMSNorm at `n = 1`, `matmul3`,
  `swiglu` (split gate|up, with and without RMSNorm), `moe_up` (split experts), `moe_down`, and a mixed-type `matmul3`
  (Q4_K / Q8_0 / Q5_K) with biases; tolerance `5e-5` of `Σ|w·x| + 1e-6`.
* **X3**: `tests/metal_backend.rs`:
  * `tiny_qwen3_dense_greedy_matches_golden` — 7 tiny GGUF formats, 3 prompts each: first-position top-10 logits within
    0.08 and 8 greedy ids exact;
  * `forward_all_matches_single_steps_and_cpu_matches_metal` — `forward_all` rows equal single forwards and CPU/Metal
    logits agree within `1e-3·scale + 2e-4` with the same argmax;
  * `flat_state_save_load_copy_prefix_and_reader` — F32/F16/Q8/Q8-rotated: save/load/copy exact continuation, saved bytes
    stable, partial load consumes the stream, `state_reader` bytes equal `save_state`;
  * `cross_cpu_metal_state` — CPU state format equals Metal's, CPU bytes load into Metal and save back identically,
    both directions of continuation agree within tolerance;
  * `paged_save_snapshot_copy_and_zero_cost_prefix` — F32/F16/Q8 paged: save/load/copy/snapshot bytes equal and continue
    exactly, partial load equals prefill of the prefix;
  * `streamed_kv_matches_flat_cache` — host rows and memory-mapped layers: all 16 Java `TierChecks` ops (prefill chunks,
    decode, rewinds, `forward_all` chunk) are bit-identical to the flat cache, saved bytes and state-reader bytes equal,
    a loaded streamed cache and a flat slot copied from the streamed one continue identically;
  * `greedy_pipe_matches_plain_decode` — 7 pipelined tokens equal plain decode;
  * `batched_and_mixed_passes_match_alone` — mixed prefill of 3 segments and batched decode of 3 rows against the alone
    script (tolerance `1e-4·scale + 1e-5`, same argmax);
  * `embeddings_and_rope_positions` — `forward_embeds` equals token prefill; `set_rope_positions(None)` resets custom
    rope state.
* **X6**: `tests/tier_checks.rs` (port of `TierChecks.poolTiers` for Metal): F32/F16/Q8/Q8-rotated with a hot cap of 5
  blocks and a 2-block host tier in front of block files: committed blocks ≤ 5, evictions and demotions > 0, adoption of
  32 positions reloads from the tiers, and the paged logits equal the flat cache bit for bit.
* **X2/X3/X4/X6/X8 completion** (`tests/metal_extensions.rs`, plus the hardware cases in `tests/hardware_parity.rs` and
  `crates/jllm-media/tests/media_parity.rs`):
  * `gemma4_per_layer_head_shapes_metal_matches_cpu` — tiny Gemma 4 local 64-wide / full 32-wide head shapes, f32 / f16
    / q8 caches: CPU = Metal logits and argmax, decode continuation, no single saved-state format, q4 falls back to q8;
  * `gemma4_d512_attention_family_metal_matches_cpu` — the same tiny config widened to 512-wide full layers: the generic
    and d512 kernels agree with CPU;
  * `sparse_decode_metal_matches_cpu_and_state_roundtrip` — a paged `tiny-glm4` cache with `KvSparse` on: Metal and CPU
    select the same blocks per kv head, sparse logits agree (`~2e-6`), a saved/loaded cache recomputes summaries and
    continues exactly with the same selection, and flat / q4 models fall back to dense attention with no sparse selection;
  * `rebalance_experts_moves_whole_layers_to_hot_experts_and_back_to_gpu` and
    `memory_tick_grows_the_hot_cap_and_memory_report_lists_the_plan` — live `rebalanceExperts` / `replaceExperts` moves
    split experts from usage statistics, releases the old packed copies, restores replayability when all experts return
    to the GPU, and `memoryTick` grows the pool's hot cap (3 → 5 blocks) with the load / grow / plan history in
    `memory_report`;
  * `vision_test_qwen3vl_deepstack_metal_matches_cpu` (emulator) and
    `vision_test_qwen3vl_deepstack_metal_hardware_matches_cpu` (real GPU) — Qwen3-VL image embeddings with and without
    the Qwen3-VL deepstack features agree with the CPU backend (`~7e-7` plain, `~6e-7` with deepstack) and the bad-length
    error matches;
  * hardware counterparts `hardware_gemma4_per_layer_and_d512_match_cpu`, `hardware_sparse_decode_matches_cpu`,
    `hardware_rebalance_and_memory_plan_run` in `tests/hardware_parity.rs` run on the Apple M1 Pro.

Commands run in `rust/` with Rust 1.97 (`PATH="$HOME/.cargo/bin:$PATH"`):

| command | result |
|---|---|
| `cargo build --workspace --all-targets` | success (pre-existing unused-import warning in `jllm-server`'s `console_tools` test) |
| `cargo clippy -p jllm-metal --all-targets` | success (only the pre-existing `jllm_metal.m` unused `b`, `moe_split.rs` literal unwrap and `family_smoke.rs` loop / bool-assert warnings) |
| `cargo test -p jllm-metal -p jllm-model` | **92 passed** in `jllm-metal` (0 failed, 0 ignored): 15 lib, 8 `emu_kernels`, 2 `emu_vision`, 2 `expert_placement_check`, 6 `family_smoke`, 2 `gguf_metal_check`, 8 `hardware_parity`, 11 `java_x5`, 8 `memory_planner`, 9 `metal_backend`, 5 `metal_extensions`, 6 `params`, 1 `tier_checks`, 9 `tuner_emu`; `jllm-model`: **134 passed**, 1 ignored (live network) |

The emulator tests share the process-global `emu_lock()`, so they run one at a time; `metal_backend`, `metal_extensions`
and `tier_checks` take about 2.5–3 minutes each on the emulator. Tests that need the emulator library skip with the explicit message
`SKIP: libjllm_metal_emu not found ...` when it is absent. `gguf_metal_check` also skips individual format fixtures when
`src/test/resources/gguf/<TYPE>.blocks` is missing; in this worktree all of them are present and the test ran all 13
formats and the mixed matmul.

## 23.6 What is left

* **MLA mixed passes** (`MetalBackend.forwardMixed` with latent attention) are rejected as in Java; MLA batched decode
  works on flat caches and paged MLA is not offered (also as in Java).
* **q4 special-attention kernels** (attention sinks / chunked / temperature) do not exist in Java either: `MetalBackend`
  logs Java's note and falls back to q8 for gpt-oss and Llama 4; per-layer head shapes and Gemma 4 q4 also fall back to
  q8 with Java's note. This is intentional parity, not a missing port.
* **Real-weight smoke**: the local `unsloth_gemma-4-12b-it-GGUF` and Qwen3-VL model directories in the reference
  checkout were empty, and the Qwen3-0.6B cache used by the exactness gate is not in this worktree; the 12B Gemma 4 /
  real Qwen3-VL load-plus-token smoke and the md5 rerun therefore remain external-fixture checks. The tiny synthetic
  Gemma 4 (including d512) and Qwen3-VL deepstack checks run on both the emulator and real Metal.
* **Hardware MTP state paths**: tiny MTP greedy ids run on hardware (`hardware_parity`); the MTP state save / rollback /
  copy paths and the remaining family state tests stay emulator-tested.
* **CPU/Java cross-acceptance**: the CPU half of `TierChecks` / `MixedPassChecks` is covered by the C5/C6b CPU suites;
  Java-vs-Rust byte/state checks remain in the CPU and Metal test suites separately rather than as one Java harness.
