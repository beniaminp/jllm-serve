# 10. CPU KV caches and attention

Work package C4 of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md): `cpu/KvCache`, `cpu/KvQ4Sim` and `cpu/CpuKvStorage`, in
`crates/jllm-cpu/src/kv/`. The math is in [docs/07](../../docs/07-cpu-backend.md) (§7.5 tiled attention, §7.13 f16 / q8 / q4
with rotated keys and the recent window, §7.14 why prefill and decode agree); this chapter covers what is different in Rust.
The paged cache (`PagedKv`, `PagedKernels`, C5) is later; it plugs into the same kernels through the `KvRows` trait.
Rules for the files: [AGENTS.md](../AGENTS.md).

| | | where |
|---|---|---|
| [10.1](#101-in-plain-words) | the idea | |
| [10.2](#102-the-pieces) | modules and the Java class each one replaces | `src/kv/` |
| [10.3](#103-layouts) | what is stored, with numbers | `flat_*.rs` |
| [10.4](#104-the-kernels) | tiles, decode, why the bits agree | `attention.rs`, `kernels.rs` |
| [10.5](#105-saved-state) | the byte format, prefix loads | `cache.rs` |
| [10.6](#106-cpukvstorage-slabs) | slabs of the paged cache | `storage.rs`, `slab.rs` |
| [10.7](#107-what-is-different-from-java-and-why) | differences | |
| [10.8](#108-speed) | `bench_attention` | `examples/bench_attention.rs` |
| [10.9](#109-how-it-is-checked) | tests and oracles | `tests/kv_java.rs`, `tests/kv_cache.rs` |
| [10.10](#1010-not-done-and-uncertain) | what is left | |

---

## 10.1 In plain words

🧸 Every word the model has read leaves two notes per layer, a *key* ("what am I about") and a *value* ("what do I say").
When the next word is written, the model compares its question with every key, turns the comparisons into percentages, and
mixes the values by those percentages. The notes can be kept exactly (f32), squeezed to half size (f16), to one byte (q8) or
to four bits (q4), which costs a little accuracy and saves memory and reading time. This code stores the notes, mixes them
as fast as the CPU allows, and can write them to a file so a conversation can be resumed later, also one that Java saved.

## 10.2 The pieces

| Rust | Java | What it holds |
|---|---|---|
| `kv/cache.rs` | `KvCache` (create, store, attention, `copy_from`, `write`, `read`, `format`) | `KvCache`, the crate-private `Flat` trait |
| `kv/attention.rs` | `KvCache.attentionTiled`, `attentionTiledSimple`, `attentionDecode`, `softmaxInv`, `firstKey` | the kernels over `dyn KvRows`; `AttnOpts` (window, chunk, sinks, scale, softcap) |
| `kv/kernels.rs` | `score4/2/1`, `accumulate4/1`, `addRow`, `F16.lowHalf/highHalf`, `scratch` | const-generic row kernels, `half_fast`, `SharedOut` |
| `kv/flat_f32.rs` `flat_f16.rs` `flat_q8.rs` `flat_q4.rs` | `KvCache.F32 / F16 / Q8 / Q4` | the four layouts |
| `kv/q4sim.rs` | `KvQ4Sim` | `Q4SimConfig` (the `q4.*` system properties as fields / `JLLM_Q4_*` variables) |
| `kv/storage.rs`, `kv/slab.rs` | `CpuKvStorage` | `CpuKvStorage: jllm_kv::KvStorage`, `Slab`, `LinearView` |

## 10.3 Layouts

📐 Keys are stored **transposed in chunks of 32 keys**: chunk `c` of kv head `g` is `[head_dim][32]`, so a vector load holds one
head element of 8 consecutive keys and a score is `head_dim` FMAs with a broadcast query element, no horizontal sum. Values stay
rows (`[ctx][kv_dim]`). Worked example, Qwen3-0.6B (16/8 heads x 128, `kv_dim` 1024), one layer:

| type | key chunk (per kv head) | value row | row in a saved state | 16 positions saved (K + V) |
|---|---|---|---|---|
| f32 | `128 x 32` f32 = 16 KB | 1024 f32 | 4096 B | 131 072 B |
| f16 | `128 x 32` u16 = 8 KB | 1024 u16 | 2048 B | 65 536 B (the fixture `kv-f16.bin`) |
| q8 | i8 chunk + 32 f32 scales (one per key) | 1024 i8 + 8 f32 | 1024 + 4 x 8 = 1056 B | 33 792 B |
| q4 | 16 byte rows x 32 + 4 x 32 half scales | `kv_dim/2` bytes + 32 halves | 512 + 64 = 576 B | 18 432 B |

Rust difference: Java packs two halves per `int` so a vector of ints widens to two float vectors; here f16 is plain `u16`
(same shapes as f32) widened by `half_fast`, the same shift / mask / integer-rebias arithmetic as `lowHalf` (exact for every
finite half, tested for all 63 488; an infinity comes out as 65536 like Java). q4's recent ring (halves) is `u16` in natural
order too. The layout is private: the file format below is the natural element order.

**q8** `scale = max|x| / 127`, `q = rint(x / scale)` (`KvDtype::q8`), per (position, kv head). With `rotate` the key row is
Walsh-Hadamard rotated first and the queries are rotated inside `attention` with the score scale divided by the block.
**q4** rotates K, quantizes K and V in groups of 32 (`jllm_kv::q4`) and keeps the latest `R` positions as exact halves in a
ring of `R + chunk` slots; a query reads the keys `[P - R + 1, P]` from the ring when the slot still holds them (`exact_from`
checks the position tags; after a copy or rollback the older ones come from the q4 rows).

## 10.4 The kernels

📐 `attention_tiled`: one task per (kv head, tile of up to 64 tokens). Worked example, 64 tokens at position 0, 16/8 heads, 4
threads: `span = round_up(64, 32) = 64`, `min_tiles = ceil(2 * 4 / 8) = 1`, `tile = min(64, 64, 2^21 / (2 * 64)) = 64`, so 8
tasks; with a 12-thread pool `min_tiles = 3`, `tile = ceil(64 / 3) = 22`, 24 tasks. At 1M keys `2^21 / (2 * 2^20) = 1`: a
token per tile (the score budget). Per tile: keys in blocks of 128 are scored four rows at a time (`score_chunk::<4>`), each
row's softmax runs in place, V blocks are accumulated four rows at a time (`accumulate::<4>`, all rows' common key range;
the rest row by row). `attention_decode` (one token, fewer kv heads than threads) does scores by (head, key range),
softmax by head, outputs by (head, slice) with the same operations.

**Why the bits agree.** A score is `fma(k[i], q[i], acc)` for `i` ascending, then `* scale`; an output element is
`fma(v[s], p[s], out)` for `s` ascending. Lanes are different keys / elements, so how many rows or vectors share a loop
changes nothing. `mul_add` is the fused operation of `Math.fma`, with or without the FMA instruction. So prefill, decode,
every pool size and Java agree bit for bit; the softmax uses `vector.rs` (8 lanes; Java with `-XX:UseAVX=2`).
The task bodies are compiled twice (`#[target_feature(enable = "avx2,fma")]` copy chosen at run time, plus the baseline).
`KvRows` (geometry, `expand_keys/values`, `expand`, in-place arrays, `exact_from/row`) is the Java abstract surface, so a paged
cache supplies its own gather; `LinearView` is the gather for "block i = positions `[iB, (i+1)B)`".

## 10.5 Saved state

📐 `write(n)`: per layer, per position, the K row then the V row, little endian (table in 10.3; q8 `kv_dim` i8 then
`kv_heads` f32 scales; q4 nibbles then half scales); q4 with a window then adds per layer, for positions `[max(0, n - R), n)`,
an `i32` held flag and the K and V rows as halves (zeros when the ring lost them). `format()` (`"f16 layers=1 kvDim=1024 headDim=128"`,
`"q8 rot ..."`, `"q4 recent=5 ..."`) guards `copy_from` and the files. `read_prefix(n, stored, ..)` loads the first `n` of
`stored` positions and skips the rest of each layer by reading (`read_prefix_seekable`: a seek). Errors carry Java's texts
("the saved cache file is truncated", "n positions requested, m saved").

## 10.6 `CpuKvStorage` slabs

📐 Blocks of `B` positions of every layer live in slabs of up to 1024 blocks (about 16 MB), layout
`[block][layer][K | V | key summary]` (documented in `storage.rs`; q8 rotation and the sparse-attention key summaries as in
Java). `grow(blocks)` adds slabs; past a hot budget (`set_hot_budget`) a slab is a mapping of an unlinked temporary file,
otherwise (and when the mapping fails, with a warning) a 64-byte aligned zeroed allocation; both are freed on `Drop`.
`save`/`load` use the canonical rows of 10.5, so spill files and saved conversations are the same bytes. Offsets are `usize`
(a million positions of a 4-layer model are 4.3 GB: the ignored `long_context_a_million_positions` test).
I did not build on `jllm_kv::BlockStore`: it is a fixed-capacity single mapping, while the Java storage grows slab by slab
with a hot / cold split.

## 10.7 What is different from Java and why

* `attention(&mut self)`: Java's mutable `chunk` / `sinks` fields and `qRot` / `decodeScores` buffers become `AttnOpts` and
  buffers owned by the cache. `write` takes `&self`.
* No `checkHeap` (no JVM heap); Rust `Vec`s are lazily zeroed.
* Lane count fixed at 8 (`vector.rs`): the vectorized path is `head_dim % 8 == 0` (Java: the machine's lane count).
* `KvDtype::toString` is lower case in `format()`, as in the Rust `KvDtype` Display.
* `-Dq4.sim=true` and the `q4.*` properties become `JLLM_Q4_SIM=true` and `Q4SimConfig`.
* `LongContextTest` runs through `LinearView` over `CpuKvStorage` (the paged cache is C5).

## 10.8 Speed

`cargo run --release -p jllm-cpu --example bench_attention -- --threads 4`, one layer of the Qwen3-0.6B shape on the 4-core
Xeon of the sandbox (shared, so +-20 %); decode of one token and a 64-token prefill chunk at the end of the context:

| | ctx | decode 1 thread | decode 4 threads | 64-token chunk, 1 thread | 4 threads |
|---|---|---|---|---|---|
| f32 | 1 024 | 0.63 ms | 0.17 ms | 18.0 ms | 10.4 ms |
| f32 | 4 096 | 2.98 ms | 0.76 ms | 76 ms | 30 ms |
| f32 | 16 384 | 22.5 ms | 15.0 ms | 363 ms | 215 ms |
| f16 | 4 096 | 7.2 ms | 6.7 ms | 76 ms | 63 ms |
| f16 | 16 384 | 52 ms | 13.5 ms | 310 ms | 132 ms |
| q8 | 4 096 | 3.7 ms | 2.1 ms | 68 ms | 29 ms |
| q8 | 16 384 | 17.1 ms | 8.5 ms | 290 ms | 163 ms |

Java (docs/07 §7.5, same kind of machine, f16 cache, `ctx` 32 768): decode at position 10 000 **2.35 ms** (f32 1.6 ms) on 4
threads; 64 tokens at position 6 000 **21 ms**. The Rust f32 decode interpolates to about 1.9 ms at 10 000 (close to
Java's), but the f16 / q8 paths (widening in scalar-ish loops) and the 64-token chunk (about 50 ms at 6 000 on 4 threads
by interpolation) are 2 - 3 times slower than Java: honest status, the widening and the score kernel are the next things to
tune. Review finding: the widening loops ran at the baseline target (SSE2) because they are reached through `dyn KvRows`, outside
the AVX2 copies of the tile tasks, and LLVM left the f16 loop scalar; `widen_halves` now dispatches to an AVX2 intrinsics copy and q8's
`expand_keys` / `expand_values` to an AVX2-compiled copy (same bits, tested for every half; q8 decode 4 threads 1.4 -> 1.0 ms at 4 096,
f16 about -10 %; the table above predates this). The first bench run showed that the one-row accumulate needs four vectors
in flight (latency-bound with two): 1.2 ms -> 0.6 ms at 1 024 keys.

## 10.9 How it is checked

* `tests/kv_java.rs` against `fixtures/cpu/kv/kv-{f32,f16,q8,q8rot,q4,q4r5}.bin` (each < 700 KB): Java's `KvCache` compiled on
  Java 21 (`--add-modules jdk.incubator.vector --enable-preview`, run with **`-Xint -XX:UseAVX=2`**), random q / k / v at
  several positions, 16/8 x 128 and 16/8 x 64, plain / window + softcap / chunk + sinks, plus a 300-position cache: attention
  outputs bit for bit, `format()`, saved state bytes (full bytes when below 80 KB, else FNV-1a), a Java-saved state restored
  in Rust continues with Java's output. All 6 x 8 cases are bit-exact. Note: with the JIT on, Java's own f16 state hash was
  not repeatable between runs (the generator saw different `write` bytes of an identical f16 cache), so the fixtures use
  the interpreter, which repeats exactly. The harness stays in the scratchpad, not in the repo.
* `tests/kv_cache.rs`: `SmokeTest.kvCacheAttention` (6 cache kinds x window x softcap x chunk x sinks x 5 head sizes against a
  float64 reference < 2e-6, prefill == decode bit for bit); decode vs tiled for 1/2/5/12 threads and four head layouts;
  `KvStateTest`'s save / load / copy / partial load (stream and seek) at cache level; copies and the q4 window; the q4
  simulation against the shipped cache (1e-4); `LongContextTest` (16 K positions by default, a million with `--ignored`:
  passed, 4.29 GB, errors 3e-9 against float64).
* unit tests in `kernels.rs`, `slab.rs`, `storage.rs` (layout numbers, save / load round trips for all dtypes, summaries, cold slabs).

## 10.10 Not done and uncertain

* `KvStudy` needs full models and is not ported; `KvStateTest`'s engine / backend checks belong to C6 / E1.
* `PagedKv`, `PagedKernels` (C5): `LinearView` is only the simplest gather and slow (scalar run copies; 1M-key chunk 45 s).
* No AVX-512 / NEON-specific kernels; f16 / q8 / q4 speed (10.8).
* The non-fast-math soft cap uses `f64::tanh`, Java `Math.tanh`: they can differ in the last double bit (rarely a float bit).
* q4 widens K scales per chunk in a scalar loop.
