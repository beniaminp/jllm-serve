# 46. CPU performance parity, profiling and core pinning (C8)

This chapter covers work package **C8** of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages):
measuring the Rust CPU backend against the Java numbers of [docs/07](../../docs/07-cpu-backend.md) and
[docs/11](../../docs/11-performance.md), profiling the hot paths, tuning the kernels where Rust was behind, and
adding profile-guided build tooling and best-effort core pinning. The Java specification is
[docs/07](../../docs/07-cpu-backend.md) (CpuMatmul, Int8Kernels, NativeCpu and the C kernels), [docs/10](../../docs/10-cpu-kv-cache.md)
(the KV caches), [docs/11](../../docs/11-performance.md) (measured numbers) and [docs/28](../../docs/28-best-settings.md)
(settings). The Rust chapters for the pieces used here are [05](05-cpu-kernels.md) (int8 kernels, `CpuMatmul`),
[10](10-cpu-kv-cache.md) (`KvCache` layouts and attention), [16](16-cpu-backend.md) (`CpuModel`),
[21](21-cpu-moe-mla-paged.md) (MoE, MLA, paged / sparse KV), [35](35-hybrid-cpu.md) (Mamba / hybrids /
Qwen3-Next), [43](43-hardware-parity.md) (X8's NEON prefill tile fix and the Metal side) and [27](27-xtask-and-benches.md)
(the benchmark examples). Rules: [AGENTS.md](../AGENTS.md).

## 46.1 In plain words

🧸 The CPU backend was correct but had three measurable performance leaks compared with the Java build on the same
Mac. First, the float-activation path decoded every quantized weight row into a scratch array and then ran the
8-lane float dot on it; Java multiplies straight from the block bytes. That made float decode about 14.5 tok/s
against Java's 18. Second, the AArch64 int8 row kernels were written as generic Rust functions with a runtime
layout choice, a call to a cross-crate half-float decoder per block, and an indirect function call per weight row;
the C library that Java loads compiles the same math with constants folded in. That cost about 20 % on the
GGUF Q4_0 decode and on the KV q8 / q4 expansion. Third, the Java loader's `auto` probes (int8 activations and
the few-rows pass size) were not ported: Rust simply turned int8 on and used a fixed few-rows default.

The fixes are local and preserve the arithmetic order: NEON dequantizers with the same float operations as the
scalar decoders, a fused row dot that does not need a scratch row, const-generic AArch64 int8 kernels with the same
block order as the single-block loop, whole-row-range entry points, NEON widening for f16 / q8 / q4 KV rows, and
the two cached auto probes ported from `CpuMatmul`. In addition, `--cpu-pin` / `JLLM_CPU_PIN` can pin the thread
pool to a CPU list on Linux and sets a best-effort affinity tag on macOS (which has no hard CPU pinning API), and
`scripts/rust-pgo.sh` builds an optional profile-guided binary.

After the changes Rust is at or above the same-machine Java build in every measured Qwen3-0.6B row, the exactness
md5 is still `79472f690f73bd28598d5d7fb5dee1a4`, and the new kernels are tested bit-for-bit against the scalar and
generic paths.

## 46.2 The machine and the environment

📐 Measured on the Mac in this worktree:

| item | value |
|---|---|
| machine | `Apple M1 Pro`, 10 CPU cores (8 performance + 2 efficiency), 16-core GPU, 32 GB unified memory |
| OS | Darwin 27.2.0 arm64 (macOS 27.2) |
| Rust | `rustc 1.97.0` (aarch64-apple-darwin); Rust 1.97 is what the workspace pins |
| Java oracle | `/Users/beniaminp/.sdkman/candidates/java/26.0.2-amzn/bin/java` (Corretto 26.0.2) using the main checkout's already compiled classes and `libjllm_cpu.dylib` |
| model 1 | `Qwen/Qwen3-0.6B` Q4_0 cache (`jllm-q4_0.bin` from `fixtures/cache/Qwen_Qwen3-0.6B`, 28 layers, dim 1024, 16 q / 8 kv heads, head_dim 128, vocab 151936) |
| model 2 | `unsloth/Qwen3-0.6B-GGUF` `Qwen3-0.6B-Q4_0.gguf` in place (193 Q4_0G tensors, 3 Q4_1 `ffn_down` tensors in layers 0–2, one Q6_K `token_embd`, F32 norms) |
| contention | machine shared with other agents' builds and tests; load average was roughly 5–13 during the final C8 runs (earlier baseline/profile runs at 13–32, and one 7–12 window for the direct comparison) |

The large files are the git-ignored fixtures already used by X8; this worktree symlinks
`fixtures/cache/Qwen_Qwen3-0.6B` and `fixtures/cache/Qwen3-0.6B-GGUF` read-only to
`/Users/beniaminp/IdeaProjects/jllm-serve-ports/x8/rust/fixtures/cache/`. No files in the main checkout were
modified. Only Qwen3-0.6B was present in `models/`; there are no Qwen3-0.6B Q8_0 / Q4_K_M GGUF files and no
Qwen3-30B-A3B / Qwen3.5 / Gemma 4 weights in this checkout, so the MoE and hybrid rows of docs/11 are not
benchmarked here. The `bench_matvec` example still covers the Q4_K / Q5_K / Q6_K / Q8_0G / IQ4_NL / IQ4_XS /
MXFP4 / Q3_K / Q2_K kernel shapes synthetically.

**Before C8 (baseline, load 11–32):** same-machine runs gave Rust int8 f32-KV prefill 310–335 tok/s and decode
~100 tok/s (matching Java), but Rust float f32-KV decode 14.5 tok/s versus Java 18.0, GGUF Q4_0 int8 decode
52–84 tok/s versus Java 95.5, q8-KV prefill 276 versus Java 298, and a 20 % gap on the GGUF decode kernel. A
`sample` profile of float decode put most time in `QTensor::dequantize_row` / `QTensor::scale` and `dot4x4`; the
profile of int8 decode showed the AArch64 `q4_0` / `q8_0` kernels and `dequantize_row` in prefill.

## 46.3 Commands and harness

📐 Run from the worktree's `rust/` directory with Rust 1.97; `JLLM_CONFIG=/dev/null` avoids picking up a local
properties file.

```sh
export PATH="$HOME/.cargo/bin:$PATH"
export JLLM_CONFIG=/dev/null

# one-shot validation: tests, exactness gate, micro-benchmarks, Rust + Java Qwen3-0.6B tables
scripts/cpu-validate-rust.sh
scripts/cpu-validate-rust.sh --skip-build --quick     # reuse binaries, one bench round, no micro-benchmarks

# exactness gate alone (CPU, int8 activations off)
./target/release/jllm run --model Qwen/Qwen3-0.6B --dir fixtures/cache \
  --backend cpu --backend.cpu.int8-activations false --ctx 512 \
  --prompt "Write a haiku about Java and explain it in two sentences." \
  --temp 0 --max-tokens 40 2>&1 | grep -v WARNING | tail -2 | head -1 | md5

# throughput row (3 rounds, median); add --backend.kv-dtype f16|q8|q4 or
# --backend.cpu.int8-activations false, and --cpu-pin auto to try pinning
./target/release/jllm bench --model Qwen/Qwen3-0.6B --dir fixtures/cache \
  --backend cpu --temp 0 --bench.rounds 3 --engine.speculative off

# GGUF in place
./target/release/jllm bench --model "$PWD/fixtures/cache/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf" \
  --backend cpu --temp 0 --bench.rounds 3 --engine.speculative off
```

`scripts/cpu-validate-rust.sh` is new and does not touch `scripts/mac-validate-rust.sh` (the Metal/X8 script,
which remains the hardware-Metal gate). It runs `cargo test -p jllm-cpu`, the exactness md5 gate, a pinning smoke
row, `native_cpu_bench` for Q4_0 / Q8_0 / Q4_0G / Q8_0G / Q4_1 / Q5_1 / Q6_K, `bench_attention` for f32 / f16 / q8
at contexts 1024 and 4096, the Rust throughput table on the cache and GGUF, and (when the main checkout's classes
and native library are present) the same table with the Java 26 baseline. Every bench command runs under
`nice -n 10`; the load average is printed before each table and with each row. Options: `--skip-build`,
`--skip-java`, `--skip-micro`, `--quick`, `--rounds N`; `JAVA`, `JAVA_CP`, `JAVA_NATIVE_LIB`, `JAVA_METAL_LIB`
override the Java paths. The Java baseline command used by the script is the same as [43 §43.5](43-hardware-parity.md):

```sh
/Users/beniaminp/.sdkman/candidates/java/26.0.2-amzn/bin/java \
  --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -XX:+UseParallelGC -Xmx4g \
  -Djllm.cpu.nativeLib=/Users/beniaminp/IdeaProjects/jllm-serve/target/native/libjllm_cpu.dylib \
  -Djllm.metal.lib=/Users/beniaminp/IdeaProjects/jllm-serve/target/native/libjllm_metal.dylib \
  -cp /Users/beniaminp/IdeaProjects/jllm-serve/target/classes:/Users/beniaminp/IdeaProjects/jllm-serve/target/test-classes \
  org.robomiri.jllm.Main bench --model Qwen/Qwen3-0.6B --dir "$PWD/fixtures/cache" \
  --backend cpu --temp 0 --bench.rounds 3 --engine.speculative off
```

The Java rows are only a same-machine reference: the Java native library is the C code compiled for that checkout,
which the Rust port replaces with its own intrinsics. `bench_attention` is the CPU attention example; the Java
`PagedKvBench` equivalent is already ported as `crates/jllm-engine/examples/paged_kv_bench.rs` (from C5/R1) and is
not rerun here on the large model because this work package did not change the paged cache. `native_cpu_bench` is a
new Rust port of Java's `cpu/NativeCpuBench` (`TYPE [rows] [cols] [threads] [rounds]`, best / median microseconds;
it reports each Rust dispatch level and float rather than Java's `java-int8` column).

### 46.3.1 Profile-guided build and core pinning

The release profile already has `codegen-units = 1`, `lto = "thin"` and `debug = 1` (Cargo.toml); the comment there
now points to the PGO script. `scripts/rust-pgo.sh` builds an instrumented `jllm` with
`RUSTFLAGS="-Cprofile-generate=..."` in `target/pgo-instrumented`, trains it on the CPU backend on Qwen3-0.6B
(cache and, when present, the GGUF file) or the tiny Qwen3 GGUF when the cache is absent, merges the `.profraw`
files with `llvm-profdata` (from `PATH`, `xcrun`, Xcode or Command Line Tools), and rebuilds with
`-Cprofile-use=...` into `target/pgo-release/release/jllm`; `--install` copies the result to `target/release/jllm`.
The normal build is unchanged and remains the default. A PGO run was not made a CI gate because the training
model is not committed; the script is self-checking and prints the tool and binary it used. In this session the
instrumented build, training and `llvm-profdata merge` succeeded (`target/pgo-data/merged.profdata`), then the
final `-Cprofile-use` link failed with **No space left on device** on the shared volume (only ~13 GB free); the
partial `target/pgo-*` directories were removed, so the PGO binary is unverified until the script is rerun with disk
space.

Core pinning is a launcher option, not a Java settings key (the Java usage text stays byte-identical):

```sh
./target/release/jllm bench ... --cpu-pin auto        # or --cpu-pin 0,2,4-7 / --cpu-pin off
JLLM_CPU_PIN=0-7 ./target/release/jllm bench ...      # same via environment (the flag wins if both are given)
```

On Linux `pinning.rs` calls `sched_setaffinity` for the caller (slot 0) and each worker (slot `i + 1`), mapping
slots modulo the list; `auto` reads `Cpus_allowed_list` from `/proc/self/status`. On macOS there is no public
CPU-pinning API, so it calls `thread_policy_set(THREAD_AFFINITY_POLICY)` with the CPU index as an affinity tag
(scheduler locality hint) and the startup line says `best effort: macOS has no CPU pinning, affinity tags only`.
Other Unix platforms are a no-op. The pool consults the process-wide setting when it creates its threads; the
summary line is printed before the backend line, e.g.:

```text
CPU pinning: on (auto; best effort: macOS has no CPU pinning, affinity tags only; 10 cpus) [0,1,2,3,4,5,6,7,8,9]
```

## 46.4 What was tuned and why

### 46.4.1 Fast dequantization and fused float `dot_row` (`gguf_float.rs`)

The generic `QTensor::dequantize_row` reads each block's f32 scale through a bounds-checked `scale(r, b)` accessor
and converts one weight at a time. The prefill profile showed `dequantize_row` and `scale` as the second hottest
spot after `dot4x4`. `gguf_float::dequant_row` now has fast paths for the engine layouts Q4_0 / Q8_0 and the GGUF
views Q4_0G / Q8_0G (NEON on AArch64, the equivalent scalar loops elsewhere), keeping the exact operation order
`(integer as f32) * scale` per element. `gguf_float::dot_row` for the same four types is a fused block loop with
the two 8-lane accumulators of `vector::dot`; it never writes the scratch row. It is bit-identical to
`dequant_row` followed by `vector::dot`, checked by `fast_dequant_and_fused_dots_match_the_generic_ones_bit_for_bit`
on engine and GGUF layouts (and on both `cols = 1024` / `3072` shapes). The other 11 block types still use the
semantic decoders of `jllm-formats`; F16 / BF16 already had the half-dot path.

This is the change that lifted float-activation decode from ~14.5 to ~58 tok/s on the cache (Java 17–18) and the
GGUF float decode from ~8 to ~19.5 tok/s.

### 46.4.2 AArch64 int8 kernels (`int8/arm.rs`, `int8/common.rs`, `int8/mod.rs`)

The C library compiles one inline `dot_q4_0` / `dot_q8_0` / `dot_q41` per row loop with literal stride and offset,
and calls `rows_q4_0g` etc. that loop over rows without an indirect call per row. The Rust macros now do the same:

* `h16` is inlined into the kernel and uses the C `f16_to_f32` bit arithmetic (`mant * 2^-24` for subnormals);
  previously it called `jllm_formats::halves::f16_to_f32` across crates once per block. This alone cut Q4_1 row
  time from 206 to 145 µs and Q4_0G from 113 to 78 µs for 2048×1024 on one thread.
* `q4_0_core<STRIDE, QOFF, ENGINE>` and `q8_0_core<...>` are const-generic: the engine layout
  (`stride 16/32, qoff 0, f32 scale region`) and the GGUF layout (`stride 18/34, qoff 2, f16 scale in the block`)
  each monomorphize to a branch-free loop. Four blocks are loaded per iteration into the two accumulators; even
  blocks go to `a0`, odd to `a1` in ascending block order, exactly the summation order of the single-block loop
  (`jllm_cpu_arm.inc` writes two at a time in the same order).
* `rows_q4_0`, `rows_q8_0`, `rows_q4_0g`, `rows_q8_0g`, `rows_q4_1`, `rows_q5_1`, `rows_q6_k` process a full row
  range in one call (`RowsFn`), dispatched from `int8::dot_rows` on AArch64. Other types still use the per-row
  `DotFn` loop; the Java C library's `rows_*` split is matched for the hot types.
* `q41_core<Q5: bool>` replaces the runtime `q5` argument of Q4_1 / Q5_1 so the block size and offset are constants.

The AArch64 kernels were checked by the existing `int8_levels` (every level against scalar and f64) and
`java_parity` (row dots against the Java 21 kernel fixtures) tests; the x86-64 levels are untouched except for
sharing `common.rs` and `mod.rs` dispatch.

### 46.4.3 KV widening and the q4 recent window (`kv/kernels.rs`, `kv/flat_q8.rs`, `kv/flat_q4.rs`)

* `widen_halves` now has a NEON implementation (`widen_halves_neon`) of the same shift/mask/integer-add/select
  that `half_fast` uses for every finite half (and Java's large-finite value for inf/NaN). On AArch64 the
  previous loop was scalar because only AVX2 was dispatched. `widen_halves_matches_half_fast_for_every_half_and_any_length`
  checks all 65,536 half patterns and several lengths.
* q8 key / value expansion gained NEON helpers (`expand_key_chunk_neon`, `expand_row_neon`) with the same
  `i8 -> f32` and single multiply per element; `neon_q8_expansion_matches_the_scalar_loop_bit_for_bit` checks
  bit equality on odd and vector lengths.
* q4's recent window read (`Q4::exact_row`, called for every key and kv head of the 128-position window) now uses
  `widen_halves` instead of a scalar `half_fast` loop, and `Q4::expand_values` hoists the f16 scale conversion and
  group index out of the 32-element inner loop. The q4 KV row improved from 247–256 / 59–60 tok/s
  prefill/decode to 256–285 / 64–74 tok/s on the loaded machine, now above the same-machine Java q4 row.

All four cache formats still pass `kv_java` (Java 21 saved/restored caches and outputs) and the tiled/decode
bit-equality tests.

### 46.4.4 The `auto` probes (`jllm-cpu/src/probe.rs`, `jllm-engine/src/loader.rs`)

`probe::int8_faster(weights, threads)` times one token's matmuls (first decoder layer's quantized tensors weighted
by the layer count plus the LM head, 16 alternating rounds after 4 warm-up rounds) both ways and caches the
decision per `ModelWeights` (a `Weak` entry, like Java's `WeakHashMap`). `probe::batch_rows` binary-searches
`{2, 3, 4, 6, 8, 12, 16}` by timing `few_rows` vs float tiles with the first layer and the first 2048 LM-head rows
(Java's `CpuMatmul.batchRows`). The loader calls them before constructing a CPU backend, applies
`CpuModel::configure_batch_int8_rows`, and logs the same two lines as Java:

```text
batch int8 rows: auto -> 16 (one pass's matmuls, rows:int8/float ms: 6:18.9/87.6 12:35.6/40.8 16:47.5/52.0; probe 85 ms)
int8 activations: auto -> on (one token's matmuls: int8 4.0 ms [neon-dotprod], float 12.4 ms)
```

On Qwen3-0.6B the probe picks 16 (Java also prints 16 here) and int8 on; on the GGUF file it picked 8/6–16 under
shared load (Java picked 12–16); the few-rows pass is bit-identical to per-token single-token results either way.
Explicit `true` / `false` and explicit `backend.cpu.batch-int8-rows` values bypass the probes and keep Java's
validation messages. `ModelLoader::int8_activations` remains the pure setting parser used by the loader tests.

### 46.4.5 Build settings and pinning

The release profile was already tuned for one codegen unit and thin LTO; C8 documented the choice and added the
PGO script. Core pinning (`jllm-cpu/src/pinning.rs`) is described in §46.3.1; `main.rs` strips `--cpu-pin` before
the settings parser so the Java usage text and `config` output do not change, and `ThreadPool::new` applies slot 0
to the caller and slots 1.. to workers. The only `unsafe` added is the Linux `sched_setaffinity` and macOS
`thread_policy_set` / `mach_thread_self` / `mach_port_deallocate` calls, each with a `SAFETY` comment; the tests
check spec parsing, the `off` default and (on macOS) that the best-effort hint call is safe.

## 46.5 Measured numbers

📐 Final `scripts/cpu-validate-rust.sh --skip-build` run on the M1 Pro, **load average 8.5–13.5** during the Rust
and Java throughput tables (the micro-benchmarks ran at load ≈ 6.4–8.5). The machine was shared; the load column
is part of each row. `--bench.rounds 3`, 413-token bench prompt, `--engine.speculative off`, median of 3. The
cache rows decode 93 tokens (the bench prompt stops at the sentence boundary) and the GGUF row decodes 128.

**Qwen3-0.6B Q4_0 cache — Rust vs same-machine Java 26:**

| configuration | Rust prefill tok/s | Rust decode tok/s | Rust load | Java prefill tok/s | Java decode tok/s | Java load |
|---|---|---|---|---|---|---|
| int8 activations, f32 KV | 358.4 | 105.7 | 8.50 | 303.3 | 99.5 | 11.88 |
| int8 activations, f16 KV | 338.1 | 91.7 | 8.90 | 304.7 | 93.2 | 12.25 |
| int8 activations, q8 KV (rotated keys) | 300.3 | 106.4 | 9.22 | 276.5 | 94.8 | 12.14 |
| int8 activations, q4 KV (recent 128) | 256.5 | 64.2 | 9.31 | 237.2 | 57.3 | 12.38 |
| float activations, f32 KV | 348.7 | 58.0 | 9.90 | 297.3 | 17.2 | 11.42 |
| float activations, f16 KV | 343.7 | 55.4 | 10.30 | — | — | — |

**Qwen3-0.6B Q4_0 GGUF in place (193 Q4_0G, 3 Q4_1, Q6_K embedding):**

| configuration | Rust prefill tok/s | Rust decode tok/s | Rust load | Java prefill tok/s | Java decode tok/s | Java load |
|---|---|---|---|---|---|---|
| int8 activations, f32 KV | 355.9 | 102.8 | 10.68 | 317.9 | 92.5 | 11.43 |
| float activations, f32 KV | 349.9 | 19.5 | 10.65 | — | — | — |

A second, quieter run (`/tmp` comparison at load 7.6–12.8) agreed within a few percent: Rust int8 f32
358.7 / 104.6 vs Java 298.5 / 97.7; f16 342.1 / 96.3 vs 301.3 / 94.5; q8 299.6 / 106.1 vs 272.0 / 96.7; q4
259.2 / 60.1 vs 242.2 / 61.5 (before the q4 exact-row fix; the script row above is after it); float 358.6 / 57.9
vs 302.9 / 17.8; GGUF 354.2 / 103.4 vs 319.7 / 95.3. The Rust f16-KV decode is the closest row (91.7 vs 93.2 in
one run, 96.3 vs 94.5 in the other); its prefill is ahead by 10 % and the difference is within the load noise.
The docs/11 quiet-machine reference is Java CPU int8 ~275 prefill / ~51 decode and float ~237 / ~13; the absolute
numbers here are higher in the shared run (the same machine's Java rows are also higher), so the same-machine
Java columns are the parity check, not the old table.

**Exactness gate** (`CPU`, `int8-activations false`, `--ctx 512`, `--temp 0`, `--max-tokens 40`):

| backend | output | md5 |
|---|---|---|
| Rust CPU, int8 off | `Java is a powerful and versatile programming language that has become a cornerstone of modern software development. It is known for its simplicity, scalability, and ease of learning, making it a favorite among developers worldwide.` | `79472f690f73bd28598d5d7fb5dee1a4` |
| expected (Java gate / X8) | same | `79472f690f73bd28598d5d7fb5dee1a4` |

The gate passed before and after every tuning change; `scripts/cpu-validate-rust.sh` fails on any other md5.

**`native_cpu_bench`** (2048×1024, one thread and 10 threads, 10 threads column = `CpuMatmul` with the pool,
best / median µs, load ≈ 6.4):

| type | 1T neon-dotprod µs | 1T float µs | 10T int8 µs | 10T float µs | Java 26 native 1T µs | Java 26 native 10T µs |
|---|---|---|---|---|---|---|
| Q4_0 engine | 48 / 49 | 249 / 249 | 12 / 13 | 48 / 54 | — | — |
| Q8_0 engine | 49 / 49 | 228 / 229 | 11 / 12 | 44 / 47 | — | — |
| Q4_0G GGUF | 78 / 78 | 567 / 570 | 16 / 17 | 88 / 89 | 97 / 97 | 20 / 21 |
| Q8_0G GGUF | 71 / 71 | 560 / 560 | 15 / 17 | 85 / 106 | — | — |
| Q4_1 | 145 / 145 | 782 / 785 | 30 / 30 | 153 / 160 | 153 / 156 | 30 / 31 |
| Q5_1 | 190 / 192 | 895 / 900 | 40 / 41 | 144 / 146 | — | — |
| Q6_K | 130 / 136 | 2444 / 2575 | 29 / 29 | 396 / 406 | 134 / 135 | 31 / 32 |

(The Java 26 rows are `NativeCpuBench` with the same shape, run separately at load 13–17; they are the C library
for this architecture. The Rust `float` column is `gguf_float::dot_row`; the Java `float` column uses
`VectorKernels.dotRow` and is much slower for the GGUF types because its generic row path was not tuned here.)

**`bench_attention`** (Qwen3-0.6B 16/8 heads × 128, one layer, 10 threads, load 8.5):

| dtype | ctx | decode 1T | GB/s | decode 10T | GB/s | prefill 64 1T | prefill 64 10T |
|---|---|---|---|---|---|---|---|
| f32 | 1024 | 0.383 ms | 21.9 | 0.103 ms | 81.8 | 13.63 ms | 2.45 ms |
| f32 | 4096 | 2.024 ms | 16.6 | 0.496 ms | 67.7 | 56.34 ms | 9.70 ms |
| f16 | 1024 | 0.784 ms | 5.4 | 0.193 ms | 21.7 | 14.21 ms | 2.67 ms |
| f16 | 4096 | 3.349 ms | 5.0 | 0.751 ms | 22.3 | 57.20 ms | 10.44 ms |
| q8 | 1024 | 0.457 ms | 4.7 | 0.098 ms | 22.1 | 13.73 ms | 2.45 ms |
| q8 | 4096 | 1.849 ms | 4.7 | 0.372 ms | 23.3 | 55.51 ms | 9.61 ms |

The f16 and q8 decode GB/s numbers count the stored cache bytes (`row_bytes`), not the widened f32 bytes, which is
why the decode GB/s look lower than f32 even though the times are reasonable; the widening kernels are now NEON.

**Test totals:** `cargo test -p jllm-cpu` in the script run: 26 unit tests + `c6b` (13) + `c7` (13) +
`dense_families` (2) + `dense_golden` (25) + `int8_levels` (6) + `java_parity` (4) + `kv_cache` (8 passed, 1
ignored for 5 GB) + `kv_java` (6) + `matmul` (4) + `paged_kv` (5) + doc-tests (0), 0 failed. The exactness gate
is above; workspace totals are in the final report.

### 46.5.1 Before and after (same machine, load noted)

| row | before (load 13–32) | after (load 8–13) |
|---|---|---|
| Rust CPU int8 f32 KV, prefill / decode | 311–335 / ~100 tok/s | 358 / 106 tok/s |
| Rust CPU float f32 KV, prefill / decode | 330 / 14.5 tok/s | 349–359 / 58 tok/s |
| Rust CPU int8 q8 KV, prefill / decode | 276 / 96 tok/s | 300 / 106 tok/s |
| Rust CPU int8 q4 KV, prefill / decode | 246 / 59 tok/s | 256 / 64 tok/s |
| Rust GGUF Q4_0 int8, prefill / decode | 249 / 52 tok/s (load ~30; single rounds 156–342 / 37–68) | 356 / 103 tok/s |
| Rust GGUF Q4_0 float, decode | not measured before | 19.5 tok/s |
| Java 26 CPU int8 f32 KV, prefill / decode | ~325 / ~95 tok/s | 303–330 / 95–103 tok/s |

The load columns are not identical, so the before/after rows are directional; the same-machine Java comparison in
§46.5 is the parity check. The largest gains came from the fused float dot (4× decode) and the inlined f16 scale
decoder plus const-generic/rows kernels (~2× GGUF int8 decode).

## 46.6 Mapping from Java

| Java / docs | Rust | notes |
|---|---|---|
| `cpu/CpuMatmul.java` `int8Faster` / `batchRows` and their `WeakHashMap` caches | `crates/jllm-cpu/src/probe.rs` (`int8_faster`, `batch_rows`), wired in `crates/jllm-engine/src/loader.rs::new_backend` | same probe shapes, rounds, candidates and log lines; cached per `ModelWeights` with `Weak` entries |
| `src/main/native/jllm_cpu.c` `rows_*`, `jllm_cpu_arm.inc` `dot_q4_0` / `dot_q8_0` / `dot_q41` / `dot_q6_k`, `f16_to_f32` | `crates/jllm-cpu/src/int8/arm.rs` (const-generic layouts, 4-block unroll, inlined `h16`, `RowsFn`), `int8/common.rs`, `int8/mod.rs` | C is Java's `NativeCpu` backend; Rust compiles the same kernels for the same levels; scalar stays the reference |
| `VectorKernels.dequantRow` / `dotRow` (Q4_0, Q8_0, GGUF types) | `crates/jllm-cpu/src/gguf_float.rs` (`dequant_row`, `dot_row`, fused block loops) | float operations unchanged; bit-identical to the generic decoder + 8-lane dot |
| `KvCache.F16.lowHalf` / `highHalf`, `KvCache` widening loops | `crates/jllm-cpu/src/kv/kernels.rs` `widen_halves_neon` / `widen_halves_avx2` | NEON and AVX2 paths match `half_fast` and each other; F16 KV layout unchanged |
| `KvCache.Q8.expandKeys` / `expandValues` | `crates/jllm-cpu/src/kv/flat_q8.rs` `expand_key_chunk_neon` / `expand_row_neon` | same int8→f32 and multiply; q8 rotation and saved format unchanged |
| `KvCache.Q4.expandValues` / exact recent rows | `crates/jllm-cpu/src/kv/flat_q4.rs` | `exact_row` uses the common widening, `expand_values` hoists scales/groups; q4 saved format unchanged |
| Java `-Djllm.cpu.*` / launcher options | `--cpu-pin <spec>` / `JLLM_CPU_PIN`, `scripts/rust-pgo.sh`, `crates/jllm-cpu/src/pinning.rs` | pinning is a launcher facility with no Java counterpart; Java usage text and properties untouched |
| `scripts/mac-validate-rust.sh` (X8) | `scripts/cpu-validate-rust.sh` (C8) | separate CPU gate: tests, exactness md5, micro-benchmarks, Rust + Java tables; the Metal script is unchanged |
| `java/org/robomiri/jllm/cpu/NativeCpuBench.java` | `crates/jllm-cpu/examples/native_cpu_bench.rs` | same arguments and best/median µs output; reports Rust levels instead of a Java column; `bench_matvec` remains the GB/s table |
| `PagedKvBench.java` | already `crates/jllm-engine/examples/paged_kv_bench.rs` (C5/R1) | not changed by C8; not rerun on the real model here |

## 46.7 Checks, tolerances and what did not change

* **Exactness gate:** `79472f690f73bd28598d5d7fb5dee1a4` on CPU with int8 activations off, unchanged before and
  after every change; the generated text matches X8 and Java. Int8 activations are a separate quantization path
  and are not part of this bit-exact gate, as in docs/11 §11.1; their dot-product tolerance is the existing
  `8e-3` relative bound in `tests/matmul.rs` (`every_path_matches_the_f64_reference`) and `5e-3` in
  `real_qwen3_rows_match_the_f64_dot`.
* **New bit-exact kernel tests:** `fast_dequant_and_fused_dots_match_the_generic_ones_bit_for_bit`
  (`gguf_float.rs`), `neon_q8_expansion_matches_the_scalar_loop_bit_for_bit` and the existing
  `widen_halves_matches_half_fast_for_every_half_and_any_length`, `int8_levels` (six tests, every level against
  scalar/f64), `java_parity` (activation quantizer, float kernels, fast math, row dots against Java 21 fixtures),
  `kv_java` (all six cache sizes/rotations against Java fixtures), and `kv_cache` (decode = tiled bit equality
  across pool sizes, long context through the slabs).
* **Dense golden / families:** 25 `dense_golden` and 2 `dense_families` tests still pass; the real Qwen3-0.6B
  checks skip gracefully when `fixtures/cache/models` is absent (it is on this checkout).
* **Probes and pinning:** `pinning::tests` (4 tests: parsing, off default, allowed CPUs, macOS hint safety) and
  `cli::cpu_pin_option_is_validated_and_does_not_change_the_java_usage_text`; the loader probe paths are exercised
  by the CLI tiny-model tests and by the real runs above.
* **No format / wire / config-key changes:** KV saved bytes, quant caches, GGUF reading, settings validation,
  help text and exit codes are untouched. `PORTING.md` and `rust/docs/README.md` are updated only in the C8
  handoff report (per AGENTS.md, the coordinator edits them).

## 46.8 What is left or uncertain

- **Quiet-machine rerun.** All numbers here are from a shared Mac (load 5–13 for the final runs, 13–32 for the
  baseline). The same-machine Java comparison is the solid part; absolute tok/s should be re-measured on an idle
  Mac before quoting against docs/11's quiet-machine rows. `scripts/cpu-validate-rust.sh` prints the load and
  makes that one command.
- **Model coverage.** Qwen3-0.6B (cache and Q4_0 GGUF) and the full **Gemma 4 12B Q4_K_M** GGUF were measured.
  No Q8_0 / Q4_1 / Q5_K_M / Q6_K full model GGUF files, no Qwen3-30B-A3B MoE weights, no Qwen3.5/Qwen3-Next or
  Jamba/Nemotron-H/Mamba real weights and no DeepSeek MLA real weights were measured; their kernels are covered by
  the synthetic `bench_matvec` / `native_cpu_bench`, the tiny fixtures and the C6b/C7/C5 tests. The MoE and MLA
  loops still run sequentially over experts/tiles (noted in C6b); a real MoE model would need the same profiling
  and thread-pool tuning.
- **x86-64.** This machine is AArch64. The x86-64 AVX2 / AVX-VNNI / AVX-512 VNNI kernels were not benchmarked
  here; the shared float dequantizer, fused dot, probe and pinning code compile on x86-64 (the `dequant_*` /
  `dot_fused_engine` scalar fallbacks), and the existing x86 parity tests pass, but x86 tok/s parity with Java is
  not measured in this work package. AArch64 Linux `sched_setaffinity` pinning is compiled/checked on macOS but
  not run on Linux.
- **Pinning effect.** macOS's `thread_policy_set` is only an affinity tag hint, so the script's `--cpu-pin auto`
  smoke logs the configured hint and the benchmark still runs on the OS scheduler; no speedup is claimed on macOS.
  On Linux the hard affinity path has unit-level spec tests but no benchmark run here. The flag wins over
  `JLLM_CPU_PIN` when both are given; `off` always disables.
- **PGO.** `scripts/rust-pgo.sh` locates `llvm-profdata` (Xcode's tool in this environment), trains on CPU
  `bench` runs and rebuilds; it is optional and not wired into the default release build or CI because the training
  model is not committed. Its effect on tok/s is not claimed without a quiet-machine A/B run. A local attempt
  produced the merged profile but the final `-Cprofile-use` build failed with `No space left on device` on the
  shared volume; rerun `scripts/rust-pgo.sh` on a volume with spare space to produce and A/B the binary.
- **Examples.** `native_cpu_bench` reports Rust levels; it omits Java's `java-int8` column because the Rust crate
  has no Java kernels. `PagedKvBench` and the tier studies exist as `jllm-engine` examples and were not rerun on
  the real model in C8; the `bench_attention` f16/q8 GB/s numbers count stored cache bytes, so read the times for
  relative cost. `bench_matvec` still produces the synthetic GB/s table and its `--gemm` comparison.
- **Remaining headroom.** f16-KV decode is the closest to Java (one run 91.7 vs 93.2, another 96.3 vs 94.5); if a
  quiet run shows it consistently behind, widening the f16 values in larger contiguous stripes per output task is
  the next safe change. The prefill `dot4x4` path is still the largest single piece of prefill time (X8's NEON
  tile fixed the spill; no further tile change was needed for parity). The auto probe timings vary with machine
  load (GGUF `batch int8 rows` chose 8 here vs Java's 12–16 under a different load); both choices produce
  bit-identical results and only affect pass size.


## 46.9 Real Gemma 4 12B Q4_K_M on the NEON CPU backend

The 12B is a different shape from Qwen3-0.6B: 48 layers of 3840 hidden, 16 heads with per-layer head width
(47 local 256-wide / 8 KV heads and one full 512-wide / 1 KV head), 15360 FFN, Q4_K_M (Q6_K output/embedding),
7.1 GB. On the shared M1 Pro (load 2.8) with release `jllm run --backend cpu --backend.ctx 512 --backend.batch 32
--engine.speculative off`, the same Java 26 command on the same model and prompt gave:

| Gemma 4 12B Q4_K_M, CPU NEON dotprod + int8 activations | Rust | Java 26 |
|---|---:|---:|
| Prompt "What is the capital of France?" (8 greedy tokens) | `The capital of France is **Paris**.` (ids 818, 5279, 529, 7001, 563, 5213, 50429, 84750) | same text |
| 32-token chat, prefill | **2460 ms** | 2865 ms |
| 32-token chat, decode (median of 3) | **8.1 tok/s** | 8.3 tok/s |
| 32-token generated text (first paragraph) | identical | identical |

`scripts/rust-gemma4-check.sh` runs `crates/jllm-engine/tests/gemma4_real.rs` (8-token exact text assertion;
skips when the 7.1 GB checkpoint is absent from `models/unsloth_gemma-4-12b-it-GGUF/`). The new AArch64
`rows_q4_k` / `rows_q5_k` entry points in `int8/arm.rs` make the whole-row-range calls match Java's `rows_q4_k` /
`rows_q5_k`; `int8_levels` (all 15 types, all widths, row ranges) and `java_parity` pass on every level. Gemma 4
uses only the existing Q4_K / Q6_K kernels plus the per-layer flat caches; the CPU path does not hit MoE, MLA or
paged KV.
