# 5. CPU kernels: thread pool, int8 dot products, float kernels, matmul

The crate `jllm-cpu` (so far) is the Rust twin of the compute core of the Java CPU backend: `cpu/ThreadPool`, the native int8
library `src/main/native/jllm_cpu.c` + `jllm_cpu_x86.inc` + `jllm_cpu_arm.inc` (and with it `cpu/NativeCpu` and the Vector API
kernels `Int8Kernels`, `GgufInt8Kernels`, `KQuantKernels`), `Q2KKernels`, `Q6KKernels`, `VectorKernels`, the float half of
`GgufKernels`, and `CpuMatmul` (work packages C1, C2 and C3 of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md)). The backends
(`CpuBackend`, ...) and the KV caches are later packages and are **not** here. The math is in [docs/07](../../docs/07-cpu-backend.md)
(int8 activations §7.4 / §7.16, the JIT-stability story §7.10 / §7.14); this chapter covers what is different in Rust.
Rules for the files: [AGENTS.md](../AGENTS.md).

| | | where |
|---|---|---|
| [5.1](#51-in-plain-words) | the idea | |
| [5.2](#52-the-pieces) | modules and the Java class each one replaces | `crates/jllm-cpu/src/` |
| [5.3](#53-the-thread-pool) | the packed atomic, spinning, panics, the unsafe lifetime erase | `pool.rs` |
| [5.4](#54-int8-activations-and-the-kernel-levels) | the quantizer, the levels, the 15 types, a worked example | `act.rs`, `level.rs`, `int8/` |
| [5.5](#55-float-kernels) | one lane model for every CPU, fast-math verbatim | `vector.rs`, `gguf_float.rs`, `dense.rs` |
| [5.6](#56-the-matmul) | the four paths of `CpuMatmul` | `matmul.rs` |
| [5.7](#57-what-is-different-from-java-and-why) | the differences | |
| [5.8](#58-speed) | GB/s per type on the Qwen3-0.6B shapes; gemm against row dots | `examples/bench_matvec.rs` |
| [5.9](#59-how-it-is-checked) | the tests and their oracles | `tests/` |
| [5.10](#510-not-done-and-uncertain) | what is left | |

---

## 5.1 In plain words

🧸 Generating one word of text means multiplying a huge table of weights (a few billion numbers) by one short list of numbers,
over and over, and the table is so large that the computer spends its time *reading* it. The weights are stored squeezed:
four bits or eight bits each, in boxes with a note. The trick of the int8 path is to squeeze the short list as well (to
one byte per number) so the computer can multiply sixteen or thirty-two pairs of bytes with a single instruction (`vpdpbusd`
on Intel, `sdot` on ARM) instead of unpacking every weight into a float first. This crate is those instructions, one
version for every kind of CPU (plain C-like code for any machine, AVX2, the two VNNI flavours, NEON), the loop that hands rows of the
table to the cores (the *thread pool*, which keeps its workers spinning for 200 µs between jobs because a token has hundreds of
tiny jobs), and the float code for everything that is not worth squeezing (norms, softmax, rotary, the small matrices).

## 5.2 The pieces

| Rust module | Java | What it holds |
|---|---|---|
| `pool.rs` | `cpu/ThreadPool` | `ThreadPool::{new, for_range, for_range_fine}` |
| `level.rs` | `NativeCpu` (levels), `detect_level` in `jllm_cpu.c` | `Level::{Scalar, Neon, NeonDotprod, Avx2, AvxVnni, Avx512Vnni}`, detection, a process-wide `active()` |
| `act.rs` | `jllm_cpu_quantize`, `Int8Kernels.quantize`, `NativeCpu.Activation` | `Activation` (int8 values, scales, block sums), scalar and AVX2 quantizers |
| `int8/common.rs`, `int8/scalar.rs` | the `dot_*_scalar` functions of `jllm_cpu.c`, `Int8Kernels` / `KQuantKernels` / `GgufInt8Kernels` scalar references, **new Q2_K** | 15 scalar kernels: the reference of every other level |
| `int8/x86.rs` | `jllm_cpu_x86.inc` + **new** Q4_1, Q5_0, Q5_1, IQ4_NL, MXFP4, IQ4_XS, Q3_K, Q2_K | AVX2 / AVX-VNNI / AVX-512 VNNI from one macro: 15 kernels x 3 levels |
| `int8/arm.rs` | `jllm_cpu_arm.inc` | NEON and dotprod (inline-asm `sdot`): 14 kernels x 2 levels; **compiled, never run** |
| `int8/mod.rs` | the dispatch table and `jllm_cpu_dot_rows`, `NativeCpu.dotRows` | `dot_rows(level, w, r0, r1, act, x_block, out, acc)`, split tensors |
| `vector.rs` | `VectorKernels` | `dot`, `axpy`, `dot4`, `dot4x4`, `exp_fast`, `tanh_fast`, `softmax_exp`, `softcap_fast`, `silu_mul`, norms, `rope`, `combine` |
| `gguf_float.rs` | `GgufKernels` (float paths), `Q2KKernels`, `Q6KKernels`, `VectorKernels.dotRow` / `dequantRow` | quantized row x float activation; F16 / BF16 rows (F16C) |
| `matmul.rs` | `CpuMatmul` | `CpuMatmul::{mul, mul_rows}`: decode, few-rows, tiles, deterministic |
| `dense.rs` | (new: docs/30 §30.5, `gemm`) | `matmul_f32` for dense f32 weights of the media models |

`NativeCpu` (610 lines of FFM: library lookup, `Linker.Option.critical`, the load-time self-check) is gone: there is no library to
load, and its self-check (`NativeCpuCheck`) became `tests/int8_levels.rs` (§5.9).

## 5.3 The thread pool

📐 `ThreadPool` is a 1:1 port. A job is **not an object**: the pool owns one set of job fields (body, n, chunk) and one
`AtomicU64` `next` packing `epoch << 32 | tasks << 16 | next task index`. The caller writes the fields, then publishes the
job by storing the new `next`; every thread (workers and the caller, who takes part) claims a task with `fetch_add(1)`. A claim is
valid when its index is below the task count *in the same value* it just fetched; only then does the thread read the job fields, and
at that moment the job is provably still running (its claimed task is not done), so the fields are the job's own. A worker that lagged
behind the end of job *N* and claims a task of job *N+1* simply reloads the fields and runs it. Worked example: `n = 896`, 40 tasks:
`chunk = 23`, task 39 starts at 897 > 896 and is a no-op that still counts as done (`uneven_chunks_do_not_overrun`).
Tasks per job are capped at 65 279 so that the index never carries into the task-count bits (at most one over-claim per thread).

Idle workers spin 200 µs with `hint::spin_loop` and then `thread::park`; they set a `parked` flag first and re-check `next` after
(`SeqCst`, pairing with the caller's store and its `unpark` of flagged workers). The caller waits for `done == tasks` by spinning, and
yields the CPU after 65 536 spins so that a pre-empted worker on an oversubscribed machine (the test suite!) can finish. The **first
panic** of a task is kept (`catch_unwind`) and resumed on the caller after every task was claimed; tasks claimed later are skipped.
Nothing is allocated per job.

**The unsafe lifetime erase.** `for_range` takes a closure borrowed from the caller's stack (`&(dyn Fn(usize, usize) + Sync)`), but
worker threads outlive the call. The pool stores a thin pointer to a *stack slot of `run`* that holds the fat `&dyn Fn`; workers read
it only after a valid claim (see above), and `run` does not return before `done == tasks`, i.e. before the last claimed task finished,
so the closure and the slot outlive every use. This is the only reason `unsafe` appears in `pool.rs` (one `// SAFETY:` block).
A `Mutex` serializes callers (a pool has one job slot); a body that calls `for_range` on its own pool deadlocks, as it did in Java.

## 5.4 Int8 activations and the kernel levels

📐 **The activation** `x` (a multiple of 32 long) becomes `q[i]: i8`, one `d: f32` per block of 32 (`max|x| / 127`), and `s: i32`, the
sum of each block's `q` (the K-quants' min terms, Q4_0's -8 and Q5_0's -16 offsets, Q4_1 / Q5_1's `m` term). Worked block: `x = [2.54, 1.27, -0.01, -1.0, 0...]`:
`amax = 2.54`, `d = 2.54 / 127 = 0.02`, `id = 1 / d = 50`; `q = rint(x * id)` = `[127, 64 (63.5 → even), 0 (-0.5 → even), -50, 0, ...]`, `s = 141`. `Activation` keeps the
**natural** order of the C library; Java's `Int8Kernels` stores a permuted `short` layout for its 16-bit lanes (`permutedIndex`), which is
irrelevant here except when reading the Java fixtures.

**The row dot** of every kernel: for each 32-weight block (16 for Q6_K, Q2_K, Q3_K halves) the integer dot product is computed exactly, multiplied by
`weight scale * activation scale` (rounded to f32 as Java does) and summed in f32. So *only the final float summation order differs between
levels*, which gives the exactness test of NativeCpuCheck: with unit scales and activations whose block maximum is 127 (so `d = 1`), every intermediate
is an integer below 2^24 and **all levels agree bit for bit** (`every_level_is_exact_with_unit_scales`).

**Levels.** `Level::{Scalar, Neon, NeonDotprod, Avx2, AvxVnni, Avx512Vnni}`; `Level::supported()` uses `is_x86_feature_detected!`
(`avx2`, `fma`, `f16c`; `avxvnni`; `avx512f/bw/vl/vnni`: they are not supersets of each other) and, on AArch64, `is_aarch64_feature_detected!("dotprod")`. `Level::detected()` is
the best one, `Level::active()` that or what `set_active` chose (tests and benchmarks pass a level explicitly instead). Every x86 level is the **same source**: a
macro (`level_mod!`) instantiates the 15 kernels three times with that level's `#[target_feature]` set and its dot-product primitive
`dp(acc, u8s, i8s)`: `vpmaddubsw + vpmaddwd` (AVX2), `vpdpbusd` VEX (AVX-VNNI), `vpdpbusd` EVEX on ymm (AVX-512 VNNI). Signed x signed products use `|a| * sign(b, a)` (`vpsignb`), exact
even for -128.

**The 15 types** (`int8::TYPES`): Q4_0, Q8_0 (engine layout, f32 scales in a separate region), Q4_0G, Q8_0G, Q4_K, Q5_K, Q6_K, Q4_1, Q5_0, Q5_1, IQ4_NL, MXFP4, IQ4_XS, Q3_K, Q2_K.
x86 has all 15 at all three levels. The C library had only 7 on x86; the other seven are new:

| type | how the weights meet `dp` |
|---|---|
| Q4_1, Q5_1 | nibbles (0..15, Q5_1: `| bit 4` from `qh`) are unsigned: `dp(0, w, x)`; the `m` term from `s[b]` |
| Q5_0 | unsigned 0..31, the -16 folded into the accumulator start (`-16 * s[b]` in lane 0), like Q4_0's -8 |
| the fifth bit | `qh16(qh)`: broadcast the 32-bit `qh`, `vpshufb` byte j / 8 into lane j, `and` with `1 << (j % 8)`, `cmpeq`, `and 0x10` |
| IQ4_NL, MXFP4, IQ4_XS | `vpshufb` of the 16-entry signed table with the nibbles, signed `dp_ss` |
| Q3_K | codes `((qs >> 2j) & 3) - 4 + 4 * hbit(u)` (signed -4..3), two 16-weight runs per unit with their own scale in the two 128-bit lanes |
| Q2_K | codes 0..3 are unsigned: `dp` directly; the per-16 activation sums of the `dmin * m` term come from `dp(0, ones, x)` |

Q2_K has no kernel in the C library at all (Java used float-activation `Q2KKernels`); the Rust one is defined by `w = d sc q - dmin m` over 16-weight sub-blocks.
On AArch64 it falls back to the scalar kernel (`int8::has_kernel` tells).

**AArch64.** `int8/arm.rs` is `jllm_cpu_arm.inc` for NEON and dotprod. `vdotq_s32` is still unstable in Rust 1.97 (stable in 1.98), so the dotprod form is one line of inline
assembly (`sdot v.4s, v.16b, v.16b`) inside a `#[target_feature(enable = "neon,dotprod")]` function. It compiles
(`cargo check --target aarch64-unknown-linux-gnu`, clean) and has **never run**: the development machine is x86-64.

## 5.5 Float kernels

📐 **One lane model for every CPU.** Java's `VectorKernels` use the preferred vector width of the machine (4, 8 or 16 lanes) and need workarounds so that the interpreter, C1 and
C2 add lanes in the same order (§7.14). Rust fixes **8 lanes**: each kernel is written once over `[f32; 8]` accumulators with `f32::mul_add` (a fused multiply-add, like `Math.fma`),
compiled twice (AVX2 + FMA when `is_x86_feature_detected!`, the baseline target otherwise; on AArch64 the compiler maps the arrays onto NEON). Same operations in the same order, so **the bits
do not depend on the CPU or on the thread count**. The lane sum is Java's butterfly (`v += v.rearrange(i ^ 4); i ^ 2; i ^ 1`; lane 0) =
`((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))`. On a Java machine with 8 float lanes the dots therefore agree with Rust bit for bit; the fixtures here were made on a 16-lane one, so they agree within float
rounding (§5.9). `macerator` and `fearless_simd` (docs/30 §30.5) were considered and not used: with fixed lane arrays the compiler vectorizes the kernels, which are memory bound, and no dependency is needed.

**Fast math verbatim.** `exp_fast` is `VectorKernels.expFast(float)`: clamp to [-87, 88], `n = round(x log2 e)` by the 1.5 * 2^23 trick, `r = x - n ln2` in two FMAs (`LN2_HI` / `LN2_LO`), a degree-6 Horner polynomial, `2^n` from the exponent bits.
Java's vector and scalar versions do the same operations, so one function serves lanes and tails, and its results are **bit-identical to the Java ones** for 4 001 inputs plus the edge cases (§5.9).
Worked: `exp_fast(1.0)`: `n = 1`, `r = 1 - 0.6931472 = 0.30685282`, the polynomial gives `e^r = 1.3591409`, times `2^1` = 2.7182817 (libm: 2.7182817). `tanh_fast(x) = 1 - 2 / (exp_fast(2x) + 1)`.
`softmax_exp` returns the sum (8 lane accumulators, one butterfly, then the tail); `FASTMATH` is `JLLM_CPU_FASTMATH=false` to switch to libm (Java: `-Djllm.cpu.fastmath=false`).
`silu_mul` uses the polynomial for the multiple-of-8 part and the libm SiLU for the tail, as Java does for its tail.

**Quantized rows x float activation** (`gguf_float::dot_row`): the row is decoded with the exact scalar decoders of `jllm-formats` and the floats go through `vector::dot`. Java widens bytes in registers and computes
`d * sum(q x)`; here it is `sum((q d) x)`: the two differ by float rounding (about 1e-6 of the sum of the absolute products; tests bound it by 2e-5). This path is the prefill tile and the decode fallback, not the decode hot path (it reads 0.3 - 1.7 GB/s single-threaded, §5.8). F16 / BF16 rows are not decoded first:
`vcvtph2ps` converts 8 halves per instruction into the dot's lane accumulators (bit-identical to the generic loop, tested).

**Dense f32 weights** (`dense::matmul_f32`): the `gemm` crate, single-threaded inside the pool's tasks. Measured (§5.8): 128 - 187 GB/s in cache and 45 GB/s from memory against 50 - 55 and 17 GB/s for the row dots, so it is what the media models (V2, A*, D*) should use; it sums in its own order. `gemm` has no bfloat16 and its f16 form stores f16, so F16 / BF16 LLM weights keep the row dots.

## 5.6 The matmul

📐 `CpuMatmul::mul(wt, input, out, n, acc)`: `out[t * rows + r] (+)= dot(W[r], in[t])`.

| n | path |
|---|---|
| 1 | int8: quantize once, `pool.for_range(rows, 16, ...)` each task one `dot_rows(r0, r1)`; else float row dots |
| `2..=few_rows` (default 3) with an int8 kernel | every token quantized once, then per task and 128 KiB chunk of weight rows the single-token kernel for every token: **each token's result is its single-token result bit for bit** |
| larger, or `few_rows = 0` | four rows dequantized into the thread's scratch once, `dot4x4` tiles over 4 tokens, `dot4` for the rest, row dots for `rows % 4` |
| any n, **deterministic** | one token at a time through the single-token path (§7.14): a token's result never depends on how many share the call |

Tasks write disjoint row ranges of the shared output through one small `Out` wrapper (a raw pointer with a `// SAFETY:` comment), the only unsafe code of `matmul.rs`.

## 5.7 What is different from Java and why

| Java | Rust | Why |
|---|---|---|
| `NativeCpu` + `libjllm_cpu` (FFM, build script, self-check at load) | `int8/` modules, no library | one language; the self-check is `cargo test` |
| two int8 kernel sets (Vector API, C) | one (natural int8 layout of the C library) | docs/30 §30.7.1 |
| 7 of 14 types native on x86 | 15 of 15 (new AVX2/VNNI versions of seven, plus Q2_K int8) | the Vector API path is gone |
| permuted `short` activation, `blockSums` separate | `Activation { q, d, s }` filled together | |
| `SPECIES_PREFERRED` lanes, JIT-tier-dependent sums, `laneSum` workarounds | 8 fixed lanes, `mul_add`, one source | §5.5 |
| `ThreadLocal<float[]>` scratch | `thread_local!` `RefCell<Vec<f32>>` grown on demand | |
| `permute` / `dequantPermuted` of the K-quants | not needed | a Vector API workaround for byte widening |
| `int8Faster`, `batchRows` probes (`auto`) | `int8` is a constructor flag; `few_rows` a setter (default 3 = Java's `BATCH_DEFAULT`) | the probes tuned the JIT'd Java kernels; re-measuring the native ones belongs with the backend (C6) |
| `Math.max` NaN propagation in `quantizeScalar` | the C library's `a > amax ? a : amax` | the quantizers of every level agree; they differ from Java's only for NaN inputs |
| `-Djllm.cpu.fastmath` | `JLLM_CPU_FASTMATH` | until the settings crate hooks in |

## 5.8 Speed

Machine: 4 vCPUs, Intel Xeon 2.3 GHz (AVX2, AVX-VNNI, AVX-512 VNNI), release build, `examples/bench_matvec.rs`
(`cargo run --release -p jllm-cpu --example bench_matvec -- --threads 4 --gemm`), best of at least three runs, GB/s of *weight bytes* read.
`1T` = a pool of one thread, `NT` = four. The 151936 x 1024 matrix is the LM head (memory bound: 25 - 160 MB); the other two fit the caches. Level: avx512-vnni (the best here).

```
level avx512-vnni, pool 4 threads; GB/s of weight bytes (best of >= 3 runs)
type              shape   int8 1T   int8 NT  float 1T  float NT
Q4_0          1024x1024      13.9      46.5       0.7       2.8
Q4_0          3072x1024      16.5      51.9       0.9       2.6
Q4_0        151936x1024       7.3      47.7       0.8       2.6
Q8_0          1024x1024      34.2      90.0       1.7       5.2
Q8_0          3072x1024      24.2      95.4       1.3       5.2
Q8_0        151936x1024       8.2      58.7       1.1       4.2
Q4_0G         1024x1024       7.9      28.2       1.1       3.4
Q4_0G         3072x1024       9.9      31.1       1.1       3.5
Q4_0G       151936x1024       2.8      21.7       0.7       2.9
Q8_0G         1024x1024      15.8      55.2       2.7      10.4
Q8_0G         3072x1024      16.8      59.1       2.3      10.5
Q8_0G       151936x1024       5.2      45.3       1.6       6.3
Q4_K          1024x1024      11.7      34.1       1.4       5.3
Q4_K          3072x1024       9.1      35.6       1.3       5.4
Q4_K        151936x1024       4.0      30.4       1.2       3.8
Q5_K          1024x1024      13.5      38.4       1.6       4.8
Q5_K          3072x1024      10.0      41.4       1.5       4.9
Q5_K        151936x1024       4.3      33.8       1.0       4.0
Q6_K          1024x1024      12.4      43.8       0.6       2.4
Q6_K          3072x1024      14.7      47.8       0.7       2.3
Q6_K        151936x1024       5.7      39.4       0.7       2.2
Q4_1          1024x1024       4.4      16.6       0.9       3.4
Q4_1          3072x1024       5.5      18.2       1.1       3.4
Q4_1        151936x1024       2.4      14.0       0.7       2.9
Q5_0          1024x1024       6.2      25.8       1.6       5.1
Q5_0          3072x1024       7.1      23.6       1.6       5.0
Q5_0        151936x1024       2.5      16.9       1.2       3.9
Q5_1          1024x1024       6.4      19.5       1.3       5.2
Q5_1          3072x1024       4.7      19.9       1.3       5.2
Q5_1        151936x1024       2.1       8.5       1.1       3.8
IQ4_NL        1024x1024       6.0      17.4       1.1       3.4
IQ4_NL        3072x1024       4.7      18.5       0.9       3.4
IQ4_NL      151936x1024       2.3      14.9       0.7       2.8
MXFP4         1024x1024       9.7      34.8       1.0       3.3
MXFP4         3072x1024      12.8      39.2       1.0       3.3
MXFP4       151936x1024       2.4      19.2       0.9       2.8
IQ4_XS        1024x1024      12.5      34.3       0.8       3.2
IQ4_XS        3072x1024       9.9      37.6       0.7       2.9
IQ4_XS      151936x1024       3.6      31.2       0.9       2.7
Q3_K          1024x1024       5.5      19.5       0.3       1.4
Q3_K          3072x1024       5.5      21.2       0.4       1.4
Q3_K        151936x1024       3.8      19.1       0.4       1.2
Q2_K          1024x1024       3.3      12.1       0.3       1.2
Q2_K          3072x1024       3.3      13.0       0.3       1.2
Q2_K        151936x1024       2.7      12.4       0.3       1.1
F16           1024x1024         -         -      27.2      91.4
F16           3072x1024         -         -      22.8      91.3
F16         151936x1024         -         -       8.0      31.1
BF16          1024x1024         -         -      18.8      84.8
BF16          3072x1024         -         -      21.3      82.3
BF16        151936x1024         -         -       8.1      26.5

F32 weights, matvec: jllm-cpu 8-lane row dots vs gemm (GB/s of weight bytes)
         shape     dot 1T     dot NT    gemm 1T    gemm NT
     1024x1024       17.6       55.3       32.3       32.1   gemm-in-pool 187.3
     3072x1024       11.6       50.5       31.7       26.1   gemm-in-pool 128.2
   151936x1024        4.8       16.8       11.0       11.4   gemm-in-pool 45.3
```

Reading it: the int8 path reaches 50 - 100 GB/s on 4 threads for Q4_0 / Q8_0 (cache resident) and is 8 - 20x faster than the float path for every quantized type; on the head, Q8_0 gets 59 GB/s and Q4_0 48 GB/s. The seven new x86 kernels are the slowest
(Q4_1, Q5_1, IQ4_NL at 14 - 19 GB/s on 4 threads: the scalar f16 scale conversions per block and the per-block table setup are not hidden; Q2_K and Q3_K 12 - 21 GB/s): correct and 5x faster than the scalar level, not yet tuned.
Other levels on 3 representative types (1024 x 1024, 1 thread, GB/s): Q4_0 AVX2 16.8, AVX-VNNI 15.2, AVX-512 VNNI 13.9 (the same within noise: the kernels are bound by loads and the scale arithmetic, not the multiply), Q8_0 29 / 28 / 34, Q4_K 10.8 / 11.7 / 11.7, scalar Q4_0 2.4, Q8_0 5.2, Q4_K 1.7.
Float path: 0.3 - 2.8 GB/s because it decodes through the scalar `jllm-formats` decoders (1.5 G weights/s); F16 / BF16 rows convert with F16C and run at 19 - 27 GB/s (1T) and 83 - 91 (4T, cache).

**gemm against row dots (F32 weights, matvec).** Row dots (this crate, 8 lanes, two accumulators) 12 - 18 GB/s single-threaded; `gemm` 32 GB/s single-threaded and 11 from memory; `gemm` with its own Rayon threads does not scale for n = 1 (26 - 32);
`gemm` single-threaded **inside the pool's tasks** 187 / 128 / 45 GB/s against 55 / 51 / 17 for the pool of row dots. Decision: `dense::matmul_f32` uses gemm; the LLM's quantized, F16 and BF16 weights keep hand-written kernels.

## 5.9 How it is checked

`cargo test -p jllm-cpu`: **29 tests** (15 unit, 6 + 4 + 4 integration); `cargo clippy -p jllm-cpu --all-targets` is clean; `cargo check -p jllm-cpu --target aarch64-unknown-linux-gnu` is clean.

| Test | What | Oracle |
|---|---|---|
| `pool::tests` (5) | every item exactly once (1 - 8 threads, n 0 - 10 000, both loop forms), 20 000 back-to-back tiny jobs (the lagging-worker case), parking after the spin and waking, first panic resumed and the pool reusable, uneven chunks | counters |
| `act::tests` (3), `java_parity::activation_quantizer...` | worked block, ties to even, zero block, every level equal; 2 048 values incl. a zero block, 3e4 and 1e-3 against `Int8Kernels.quantize` (un-permuted): `q`, `d` and `s` **bit for bit** at every level | Java 21 |
| `int8_levels::scalar_level_equals_the_f64_dot...` | 15 types x 3 - 5 widths x 5 rows: scalar kernel within 2e-5 of sum |w x| of the f64 dot of the dequantized row against the dequantized activation (`jllm-formats` decoders) | `jllm-formats` (itself checked against `gguf`) |
| `every_level_is_exact_with_unit_scales` | unit scales + `d = 1` activations (small ints for the K-types, full range for the others): every level **equals the scalar one bit for bit**, and the scalar one equals the exact integer | exact arithmetic (NativeCpuCheck's scheme) |
| `every_level_is_close_with_random_scales` | 15 types x widths x rows 1 / 5 / 13: every level within 3e-5 of sum |w x| of the scalar | scalar level |
| `offsets_accumulate...`, `split_tensors...`, `has_kernel...` | activation offset (MoE slot), `accumulate`, rows outside the range untouched, split tensors (per half and per expert) across the part boundaries on every level | f64 dot |
| `java_parity::row_dots_match_the_java_kernels` | 4 rows x 512 of random blocks of 13 GGUF types (the repo's `src/test/resources/gguf/*.blocks`, made by the `gguf` package) + engine Q4_0 / Q8_0: int8 dots of every level within 3e-5 and float dots within 2e-5 of Java's `Int8Kernels` / `KQuantKernels` / `GgufInt8Kernels` / `VectorKernels.dotRow` | Java 21 (`fixtures/cpu/kernels.bin`) |
| `java_parity::fast_math_is_java_bit_for_bit` | `expFast` and `tanhFast` on 4 001 inputs and 9 edge cases (-1000, 1000, -0, 1e-30): **bit-identical** | Java 21 |
| `java_parity::float_kernels_match_java` | softmax numerators, softcap, rope, combine bit-identical; the first 192 of `siluMul` bit-identical, the rest, the sums, rmsnorm, dots, `dot4`, `dot4x4` within 1e-5 (Java made them with 16 lanes); `dot4x4` equals four `dot4` bit for bit | Java 21 (`fixtures/cpu/vector.bin`) |
| `matmul::every_path_matches_the_f64_reference` | 15 types + F16 + BF16, rows 17 / 40, n = 1, 2, 3, 5, 9, int8 on / off, `acc`: single-token, few-rows, tiles | f64 dot |
| `few_rows_pass_is_each_tokens_single_token_result...` | 2 and 3 tokens, 333 rows: the few-rows pass and the deterministic mode are the single-token results **bit for bit**; the float tiles (switch off) within 2 % of the largest output | docs/07 §7.4.1 |
| `results_do_not_depend_on_the_thread_count...` | 1 vs 4 threads, int8 and float: identical bits | |
| `real_qwen3_rows_match_the_f64_dot` | the four Qwen3-0.6B files (Q8_0, Q4_0, Q4_K_M, Q6_K) when present: `blk.3.ffn_gate`, `attn_q`, `ffn_down`, `token_embd` (151936 x 1024) full matvecs on a 4-thread pool, int8 within 5e-3 and float within 2e-5 of sum |w x| of the f64 dot at sampled rows; 32 matvecs checked here | `jllm-formats` dequantize + f64 |
| `dense::tests`, `gguf_float::tests`, `vector::tests` | gemm product vs naive (with `acc`), F16C dot equal to the generic one on 7 lengths x 2 formats, butterfly order, `exp_fast` error < 5e-7 and clamping | |

Fixtures: `fixtures/cpu/` (148 KB): `quantize.bin`, `kernels.bin`, `vector.bin` (little-endian name / bytes containers), the `*.blocks` files. Regenerate with `bash xtask/scripts/gen-cpu-fixtures.sh` (JDK 21; the harness `xtask/java/GenCpuFixtures.java` is compiled
in the Java package of the kernels because `GgufKernels` is package-private).
Exact vs Java *final float sums* was not possible: Java adds 4 or 16 float lanes in an order of its own, so the Java comparison of row dots is within float summation error; exactness is established with the unit-scale test, where every order gives the same bits.

## 5.10 Not done and uncertain

- **AArch64 has never run.** `int8/arm.rs` compiles for `aarch64-unknown-linux-gnu` and mirrors `jllm_cpu_arm.inc` line by line, the `sdot` asm is a single instruction; but no test has executed it. Q2_K has no NEON kernel (scalar fallback). The quantizer is scalar on AArch64.
- The float kernels compile for AArch64 but the 8-lane model was only measured on x86. The float quantized path uses the formats crate's *scalar* decoders (0.3 - 2.8 GB/s): decode-time prefill tiles would profit from SIMD decoders (a later optimization; the int8 path is unaffected).
- The seven new x86 kernels and Q2_K are correct (bit-exact against the scalar level with unit scales, 3e-5 with random ones) but untuned (§5.8); no per-type unrolling or prefetch.
- `candle-core` as a second oracle (docs/30 C2) was not used: the oracles are the Java classes, the `gguf` decoders through `jllm-formats`, and exact integer arithmetic.
- Not ported: `int8Faster` / `batchRows` probes (§5.7), the K-quant `permute` path, `Q6KKernels.dot` / `Q2KKernels.dot` as separate float kernels (the generic decode-then-dot replaces them), `GgufKernels` dequantization into the Java permuted layout, `MoeExperts` / `PagedKernels` (later packages), core pinning (`core_affinity`).
- `Level::set_active` is a process-wide setting meant for tools; `CpuMatmul::with_level` takes the level explicitly.
- `jllm-kv` / `jllm-model` were removed from this crate's `Cargo.toml` (the kernels do not need them and the packages that do will add them back).
- `cargo build --workspace` currently fails in `jllm-engine` (`mod sampling` file not yet written by its package); `jllm-cpu` and its dependencies build.
