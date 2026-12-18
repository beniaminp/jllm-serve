# 43. Hardware parity and tuning on Apple Silicon (X8)

This chapter covers work package **X8** of
[docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages): running the Rust port on a real
Apple Silicon Metal GPU, comparing it with the CPU backend and the Java hardware checks, keeping the exactness
md5 of [docs/11](../../docs/11-performance.md), and measuring Qwen3-0.6B prefill/decode throughput against the
Java numbers. The Java specification is [docs/08](../../docs/08-metal-backend.md),
[docs/11](../../docs/11-performance.md), [docs/28](../../docs/28-best-settings.md) and the hardware test
programs `metal/GgufMetalReal`, `metal/GgufMetalCheck`, `MetalParamsTest`, `GgufGreedy`, `AudioBench` and
`DiffusionTest`. The Rust chapters for the pieces used here are [07](07-metal-device.md) (device seam and
emulator), [23](23-metal-backend.md) (`MetalBackend` / KV caches), [28](28-vision-metal.md) (`ClipMetal`),
[36](36-metal-families.md) (MLA, MoE, Mamba, hybrids, Qwen3-Next), [16](16-cpu-backend.md) (CPU backend),
[26](26-whisper-metal.md) (Whisper on Metal) and [33](33-metal-ops.md) (diffusion Metal ops). Rules:
[AGENTS.md](../AGENTS.md).

## 43.1 In plain words

🧸 Up to X8 the Metal code had been exercised behind the **practice kitchen** — the CPU emulator, which runs the
same recipes on ordinary RAM. X8 turns on the **real stove**: an Apple M1 Pro GPU. Two things can go wrong there
that the practice kitchen cannot show: a kernel can be dispatched with no command buffer open (the emulator does not
care, real Metal silently does nothing or aborts), and a shader name or a compiler define that the emulator's
transpiler always adds must be asked for explicitly on the Mac. Both turned out to be real, and both were small to
fix once the GPU tests pointed at them.

The second job is speed. The Metal backend is the same shader source as Java, so first the numbers should be close.
The CPU backend had one genuine performance hole on ARM: its 4 × 4 float prefill tile used twice as many NEON
registers as the M1 has, so the compiler spilled the accumulators and CPU prefill ran about 5–8× slower than Java.
Changing only the tile shape (two tokens at a time instead of four, with eight accumulators instead of sixteen)
made the CPU prefill match Java again, and the summation order — and therefore the exactness md5 — did not change.

## 43.2 The machine and the matrix

📐 Measured on the Mac in this worktree:

| item | value |
|---|---|
| machine | `Apple M1 Pro`, 10 CPU cores (8 performance + 2 efficiency), 16-core GPU, 32 GB unified memory |
| OS / Rust / Java | Darwin 27.2.0 arm64, `rustc 1.97.0`, Java 26.0.2 (used only as the Java oracle) |
| model | `Qwen/Qwen3-0.6B` (28 layers, dim 1024, 16 q / 8 kv heads, head_dim 128, vocab 151936), Q4_0 cache |
| second model | `unsloth/Qwen3-0.6B-GGUF` `Qwen3-0.6B-Q4_0.gguf` (Q4_0 + Q4_1 + Q6_K in place) |
| contention | machine shared with other agents and macOS Spotlight (`mds`): load average was 6–42 during the runs; every benchmark table notes the load and the numbers are from the quietest window (load ≈ 12) unless stated |

Large files were downloaded once into the git-ignored `rust/fixtures/cache/` (never committed):

```sh
mkdir -p rust/fixtures/cache/Qwen_Qwen3-0.6B rust/fixtures/cache/Qwen3-0.6B-GGUF
# the four metadata files are symlinked read-only from the main checkout's models/Qwen_Qwen3-0.6B:
for f in config.json generation_config.json tokenizer.json tokenizer_config.json; do
  ln -sf /Users/beniaminp/IdeaProjects/jllm-serve/models/Qwen_Qwen3-0.6B/$f \
         rust/fixtures/cache/Qwen_Qwen3-0.6B/$f
done
curl -sSL -o rust/fixtures/cache/Qwen_Qwen3-0.6B/model.safetensors \
  https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/model.safetensors      # 1.4 GB
curl -sSL -o rust/fixtures/cache/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf \
  https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf   # 364 MB
```

The first Rust load converts the safetensors checkpoint into the byte-compatible `jllm-q4_0.bin` cache (452 MB,
about 1 s on this machine); later loads map it directly. The committed tiny fixtures need no downloads.

**Hardware/backend matrix.** ✅ = run and checked on the real Apple M1 Pro GPU in this package, ⚪ = checked on
the emulator only or skipped when the fixture/tool is absent:

| area | fixture / model | hardware Metal | CPU | Java oracle | result |
|---|---|---|---|---|---|
| dense GQA decoder | `tiny-qwen3-{q8_0,q4_0,f16,bf16,q4_1,q5_0,q5_1}.gguf` | ✅ | ✅ | numpy/Java golden | 7 formats × 3 prompts, greedy ids exact; max logit diff vs golden ≤ 3.82e-6, vs CPU ≤ 6.20e-6 |
| GGUF block kernels (all writers) | `src/test/resources/gguf/*` (Q4_0, Q8_0, Q4_K, Q5_K, Q4_1, Q5_0, Q5_1, Q3_K, IQ4_NL, IQ4_XS, MXFP4, F16, BF16, mixed matmul3) | ✅ | double reference | `GgufMetalCheck` | `gguf_metal_check` 2/2 tests, all 13 formats + mixed, 0.19 s under the script |
| `GgufMetalReal` | `tiny-qwen3-*.gguf` (44 tensor×n products) and real Qwen3-0.6B GGUF (282 products) | ✅ | double reference | `metal/GgufMetalReal` | 0 differ on both; tiny covers Q8_0/Q4_0/BF16/Q4_1/Q5_0/Q5_1 (F16 skipped as Java's type-id filter does), the real file also exercises Q4_1/Q6_K tensors in place |
| dense decode kernels | synthetic Q8_0/Q4_0 | ✅ | scalar/f64 reference | — | `emu_kernels` with `JLLM_METAL_TEST_DEVICE=hardware`: 8/8 |
| vision kernels | synthetic `vision.metal` layouts | ✅ | f64 reference | `VisionTest` | `emu_vision` hardware: 2/2 |
| `ClipMetal` | tiny Qwen2.5-VL / Qwen3-VL `mmproj` | ✅ | `ClipCpu` | Java tolerance 2% | embd 3.780e-3 / 3.192e-3, deepstack 4.422e-3; 6/6 tests |
| diffusion Metal ops | tiny SD / SDXL fixtures | ✅ | `CpuOps` / diffusers refs | `DiffusionTest` | `diffusion` metal tests 4/4 (f32≤3e-5 relative, f16≤1.5e-2) |
| Whisper on Metal | `fixtures/media/whisper-tiny` + `src/test/resources/audio/tiny-whisper` | ✅ | `WhisperCpu` | transformers / `AudioTest` | `whisper_metal` 3 passed, 1 timing test ignored; tolerances 2e-3 exact / 2.5e-3 half encoder / 5e-3 GPU decoder |
| MLA + MoE (DeepSeek-V3) | `tiny-deepseek_v3.gguf` | ✅ | `CpuModel` (separate C6b tests) | Java emulator golden | greedy `[86, 502, 467, 109]`; f16 latent cache diff 0.0100, q8 diff 0.2964, same argmax; CPU-expert split (1 cold expert) same ids |
| Mamba | `tiny-mamba.gguf` | ✅ | `MambaCpuBackend` | Java emulator golden | greedy `[389, 389, 892, 269]` |
| hybrids | `tiny-granite4.gguf`, `tiny-metal-jamba.gguf`, `tiny-nemotronh.gguf` | ✅ | hybrid CPU C7 tests | Java emulator golden | `[42,42,42,42]`, `[806,811,197,108]`, `[576,566,582,452]` |
| Qwen3-Next / Qwen3.5 | `tiny-qwen3nextmoe.gguf`, `tiny-qwen35moe.gguf`, `tiny-metal-qwen35-mtp.gguf` | ✅ | `Qwen3NextCpuBackend` | Java emulator golden | `[92, 49, 78, 45]` for both MoE files; MTP greedy `[24, 24, 55, 85, 35]` |
| NEON int8 / float CPU kernels | tiny + Qwen3-0.6B fixtures | — | ✅ (hardware CPU) | Java 21 fixtures | `jllm-cpu` 25 `dense_golden` + 2 `dense_families` + 24 unit tests pass; `dot4x4` bit-equal to `dot4` |
| exactness gate | `Qwen/Qwen3-0.6B` Q4_0 | ✅ | ✅ | `wip/README.md` md5 | both `79472f690f73bd28598d5d7fb5dee1a4` |

The **hardware-only** checks live in `crates/jllm-metal/tests/hardware_parity.rs` (5 tests: dense, families,
MoE/caches, `GgufMetalReal` on tiny GGUFs, Q8/Q4 kernel paths). They use
`OpenOptions { emulator: Some(false), lib: None }` explicitly, print `SKIP: no Metal GPU on this machine` on a
non-Mac host, and do not require the emulator library. The existing emulator suites stay the default on non-Mac
hosts and accept `JLLM_METAL_TEST_DEVICE=hardware` to run their kernel bodies on the GPU as well; every one of
those tests calls `MetalKernels::begin()` / `commit_and_wait()` now, which the emulator never needed.

## 43.3 Commands and checks

📐 Everything runs from the worktree's `rust/` directory with Rust 1.97:

```sh
export PATH="$HOME/.cargo/bin:$PATH"
export JLLM_CONFIG=/dev/null

# release binaries
cargo build --release -p jllm-cli -p xtask

# one-shot hardware validation (correctness → exactness → throughput)
scripts/mac-validate-rust.sh --skip-build
```

`scripts/mac-validate-rust.sh` is new and separate from the Java `scripts/mac-validate.sh` (which is unchanged).
With `--skip-build` it runs:

1. `cargo test -p jllm-metal --test params` — 6 layout/constant tests (no GPU needed).
2. `cargo test -p jllm-metal --test hardware_parity -- --test-threads=1 --nocapture` — 5 hardware tests.
3. `JLLM_METAL_TEST_DEVICE=hardware cargo test -p jllm-metal --test emu_kernels --test gguf_metal_check --test emu_vision -- --test-threads=1` — 8 + 2 + 2 tests.
4. `cargo test -p jllm-media --test vision_metal`, `--test diffusion metal_`, `--test whisper_metal` — 6 + 4 + 3 tests (1 ignored timing test).
5. `./target/release/xtask metal-real` on `tiny-qwen3-q8_0.gguf` and `tiny-qwen3-q4_0.gguf`.
6. The exactness gate on `Qwen/Qwen3-0.6B` and the benchmark table (below).

Individual commands for the new tool:

```sh
# port of metal/GgufMetalReal.java: every 2-D quantized tensor of a GGUF on the real GPU, n = 1 and n = 9
./target/release/xtask metal-real fixtures/golden/tiny/tiny-qwen3-q8_0.gguf
#   22 tensor products compared, 0 differ
./target/release/xtask metal-real fixtures/cache/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q4_0.gguf
#   282 tensor products compared, 0 differ
```

`metal-real` maps the same GGUF names to the canonical model tensor names as Java (`blk.N.attn_q.weight` →
`model.layers.N.self_attn.q_proj.weight`, etc.), checks the `n = 1` and `n = 9` matmul paths against the
double-precision product of `QTensor::dequantize_row`, and fails on a relative error above `1e-4` of `Σ|w·x|`.
The input vector comes from a small deterministic LCG (the same uniform distribution, not Java's exact
`Random(3)` stream; the comparison is against the dequantized weights, not a cross-engine vector, so the exact
stream is immaterial).

### 43.3.1 Hardware Metal tuner choices on this M1 Pro

The first Qwen3-0.6B load on the hardware printed (same decisions as Java's cache for the same shader/device):

```text
Metal decode attention: on (decode attention agrees, max diff 3.0e-08, 0.101 vs 0.220 ms (2048 keys), 0.044 vs 0.053 ms (400 keys))
Metal kernels: head 128/8 (attention_g1_d128), flash prefill on [flash prefill attention_fa: agrees, max diff 1.5e-07, 4.67 vs 8.31 ms; flash prefill attention_fb: agrees, max diff 1.4e-07, 5.21 vs 8.31 ms; flash decode: agrees, max diff 1.5e-08, 0.43 vs 0.47 ms; [attention_fa]], flash decode on, decode attention on (...)
Metal prefill matmuls: half-weight MMA for 0 of 4 shapes (...)
```

The half-weight `*_hmma` forms are slower on this M1 Pro for these shapes (for example `Matmul3 Q8_0G 256×64:
0.126 vs 0.093 ms`), so the tuner keeps the exact f32 form, exactly as on the Java side. The Qwen3-0.6B GGUF
Q4_0 file's in-place `Q4_0G` shapes likewise keep f32 (`0 of 5 shapes`). This also means the measured Metal
prefill uses the exact f32 `*_mma` path, not a half-rounded shortcut.

## 43.4 The exactness gate

📐 This is the gate of [`wip/README.md`](../../wip/README.md) (Java command with `--backend cpu` and
`--backend metal`). The Rust equivalent uses the same prompt and settings and the same extraction
(`grep -v WARNING | tail -2 | head -1 | md5`, which hashes the output text line with its trailing newline):

```sh
cd rust
export PATH="$HOME/.cargo/bin:$PATH" JLLM_CONFIG=/dev/null

./target/release/jllm run --model Qwen/Qwen3-0.6B --dir fixtures/cache \
  --backend cpu --backend.cpu.int8-activations false --ctx 512 \
  --prompt "Write a haiku about Java and explain it in two sentences." \
  --temp 0 --max-tokens 40 2>&1 | grep -v WARNING | tail -2 | head -1 | md5

./target/release/jllm run --model Qwen/Qwen3-0.6B --dir fixtures/cache \
  --backend metal --backend.cpu.int8-activations false --ctx 512 \
  --prompt "Write a haiku about Java and explain it in two sentences." \
  --temp 0 --max-tokens 40 2>&1 | grep -v WARNING | tail -2 | head -1 | md5
```

| backend | prompt tokens | output | md5 |
|---|---|---|---|
| CPU, int8 activations off | 25 | `Java is a powerful and versatile programming language that has become a cornerstone of modern software development. It is known for its simplicity, scalability, and ease of learning, making it a favorite among developers worldwide.` | `79472f690f73bd28598d5d7fb5dee1a4` |
| Metal (Apple M1 Pro) | 25 | same bytes | `79472f690f73bd28598d5d7fb5dee1a4` |

Both match the Java gate value `79472f690f73bd28598d5d7fb5dee1a4` exactly. The Metal run's stats line was
`prefill 105 ms, 40 generated in 328 ms = 122.0 tok/s` (load average ≈ 18) and the CPU run after the NEON tile
fix `prefill 330 ms, 40 generated in 2560 ms = 15.6 tok/s` (`--max-tokens 40` includes the first token and the
CPU decode here is the float path because the gate explicitly turns int8 activations off). The CPU output
also matches the Metal output byte-for-byte, not just in the md5.

## 43.5 Throughput on Qwen3-0.6B

📐 All runs are release builds, `--temp 0 --bench.rounds 3 --engine.speculative off`, the standard bench
prompt (413 tokens, 128 generated unless the model stops early), median of 3. The machine was shared and
Spotlight was still indexing for much of the session, so **absolute numbers are lower than the quiet-machine
tables of [docs/11](../../docs/11-performance.md)**; the same-machine Java rows are the meaningful comparison.
The Rust table below is from `scripts/mac-validate-rust.sh --skip-build` at load average 12.0–12.4:

| configuration | prefill tok/s | decode tok/s | load |
|---|---|---|---|
| Rust Metal, defaults (f32 KV, batch 256) | 1928.8 | 130.5 | 12.0 |
| Rust Metal, f16 KV | 2023.5 | 140.4 | 12.0 |
| Rust Metal, q8 KV (rotated keys default) | 1957.9 | 133.7 | 12.0 |
| Rust CPU, int8 activations (10 threads) | 337.7 | 103.5 | 12.0 |
| Rust CPU, float activations (10 threads) | 332.3 | 14.6 | 12.0 |
| Rust Metal, GGUF Q4_0 in place (413 tok / 128 generated) | 1786.6–1819.6 | 133.5–137.3 | 12.2 |
| Rust CPU, GGUF Q4_0 int8 (413 tok / 128 generated) | 280.4–372.6 | 72.1–84.6 | 27 |

Same-machine Java 26 baseline, started sequentially with the main checkout's already-compiled classes and
native libraries (same cache directory, no recompilation; `JLLM_CONFIG=/dev/null`):

```sh
/Users/beniaminp/.sdkman/candidates/java/26.0.2-amzn/bin/java \
  --add-modules jdk.incubator.vector --enable-native-access=ALL-UNNAMED -Xmx4g \
  -Djllm.cpu.nativeLib=/Users/beniaminp/IdeaProjects/jllm-serve/target/native/libjllm_cpu.dylib \
  -Djllm.metal.lib=/Users/beniaminp/IdeaProjects/jllm-serve/target/native/libjllm_metal.dylib \
  -cp /Users/beniaminp/IdeaProjects/jllm-serve/target/classes:/Users/beniaminp/IdeaProjects/jllm-serve/target/test-classes \
  org.robomiri.jllm.Main bench --model Qwen/Qwen3-0.6B \
  --dir /Users/beniaminp/IdeaProjects/jllm-serve-ports/x8/rust/fixtures/cache \
  --backend metal --temp 0 --bench.rounds 3 --engine.speculative off
# same with --backend cpu
```

| Java 26 configuration | prefill tok/s | decode tok/s | generated | load |
|---|---|---|---|---|
| Java Metal, defaults | 1800.8–1928.2 | 125.0–133.5 | 91 | ~6–23 |
| Java CPU, int8 activations | 315.9–329.8 | 87.6–102.4 | 93 | ~23–25 |

Rust is therefore **at or slightly above Java on the same machine** in every row: Metal prefill 1801–1928 vs
1929, Metal decode 125–133 vs 130 (and f16/q8 KV 134–140); CPU int8 prefill 316–330 vs 338, decode 88–102 vs
103. The Java and Rust decode counts differ on the bench prompt (91 vs 128) because the Java and Rust chat-template /
stop-token paths end the repeated-sentence output at different points; the tok/s are computed over each engine's
own generated count, so the rates are comparable.

Reference quiet-machine Java numbers from [docs/11 §11.1](../../docs/11-performance.md): Qwen3-0.6B Metal
~2100 prefill / ~143 decode; CPU int8 ~275 / ~51; CPU float ~237 / ~13. Rust is in the same range once the
contention is accounted for (f16 Metal prefill 2024, CPU int8 decode 103 and float decode 14.6 on a loaded
machine). No tok/s row is claimed as a quiet-machine figure; a rerun on an idle Mac is the remaining check.

### 43.5.1 CPU prefill before the tune

Before the NEON tile fix the same CPU bench (load average 20–30) gave Rust int8 prefill **37–58 tok/s** and
float prefill **57–58 tok/s**, versus Java's 316–330 tok/s on the same load — a 5–8× gap with no encoding or
I/O explanation. The cause was in `crates/jllm-cpu/src/vector.rs`: the portable 4 × 4 tile keeps sixteen
8-lane accumulators (32 NEON registers on AArch64, which has 32 total) plus weights and activations, so LLVM
spilled every accumulator to the stack. The fix (`dot4x2_neon`, used only on `target_arch = "aarch64"`) keeps
four rows × two tokens = eight 8-lane accumulators in 16 registers, split into low/high 4-lane `float32x4`
vectors with the same `vfmaq_f32` sequence and the same `lane_sum8` butterfly. Each output's accumulation order
is identical to `dot4`/`dot4x4`; a new unit test (`dot4x4_matches_dot4_bit_for_bit`) checks the bits for both
`acc = false` and `acc = true`, and the exactness md5 above stayed `79472f690f73bd28598d5d7fb5dee1a4` before and
after. After the fix CPU prefill is 332–338 tok/s (matching Java's 316–330), with no change to the Metal
numbers.

### 43.5.2 Post-merge rerun (2026-12-18, final `main`)

After C8 and the Metal gap fixes were merged, the same commands were rerun on the shared machine (load average
5–10; Qwen3-0.6B Q4_0 cache under `rust/fixtures/cache`, release binary built from final `main`, Java 26 classes
and native libraries from the main checkout, `--temp 0 --bench.rounds 3 --engine.speculative off`). Exactness
md5 matched on CPU and Metal (`79472f690f73bd28598d5d7fb5dee1a4`).

| Metal configuration (median of 3) | Rust prefill tok/s | Rust decode tok/s | Java prefill tok/s | Java decode tok/s |
|---|---:|---:|---:|---:|
| defaults (f32 KV) | 1930.3 | 117.1 | 1922.9 | 129.3 |
| f16 KV | 2020.2 | 125.0 | 2010.0 | 137.9 |
| q8 KV (rotated keys) | 1966.1 | 119.7 | 1954.7 | 135.5 |

The paired default row was repeated twice (load 5.4–5.9): Rust 1930/117 and 1926/117 against Java 1923/129 and
1927/129. Prefill is equal; Java's Metal decode measured about 9–12 % faster in this shared-load window than the
Rust binary, unlike the earlier X8 window where Rust measured at parity or slightly ahead (130 vs 125–133).
The CPU table from the same final tree (`scripts/cpu-validate-rust.sh --skip-build --skip-micro`, load 6.8–12.1)
is in [46 §46.5](46-cpu-performance.md): Rust int8/f32 389.4 prefill and 110.2 decode tok/s vs Java 323.5 / 104.0;
f16 377.6/102.8 vs 322.5/98.0; q8 331.4/111.6 vs 297.3/104.7; q4 285.0/74.1 vs 250.1/62.8; float/f32 387.4/60.7
vs 327.0/18.8; GGUF Q4_0 int8 386.6/109.0 vs 350.1/98.8. CPU is consistently ahead (≈ 5–18 % decode, ≈ 9–22 %
prefill) on this machine; the shared load and absence of a quiet machine remain caveats.

### 43.5.3 BatchGroup lone-member pipe fix (2026-12-18, after the rerun)

The Metal decode gap in §43.5.2 was the `BatchGroup` member path: `SlotBackend::Member` returned `None` from
`greedy_pipe`, so the engine took the plain one-token loop (a per-step `Step` allocation, 600 KB logits copy and no
GPU run-ahead) instead of Java's `Member.greedyPipe` delegation when the member is alone (`BatchGroup.java` line 766).
The fix adds slot-less pipe state to `Model` (`greedy_pipe_state` / `_submit` / `_next` / `_pending` / `_drain`),
implements it for `MetalBackend` by reusing the `MetalPipe` state, and makes `SlotBackend::greedy_pipe` return a
`MemberGreedyPipe` when `members.len() == 1` (and `None` with more than one, as Java). Same-machine Qwen3-0.6B
commands (`--backend metal --temp 0 --bench.max-tokens 40 --bench.rounds 2 --engine.speculative off`, load 5–6):

| binary / configuration | prefill tok/s | decode tok/s |
|---|---:|---:|
| Rust before fix, f32 KV | 1930.9 | 120.0 |
| Rust final, f32 KV | 1912.5 | 131.5 |
| Java 26, f32 KV | 1923.4 | 129.2 |
| Rust final, f16 KV | 2013.4 | 136.4 |
| Java 26, f16 KV | 2007.8 | 134.5 |
| Rust final, q8 KV | 1966.8 | 133.8 |
| Java 26, q8 KV | 1901.2 | 133.1 |
| Rust final CPU int8, f32 KV | 389.6 | 110.9 |
| Java 26 CPU int8, f32 KV | 325.6 | 104.3 |

The final rows are medians of 3 rounds (`--bench.rounds 3`) at load 5.9–6.7 on the merged tree; a `run` with the
25-token prompt and 40 tokens improved from 129.2 to 145.7 tok/s (Java 141–148). The single-slot batched decode path
still uses the `BatchGroup` (mixed scheduler and multi-slot paths are unchanged); CPU dense models keep their older
borrowed pipe and are already ahead of Java on the same machine (§43.5.2 / chapter 46). Regression test:
`jllm-engine/tests/batch_group.rs::a_lone_member_gets_the_inner_greedy_pipe`.

## 43.6 Bugs and harness gaps found on real hardware

These are the concrete things the emulator could not catch, and what changed:

1. **Emulator-only kernel tests dispatched without `begin()`.** `rmsnorm_rows`, `matmul_q8_q4_all_paths`,
   `matmul3_and_swiglu`, `rope_kv_put_argmax`, `attention_dec_and_attention_t` and the `emu_vision` tests
   called writers and then `commit_and_wait()` without opening a command buffer. On `EmuDevice` every dispatch
   runs immediately, so this passed. On `MetalDevice` the encoder is `nil`: messages to it are silently dropped
   (the test reads zeros), and `jm_commit_wait` then raises an Objective-C `NSInvalidArgumentException`
   (`-[__NSArrayM insertObject:atIndex:]: object cannot be nil`) instead of returning an error. The tests now
   call `begin()` and `commit_and_wait()` around every recorded group; both emulator and hardware paths work.
2. **`JLLM_ATTN_GROUPS` was never compiled when `MetalOptions::attn_group > 1`.** Java's `MetalBackend.open`
   passes `"#define JLLM_ATTN_GROUPS 1\n"` to `Metal.create` when a grouped kernel is requested; the Rust
   backend called `Metal::create_kernels` with no defines, so `attention_g2/g4/g8_*` would fail with
   `kernel 'attention_g2_d64' not found` on hardware (the emulator transpiler always added the define). The
   backend now decides the same `grouped` flag from the layer shapes and `opts.attn_group`, and the kernel test
   harness compiles the define too.
3. **CPU prefill tile register spill** described in §43.5.1: 37–58 → 332–338 tok/s prefill, bit-exact.
4. **`AudioBench` Rust example still refused `metal`.** `crates/jllm-media/examples/audio_bench.rs` had an
   `if backend == "metal" { fail("Whisper on Metal (A6) — WP A6") }` stub left from R1 even though A6 had
   landed. It now goes through `WhisperModel::load(dir, backend, threads, 0, decoder)` and uses the model's
   transcriber, so `audio_bench stt <dir> <wav> metal [decoder] [reps]` exercises the same CPU/Metal selection
   as the Java `AudioBench`.
5. **A stale loader test assumed Metal was still unported.** `crates/jllm-engine/tests/loader.rs`
   `unsupported_features_return_clear_errors` called `ModelLoader::load(... --backend metal).err().unwrap()` and
   expected `WP X3`. On this Mac, where Metal is available and works, the load succeeds and the test panicked;
   it now expects a successful load when `jllm_metal::metal::available` is true and accepts the old error on
   hosts without Metal.

### 43.6.1 Final workspace checks on the M1 Pro

```sh
cargo build --workspace --all-targets      # success
cargo test --workspace                     # 117 suites, 964 passed, 0 failed, 6 ignored (incl. the
                                           #   hardware_parity 5/5, params 6/6, media hardware tests)
cargo clippy -p jllm-metal -p jllm-cli -p jllm-cpu -p jllm-media -p jllm-engine -p xtask --all-targets
                                           # no warnings in the changed or new files (pre-existing warnings in
                                           #   moe_split.rs, family_smoke.rs, fmt.rs, gguf_profile.rs remain)
```

The emulator library was not needed for these runs (the emulator suites print their `SKIP: libjllm_metal_emu not
found ...` and pass); `scripts/build-metal-emu.sh` remains the way to run them on a host without a Mac GPU.

### 43.6.2 Completion round for X2/X3/X4/X6/X8 on the M1 Pro

The remaining Metal backend gaps were closed and checked on both the emulator and the real Apple M1 Pro GPU:

* **Gemma 4 per-layer head shapes**: the synthetic `tiny-gemma4` fixture (local 64-wide / full 32-wide) and a widened
  d512 full-layer variant agree with CPU in f32 / f16 / q8 (emulator `9.4e-6` f32, `3.0e-3` f16, `8.0e-6` q8; hardware
  `6.7e-6` per-layer, `6.0e-6` d512); q4 falls back to q8 with Java's note.
* **Sparse decode attention**: Metal paged caches with `KvSparse` select the same blocks as CPU (`[[0, 2, 3], [0, 2, 3]]`),
  logits agree (`1.9e-6` emulator, `2.4e-6` hardware), saved/loaded caches recompute summaries and select identically.
  Flat and q4 caches keep dense attention with Java's note.
* **Deepstack**: `MetalBackend::forward_embeds` with Qwen3-VL deepstack features matches CPU on the emulator and
  hardware (`7.15e-7` plain, `5.96e-7` with deepstack, scale `3.51`).
* **Live planner / experts**: `rebalance_experts` moved 2 layers on the emulator from usage statistics; on hardware
  `replace_experts` moved 2 layers to the CPU and `rebalance_experts` moved them back, restoring replayability and
  replaying recorded decode steps; `memory_tick` grew a paged hot cap from 3 to 5 blocks on the emulator and
  `memory_report` lists device components, experts, KV and plan history on both.
* **Exactness**: the Qwen3-0.6B `model.safetensors` / GGUF cache used by `scripts/mac-validate-rust.sh` is not present
  in this worktree or the read-only reference checkout, so the `79472f690f73bd28598d5d7fb5dee1a4` gate was not rerun;
  no CPU exactness code or kernels changed.

## 43.7 Differences from Java and why

| Java | Rust | Why / effect |
|---|---|---|
| `MetalParamsTest` checks `KernelParams` + constants against `kernels.metal` | `jllm-metal/tests/params.rs` (6 tests) also checks field names, vision and audio structs | stronger check; still no GPU needed and 6/6 pass on this Mac |
| `metal/GgufMetalCheck` uses the real GPU when `jllm.metal.lib` is found | `gguf_metal_check.rs` defaults to the emulator and takes `JLLM_METAL_TEST_DEVICE=hardware` for the real GPU | emulator tests remain deterministic on Linux; the same test body covers all 13 formats on hardware |
| `metal/GgufMetalReal` reads `Random(3)` | `xtask metal-real` uses a deterministic LCG for the input vectors | the comparison is against the dequantized weights, so the random stream does not affect the check; output line and tolerance are Java's |
| Java tests open a new `Metal`/`MetalKernels` per backend; tests call `begin`/`commitAndWait` around dispatches | Rust tests share one device per test and now also call `begin`/`commit_and_wait`; `hardware_parity` uses `OpenOptions { emulator: Some(false) }` explicitly | real `MetalDevice` requires an open encoder; emulator ignores it, which is why the gap existed |
| Java's CPU tile uses 4-lane NEON accumulators | Rust keeps the fixed 8-lane float model on every CPU; AArch64 `dot4x2_neon` splits the lanes into two 4-lane registers in a 4 × 2 tile | same bits as the portable Rust kernel (and the same exactness md5 as Java); avoids the 32-register spill, CPU prefill now matches Java |
| `scripts/mac-validate.sh` validates the Java build | `scripts/mac-validate-rust.sh` validates the Rust build separately (same machine report style) | Java script untouched; no breakage of the Java gates |
| `-Djllm.metal.attnGroup` system property | `MetalOptions.attn_group` (the settings layer does not yet expose a `jllm.metal.*` property mapping; the option is used by direct callers/tests) | grouped kernels now compile when the option is set; default remains G = 1 |
| Java `WhisperModel` / `AudioBench` | `audio_bench` example now selects CPU/Metal through `WhisperModel::load` | same selection rules as the server path; timing-only test remains ignored |

## 43.8 What is left or uncertain

- **Quiet-machine rerun.** The machine was shared (load averages 6–42, Spotlight indexing the downloaded
  models). Every measured table carries its load; the exactness gate and relative ordering are solid, but the
  absolute tok/s should be re-measured on an idle Mac before being quoted as the final hardware number. The
  scripts make that one command.
- **Only Qwen3-0.6B was benchmarked where its weights were present in the reference checkout.** The 30B-A3B MoE
  model, Qwen3.5-27B MTP, Gemma 4 12B and other `docs/11` rows were not present as weights and have no Rust tok/s
  measurement here. `qwen35` MTP was checked for correctness on the hardware tiny fixture (greedy ids), but its state
  save/rollback and MTP `mtp_ready` contract were not re-run on hardware in this package (emulator tests cover them).
- **No llama.cpp comparison** was run (no `llama-bench` comparison in this package); the Rust Metal backend
  uses the same shader source and tuner choices as Java, which is the intended baseline.
- **MTP / families on hardware** are covered by the tiny greedy checks (DeepSeek MLA+MoE, Mamba, Granite 4,
  Jamba, Nemotron-H, Qwen3-Next, Qwen3.5, MTP ids), plus DeepSeek f16/q8 caches, one CPU-expert split, the Gemma 4
  per-layer / d512 shapes, sparse decode selection parity, Qwen3-VL deepstack forward embeds and live expert
  re-placement; the remaining family state-save / rollback / copy paths stay emulator-tested.
- **Real Gemma 4 12B** is now exercised (§43.6.3: CPU NEON and Metal real-Metal run; CPU = Java text, ids and
  tok/s parity). Real **Qwen3-VL**, Gemma 4 with ctx > 1024 (sliding window), and the Qwen3-0.6B exactness md5
  checkpoint remain external-fixture checks; only tiny fixtures cover the vision and Qwen3 models here.
- **Vision SigLIP / Gemma 3 / Idefics3** still have no tiny fixture (chapter 28); **Whisper real `small`**
  weights are not in the checkout (only configs/tokenizers), so the hardware Whisper check is the tiny
  checkpoint. **Diffusion** hardware checks are the tiny SD/SDXL stage tests, not a full image pipeline
  benchmark. Real-model diffusion/Wan and live media timing are not measured.
- **Optional `objc2-metal` move** was not attempted; the Objective-C shim from the Java tree still builds with
  `cc` and works on macOS. `scripts/mac-validate.sh` (`--rust` flag) was not added; the separate
  `scripts/mac-validate-rust.sh` is the Rust harness.
- **CI wiring**: the hardware tests skip cleanly on non-Mac hosts, but there is still no Apple Silicon CI
  runner wired to `scripts/mac-validate-rust.sh`.
