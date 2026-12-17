# 7. Metal device: the `jm_*` seam, the kernel writers and the emulator tests

The crate `jllm-metal` is the Rust twin of `metal/Metal.java`, `MetalConstants`, `Params`, `KernelParams`, `MetalMemory`,
`MetalKernels`, `DecodeProgram` and `MetalTuner` — work packages X1, X2, X5, X7 and the backend parts of X3/X6 (chapter
[23](23-metal-backend.md)) of
[docs/30 §30.9.4](../../docs/30-rust-rewrite.md). The shader math is not repeated here: see
[docs/08](../../docs/08-metal-backend.md) (kernels, decode replay §8.22, concurrent encoder §8.28) and
[docs/18](../../docs/18-metal-emulator.md) (the emulator). Rules: [AGENTS.md](../AGENTS.md).

## 7.1 In plain words

🧸 The GPU is a kitchen far away with a small order window of 22 slots ("make a buffer", "cook this kernel", "start", "wait").
The Java engine shouted orders through that window. The Rust engine uses the same window, but behind it there are two kitchens:
the real one (a Mac's GPU) and a slow practice kitchen on this Linux box that cooks the same recipes on the CPU. Everything
in front of the window — packing the order slips, deciding how many cooks per dish, recording a whole day of orders to replay
tomorrow — is the same code for both, so a bug found in the practice kitchen is a real bug.

## 7.2 The pieces

| Rust | Java | What it holds |
|---|---|---|
| `device.rs` | the FFM bindings of `Metal.java` | `trait GpuDevice` (the 22 `jm_*` calls), `JMCmd` (`#[repr(C)]`, 384 bytes, const-asserted, offsets asserted), `MetalError` |
| `emu.rs` | — | `EmuDevice`: `libjllm_metal_emu.so` loaded with `libloading`; optional symbols are `Option`; `emu_lock()`; library search |
| `macos.rs` | `jllm_metal.m` | `MetalDevice` (`cfg(target_os = "macos")`), **unverified**; `build.rs` compiles the `.m` with `cc`, `-fobjc-arc`, links Metal + Foundation |
| `metal.rs` | `Metal.java` | `Metal`, `Buffer`, `OpenOptions`: buffers, pipeline cache, `wrap_range` with page-offset carry, counters, `source_hash` (Java's `String.hashCode`) |
| `shader.rs` | resource loading in `Metal.create` | `include_str!` of `kernels.metal`, `vision.metal`, `diffusion.metal`, `audio.metal` (the Java files, not copies); `with_defines` = `defines + "#line 1\n" + src` |
| `constants.rs`, `params.rs` | `MetalConstants`, `KernelParams`, `Params` | the 23 mirrored constants; 43 `#[repr(C)]` parameter structs from one macro |
| `program.rs` | `DecodeProgram` | `Vec<JMCmd>` + patches `value = base + coeff * var` on a parameter word or a binding offset |
| `kernels.rs`, `kernels/writers.rs` | `MetalKernels` | config, binding, dispatch, record / replay, concurrent groups, then one writer per kernel (~70) |
| `tuner.rs` | `MetalTuner` | `Tuner`: the start-up self-check (decode attention, flash prefill and decoding, decode threads), the half-weight prefill choice (`prefill_matmuls`, X5) with the Java cache file; `Tuner::established()` = the established kernels. Chapters [17](17-metal-planner.md) and [23](23-metal-backend.md) |
| `memory.rs`, `planner.rs`, `expert_placement.rs`, `governor.rs`, `ledger.rs`, `java.rs` | `MetalMemory`, `MemoryPlanner`, `ExpertPlacement`, `MemoryGovernor`, `DeviceLedger` | working set (once per process, or `JLLM_METAL_WORKING_SET_GB`); the budget planner, expert placement, plan governor, device ledger; Java's hash, `Random` and `Properties` semantics. Chapter [17](17-metal-planner.md) |

## 7.3 How it works

**Parameter structs.** Every field of every kernel struct is a 4-byte `int` or `float`, so a struct is a flat `#[repr(C)]`
value. The macro in `params.rs` generates it, asserts at compile time that `size_of == 4 * fields` (no padding) and
`<= 64` (it fits a `JMCmd`), and records the layout (`KernelParams::kinds()`, `fields()`). Java checks kinds and count at each
dispatch with a writer; Rust has named fields instead, so `MatmulParams { rows, cols, ntok, accumulate, eps, softcap, has_bias }`
cannot shift. A field that holds the decode step's position is declared at the dispatch (`&[("pos0", Var::Pos)]`, Java's
`iv`); the name is resolved to an index only while recording.

**Recording.** `MetalKernels::step(key, pos, slot_in, slot_out, body)` records the body once per shape: dispatches go into a
`DecodeProgram` instead of the device, then one `jm_run` runs it. Next step with the same key only `apply`s the patches (a
`pos0` word becomes `base + pos`; a KV-cache binding registered with `row_indexed` becomes `base + pos * row_bytes`) and
calls `jm_run`. The first replay is compared byte for byte (`first_difference`) with a fresh recording; a field the writers
did not declare as a step variable shows up as a mismatch and turns replay off for that key with a warning. Worked example
from the test: attention was first given `ctx = pos + 1`; that field is not a variable, so the check reported
`command 5 (attention_dec_g2_d64) differs from a fresh recording`. The Java backend passes the cache capacity as `ctx`,
which is the contract.

**Zero-copy weights.** `Metal::wrap_range(ptr, len)` rounds the start down and the end up to 16 KiB pages, wraps those, and
returns a `Buffer` whose `offset()` is the slice's position in the first page; every binding adds it (`bind`). The mapping
must outlive the buffer: `MetalKernels::wrap(&Bytes)` keeps a clone of the `Bytes` (an `Arc` of the mapping) for the
kernels' lifetime.

**Choosing the device.** `OpenOptions { emulator, lib }`: `emulator` defaults to env `JLLM_METAL_EMULATOR=1`. The emulator
library is `JLLM_METAL_EMU_LIB`, else `rust/fixtures/cache/metal-emu/libjllm_metal_emu.so`. Without the emulator, macOS
uses `MetalDevice`; elsewhere `Metal::create` returns `Unavailable`.

## 7.4 What differs from Java

- `-Djllm.metal.*` properties are the fields of `KernelConfig` (Java defaults); the settings layer fills them at X3 / L1.
- `jllm-kv` and `jllm-model` are dependencies since X5 / X3 (`MetalTuner::prefill_matmuls` walks `ModelWeights`; `MetalBackend` uses `jllm_model` and `jllm_kv`); the kernel-layer `KvDtype`, `MlaDims` and `MoeMath` remain local types with the same fields and are converted at the backend boundary (chapter [23](23-metal-backend.md)).
- Writers return `Result` (a kernel name can be missing from a library). `NotReplayable` is a `MetalError` variant, and the
  step body is a closure that receives `&mut MetalKernels`.
- Java's overloads are one function per shape: `rope` / `rope_row` / `rope_at`, `attention` / `attention_row` /
  `attention_at`, each pair sharing a private core.
- `unsafe` is confined to `Metal::{wrap, wrap_range, dispatch, run}`, the two device files and `JMCmd::as_bytes`, each with
  a `// SAFETY:` note. `Buffer` is a copyable token valid until `Metal::release` / drop (Java's arena enforces this; here it is
  a documented rule — the same rule as the Java `Buffer`).
- The emulator keeps process-global state, so `emu_lock()` serialises tests (and any two `EmuDevice`s).

## 7.5 How it is checked

`cargo test -p jllm-metal` (the kernel tests below, plus the X5 planner/tuner, X3 `metal_backend` and X2 `gguf_metal_check` and X6 `tier_checks` suites of chapters [17](17-metal-planner.md) and [23](23-metal-backend.md)):

- `tests/params.rs` (the twin of `MetalParamsTest`): parses `kernels.metal`, checks that all 43 structs exist in Rust with the
  same field kinds **and names** (more than Java checks), no shader struct is orphaned, and the 23 constants equal their
  `#define`; plus the define prefix and `java_string_hash("hello") == 99162322`.
- `tests/emu_kernels.rs`: real kernels through `EmuDevice` against f64 CPU references built from `QTensor::quantize` /
  `dequantize_row` (jllm-formats): `embed_token_q8/q4`, `rmsnorm`, `matmul` Q8_0 and Q4_0 on the four paths (`mv4` matvec,
  token tile, `matmul_pf`, `matmul_mma`) plus the one-row kernel and the fused norm + bias + accumulate, `matmul3` (fused
  norm, offset output), `matmul_swiglu`, `rope`, `kv_put` / `kv_put_h`, `argmax` (tie → lowest index), `attention_dec` (1,
  1 and 3 splits with `attention_combine`) and `attention_g2_d64`. Tolerance 2e-3 relative.
- `decode_replay_equals_direct_dispatch`: a five-step mini decode (embed, rmsnorm, matmul, rope into the cache row of the
  position, kv_put, attention_dec, matmul, argmax into the token ring) run with replay off and on: attention output, the K
  cache and the sampled tokens are identical, and steps 3 – 5 really came from the recording.
- `decode_program_patches_and_diff`: patch arithmetic, `first_difference`, `size_of::<JMCmd>() == 384`.

Tests print `SKIP: libjllm_metal_emu not found ...` and pass when the library is absent.

**Emulator build.** `scripts/build-metal-emu.sh` takes no output directory (it writes `target/native/` at the repository
root, 1022 kernels, needs `clang++` and `python3`, both present). Built here in 64 s wall (52 s user), 9.8 MB; copied to
`rust/fixtures/cache/metal-emu/` (git-ignored). The scripts are unmodified.

## 7.6 Not done and uncertain

- `MetalDevice` and `build.rs`'s macOS branch have never been compiled (no macOS here; the `aarch64-apple-darwin` target is
  not installed, so `cargo check --target aarch64-apple-darwin` was not possible).
- Only Q8_0 / Q4_0 weights, f32 KV, and the kernels of a dense Qwen3 step are tested on the emulator. The other ~60 writers
  (MoE, MLA, Mamba, Qwen3-Next, q8 / q4 KV, sparse, flash, the `*_row` / `*_at` forms, GGUF formats) are ported line by line
  from Java and compile, but have no Rust test yet; their structs are covered by `params.rs`. Java's `kernel_tests.py` can
  still be run against the same library.
- The concurrent encoder (`begin_independent`, groups in `JMCmd`) is ported but only meaningful on a Mac (the emulator
  ignores groups).
- `MetalTuner`, `DeviceLedger`, `MemoryPlanner`, `ExpertPlacement` are X5. CI wiring for the emulator (X7's CI half) is not set up.
