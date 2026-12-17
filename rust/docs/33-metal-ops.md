# 33. Metal diffusion operations: `MetalOps`, `Devices` and the `diffusion.metal` writers

This chapter covers work package **D7** (`MetalOps`) of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages) in
`crates/jllm-media/src/diffusion/{metal_ops,devices}.rs`, and the small generic writer hook it adds to
`crates/jllm-metal/src/kernels.rs`. The Java specification is [docs/22 §22.11](../../docs/22-image-generation.md#2211-how-jllm-computes-it)
and [docs/23 §23.7](../../docs/23-video-generation.md#237-how-jllm-computes-it) and the code of
`diffusion/MetalOps.java`, `diffusion/Devices.java`, `diffusion/DiffusionParams.java` and
`src/main/resources/org/robomiri/jllm/metal/diffusion.metal`. The CPU reference and the operations are
[chapter 25](25-diffusion.md); the device seam and the emulator are [chapter 07](07-metal-device.md).

Contents: [33.1 In plain words](#331-in-plain-words) · [33.2 Map of the files](#332-map-of-the-files) ·
[33.3 How it works](#333-how-it-works) · [33.4 Differences from Java and why](#334-differences-from-java-and-why) ·
[33.5 How it is checked](#335-how-it-is-checked) · [33.6 What is left and uncertain](#336-what-is-left-and-uncertain)

---

## 33.1 In plain words

🧸 The CPU diffusion stack of chapter 25 is a careful cook who works through every recipe with a pencil, bowl by bowl.
The Metal stack is the same cook with the same recipe cards, standing in front of a brigade of tiny cooks on the GPU.
The recipes are identical: a linear layer blends two rows of numbers, a convolution slides a small window over a
picture, group norm measures each group of channels, attention weighs every key against every query. The only change is
where the work happens and how the ingredients are stored.

Each ingredient sits on a numbered tray (`Metal.Buffer`) with a size label. Because many recipes need a temporary tray
of the same size, the trays are kept in a cupboard keyed by their byte size: when a recipe is done with a scratch tray
it goes back, and the next recipe of that size picks it up at once. The GPU works through its orders in order, so reuse
is safe without waiting — only a *CPU write* (upload) must wait first. Weights, biases, tables and uploaded activations
are persistent trays (weights until the last Rust handle drops), while activations and scratch trays are pooled.

The GPU kernels are not rewritten in Rust: they are the repository's own `diffusion.metal`, compiled by `jllm-metal`
through either the real macOS Metal shim or the CPU emulator. Rust's job is to lay out each parameter struct field by
field in the exact order of the shader struct, bind the right buffers at the right indices with the right byte offsets,
and launch the same grid of threadgroups and threads as Java. Float16 storage (`auto`/`f16`) keeps weights and
activations as half while every accumulation stays float32; `f32` keeps everything float32; an SDXL-type pipeline always
runs its VAE in float32.

## 33.2 Map of the files

| Java | Rust | What it holds |
|---|---|---|
| `diffusion/Ops.java`, `Tn.java` | `crates/jllm-media/src/diffusion/ops.rs` | the shared `Ops` trait, `Tensor` (Java `Tn`), `Kind`, `Act`; `Tensor` now has host or Metal storage behind the same API |
| `diffusion/CpuOps.java` | `crates/jllm-media/src/diffusion/cpu_ops.rs` | the unchanged float32 CPU reference |
| `diffusion/MetalOps.java` | `crates/jllm-media/src/diffusion/metal_ops.rs` | `MetalOps` (`Ops` on Metal), `MetalOpsConfig`, the shared `Gpu` state, buffer pool, parameter writer, one writer per kernel, profiling |
| `diffusion/DiffusionParams.java` | `metal_ops.rs` (`DiffusionParams`, `Pw`, `diffusion_param_layouts`) | the 8 parameter struct layouts, checked field by field when written and against `diffusion.metal` by a test |
| `diffusion/Devices.java` | `crates/jllm-media/src/diffusion/devices.rs` | `Devices`: CPU or Metal (auto/metal/cpu × auto/f16/f32 × xl), shared main/VAE selection, description, memory/profile accessors |
| `metal/Metal.java`, `MetalKernels.java` | `crates/jllm-metal/src/{metal,kernels}.rs` | existing X1/X2 device layer and kernel infrastructure; one new method `MetalKernels::dispatch_raw` for `diffusion.metal` kernels |
| `metal/diffusion.metal` | `crates/jllm-metal/src/shader.rs` (`Shader::Diffusion`) | the shader source is included, never copied; compiled with `#define` lines from `MetalOpsConfig::defines` |
| `-Djllm.diffusion.*` | `MetalOpsConfig` / `JLLM_DIFFUSION_*` | `flash`, `profile`, `simple_norm`, `defines` as explicit fields (`from_env` fills them when desired) |

`Devices`, `MetalOps`, `MetalOpsConfig` and the shared `Tensor`/`Ops`/`Kind`/`Act` are re-exported from
`jllm_media::diffusion`.

## 33.3 How it works

### 33.3.1 Devices, storage and lifetimes

`MetalOps::open(precision, xl)` (or `open_with(opts, config, precision, xl)`) compiles `diffusion.metal` once for a
shared `Gpu`, then makes:

* `main` with `half = precision != "f32"` (`auto` and `f16` are half, `f32` is float);
* `vae` the same object when `!xl && half`, otherwise a second `MetalOps` on the same `Gpu` with `half = false`
  (so SDXL and explicit float32 always have a float32 VAE).

The description is Java's: `Metal <device> float16`/`float32`, with `, VAE float32` when the VAE is a separate
float32 device. `Devices::open(backend, precision, xl)` mirrors `Devices.java`: `metal` requires Metal to be available,
`auto` chooses it when available, anything else (`cpu` or unknown) is the CPU float32 device.

A `Tensor` returned by `MetalOps` carries `Arc<MetalStorage>`: the `jllm_metal::Buffer` copy, whether it is half, whether
it is a weight, and its logical byte size (`max(16, elements * 2 or 4)`). The `Gpu` keeps the `Metal` context alive for
every tensor through an `Arc`, so dropping `Devices` before a tensor cannot leave a dangling buffer. `Tensor`'s host
`data()`/`data_mut()` methods work as before for `CpuOps`; on a Metal tensor they panic with a message pointing to
`Ops::download`. Cloning a tensor shares the storage, matching Java's shared `Tn`.

Java's explicit `Ops.free(t)` becomes `Drop` on the last `Tensor` handle:

* a non-weight buffer returns to the size-keyed pool and stays counted in `liveBytes` (as Java's `free` does);
* a weight/vector/table buffer is queued for release under the device lock, then `Metal::release`d and subtracted from
  `liveBytes` at the next operation, `sync`, `trim`, `download`, or `live_bytes()` call (or with the context at exit);
* `Devices::close` syncs and trims both devices (`Ops::sync`, `Ops::trim(0)`).

All `Ops` methods take `&self`, while `Metal` dispatches need `&mut self`; a `Mutex<GpuInner>` serialises the shared
context (which main and VAE share, and which `Ops: Sync` requires). `liveBytes`/`peakBytes` are atomics updated exactly
where Java updates `liveBytes`/`peakBytes` (new buffers through `take`, `vector`, `weight`, `matrix`; freed in `trim` and
on weight release). When a new buffer allocation fails with `OutOfMemory`, `take` trims all pooled buffers, syncs and
retries once, as Java's `catch (OutOfMemoryError)` does.

### 33.3.2 Parameter structs and `dispatch_raw`

`diffusion.metal`'s parameter structs contain only 32-bit ints/floats, except that `DfEwParams` and `DfModParams` start
with a 64-bit `long n`. `Pw` writes fields little-endian one at a time into a `Vec<u8>`, checking the expected kind
(`i`, `f`, `l`) and the total field count against `DiffusionParams`, the Rust twin of `DiffusionParams.java`. A mismatch
panics immediately (a programmer error, like Java's `IllegalStateException`); the layouts are also checked against the
shader source by a test.

| `DiffusionParams` | shader struct | kinds | bytes | fields in order |
|---|---|---|---|---|
| `Gemm` | `DfGemmParams` | `iiiiiiiiiiiiifiiii` | 72 | `m, n, k, lda, ldb, ldc, heads, aSB, aSH, bSB, bSH, cSB, cSH, alpha(f), hasBias, hasRes, act, vec` |
| `Conv` | `DfConvParams` | `iiiiiiiiiiiiiiii` | 64 | `batch, h, w, cin, ho, wo, cout, kh, kw, stride, padT, padL, hasBias, hasChan, hasRes, ups` |
| `Norm` | `DfNormParams` | `iiifii` | 24 | `c, hw, groups, eps(f), silu, hasAffine` |
| `Gn` | `DfGnParams` | `iiifiiii` | 32 | `c, hw, groups, eps(f), silu, chunkPix, chunks, batch` |
| `Flash` | `DfFlashParams` | `iiiiiiifi` | 36 | `heads, lq, lk, qs, ks, vs, os, scale(f), causal` |
| `Softmax` | `DfSoftmaxParams` | `iiii` | 16 | `n, ld, lq, causal` |
| `Ew` | `DfEwParams` | `liiii` | 24 | `n(l), a, b, c, d` |
| `Mod` | `DfModParams` | `liiiiiii` | 36 | `n(l), c, per, tstride, t1, t2, a1, a2` |

The kernels are invoked through the one new method in `jllm-metal`:
`MetalKernels::dispatch_raw(kernel, bufs, offsets, params, grid, threads)`. It resolves the pipeline through the
existing cache, binds each `Buffer` at `offsets[i] + buffer.offset()` (the diffusion buffers have offset 0; attention's
batch/head offsets are passed in `offsets` instead of creating Java `view` copies), puts `params` right after the bound
buffers, and calls `Metal::dispatch` once. Unlike the decode-replay `dispatch`, it does not record a `DecodeProgram` and
accepts parameter images above 64 bytes (`DfGemmParams` is 72 bytes; the native shim's `setBytes` accepts up to 4 KB).
The single `unsafe` call is inside `dispatch_raw` in the Metal kernel crate, with its SAFETY note; `metal_ops.rs` and
`devices.rs` are `#![forbid(unsafe_code)]`.

### 33.3.3 Dispatch table

Every operation creates its output (or scratch) tensor with `create`/`createFloats` and dispatches through `Gpu::run`,
which opens a command buffer (`jm_begin`) on the first dispatch and commits a slice after `SLICE = 192` dispatches.
Grids are `(gx, gy, gz)` `threadgroups`, threads are `(threads, 1, 1)`; `BNT` (= `tn`) is 32 for float storage and 64
for half storage, matching `DF_BNT(TM)`.

| operation | kernel(s) | buffers (in binding order; params follow) | grid; threads |
|---|---|---|---|
| `linear` | `df_gemm_nt_f/h` | `[A(x), B(w), C(out), bias or out, residual or out]` | `(ceil(N/BNT), ceil(M/64), 1)`; 128 |
| `conv2d`, `upsampleConv` (implicit) | `df_conv_f/h` | `[x, w, out, bias, chanBias, residual]` (missing ones alias `out`) | `(ceil(Cout/BNT), ceil(B·Ho·Wo/64), 1)`; 128 |
| small convolution (`Ci % 8 != 0` or `Cout < 16`) | `df_conv_direct_f/h` | same six buffers | `(ceil(B·Ho·Wo·Cout/256), 1, 1)`; 256 |
| 1×1 convolution fast path | `df_gemm_nt_f/h` | `[x, w, out, bias, residual]` | as `linear` with `M=B·H·W, K=Ci, N=Cout`; 128 |
| `groupNorm` small (`HW·C <= 65536` or `C % 4 != 0` or `simpleNorm`) | `df_groupnorm_f/h` | `[x, gamma, beta, out]` | `(groups, B, 1)`; 256 |
| `groupNorm` large, step 1 | `df_gn_stats_f/h` | `[x, part(float2 pairs)]` | `(chunks, groups, B)`; 256 |
| large, step 2 | `df_gn_combine` | `[part, stats]` | `(groups, B, 1)`; 1 |
| large, step 3 | `df_gn_apply_f/h` | `[x, stats, gamma, beta, out]` | `(ceil((B·HW·C/4)/256), 1, 1)`; 256 |
| `layerNorm` | `df_layernorm_f/h` | `[x, gamma or out, beta or out, out]` | `(ceil(rows/8), 1, 1)`; 256 |
| `rmsNorm` | `df_rmsnorm_f/h` | `[x, gamma or out, out]` | `(ceil(rows/8), 1, 1)`; 256 |
| `attention` flash | `df_flash_d{D}_f/h` | `[q, k, v, out]` | `(heads, ceil(lq/32), batch)`; 128 |
| `attention` naive scores | `df_scores_h` (half) / `df_gemm_nt_f` (f32) | `[q@qOff, k@kOff, scores, scores, scores]` | `(ceil(lk/BNT), ceil(lq/64), nh)`; 128 |
| naive softmax | `df_softmax` | `[scores]` | `(nh·lq, 1, 1)`; 256 |
| naive `P·V` | `df_pv_f/h` | `[scores, v@kOff, out@qOff, out, out]` | `(ceil(hd/BNT), ceil(lq/64), nh)`; 128 |
| `geglu`, `add`, `silu`, `upsample2x`, `concat`, `swap_axes`, `add_rows`, `rope`, `modulate`, `gated_add`, `frame_shift`, `rows`, `stack` | `df_geglu`, `df_add`, `df_silu`, `df_upsample2x`, `df_concat`, `df_swap_axes`, `df_add_rows`, `df_rope`, `df_modulate`, `df_gated_add`, `df_frame_shift`, `df_rows`, `df_stack` (+ `_f`/`_h`) | elementwise buffers as named in `diffusion.metal` (see below) | `(ceil(total/256), 1, 1)`; 256 (`rope`: `ceil(pairs/256)`) |

The elementwise `DfEwParams.a..d` fields carry: `geglu` `a=n` (the half width), `upsample2x` `a=h, b=w, c=C`,
`concat` `a=C_a, b=C_b`, `swap_axes` `a=d1, b=d2, c=C`, `rope` `a=heads, b=hd/2, c=period`,
`frame_shift` `a=elements_per_frame, b=shift`, `rows` `a=elements_per_row, b=start`, `stack` `a=numel(a)`,
`add_rows` `a=C, b=period`. `DfModParams` carries `n, c, per, tstride, t1, t2, a1, a2`: for `modulate`,
`t1/t2` are the `tproj` scale/shift offsets and `a1/a2` the table scale/shift offsets; for `gated_add`, `t1/t2` are the
`tproj` and table gate offsets (`a1 = a2 = 0`).

Parameter details kept from Java: `gemm` sets `vec = 1` iff both `K` and `N` are multiples of 8, `alpha = 1`,
`heads = 1`, all batch/head offsets 0, `act` ordinal 0..4, `hasBias`/`hasRes`. `conv2d`'s 1×1 fast path requires
`kh = kw = stride = 1`, all four pads zero, `chanBias == None` and `Ci % 8 == 0`; it runs `df_gemm_nt` with
`M = B·H·W`, `N = Cout`, `K = Ci` and `Act::None`. `upsampleConv` calls the convolution kernel with output-sized
`h = 2·H`, `w = 2·W`, `ho = h`, `wo = w` and `ups = 1`, so the shader reads the half-sized stored input through
nearest-neighbour 2× coordinates (`iy >> ups`) without an upsampled buffer. `groupNorm` uses `chunkPix =
max(max(1, 16384/gs), ceil(hw/128))` and `chunks = ceil(hw/chunkPix)` (with `gs = C/groups`).
`gatedAdd` and `modulate` validate their index ranges on the host before dispatch, returning an error instead of
letting a shader read out of bounds.

### 33.3.4 Worked examples (real numbers from the tests)

**Convolution as implicit GEMM (`conv b=2 16×16 24→70 k=3 s=2 pad=1/1`).** Input `x` is `[2,16,16,24]`, weight
`w` is `[70,3,3,24]` (transposed from the checkpoint's `[70,24,3,3]` while loading). Then

```
Ho = (16 + 1 + 1 − 3) / 2 + 1 = 8,   Wo = 8,   M = 2·8·8 = 128
K  = kh·kw·Cin = 3·3·24 = 216,       N = Cout = 70
```

The `DfConvParams` bytes are the 16 little-endian ints
`2, 16, 16, 24, 8, 8, 70, 3, 3, 2, 1, 1, 1, 1, 1, 0` (bias, channel bias and residual all present, `ups = 0`),
64 bytes. On the float32 device `BNT = 32`, so `df_conv_f` launches grid `(ceil(70/32), ceil(128/64), 1) = (3, 2, 1)`
with 128 threads; on float16 `BNT = 64`, grid `(ceil(70/64), 2, 1) = (2, 2, 1)`. The shader stages each 32-wide k slice
of A and B in threadgroup memory; for each output pixel A gathers its 3×3 patch from the zeros-padded input at
`iy = oy·2 − 1 + ky`, `ix = ox·2 − 1 + kx`. This case is tested in both float32 and float16 against the CPU reference
(CPU max diff `0.0` in f32; f16 relative max `4.12e-4`, limit `1.5e-2`).

**Chunked group norm with a partial last chunk (`[1,1,4097,16]`, `groups = 2`).** Here `b = 1`, `c = 16`,
`hw = 4097`, `gs = 8`, and `hw·c = 65 552 > 65 536`, so the three-kernel form runs. `chunkPix =
max(16384/8 = 2048, ceil(4097/128) = 33) = 2048`, `chunks = ceil(4097/2048) = 3`: two full chunks of 2048 pixels and
a last chunk of 1 pixel. `part` has `b·groups·chunks·2 = 1·2·3·2 = 12` floats (mean, sum-of-squares pair per chunk)
and `stats` has `b·groups·2 = 4` floats. `df_gn_stats` runs grid `(3, 2, 1)` with 256 threads, `df_gn_combine`
grid `(2, 1, 1)` with one thread and merges the chunks with Chan's formula
`M₂ = Σ(M₂_c + n_c(μ_c − μ)²)`, then `df_gn_apply` runs grid `(ceil(65 552/4/256), 1, 1) = (65, 1, 1)` with 256 threads,
each thread handling four consecutive channels (`c` is a multiple of 4). This shape is in the Rust parity test and
matches the CPU to relative max `1.59e-7` (f32) and `6.57e-4` (f16).

**Naive attention (`b=1, heads=2, hd=104, lq=7, lk=16`, non-causal).** `dm = 208`; `104` is not a flash width, so the
scores/softmax/PV path runs. `ld = ceil(16/8)·8 = 16`; `perHead = max(1, min(2, (64<<20) / (7·16))) = 2`, so one
chunk handles both heads. `scale = 1/√104 = 0.098058067…`. The scores `DfGemmParams` has `m=7, n=16, k=104,
lda=ldb=208, ldc=16, heads=2, aSH=bSH=104, cSH=7·16=112, alpha=scale, vec=1` (208, 104 and 16 are multiples of 8);
grid `(ceil(16/32), ceil(7/64), 2) = (1, 1, 2)`, 128 threads. `df_softmax` gets `n=16, ld=16, lq=7, causal=0`, grid
`(2·7, 1, 1)`; `df_pv` has `m=7, n=104, k=16, lda=16, ldb=ldc=208, heads=2, aSH=112, bSH=cSH=104, alpha=1, vec=1`, grid
`(ceil(104/32), 1, 2) = (4, 1, 2)`. At batch 0 and head group `h0 = 1` the q/k/out byte offsets are
`h0·hd·es = 104·4 = 416` bytes (f32) or `208` bytes (f16); those offsets are applied to the q, k, v and out bindings
in `run` instead of Java's `view`. The test compares this shape with the CPU at relative max `4.23e-7` (f32) and
`5.77e-4` (f16).

**Float16 weight fast path.** For an `F16` linear tensor, `weight` copies the raw half bytes (`n·2` bytes) directly
into the device buffer, exactly like Java's `MemorySegment.copy(st.data(), ...)`; F32 and other tensor types are streamed
through `to_float` in chunks of `1 << 22` elements and converted with `f32_to_f16` when the device is half. `vector`
weights/tables are always float32 (`Kind::Vector` is exempt from half storage), matching `MetalOps.weight`.
`matrix(data, kind, shape)` uses the same half/float selection and raw-data path after validating the shape's element
count.

## 33.4 Differences from Java and why

| | Java | Rust | Why |
|---|---|---|---|
| `Ops` ownership | `create`/`upload`/`free`/`close`; tensors are handles into `Ops` memory | `Tensor` owns `Arc<MetalStorage>`; last drop returns scratch to pool / queues weight release; `Devices` owns `Arc<dyn Ops>` | the shared `Ops` trait of D1 has no `free`/`close`; Rust ownership makes device lifetimes safe without an explicit free ledger |
| `Tn` | abstract class, `MT` holds `Metal.Buffer` | `Tensor` with host `Arc<Vec<f32>>` or `Arc<MetalStorage>` | same `Ops` trait serves `CpuOps` and `MetalOps`; host tests keep using `data()`, Metal users use `download()` |
| shared context | `Gpu` holds `Metal`, main/VAE `MetalOps` share it without locks | `Arc<Gpu>` with `Mutex<GpuInner>` + pool mutex; `Mutex` serialises dispatch | `Ops: Sync` requires safe sharing; `&self` ops plus `&mut Metal` need interior mutability |
| dispatch | `Metal.dispatch` from `MetalOps.run` with `MemorySegment` arrays | `MetalKernels::dispatch_raw` added to `jllm-metal`; diffusion writers build param bytes with `Pw` | keeps the one `unsafe` call and its SAFETY note in the Metal kernel module; parameter images can be 72 bytes instead of being limited to a 64-byte `JMCmd` |
| `DiffusionParams` | Java enum with FFM field writer checking kinds at dispatch | Rust enum + `Pw` byte writer; public `diffusion_param_layouts()` | same checks and byte order; no `MemorySegment`/FFM in the media crate |
| `Metal.view` | copies a `Buffer` with `offset += byteOffset` | pass offsets to `dispatch_raw` (which adds `Buffer.offset` to each) | same binding offset without a separate view type |
| profiling | `-Djllm.diffusion.profile=true`, static flag, `TreeMap<String,long[]>` | `MetalOpsConfig.profile`, map in `GpuInner`, same `profileReport` text format | system properties became config fields (settings layer can fill them); `profile` waits after every dispatch and resets/persists per shared `Gpu` |
| `-Djllm.diffusion.*` | JVM system properties | `MetalOpsConfig` fields, `from_env` reads `JLLM_DIFFUSION_FLASH/PROFILE/SIMPLE_NORM/DEFINES` | consistent with the other Rust ports; defaults match Java (`flash=true`, profile/simpleNorm false, empty defines with `\n` escape translation) |
| half conversions | `Float.floatToFloat16` / `Float.float16ToFloat` | `jllm_formats::halves::f32_to_f16` / `f16_to_f32` | already tested Java-exact helpers, round-to-nearest-even, used by every block format |
| F16 weight detection | `st.dtype() == F16 && st.reader() == null` | `dtype == F16` and `data.len() == n·2` | avoids adding an accessor to the shared formats reader; computed tensors are F8/packed in practice and are converted through `to_float` |
| `layerNorm` missing affine | `hasAffine` follows `gamma != null`; a missing beta with gamma present reads whatever buffer `out` aliases | a mismatched `gamma`/`beta` pair returns an `InvalidArgument` error | clearer than letting a shader read uninitialised memory; callers pass both or neither (CPU also supports beta-only) |
| errors | `IllegalArgumentException`/`IllegalStateException`/`Arena` exceptions | `jllm_base::Error` (`InvalidArgument` mostly, `Other` for `MetalError`) | the workspace error type; invalid shapes, strides, attention widths, row ranges and modulation indices are rejected before dispatch |
| `Devices` | `AutoCloseable` owner closes `Metal` and releases all weights | `Devices` owns `Arc`s; `close()` syncs and trims; dropping the last `Arc` drops `Metal` (which releases every tracked handle) | no explicit `close` in the Rust `Ops` trait; process/stack ownership replaces the owner callback |
| `MetalOps.open` defines | `System.getProperty("jllm.diffusion.defines")` | `MetalOpsConfig::defines` passed to `Metal::create`, `"\\n"` expanded | same `#define` + `#line 1` prefix mechanism as chapter 07 |

## 33.5 How it is checked

`cargo test -p jllm-media --test diffusion` runs the existing 17 D1–D3 tests plus **4 D7 tests** (21 total):

| test | oracle and numbers |
|---|---|
| `diffusion_metal_params_match_shader` | parses every `struct ... Params` of `diffusion.metal` (8 structs) and checks the field kinds/order against `DiffusionParams.java`'s list; no struct is missing or orphaned |
| `metal_ops_match_cpu` | ports `DiffusionTest.opsParity` and `VideoTest.opsParity` at the Java shapes plus 1×1 conv, all 5 activations, naive attention with `vec=1`, a partial-last-chunk group norm (`4097` pixels, 3 chunks), `swap_axes`/`add_rows`, RMS norm/none, RoPE, modulate/gatedAdd, frameShift/rows/stack/`addRows`, matrix-linear: every op on CPU vs Metal `f32` (`3e-5 · max(1, max|cpu|)`) and `f16` (`1.5e-2 · max(1, max|cpu|)`) |
| `metal_images_match_cpu_on_tiny_fixtures` | tiny SD 1.x text encoder, UNet, VAE decode (the decoded picture) and VAE encode on CPU vs Metal `f32` and `f16`, plus tiny SDXL `text_time` UNet f32/f16 (weights read in place when present): compared to both the diffusers stage files and the CPU run with Java's limits (`1e-5` relative in f32, `700×` = `7e-3` in f16); the f16 VAE picture must reach PSNR ≥ 55 dB vs the reference (`DiffusionCompare.psnr`) |
| `metal_config_weights_and_errors` | F16 checkpoint tensors through the raw linear half path, Conv transpose and Vector-to-float32 path for both `f32`/`f16` devices; clear errors for wrong shapes/strides/rows/stack/affine/modulation; `flash=false` (naive attention), `simple_norm=true`, `profile=true` report (`df_softmax`, calls) and reset; `Devices::open("cpu")` and memory counters |

The tests use `OpenOptions` explicitly. With no `JLLM_METAL_EMULATOR` set they first try the real macOS Metal device
and fall back to the emulator library when present; with `JLLM_METAL_EMULATOR=1` they open the emulator. If neither
device can be opened the tests print `SKIP Metal ...` and pass. The emulator was built with
`scripts/build-metal-emu.sh` (`target/native/libjllm_metal_emu.dylib`, 1022 kernels). On this Apple M1 Pro macOS
arm64 machine:

| command | result |
|---|---|
| `cargo build --workspace` | passes |
| `cargo test -p jllm-media --test diffusion` (hardware Metal M1 Pro) | **21 passed, 0 failed**; ops parity f32 max relative `≤ 7.03e-7` (most exact or `≤ 1e-6`), f16 max relative `≤ 8.13e-4`; tiny SD/SDXL stages f32 max relative `≤ 1.37e-6`, f16 max relative `≤ 2.11e-3`, VAE picture PSNR `70.76 dB` |
| `JLLM_METAL_EMULATOR=1 cargo test -p jllm-media --test diffusion` (CPU emulator) | **21 passed, 0 failed**; ops parity f32 max relative `≤ 7.03e-7`, f16 `≤ 8.13e-4`; SD/SDXL stages f32 `≤ 1.93e-6`, f16 `≤ 2.17e-3`, picture PSNR `70.45 dB`; ops parity ≈ 7.9 s, image stages ≈ 25.5 s |
| `cargo clippy -p jllm-media -p jllm-metal` | clean (only the pre-existing `jllm_metal.m` unused-variable warning from `cc`) |

The parameter layout test also double-checks what the Java `DiffusionParamsTest`/`DiffusionTest.paramStructs` checks
against the shader source. The `scripts/metal-emu/kernel_tests_diffusion.py` standalone kernel references were not
re-run here; the Rust parity tests exercise the same kernels through `MetalOps` on both the hardware and emulator paths.

## 33.6 What is left and uncertain

* **Full image pipeline and multi-step sampling (D4–D6).** D7 tests run stage by stage (text encoder, one UNet
  evaluation, VAE decode/encode) and every `Ops` operation; `ImagePipeline`, img2img, inpainting, `Imaging`, the HTTP
  server and the Wan/video operations are later packages. The Java `DiffusionTest` full-pipeline comparisons
  (`ref-img2img-eulera`, `ref-inpaint-dpm`, `ref-inpaint9`) were not re-run here.
* **Performance numbers.** No `KernelBench`/`DiffusionBench` measurements were taken; the Rust port keeps the Java
  grids/tiles and should behave similarly, but `df_gemm`/`df_conv` tuning (padding, `DF_LOAD16B`, Winograd-style
  convolution) is unchanged and unmeasured. The emulator tests are correctness checks and are not timed as speed.
* **Metal functional variations.** `MetalOpsConfig::defines` is wired through `Metal::create`, but no custom define
  experiment was tested. The concurrency switch (`jllm.metal.concurrent`) is not used by diffusion (the shared
  `Gpu` serialises through a mutex). `MetalProfile` is folded into `Devices`/`MetalOps` methods.
* **Weight-release timing.** A dropped weight tensor is released at the next device operation or `Devices::close`
  rather than immediately in its `Drop` (avoiding a lock-order deadlock with temporary drops inside operations);
  `live_bytes()` flushes the queue first. Weight memory held by a live `Arc<Tensor>` stays live, as in Java.
* **F16 raw copy heuristic.** The raw half-byte weight copy is selected by `dtype == F16 && data len == n·2` rather
  than by inspecting a safetensors reader (the shared reader is private); an `F16` computed tensor with exactly `n·2`
  packed bytes would take the raw path. No current converter produces that combination.
* **Float rounding on other platforms.** The kernels run exactly as written; float32 vs the CPU reference differs only
  by summation order (observed `≤ 7.03e-7` relative) and float16 by storage rounding (`≤ 8.13e-4` on operations,
  `≤ 2.17e-3` on tiny-model stages). Rust libm `exp`/`tanh` on non-Apple platforms can differ in the last bit from the
  Metal shader, as chapter 25 notes for CPU `Math.*`.
