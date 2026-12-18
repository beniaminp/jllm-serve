# 28 Vision on Metal: `ClipMetal`, the `vision.metal` kernels and `VisionEncoders`

This chapter covers work package **V4** (`ClipMetal`) of
[docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages), and the vision writers added to
`jllm-metal` (the `vit_*` methods of `MetalKernels`, extending X2). The CPU encoder and the vision context are
[24-vision.md](24-vision.md); the Metal device seam, parameter structs and dispatch plumbing are
[07-metal-device.md](07-metal-device.md); the Java explanation is
[docs/20](../../docs/20-vision.md). The shader source is
`src/main/resources/org/robomiri/jllm/metal/vision.metal`, included verbatim by `jllm-metal`.

Contents: [28.1 In plain words](#281-in-plain-words) · [28.2 The pieces](#282-the-pieces) ·
[28.3 How it works](#283-how-it-works) · [28.4 A worked example](#284-a-worked-example) ·
[28.5 Choosing the device and errors](#285-choosing-the-device-and-errors) ·
[28.6 Java class mapping](#286-java-class-mapping) · [28.7 Differences from Java and why](#287-differences-from-java-and-why) ·
[28.8 How it is checked](#288-how-it-is-checked) · [28.9 Not done or uncertain](#289-not-done-or-uncertain)

---

## 28.1 In plain words

🧸 The CPU vision encoder from chapter 24 reads a picture one small arithmetic step at a time. `ClipMetal` does
the same work, but it hands the arithmetic to the Mac's graphics chip: it cuts the picture into patches, copies
the little matrices of weights into half-precision "paint" that the GPU likes, and gives the chip one long order
slip — "embed these patches, run the attention blocks, mix the pixels down to picture words" — per picture. The
chip works through the slip and the CPU only reads the finished embeddings back.

The GPU is very fast at multiplying small matrices, but it is not good at deciding what the matrix shape should
be. The CPU therefore still decides the shape of the picture, the order of the patches, where each window starts
and ends, and lays out the two tables the attention and rotary kernels need. The GPU never chooses; it just runs
the same kernels with the same buffers that Java's `ClipMetal` would pass. Because half precision rounds more
than float, the GPU's numbers are close to the CPU's, not bit-identical: about **0.004** on the tiny fixtures
(the Java test allows 2% of the scale).

There are two "practice kitchens" behind the same order window: the real Metal GPU on macOS and the CPU
emulator from [07-metal-device.md](07-metal-device.md). The same Rust code drives both. Tests run against the
emulator when its library is present, and against the real GPU on a Mac; both skip with a printed message rather
than failing when no device exists.

## 28.2 The pieces

| Rust | Java / shader | What it holds or does |
|---|---|---|
| `crates/jllm-media/src/vision/clip_metal.rs` | `vision/ClipMetal.java` | `ClipMetal`, `W`, `Inner`; patch unfolding, rotary/window tables, layer/block orchestration, projectors, deepstack, output reordering, cache of weights and vectors |
| `crates/jllm-metal/src/params.rs` | `vision.metal` structs / `Params` | six standalone `#[repr(C)]` vision parameter structs (`VitGemmParams`, `VitNormParams`, `VitAttnParams`, `VitRopeParams`, `VitElemParams`, `VitGatherParams`) with compile-time size checks |
| `crates/jllm-metal/src/kernels/writers.rs` | `ClipMetal`'s inline bind/p/run blocks | safe wrapper methods on `MetalKernels`: `vit_gemm`, `vit_norm`, `vit_attention`, `vit_rope`, `vit_gated`, `vit_act`, `vit_add`, `vit_gather`, `vit_gather_mean`; each owns its buffer bindings, parameter struct, grid and threads |
| `crates/jllm-metal/src/metal.rs`, `device.rs`, `emu.rs`, `macos.rs` | `Metal.java`, `jllm_metal.m` | `Metal::create(..., Shader::Vision)` compiles `vision.metal`; buffers, wrap-range page offsets, dispatch, commit/abort; `JMCmd: Send` lets a vision context live behind a `Mutex` |
| `crates/jllm-media/src/vision/vision_context.rs` | `VisionEncoders.java`, `VisionContext.java` | `create_encoder` implements `cpu` / `metal` / `auto` / unknown selection for `Options { backend, metal_lib, ... }` |
| `crates/jllm-media/tests/vision_metal.rs` | `VisionTest` Metal checks | emulator and GPU encoders vs CPU on the tiny Qwen2.5-VL and Qwen3-VL fixtures; width check; backend selection |
| `crates/jllm-metal/tests/emu_vision.rs` | `kernel_tests.py` vision section | every `vit_*` writer, including all `vit_attention_mma_d{64,72,80,128}` instantiations, against f64 references |
| `crates/jllm-metal/tests/params.rs` | `MetalParamsTest` | checks `KernelParams` (43 structs of `kernels.metal`) and the six vision structs against their shader source |

Only `jllm-metal`'s device layer contains `unsafe` (`Buffer`'s shared-memory accessors, `wrap_range`, dispatch,
the Objective-C shim and emulator loading); `clip_metal.rs` and all new media/vision code are
`#![forbid(unsafe_code)]`. The `vision.metal` file itself is never copied or changed — `include_str!` from the
Java source tree compiles the same text.

## 28.3 How it works

### 28.3.1 One context, one command buffer per picture

📐 `ClipMetal::new(model, &OpenOptions)` checks `n_embd % 4 == 0` (the error text is
`the encoder width N is not a multiple of 4`), compiles `vision.metal` with `Metal::create(opts, "",
Shader::Vision)`, and wraps it in a `MetalKernels` with the default `KernelConfig`. `encode(&Pixels)` locks a
`Mutex<Inner>` (the Rust counterpart of Java's `synchronized encode`), begins one command buffer with
`MetalKernels::begin`, records every dispatch through the `vit_*` writers, and commits/waits once. Any error
before commit calls `abort` (Java's `finally { if (!ok) metal.abort(); }`); a commit failure is returned after
the command buffer was already submitted, as in Java.

Weights and CPU-written tables live in shared buffers; the patches are unfolded on the CPU into a scratch
buffer that the GPU reads directly. Nothing else is synchronized between CPU and GPU until the final
`commit_and_wait`. `Inner` keeps:

* `scratch: HashMap<String, Buffer>` — named scratch buffers. A request for a name reuses it if its size is at
  least the request; otherwise the old buffer is released and a new one of `max(16, bytes)` is made (Java's
  `scratch()`; the old program recordings are invalidated but vision never uses decode replay).
* `weights: HashMap<String, W>` — half matrices. `W { buf, rows, cols }` is Java's `record W(Metal.Buffer buf,
  int rows, int cols)`; keys are `mat:<tensor name>` for matrices from the file, `named:<name>` for named
  weights, `qkv.<layer>.<part>` for split fused QKV parts, `derived:patch` / `derived:gemma-proj`, and
  `derived:ds1/ds2` is folded into the tensor-name cache for deepstack weights.
* `vectors: HashMap<(usize, usize), Buffer>` — f32 vectors uploaded once, keyed by the address and length of a
  slice owned by the `ClipModel` (Java's identity `IdentityHashMap<float[], Metal.Buffer>`).
* `named_vecs: HashMap<String, Buffer>` — cached vectors read by name (`v.pre_ln.weight`, `mm.0.bias`, ...) and
  the derived Qwen3-VL position table.

**Weights.** `weight(mat)` refuses `cols % 4 != 0` with `<mat>: the row length must be a multiple of 4` (the
shader's `vit_gemm` loads four `k` per step). For `GgmlType::F16` the mapped tensor bytes are wrapped zero-copy
with `MetalKernels::wrap(mat.data())`; `wrap_range` rounds the slice to 16 KiB pages and puts the in-page offset
in `Buffer::offset`, which `MetalKernels::bind` adds to every binding. Every other ggml type (F32, BF16,
quantized blocks) is dequantized once row by row by `Mat::rows` and converted with `f32_to_f16` (ties to even),
written as little-endian half bytes into a new buffer. `weight_from_floats` converts synthetic matrices (split
QKV parts, summed patch weights, transposed Gemma projection) the same way without the `cols % 4` check, matching
Java's overload. `patch_weights` sums whichever of the named conv tensors exist in `f32` in the given order
(`v.patch_embd.weight` and, for Qwen, `v.patch_embd.weight.1`) into `[E][kPad]`, padding the last `kPad` columns
with zeros by dequantizing with stride `kPad`; if none exists it fails with
`<file name>: no patch embedding tensor`. Fused `attn_qkv.weight` is split into three consecutive `E`-row
matrices; each part is materialized once, because the GPU kernels take one matrix at a time.

**Vectors.** `vec_slice` uploads a model-owned f32 slice once; `cached_vec_buf` reads `ClipModel::vec_opt(name)`
once and uploads it. `qkv_bias` takes the corresponding `E`-element slice of the layer's fused bias. Missing
biases / optional weights upload nothing; the shader receives `None` dummy bindings with `has_w` / `has_b` /
`has_bias` flags, exactly as Java binds the dummy buffer. `pos_buffer` caches the dequantized position table
(`derived:pos`).

### 28.3.2 The kernels, their buffers and their grids

📐 All six parameter structs are flat 4-byte fields in declaration order (`#[repr(C)]`, sizes asserted at compile
time and checked against `vision.metal` by `tests/params.rs`). The writer methods in `MetalKernels` bind the
same buffer indices the shader declares and dispatch the same grid and threadgroup sizes as Java's inline
`run(...)` calls:

| Kernel | Buffers (`[[buffer(i)]]`) | Parameter struct fields | Grid `(x, y, z)` | Threads |
|---|---|---|---|---|
| `vit_gemm` | 0 `x` f32, 1 `W` half, 2 `bias` f32 (dummy if none), 3 `out` f32, 4 params | `m, n, k, ldx, ldo, act, accumulate, hasBias` | `((n+63)/64, (m+63)/64, 1)` | `(128,1,1)` |
| `vit_norm` | 0 `x`, 1 `out`, 2 `w` (dummy if none), 3 `b` (dummy if none), 4 params | `cols, rms, hasW, hasB, eps, ldx, ldo` | `(rows, 1, 1)` | `(256,1,1)` |
| `vit_attention` | 0 `q`, 1 `k`, 2 `v`, 3 `out`, 4 `lo` i32, 5 `hi` i32, 6 params | `t, heads, dh, scale` | `((t+15)/16, heads, 1)` | `(128,1,1)` |
| `vit_attention_mma_d{64,72,80,128}` | same six buffers, params at 6 | `t, heads, dh, scale` | `(heads, (t+31)/32, 1)` | `(128,1,1)` |
| `vit_rope` | 0 `x` f32 (in place), 1 `cos/sin` table, 2 params | `t, heads, dh` | `(((dh/2)+7)/8, heads, t)` | `(8,1,1)` |
| `vit_gated` | 0 `a` (in place), 1 `b`, 2 params | `n, act` | `((n+255)/256, 1, 1)` | `(256,1,1)` |
| `vit_act` | 0 `a` (in place), 1 params | `n, act` | `((n+255)/256, 1, 1)` | `(256,1,1)` |
| `vit_add` | 0 `a` (in place), 1 `b`, 2 params | `n, act` (`act = 0`) | `((n+255)/256, 1, 1)` | `(256,1,1)` |
| `vit_gather` | 0 `in`, 1 `out`, 2 `idx` i32, 3 params | `rows, width, group` (`group = 1`) | `((width+15)/16, (rows+3)/4, 1)` | `(16,4,1)` |
| `vit_gather_mean` | 0 `in`, 1 `out`, 2 `idx` i32, 3 params | `rows, width, group` | `((width+15)/16, (rows+3)/4, 1)` | `(16,4,1)` |

`vit_attention` chooses the simdgroup-matrix instantiation for head widths 64, 72, 80 and 128 (written as
`vit_attention_mma_d<dh>`), and the float online-softmax kernel for every other width — the same `if (dh == 64
|| dh == 72 || dh == 80 || dh == 128)` as Java. All shapes in the tiny fixture have `dh = 16`, so the emulator
kernel tests exercise the four MMA instantiations explicitly.

### 28.3.3 What the operations compute

📐 The shader math is the Java chapter's math, implemented once in `vision.metal`. The wiring in `clip_metal.rs`
is what has to match:

* **`gemm(x, W, bias, out, m, ldx, ldo, act, accumulate)`** computes, for token `t < m` and output row `c < rows`:

  ```
  out[t][c] = act(Σ_{k < cols} x[t][k] · W[c][k] + (bias[c] if present))      (+ out[t][c] if accumulate)
  ```

  `act` is 0 none, 1 `gelu_tanh` (`0.5 x (1 + (exp(2u)-1)/(exp(2u)+1))`, `u` clamped to ±20), 2 `silu`
  (`x / (1 + exp(-x))`), 3 `gelu_quick` (`x / (1 + exp(-1.702 x))`). The kernel tiles 64 × 64 outputs with
  four simdgroups (32 × 32 each), loads `x` and `W` into half threadgroup tiles (row stride `VG_LDS = 40`),
  accumulates in f32 with `simdgroup_half8x8`, adds bias and applies the activation only for in-range outputs;
  padding columns of `out` are never touched. ClipMetal uses `ldo = ldF = n_ff` for the MLP (`f1/f2` buffers
  are allocated `4 * t * ldF` bytes, not padded), `ldo = e` for projections and residual adds, and `act = 1`
  for the final merger (both Qwen and deepstack), regardless of the model's `clip.use_gelu` / `use_silu` flag.
  The residual adds (`out += ...` for attention output and MLP down) are `accumulate = true` in the same
  kernel.
* **`norm`** is LayerNorm (`rms = false`) or RMSNorm (`rms = true`), one 256-thread threadgroup per row:
  mean = `Σ x / cols` (LayerNorm), `scale = 1 / sqrt(Σ (x - mean)^2 / cols + eps)` (RMSNorm uses `Σ x^2`),
  output `(x - mean) * scale * w (+ b)`. `ClipMetal` uses `rms = (projector == qwen2.5vl_merger)` for the
  Qwen blocks; SigLIP is LayerNorm; Qwen3-VL deepstack normalization is always LayerNorm (`rms = false`) over
  `feat = E * merge²` columns for `tokens` rows, even when the block norms use RMSNorm.
* **Attention** is bidirectional over each row's `[lo[i], hi[i])`: `q` and `k` are scaled by
  `1 / sqrt(dh)` in the online softmax; `vit_attention` keeps running max/sum and accumulates in f32, one
  simdgroup per four query rows, reading K/V once for the four. The `_mma` form works in half precision with
  eight-query-row simdgroup tiles (`RS = 1` instantiations for every head width). ClipMetal builds `lo`/`hi`
  as:
  - **full attention**: `lo[i] = 0`, `hi[i] = t` (scratch buffers `lo` / `hi`); a layer is full when there are
    no windows, `n_wa_pattern <= 0`, or `(layer + 1) % n_wa_pattern == 0`;
  - **windowed Qwen attention**: patches are already packed in merge blocks of `mg × mg`; the grid has
    `bw = gx/mg` by `bh = gy/mg` blocks, and a window is `gw × gw` blocks where
    `gw = max(1, (window_size > 0 ? window_size : 112) / p / mg)` (integer divisions, left to right). Blocks
    are reordered window by window into `block_order` (the output is later un-permuted with the same array),
    and for each window covering token range `[dst*mm, dst_end*mm)` all rows get `loW = dst*mm`, `hiW =
    dst_end*mm`. The patch coordinate arrays `oy` / `ox` are reordered with the blocks before unfolding and
    before the rotary table is built.
* **2-D RoPE** (`vit_rope`) rotates in place `x[t][h][j]` and `x[t][h][j + dh/2]` by the table entry
  `(cos, sin)` of pair `j`; ClipMetal's table has `half = dh/2` pairs per token in `[t][half][2]`:
  for `j < quarter = dh/4`, `angle = oy[t] * 10 000^(−2j/half)`, and for `j = quarter + q`,
  `angle = ox[t] * 10 000^(−2q/half)`. The first quarter carries the row position, the second the column
  position; the second half of the head is decided by the same table (`cos`, `sin` repeated in the table
  layout for the pair). The values are computed in `f64` (`pow`, `cos`, `sin`) and stored as `f32`, as Java
  does.
* **`vit_gather`** copies whole rows `out[r][c] = in[idx[r]][c]` (pixel shuffle for Idefics3). **`vit_gather_mean`**
  averages `group` source rows `out[r][c] = (Σ_g in[idx[r*group+g]][c]) / group` (Gemma 3 average pooling).
  Indices are int arrays built on the CPU and written with `putInts`.

### 28.3.4 Patch embedding and the projectors

📐 The image arrives already normalised (`Pixels { width, height, hwc }`; see chapter 12). Patch unfolding is
done on the CPU into rows of `kPad = ceil(3 p² / 4) * 4` floats: for patch `i` with coordinate
`(orderY[i], orderX[i])`, values are written in convolution order `(channel c, ky, kx)`:
`out[i*kPad + c*p*p + ky*p + kx] = hwc[((y0+ky)*w + (x0+kx))*3 + c]`, the remaining padding stays zero. The
first `gemm` projects those rows through the summed patch weights into `x[t][E]`.

* **SigLIP (`idefics3`, `gemma3`):** require `width` / `height` multiples of `p`; patches are raster
  `(i / gx, i % gx)`. Position embeddings `v.position_embd.weight` must be `t × E` (`position embeddings ...
  do not fit gx x gy patches of width E`), are cached as `pos`, and added after the patch `gemm`; optional
  `v.pre_ln` / `v.post_ln` LayerNorms surround the blocks; blocks have no rotary and full attention. Then:
  - `idefics3`: block `s = n_merge` gives `ox = gx/s`, `oy = gy/s`, `tokens = ox*oy`, `g = s*s`, pixel
    shuffle index array `idx[(by*ox+bx)*g + ys*s + xs] = (by*s+ys)*gx + bx*s + xs`, `vit_gather` into
    `shuffled[tokens][g*E]`, then `mm.model.fc.weight` `gemm` (`ldx = g*E`, `ldo = fc.rows`) and `finish` with
    grid `(ox, oy)`.
  - `gemma3`: `vit_gather_mean` with `group = s*s` into `pooled[tokens][E]`, RMSNorm with the single weight
    `mm.soft_emb_norm.weight`, and the projection `mm.input_projection.weight` transposed on the CPU from
    `[E][nOut]` to `[nOut][E]` (buffer `derived:gemma-proj`); `gemm` gives `tokens × nOut`.
* **Qwen-VL (`qwen2vl`, `qwen2.5vl`, `qwen3vl`):** require sides multiples of `p * mg`. Patch order is merge
  block order, not raster:

  ```
  for y in (0..gy).step_by(mg):
    for x in (0..gx).step_by(mg):
      for dy in 0..mg: for dx in 0..mg: append (y+dy, x+dx)
  ```

  `bw = gx/mg`, `bh = gy/mg`, `mm = mg*mg`, `tokens = t / mm`, `feat = E * mm`. With
  `n_wa_pattern > 0` the window reordering and `loW`/`hiW` arrays described above are applied to `oy`/`ox`,
  `lo`/`hi` stay full-range and each layer chooses `loW/hiW` unless `(layer+1) % n_wa_pattern == 0`. Fused
  QKV (`attn_qkv.weight` + bias) is split into three `E`-row matrices; separate `attn_q/k/v.weight` and
  biases are used when fused tensors are absent. Rotary is enabled for every Qwen block, with `theta = 10000`.
  Qwen3-VL additionally:
  - adds interpolated learned positions `v.position_embd.weight` (originally an `n × n` table of `E`-wide
    vectors) mapped to the `gx × gy` patch grid (`ClipCpu::interpolated_positions`): scale factors
    `sfy = (gy > 1 && n > 1) ? (gy-1)/(n-1) : gy/n` (same for x), `y = oy / sfy`, `x = ox / sfx`, integer
    corners clamped to `[0, n-1]`, bilinear weights clamped to `[0,1]`;
  - after a block's MLP, if the layer has `v.deepstack.N.*`, computes a deepstack feature: LayerNorm over each
    merged row of `feat = E*mm` floats (`tokens` rows), `dsFc1` `gemm` with `act = 1` (GELU tanh), then
    `dsFc2` `gemm`, writing to scratch buffer `ds<count>` of `tokens * fc2.rows` floats. The engine reads
    these after commit and returns them as `Encoded.deepstack`.
  The final merger is `gemm(x, mm.0.weight, mm.0.bias, hid, tokens, feat, w0.rows, 1, false)` then
  `gemm(hid, mm.2.weight, mm.2.bias, merged, tokens, w0.rows, w2.rows, 0, false)`; note it uses the *unpadded*
  hidden width `w0.rows` (the GPU kernel needs no stride rounding). With windows, the merged rows are put back
  in raster block order: `out[block_order[d]*dim ..] = merged[d*dim ..]`. The output grid `(nx, ny)` is
  `(bw, bh)`.
* **`finish`** commits and waits, reads `tokens * dim` f32 values from the projector output buffer, and returns
  `Encoded`; deepstack rows are read from the `ds*` scratch buffers after the commit. Buffers larger than the
  current picture are reused, so a context can encode many images.

## 28.4 A worked example

📐 The committed fixtures `rust/fixtures/media/vision/tiny/` use the same tiny projectors as chapter 24.
For `mmproj-tiny-vl.gguf` (Qwen2.5-VL): `V_E = 32`, `V_FF = 64`, `V_LAYERS = 2`, `V_HEADS = 2`,
`V_PATCH = 4`, `n_merge = 2`, `n_wa_pattern = 2`, `window_size = 8`, RMSNorm (`use_silu = true`).

1. `tiny-vl-image.rgb` is `20 × 12`; preprocessing gives a `32 × 24` normalised image. `p = 4`, `mg = 2`,
   `gx = 8`, `gy = 6`, `t = 48` patches; `kPad = ceil(3·16 / 4)·4 = 48`.
   `mm = 4`, `bw = 4`, `bh = 3`, `tokens = 48 / 4 = 12`, `feat = 32 · 4 = 128`.
2. Patch coordinate order is merge-block order: rows `0..6` grouped in pairs of rows and two-column blocks;
   with windows (`gw = max(1, 8 / 4 / 2) = 1` block wide), the `4 × 3 = 12` blocks are visited row-major and
   `block_order[d] = d` for this tiny grid. Layer 0 (`il = 0`) is windowed: each block's 4 patch tokens see only
   themselves (`loW = 4b`, `hiW = 4b + 4`, for blocks `b = 0..11`); layer 1 (`il = 1`, `(0+1+1) % 2 == 0`) is
   full: `lo = 0`, `hi = 48`.
3. Patch embedding: weights `v.patch_embd.weight + v.patch_embd.weight.1`, both `[32][48]` F32 in the fixture,
   are summed and converted to `[32][48]` half once; the `48 × 48` patch matrix `gemm` uses `m = 48`, `n = 32`,
   `k = 48`, grid `(1, 1)` with 128 threads, then adds the learned `32`-wide bias. `dh = E / heads = 16`,
   `half = 8`, `quarter = 4`, so the rotary table has `48 × 8 × 2` floats; pair `j` gets
   `inv[j] = 1 / 10000^(2j/8)` and angles `oy * inv[j]`, `ox * inv[j]`. Because `dh = 16` is not one of
   64/72/80/128, attention runs `vit_attention` with grid `(48/16 = 3, 2)` and 128 threads per head.
4. Blocks: each `gemm` grid is `((rows+63)/64, (t+63)/64)`:
   QKV parts `rows = 32` → `(1, 1)`; attention output `rows = 32` → `(1, 1)`; FFN up/gate `rows = 64` →
   `(1, 1)`; FFN down `rows = 32` → `(1, 1)`. Norms run two 256-thread groups per row for 48 rows.
   The merger maps `12` rows of `128` features through `mm.0` (`rows = 128`) with GELU tanh and `mm.2`
   (`rows = 128`) to the text model's `DIM = 128`, returning `12 × 128 = 1536` floats, `nx = 4`, `ny = 3`.
5. `mmproj-tiny-q3vl.gguf` (Qwen3-VL) uses the same 48 patches / 12 tokens, but LayerNorm (`rms = false`),
   fused QKV, a `3 × 3` position table interpolated to `8 × 6`, no windows (`n_wa_pattern = 0`, so raster
   output), and block 0's deepstack merger: LayerNorm of the `12 × 128` hidden rows, `fc1` (`128 → 128`,
   GELU tanh), `fc2` (`128 → 128`), producing one `1536`-float feature. With windows absent `block_order` is
   the identity and `out` is already raster order.

The measured differences on this Mac (`Apple M1 Pro`) are:

| Encoder | Device | max abs diff `embd` | `deepstack` | scale | Java tolerance `0.02 * max(scale,1)` |
|---|---|---|---|---|---|
| Qwen2.5-VL tiny | hardware Metal | 3.780e-3 | — | 6.852 | 0.137 |
| Qwen2.5-VL tiny | emulator (1022 kernels) | 3.780e-3 | — | 6.852 | 0.137 |
| Qwen3-VL tiny | hardware Metal | 3.192e-3 | 4.422e-3 | 5.876 | 0.1175 |
| Qwen3-VL tiny | emulator | 3.414e-3 | 4.423e-3 | 5.876 | 0.1175 |

The hardware and emulator numbers are close (the tiny Qwen3-VL embedding differs by 2e-4 between the two
because half products accumulate in slightly different orders); both are about **0.05%** of the scale, two
orders of magnitude inside the Java 2% gate. A repeat encode through the same context is deterministic to
`< 1e-4 * scale` on both devices. The CPU-vs-Java differences from chapter 24 are 2.9e-6 / 3.6e-6 (float32
CPU kernels); half weights and half activation tiles in the GPU kernels are the reason the GPU differences are
in the 1e-3 range while still satisfying the test.

## 28.5 Choosing the device and errors

📐 `VisionContext::open` calls `create_encoder`, the Rust port of `VisionEncoders.create`:

* `backend` is read from `Options::backend` (default `"cpu"`; empty behaves as `"cpu"`, as Java's `""` falls
  through to the CPU branch).
* If it is `"metal"` or `"auto"`:
  1. build `OpenOptions` via `clip_metal::open_options(opts.metal_lib)` (`backend.metal.lib` becomes the
     emulator library path when an emulator is selected; empty/blank is ignored; the device is then chosen by
     the normal `jllm-metal` rules: `JLLM_METAL_EMULATOR=1` uses the emulator library, otherwise macOS uses
     the linked Objective-C shim and other operating systems have no device);
  2. `ClipMetal::available(&opts)` is true when that device can be opened;
  3. if available and `JLLM_VISION_NO_METAL` is not `"true"` (Java
     `-Djllm.vision.noMetal=true`), try `ClipMetal::new`:
     * on success return the GPU encoder;
     * on failure with `backend = "metal"`: return the error (`InvalidArgument` mapped to `Error::Io` with the
       same message, matching `VisionContext.open` catching `IllegalArgumentException`; other Metal errors
       keep their message);
     * on failure with `backend = "auto"`: print
       `note: the vision encoder cannot use the GPU (<error>), using the CPU` and fall through;
  4. if the GPU is unavailable or disabled and `backend = "metal"`: return
     `vision.backend=metal, but the Metal library is not available` (as `Error::Io`).
* Otherwise (including `cpu`, unknown strings, and `auto` fallback) construct `ClipCpu` with
  `opts.threads > 0 ? opts.threads : available_parallelism()`. A bad encoder width (`ClipCpu::new` also
  requires a multiple of 16) is surfaced with the Java message.

No unsupported path invents output: a missing tensor, an unknown projector type, an image whose sides are not
multiples of `p` or `p * merge`, a bad width, a missing Metal kernel/pipeline, or a failed commit returns an
error from `open`/`encode`. `ClipMetal` returns the same projector validation errors as the CPU encoder (for
example `image WxH is not a multiple of the patch size p`, `image WxH is not a multiple of p*mg`,
`<file>: tensor <<name>> is missing`, `mmproj...: no patch embedding tensor`). `ClipMetal::available` is the
only yes/no probe; it never opens a shader.

## 28.6 Java class mapping

| Java | Rust | Notes |
|---|---|---|
| `vision/ClipMetal.java` (`ClipMetal`, record `W`, fields `m`, `metal`, `scratch`, `weights`, `vectors`, `derived`, `cached`, `profile`) | `vision/clip_metal.rs` (`ClipMetal`, `W`, `Inner`, `open_options`) | `profile` (`-Djllm.vision.profile`) is not ported; model + device name; `Arc<ClipModel>` instead of Java reference |
| `Metal.create(explicitLib, "", "vision.metal")` | `Metal::create(&OpenOptions, "", Shader::Vision)` | `Shader::Vision` is the embedded `vision.metal` source; explicit lib selects the emulator library in the Rust device layer |
| inline `bind`, `p`, `run`, parameter packs | `MetalKernels::{vit_gemm, vit_norm, vit_attention, vit_rope, vit_gated, vit_act, vit_add, vit_gather, vit_gather_mean}` in `jllm-metal/kernels/writers.rs` | parameter structs in `jllm-metal/params.rs`; `MetalKernels::dispatch` owns `BufHandle`/offset/param packing and the recorded-step path |
| `Metal.Buffer` and `MemorySegment.copy`/`set` | `jllm_metal::Buffer` (`write_f32`, `write_i32`, `write_bytes`, `read_f32`) | shared-memory CPU views with bounds checks; `Buffer` carries the page offset for wrapped F16 tensors |
| `weights` `IdentityHashMap<Mat, W>` | `HashMap<String, W>` keyed by `mat:<name>` / derived keys | tensor names are unique within one GGUF; avoids a Java identity map and keeps the `Arc<Bytes>` alive through `MetalKernels::wrap` |
| `vectors` `IdentityHashMap<float[], Metal.Buffer>` | `HashMap<(usize, usize), Buffer>` keyed by slice pointer/length | all slices come from `ClipModel` fields that outlive the encoder; named vectors are cached separately |
| `ClipCpu.interpolatedPositions` static helper | `ClipCpu::interpolated_positions` reused | same bilinear formula and error text |
| `VisionEncoders.create` | `vision_context::create_encoder` | `cpu` / `metal` / `auto` rules, `JLLM_VISION_NO_METAL`, fallback note |
| `VisionContext.Options` (`backend`, `threads`, `limits`, `cacheMb`, `metalLib`) | `vision_context::Options` (already existed; `metal_lib` now used) | `vision.backend` and `backend.metal.lib` via loader's existing `VisionOptions` mapping |
| `VisionTest` Metal checks (Qwen2.5-VL and Qwen3-VL encoders vs CPU) | `crates/jllm-media/tests/vision_metal.rs` | emulator and hardware GPU tests; skip when the device is absent |
| `scripts/metal-emu/kernel_tests.py` vision section | `crates/jllm-metal/tests/emu_vision.rs` | all the `vit_*` writers, including the four MMA attention instantiations; `tests/params.rs` checks the vision layouts |

## 28.7 Differences from Java and why

* **Parallel CPU loops become sequential.** Java's `convert`, `unfold` and `putFloats` use parallel streams for
  rows/patches. Rust converts and unfolds in a simple loop (the patches are tiny, and the real work is on the
  GPU). Each output element is the same f32 conversion / copy in the same order, so the buffers and results
  are identical.
* **Caches are keyed by name / slice address.** Java's `IdentityHashMap<Mat, W>` and
  `IdentityHashMap<float[], Buffer>` depend on object identity. Rust keys tensor weights by their GGUF tensor
  name, synthetic weights by derived keys, and model-owned vectors by `(ptr, len)`. Named vectors are uploaded
  once (`named_vecs`), which also avoids Java's per-encode buffer leak when `m.vecOpt("v.patch_embd.bias")`
  returns a fresh `float[]` and `vec()` inserts it into an identity map. The values in the buffers are the
  same.
* **One `MetalKernels` owns the dispatcher.** Java's `ClipMetal` calls `metal.dispatch` with its own arena of
  `ADDRESS`/`JAVA_LONG` argument arrays and a raw parameter `MemorySegment`. Rust adds small `vit_*` writers to
  `jllm-metal` instead: they pack typed `#[repr(C)]` structs through `KernelParam`, reuse `MetalKernels`'s
  dummy buffer, offset-carrying `bind`, pipeline cache and error handling, and keep all `unsafe` inside the
  existing Metal layer. This also makes the vision kernels testable through the same emulator as the LLM
  kernels. The vision structs are a standalone `standalone_kernel_params!` group (not added to the
  `KernelParams` enum of the 43 `kernels.metal` structs, which keeps `MetalParamsTest`'s count and shader loop
  unchanged).
* **`JMCmd` is `Send`.** `MetalKernels` holds `DecodeProgram`s (vectors of `JMCmd` containing raw handles) for
  replay; a vision `ClipMetal` behind a `Mutex` requires `MetalKernels: Send`. `JMCmd` is plain recorded data
  that dereferences nothing on its own, so `device.rs` adds an `unsafe impl Send for JMCmd` with a `SAFETY`
  comment; the owner still serialises all device calls through the `Mutex`.
* **`encode` takes `&self` under a `Mutex`.** `VisionEncoder` is `Send + Sync` and Java's `encode` is
  `synchronized`; the Rust context stores all mutable buffers/caches in `Inner` behind `Mutex` and serialises
  encodes for a context. The emulator's process-global state is additionally serialised by `emu_lock()` in
  tests (and callers that run two emulator contexts at once), as in `jllm-metal`'s existing emulator tests.
* **Errors are values.** Java throws `IllegalArgumentException` / `IllegalStateException`; Rust returns
  `jllm_base::Error` (`InvalidArgument` for validation, `Other(MetalError)` for device/shader errors), with the
  same message text where Java has one. `VisionContext::open` wraps validation failures as `Error::Io` like
  Java's `IOException`, so the CLI prints the same sentence.
* **Environment instead of JVM properties.** `-Djllm.vision.noMetal` is `JLLM_VISION_NO_METAL=true` (exact
  lowercase `"true"`, as Java's `String.equals`); `backend.metal.lib` arrives through `Options.metal_lib` /
  `OpenOptions`. `-Djllm.vision.profile`, `-Djllm.vision.dump` and `-Djllm.vision.inject` are not ported (debug
  hooks).
* **F16 conversion is little-endian bytes.** `f32_to_f16` is the existing `jllm_formats::halves` conversion
  tested against `Float.floatToFloat16`; bytes are written little-endian so buffers are portable between the
  macOS arm64 GPU and the emulator.
* **No pinned half-buffer copies for converted matrices.** Java creates a `Metal.Buffer` and writes rows with
  a `MemorySegment`; Rust uses the same shared `Buffer::write_bytes`; F16 tensors are wrapped zero-copy with
  the page-offset carry in `Buffer::offset` and `MetalKernels::bind`.

## 28.8 How it is checked

The committed tiny fixtures are the same as chapter 24: tiny text GGUFs and two tiny projectors
(`mmproj-tiny-vl.gguf`, `mmproj-tiny-q3vl.gguf`) with their Java-21-generated oracle files. No large real
projector or llama.cpp build is needed.

Commands run in `rust/`:

```
cargo test -p jllm-media --test vision_metal -- --nocapture
cargo test -p jllm-media --test vision_v2_v3 -- --nocapture
cargo test -p jllm-metal --test params --test emu_vision -- --nocapture
```

What each test checks:

| Test | Device | Assertions / numbers |
|---|---|---|
| `clip_metal_emulator_tiny_qwen25vl_like_vision_test` | emulator (if `rust/fixtures/cache/metal-emu/libjllm_metal_emu.dylib` is present, skips otherwise) | Qwen2.5-VL tiny: tokens/nx/ny equal CPU (12, 4, 3), 1536 floats, no deepstack, max abs diff `3.780e-3` vs CPU (scale `6.852`), threshold `0.02 * scale`; repeat encode diff `< 1e-4 * scale` |
| `clip_metal_emulator_tiny_qwen3vl_deepstack_like_vision_test` | emulator (skips if absent) | Qwen3-VL tiny: `layers[0]` deepstack only, 12 tokens, embd diff `3.414e-3`, deepstack diff `4.423e-3`, threshold `0.02 * max(scale,1) = 0.1175` |
| `clip_metal_gpu_tiny_qwen25vl_like_vision_test` | real macOS Metal GPU (ran on Apple M1 Pro; skips on non-macOS or when no Metal device) | same Qwen2.5-VL assertions, measured `3.780e-3` |
| `clip_metal_gpu_tiny_qwen3vl_deepstack_like_vision_test` | real macOS Metal GPU (skips outside macOS / no device) | same Qwen3-VL assertions, measured embd `3.192e-3`, deepstack `4.422e-3` |
| `clip_metal_rejects_width_not_multiple_of_four` | none (validation) | exact message `the encoder width 30 is not a multiple of 4` |
| `vision_backend_selection_like_vision_encoders` | current environment | when a GPU is available and not disabled, `auto` and `metal` open a `metal (` encoder; otherwise `auto` gives `cpu (2 threads)` and `metal` gives the exact Java message; `cpu` and an unknown backend give the CPU encoder |
| `vision_v2_v3.rs` (13 tests, one updated) | CPU + whatever `vision_context_errors_are_clear` selects | all V2/V3 checks still pass: CPU encoder vs Java (2.936e-6 / 3.576e-6 / 4.768e-6), M-RoPE, cache, MediaChat end to end; the metal error assertion is now conditional on `ClipMetal::available`, and `metal`/`auto` success is checked when the GPU is there |
| `emu_vision.rs` `vision_gemm_norm_elementwise_and_gather` | emulator (skips if absent) | `vit_gemm` (half weights/x, bias, silu, accumulate, padded strides) `< 2e-3`; `vit_norm` LayerNorm/RMSNorm `< 2e-5`; `vit_add`/`vit_gated`/`vit_act`/`vit_rope`/`vit_gather`/`vit_gather_mean` against f64 references; all parameter structs and grids exercised |
| `emu_vision.rs` `vision_attention_all_head_sizes` | emulator (skips if absent) | `vit_attention` for dh = 16 (full and windowed) `< 2e-5`; `vit_attention_mma_d64/d72/d80/d128` full and windowed `< 5e-3` against f64 reference attention |
| `params.rs::vision_parameter_structs_match_vision_metal` | none | parses `vision.metal`: all six `struct Vit*Params` have matching field kinds, order, names and byte sizes in Rust; no vision shader struct is orphaned |
| `params.rs::parameter_structs_match_kernels_metal` | none | existing 43 `kernels.metal` structs still match after removing `KernelParam::LAYOUT` (now a plain `KernelParam` trait with `FIELDS`/`kinds`) |

The Metal emulator was built with `sh scripts/build-metal-emu.sh` (1022 kernels, 64 s wall on this machine;
`clang++` + `python3` present); its output `libjllm_metal_emu.dylib` was copied to the git-ignored
`rust/fixtures/cache/metal-emu/` (the Linux name is `.so`; `find_emulator_library()` checks the platform
extension and `JLLM_METAL_EMU_LIB`). Tests that need it print
`SKIP: libjllm_metal_emu not found ...` and pass when it is absent. On this macOS arm64 machine the real
Metal device compiled the shim through `crates/jllm-metal/build.rs` and both hardware tests passed; on a machine
without a GPU the GPU tests print `SKIP: no Metal GPU...` / `SKIP: Metal GPU unavailable...` and pass.
`cargo clippy -p jllm-media -p jllm-metal` reports no warnings in the new or changed code (the pre-existing
`whisper_transcriber.rs` collapsible-if warning is unrelated and untouched).

## 28.9 Not done or uncertain

* **SigLIP / Gemma 3 / Idefics3 on Metal have no fixture test.** The code paths (`siglip`, `idefics3_projector`,
  `gemma3_projector`, `vit_gather`, `vit_gather_mean`, the transposed Gemma projection) are ported line by line
  from Java and compile, and the underlying kernel writers are covered by `emu_vision.rs`, but the committed
  tiny fixtures only include Qwen2.5-VL and Qwen3-VL projectors, so there is no end-to-end Metal comparison for
  Idefics3 or Gemma 3. The CPU side has the same limitation (chapter 24 §24.10).
* **F16 zero-copy weights are not exercised by the tiny fixtures.** Their projector tensors are stored as F32
  (the tests exercise the dequantize-and-convert path and all half compute), so the `GgmlType::F16` branch
  (wrapping a mapped tensor with `wrap_range`) is only exercised by the existing `jllm-metal` wrap tests / X2
  kernels, not by a tiny F16 projector. The logic mirrors Java's `wrapRange` and the conversion is tested via
  the F32 path.
* **No real-weight or llama.cpp comparison and no performance benchmark.** The tiny fixtures run in
  milliseconds; a real 1 GB projector's load time (sequential conversion in Rust vs Java's parallel conversion)
  and GPU throughput have not been measured here. `vision.metal` is the same shader source; tuning is the
  job of a later Metal backend package (X8).
* **Debug profiling hooks are not ported.** `-Djllm.vision.profile` (per-kernel timing) has no environment
  equivalent; there is no `vision.profile` counter map in `ClipMetal`. `vision.dump` / `vision.inject` were
  already left out in V3.
* **The real text backend's `forwardEmbeds` is covered by `media_parity.rs`**: the Qwen3-VL deepstack check now runs
  through `MetalBackend` as well as the CPU backend on the emulator and real hardware (`~7e-7` / `6e-7` max difference);
  the engine's other multimodal attention checks still use the mock backend in `vision_v2_v3.rs`.
* **`JLLM_METAL_EMULATOR` / library discovery follows the existing `jllm-metal` conventions.** Java's
  `-Djllm.metal.lib`/`Metal.available(explicitLib)` checked a dynamic library path on macOS; the Rust port uses
  the statically linked shim on macOS and treats `backend.metal.lib` as an emulator library path, as documented
  in chapter 7. The vision tests select devices with `OpenOptions::emulator()` / `OpenOptions { emulator:
  Some(false), lib: None }` directly so they do not depend on the process environment; `VisionContext`
  selection follows `JLLM_METAL_EMULATOR` and `backend.metal.lib` from the caller.
