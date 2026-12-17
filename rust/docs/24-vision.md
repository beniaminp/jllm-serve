# 24 Vision: projector file, CPU encoder, vision context and MediaChat

This chapter covers work packages **V2** (`ClipModel`, `Mat`, `Mmproj`, `VMath`, `ClipCpu`, `VisionEncoder`) and
**V3** (`VisionContext`, `MediaChat.render`, and the engine's `setVision` / `vision` hook) of
[docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages). The picture front end (`ImageDecoder`, `Resize`,
`Preprocess`, `ImageParts`, `ImageFetcher`, `Rgb`) is V1 and is described in
[12-media-front-ends.md](12-media-front-ends.md); the Java side of all of this is
[docs/20](../../docs/20-vision.md). The Metal encoder (`ClipMetal`) is V4 and is described in
[28-vision-metal.md](28-vision-metal.md).

Contents: [24.1 In plain words](#241-in-plain-words) · [24.2 The projector file and its tensors](#242-the-projector-file-and-its-tensors) ·
[24.3 The float kernels](#243-the-float-kernels) · [24.4 The CPU encoder](#244-the-cpu-encoder) ·
[24.5 VisionContext and MediaChat](#245-visioncontext-and-mediachat) · [24.6 A worked example with the tiny fixture](#246-a-worked-example-with-the-tiny-fixture) ·
[24.7 Java class mapping](#247-java-class-mapping) · [24.8 Differences from Java and why](#248-differences-from-java-and-why) ·
[24.9 How it is checked](#249-how-it-is-checked) · [24.10 Not done or uncertain](#2410-not-done-or-uncertain)

---

## 24.1 In plain words

🧸 The text model reads token ids. A picture is not a token: it has to be turned into a handful of **picture words** that
have the same shape as ordinary word embeddings, and those picture words have to be put into the prompt at the place
where the user wrote the picture.

Three pieces do that:

1. **The projector file** (`mmproj-*.gguf`, a GGUF whose `general.architecture` is `clip`) is the "translator's
   dictionary and brain": it stores a small vision transformer and a tiny projection network. `ClipModel` reads its
   hyper-parameters and tensors; `Mat` is one tensor seen as a matrix whose rows are dequantized only when needed.
2. **The CPU encoder** (`ClipCpu`) looks at the preprocessed picture with that transformer, merges neighbouring patches
   into fewer picture words, and outputs `tokens x dim` floats — one vector per picture word, in the text model's
   embedding width. It also computes Qwen3-VL's *deepstack* extra features.
3. **The vision context** (`VisionContext`) knows how each model family frames a picture in its chat prompt
   (`<|vision_start|>` … `<|vision_end|>`, SmolVLM's tile markers, Gemma's image tokens), keeps encoded pictures in an
   LRU so a chat does not look at the same picture twice, and computes Qwen-VL's M-RoPE positions (each picture token
   has a time, row and column position). `MediaChat.render` is the one-call path: chat template → prepared ids →
   vision context → `MediaPrompt` with embeddings, spans and rotary positions, ready for `Engine::generate_media`.

The new thing the text engine needs is only *where the embeddings enter*: the engine already has `MediaPrompt` and
`Backend::forward_embeds`; V3 attaches the vision context to `Engine` and fills that prompt.

## 24.2 The projector file and its tensors

📐 `ClipModel::open(path)` (`vision/clip_model.rs`) reads the GGUF and checks, in the Java order:

* `general.architecture == "clip"` (else an error naming the file, the actual architecture and `expected 'clip'`);
* `clip.has_vision_encoder == true` (else `has no vision encoder (an audio projector?)`);
* `clip.projector_type` (or `clip.vision.projector_type`) is one of `idefics3`, `gemma3`, `qwen2vl_merger`,
  `qwen2.5vl_merger`, `qwen3vl_merger`; an unknown one is an error listing the supported ids;
* the required keys `clip.vision.{embedding_length, block_count, attention.head_count, projection_dim, image_size,
  patch_size}` and the arrays `clip.vision.image_mean` / `image_std` (at least 3 values).

The other hyper-parameters:

| Field | Key | Default / rule |
|---|---|---|
| `n_ff` | `clip.vision.feed_forward_length` | 0 if absent |
| `eps` | `clip.vision.attention.layer_norm_epsilon` | `1e-6` |
| `act` | `clip.use_gelu` / `clip.use_silu` | GELU, else SiLU, else GELU-quick |
| `n_merge` | `clip.vision.projector.scale_factor` | 4 for Gemma 3, 2 for Qwen-VL, 1 for Idefics3; for Qwen-VL then `clip.vision.spatial_merge_size` |
| `n_wa_pattern` | `clip.vision.n_wa_pattern` | 0 |
| `window_size` | `clip.vision.window_size` | 0 |
| `image_longest_edge` | `clip.vision.preproc_image_size` | 0 |
| `min_pixels` / `max_pixels` | `clip.vision.image_min_pixels` / `image_max_pixels` | -1 |
| `feature_layers` | `clip.vision.feature_layer` | empty |

Each layer `v.blk.N.` holds optional matrices `attn_q/k/v/qkv`, `attn_out`, `ffn_up/gate/down`, optional biases and
norm vectors, and optional deepstack `v.deepstack.N.{fc1,fc2,norm}`. As in Java, if `ffn_down.weight` has `cols ==
nEmbd`, `up` and `down` (and their biases) are swapped: some exports store the two under swapped names because ggml's
`mul_mat` takes the weight's `ne[0]` as input width.

📐 **`Mat`.** A GGUF tensor in ggml order is `ne = [cols, rows, …]`, so `cols = ne[0]` is the contiguous row length
and `rows = ne[1] * …`. `Mat` keeps the tensor's `Bytes` (a slice of the mapping), the ggml type, `rows`, `cols` and
`row_bytes = type.row_bytes(cols)`. `Mat::rows(r0, n, dst, stride)` loops rows and calls
`jllm_formats::codec::dequantize_row` into `dst[i * stride ..]`, zeroing padding past `cols` (the matrix kernels want
row lengths that are multiples of `PAD = 16`). A tensor whose type `codec::can_dequantize` refuses, or whose
`rows * cols` does not equal the element count, is refused at construction with the Java message. A convolution kernel
`[kx, ky, c, out]` is viewed as the matrix `[out][c * ky * kx]` for the patch embedding (`conv_mat`).

`Mat::to_floats` materialises a whole matrix (used only for small vectors and the position table); big matrices stay
mapped and are dequantized into small scratch blocks.

## 24.3 The float kernels

📐 `vision/vmath.rs` is `vision/VMath.java`. All buffers are row-major `f32`; padded row lengths are multiples of
`PAD = 16`.

**GEMM.** `gemm(pool, W, n_out, k_pad, bias, x, n_tok, y, ldy)` computes, for `t < n_tok`, `r < n_out`:

```
y[t * ldy + r] = bias[r] (if any) + Σ_{k=0..cols} W[r, k] · x[t, k]
```

Rows of `W` are supplied by a `WeightRows` callback (`r0, n, dst` with row stride `k_pad` and zeros past the real
columns). Rust takes blocks of at most `ROW_CHUNK = 512` rows, asks the callback for them, and calls
`jllm_cpu::dense::matmul_f32` (`gemm`, the plan's dense matrix library) on that block, then adds the bias and copies the
`n_out` real rows into `y` at stride `ldy` (padding in `y` is left alone). Java dequantizes 4-row groups inside its
own pool task and runs its Vector-API tile kernel; the arithmetic is the same product in float32, only the summation
order differs.

**Attention tile.** `tile(w, wo, nw, k, x, xo, nx, out, oo, ldo)` is a `4 x 4` register tile of `dot4x4` (and a single
`dot4` for a leftover activation row) from `jllm_cpu::vector`, so every output row is bit-identical across CPUs with
the same 8-lane model. It is used for both attention products:

```
scores[i, j] = Q[i] · K[j]                  (keys × queries)
res[i, d]    = Σ_j P[i, j] · V[j, d]        (values transposed to [dh][keys])
```

**Attention.** `attention(pool, q, k, v, t, heads, dh, scale, seg_start, n_seg, out)`:

* for every head and segment, keys are copied into a padded `[nk4][dhp]` block and values transposed into
  `[dh4][nkp]` (zeros in the padding); queries are copied per head into `[t][dhp]`;
* tasks are `(head, segment, query block of 64 rows)`; for each task scores are `tile(keys, queries)`, scaled by
  `scale`, softmaxed with `jllm_cpu::vector::softmax_exp` (the same fast-exp polynomial as Java), written into a
  zero-padded probability block `P`, and `tile(values, P)` gives the head's output rows;
* a segment list of `[0, t]` is full bidirectional attention; Qwen2.5's windows are several segments.

**Norms and activations.** `layer_norm` accumulates the mean in `f64`, casts to `f32`, accumulates `d * d` in `f64`
with each `d` an `f32` difference, computes `scale = (1 / sqrt(sq / n + eps)) as f32`, then
`(x - mean) * scale * w + b` in `f32`. `rms_norm` accumulates `f64::from(x) * f64::from(x)`, computes the same scale
and `x * scale * w`. `gelu_tanh`, `gelu_quick`, `silu` use `jllm_cpu::vector::{tanh_fast, exp_fast}`; kind 0 is
`geluTanh`, 1 `silu`, 2 `geluQuick`, 3 the Abramowitz-Stegun `erf` form in `f64`. `gated` applies an activation then
multiplies elementwise; `add_to` adds in place.

**2-D RoPE.** For `dh` a multiple of 4, `half = dh/2`, `quarter = dh/4`:

```
inv[j] = 1 / theta^(2j / half)                         j = 0 .. quarter-1
angles(row, j)       = posA[row] * inv[j]              pair j in the first quarter
angles(row, qtr + j) = posB[row] * inv[j]              pair qtr+j in the second quarter
x0' = x0 cos - x1 sin ; x1' = x0 sin + x1 cos          x0 = x[j], x1 = x[j + half]
```

All writes from pool tasks are done through local buffers and a `Mutex`: the crate forbids `unsafe`, and the pool's
`Fn` body cannot borrow disjoint mutable slices directly. The computations run in parallel; only the short copy in and
out of the shared slice is serialised.

## 24.4 The CPU encoder

📐 `ClipCpu` (`vision/clip_cpu.rs`) holds `Arc<ClipModel>` and `Arc<ThreadPool>`; `new` refuses an embedding width not
divisible by 16 (`the encoder width N is not a multiple of 16`). `encode(&Pixels) -> Result<Encoded>` dispatches by
projector. `Encoded { embd, tokens, nx, ny, deepstack }`.

**Building blocks.** `lin` is `gemm` with `W.rows`; `norm` is LayerNorm/RMSNorm; `blocks` runs every visible
transformer layer in place:

```
h  = norm1(x)
q,k,v = linear(h)                (fused qkv when attn_qkv exists, split per row)
if 2-D rotary: rope2d(q), rope2d(k) with posA/posB
att = attention(q,k,v)           full over [0,t], or windows when n_wa_pattern > 0 and layer not a full layer
x += linear_o(att)
h  = norm2(x)
if gate: f2 = linear_gate(h); gated(f2, f1); f2 = linear_down(f2)
else:    f1 = linear_up(h); activate(f1); linear_down(f1)
x += tmp
hook(il, layer, x)               (Qwen3-VL deepstack)
```

Full-attention layers are `winStart == null || nWaPattern <= 0 || (il + 1) % nWaPattern == 0`. Buffers (`h, q, k,
v, att, tmp, f1, f2`) are allocated once per `blocks` call, as in Java; `ldF = pad(nFf)`.

**Patch embedding.** `unfold` flattens each patch into `3 * p * p` values in the convolution weights' order
(channel, row, column), zero-padded to `kPad = pad(3 p²)`. `patchWeights` sums the existing tensors among
`v.patch_embd.weight`, `v.patch_embd.weight.1` (Qwen's second frame kernel sees the same still pixels), or errors
`no patch embedding tensor`. `patch_embed` is one `gemm` with `[E][kPad]` weights and the optional bias.

**SigLIP (`idefics3`, `gemma3`).** Pixels must be multiples of the patch size; patch order is raster `(i/gx, i%gx)`.
Add `v.position_embd.weight` (shape must be `t x E`, else `position embeddings ... do not fit gx x gy patches of
width E`), optional pre-LayerNorm, blocks (LayerNorm, no rotary), optional post-LayerNorm, then:

* `idefics3`: pixel shuffle: each `s x s` block row becomes `feat = s² E` floats in row-major block order
  (`(ys, xs)`), then `mm.model.fc.weight`: `tokens = (gx/s)(gy/s)`, `out = feat @ Wᵀ`.
* `gemma3`: average each `s x s` block of patches (`sum * (1/s²)`), RMSNorm with `mm.soft_emb_norm.weight`, then the
  transposed projection: `mm.input_projection.weight` is stored `[in = E][out = textDim]`; Rust transposes it to
  `[nOut][E]` and runs `gemm` on `normed`.

**Qwen-VL.** Sides must be multiples of `patch * merge`. Patches are ordered **merge block by merge block**: block
rows first, within a block the `mg x mg` patches; `mm = mg²`, merged grids `bw = gx/mg`, `bh = gy/mg`. With windows
(`nWaPattern > 0`): window side in blocks is `gw = max(1, (windowSize > 0 ? windowSize : 112) / p / mg)`, blocks are
reordered in window order into `blockOrder`, `winStart` marks each window's row start, and the patch coordinate arrays
`oy/ox` are reordered the same way. Patch embedding, then for `qwen3vl` interpolated learned positions
(`interpolatedPositions`: square `n x n` table, scale factors `(g-1)/(n-1)` when `g > 1 && n > 1`, else `g/n`,
bilinear with corners aligned, clamped `dx, dy ∈ [0,1]`:
`(v00(1-dx)+v01 dx)(1-dy) + (v10(1-dx)+v11 dx) dy`) added to `x`. Optional pre-norm (RMSNorm for `qwen2.5vl_merger`,
LayerNorm for qwen2/qwen3), blocks with 2-D rotary `theta = 10000` and windows (full layers every `nWaPattern`-th),
optional post-norm. Merge: `mm` consecutive tokens form one row of `feat = mm E`; `hid = geluTanh(x @ mm.0.weightᵀ +
bias)` (padded to `pad(mm.0.rows)`), `merged = hid @ mm.2.weightᵀ + bias`; if windows were used, `merged` is put back in
raster order: `out[blockOrder[d] * dim ..] = merged[d * dim ..]`. Output `Encoded(out, tokens, bw, bh, deep)`.

**Deepstack.** For a Qwen3-VL layer with `v.deepstack.N.*`: `tokens = t / mm`, `feat = E * mm`; LayerNorm over the
merged rows, `fc1` → `geluTanh` → `fc2`; each feature has shape `tokens x projectionDim`, equal to `embd`'s shape.
The encoder returns `deepstack = Some(vec![feature per tapped layer])`; other projectors return `None`.

**Errors.** Wrong image multiple (`image WxH is not a multiple of the patch size p`, or of `p * merge` for Qwen),
missing tensors, unsupported projector types, and an `nEmbd` not divisible by 16 are `InvalidArgument` errors with
the Java wording. There is no placeholder output for an unsupported architecture.

## 24.5 VisionContext and MediaChat

📐 **`VisionContext`** (`vision/vision_context.rs`) binds a `ClipModel`, a `VisionEncoder`, the text `Tokenizer` and an
`Architecture`. `Options { backend, threads, limits, cache_mb, metal_lib }` (defaults: `cpu`, 0 = all cores,
`Limits::NONE`, 256 MB). Backend selection:

* `cpu` (and empty or unknown): `ClipCpu` with `opts.threads > 0 ? threads : available_parallelism()`;
* `metal` or `auto`: `create_encoder` checks `ClipMetal::available` (with `JLLM_METAL_EMULATOR` / `metal_lib` selection
  of [28-vision-metal.md](28-vision-metal.md)). If available and `JLLM_VISION_NO_METAL` is not `true`, it tries
  `ClipMetal`; `auto` prints Java's note and falls back to `ClipCpu` on failure. If unavailable (`metal` only, or
  `noMetal` disabled it) the error is `vision.backend=metal, but the Metal library is not available`.

Construction reads the text model's rotary sections: for `Architecture::Decoder` the first `rope_tables` entry, for
`Architecture::Qwen3Next` its `rope`; `mrope = table.mrope`, `mrope_interleaved = table.mrope_interleaved`. A
Qwen-VL projector with empty sections fails with
`the text model has no multimodal rotary sections (rope.dimension_sections), which <id> needs: it is not a Qwen-VL model`.
The placeholder token is `<image>` for Idefics3, `<image_soft_token>` for Gemma 3 (`<pad>`, else 0, when the vocabulary
lacks it), `<|image_pad|>` for Qwen-VL; missing else
`the text model's vocabulary has no <name> token, which <id> pictures use as their placeholder`. `projectionDim` must
equal `arch.core().dim`, else the "wrong mmproj file" error. The cache fingerprint is
`<mmproj file name>:<file bytes>:<minTokens>:<maxTokens>`.

**`build(ids, images)`** counts `IMAGE_MARK` (`-2`, from `?"\uFFFC"` in the chat template); a mismatch is
`the prompt has M image placeholders and N images`. For each mark it encodes the next picture:

1. cache key `SHA-256(image.hash() + "|" + fingerprint)` in lowercase hex (`image.hash()` is SHA-256 of
   `"WxH:" + pixels`); an LRU hit returns the cached `Encoded` and does not count as a new encoded image;
2. otherwise `Preprocess::preprocess(&clip.vision_params(), img, limits)`, then the family's parts:
   * `idefics3`: for each tile row `y` and column `x`, ids of
     `<fake_token_around_image><row_{y+1}_col_{x+1}>`, then the tile's chunk; newline token between tile rows;
     then `\n\n` + `<fake_token_around_image>` + `<global-img>`, the overview chunk, and a closing
     `<fake_token_around_image>`;
   * `gemma3`: ids of `<start_of_image>`, one chunk of the tile, ids of `<end_of_image>`;
   * Qwen-VL: ids of `<|vision_start|>`, one chunk, ids of `<|vision_end|>`;
3. a chunk's hash is `<key>#<index>` (index increments per tile in idefics3, 0 for single-tile families); the chunk
   stores `tokens`, `nx`, `ny`, `embd`, optional `deepstack`.

While expanding, `Part::Ids` are appended as tokens; a `Part::Chunk` appends `tokens` copies of `placeholder` and
records `Span { start, length, hash, embeds, deepstack }` and its grid `(nx, ny)`. Byte accounting is
`4 * embd.len()` plus `4 * deepstack[k].len()`; the cache evicts the oldest entry while `cacheBytes > cache_mb << 20`
and more than one entry remains. `last_encode_ms` and `last_encoded_images` report the last `build` (reset at its
start; cache hits add neither).

**M-RoPE** (`rope_positions(n, spans, grids)`), when `mrope` is non-empty:

```
next = 0; for each token position i:
  if a span starts at i with grid (nx, ny), length L:
     for j in 0..L: t[i+j] = next; h[i+j] = next + j / nx; w[i+j] = next + j % nx
     e[i+j] stays 0 (when interleaved)
     next += max(nx, ny); i += L
  else:
     t[i] = h[i] = w[i] = next; e[i] = next (when interleaved); next += 1
sections = [mrope[0], mrope[1], mrope[2]]; tailShift = n - next
```

`non_causal = projector == Gemma3 && !causal`; the Java property `-Djllm.vision.causal` becomes the environment
variable `JLLM_VISION_CAUSAL=true` in Rust. `MediaPrompt::new(tokens, spans, Some(rope), non_causal)` then assigns the
virtual ids (`2^30 | first 30 bits of SHA-256(span.hash)`) to the identity array.

**`MediaChat.render(engine, messages, thinking, images)`** (`vision/media_chat.rs`):

1. `engine.vision()` must be `Some`, else
   `this model cannot see images: no vision projector (mmproj) is loaded with it`;
2. `ids = engine.prepare_prompt(&engine.render_chat(messages, thinking, None)?)?`;
3. the trait object builds the `MediaPrompt` from `ids` and the pictures (converted to the borrowed `VisionImage`
   slices the engine crate knows; the context copies each picture into `Rgb` for preprocessing).

**Engine hook.** `jllm-engine` cannot depend on `jllm-media` (the media crate depends on the engine), so
`Engine` stores a trait object `Arc<dyn MediaVision>` defined in `engine/media.rs`:

```rust
pub struct VisionImage<'a> { pub width: usize, pub height: usize, pub data: &'a [u8] }
pub trait MediaVision: Send + Sync {
    fn build(&self, ids: &[i32], images: &[VisionImage<'_>]) -> Result<MediaPrompt>;
    fn close(&self);
}
```

`Engine::set_vision(Some(vc), owns)` / `Engine::vision()` map `Engine.setVision(v, owns)` / `vision()`;
`Engine::close` closes the context when `owns`. `VisionContext` implements `MediaVision` by converting the slices to
`Rgb` and calling its inherent `build`. `Engine::generate_media` was already in E1/E4: it validates embed support and
no prompt logprobs, feeds spans through `Backend::forward_embeds` (with deepstack slices) or
`forward_embeds_bidirectional`, calls `Backend::set_rope_positions`, and uses `MediaPrompt::identity` for prefix
cache reuse. V3 adds no kernel or engine loop change; the media path is the existing one now reachable through
`MediaChat`.

## 24.6 A worked example with the tiny fixture

The committed fixture under `rust/fixtures/media/vision/tiny/` is written by the Java 21 harness with the same
`writeText` / `writeProjector` / `writeText3` / `writeProjector3` random weights as `VisionTest`, with tokenizer
metadata added to the text GGUF and the weight tensors omitted except the `token_embd.weight` shape (so each file is
< 210 KB; the text files are 72 KB and the projector files 146 KB / 203 KB). The tokenizer has the GPT-2 byte alphabet
(ids 0…255), special tokens 256 `<|im_start|>`, 257 `<|im_end|>`, 258 `<|vision_start|>`, 259 `<|vision_end|>`,
260 `<|image_pad|>`, 261 `<|endoftext|>`, and `<unused262…>` up to 263. Dimensions: text `DIM = 128`, `HEADS = 4`,
`KV = 2`, `HD = 32`, `FF = 192`, `LAYERS = 2`; projector `V_E = 32`, `V_FF = 64`, `V_LAYERS = 2`, `V_HEADS = 2`,
`V_PATCH = 4`, `V_IMAGE = 16`, `VOCAB = 264`.

**Picture to patches (Qwen2.5-VL projector).** A 20 × 12 RGB picture (`tiny-vl-image.rgb`, Java `Random(1)`) has 240
pixels, below the default minimum of 8 tokens × 16 × 16 = 512 pixels, so `Resize.calcSizePreservedRatio` rounds it up
to a multiple of `patch * merge = 8`: target **32 × 24**. That is `gx = 8`, `gy = 6` → 48 patches; patch size 4 →
`kPad = pad(3 · 16) = 48`, and `v.patch_embd.weight + .1` gives `[32][48]` weights. Merge 2 × 2 → `bw = 4`,
`bh = 3`, **12 tokens** of width 128. The block order for windows (`gw = 8/4/2 = 1`? window size 8, patch 4, merge 2
→ `gw = max(1, 8/4/2) = 1`, `nWaPattern = 2`, so block `1` (layer 1) is a full layer, block `0` is windowed; with
`bw = 4, bh = 3`, each 1 × 1 block is its own window and `blockOrder` is the identity for this tiny grid).

**Prompt.** Prepared ids `[5, 6, IMAGE_MARK, 7, 8]` become (Java oracle, byte-for-byte equal in Rust):

```
tokens   [5, 6, 258, 260, 260, 260, 260, 260, 260, 260, 260, 260, 260, 260, 260, 259, 7, 8]
identity [5, 6, 258, 1459067395 × 12, 259, 7, 8]
```

The span is `start = 3, length = 12, hash = "c58bbf0b…36c2e6b#0"`, `embdLen = 1536` (= 12 × 128), no deepstack. The
M-RoPE sections are `[4, 6, 6]`, not interleaved, so `e = None`, `tailShift = 8`:

```
i        0  1  2 | 3  4  5  6 | 7  8  9 10 | 11 12 13 14 | 15 16 17
token    5  6 258|260 260 260 260|...         ...        |259  7  8
t        0  1  2 | 3  3  3  3 | 3  3  3  3 | 3  3  3  3 | 7  8  9
h        0  1  2 | 3  3  3  3 | 4  4  4  4 | 5  5  5  5 | 7  8  9
w        0  1  2 | 3  4  5  6 | 3  4  5  6 | 3  4  5  6 | 7  8  9
```

The picture advances the text position by `max(4, 3) = 4` (position 3 → 7), not by 12; the last token position is 9
and `tailShift = 18 - 10 = 8`. The encoder repeats itself exactly in Rust (max diff 0) and differs from Java 21 by
**2.936·10⁻⁶** max absolute (the 8-lane Rust dot vs Java's 4-lane NEON vector on this Apple machine), well below the
2·10⁻³ relative assertion.

**Qwen3-VL.** `q3vl-image.rgb` (Java `Random(3)`) goes through the same 32 × 24 target (`spatial_merge_size = 2`),
then a LayerNorm ViT with fused `attn_qkv`, a learned 3 × 3 position table resized to the 8 × 6 patch grid by
`interpolatedPositions`, GELU, and a deepstack merger on block 0 (block 1 has none). It yields 12 tokens of width 128
and one deepstack feature of 1536 floats; Java vs Rust max absolute difference is **3.576·10⁻⁶** for `embd` and
**4.768·10⁻⁶** for deepstack. Its prompt oracle has the same 12 placeholder tokens with hash
`0dbf289c…f3dca#0`, sections `[6, 5, 5]`, interleaved `true`, and `e = [0, 1, 2, 0 × 12, 7, 8, 9]` (zero inside
the picture, the text position outside).

**VMath fixture.** `vmath.json` holds Java 21 outputs for layer norm / RMS norm (3 × 16), four activation kinds, gated
and add, full and windowed attention (4 rows, 2 heads, `dh = 8`), `rope2d` (4 rows, 2 heads, `dh = 16`, positions
`(0,0), (1,0), (0,2), (2,1)`), and a 6 × 16 × 5 GEMM with bias and output stride 8 (padding stays 123.0). Rust matches
within 1·10⁻⁵ absolute for norms/activations/rope/gemm and 1·10⁻⁴ for attention.

## 24.7 Java class mapping

| Java (`vision/`, `engine/`) | Rust (`crates/jllm-media/src/vision/`, `crates/jllm-engine/src/engine/`) | Notes |
|---|---|---|
| `ClipModel` (+ nested `Projector`, `Act`, `Layer`) | `clip_model::{ClipModel, Projector, Act, Layer}` | `Projector` is the existing V1 `preprocess::Projector` re-exported |
| `Mat` | `clip_model::Mat` | owns `Bytes`, no `MemorySegment` |
| `Mmproj` | `mmproj::{is_mmproj, choose, stem, locate}` | `Settings` from `jllm-base`, `HuggingFaceHub` from `jllm-model` |
| `VMath` | `vmath::{pad, tile, gemm, layer_norm, rms_norm, gelu_tanh, gelu_quick, silu, erf, activate, gated, add_to, attention, rope2d}`, `WeightRows` | `gemm` via `jllm_cpu::dense::matmul_f32`; tiles via `jllm_cpu::vector` |
| `ClipCpu` | `clip_cpu::ClipCpu` | implements `VisionEncoder` |
| `VisionEncoder` + `Encoded` | `vision_encoder::{VisionEncoder, Encoded}` | trait is `Send + Sync` |
| `VisionEncoders` | `vision_context::create_encoder` + `clip_metal::ClipMetal` | `cpu` → CPU; `metal` → GPU or exact error; `auto` → GPU if available, CPU fallback; V4, see [28](28-vision-metal.md) |
| `VisionContext` (+ `Options`, `Part`, `Ids`, `Chunk`, `Encoded`) | `vision_context::{VisionContext, Options}` | implements `jllm_engine::engine::MediaVision` |
| `MediaChat.render` | `media_chat::render` | `MARK`, `strip_marks` stayed from V1 |
| `Engine.setVision / vision` | `Engine::set_vision / vision` + `MediaVision`, `VisionImage` | trait object avoids a crate cycle |

## 24.8 Differences from Java and why

| Java | Rust | Why |
|---|---|---|
| `Engine` stores `VisionContext` directly | `Engine` stores `Arc<dyn MediaVision>`; `MediaVision::build` takes `VisionImage<'_>` | `jllm-media` depends on `jllm-engine` for `MediaPrompt`/`Engine`; the engine cannot depend back. `VisionContext::build(&[Rgb])` remains the direct API. |
| `VMath` writes disjoint ranges from pool tasks with Vector API | local buffers + `Mutex` around shared `&mut [f32]` | `unsafe` is forbidden in new modules; the pool's `Fn` body cannot split a `&mut` slice safely. Computation is parallel; the copy is serialised. |
| `VMath.gemm` dequantizes 4-row groups in each pool task and uses its Vector tile | `ROW_CHUNK = 512` rows dequantized sequentially, `matmul_f32` (`gemm`) parallel over rows | the plan's dense library; keeps the float copy bounded (≤ 512 × kPad floats) instead of materialising a 2.7 GB F16 projector. Results differ only in float summation order. |
| Java Vector API lane count (`SPECIES_PREFERRED`, 4 on NEON, 8/16 on x86) | fixed 8-lane kernels in `jllm_cpu::vector` | same bits on every CPU here; a Java 4-lane run differs by a few 10⁻⁶ (measured 2.9–4.8·10⁻⁶ on the tiny encoders). |
| `Mat` keeps a `MemorySegment` and `GgufFile` | `Mat` owns `Bytes` (an `Arc` of the mapping) and metadata | mapping lives as long as any tensor; `ClipModel` still keeps the `GgufFile` for the directory. |
| `ClipModel.open`/`VisionContext.open` throw `IOException` for validation errors | `ClipModel` metadata errors are `Error::Io`, `VisionContext::open` maps `InvalidArgument` from construction to `Error::Io`; `ClipCpu::encode` / `VisionContext::build` return `InvalidArgument` / `Io` errors | same message texts, Rust error values; the CLI prints the same sentence. |
| `VisionContext` `synchronized` on `build`; `LinkedHashMap(..., true)` LRU | `Mutex<State>` held for the build; `VecDeque` MRU at the back | same serialisation and eviction order; simpler than a map for a handful of pictures. |
| JVM properties `jllm.vision.causal`, `jllm.vision.dump`, `jllm.vision.inject` | `JLLM_VISION_CAUSAL=true`; dump/inject not ported | Rust uses environment variables; dump/inject are debugging aids, not behaviour. |
| `VisionEncoders.create`: `auto` tries `ClipMetal` when available, prints a note on failure | `create_encoder`: `metal` opens `ClipMetal`, `auto` tries it and prints the Java note then falls back to `ClipCpu`; `JLLM_VISION_NO_METAL=true` disables the GPU | V4; details in [28-vision-metal.md](28-vision-metal.md). |
| `VisionContext.close()` closes encoder and clip model | `VisionContext::close` clears the cache; `Drop` frees the encoder/`Arc<ClipModel>` when the last owner drops | Rust ownership; `Engine::set_vision(..., owns=true)` calls `close()` on its context, and other `Arc` holders remain valid. |
| `MediaPrompt.Span` holds the encoder's `float[]` | `Span` owns a cloned `Vec<f32>` (and deepstack clones) | `jllm_engine::Span` is a plain data record; the cache still keeps the encoder output. |
| `ByteBuffer` dump of embeddings in tests | fixtures `.f32` little-endian written by the Java harness | same bytes, no Java dependencies. |

`MediaChat::render` and `VisionContext::build` return `jllm_base::Result`; `Engine` errors are mapped to
`Error::InvalidArgument` / `Io` with the Java message. The engine's `MediaVision` trait uses `EngineError` directly.

## 24.9 How it is checked

`cargo test -p jllm-media` runs the V1 tests (`tests/vision.rs`, 13 tests) and the new V2/V3 tests in
`tests/vision_v2_v3.rs` (13 tests), plus module unit tests (`vmath::tests::pad_and_activations_match_the_formulas`,
`mmproj::tests::names_and_stems`). The fixtures and the Java oracle were generated in a scratch directory with Java
21 (`--release 21 --enable-preview --add-modules jdk.incubator.vector`) using copies of the `VisionTest` writers and
the Java classes; the harness is not committed. Files under `rust/fixtures/media/vision/tiny/` (547 KB total) and
`rust/fixtures/media/vision/vmath.json` (31 KB) are committed, so the tests need no downloads. Tests that would need
large real projectors or a llama.cpp build are not present (no such fixture is in `rust/fixtures/cache/`); V1's VLM
models are tiny generated GGUFs.

What the tests assert:

| Test | Numbers / assertions |
|---|---|
| `rope_positions_like_vision_test` | `Rope::rows` without positions equals the table bit for bit; sections 2/3/3 axes and positions; interleaved 3/2/2 axes; `tailShift` rows |
| `vmath_equals_java` | `vmath.json`: layer/RMS norm, 4 activations, gated, add, full + windowed attention, `rope2d`, GEMM with bias and stride 8; max abs diff ≤ 1·10⁻⁵ (attention 1·10⁻⁴) |
| `projector_choice_like_vision_test` | `VisionTest.projectorChoice`: names, F16 match wins over Q8_0 and another model, single projector taken, `.incomplete` ignored |
| `clip_model_errors_are_clear` / `unsupported_projector_and_audio_projector_have_clear_errors` | non-clip GGUF, `clip.has_vision_encoder=false`, unknown `clip.projector_type` with the supported list |
| `mmproj_locate_finds_a_local_projector` | local `mmproj*.gguf` next to the model, `vision.enabled=false`, missing explicit name message |
| `clip_cpu_tiny_qwen25vl_like_vision_test` | projector hyper-parameters (2 layers, merge 2, window pattern 2), preprocess 32×24, 12 tokens 4×3, 1536 floats, Java diff 2.936·10⁻⁶, repeat diff 0, non-degenerate |
| `clip_cpu_tiny_qwen3vl_deepstack_like_vision_test` | deepstack only on block 0; 12 tokens; embd diff 3.576·10⁻⁶, deepstack diff 4.768·10⁻⁶; non-degenerate scale |
| `vision_context_tiny_qwen25vl_equals_java` | tokens, identity virtual ids, span start/length/hash/embd length, M-RoPE `t/h/w/e/sections/interleaved/tailShift`, `nonCausal`, `describe`, cache hit (`lastEncodedImages` 1 then 0), placeholder framing, wrong picture counts |
| `vision_context_errors_are_clear` | `metal` backend error when unavailable (or succeeds and `auto` takes the GPU when available), wrong embedding width, missing rotary sections with the Java messages |
| `vision_context_qwen3vl_interleaved_and_deepstack_equals_java` | tokens/identity/span hash, deepstack count and length, interleaved `e` zero in the picture and text position outside, sections `[6,5,5]` |
| `media_chat_and_engine_tiny_qwen25vl_end_to_end` | `MediaChat.render` == direct `VisionContext.build` over `render_chat` + `prepare_prompt`; framing/pad/virtual ids; M-RoPE grid and `tailShift`; no projector / wrong mark-count errors; mock backend receives the span's embeddings, the rope table, deterministic 8 tokens, second request `cached_tokens = len - 1`, other picture `cached_tokens = span.start`, different first-token logprob; text after the request equals a fresh engine and rope rows restored (`set_rope_positions(..., None)`) |
| `media_chat_and_engine_qwen3vl_deepstack_end_to_end` | span hash matches Java, deepstack feature passed to `forward_embeds` (first value equals span's), interleaved M-RoPE `e`, deterministic generation, cached picture |

The mock backend in `tests/vision_v2_v3.rs` is a small `Model`/`SlotState` (like the E1 mock) with `supports_embeds =
true`, a rolling row hash from token ids or embedding bits, deterministic logits and a recorder for rope calls. It
uses the tiny text model's `Architecture::core()` (dim 128, vocab 264) and the GGUF's tokenizer.

## 24.10 Not done or uncertain

* **`ClipMetal` and `VisionEncoders` GPU selection** are V4 (done; see [28-vision-metal.md](28-vision-metal.md)).
  `VisionContext` with `backend=metal` uses the GPU when available and otherwise fails with the Java message; `auto`
  uses the GPU when available and falls back to `ClipCpu`.
* **The real CPU text backend's image path**: `CpuModel` (C6a) does not implement `forward_embeds`,
  `forward_embeds_bidirectional` or `set_rope_positions`; those are C6b. The V3 engine checks therefore run on the
  existing mock backend (which supports embeds and rope), while the actual encoder and prompt/M-RoPE values are
  checked against Java 21. `VisionTest.tinyModel`'s `forwardEmbeds` == `forward(ids)`, explicit identity positions,
  bidirectional attention (Gemma 3) and Metal-vs-CPU checks wait for C6b / V4.
* **Qwen3.5 / Qwen3.8 hybrid checks** (`VisionTest.qwen35Vl`) need `Qwen3NextCpuBackend` / `ModelWeights` from C6b
  and `GgufQwenNextTest` fixtures; not ported here. The Qwen3-VL deepstack + interleaved M-RoPE pieces those checks
  exercise are ported and tested.
* **Gemma 3 projector end-to-end**: the projector path (`gemma3`, bilinear fixed-size preprocessing, average-pooling
  projector, bidirectional flag `<pad>` fallback, `JLLM_VISION_CAUSAL`) is ported from the Java code, but there is no
  small Gemma 3 projector fixture in the repository and the CPU backend has no bidirectional span yet, so it has no
  encoder fixture check. The SmolVLM `idefics3` prompt framing is likewise ported but not exercised by a tiny
  fixture (both code paths are present and compiled).
* **Real projector files / llama.cpp reference**: the `scripts/vision-llamacpp-check.cpp` comparison needs a real
  `llama.cpp` build and F16 mmproj + text GGUF files (in the git-ignored cache); none is in this worktree. The
  equivalent expectations are expressed as the Java 21 tiny-fixture checks above; real-model smoke tests skip when
  absent.
* **Hub download branch of `Mmproj::locate`** (`vision.auto-download` with a cached listing) is ported from Java but
  only the local-directory branch is tested here (no Hub access in the test); the Java behaviour of printing
  `vision: downloading ...` / `note: cannot look for ...` is kept.
* **Debug hooks**: `-Djllm.vision.dump`, `-Djllm.vision.inject` are not ported; `-Djllm.vision.causal` is
  `JLLM_VISION_CAUSAL` (environment).
* **Performance**: `VMath::gemm` dequantizes weight blocks sequentially and calls `gemm` per 512-row block; it is not
  benchmarked against Java's Vector-API encoder. The attention path uses the safe local-buffer/Mutex pattern; the
  tiny fixtures finish in milliseconds, but a large projector may be slower than Java's thread-local tiling.
