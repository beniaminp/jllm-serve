# 25 Diffusion stack: operations, text encoders, samplers, UNet and VAE

This chapter covers work packages **D1** (`Ops`, `CpuOps`), **D2** (`ClipTokenizer`, `ClipText`, `UnigramTokenizer`,
`Umt5Encoder`) and **D3** (`Rng`, `Scheduler`, `UNet`, `Vae`) of `crates/jllm-media/src/diffusion/`. The Java side —
the denoising idea, latent space, classifier-free guidance, the samplers and the architecture drawings — is
[docs/22](../../docs/22-image-generation.md); the AnimateDiff motion adapter and the video pipeline are
[docs/23](../../docs/23-video-generation.md). The plan is [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages).
Text tokenization in general is [chapter 3](03-tokenizer.md), the dense products are [chapter 5](05-cpu-kernels.md), and
the front ends already ported are [chapter 12](12-media-front-ends.md). Rules for the files: [AGENTS.md](../AGENTS.md).

Contents: [25.1 In plain words](#251-in-plain-words) · [25.2 Map of the files](#252-map-of-the-files) ·
[25.3 Operations and layouts](#253-operations-and-layouts) · [25.4 Text front ends](#254-text-front-ends) ·
[25.5 Random numbers and schedulers](#255-random-numbers-and-schedulers) · [25.6 UNet and VAE](#256-unet-and-vae) ·
[25.7 Differences from Java and why](#257-differences-from-java-and-why) ·
[25.8 How it is checked](#258-how-it-is-checked) · [25.9 Not done and uncertain](#259-not-done-and-uncertain)

---

## 25.1 In plain words

🧸 Drawing with a diffusion model happens in three separate rooms. In the *reading room* a small tokenizer and a
transformer turn a sentence into a row of 77 vectors. In the *painting room* a UNet looks at a noisy little sketch and
the sentence and guesses which noise is wrong; a scheduler removes a little of that noise and repeats. In the *darkroom* a
VAE develops the finished sketch into a full-size picture. D3 ports the painting room, the scheduler and the darkroom; D2
ports the reading room; D1 ports the box of brushes and arithmetic every room uses: matrix products, convolutions, group
and layer norm, attention, SiLU / GELU, resize and layout operations.

The Rust code runs the same numbers in the same channels-last layouts and on the same shapes, so a tiny model's
embeddings, UNet output, VAE pixels and sampler trace can be compared stage by stage with Hugging Face diffusers and with
the Java engine. The CPU path is the float32 reference; the Metal kernels (`MetalOps`) are package D7 and are not here.

## 25.2 Map of the files

📐 `jllm_media::diffusion`:

| Java (`org.robomiri.jllm.diffusion`) | Rust (`crates/jllm-media/src/diffusion/`) | What it holds |
|---|---|---|
| `Ops`, `Tn` | `ops.rs` | the `Ops` trait, `Tensor` (Java `Tn`), `Kind`, `Act` |
| `CpuOps` | `cpu_ops.rs` | float32 CPU reference: im2col + `gemm`, norms, attention, activations, layout ops |
| `Checkpoint`, `Loader` | `checkpoint.rs` | component folder, `config.json` helpers, `[.fp16]` / shard selection, weight loader |
| `Rng` | `rng.rs` | counter-based SplitMix64 and Box–Muller normals |
| `Scheduler` | `scheduler.rs` | Euler, Euler ancestral, DPM-Solver++ 2M (Karras), DDIM; sigmas and updates |
| `ClipTokenizer` | `clip_tokenizer.rs` | CLIP byte-level BPE (`vocab.json` + `merges.txt`, NFC, literal `!` rules) |
| `UnigramTokenizer` | `unigram_tokenizer.rs` | UMT5 / T5 SentencePiece Unigram from `tokenizer.json`, using `jllm-tokenizer`'s trie and Viterbi |
| `ClipText` | `clip_text.rs` | CLIP text transformer (`CLIPTextModel` / `with projection`), SDXL `hidden_states[-2]` and pooled EOS |
| `Umt5Encoder` | `umt5_encoder.rs` | UMT5 encoder with float and per-row int8 (`q8`) weights and the `jllm-q8.bin` / `.json` cache |
| `UNet` | `unet.rs` | `UNet2DConditionModel` for SD 1.x / 2.x / SDXL and the AnimateDiff motion adapter |
| `Vae` | `vae.rs` | `AutoencoderKL` encoder/decoder with overlapping tiled decode and encode |

`Checkpoint`, `Loader`, `Rng`, `Scheduler`, `ClipTokenizer`, `UnigramTokenizer`, `ClipText`, `Umt5Encoder`, `UNet` and
`Vae` are re-exported at `jllm_media::diffusion`; the `Tensor`, `Ops`, `Kind` and `Act` names are shared by all of them.
`Checkpoint` and `Loader` are ported because the networks read their tensors and `config.json` through them (Java
`UNet`, `Vae`, `ClipText` and `Umt5Encoder` all use them).

## 25.3 Operations and layouts

📐 **Tensors.** `Tensor` is `{ shape: Vec<usize>, data: Arc<Vec<f32>> }`. It is channels-last throughout, as Java's
`Ops` contract says:

* image batch `[B, H, W, C]`, token sequence `[B, L, C]` or `[rows, C]` (`rows` is the product of all but the last
  dimension);
* convolution weight `[Cout, kh, kw, Cin]` (the checkpoint's `[Cout, Cin, kh, kw]` is transposed by `weight(..., Conv)`
  in the same four nested loops as Java);
* linear weight `[out, in]`, vector `[N]` (bias, norm scale, tables).

Clone shares the storage (`Arc`), matching Java's reference sharing; dropping the last handle replaces `Ops.free`, so
there is no explicit `free`/`close` in Rust.

**Linear and convolution (`linear`, `conv2d`).** Java packs weights into off-heap panels and runs a 4-row × 4-vector
micro-kernel (`CpuOps.micro`). Here `CpuOps` keeps the weight row-major `[N, K]` and calls
`jllm_cpu::dense::matmul_f32` (the `gemm` crate of docs/30 §30.5, single-threaded inside `ThreadPool` tasks). A
convolution is the same product over an im2col patch matrix:

```
Y[m, co] = Σ_k A[m, k] · W[co, k]
m = (b, oy, ox),  k = (ky, kx, ci),  W row = weight transposed to [Cout, kh, kw, Cin]
A[m, (ky,kx,ci)] = x[b, oy·stride − padT + ky, ox·stride − padL + kx, ci]   (0 outside the picture)
```

`conv2d` gathers a tile of `MB = 32` output rows into a scratch buffer, multiplies it with `gemm`, and applies the
Java epilogue in order: `+ bias`, `+ chanBias[(row / (Ho·Wo))·Cout + co]`, the activation, `+ residual`. A 1×1
convolution with stride 1 and no padding skips im2col and multiplies the input rows directly, as Java does.

*Worked example (the plain convolution test).* Input `[1, 4, 5, 3]`, kernel `[5, 3, 3, 3]`, stride 1, padding 1 on
all sides: `Ho = Wo = 4`, `M = 16`, `K = 3·3·3 = 27`, `N = 5`. Output has `16 · 5 = 80` numbers and `2·16·27·5 = 4 320`
multiply-adds. Output pixel `(0,0)` sees the 3×3 window centred at input `(0,0)`; its top row and left column are
zeros, its nine 3-channel patches are copied in `(ky, kx, ci)` order into one 27-number row of `A`, and the five
weight rows are the same order. The Java dump (`conv_0`, with channel bias and residual) and the Rust product agree
to `0.0` on this and on the strided `[2,6,5,2]→[4]` and 1×1 `[1,3,4,5]→[7]` fixtures: `gemm` happens to sum these
small products in the same order.

**Normalisation.** Group norm, layer norm and RMS norm are the Java loops line for line: two double accumulations,
the mean rounded to `f32` before the variance (Java's `float mean = (float)…; double d = x − mean`), then
`rstd = (float)(1 / sqrt(var + eps))`, and the affine float arithmetic in the same order. `group_norm_samples` reads
the tensor as `samples` items of `rows / samples` positions, which the video motion modules use over frames. The
worked example of docs/22 §22.3 is in `cpu_ops_scalar_references`: four channels in two groups across two pixels,
`group 0` values `[1,3,3,5]` give mean 3, variance 2, normalised `−1.41421, 0, 0, +1.41421`; `group 1` values
`[10,14,12,18]` give `−1.18322, +0.16903, −0.50709, +1.52128` (in pixel-major channel order, with `eps = 1e-5`).
The Java dump test covers `silu` true/false and the samples variant.

**Attention.** `softmax(q kᵀ / √hd) v` per batch and head, causal when asked:

```
s[j] = dot(q[i], k[j]) · (1/√hd)        j < min(lk, i+1) when causal
p[j] = exp(s[j] − max s) / Σ exp(...)
out[i] = Σ_j p[j] · v[j]
```

Java uses a 16-query block task and a Vector-API dot with a fixed butterfly sum; Rust uses the scalar loop with the
same `f32` operations (`f64::exp` rounded to `f32` for the softmax, as Java calls `Math.exp` on a `double`). The
Java dump of a `[2,5,7,2×4]` cross-attention and a `[1,6,6,3×5]` causal attention differs by at most `5.96e-8` /
`1.19e-7` (relative `1.59e-7` / `1.25e-7`), i.e. only the summation order.

**Other operations.** `geglu` is `x[:, :n] · gelu(x[:, n:])` with the rational `erf` (error < 7e-8) shared with the
GPU kernels; `silu` uses `x / (1 + exp(−x))` with `f64::exp` rounded to `f32`. `quick_gelu`, `gelu_tanh` and all
four activations are in `cpu_ops::{gelu, erf, silu, activate}`. `upsample2x`, `concat`, `swap_axes`, `frame_shift`,
`rows`, `stack`, `add_rows`, `rms_norm`, `rope`, `modulate` and `gated_add` are the Java index loops, each with a
`1e-5`-relative Java-dump check (`max diff 0.0` on all of them). `upsample_conv` is the Java default: 2× nearest
upsampling then a 3×3 padding-1 convolution.

## 25.4 Text front ends

📐 **`ClipTokenizer`.** The Java regex pattern is compiled through `jllm_tokenizer::jregex` with a prefix `(?i)`, and
the Java default ASCII `\s` is written out as `[ \t\n\x0B\f\r]` because `jregex` otherwise uses Unicode
`White_Space`. Text is NFC-normalised (`unicode-normalization`, already a dependency of `jllm-tokenizer`), ASCII
white-space runs collapse to one space, it is lower-cased and `strip`ped with Java's `Character.isWhitespace` rule
(`crate::javastr`), then the word pattern cuts it. Each word's UTF-8 bytes go through the GPT-2/CLIP printable byte
table, the last symbol gets `</w>`, and the lowest-rank adjacent pair is merged left to right until no merge applies.
The result is `BOS, ids…, EOS`, padded or truncated to `model_max_length` with the `pad_token` (`<|endoftext|>` for
CLIP ViT-L, `!` for OpenCLIP). `added_tokens_decoder` entries with `normalized: false` (OpenCLIP's `!`) are matched
in the raw text first, longest first, as Java does. Worked check (`tok_cases` of `ref-txt2img-euler`):
`"<|startoftext|>hello<|endoftext|> world!!"` becomes `632, 632, 104, 101, 108, 108, 367, 633, 119, 111, 114, 108,
356, 33, 289, 633, 633, …` (padded to 77 entries); the empty string is `632, 633, 633, …`.

**`UnigramTokenizer`.** The `tokenizer.json` `model.type` must be `Unigram`; pieces, scores and first-wins ids are
loaded into the existing `jllm_tokenizer::unigram::Unigram` (the trie + Viterbi of chapter 3). The Java wrapper's
pre-processing is ported around it: ASCII space runs ` {2,}` collapse to one space, spaces become `▁`, a leading
`▁` is prepended when absent, the text is split at every `▁` (one word per piece), each word is segmented by the
Viterbi pass (consecutive unknown characters fuse into `unk_id`, which is the Java `-1` → `unk` rule), and `</s>`
(id 1) is appended. The 14 cases of `ref-wan-t5` (accents, CJK, emoji, runs of spaces, empty, 40 `a`s, 50 `x`s) all
match token for token.

**`ClipText`.** Loading is `Checkpoint.open(dir, "model")` with the `text_model.` prefix detection; the architecture is
token + learned position embedding, `L` pre-norm layers with causal self-attention and `Linear → act → Linear` MLP,
a final layer norm, and an optional `text_projection`. `encode(ids, skip_layers, final_norm, pooled)` reproduces
Java's SDXL selection: with `skip_layers > 0`, `kept` is the tensor entering layer `layerCount − skip_layers` (the
Java implementation's `hidden_states[-2]` for `skipLayers = 1`); if `pooled`, the pooled vector is the projected row
with the largest token id of the **last-layer** state after final norm, while `selected` is still the skipped layer,
not final-normed unless `final_norm` asks. The `hidden_act` config key picks `QuickGelu` (`quick_gelu`) or `Gelu`.
Tiny SD 1.x final-norm text (`[2,77,32]`) is within `3.83e-7` relative of diffusers; SDXL's concatenated two-encoder
text (`[2,77,80]`) is `5.14e-7` and its pooled `[2,40]` is `2.27e-7`.

**`Umt5Encoder`.** The config must say `feed_forward_proj = "gated-gelu"` and dimensions must be multiples of 32;
other configurations return an error naming the folder. Encoding is the Java loop: embedding lookup, RMS norm, q/k/v/o
with **no** `1/√d` scaling, per-head attention with T5's bidirectional relative-position bias table
`bias[bucket(j − i) · heads + h]`, gated GELU feed-forward, residual adds, final RMS norm. `bucket(rel)` uses
`nb = buckets/2`, exact buckets up to `nb/2`, then logarithmic buckets whose ratio is
`ln(r/maxExact) / ln(maxDistance/maxExact) · (nb − maxExact)`; e.g. with the tiny config `buckets=32,
maxDistance=128`: `bucket(0)=0`, `bucket(3)=3`, `bucket(8)=24`, `bucket(−8)=8`.

Linear layers are either float or quantized per row in groups of 32: `s = max|x| / 127` (float), `q = clamp(round(x/s),
−127, 127)` as `i8`; the dot product multiplies `f32(q) · x`, sums the 32-value group, and adds `s · group sum` over
groups. The int8 cache is the Java wire format: `jllm-q8.bin` holds each of the 14 linear tensors of the 2-layer tiny
encoder as `[n][k]` bytes, followed by its `[n·k/32]` little-endian `f32` scales, each new section aligned to 64
bytes; `jllm-q8.json` records `{version:1, group:32, sources:[{file,size,modified}], bytes, tensors:{name:{n,k,q,s}}}`.
Worked tiny example: the first q weight `32×32` has `q=0`, `s=1024` (1024 bytes rows, 128 bytes of 32 scales); the next
tensor starts at `q=1152` (`align(1024+128)`), and the whole file is 23 040 bytes. Rust writes the same bytes as the
Java 21 cache fixture (both `.bin` and `.json` byte-identical in `umt5_cache_matches_java_files`), and reads a
Java-written cache to the same embeddings.

## 25.5 Random numbers and schedulers

📐 **`Rng`.** Counter-based SplitMix64, exactly the Java `long` wrapping arithmetic:

```
out_i = mix(seed + i · 0x9E3779B97F4A7C15)          (i = 1, 2, …)
mix(z): z = (z ^ z>>30) · 0xBF58476D1CE4E5B9
        z = (z ^ z>>27) · 0x94D049BB133111EB
        z ^ z>>31
u = ((out >>> 11) + 0.5) · 2⁻⁵³
(r, θ) = (√(−2 ln u₁), 2π u₂);  z₀ = r cos θ, z₁ = r sin θ  (f32)
```

`normal(n)` keeps the second value of an odd call as `spare` for the next call. All multiplies/adds use wrapping
arithmetic (`u64`), shifts are unsigned. Seed 42's first eight numbers are `0.41471976, 0.65268123, −0.89188623,
1.3268336, 1.729593, −1.8834168, 0.54562044, −1.6568358`; seed 7's first five match the numpy twin
(`1.3649923, 0.14452122, …`). The 200 000-draw mean/variance check and the `noise.f32` files of both tiny references
match exactly (`max diff 0`).

**`Scheduler`.** The Java constructor's config keys and defaults are kept: `num_train_timesteps` (1000),
`beta_start`/`beta_end`, `beta_schedule` (`linear`, `scaled_linear`, `squaredcos_cap_v2`), `_class_name` deciding the
default `timestep_spacing` (`leading` for PNDM/DDIM/DDPM, else `linspace`), `steps_offset`, `prediction_type`
(`epsilon` / `v_prediction`), `clip_sample`, `clip_sample_range`, `set_alpha_to_one`. The sigma table keeps Java's
`float` rounding points (`cum *= 1 − (float)beta`, `alpha = (float)cum`, `sigma = (float)√((1−α)/α)`).
`set_timesteps` implements the `linspace` / `leading` / `trailing` formulas, the DPM++ variant with `n+1` linspace
or `ratio = trainSteps/(n+1)`, and Karras sigmas with `ρ = 7` and `_sigma_to_t` inverse interpolation.
`scale_input`, `add_noise`, `predict_original`, `step` (Euler, Euler ancestral with fresh noise, DPM-Solver++ 2M
first/second order with `prevX0` and `lowerOrderNums`, DDIM with `eta = 0`) are the diffusers updates from docs/22 §22.7.

Worked example from the tiny SD 1.x schedule: four `trailing` steps are timesteps `999, 749, 499, 249` and sigmas
`14.6146, 4.0817, 1.6129, 0.6932, 0`; the schedule at timestep 499 is `σ = 1.6129`. The linear-spacing 3-step tiny
Euler config and the 3-step/4-step `ref-txt2img-*` configs produce the same sigma tables as Java. The `java_misc.json`
dump checks 15 configurations (Euler / Euler-a / DPM++ 2M / DPM++ 2M Karras / DDIM, all spacings, both prediction
types, clipped DDIM, `squaredcos_cap_v2`, `addNoise`, `predictOriginal`, `scaleInput` and every step's state) within
`1e-6` relative; DDIM's `linspace 4/25` and `leading 4` timesteps reproduce `VideoTest.scheduler` exactly.

## 25.6 UNet and VAE

📐 **`UNet`.** `UNet::new(&ops, dir)` reads `diffusion_pytorch_model[.fp16].safetensors` through `Checkpoint` and
builds the Java record tree: time MLP, optional SDXL `add_embedding` (`text_time` conditioning on pooled text plus
sinusoidal embeddings of `[h, w, 0, 0, h, w]`), `conv_in`, down blocks of ResNet / Transformer layers with optional
strided downsamplers, the middle ResNet → Transformer → ResNet, up blocks with skip concatenation and optional
`upsample_conv`, final group norm + SiLU + `conv_out`. The `attention_head_dim`/`num_attention_heads` naming quirk,
`use_linear_projection`, `transformer_layers_per_block` lists, `flip_sin_to_cos` and `freq_shift` are config-read
exactly as Java. Unsupported conditioning keys (`time_cond_proj_dim`, `class_embed_type`, `num_class_embeds`,
`encoder_hid_dim_type`, other addition embeddings), `time_embedding_type` or `resnet_time_scale_shift` return an
`IOException`-equivalent error before loading weights.

Shapes of one tiny SD 1.x call (batch 2 guidance, latent `[2,8,8,4]`, 3 blocks of 16/32/32 channels): `[2,8,8,4] →
conv_in [2,8,8,16] → down blocks (skips) → mid → up blocks → [2,8,8,4]`; the output matches diffusers `unet_out.f32`
within `1.35e-6` relative. SDXL's tiny model (`use_linear_projection`, `text_time`, 2 transformer layers in the deep
blocks) matches within `1.30e-6`. `attach_motion(dir)` loads the AnimateDiff adapter: group norm over the whole clip
with `samples = B`, `swap_axes` to `[B·H·W, F, C]`, two temporal self-attentions with the learned/sinusoidal
positions added after norm (`add_rows`), GEGLU feed-forward, swapped back and residual-added. With the tiny adapter
(`max_seq_length = 8`) on 3 × 64×64 frames, `forward(sample, t, cond, 3)` matches diffusers `unet_out.f32` within
`1.19e-6`; frames > 1 without an adapter, frames beyond `max_seq_length`, and attaching a second adapter are clear
errors.

**`Vae`.** The encoder and decoder mirror Java: `conv_in`, ResNet stages with strided/asymmetric `(0,1,0,1)` encoder
downsampler, mid block with one-head attention (legacy `query/key/value/proj_attn` and modern `to_q/...` names are
both accepted), `quant_conv` / `post_quant_conv` when present, 2× `upsample_conv` in the decoder, group norm + SiLU
and `conv_out`; `encode` turns the two-channel-group `conv_out` into `mean` and `std =
exp(0.5 · clamp(logvar, −30, 20))`. Tiny `vae_z.f32` (scaled by 1/0.18215) decodes to within `1.70e-6`; encode mean
and std are within `2.25e-6` and `3.52e-7`. The latent-to-pixel factor is `scale = 2^(blocks−1) = 8` for the 4-block
VAE, so `[1,8,8,4]` decodes to `[1,64,64,3]`.

**Tiling.** `decode_tiled` (and the same plan in `encode`) reproduces the Java blending: tile size `tile_latents`
(default 128), overlap `tile_overlap` (default 8), step `tile_latents − tile_overlap`, blend width
`tile_overlap · scale` pixels. Edge pixels of tiles that touch a neighbour get the linear ramp `(k + 0.5)/blend`;
the canvas accumulates weighted values and divides by the summed weights per pixel. Worked check from
`DiffusionTest.tiling`: with tile size 6 and overlap 2, latent sizes `12×10`, `9×17`, `6×6` and `30×7` decoded through
a pure per-pixel decoder equal the whole decode to `< 1e-5`; a real tiled encode produces finite `[1,12,10,4]` mean
and std. (`Vae::decode_tiled` returns `Result` because tile decoding on a device can fail; Java's interface method
cannot.)

## 25.7 Differences from Java and why

| | Java | Rust | Why |
|---|---|---|---|
| CPU product | packed off-heap panels, 4-row × 4-vector micro-kernel | row-major weights + `jllm_cpu::dense::matmul_f32` (`gemm`, single-threaded in pool tasks) | docs/30 §30.5 names `gemm` for dense f32 media weights; no off-heap layout/`MemorySegment` needed |
| `unsafe` | FFM `Arena`/`MemorySegment` for weights and UMT5 cache mmap | none in the diffusion modules (`#![forbid(unsafe_code)]`); UMT5 cache is one owned `Vec<u8>` with byte ranges per layer | safety rule for new modules; real 4.6 GB cache would need a safe mapped-buffer wrapper in a later package |
| tensor lifetime | `Ops.free(Tn)` and `held` identity set for skips | `Tensor` owns `Arc<Vec<f32>>`; clones share storage, last drop frees; no `free`/`close` | ownership replaces manual free; cheap skip clones |
| vector lanes | Vector API preferred width; attention/dot use `laneSum` butterfly; fused dot products | scalar f32 loops in attention, norms, UMT5; `gemm` summation order for dense products | values agree within `1e-5` (observed `≤ 1.9e-6` on small tests; attention `≤ 1.6e-7`); no SIMD intrinsics in these modules |
| CPU attention | 16-query parallel block tasks | plain loops | correctness reference; tiny fixtures and modest images; flash attention belongs to the Metal path/D7 |
| `Umt5Encoder` cache | `FileChannel.map` + `MemorySegment`, free-space check before write | `fs::read` whole cache into `Arc<Vec<u8>>`, no free-space probe, write failure warns and removes `.partial` | safe API only; same bytes and validation; the free-space skip is a documented difference |
| text cache/dot | `IntStream.parallel`, 128-bit Vector API FMA | sequential scalar loops | same shapes and rounding order at the group level; tested q8 within `5e-2` |
| `Checkpoint` | `SafeTensors` object list + `LinkedHashMap` | cloned `jllm_formats::safetensors::Tensor` views in a `HashMap`, file list kept for cache `sources` | shares mmap `Bytes`, avoids holding duplicate file handles |
| errors | `IllegalArgumentException` / `IllegalStateException` / `IOException` | `jllm_base::Error::InvalidArgument` / `Io` (Java message text where practical) | workspace error type; callers can tell unsupported configs from bad input |
| `Vae.decodeTiled` | interface `TileDecoder` with no throws | closure returning `Result<Vec<f32>>` | device errors are values |
| `UNet.attachMotion` | `synchronized` method | `&mut self`, so the borrow checker serialises mutation | no hidden lock; same one-adapter rule |
| CLIP regex | `Pattern.CASE_INSENSITIVE` without Unicode character class | `jllm_tokenizer::jregex` with `(?i)` and explicit ASCII `\s` class | `jregex` assumes Java's `UNICODE_CHARACTER_CLASS`; the explicit class keeps the default Java meaning |
| CLIP Unicode tables | JDK 21 Unicode 15 | current Rust/`unicode-normalization` tables | same caveat as [chapter 3](03-tokenizer.md#35-utf-8-and-utf-16); fixture corpus avoids newly assigned characters |
| `UnigramTokenizer` | standalone Java Viterbi over a `HashMap` | `jllm_tokenizer::unigram::Unigram` trie + Viterbi, same wrapper | one shared Unigram implementation; tie-breaking and unknown fusing are the same |
| `ClipText` / `UNet` / `Vae` ownership | `close()` frees device weights; `Tn` references | weights are `Tensor` fields, dropped with the struct; no explicit close | Rust ownership |

## 25.8 How it is checked

`cargo test -p jllm-media --test diffusion`: **17 tests** in `crates/jllm-media/tests/diffusion.rs`, all passing
(`cargo test -p jllm-media` also runs the existing audio/vision/whisper suites; see the note below). The diffusion
fixtures are in `rust/fixtures/media/diffusion/` (2.7 MB; every committed file is below 1 MB). The `tiny-sdxl/unet`
weights are the one exception that was intentionally left in the repository's `src/test/resources/diffusion` and
read in place, with the SDXL UNet check skipped when absent, because that single file is 1,045,040 bytes:

| Fixture | What it is |
|---|---|
| `repo/tiny-sd/`, `repo/tiny-sdxl/` (without `unet/`), `repo/tiny-wan/text_encoder` + `tokenizer/tokenizer.json`, `repo/tiny-motion-adapter/` | copies of the Java test resources made by `scripts/diffusion/make-tiny*.py` and `make-tiny-wan.py`: tiny random CLIP/UMT5/UNet/VAE/AnimateDiff weights and tokenizer files |
| `ref/ref-txt2img-euler/`, `ref/ref-txt2img-dpm/`, `ref/ref-video-euler/`, `ref/ref-wan-t5/` | the Hugging Face diffusers/transformers reference stage files (`text`, `pooled`, `noise`, `unet_in/out`, `vae_*`, `text`, `ids`, `ref.json`) used by the Java `DiffusionCompare` / `VideoCompare` / `WanCompare` tests |
| `ops_java.json` | 39 Java 21 `CpuOps` outputs over deterministic 1 000-step inputs: all activations, linear (all 5 acts + bias/residual), three convolutions (plain, strided/asymmetric, 1×1, no-bias), upsample-conv, group/layer/RMS norms, attention causal/non-causal, elementwise/layout ops and transformer layer ops |
| `java_misc.json` | Java 21 `Rng` sequences (5 cases, spare carry-over) and 15 `Scheduler` configurations × timesteps/sigmas/init sigma/scale/add-noise/predict/step outputs |
| `umt5_java/jllm-q8.bin`, `jllm-q8.json` | the Java 21 UMT5 int8 cache written on the tiny Wan encoder source (23 040 bytes plus its index), used to prove byte-identical Rust writing and Java-cache loading |

| Test | Oracle and numbers |
|---|---|
| `cpu_ops_match_the_java_dumps` | Java 21 `CpuOps` (original classes copied to a scratch directory with a small `VectorKernels`/`SafeTensors` stub so they compile with JDK 21; harness not committed). 39 cases: **all `max |diff| = 0.0`** except attention `5.96e-8` / `1.19e-7`; relative max `≤ 1.59e-7` against the `1e-5` limit |
| `cpu_ops_scalar_references` | hand checks: group norm worked example (4 channels/2 pixels), conv2d im2col + gemm against the direct sum (max `< 1e-4`), linear + exact GELU + residual against a naive loop |
| `clip_tokenizer_equals_refs` | `tok_cases` + prompt/negative ids of `ref-txt2img-euler` (pad 633) and `ref-txt2img-dpm` (SDXL, pad 33, literal `!`); all 77-id vectors exact |
| `unigram_tokenizer_equals_ref` | 14 `ref-wan-t5` cases, ids exact, EOS 1 |
| `clip_text_equals_diffusers` | diffusers text embeddings: SD 1.x relative max `3.83e-7`; SDXL two-encoder text `5.14e-7`, pooled `2.27e-7` (limit `1e-5`) |
| `umt5_equals_transformers` | transformers `emb.f32`: float relative max `3.37e-7`; int8 `q8` relative max `1.19e-2` (WanTest limit `5e-2`) |
| `umt5_cache_roundtrip` | write / read / source mtime invalidation / truncated `.bin` / old index version / float mode never reads cache; cached embeddings equal fresh bits |
| `umt5_cache_matches_java_files` | Java-written cache accepted, Rust-written `.bin` and `.json` byte-identical to the Java fixture |
| `rng_equals_numpy_twin_numbers` | DiffusionTest Rng vectors (seed 7 across odd draw, seed −1), 200 000 draws mean within 0.01, variance within 0.02 |
| `rng_and_scheduler_match_java_dump` | Java 21 `Rng`/`Scheduler` dump: 5 RNG arrays (tolerance `1e-6`), 15 scheduler configs, timesteps/sigmas/init sigma/scale/add/predict/each step state within `1e-6` relative |
| `scheduler_ddim_and_names_match_video_test` | `VideoTest.scheduler`: DDIM linspace 4/25 and leading 4 timesteps, add-noise/predict round trip, `Kind.parse` |
| `scheduler_euler_sigmas_match_sd_turbo` | trailing 4 steps 999/749/499/249, sigmas 14.6146/4.0817/1.6129/0.6932/0, σ at timestep 499 = 1.6129 |
| `noise_refs_match_rng` | `noise.f32` of both refs: max diff `0.0` |
| `unet_equals_diffusers` | tiny SD `unet_out.f32` relative max `1.35e-6`; tiny SDXL `text_time` / linear projection `1.30e-6` |
| `unet_motion_equals_diffusers` | tiny SD + tiny MotionAdapter, 2×3 frames `unet_out.f32` relative max `1.19e-6`; error checks for missing adapter, too many frames, second attach |
| `vae_decode_encode_equals_diffusers` | decode `1.70e-6`, encode mean `2.25e-6`, std `3.52e-7` (limit `1e-5`) |
| `tiled_vae_decode_is_exact_for_a_per_pixel_function` | DiffusionTest.tiling pure decoder, 4 sizes `< 1e-5`; tiled encode shape/finite check |

**`KernelBench`.** `crates/jllm-media/examples/diffusion_kernel_bench.rs` is the CPU port of `KernelBench.java`
(same linear / 3×3 convolution / attention / group-norm shape lists and GFLOP/s / GB/s formulas). It accepts
`[f32] [iterations] [sections]`; another precision is refused with a clear message because the CPU device is
float32 only. It was compiled, not benchmarked here (the Java figures are Metal numbers; the CPU floor of these
shapes was not measured for this report).

**Fixtures from the Java harness (scratch, not committed).** `ops_java.json`, `java_misc.json` and `umt5_java/` were
produced with JDK 21 (`--release 21 --enable-preview --add-modules jdk.incubator.vector`) by copying the original
`Ops.java`, `Tn.java`, `CpuOps.java`, `Rng.java`, `Scheduler.java`, `Json.java`, `Checkpoint.java`, `Loader.java`,
`Umt5Encoder.java` and `SafeTensors.java` into a temporary directory and running small `GenOps`/`GenMisc`/`GenCache`
programs (with minimal stubs only for `VectorKernels.laneSum` and `SafeTensors.Tensor` where the full classes were not
needed). The scratch harnesses are not in the repository, per AGENTS.md.

**Seed/scheduler worked checks** (from the fixture): seed 13's `normal(1)`, `normal(2)`, `normal(3)` concatenation is
`−0.34417123, 0.6384572, −0.24711953, 0.92410344, −0.3723202, 0.51637816` (the spare from the odd first call is
carried into the next), and the Java scheduler dump includes e.g. DPM++ 2M Karras with 4 and 5 steps and DDIM with
`clip_sample = true`, `clip_sample_range = 0.8`; all agree with Rust within `1e-6`.

**Note on the whole crate test run.** `cargo test -p jllm-media` currently reports the two pre-existing A3 failures
unrelated to these packages (`audio::whisper_transcriber::tests::compression_ratio_is_zero_for_empty_text_and_grows_with_repetition`
and `tests/transcriber.rs::every_manifest_case_equals_java_in_every_rendering_and_in_the_decode_trace`; PORTING.md's A3
row already says the compression ratio/text of one fallback case is open). With `--no-fail-fast` the other suites are
green: 22 lib unit tests, 16 audio, **17 diffusion**, 5 transcriber, 14 vision, 8 whisper CPU.

## 25.9 Not done and uncertain

* **D4 and later.** `ImagePipeline`, `Imaging`, `ImageApi`, `ImageStore`, `Vp8l`, the server and the Metal kernels are
  not in this package. Consequently the full-pipeline cases of `DiffusionCompare` (`ref-img2img-eulera`,
  `ref-inpaint-dpm`, `ref-inpaint9`, final `latents`/`image`) and the non-stage parts of `DiffusionTest`
  (`imaging`, `paramStructs`, `repoAndHttp`, `engineServer`, whole `compare`) are left for D4/D7/SV4. The stage parts
  that D1-D3 own are green.
* **Tiny SDXL UNet fixture size.** `tiny-sdxl/unet` is 1,045,040 bytes (just over the 1 MB commit rule), so it is not
  copied; `unet_equals_diffusers` reads it from `src/test/resources/diffusion/tiny-sdxl/unet` in place and skips the
  SDXL UNet part when that folder is absent (fresh clones without `src` still pass). Its check passed here.
* **Metal / float16** (`MetalOps`, D7) is not here; `CpuOps.half()` is `false` and the kernel bench refuses `f16`.
  `image.precision = f16` and `Devices` (`Load` / `Store` / VAE selection) are D4/D7.
* **Performance.** The CPU attention is a scalar quadratic loop, UMT5 and attention sums are scalar, and
  `CpuOps` weights are ordinary float rows (no packed panels); this is the correctness reference, not tuned like the
  Java CPU path. `KernelBench` numbers were not recorded.
* **UMT5 cache memory/free space.** A real `umt5-xxl` q8 cache is ~4.6 GB and Rust reads it into one `Vec<u8>` instead
  of mapping it (no `unsafe` allowed here); the Java free-space pre-check is omitted, so a full disk fails the write
  and prints the warning. The format itself is byte-identical on the tiny encoder and the validator accepts a
  Java-written cache.
* **Large real models / real tokenizer vocabulary.** No `umt5-xxl` model or 256 000-piece tokenizer file was on disk
  here; the `WanTest` real-vocabulary check and the `sd-turbo` / `stable-diffusion-v1-5` Metal comparisons of
  docs/22 §22.13 are not re-run (the same limitation as the Java environment). Only the committed tiny synthetic
  tokenizers and encoders are checked.
* **ClipText / UMT5 / UNet / VAE** are float32 only; `force_upcast` is stored but has no effect without a half-precision
  device. VAE tiling is checked against a pure decoder, not against diffusers on a real large image (D4/benchmarks).
* **Possible remaining precision edges.** `f32::exp` / `sin` / `cos` / `tanh` (Rust libm) versus Java's `Math.*`
  can differ in the last bit on other platforms; all fixture comparisons are within `1e-5` relative except the known
  scalar-vs-Vector-API summation difference in attention (tested at `≤ 1.6e-7`). Unicode tables newer than JDK 21's
  can alter rare case/NFC cases of `ClipTokenizer`, the same caveat as chapter 3.
