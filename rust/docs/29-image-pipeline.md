# 29 Image pipeline, imaging helpers, image API and the lossless WebP encoder

This chapter covers work package **D4** of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages):
`ImagePipeline`, `Imaging`, `ImageApi`, `ImageStore` and `Vp8l`, plus the related classes `Devices`, `LatentPreview`,
`DiffusionParams`, `DiffusersRepo`, `ImageModels`, `Multipart` and `ImageCli` of
`crates/jllm-media/src/diffusion/`. It builds on D1–D3 ([chapter 25](25-diffusion.md)) and the picture front end
([chapter 12](12-media-front-ends.md)). Java side: [docs/22 §22.9–22.13](../../docs/22-image-generation.md) for
txt2img / img2img / inpainting and the API, [docs/23 §23.8](../../docs/23-video-generation.md) for the WebP byte
layout. Rules for the files: [AGENTS.md](../AGENTS.md).

Contents: [29.1 In plain words](#291-in-plain-words) · [29.2 Map of the files](#292-map-of-the-files) ·
[29.3 Imaging: decode, masks and resampling](#293-imaging-decode-masks-and-resampling) ·
[29.4 The image pipelines](#294-the-image-pipelines) · [29.5 API, store, models and multipart](#295-api-store-models-and-multipart) ·
[29.6 Vp8l: the lossless WebP bitstream](#296-vp8l-the-lossless-webp-bitstream) ·
[29.7 Differences from Java and why](#297-differences-from-java-and-why) ·
[29.8 How it is checked](#298-how-it-is-checked) · [29.9 Not done and uncertain](#299-not-done-and-uncertain)

---

## 29.1 In plain words

🧸 Chapter 25 built the three rooms that paint a diffusion picture one frame at a time: CLIP reads the prompt, the
UNet denoises a noisy sketch, and the VAE develops the sketch into pixels. D4 adds the **front desk** and the
**framing shop**.

The front desk is where a request becomes pictures. `ImagePipeline` decides whether the job is a fresh picture
(*text to image*), a redo of an uploaded picture (*image to image*) or a repair inside a mask (*inpainting*). It
follows the order the reference diffusers pipeline uses: encode the input picture (if any), draw the input noise,
encode the masked picture (if the model has an inpainting UNet), run the sampler loop, decode with the VAE, and
put the unmasked pixels back exactly as they came in. The same `ImagePipeline` gives the video pipeline (D6) its
UNet, VAE, scheduler config and text embeddings; the adapter is attached to that UNet, so only the frame batch
shape changes there.

`Imaging` is the framing shop: it decodes the uploaded PNG / JPEG / GIF / BMP into 8-bit RGB (with transparency
composited on white), turns an edit mask into numbers in 0..1 (transparent or white = repaint), resamples a picture
with Catmull–Rom bicubic weights in two passes, averages masks down to the latent grid, and converts between 8-bit
bytes and the VAE's -1..1 floats.

`ImageApi` is the clerk who speaks OpenAI's image-endpoint JSON: it parses the fields, enforces the limits, drives
the pipeline with optional progress and preview events, and answers with base64 PNGs or opaque URLs backed by
`ImageStore`. `ImageModels` and `DiffusersRepo` find the diffusers folder on disk or fetch only the files inference
uses (the fp16 weights when the repository has them); `Multipart` reads the SDK's multipart uploads.

Finally `Vp8l` writes **lossless WebP** (`VP8L`) frames from scratch from the format specification so video clips
can be written without a library. A picture is first made cheaper for the entropy coder: subtract green, replace
every pixel by its difference to a local prediction, encode long equal runs as back references, and write five
canonical Huffman codes for the result. The encoder's bytes are required to match Java's exactly; nine committed
fixtures check that bit for bit.

## 29.2 Map of the files

📐 `jllm_media::diffusion`:

| Java (`org.robomiri.jllm.diffusion`) | Rust (`crates/jllm-media/src/diffusion/`) | What it holds |
|---|---|---|
| `ImagePipeline` | `image_pipeline.rs` | `Request`, `Listener`, `Defaults`, `PipelineError`, `ImagePipeline` (`new`, `generate`, `one`, `finish`, `embed`, `text_embeddings`), `InpaintHook` / `StepHook` |
| `Imaging` | `imaging.rs` | `Image`, `decode`, `decode_mask`, `png`, `jpeg`, `resize`, `area_resize`, `to_unit`, `from_unit`, `resize_image` |
| `ImageApi` | `image_api.rs` | `ApiException`, `Events`, `run`, `decode_field`, `num` / `dbl`, base64 encode |
| `ImageStore` | `image_store.rs` | bounded LRU of PNG bytes by 24-hex id |
| `Vp8l` | `vp8l.rs` | bit writer, prefix codes, predictors, LZ77 tokenizer, `encode` |
| `Devices` | `devices.rs` | `Devices { main, vae, description }` with `cpu()`, `cpu_with_threads`, `open` |
| `LatentPreview` | `latent_preview.rs` | `render` with the SD / SDXL 4×3 matrices |
| `DiffusionParams` | `params.rs` | the eight `Df*Params` field-kind layouts |
| `DiffusersRepo` | `diffusers_repo.rs` | `is_diffusers`, `is_diffusers_dir`, `components`, `select`, `download`, `missing_weights` |
| `ImageModels` | `image_models.rs` | `default_id`, `folder`, `resolve`, `is_local_image_model`, `load` |
| `Multipart` | `multipart.rs` | `Part`, `Parts`, `boundary`, `parse` |
| `ImageCli` | `image_cli.rs` | `run` for `jllm image` |

`ImagePipeline`, `Request`, `Listener`, `Defaults`, `PipelineError`, `Devices`, `ImageStore`, `Image`,
`DiffusionParams`, `ApiException` and `Events` are re-exported at `jllm_media::diffusion`; the modules themselves
are public (`imaging`, `vp8l`, `image_api`, `image_models`, `diffusers_repo`, `multipart`, `latent_preview`,
`image_cli`).

**Ownership.** D1–D3 networks borrow `&'a dyn Ops`. A pipeline must own its device, and in Rust a self-referential
borrow is not expressible safely, so `ops.rs` adds a small `OpsRef<'a>` (`Borrowed(&'a dyn Ops)` or
`Owned(Arc<dyn Ops + 'a>)`) that implements `Deref<Target = dyn Ops>` and `ClipText`, `UNet` and `Vae` get
`new_owned(Arc<dyn Ops>, dir)` next to their existing `new(&ops, dir)`. D1–D3 callers are unchanged; the pipeline owns
`Arc` handles through `Devices` and its networks are `ClipText<'static>` / `UNet<'static>` / `Vae<'static>`.

## 29.3 Imaging: decode, masks and resampling

📐 **Decode.** `decode(bytes)` returns `Image { width, height, rgb: Vec<u8> }`. PNG / GIF are decoded with alpha
retained into internal ARGB (`u32`), JPEG and BMP go through the V1 decoder (alpha 255), and a buffer that is not
one of those four signatures returns the Java message
`not a supported image (PNG, JPEG, GIF or BMP expected)`. PNG uses `png` with `EXPAND` (palette, tRNS, 1/2/4-bit
gray expand to 8-bit; 16-bit samples are rounded `(v·255 + 32767) / 65535` as ImageIO's `getRGB` does; gray is
replicated). GIF uses `gif`'s RGBA output so a transparent palette index keeps alpha 0. Then every pixel is
composited over white exactly as `Imaging.decode`:

```
if a < 255:
    r = (r·a + 255·(255 − a) + 127) / 255    (same for g, b; integer division)
```

Worked check (`imaging_java/rgba.png`, 4×2): pixel `0x80FF0000` (half-transparent red) becomes
`(255·128 + 255·127 + 127)/255 = (32640 + 32385 + 127)/255 = 255` red, green and blue
`(0·128 + 255·127 + 127)/255 = 127`; transparent blue becomes white `255,255,255` — this is the committed
`decode_rgba.rgb` byte for byte.

**Mask.** `decode_mask` keeps the uncomposited ARGB. If any pixel has `a < 255`, the mask is `1 − a/255` (so a
transparent pixel is repaint — OpenAI's edit convention); otherwise it is luminance
`(r·0.299 + g·0.587 + b·0.114) / 255`, all `f32` in Java's left-to-right order. Worked check: white `(255,255,255)`
gives `1`, black `0`; the 4×2 RGBA fixture gives the exact `mask_rgba.f32` and the RGB fixture `mask_rgb.f32`.

**Bicubic resize.** `resize(src, sw, sh, ch, dw, dh)` is separable: horizontal first, then vertical. One axis of
`old` samples to `new` computes `scale = old/new`, `filterScale = max(scale, 1)`, `support = 2·filterScale`. For
output index `o`:

```
center = (o + 0.5) · scale
lo = max(0, floor(center − support))      hi = min(old, ceil(center + support))
wt[i] = cubic((i + 0.5 − center) / filterScale)     i = lo .. hi
wt /= Σ wt
out[o] = Σ_i wt[i] · src[i]                (double accumulation, rounded to f32 per output)
cubic(x): |x| < 1 : 1.5|x|³ − 2.5|x|² + 1
          |x| < 2 : −0.5|x|³ + 2.5|x|² − 4|x| + 2
          else 0
```

The weights are normalised, so a constant picture stays constant: the committed 8×6 `0.37` picture resized to
20×17 (up) and 3×2 (down) equals `resize_flat_up.f32` / `resize_flat_down.f32` exactly and stays within `1e-5` of
0.37. A 4×3 three-channel pattern resized to 7×5 matches `resize_pat.f32` (max diff `< 1e-6`). `resize_image`
converts bytes to floats, calls the same routine and rounds back with Java `Math.round` (clamp 0..255).

**Area resize.** `area_resize` averages whole source ranges `[floor(x·sw/dw), max(x0+1, floor((x+1)·sw/dw)))` in
`f64` and stores `f32`. The 4×4 mask `1 1 0 0 / 1 1 0 0 / 0 0 1 1 / 0 0 1 1` becomes 2×2 `1 0 0 1` exactly; the
7×5 odd pattern matches `area_odd.f32` exactly.

**Unit range.** `to_unit` is `(byte/127.5f32) − 1`; `from_unit` is
`round(clamp((v/2 + 0.5)·255f32, 0, 255))`. JPEG is written with `jpeg-encoder` at quality `round(q·100)` clamped
1..100; PNG is written with `png` as RGB8. Neither encoder's compressed bytes are required to equal ImageIO's;
decoding either produces the expected pixels.

## 29.4 The image pipelines

📐 **Loading.** `ImagePipeline::new(dir, devices, turbo_override)` reads `model_index.json`, requires
`_class_name` to start with `StableDiffusion`, and sets `xl = index.containsKey("text_encoder_2")` and
`force_zeros_for_empty_prompt = index.bool(..., xl)`. It loads `tokenizer` / `text_encoder`, `tokenizer_2` /
`text_encoder_2` when XL, `unet` and `vae`, and the optional `scheduler/scheduler_config.json` (empty object when
absent). Distilled defaults (`steps = 1`, `guidance = 0`, `size = 512`, `scheduler = euler`, `distilled = true`) are
chosen when `turbo_override` is true, or, when `None`, if the folder name contains `turbo` (or contains `lcm` with a
`trailing` scheduler config); otherwise defaults are `25 / 7.5 / (1024 for XL, 768 if sample_size·vae.scale ≥ 96,
else 512) / dpmpp_2m_karras`. `size_multiple = vae.scale << (unet.block_count − 1)` — 64 for a four-level SD 1.x
UNet, 32 for the three-level tiny fixtures. `set_vae_tiling` writes `vae.tile_latents` / `tile_overlap`.

**Embeddings (`embed`).** The tokenizer emits `[B, 77]` ids with `B = 2` when guidance `> 1 + 1e-9` (negative then
prompt) else `B = 1`. SD 1.x uses `clip1.encode(ids, clipSkip, true, false)`. SDXL uses both encoders with one
fewer layer: `clip1.encode(ids1, 1+clipSkip, false, false)` and `clip2.encode(ids2, 1+clipSkip, false, true)`,
concatenates the hidden states, and keeps the second encoder's pooled vector. When the negative prompt is blank,
XL, `force_zeros_for_empty_prompt` and guidance is on, the first half of the concatenated hidden states (all rows of
the negative embedding) and the first half of the pooled vector become zeros. Time ids repeat
`[height, width, 0, 0, height, width]` for each batch row.

**Sampler and RNG order.** Image `k` uses `Rng::new(seed + k)` (wrapping long). The scheduler is created from the
config, the requested `Kind`, and `Some("trailing")` only when `defaults.distilled` (otherwise the config/class
default), then `set_timesteps(steps)`. For an image with an input picture the stream draws, in this order:

1. the VAE posterior sample (`vae.encode` returns mean/std, then `sample_latents` draws `eps` and forms
   `(mean + std·eps)·scaling_factor`) when the latents are needed (`!inpaint || !nine || strength < 1`);
2. the `noiseForBlend` noise of `lc·lh·lw` values, transposed from NCHW noise to NHWC;
3. if the UNet has 9 input channels, the masked picture's VAE encode and its posterior sample (otherwise, for a
   4-channel inpaint, one unused `rng.normal(lc·lp)` draw, as in the reference pipeline);
4. when `strength = 1` and the UNet is a 9-channel inpainting one, the starting state is `noiseForBlend ·
   initNoiseSigma`; otherwise it is `sched.addNoise(initLatents, noiseForBlend, start)` with
   `start = steps − min((int)(steps·strength), steps)`.

Without an input picture it draws the initial noise, multiplies by `initNoiseSigma`, and for a 9-channel UNet also
encodes a black picture and samples its latents. If `initSteps == 0` (e.g. `steps·strength < 1`) the pipeline returns
the decoded-and-encoded input without running the sampler. An ancestral step's fresh noise is the next draw in the
same stream. Mask pixels `≥ 0.5` become black in the 9-channel UNet's masked picture; the mask is area-averaged to
`lh×lw`.

**Per step.** For `i = start .. steps`:

```
in     = sched.scaleInput(x, i)
unetIn = in (4 channels)  or  [in, latentMask, maskedLatents] per pixel (9 channels)
eps    = unet.forward(batch(unetIn) repeated B times, timestep(i), cond)
guided = eps_neg + (f32)guidance · (eps_prompt − eps_neg)   (or eps when guidance is off)
prev   = sched.step(guided, i, x, fresh noise)
if inpaint and 4-channel:
    keep = i+1 < steps ? addNoise(initLatents, noiseForBlend, i+1) : initLatents
    prev = (1 − m)·keep + m·prev                    (f32 per pixel/channel)
if preview wanted and i+1 < steps:
    preview = LatentPreview.render(sched.predictOriginal(guided, i, x), lh, lw, xl)
x = prev; hooks/listener see the new x
```

Worked blending number from docs/22 §22.9: `z₀ = 0.4`, `ε = 0.7`, next `σ = 1.6129`, network state `1.1`,
`m = 0.25`: `keep = 0.4 + 1.6129·0.7 = 1.529`; blended `0.75·1.529 + 0.25·1.1 = 1.422`. After decoding,
`m·generated + (1−m)·original` is written for pixels with `m < 1` using `Math.round`; pixels at `m = 0` are exactly
the original bytes. The final decode divides latents by `vae.scaling_factor` (the multiply is done in `f32` with
`1f / scalingFactor`, as Java does), decodes with `vae.decode`, and records `last_latents` / `last_pixels` before
clamping and mask compositing.

**Video frame stages.** The single-frame pipeline calls `unet.forward(..., frames = 1)`. For D6 the pipeline
exposes `unet()` / `unet_mut()` (attach a motion adapter with `UNet::attach_motion`), `vae()`, `devices()`,
`scheduler_config()` and `text_embeddings(...)`; the frame loop itself belongs to the video package (`VideoPipeline`,
D6), as in Java. `text_embeddings` rejects SDXL with `video models are built on SD 1.x text encoders`.

## 29.5 API, store, models and multipart

📐 **`ImageApi::run`.** The same fields, defaults and messages as Java:

* `prompt` (blank is a 400 unless `edit`), `n` 1..10, `response_format` `b64_json` (default) or `url`;
* `size`: `auto` / blank picks the input picture's size rounded down to the multiple and capped to 1024 on the
  longest side, else the model's default size; otherwise `WxH` parsed with Java `Integer.parseInt` after `trim`,
  with the message `size must look like 512x512`. Both sides must be at least the model multiple and divisible by
  it: `size must be a multiple of {mult} on both sides for this model, got {w}x{h}`;
* `upscale` 1..4 with an image: enlarge by `round(w·upscale/mult)·mult` (and the same for height), default strength
  0.35; a mask defaults strength to 1.0, otherwise 0.8; `strength` must be in 0..1;
* extras `negative_prompt`, `steps`, `guidance` (or `guidance_scale`), `seed` (`seed + k` per image), `scheduler`,
  `clip_skip`; `image` / `mask` as base64, data URLs (comma split for `data:`) or uploaded multipart bytes; a URL
  string is refused with `... as a URL is not supported: send the picture as base64, a data URL or a multipart
  file`; `n`/`steps`/... accept JSON numbers or numeric strings parsed with Java's `Double.parseDouble` rules;
* `"stream": true` turns progress events on: `image_generation.progress`, an optional
  `image_generation.partial_image` with a base64 PNG preview from `LatentPreview`, and
  `image_generation.completed`; `partial_images > 0` and `preview` (default true) gate previews. `Events::send`
  failing marks the client gone (later progress is dropped). A listener cancellation raises `PipelineError::Cancelled`
  and `run` returns `{created, model, data: [], cancelled: true}`. The HTTP layer adds `image_generation.done` and
  `[DONE]` (SV4 server routes).

The response object has insertion order `created, model, data, usage, timing`. Each item is `{url}` or
`{b64_json}`, then `seed`, `width`, `height`, and `revised_prompt` when the prompt is not blank. `usage` is
`{images, steps}`; `timing` is `{seconds (rounded to milliseconds), text_s, unet_s, vae_s}` from the pipeline's
nanosecond counters. Base64 is the standard encoder (not MIME) with padding.

**`ImageStore`.** A bounded LRU in memory by count and bytes, exactly as Java: `put` creates 12 random bytes from
`/dev/urandom` (fallback hash of time/pid) as 24 lowercase hex characters, inserts at the most-recent end and
evicts the least-recently-used entry while `len > maxImages || (bytes > maxBytes && len > 1)`; `get` moves the entry
to the recent end and returns the PNG. Java does not persist this store; the disk cache in this package is the model
folder managed by `ImageModels` / `DiffusersRepo`.

**Diffusers repositories.** `DiffusersRepo.select(listing, model_index)` takes `model_index.json`, then for each
component key of `model_index.json` that is a two-element non-null array and not `_...` / `safety_checker` /
`feature_extractor` / `image_encoder` / `watermarker`, takes direct-child files: weight-ish files (`.safetensors`,
`.safetensors.index.json`, `.safetensors.index.fp16.json`) are grouped as fp16 or plain and only the fp16 group is
chosen when present (else plain), other weight formats (`.bin`, `.ckpt`, `.onnx`, `.msgpack`, `.pt`, `.h5`, `.pb`,
`.ot`) are left out, and everything else (configs, tokenizers, scheduler config) is chosen. `download` calls
`hub.ensure` for `model_index.json` and the chosen files after the free-space check and prints the summary;
`missing_weights` checks each non-scheduler/non-tokenizer component folder for a `.safetensors` file.

**`ImageModels`.** `default_id` strips one trailing `/` and returns the last path segment. `folder` returns
`source` when it is a local diffusers folder, else `model.dir / source.replace('/', '_')`. `resolve` returns a
complete local folder, refuses an incomplete local folder with
`{source} is not a complete diffusers folder (model_index.json and the components' weights)`, else downloads via
`DiffusersRepo`. `load` reads `image.backend`, `image.precision`, `image.turbo`, builds `Devices::open`, loads the
pipeline and applies `image.vae-tile` / `image.vae-tile-overlap`. `ImageCli::run` implements `jllm image`'s
settings (`prompt`, `image.steps`, `image.guidance`, `image.seed`/`sampling.seed`, `image.scheduler`,
`image.init`, `image.mask`, width/height rules, `image.strength` 1.0 when a mask is used and the value is 0.8,
`image.count`, PNGs to `image.out` or `name-1.png`...).

**`Multipart`.** `boundary(Some(content_type))` checks the lowercased `multipart/form-data` prefix and returns the
unquoted `boundary=` parameter. `parse` finds `--boundary` delimiters, strips a trailing CRLF from each part,
parses `Content-Disposition` (`name`, `filename`) and `Content-Type`, keeps the first part per field name in wire
order, and returns `Parts` with `get`, `values`, `len`. `Part::text` decodes UTF-8 with replacement.

## 29.6 Vp8l: the lossless WebP bitstream

📐 `Vp8l::encode(w, h, rgb)` returns the payload of a `VP8L` chunk (no RIFF container; that is D6's `VideoEncoder`).
Dimensions must be 1..16384 on a side, otherwise `WebP pictures are 1..16384 pixels on a side, got WxH`.

**Bit writer.** Bits are written least-significant bit first into a `u64` accumulator: `put(value, n)` ORs the low
`n` bits of `value` at the current position and flushes bytes from the low end. The header is:

```
0x2f (8)                             VP8L signature
w−1 (14), h−1 (14)
0 (1)  alpha_is_used = false
0 (3)  version
1, 2 (1+2)                           a transform follows: SUBTRACT_GREEN
1, 0, BLOCK_BITS−2 = 2 (1+2+3)       another transform: PREDICTOR, 16×16 blocks
… image of predictor modes …         write_image(main = false)
0 (1)                                no more transforms
… residual image …                   write_image(main = true)
```

**Colour transform and prediction.** Each RGB pixel becomes
`0xFF000000 | ((R−G mod 256) << 16) | (G << 8) | ((B−G) mod 256)`. The picture is cut into 16×16 blocks; for each
block the encoder scores the 14 predictors of the format against the block's interior pixels (`x > 0 && y > 0`):

```
mode 0: 0xFF000000          1: L                2: T                3: TR (wrap at right edge to row start)
4: TL                       5: avg2(avg2(L,TR),T)                   6: avg2(L,TL)
7: avg2(L,T)                8: avg2(TL,T)       9: avg2(T,TR)      10: avg2(avg2(L,TL), avg2(T,TR))
11: select(L,T,TL)          12: addSubFull(L,T,TL)  13: addSubHalf(avg2(L,T), TL)
```

with the exact Java helpers: `avg2(a,b) = (((a^b) & 0xFEFEFEFE) >> 1) + (a & b)` (per-byte average without
cross-byte carry, wrapping `u32`), `select` picks `L` or `T` by the total `|L+T−TL − L|` versus `|… − T|` summed per
byte, `addSubFull` clamps each byte of `L+T−TL` to 0..255, and `addSubHalf(a,b)` clamps each byte of
`ca + (ca − cb)/2` (Java truncating division) to 0..255. The block cost is `Σ min(v, 256−v)` over the
four residual bytes of `pixel − prediction` modulo 256 per channel. The chosen mode is written into a tiny predictor
image (`mode << 8 | 0xFF000000`) and the residuals (`pixel − prediction`) form the main image. The first pixel is
predicted as opaque black; first row uses L; first column uses T; rightmost column takes TR from the row's first
pixel.

*Worked example from docs/23 §23.8:* green row `10 12 15 15 16` with predictor L gives residuals
`10, 2, 3, 0, 1` (first pixel predicted as 0); a drop `250 → 5` is `(5 − 250) mod 256 = 11`; a grey
`(120, 100, 90)` after subtract green is `(20, 100, 246)`.

**LZ77 tokens.** A run of at least 4 equal residuals starting at `i` may copy from the pixel above (distance code
1 = plane code `(0,1)`) or the pixel on the left (distance code 2 = `(1,0)`), scanning at most 4096 pixels; the
longer of the two wins, with the left/above check order of Java (`>` comparisons keep the left code on ties when
both are below 4; exact code in `tokenize`). Otherwise the pixel is a literal. A token list holds `(pixel, len,
distCode)`; only two distance codes are ever emitted.

**Prefix codes.** Five canonical Huffman codes cover: green + length alphabet (256 + 24 = 280), red (256), blue
(256), alpha (256), distance (40). Symbol weights are symbol counts; Huffman builds a min-heap ordered by
`(weight, node id)` exactly as Java's `PriorityQueue<long[]>` (`weight` first, node id second). If a code exceeds
15 bits, `lengths` floors every nonzero weight at `1, 2, 4, …` until the maximum code length is ≤ 15. A code with
one used symbol is "simple" (zero bits per symbol). Code descriptions are either simple (one or two symbols: `1`,
`count−1`, flag + 1-bit/8-bit symbol, optional second 8-bit symbol) or complex: run-length coded code lengths with
symbols 16 (repeat previous 3..6), 17 (zeros 3..10), 18 (zeros 11..138), their own code lengths in the 19-symbol
order `[17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]`, written with 3 bits each up to `last`,
then `max_symbol` flag 0. Canonical codes are bit-reversed before writing (the format reads code bits MSB-first from
the LSB-first stream). Each image writes `no colour cache` (0), the main image writes one prefix-group flag (0), the
five code descriptions, then the tokens: a literal writes green/red/blue/alpha; a copy writes green symbol
`256 + prefix(len).symbol`, len extra bits, distance symbol `prefix(distCode).symbol`, distance extra bits. For
`value ≤ 4`, `prefix(value)` is symbol `value − 1` with no extra bits; otherwise let `v = value − 1`,
`h = floor(log2 v)` (the highest set bit), `second = (v >> (h − 1)) & 1`; the symbol index is `2·h + second`
(e.g. `value = 5`: `v = 4`, `h = 2`, `second = 0`, symbol 4), the extra bit count is `h − 1`, and the extra value is
the low `h − 1` bits of `v`.

**Checks.** Nine committed Java 21 outputs (`vp8l_java/vp8l_*_*.bin`, 13 bytes for 1×1 up to 4 954 bytes for a
noisy 40×40) match Rust's bytes exactly. The 1×1 black payload is `2f 00 00 00 00 8d 64 44 ff 03 11 11 01`; the
2×2 checker payload is `2f 01 40 00 00 8d 64 44 ff 03 a3 1f 11 11`. The cases cover simple and complex code
descriptions, predictor blocks, back references and code-length flattening (noisy 32×24 / 40×40).

## 29.7 Differences from Java and why

| | Java | Rust | Why |
|---|---|---|---|
| Device ownership | `Devices` owns `Ops`, networks borrow, `AutoCloseable` `close()` | `Arc<dyn Ops>` in `Devices`; networks own a clone; no `close` | safe ownership without a self-referential struct; dropping frees |
| Device backends | CPU f32 and Metal (f16/f32, `image.precision`) | merged D7 `Devices`/`MetalOps`: `auto` picks Metal when available (CPU fallback), explicit `metal` uses Metal or errors; `cpu` gives CPU f32 | D7 `MetalOps`/`Devices` are merged; hardware parity/benchmarks remain machine-dependent |
| Errors | `IOException`, `IllegalArgumentException`, `CancellationException`, `ApiException` | `Error::Io` / `InvalidArgument` / `Unsupported`; `PipelineError::{Invalid, Cancelled, Image}`; `ApiException { status, code, message }` | workspace error values; cancellation is a typed variant |
| `Listener` / `Events` | interfaces taking nullable objects, `IOException` from event sink | `&mut dyn Listener` / `&mut (dyn Events + 'ev)`, `Result<()>` from `send`; listener stores `Rc<Cell<bool>>` gone flag | no null; lifetimes safe, same order of events |
| Pipeline locking | `synchronized generate` | `&mut self` on `generate` / `one` | borrow checker serialises one request at a time |
| PNG encode | ImageIO PNG (zlib deflate, metadata) | `png` crate RGB8 | bytes need not match; decoded pixels are checked |
| JPEG encode / decode | ImageIO JPEG | `jpeg-encoder` / `zune-jpeg` | edge crates (docs/30 §30.5); JPEG is a lossy input format, decode differs by a few levels as in V1 |
| 16-bit PNG in `Imaging` | ImageIO `getRGB` rounds `v·255/65535` | rounds the same way | unlike V1's high-byte decoder; mask/imaging paths preserve Java values |
| GIF / BMP alpha | ImageIO palette alpha | `gif` RGBA output; BMP alpha dropped (same as V1) | sufficient for the edit inputs; BMP alpha difference noted |
| `Imaging` return types | arrays / `int[] sizeOut`, unchecked | `Result` with `(mask, w, h)` | length / dimension errors are values |
| Hooks | `volatile BiConsumer` fields, null check | `Option<Box<dyn FnMut(...)>>` type aliases, `'static` | safe callbacks; tests capture owned clones |
| ImageStore | `LinkedHashMap` access order, `SecureRandom` | `Vec` LRU, `/dev/urandom` with hash fallback | no unsafe, same eviction and 24-hex ids |
| ImageStore persistence | in memory only | in memory only; model cache on disk is `ImageModels` | Java has no image-store disk format |
| `DiffusersRepo` free space | `Files.getFileStore` | `fs4::available_space` (same crate as Hub) | no JDK file store API |
| `ImageCli` | writes to `image.out`, numbered files | same; `Progress` listener; `jllm image` and `download --image-model` call `ImageModels::resolve`/`ImageCli::run` | CL1 registration is wired |
| `DiffusionParams` | enum only used by MetalOps | ported with `ALL`, `struct_name`, `kinds`, `bytes` | keeps the D7 layout table ready |
| `unsafe` | FFM in Java diffusion classes | `#![forbid(unsafe_code)]` in all D4 modules | safe API only |

## 29.8 How it is checked

`cargo test -p jllm-media --test diffusion`: **17 tests** (D1–D3, unchanged, all passing).
`cargo test -p jllm-media --test diffusion_d4`: **9 tests** (all passing):

| Test | Oracle and numbers |
|---|---|
| `imaging_matches_java_fixtures` | Java 21 `Imaging` outputs in `imaging_java/` (generated by a scratch harness, not committed): RGB and RGBA composited decode byte-exact; alpha/luminance masks exact `f32`; constant resize up/down exact, 4×3→7×5 pattern max diff `< 1e-6`; area resize 4×4→2×2 and 7×5→3×2 exact; `toUnit`, `fromUnit`, RGB resize exact; PNG round trip exact; JPEG writes/reads at 4×2; unsupported bytes message exact |
| `latent_preview_and_param_structs_match_java` | latent preview zero-latents grey 128, SDXL width; all 8 `Df*Params` layouts against `src/main/resources/.../diffusion.metal` (skips if source absent) |
| `webp_bytes_match_java_exactly` | 9 Java 21 `Vp8l` payloads: 1×1, 2×2, 16×16, 17×13, 32×24 noisy, 64×48 gradient, 5×33, 33×5, 40×40 noisy — every byte identical (13..4 954 bytes); dimension/input errors exact |
| `diffusers_repo_multipart_and_store_match_diffusion_test` | `DiffusionTest.repoAndHttp`: 22-file SDXL listing selects fp16 weights/configs/tokenizers and excludes full-precision, single-file, onnx, openvino, safety checker; multipart with binary PNG and CRLF inside parses 3 parts exactly; `ImageStore` evicts oldest at 2 images/1000 bytes, 24-hex ids, LRU get order, byte-bound keeps newest; `default_id`, local `folder`, `is_local_image_model` |
| `pipeline_txt2img_sd_and_sdxl_match_diffusers` | `DiffusionTest` case 1 tiny-sd `ref-txt2img-euler`: latents rel `8.78e-7`, image rel `2.19e-6`, PSNR `130.8 dB`; tiny-sdxl `ref-txt2img-dpm`: latents rel `1.24e-6`, image rel `1.21e-6`, PSNR `135.7 dB` (skips if `tiny-sdxl/unet` is absent; it is the over-1 MB file read from the repository test resources) |
| `pipeline_img2img_inpaint_and_inpaint9_match_diffusers` | `ref-img2img-eulera` (Euler-a 0.6): latents `9.02e-7`, image `1.93e-6`, PSNR `130.9 dB`; `ref-inpaint-dpm` (4-channel blending, DPM++ 2M 0.7): `1.16e-6` / `1.92e-6`, `130.8 dB`; `ref-inpaint9` (9-channel tiny-inpaint, strength 1): `9.12e-7` / `1.26e-6`, `133.9 dB` |
| `pipeline_validation_and_errors_match_java` | `size_multiple = 32` for tiny-sd; all `DiffusionTest` message checks (multiples of 32, 2048×2048 limit, steps, guidance, mask without image, strength, scheduler); cancellation raised inside a step; `Devices::open("metal")` opens Metal when available (or reports the device error), `cpu` / `auto` succeed |
| `image_api_generation_edits_urls_and_streaming` | `ImageApi`: `n=2` URL response (`seed` 7 and 8, width 64, revised prompt), PNG stored and decodable, `b64_json` decodable, all error messages (size, prompt, n, format, edit without image, mask without image, URL image, invalid base64, `"!!!!"` MIME skip -> unsupported image, scheduler, upscale), edit with uploaded image + white mask, edit with a base64 data URL image, streaming progress + partial preview PNG + completed events, cancelled response when the event sink cancels during progress, upscale 9 refused |
| `image_models_load_and_image_cli_write_a_picture` | `ImageModels::load` on the local tiny-sd folder applies `image.vae-tile=64`, `image.vae-tile-overlap=8`, defaults; `ImageCli::run` writes a 64×64 PNG; an incomplete local folder is refused with Java's message |

Fixtures added under `rust/fixtures/media/diffusion/`: `imaging_java/` (small PNGs, Java RGB/mask/resize/unit
outputs), `vp8l_java/` (9 payloads + index), `repo/tiny-inpaint/` (complete 1.1 MB tiny model, each file < 1 MB)
and `ref/ref-img2img-eulera`, `ref-inpaint-dpm`, `ref-inpaint9` (the small reference stage files). The
`tiny-sdxl/unet` weights (1,045,040 bytes) remain in `src/test/resources/diffusion` and are read in place; the
test skips when absent. The Java harnesses (`GenVp8l`, `GenImaging` with original `Vp8l.java` / `Imaging.java` on
Java 21.0.11) were run in a scratch directory outside the repository, per AGENTS.md.

## 29.9 Not done and uncertain

* **D5 / D6 / D7 integration.** Wan 2.1 (D5), `VideoPipeline` / `VideoEncoder` / `VideoApi` / `VideoStore` (D6) and
  `MetalOps` / Metal `Devices` (D7) are merged; `jllm-server` wires `MediaImagePipeline`/`MediaVideoPipeline` and the
  `serve` startup loads both, and `jllm image`/`jllm video`/`download` call the D4/D6 CLI and resolvers. What remains
  is real large-model/GPU validation (no SD/SDXL checkpoint is committed; the tests use tiny fixtures).
* **HTTP routes.** `ImageHttp` (`/v1/images/generations`, `/v1/images/edits`, `/v1/images/files/<id>.png`), the
  `/v1/models` image entry, SSE framing and the real `MediaImagePipeline` adapter are in `jllm-server`; the tiny-sd
  HTTP generation test runs the real D4 pipeline (`tests/media.rs`). `ImageApi::run` is also tested directly.
* **CLI registration.** `ImageCli::run` is wired into `Main`'s `jllm image` subcommand and help/usage/exit codes are
  tested on the tiny-sd fixture; `download --image-model` prints the resolved folder.
* **Hub download path.** `DiffusersRepo::download` reuses the existing Hub client (H1 checked it); this package
  does not run a live download or a fake-Hub image repository test. `ImageModels::resolve` on an incomplete local
  folder, local loading, and the `jllm download --image-model <local-folder>` path are tested.
* **PNG / JPEG byte equality.** Only WebP bytes are required to match Java. PNG output is a valid standard PNG
  whose zlib stream differs from ImageIO's; JPEG output is from `jpeg-encoder` and JPEG input from `zune-jpeg`
  (lossy differences of a few levels as in chapter 12). GIF/BMP palette alpha edge cases and ImageIO gray+alpha
  colour conversion are not bit-matched.
* **ImageStore "disk".** Java `ImageStore` is in memory (LRU, ids are capability tokens); D4 keeps that exactly and
  does not invent a disk format. Model files on disk are handled by `ImageModels` / `DiffusersRepo`.
* **Large real models.** The tests use the tiny random pipelines (the same fixtures as `DiffusionTest` /
  `DiffusionCompare`). No real SD-turbo / SDXL / inpainting checkpoint is present here; float16/Metal code paths are
  covered by D7's tiny tests, while real GPU parity/performance is machine-dependent. DPM++ 2M amplifies per-step
  rounding as noted in docs/22 §22.13; the tiny CPU cases are at `≤ 2.2e-6` relative and `130–136 dB`.
* **ImageApi edge details.** Java accepts negative `clip_skip` into `ClipText.encode` (where Rust's existing
  `usize` API normalizes it to 0 in `ImageApi`); no fixture exercises negative `clip_skip`. `ImageSize` /
  `Imaging` dimension errors are returned as `Result` rather than Java exceptions. `ImageCli` prints progress to
  stderr like Java, and non-ASCII boundary bytes in `Multipart` would differ (HTTP boundaries are ASCII).
* **`DiffusionParams`.** The layout enum is ported and checked against `diffusion.metal`; the merged D7 `MetalOps`
  consumes the same layouts and is covered by `docs/33-metal-ops.md` tests.
