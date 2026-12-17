# 34 Video pipeline: AnimateDiff, GIF / WebP / MP4 encoders, video API and CLI

This chapter covers work package **D6** of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages):
`VideoPipeline`, `VideoEncoder` (GIF, WebP, MP4), `VideoApi`, `VideoStore`, `VideoModels` and `VideoCli` of
`crates/jllm-media/src/diffusion/`. The Java side — motion adapters, the temporal transformer, the DDIM linear
schedule, the frame decoders, the file formats and the API/console shapes — is
[docs/23](../../docs/23-video-generation.md); the image pipeline, imaging helpers, `Vp8l` and the WebP details are
[chapter 29](29-image-pipeline.md); the diffusion ops, scheduler and UNet/VAE are [chapter 25](25-diffusion.md);
Wan 2.1, which reuses the CLI file writer and settings boundary, is [chapter 30](30-wan.md). The server routes are
[chapter 18](18-api-server.md). Rules for the files: [AGENTS.md](../AGENTS.md).

Contents: [34.1 In plain words](#341-in-plain-words) · [34.2 Map of the files](#342-map-of-the-files) ·
[34.3 The AnimateDiff pipeline](#343-the-animatediff-pipeline) · [34.4 The encoders and their bitstreams](#344-the-encoders-and-their-bitstreams) ·
[34.5 The video API, store, models and CLI](#345-the-video-api-store-models-and-cli) ·
[34.6 Server-side video boundary](#346-server-side-video-boundary) ·
[34.7 Differences from Java and why](#347-differences-from-java-and-why) ·
[34.8 How it is checked](#348-how-it-is-checked) · [34.9 Not done and uncertain](#349-not-done-and-uncertain)

---

## 34.1 In plain words

🧸 Chapter 25 built a painter that turns a sentence and a noisy sketch into one picture. AnimateDiff is the same
painter with a **motion adapter**: after every room of the image painter a small extra room gathers the *same*
square from every page of the flip-book and lets those pages compare notes. All pages are denoised together, so the
balloon stays the same balloon from page 1 to page 16. D6 is the **director**, the **packing shop** and the
**front desk**.

The director (`VideoPipeline`) takes a clip request, turns the prompt into CLIP vectors and repeats each vector once
per frame, draws the clip's noise in PyTorch's order, runs the UNet with all frames in the batch (negative clip and
prompt clip side by side when classifier-free guidance is on), updates the whole clip with the scheduler, and
finally sends each latent frame through the image VAE to get pixels. It can hand back a cheap latent-resolution
preview of the first frame at each step and report every decoded frame while decoding a chunk at a time.

The packing shop (`VideoEncoder` + the already-ported `Vp8l`) writes three kinds of file. A **GIF** uses one
256-colour palette for the whole clip, dithers each frame and packs indices with variable-width LZW. A **lossless
WebP** keeps every pixel exactly: a RIFF/WEBP container with one `VP8L` bitstream per frame. An **MP4** is made by
the external `ffmpeg` program from raw RGB frames. GIF and WebP bytes are required to match Java exactly; 19
committed Java 21 files prove that bit for bit.

The front desk (`VideoApi`) is the JSON layer used by both the engine's HTTP server and the web console, and
`VideoStore` is the small in-memory gallery behind `response_format: "url"`. `VideoModels` finds or downloads the
motion adapter and its Stable Diffusion base, and `VideoCli` is `jllm video` (both the AnimateDiff path and the Wan
2.1 path).

## 34.2 Map of the files

📐 `jllm_media::diffusion` (new D6 modules):

| Java (`org.robomiri.jllm.diffusion`) | Rust (`crates/jllm-media/src/diffusion/`) | What it holds |
|---|---|---|
| `VideoPipeline`, `Request`, `Listener`, `Defaults` | `video_pipeline.rs` | constructor checks and scheduler override, `to_frames`, request validation, text repetition, sampling loop, guidance, preview, step hook, chunked VAE decode, timings, `info`, `no_motion` |
| `VideoEncoder`, `Format` | `video_encoder.rs` | `Format` (`parse`, `ext`, `mime`), `encode`, `gif`, `webp`, `mp4`, `resolve_ffmpeg`, `delay`, `gif_timing`, median-cut palette, Floyd–Steinberg quantiser, LZW |
| `VideoApi`, `Config` | `video_api.rs` | `Config`, `generate`, `encode`, streaming `Events` listener, frame decoding/resizing, base64/data URLs, response objects, `frame_images` |
| `VideoStore`, `Clip` | `video_store.rs` | bounded LRU of clips by count and bytes, 24-hex random ids, extension/MIME kept |
| `VideoModels` | `video_models.rs` | `default_id`, `is_adapter_dir`, `is_adapter_repo`, `adapter_folder`, `resolve_adapter`, `load`, `load_with_base` |
| `VideoCli` | `video_cli.rs` | `run` (AnimateDiff settings, output extension), `run_wan`, `is_wan_folder` / `wan_frames` / `request_from_settings` re-exported from D5 |
| `VideoPipeline.CancellationException` | reused `image_pipeline::PipelineError::Cancelled` | typed cancellation from a listener |
| `VideoApi.ApiException`, `ImageApi.Events` | reused `image_api::{ApiException, Events}` | same HTTP status/message pair and event sink |

Re-exports in `jllm_media::diffusion`: `VideoPipeline`, `VideoRequest`, `VideoDefaults`, `VideoFormat`,
`VideoStore`; the modules `video_pipeline`, `video_encoder`, `video_api`, `video_models`, `video_cli` and
`video_store` are public.

**One small D4/D5 change for the server seam.** `Ops` now requires `Sync + Send`, the D4 `InpaintHook` / `StepHook`
and the D6 `VideoStepHook` require `Send`, and the video pipeline is `Send`. That lets the SV4 server hold
`Mutex<VideoPipeline>` behind its `Send + Sync` `VideoPipeline` trait. No arithmetic or layout changed; existing
diffusion tests are unchanged (and still pass). `unsafe` is forbidden in all six new modules.

## 34.3 The AnimateDiff pipeline

📐 **Construction.** `VideoPipeline::new(base_dir, adapter_dir, devices)` builds an `ImagePipeline` with the
model's own defaults (`turbo_override = None`), refuses an SDXL base with
`AnimateDiff motion adapters exist for Stable Diffusion 1.x models; <base_dir> is an SDXL model` and an inpainting
UNet (`9` input channels) with `<base_dir> is an inpainting model: use a plain text-to-image Stable Diffusion 1.x
model as the base`, then calls `UNet::attach_motion(adapter_dir)`. The scheduler config is a copy of the base's with
AnimateDiff's usual overrides: `beta_schedule = "linear"`, `beta_start = 0.00085`, `beta_end = 0.012`,
`clip_sample = false`, `timestep_spacing = "linspace"`, `steps_offset = 1` (docs/23 §23.5). Defaults are
`frames = min(16, motion_max_frames())`, `fps = 8`, `steps = 25`, `guidance = 7.5`,
`size = min(base.defaults.size, 512)`, `scheduler = "ddim"`. For the tiny adapter (`motion_max_seq_length = 8`)
that is `frames = 8`, `size = 512`, `max_frames = 8`; `size_multiple()` is the base VAE's `8 << (block_count − 1)`
= `32` for the tiny three-level UNet and `64` for a real four-level SD 1.5 UNet.

`description()` is `AnimateDiff on <class_name>, motion adapter <folder name>, <devices description>`; `weight_bytes`
includes the adapter because `UNet::weight_bytes` includes its checkpoint. `devices.memory_bytes()` is 0 on the CPU
(weights stay in row-major buffers, no packed off-heap panels). `info()` produces the Java insertion order
`steps, guidance, size, frames, fps, scheduler, max_frames` with Java's types (integers as JSON integers, guidance
as a double): for tiny-sd + tiny adapter it is
`{"steps":25,"guidance":7.5,"size":512,"frames":8,"fps":8,"scheduler":"ddim","max_frames":8}`.

📐 **Request and validation.** `Request { prompt, negative_prompt, width, height, frames, steps, guidance, seed,
scheduler, clip_skip }` uses Java's `int` widths; validation is the Java check in the same order and messages:

```
width, height multiples of size_multiple and >= it:
  "width and height must be multiples of {m} for this model, got {w}x{h}"
width·height > 1024·1024: "clips larger than 1024x1024 pixels are not supported"
frames not in 1..=max_frames: "frames must be 1..{max} for this motion adapter"
steps not in 1..=200: "steps must be 1..200"
guidance < 0 || guidance > 50: "guidance must be 0..50"     (NaN passes, as in Java)
```

Tests and the scheduler are parsed per call: an unknown scheduler or a `set_timesteps` error becomes
`PipelineError::Invalid(message)` just like Java's `IllegalArgumentException` caught by `VideoApi`; model failures are
`PipelineError::Image`, listener cancellation is `PipelineError::Cancelled` (message `cancelled`). A negative
`clip_skip` is clamped to 0 before the existing D4 `ClipText` API (D4 already does that in `ImageApi`; no fixture
uses a negative value).

📐 **Text, noise, guidance.** Classifier-free guidance is on when `guidance > 1.0 + 1e-9`. Text embeddings are
`base.text_embeddings(prompt, negative, cfg, clip_skip)` of shape `[B, 77, C]` (`B = 2` with guidance: negative
first, prompt second), downloaded once; each of the `B` rows is repeated `F` times consecutively (diffusers'
`repeat_interleave`), giving `[B·F, 77, C]`: batch indices `0…F−1` are the negative clip and `F…2F−1` the prompt
clip. The noise is `Rng(seed).normal(4·F·h·w)` in PyTorch's `[C, F, h, w]` order, then rearranged by `to_frames`:

```
src = (ch · F + fr) · hw + p          (C, F, h, w)
dst = (fr · hw + p) · 4 + ch          (F, h·w, 4)
```

and multiplied by `sched.init_noise_sigma()`. For the tiny worked request `64×64`, `F = 3`, `h = w = 8`:
`hw = 64`, `frame_len = 64·4 = 256`, 768 noise floats; channel 1's first number is stream entry `1·3·64 = 192` and
lands at index 1 of frame 0. With guidance the batch uploads the scaled state twice as `[2F, h, w, 4]`; the UNet's
output has `2·frame_len` per frame and `guided[k] = e_neg[k] + (float)guidance · (e_prompt[k] − e_neg[k])`. Without
guidance the batch is `[F, h, w, 4]` and the output is copied back unchanged.

Every step calls `listener.progress(0, steps, None)` once before the loop; inside the loop it checks
`listener.cancelled()` (returning `Cancelled`), runs the UNet, optionally builds a preview when
`wants_preview()` and `i + 1 < steps`, calls `sched.step` (ancestral noise, when requested, is the next draw of the
same stream through `to_frames`), then calls `step_hook(i, &x)` and `listener.progress(i + 1, steps, preview)`.

**Preview.** `x0 = sched.predict_original(guided, i, x)`; the first frame's `frame_len` values go through
`LatentPreview::render(..., lh, lw, false)` (the SD 1.x 4×3 matrix of D4). The tiny `64×64` clip's preview is
`8×8` pixels; the API embeds it as a base64 PNG.

**Decoding.** `last_latents = x` (frames-major `[F, lh·lw, 4]`). The decoder divides by `1f / scaling_factor` in
`f32` (Java's `1f / vae.scalingFactor`) and loops over chunks of `decode_chunk` frames (default 1; `set_decode_chunk`
clamps to at least 1): for each chunk it calls `vae.decode(z, n, lh, lw)`, copies the unit-float pixels into
`last_pixels` (`F·w·h·3` floats), converts each frame with D4's `Imaging::from_unit` (`clamp(round((v/2 + 0.5)·255),
0, 255)`), and calls `listener.decoded(fr, f)` after the chunk. Timings `text_ns`, `unet_ns`, `vae_ns`, `total_ns`
are nanoseconds of the last `generate`, and `main().trim(1 GiB)` / `vae().trim(1 GiB)` run after it, even when a
step or decode fails, like Java's `finally`. `step_hook` receives the whole clip `[F, h·w, 4]` after each step (the
Java `BiConsumer<Integer,float[]>`).

**Benchmark switch.** Java's `-Djllm.video.nomotion=true` is read here as the environment variable
`JLLM_VIDEO_NOMOTION=true` (case-insensitive); when set, `unet.forward` gets `frames = 1` for timing the image
layers alone (the clip is garbage, as Java says). The default is false.

**Metal / D7.** `Devices::open("metal", ...)` uses the merged D7 `MetalOps` path (f16/f32 according to
`video.precision`), and `auto` takes Metal when `jllm_metal::metal::available` says so, falling back to the CPU
float32 device when no GPU library is usable; explicit `metal` reports the device error. D6 never pretends to run on
the GPU.

## 34.4 The encoders and their bitstreams

📐 **Format.** `Format::parse(s, ffmpeg_available)` trims, lower-cases and maps `""`/`"auto"` to `Mp4` when ffmpeg is
available else `Webp`; `"mp4"`/`"h264"` → `Mp4`; `"webp"`/`"awebp"` → `Webp`; `"gif"` → `Gif`; anything else is
`unknown video format '<s>' (mp4, webp, gif, auto)`. `encode(frames, fps, format, ffmpeg)` checks the same rules as
Java: non-empty frames (`no frames`), `0 < fps <= 240` (`fps must be above 0 and at most 240`), and all frames the
same size (`all frames must have the same size`), then dispatches to `gif`, `webp` or `mp4`. The check is repeated
inside each writer because Java's public `gif`/`webp`/`mp4` methods also call it.

### GIF

📐 **Palette (median cut, 256 colours, one for the whole clip).** Let `total` be the sum of `w·h` over all frames
and `step = max(1, total / 120000)`. Walk every pixel of every frame with a flat counter `k`; keep the RGB packed as
`0xRRGGBB` at every `k % step == 0`. The initial box is `[0, n)` of the kept samples. While there are fewer than
256 boxes:

* For each box with at least 2 samples compute per-channel `lo`/`hi` and score each axis with
  `(hi − lo) · sqrt(box size)`; keep the strictly largest score (ties keep the earlier box/axis; an all-equal box
  contributes 0, so the loop stops when no box has a positive score).
* Split the winning box at `mid = start + (end − start)/2` after sorting its samples by that channel (the sort key is
  `((v >> shift) & 255) << 32 | v`, i.e. primary channel first, then the whole packed RGB; Java's signed `long`
  sort is the same for these non-negative values).
* Replace the box with `[start, mid)` and append `[mid, end)`.

Each box's palette entry is the integer mean of its samples' R, G and B (unused entries stay 0 = black). The full
256-entry table is written even when fewer boxes exist.

**Nearest colour and dithering.** `nearest(pal, r, g, b, cache)` indexes a 32768-entry cache by the top 5 bits of
each channel: `key = ((r>>3)<<10) | ((g>>3)<<5) | (b>>3)`. On a miss it compares against palette entries using the
cell centre `(c & 0xf8) | 4` and distance `3·dr² + 4·dg² + 2·db²`, keeping the first index on a tie, and stores it.
`quantize` is serpentine Floyd–Steinberg over two error rows of `(w + 2)·3` floats (row `y` uses the stored row
`y & 1`; the next row is cleared first; even rows walk left to right, odd rows right to left):

```
want[c] = clamp(round(pixel + cur[(x+1)·3+c]), 0, 255)
idx    = nearest(..., want)
e      = clamp(pixel + cur[(x+1)·3+c] − palette[idx][c], −64, 64)
cur[(x + dir + 1)·3+c] += e·7/16      nxt[(x − dir + 1)·3+c] += e·3/16
nxt[(x + 1)·3+c]       += e·5/16      nxt[(x + dir + 1)·3+c] += e·1/16
```

`dir` is `+1` left-to-right and `−1` right-to-left; `round` is Java `Math.round(float)` and the clamp is evaluated
after rounding, as in Java. The error used is the *original pixel plus the carried error minus the chosen colour*
(not the clamped `want`).

**LZW.** `lzw` writes 9..12-bit LSB-first codes with clear = 256, end = 257, next code = 258. Its open-addressing
table has 8209 slots (`key = prefix·256 + byte`, initial slot `(key·40503) & 0x1fff` wrapping 32-bit, probe
`(slot + 1) % 8209`); slots store `key + 1` (0 means empty) and the code. When the next code reaches `1 << bits`,
the width grows up to 12; when the table is full at 4096, a clear code is written, the table is zeroed, next = 258
and width = 9. The output bytes are cut into sub-blocks of at most 255 bytes, each preceded by its length byte, and
the file writes a 0-length block terminator after them.

**File layout.**

```
"GIF89a" (6)
le16(w), le16(h)
0xF7, 0, 0                     global colour table, 256 entries, 8 bits/primary, background 0, aspect 0
256 × (R, G, B)                palette bytes
if frames > 1:
  21 FF 0B "NETSCAPE2.0" 03 01 00 00 00      loop forever
for each kept (frame index, delay cs):
  21 F9 04 04  le16(delay)  00 00            graphic control extension
  2C  le16(0) le16(0) le16(w) le16(h) 00     image descriptor (no local table, not interlaced)
  08                                          LZW minimum code size
  LZW sub-blocks
  00                                          block terminator
3B                                           trailer
```

*Worked example.* The 1×1 smooth 4-frame clip at 8 fps is 901 bytes in
`fixtures/media/diffusion/video_java/gif_1x1_smooth_4f_8fps.gif`: bytes `47 49 46 38 39 61 01 00 01 00 f7 00 00`
(`GIF89a`, 1×1, flags `F7`) followed by the 768-byte palette (its first entry is `80 ff 00`: the sample's single
pixel colour), the 19-byte NetScape loop block, four frame blocks (delays `13, 12, 13, 12` cs, summing to
`50` cs = 0.5 s) and the `3B` trailer. The 5-frame 64×48 clip's delays are
`13, 12, 13, 12, 13` cs (running total 63 cs = 0.63 s; 5 frames at 8 fps is 62.5 cs, rounded once at the end).

### WebP (animated lossless)

📐 **Chunk writer.** `chunk(o, fourcc, data)` writes the 4 ASCII bytes, little-endian `le32(data.len())`, the data,
and one zero pad byte when the data length is odd. `le16/le24/le32` are little-endian writes of the low 16/24/32
bits. The file is `RIFF`, `le32(body.len())`, then `body`; `body` starts with `WEBP`. One frame writes only a
`VP8L` chunk containing `Vp8l::encode(w, h, rgb)` (the D4 lossless bitstream moved into an even-length chunk). More
than one frame writes:

```
"VP8X" len 10:  02 00 00 00 | le24(w−1) | le24(h−1)      animation flag, reserved, canvas size
"ANIM" len 6:   le32(0xffffffff) | le16(0)                background colour, loop forever
for each frame i:
  ANMF data (length L):
    le24(0), le24(0), le24(w−1), le24(h−1)                offset 0,0; frame size
    le24(max(1, delay(i, fps, 1000)))                     duration in milliseconds (at least 1)
    0x02                                                  do not blend, do not dispose
    chunk("VP8L", Vp8l::encode(w, h, frame.rgb))          payload + pad if odd
```

*Worked example.* `webp_1x1_smooth_4f_8fps.webp` is 236 bytes, starting
`52 49 46 46 e4 00 00 00 57 45 42 50` (`RIFF` size `0xE4` = 228 = file length − 8, `WEBP`), then
`56 50 38 58 0a 00 00 00 02 00 00 00 00 00 00 00 00 00 00 00` (`VP8X`, length 10, animation, 1×1) — 18 bytes —
and `41 4e 49 4d 06 00 00 00 ff ff ff ff 00 00` (`ANIM`, length 6) — 14 bytes. The remaining 192 bytes are four
48-byte ANMF chunks (4-byte id + 4-byte length `0x28` = 40 + 40 data bytes each: 16-byte ANMF header + 24-byte
`VP8L` chunk). The single-frame still WebP `webp_40x30_noisy_1f_8fps.webp` is 2292 bytes and starts directly with
`RIFF ... WEBP VP8L` (`56 50 38 4c df 08 00 00 2f 27 40 ...`), no `VP8X`/`ANIM`/`ANMF`. WebP durations use
`delay(i, fps, 1000).max(1)` so every frame has a duration even at very high fps; the 4-frame 8 fps clip totals
500 ms.

**Shared delay rule.** `delay(i, fps, scale) = round((i+1)·scale/fps) − round(i·scale/fps)` with Java
`Math.round(double)` (floor(x + 1/2), NaN 0). `scale = 100` for GIF cs and `1000` for WebP ms, so the running total
is exact: 8 fps gives GIF `13, 12, 13, 12, …` and WebP `125, 125, …`.

**GIF timing above 50 fps.** Browsers play a 0 or 1 cs GIF delay as 10 cs, so `gif_timing(n, fps)` computes
`t[i] = round(i·100/fps)` cs for `i = 0..n`, keeps frame 0, then keeps frame `i` when
`t[i] − t[last kept] >= 2`; if the last kept frame would end less than 2 cs before `t[n]` it is dropped and its
time joins the previous frame. Each kept frame lasts `max(2, next kept start − its start)` (last until `t[n]`). Up
to 50 fps all frames survive with the `delay(i, fps, 100)` values; at 60 fps 12 frames become 8 frames at indices
`0, 1, 3, 4, 6, 7, 9, 10` with delays `2, 3, 2, 3, 2, 3, 2, 3` cs = 20 cs = 0.2 s (40 pictures per second at the
requested speed; writing 1 cs or clamping every short frame to 2 cs would stretch the clip). WebP keeps every
frame. `delay` and `gif_timing` are public in `video_encoder` for the same checks as Java's package-private
methods.

### MP4 through ffmpeg

📐 `resolve_ffmpeg(setting)` is Java's: `None` setting → `"auto"`; Java `trim()`, case-insensitive `off` →
`None`; `""` or `auto` → the executable `"ffmpeg"`, anything else → that path. It runs `<exe> -hide_banner -version`
with stdio discarded and waits at most 10 s (killing on timeout); exit status 0 returns `Some(exe)`, any spawn
error / non-zero status / timeout returns `None`.

`mp4(frames, fps, ffmpeg)` with `ffmpeg = None` fails with
`MP4 output needs ffmpeg: install it (video.ffmpeg=auto finds it on the PATH) or use webp / gif`. Otherwise it
creates a temporary `jllm-video-*.mp4` file (auto-deleted on drop) and tries the codecs `["libx264", "mpeg4"]` in
order, returning the first success or the first error. The command mirrors Java exactly:

```
ffmpeg -hide_banner -loglevel error -y
  -f rawvideo -pix_fmt rgb24 -s {w}x{h} -framerate {Java Double.toString(fps)} -i -
  -vf pad=ceil(iw/2)*2:ceil(ih/2)*2
  (-c:v libx264 -preset medium -crf 17 | -c:v mpeg4 -q:v 2)
  -pix_fmt yuv420p -movflags +faststart -an -f mp4 {temp path}
```

Raw frame bytes are written to the child's stdin and stdin is closed; stdout and stderr are drained on two threads
(Java's `redirectErrorStream` merges them); the child is polled with a 300 s deadline (`ffmpeg did not finish
within 300 s` after SIGKILL). A non-zero exit is
`ffmpeg (<codec>) failed: <stripped log>`; any write failure while feeding frames is ignored because ffmpeg's exit
message explains it. The `-framerate` argument is formatted with Java's `Double.toString` (so `8.0`, not `8`), as
`String.valueOf(fps)` does in Java. The MP4 bytes depend on the installed ffmpeg build; the test checks the `ftyp`
box and that both encode paths agree, not exact media bytes.

## 34.5 The video API, store, models and CLI

📐 **`VideoApi::generate`.** `Config { ffmpeg: Option<String>, default_format }` with
`ffmpeg_available() = ffmpeg.is_some()`. The fields, defaults and validation messages are the Java ones:

* `prompt` required and not blank (`javastr::is_blank`); `n` 1..4 (`n must be 1 to 4`);
* `response_format` `b64_json` (default) or `url`;
* output format key `output_format` else `format`, default `cfg.default_format`, parsed by `Format::parse`;
  `auto` picks MP4 only with ffmpeg; MP4 without ffmpeg is `mp4 output needs ffmpeg on the server (video.ffmpeg);
  use webp or gif` (400 before any generation);
* `size`: `auto`/blank uses `defaults.size × defaults.size`; otherwise lower-case split at `x`, Java
  `Integer.parseInt` after `trim` of the first two parts (`size must look like 512x512`), then each side must be a
  multiple of `pipe.size_multiple()` and at least it (`size must be a multiple of {mult} on both sides for this
  model, got {w}x{h}`);
* `num_frames` (if the key exists, even null → default) else `frames`, default `defaults.frames`, 1..=`max_frames`
  (`num_frames must be 1 to {max} for this model`);
* `fps` default `defaults.fps`, `fps > 0 && fps <= 60` (`fps must be above 0 and at most 60`);
* `steps` default `defaults.steps`; `guidance` (key `guidance` if present, else `guidance_scale`) default
  `defaults.guidance`; `seed` if present and not null else a random 31-bit seed; `scheduler` default
  `defaults.scheduler` validated with `SchedulerKind::parse`; `clip_skip` default 0; `negative_prompt` default `""`;
* `include_frames`: absent / null / false / `"false"` / `""` → none; `true` → `"jpeg"`; string lowered otherwise
  must be `png`, `jpeg` or `jpg` (`include_frames must be png, jpeg or false`);
* `stream` defaults false (only when events exist); `preview` defaults true, so `partial_image` events are sent
  only when streaming and previews are on.

Clip `i` uses `seed.wrapping_add(i)` and `clip_skip`; the listener emits `video_generation.progress` with
`{type, video, step, steps}`, `video_generation.partial_image` with `{..., width, height, b64_json}` (a PNG of the
latent-resolution preview), `video_generation.decoding` with `{type, video, frame, frames}`, and
`video_generation.completed` (`type, video`, then the item fields in order). A send error sets the gone flag (later
events are dropped); listener cancellation while generating returns
`{created, model, data: <clips done so far>, cancelled: true}`. A `PipelineError::Invalid` becomes a 400
`ApiException`; a model error becomes a 500 `ApiException` with `video generation failed: …`. Each item is built by
`file()` in this insertion order:

```
url | b64_json, format, mime_type, width, height, frames, fps, duration, bytes, seed, revised_prompt, frame_images?
```

`duration = round(frames / fps · 1000) / 1000` with Java `Math.round`; `bytes` is the encoded length; `frame_images`
holds standard base64 PNGs or JPEGs (`quality = 0.92`) in frame order. The response object order is
`created, model, data, usage {videos, frames, steps}, timing {seconds (rounded to ms), text_s, unet_s, vae_s,
encode_s}`. `created` is `System.currentTimeMillis()/1000` (whole seconds).

📐 **`VideoApi::encode`.** `frames` must be a non-empty JSON array of at most 256 base64 / data-URL strings
(`frames must be a non-empty list of base64 pictures`, `at most 256 frames`); `fps` default 8 with the same 1..60
check; `response_format`; output format; each entry goes through `decode_field` (null/blank is an empty entry,
`http(s)://` is refused with `frames as a URL is not supported: send the pictures as base64 or data URLs`, MIME
base64 accepts non-alphabet characters like Java's `Base64.getMimeDecoder()`, invalid input is
`frames is not valid base64`) and then `Imaging::decode`. Frames whose size differs from the first are resized to
the first with D4's `Imaging::resize_image` (bicubic, antialiased); after resizing, a side over 4096 is a 400
(`frames larger than 4096 pixels on a side are not supported`). The result is
`{created, model, data: [item], timing: {seconds}}` with the same item keys except no `seed`/`revised_prompt` and no
usage. `VideoEncoder`'s `InvalidArgument` errors become 400; I/O errors become
`ApiException { status: 500, code: None, message: "could not write the {ext} file: …" }`.

📐 **`VideoStore`.** A bounded in-memory LRU by count and bytes: `put(bytes, Format)` draws 12 bytes from
`/dev/urandom` (fallback hash of time and pid) and formats them as 24 lowercase hex characters, appends the
`Clip { data, ext, mime }` at the most-recent end, adds its length to `bytes`, and evicts from the oldest end while
`len > max_clips || (bytes > max_bytes && len > 1)`. `get(id)` returns a clone of the clip and moves it to the
recent end, `None` when unknown or evicted. Size is `len()`.

📐 **`VideoModels`.** `default_id` delegates to `ImageModels::default_id`. `is_adapter_dir(dir)` is true when
`config.json` is a regular file, is valid JSON and has `_class_name = "MotionAdapter"` (any read/parse error is
false); `is_adapter_repo(files, Some(config_text))` additionally requires a `config.json` entry in the listing
(`None` config text or a parse error is false). `adapter_folder` returns the source itself when it is a local
adapter folder, else `s.get("model.dir")/source.replace('/', "_")`. `resolve_adapter`:

* return the folder when it already is an adapter directory with `diffusion_pytorch_model[.fp16].safetensors`;
* if the source is a local directory, fail with `<source> is not a motion adapter folder (config.json of class
  MotionAdapter and diffusion_pytorch_model[.fp16].safetensors)`;
* otherwise list the Hub repository, create the folder, `ensure` `config.json`, check it is a MotionAdapter
  (`<source> is not an AnimateDiff motion adapter repository (its config.json is not of class MotionAdapter)`),
  choose `diffusion_pytorch_model.fp16.safetensors` if listed else the plain file (error
  `<source> has no diffusion_pytorch_model[.fp16].safetensors`), compare its size against `fs4::available_space`
  (`need {:.1} GB for {source} but only {:.1} GB are free`), print
  `Downloading {source}@{revision} ({weights}, {:.1} MB) into {dir}`, and download only that weights file.

`load(s, hub, adapter_source)` reads `video.base-model` and calls `load_with_base`, which resolves adapter and base
(through D4 `ImageModels::resolve`), opens `Devices::open(video.backend, video.precision, false)` (merged D7 Metal or
CPU), constructs the pipeline and applies `image.vae-tile`, `image.vae-tile-overlap` and `video.decode-chunk`.

📐 **`VideoCli::run`.** The prompt defaults to `"a red balloon floating over a green hill, white clouds moving,
photo"` when `prompt` is unset; `ffmpeg = resolve_ffmpeg(Some(video.ffmpeg))`; loads `VideoModels::load`, prints
`description()`, then applies the Java defaults and `pick(image.key, video.key)` rule (a flag/key given overrides the
`video.*` value only when its source is not `"default"`): steps `<= 0` → defaults, guidance `< 0` → defaults,
seed `< 0` → `sampling.seed` if non-negative else a random 31-bit seed, empty scheduler → defaults; width/height 0
`(0,0)` → defaults square, one side 0 → the other side for both. Frames and fps come from `video.frames` and
`video.fps`; the format is `Format::parse(video.format, ffmpeg.is_some())`; `video.format=mp4` without ffmpeg is
`video.format=mp4 needs ffmpeg (video.ffmpeg={value} found none)` and `mp4 output needs ffmpeg: choose a .webp or
.gif file name` after the output name is resolved. The progress listener prints `\rstep s/t ` for `s > 0` and
`\rdecoded frame f/t `; the summary line has the same Java format
`\n{n} frames {w}x{h}, {steps} step(s), guidance {g:.1}, seed {seed}: {s:.1} s (text {:.2}, unet {:.1} = {:.2} per
step, vae {:.1})`. The output name is `image.out` when its source is not default, else non-empty `video.out`, else
`video.<ext>`. In the AnimateDiff path an extension after the last `.` and after the last `/` that is `mp4`, `webp`
or `gif` (lower-cased) re-selects the format; an unknown extension is kept with the current format; a name without
such a dot gets `.ext` appended.

`run_wan(s, source)` reuses D5's `request_from_settings` with the same Wan defaults (13 frames when `video.frames`
is default, 4k+1 rounded down otherwise, 30 steps, guidance 5, 480×272 unless width given, `unipc`), constructs
`WanPipeline::with_cache(dir, &devices, true, video.text-encoder-cache)` (always int8 text encoder), prints the
Wan summary (`transformer` instead of `unet`, `%.1f` timings), `video.fps` default 16 when its source is `"default"`
else `getFloat`, chooses the file extension as Java does (any dot after position 0 re-parses the format, otherwise
appends `.ext`) and writes the frames converted from `vision::Rgb` to `imaging::Image` through `VideoEncoder`.

## 34.6 Server-side video boundary

The SV4 server (`crates/jllm-server/src/video_http.rs`) keeps its `Send + Sync` traits `VideoPipeline` and
`VideoEncoder`; D6 adds two small real adapters there without changing the existing unavailable defaults:

```rust
// load or construct a real AnimateDiff pipeline
let pipe = jllm_server::video_http::MediaVideoPipeline::from_settings(&s, &hub, adapter_source)?;
// or MediaVideoPipeline::new(jllm_media::diffusion::VideoPipeline::new(&base, &adapter, dev)?)
let http = VideoHttp::with_encoder(
    std::sync::Arc::new(pipe),
    std::sync::Arc::new(jllm_server::video_http::MediaVideoEncoder),
    model_id,
    config,
);
```

`MediaVideoEncoder` converts `ImageFrame` to `imaging::Image` and calls `video_encoder::encode`, mapping
`InvalidArgument` to a 400 `PipelineError::Invalid` and I/O errors to `PipelineError::Failed` (the server wraps those
as `could not write the {ext} file: …`). `MediaVideoPipeline` holds `Mutex<media::VideoPipeline>` (serialising
generation like Java's `synchronized generate`), forwards `description`/`defaults`/`max_frames`/`size_multiple`,
converts requests and the listener (including preview PNGs and decoding events), maps `Invalid`/`Cancelled`/`Image`
errors and returns frames with RGB plus PNG and JPEG (quality 0.92) bytes so `/v1/videos/generations` and
`/v1/videos/encode` work end to end. `jllm serve` now loads the video model with `VideoModels::load` and constructs
`VideoHttp::with_encoder(MediaVideoPipeline, MediaVideoEncoder, ...)`, prints the Java `Video model <id>: ...` line and
adds the `/v1/videos/generations` route suffix. `VideoHttp::new` still keeps `UnavailableVideoEncoder` only for the
legacy SV4 fallback test; `/v1/videos/encode` resizes mismatched frames with D4 `Imaging::resize_image` and
`include_frames` encodes on demand with `Imaging::png`/`jpeg`. `jllm-server`'s
`video_http_generates_through_the_real_tiny_animatediff_pipeline` test drives the real adapters over HTTP on the tiny
fixtures.

## 34.7 Differences from Java and why

| | Java | Rust | Why |
|---|---|---|---|
| pipeline errors | `IllegalArgumentException`, nested `CancellationException`, `IOException` | `PipelineError::{Invalid, Cancelled, Image}` (D4) | one typed result through `VideoApi`; messages identical |
| `VideoPipeline.Request` / `Defaults` | records with `int` fields | plain structs, `i32` sizes, `f64` guidance | Rust has no records; same wire/validation values |
| `step_hook` / `Listener` | `volatile BiConsumer`, anonymous interface | `Option<VideoStepHook>`, `Option<&mut dyn Listener>` | borrow-checked callbacks; a handler can hold state in the caller |
| `Ops` / hooks bounds | unrestricted Java interfaces | `Ops: Sync + Send`, D4/D6 hook boxes `+ Send` | lets `MediaVideoPipeline` sit in the server's `Send + Sync` trait behind a `Mutex`; no behavior change |
| negative `clip_skip` | passed to `ClipText` | clamped to 0 | D4's `usize` `ClipText` API already normalizes; no fixture uses it |
| `-Djllm.video.nomotion` | JVM system property | env `JLLM_VIDEO_NOMOTION=true` | no JVM properties in the Rust binary |
| GIF / WebP | hand-written Java loops | same loops, same integer/f32 order | bytes are required identical; all 19 fixtures match exactly |
| GIF palette sample | `ArrayList<int[]>`, `Arrays.sort(long[])` | `Vec<(usize,usize)>`, `Vec<u64>::sort_unstable` | same tie-breaking and key order; no Java collections needed |
| MP4 process | `ProcessBuilder`, virtual-thread drain, `waitFor(300s)` | `std::process::Command`, two drain threads, polled 300 s deadline | same command line and error messages; bytes depend on the external ffmpeg build |
| MP4 error stream | `redirectErrorStream(true)` merged | stdout + stderr concatenated after exit | same message content for the error path; ffmpeg writes diagnostics to stderr |
| `resolve_ffmpeg` | `ProcessBuilder(...).readAllBytes()` | stdio `null`; only exit status is used | avoids pipe fills; same result and 10 s limit |
| `VideoApi` / `ApiException` / `Events` | inside `VideoApi`, reuses `ImageApi` | `video_api` reuses D4 `image_api::{ApiException, Events}` | one error/event vocabulary across media APIs |
| base64 / random seed | `java.util.Base64`, `ThreadLocalRandom` | `mime_base64` from D4, `/dev/urandom` with hash fallback | same decoding rules and 31-bit seed range; not deterministic across runs either way |
| `frame_images` PNG / JPEG | ImageIO | D4 `imaging::png` / `jpeg` (`png`, `jpeg-encoder`) | bytes are not required to equal ImageIO; PNG decodes to the same pixels, JPEG is lossy as before |
| `VideoStore` | `LinkedHashMap(accessOrder)` + `SecureRandom` | `Vec` LRU + `/dev/urandom` fallback | same eviction/order and 24-hex ids; no crypto dependency |
| `VideoStore.Clip` | record `data, ext, mime` | `Clip` struct with public fields | Rust value type |
| `VideoModels` free space | `Files.getFileStore(dir).getUsableSpace()` | `fs4::available_space` | same crate as D4 `DiffusersRepo` / H1; same GB message |
| `VideoCli` / `runWan` | mutates `Settings`, checks `source(...)` | same `pick` rule over `jllm_base::Settings`, `Result` returns | matches D4 `ImageCli`; text formatting uses Rust's `{:.1}`/`{:.2}` of the same values |
| server integration | `VideoHttp` holds one `VideoPipeline` directly | `MediaVideoPipeline` wraps it in a `Mutex`; `MediaVideoEncoder` adapter | the server's handler must be `Send + Sync`; Java's method is `synchronized` and effectively serialized too |
| `unsafe` | FFM only in unrelated classes | `#![forbid(unsafe_code)]` in all D6 modules | safe API only |

## 34.8 How it is checked

`cargo test -p jllm-media --test video`: **7 tests** in `crates/jllm-media/tests/video.rs`, all passing:

| Test | Oracle and numbers |
|---|---|
| `scheduler_video_test` | `VideoTest.scheduler`: DDIM linspace 4 steps `999, 666, 333, 0`; 25 steps `999, 957, 916, … 0`; leading 4 steps `751, 501, 251, 1`; `addNoise` then `predictOriginal` returns the clean latents within `1e-5`; `Kind.parse("DDIM")` |
| `encoders_match_java_bytes_and_roundtrip` | All **19** committed Java 21 encoder fixtures (total 155,506 bytes: 11 WebP + 8 GIF): every encoded byte identical; WebP decoded by the ported `Vp8lDecoder` back to the exact input pixels and expected millisecond durations (`125` ms each for 4 frames at 8 fps, 500 ms total; 5 frames at 7.5 fps: `133, 134, 133, 133, 134` ms, 667 ms total); single frame is a still `VP8L`; smooth 256×192 two-frame WebP is 45,328 bytes < 73,728 = raw/4; GIF decoded by the `gif` crate with exact delays (5 frames 8 fps: `13, 12, 13, 12, 13`; 12 frames 60 fps: 8 frames `2, 3, 2, 3, 2, 3, 2, 3`, 20 cs total), worst PSNR on the 64×48 clip > 25 dB, noisy 120×100 clip (LZW resets) decodes; `gif_timing`/`delay` checked over `1, 7.5, 8, 12, 16, 24, 25, 30, 33.3, 49.9, 50` fps (all frames, exact delays) and above 50 fps (`50.1 .. 240`, `n = 1, 2, 3, 7, 16, 61`: delays ≥ 2 cs, order, total length); format parse aliases/error; error messages for empty frames, bad fps, mixed sizes; MP4 without ffmpeg message; `resolve_ffmpeg("off")`, bad path; with the local ffmpeg a 64×48 6-frame MP4 starts with `ftyp` (test ran here; skips when ffmpeg is absent) |
| `video_pipeline_equals_diffusers_stages` | `VideoCompare` CPU f32 on tiny-sd + tiny-motion-adapter: initial noise **exact** (`max diff 0`) for all three refs; `ref-video-ddim` UNet rel **`1.104e-6`**, latents `1.663e-6`, frames `1.753e-6`, step 0/1/2 `1.672e-6`/`1.664e-6`/`1.663e-6`, PSNR **`130.5 dB`**; `ref-video-euler` UNet `1.190e-6`, latents `3.237e-6`, frames `3.565e-6`, PSNR **`126.2 dB`**; `ref-video-dpmpp_2m` UNet `9.681e-7`, latents `2.507e-6`, frames `2.039e-6`, PSNR **`129.9 dB`** (all limits `1e-5` relative, PSNR > 90 dB); defaults/info/description/size_multiple/max_frames/weight_bytes; `Devices::open("metal")` uses the merged Metal device (or its device error) |
| `video_pipeline_validation_cancellation_preview_and_cli` | Validation messages (size multiple 32, >1024×1024, frames `1..8`, steps, guidance, scheduler), inpaint and SDXL base refusal (when tiny-sdxl UNet present), cancellation `Cancelled("cancelled")`, progress sequence including a `4×4` preview at latent resolution, decoded chunking `(1,2),(2,2)` then `(2,2)` with `set_decode_chunk(2)`, `last_latents`/`last_pixels` sizes and timings, `set_vae_tiling`; `VideoCli::run` writes a 64×64 GIF and a WebP when `image.out` ends `.webp` (local tiny model); `VideoModels` adapter detection/`default_id`/local load/incomplete folder error |
| `video_store_and_api_generation_encode_streaming` | `VideoStore` eviction at 2 clips / 1000 bytes, 24-hex ids, LRU reorder, ext/mime kept; `VideoApi::generate` `n=2` URL response (seeds 7 and 8, dimensions, format/mime, usage/timing keys, stored WebP decodes to a 64×64 frame), `b64_json` + `include_frames` PNG (`64×64` decoded) and `true` → JPEG (`FF D8`), `false` absent; streaming 3 progress events, partial image `8×8` at step 1 (base64 PNG), decoding event and completed event; `preview: false` sends no partial image; cancel during streaming returns `cancelled:true` empty data; 16 validation cases/messages; `/v1/videos/encode` GIF from two 32×24 pictures (bytes, dimensions, duration `0.5`), URL/WebP with mismatched 64×48 frame resized to 32×24, and 11 encode validation cases (empty/blank/URL/bad base64/bad image/fps/format/mp4/257 frames/4097 side) |
| `video_models_fake_hub_download` | `VideoTest.modelDownload`: local fake Hub serves the listing, `config.json` and fp16 weights; `resolve_adapter` downloads only `config.json` and `diffusion_pytorch_model.fp16.safetensors` into `model.dir/test_adapter`, leaves `README.md` and the plain weights alone, a second call makes no weights request (`1` request total); `is_adapter_repo` on the listing/config, empty listing, null config; `default_id("guoyww/animatediff-motion-adapter-v1-5-2")` |
| `video_cli_wan_writes_a_clip` | `VideoCli::run_wan` on tiny-wan: recognises the Wan folder, runs one Euler step (`32×32`, 1 frame, guidance 0, seed 7, text-encoder cache off), writes a one-frame 32×32 WebP (parsed back) |

Fixtures added under `rust/fixtures/media/diffusion/`:

| Fixture | What it is |
|---|---|
| `video_java/*.{webp,gif}` (19 files + `index.json`, 155,506 bytes total) | Java 21 `VideoEncoder.webp`/`gif` on `VideoTest.sampleFrames`: WebP for 4 shapes × smooth/noisy, still 40×30, smooth 256×192, 5 frames at 7.5 fps; GIF for 64×48 5f@8, 32×24 12f@60, 120×100 2f noisy@12, 37×29 smooth/noisy 4f@8, 1×1 4f@8, 3×200 noisy 4f@8, single frame 64×48@8; each file is ≤ 45,328 bytes; `index.json` records width, height, frames, fps, noisy flag, byte length and SHA-256 |
| `ref/ref-video-ddim`, `ref/ref-video-dpmpp_2m` | diffusers reference stages copied from `src/test/resources/diffusion/` (`ref-video-euler` was already committed by D1-D3); each folder 144–252 KB, all files under 1 MB |
| `repo/tiny-motion-adapter` (already committed by D4/D5) | the tiny random MotionAdapter (`config.json` + 439,912-byte safetensors) used by all pipeline tests |

The Java fixtures were generated in a scratch directory outside the repository (per AGENTS.md): the original
`VideoEncoder.java`, `Vp8l.java`, `Imaging.java` and `Rng.java` copied with `GenVideo.java` and compiled with JDK
21.0.11 (`javac --release 21`); only the generated files were copied into `rust/fixtures/media/diffusion/video_java/`.
The `ref-video-*` folders are copies of the existing Java test resources.

**Whole-crate test run.** `cargo test -p jllm-media` runs **166 passed, 0 failed, 1 ignored** across the test
binaries plus 37 library unit tests (the ignored test is the pre-existing Whisper Metal audio benchmark); the `video`
binary contributes **7 passed**, `diffusion_d4.rs` (9), `diffusion.rs` (21) and `wan.rs` (8) all pass, and the
`jllm-server` media suite adds 11 tests including the real-pipeline HTTP end-to-end checks.

## 34.9 Not done and uncertain

* **Metal / GPU validation.** D7 `MetalOps`/`Devices` are merged and the f16/Metal tests live in
  `docs/33-metal-ops.md`; hardware parity and performance vary by machine and are not re-measured here, while the
  committed tiny pipeline tests run CPU float32.
* **Real models and MP4 bytes.** Only the tiny synthetic AnimateDiff and Wan pipelines are on disk; no real
  `stable-diffusion-v1-5` / `animatediff-motion-adapter-v1-5-2` clip was generated and no performance figure was
  measured. MP4 output runs with the local ffmpeg (`/opt/homebrew/bin/ffmpeg` here) and is checked for the `ftyp`
  box and matching lengths; its encoded bytes depend on the ffmpeg build and are not compared with Java's ffmpeg
  output. When ffmpeg is absent the test prints a skip and the `mp4` error path is still checked.
* **SV4 / CLI integration.** `MediaVideoPipeline` and `MediaVideoEncoder` are wired into `jllm serve`'s
  `serve --video-model`, and `jllm-server` has a tiny end-to-end HTTP generation test on the committed fixtures; the
  existing SV4 protocol tests still use fake pipelines and `VideoHttp::new` keeps the legacy fallback encoder. The
  `VideoApi` protocol is intentionally present in both `jllm-media::diffusion::video_api` (port of `VideoApi.java`,
  callable directly) and `jllm-server::video_http` (the SV4 HTTP layer); the server adapter bridges the two.
* **`VideoCli` registration.** `jllm video`, `serve --video-model` and `download --video-model` now call the merged
  `VideoCli::run`/`VideoModels` paths (tested on the tiny fixtures); Java's `ThreadLocalRandom` unseeded choice is
  `/dev/urandom` (or hash fallback), so an unseeded run is random in both.
* **Hub download edge.** The fake-Hub test covers listing, config, fp16-only selection and no re-download; the
  free-space failure branch, revision handling on a live Hub and the large adapter/weights files are not exercised
  (same limitation as D4/D5). `VideoModels::load` shares `ImageModels::resolve` for the base model.
* **Image frame bytes.** `frame_images` PNG and JPEG bytes are produced by D4's `png` / `jpeg-encoder` and are not
  bit-identical to ImageIO's; WebP and GIF clip bytes are the formats whose exact bytes are required and match.
  `include_frames` tests check PNG dimensions/pixels and JPEG signature, not exact compressed bytes.
* **Negative `clip_skip` / NaN guidance.** Java passes a negative `clip_skip` into `ClipText`; Rust clamps it to 0
  (the D4 `usize` API), and the Java `guidance < 0 || > 50` check lets NaN through; the Rust comparison does the
  same but no fixture exercises either edge. `VideoCli` summary text uses Rust's decimal formatting on the same
  values (matching the existing `ImageCli` choice) and has no byte-for-byte stdout fixture.
