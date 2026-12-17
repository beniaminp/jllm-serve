# 30 Wan 2.1: diffusion transformer, causal 3-D VAE, flow-matching sampler and pipeline

This chapter covers work package **D5** (`WanTransformer`, `WanVae`, `FlowScheduler`, `WanPipeline`, plus the small
`Devices` helper and the Wan settings boundary of the CLI) of `crates/jllm-media/src/diffusion/`. The Java side — the
model, the equations, the shapes and the history — is [docs/23 §23.12](../../docs/23-video-generation.md#2312-wan-21-how-far-it-got-and-what-remains);
the stack it is built on (`Ops` / `CpuOps`, the UMT5 encoder and Unigram tokenizer, `Rng`, `Checkpoint`, `Loader`) is
[chapter 25](25-diffusion.md). The plan is [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages), and
the rules for files are [AGENTS.md](../AGENTS.md).

Contents: [30.1 In plain words](#301-in-plain-words) · [30.2 Map of the files](#302-map-of-the-files) ·
[30.3 The diffusion transformer](#303-the-diffusion-transformer) · [30.4 The causal 3-D VAE](#304-the-causal-3-d-vae) ·
[30.5 Flow matching and UniPC](#305-flow-matching-and-unipc) · [30.6 The pipeline and the settings boundary](#306-the-pipeline-and-the-settings-boundary) ·
[30.7 Differences from Java and why](#307-differences-from-java-and-why) · [30.8 How it is checked](#308-how-it-is-checked) ·
[30.9 Not done and uncertain](#309-not-done-and-uncertain)

---

## 30.1 In plain words

🧸 Wan 2.1 is a different kind of video maker from AnimateDiff. AnimateDiff is a picture painter (a UNet) with a few
extra rooms that look sideways at the other pages. Wan is a *diffusion transformer*: it cuts every frame of the little
sketch into bricks, forgets which brick came from which picture position except for three stamps (which frame, which
row, which column), and lets every brick look at every other brick — in this frame and in all other frames — at every
layer. The words of the prompt are a second pile of bricks that every video brick may look at.

Around the transformer are two other machines. The **causal 3-D VAE** is a darkroom that develops a strip of tiny
latent frames into real pictures: it packs 4 frames into 1 and 8 × 8 pixels into 1, and it only ever looks backwards in
time, so the first latent frame is a single picture and each further one gives four more frames. The **flow-matching
sampler** walks from a heap of noise to the finished clip in straight steps; at each point the transformer says which
way the straight line goes (`v = noise − clean`), and UniPC takes a step, peeks back at its own last step and corrects
itself.

The Rust code runs the same arithmetic, in the same layouts, with the same config keys, weight names, rounding order and
random numbers, against the CPU float32 reference device. A tiny random pipeline (`tiny-wan`) and the reference outputs
of Hugging Face diffusers / transformers (`ref-wan-*`) are checked stage by stage; the numbers are in 30.8.

## 30.2 Map of the files

📐 `jllm_media::diffusion` (new D5 files):

| Java (`org.robomiri.jllm.diffusion`) | Rust (`crates/jllm-media/src/diffusion/`) | What it holds |
|---|---|---|
| `Devices` | `devices.rs` | main / VAE `Ops` pair and description; CPU float32; explicit `metal` is `Error::Unsupported(... WP D7)` |
| `FlowScheduler`, `FlowScheduler.Kind` | `flow_scheduler.rs` (`Kind` re-exported as `FlowSchedulerKind`) | flow sigmas / timesteps, Euler step, UniPC predictor + corrector |
| `WanTransformer` | `wan_transformer.rs` | `WanTransformer3DModel`: patch embedding, time/text conditioners, 2/30 blocks of self-attn + cross-attn + FFN, 3-D RoPE, unpatchify |
| `WanVae` | `wan_vae.rs` | `AutoencoderKLWan` decoder: causal 3 × 3 × 3 convolutions, ResNet + spatial attention, 4 up blocks with spatial/temporal resamplers |
| `WanPipeline`, `Request`, `Listener` | `wan_pipeline.rs` | request settings and validation, text encoding, noise layout, denoising loop with CFG, VAE decode, unit-float → RGB frames, timings / `last_latents` / `last_pixels` / `step_hook` |
| `VideoCli.isWanFolder`, `VideoCli.wanFrames`, `runWan` settings | `wan_pipeline.rs` (`is_wan_folder`, `wan_frames`, `request_from_settings`) | the Wan command-line boundary (see 30.6); the video file writer is WP D6 |

`Devices`, `FlowScheduler` / `FlowSchedulerKind`, `WanTransformer`, `WanVae`, `WanPipeline`, `Request`, `Listener`,
`Cancelled`, `MAX_TEXT`, `is_wan_folder`, `wan_frames`, `request_from_settings` and `is_cancelled` are re-exported at
`jllm_media::diffusion`. The module reuses D1–D3 (`Ops`, `CpuOps`, `Checkpoint`, `Loader`, `Umt5Encoder`,
`UnigramTokenizer`, `Rng`) and V1's `crate::vision::Rgb` as the frame type.

**Checkpoint layout.** `WanTransformer::new` opens `transformer/diffusion_pytorch_model[.fp16].safetensors` with
`Checkpoint` and reads the Java keys: `num_attention_heads` (40), `attention_head_dim` (128), `in_channels` (16),
`out_channels` (in_channels), `text_dim` (4096), `freq_dim` (256), `eps` (1e-6), `rope_max_seq_len` (1024),
`patch_size` (1, 2, 2). It refuses (the Java message) configurations with `image_dim`, `added_kv_proj_dim`,
`cross_attn_norm = false`, a `qk_norm` other than `rms_norm_across_heads`, or a patch not `(1, p, p)`. `WanVae::new`
reads `z_dim` (16), `dim_mult` (1, 2, 4, 4), `num_res_blocks` (2), `temperal_downsample` (the Java spelling),
`latents_mean` / `latents_std` (length `z_dim`, defaults 0 / 1), and refuses `is_residual` or a non-null `patch_size`.
`WanPipeline::new` requires `model_index.json` `_class_name = "WanPipeline"`, `tokenizer/tokenizer.json`,
`transformer/`, `vae/`, and reads `scheduler/scheduler_config.json` when present (else `{}`).

## 30.3 The diffusion transformer

📐 **Patchify → tokens.** A latent `[F, h, w, C]` is cut into `1 × ph × pw` patches (`ph = pw = 2` for Wan): token
`(fi, i, j)` has `ph · pw · C = 64` features in `(kh, kw, c)` order, so `N = F · (h/ph) · (w/pw)` tokens. The
checkpoint's `patch_embedding.weight` is `[dim, C, 1, ph, pw]`; Java (and Rust) transpose it to a linear weight
`[dim, ph·pw·C]` with three loops:

```
w2[o, (kh·pw + kw)·C + c] = pw[(o·C + c)·ph·pw + (kh·pw + kw)]
```

Tiny `ref-wan-dit` worked example: `F × h × w × C = 3 × 4 × 6 × 4`, patch `(1,2,2)` → `N = 3 · 2 · 3 = 18` tokens,
each `2 · 2 · 4 = 16` features, linear `16 → 48`. Output is unpatchified with the inverse copy loop into
`[F, h, w, out_channels]`.

**Time and text conditioning.** `t` becomes the sinusoidal vector of `UNet::timestep_embedding(t, freq_dim, true, 0)`
(`[cos | sin]`), then `time_embedder.linear_1 → SiLU → linear_2 = temb` and `time_proj(SiLU(temb)) = tproj` of width
`6 · dim` (tiny: 288). The text embedding `[L, text_dim]` goes through `text_embedder.linear_1 → GELU(tanh) →
linear_2` to `[1, L, dim]`; only the real tokens are encoded, and `WanPipeline` zero-pads to 512 rows before
`encode_text` (as diffusers does). Every block adds its learned `scale_shift_table [6, dim]` to the matching row of
`tproj` (and the output block adds `scale_shift_table [2, dim]` to `temb`):

```
modulate(x, tproj, table, spec)  x ← x · (1 + scale) + shift
   spec = {tprojStride, tprojScaleOffset, tprojShiftOffset, tableScaleOffset, tableShiftOffset}
   scale = table[...] + tproj[...],  shift = table[...] + tproj[...]
gated_add(res, y, tproj, table, stride, offset, tableOffset, batch)
   res + y · (table[tableOffset + c] + tproj[offset + c])
```

Toy dial from docs/23: row `[−1, 0, 1]` with `scale = 0.5`, `shift = 0.1` becomes `[−1.4, 0.1, 1.6]`; a gate of 0
removes the branch's answer. A block is exactly:

```
x ← x + gate₁ ⊙ SelfAttn( modulate(LN(x), tproj, table, {6d, d, 0, d, 0}) )     (3-D RoPE, RMS-normed q/k)
x ← x +       CrossAttn( LN_affine(x), text )                                  (RMS-normed q/k, residual x)
x ← x + gate₂ ⊙ FFN( modulate(LN(x), tproj, table, {6d, 4d, 3d, 4d, 3d}) )     (Linear → GELU tanh → Linear)
out = proj_out( modulate(LN(x), temb, out_table, {d, 0, 0, d, 0}) )
```

The gates are `tproj` rows 2 (self-attention) and 5 (FFN) plus the table; RMS norm is over the whole last dimension
(`dim`, all heads together) with `eps`; `attention` is scaled dot-product per head with no causal mask, as in `Ops`.
The residual of each attention linear is passed to `Ops::linear` (added after the linear); the cross-attention input
is the affine `norm2` of the current state, with `norm2.gamma/bias` from the checkpoint.

**3-D rotary positions.** For a head of width `hd`, Java computes `hw = 2 · (hd / 6)`, `tDim = hd − 2·hw` (integer
division: `hd = 128` → `44, 42, 42`; tiny `hd = 24` → `8, 8, 8`). Token `(fi, hi, wi)` gets `cos`/`sin` entries in
three consecutive groups, axis `ax` with `dims[ax]` channels:

```
freq = 1 / 10000^(2i / dims[ax])      angle = pos[ax] · freq     pos = [fi, hi, wi]
cos[token, o] = cos(angle),  sin[token, o] = sin(angle)   (rounded to f32, in double before)
```

For a real head (`22 + 21 + 21 = 64` pairs) token `(frame 2, row 5, column 7)` turns its first frame pair by 2,
row pair by 5, column pair by 7 radians; second pairs by `2/10000^(2/44) = 1.316`, `5/10000^(2/42) = 3.225`,
`7/10000^(2/42) = 4.515`. For the tiny head (`4 + 4 + 4 = 12` pairs) `dims = [8, 8, 8]`, so the first pair of each
axis turns by its position, the second by `position / 10000^(2/8)`. `Ops::rope` rotates channel pairs `(2i, 2i+1)` of
every head by `(c·a − s·b, s·a + c·b)` using the token's row (`r mod period`, `period = N`).

## 30.4 The causal 3-D VAE

📐 **Causal convolution.** A `3 × 3 × 3` weight `[O, I, 3, 3, 3]` is split into three 2-D weights `[O, 3, 3, I]`
(one per temporal tap `kt`). `out[t] = W₀ ⋆ x[t−2] + W₁ ⋆ x[t−1] + W₂ ⋆ x[t]`, with zeros before frame 0. Java builds
it as three `conv2d` calls whose residual chain accumulates the taps: shift 2 with `W₀` + bias + residual, shift 1
with `W₁` + previous output as residual, no shift with `W₂` + previous as residual. Toy scalar from docs/23:
`W = [0.5, 0.3, 0.2]`, `x = [1, 2, 3, 4]` gives `out = [0.2, 0.7, 1.7, 2.7]` (the first frame sees only `x₀`).
Rust builds the same three shifted masks with `Ops::frame_shift` and `Ops::conv2d` residual adds, loop for loop.

**Decoder path.** `post_quant_conv` (1 × 1 × 1 as a linear layer) → causal `conv_in` → ResNet → spatial attention
(one head over the `H·W` positions of each frame, RMS norm, residual projection) → ResNet → for each of the
`len(dim_mult)` up blocks: `num_res_blocks + 1` ResNets, then (except the last) a resampler. ResNets use RMS norm
with **`1e-24`** (`F.normalize` clamps the norm at `1e-12`), SiLU, two causal convolutions, and an optional
`conv_shortcut` linear (`[O, I, 1, 1, 1]` treated as `[O, I]`). A resampler does:

```
temporal (only if temporal and F > 1):
   first = frame 0 (passes through unchanged); tail = frames 1..F−1
   for each of the two halves a and b (time_conv [2C, C, 3, 1, 1] split in output channels):
      a/b = causal (3,1,1) linear over the tail (zero history before the second frame)
   stack a-frames then b-frames → swapAxes (group by frame, pixel, half) → interleave a,b per frame
   y = stack(first, interleaved)          F → 1 + 2(F − 1)
spatial: nearest 2× upsampling then a 3×3 padding-1 conv (channels halve; conv [Cout, 3, 3, Cin])
```

The temporal resampler is reversed from `temperal_downsample`: with `[false, true, true]` the first two up blocks
upsample time. Worked shapes, `ref-wan-vae`: latent `F × h × w = 3 × 4 × 6` → temporal `3 → 5 → 9` and spatial
`4×6 → 8×12 → 16×24 → 32×48` → output `[9, 32, 48, 3]` (`1 + 4·(3−1) = 9` frames). `ref-wan-vae2` is one latent
frame `1 × 3 × 5` → `[1, 24, 40, 3]` (temporal upsampling is skipped when `F = 1`; spatial still 8×). Finally RMS
norm + SiLU + causal `conv_out` (→ 3 channels), and each value is clamped to `[−1, 1]` with Java `Math.min`/`Math.max`
(NaN propagates).

Tiny checkpoint shapes (from `make-tiny-wan.py`): `z_dim = 4`, `dim_mult = [1, 2, 2, 2]`, `num_res_blocks = 1`.
The weight tensors define the widths (the code reads no channel counts from the config other than `z_dim`): for
example `post_quant_conv [4, 4, 1, 1, 1]`, `conv_in [16, 4, 3, 3, 3]`, the resamplers `[8, 16, 3, 3]` with
`time_conv [32, 16, 3, 1, 1]` on the two temporal blocks, and `conv_out [3, 8, 3, 3, 3]`. The tiny VAE's config gives
`latents_mean = [0.1, −0.2, 0.3, −0.1]` and `latents_std = [1.1, 0.9, 1.2, 0.8]`.

**No encoder.** Java's `WanVae` contains only a decoder (docs/23 §23.12.3); the Rust port has only `decode`, and no
fake `encode` was added.

## 30.5 Flow matching and UniPC

📐 **Path and sigmas.** `x_σ = (1 − σ) x₀ + σ ε`, `v = ε − x₀`; given `x`, `v` at `σ`, `x̂₀ = x − σ v`; Euler
`x ← x + (σ_next − σ) v`. Worked example (docs/23): `x₀ = 0.5`, `ε = 0.7` → `v = 0.2`; at `σ = 1`, `x = 0.7`, with
`σ_next = 0.9232`: `x = 0.7 + (0.9232 − 1)·0.2 = 0.6846`, on the exact path.

`set_timesteps(n)` (with `trainSteps = num_train_timesteps`, default 1000; `shift = flow_shift`, default 3.0):

```
s0 = 1 + (1/trainSteps − 1) · i / n              (np.linspace(1, 1/N, n+1)[:-1])
s  = shift · s0 / (1 + (shift − 1) · s0)
if i == 0 and |s − 1| < 1e-6: s −= 1e-6
sigma[i] = (float) s;  timestep[i] = (int)(s · trainSteps);  sigma[n] = 0
```

For `n = 5` and shift 3, `s = 1, 0.8002, 0.6004, 0.4006, 0.2008` becomes `σ = 0.99999899, 0.92316568, 0.81842965,
0.66722184, 0.42979452, 0` (stored as float32 widened to double) and timesteps **999, 923, 818, 667, 429** — exactly
`WanTest.scheduler` and diffusers. `solver_order` must be 1 or 2.

**UniPC (`bh2`, data prediction).** With `α = 1 − σ`, `λ = ln α − ln σ`, `h = λ_{i+1} − λ_i`, `e^{−h} − 1` in double
precision:

```
m_i = x_i − σ_i v_i                                      (clean estimate)
outputs[0], outputs[1] keep m_{i−1}, m_i (shifted after each step)
predictor p = 1:  x_{i+1} = (σ_{i+1}/σ_i) x_i − α_{i+1}(e^{−h} − 1) m_i
predictor p = 2:  … − ½ α_{i+1}(e^{−h} − 1) D₁,  D₁ = (m_{i−1} − m_i) / r,  r = (λ_{i−1} − λ_i)/h
corrector (i > 0): recompute the previous predictor's sample with m_i:
   h' = λ_i − λ_{i−1};  x_i^c = (σ_i/σ_{i−1}) x_{i−1} − α_i(e^{−h'} − 1) m_{i−1}
                              − α_i(e^{−h'} − 1) (ρ₀ D₁' + ρ₁ (m_i − m_{i−1}))
order: min(solver_order, n − i) and lower_order_nums + 1 (lower_order_final), so 1 at the first and last step;
orders 2 in between; ρ₁ = ½ and ρ₀ = 0 for p = 1; for p = 2 ρ₀, ρ₁ solve the 2×2 system with
h_phi_k recursion and B_h = e^{−h'} − 1, written exactly as the Java loops.
```

The corrector uses no extra transformer call: it reuses the `m` that the next predictor needs. Rust writes every
double expression in the same associativity as Java, `(float)` casts become `as f32`, `Math.expm1` / `Math.log`
become `exp_m1` / `ln`, and the step state (`outputs`, `last_sample`, `lower_order_nums`, `this_order`) is reset in
`set_timesteps`. A subtle point fixed in the port: when the corrector has order 1 (`outputs[0]` is not filled yet),
Java simply uses `mi = outputs[0]` without touching it; Rust keeps it an `Option` and only unwraps it in the order-2
branch.

## 30.6 The pipeline and the settings boundary

📐 **Request validation** (same order and messages as Java `WanPipeline.generate`): `sizeMultiple = 16`, so width and
height must be positive multiples of 16 (`width and height must be multiples of 16, got WxH`); `frames >= 1` and
`(frames − 1) % 4 == 0` (`frames must be 4k + 1 (1, 5, 9, ... 81), got F`); `steps` in `1..=200` (`steps must be
1..200`). Classifier-free guidance is on when `guidance > 1 + 1e-9` (then the transformer runs twice per step, for the
prompt and the negative prompt; `v = v_neg + g (v_pos − v_neg)` with `g = (float) guidance`).

**Steps of `generate`:**

1. `clean(text)` = Java `text.replaceAll("\\s+", " ").strip()` (ASCII runs collapse to one space, Java
   `Character.isWhitespace` strip via `javastr`), tokenize with `UnigramTokenizer`, truncate to `MAX_TEXT = 512` and
   replace the 512th id by `eos` (`1`). Encode prompt and (if CFG) negative prompt with `Umt5Encoder::with_cache` in
   the `text_encoder/` folder, using `q8` / `text_cache` (`video.text-encoder-cache`, the D2 on-disk int8 copy). The
   encoder is dropped before the transformer runs. `d = pe.len() / pid.len()` is the model width; each embedding is
   zero-padded to `[512, d]` and projected by `WanTransformer::encode_text` to `[1, 512, dim]`. `text_ns` records the
   elapsed time.
2. Draw the initial noise from `Rng(seed)` as one `[C, F', h, w]` stream (`F' = (frames − 1)/4 + 1`, `h = height/8`,
   `w = width/8`, `C = dit.in_channels`), then store it channels-last `[F', h, w, C]` with
   `x[p·C + ch] = nchw[ch·F'·h·w + p]` — the PyTorch noise order, so the same seed gives the same clip as the
   reference. `FlowScheduler` is built from `scheduler_config.json` and `Kind::parse(scheduler)` (`""`/`unipc`/
   `default` → UniPC, `euler`/`flow_euler` → Euler; `Kind::parse` lower-cases and maps `-` to `_`).
3. `listener.progress(0, steps)`; for each step `i`: check `listener.cancelled()` (returns `Err(Error::other(
   Cancelled))` whose message is `cancelled`), `v = DiT(x; t_i, cond)`, optionally `vu = DiT(x; t_i, uncond)` and
   `v = vu + g (v − vu)`, `x = sched.step(v, i, x)`, call `step_hook` with `(i, x)`, then `listener.progress(i + 1,
   steps)`. `dit_ns` accumulates the transformer time (both calls); `last_latents = x`.
4. Decode: `z[p·C + ch] = x[p·C + ch] · latents_std[ch] + latents_mean[ch]` (the Java comment writes `x / (1/std) +
   mean`, the same thing), then `WanVae::decode(z, F', h, w)`. `last_pixels` keeps the `[F', 8h, 8w, 3]` unit floats
   `[−1, 1]`; each of the `1 + 4·(F'−1)` frames is converted to RGB bytes with Java `Imaging.fromUnit`:
   `rgb = clamp(Math.round((px/2 + 0.5) · 255), 0, 255)` (using `javamath::round_f32` and a local `from_unit`). The
   frames are returned as `Vec<crate::vision::Rgb>` (`width`, `height`, `data` in row-major RGB), the Rust stand-in
   for D4's `Imaging.Image`. `vae_ns` and `total_ns` are recorded, and `devices.main().trim(1 GiB)` runs even when a
   step fails.

**Settings / command-line boundary.** The Java `WanPipeline.Request` record becomes `Request { prompt,
negative_prompt, width, height, frames, steps, guidance, seed, scheduler }`; `Listener` is a trait with `progress`
and default `cancelled() -> false`; `step_hook` is `Option<StepHook>`. `VideoCli`'s Wan-specific helpers are available
too: `is_wan_folder(source)` (reads `model_index.json` and checks `_class_name == "WanPipeline"`, false on any
read/parse error), `wan_frames(&Settings)` (13 when `video.frames` is still the default, otherwise `frames` rounded
down to `4k + 1` with at least 1), and `request_from_settings(&Settings, seed)` which applies Java `runWan`'s
defaults: prompt `"a red balloon floating over a green hill, white clouds moving, photo"` when no `prompt` is set,
steps 30 when `<= 0`, guidance 5.0 when `< 0`, width 480, height 272 when width is 480 else `height = width`,
scheduler `"unipc"` when empty, negative from `image.negative`/`video.negative` (the caller passes the seed because
Java's random seed source is not ported here). The CLI command and `VideoEncoder` are WP D6; this module stops at
the `Request` and the decoded frames.

`Devices::open(backend, precision, xl)` keeps Java's CPU behavior (`auto` and `cpu` → CPU float32; `precision` and
`xl` have no effect on the CPU). There is no Metal device in this build: `backend = "metal"` returns
`Error::Unsupported("the Metal backend for diffusion (MetalOps) is WP D7, which is not ported yet")`; it never
pretends to run on the GPU.

## 30.7 Differences from Java and why

| | Java | Rust | Why |
|---|---|---|---|
| tensor lifetime | `Ops.free(Tn)` after each stage, `Loader.adopt` for built weights | `Tensor` owns `Arc<Vec<f32>>`; clones share storage, drops release; local variables drop at scope end | ownership replaces manual free; the arithmetic and temporary shapes are identical |
| devices / Metal | `Devices.open` selects `MetalOps` when available, throws if `metal` unavailable | `Devices::cpu`, `Devices::open` CPU fallback for `auto`; explicit `metal` is `Error::Unsupported(... WP D7)` | Metal is D7; clear unsupported error instead of a fake GPU path |
| output frames | `List<Imaging.Image>` (`width, height, byte[] rgb`) | `Vec<crate::vision::Rgb>` (`width, height, Vec<u8> data`) with the same `Imaging.fromUnit` rounding | `Imaging` / `ImageApi` / `ImageStore` are D4 and not merged; the already-ported V1 RGB record has the same bytes; D4 can add a conversion |
| request / listener | nested record and interface with `volatile` fields, `synchronized generate` | plain `Request` / `Listener` trait, `&mut self` generate, `Option<StepHook>` | Rust has no nested records/overloads; `&mut self` replaces the monitor lock and `Box<dyn FnMut>` replaces `BiConsumer` |
| cancellation | `VideoPipeline.CancellationException("cancelled")` (runtime exception) | `Cancelled` error inside `Error::Other`; `is_cancelled(&err)` | workspace `Error` type; the message stays `cancelled` |
| scheduler kind | `FlowScheduler.Kind` | `flow_scheduler::Kind`, re-exported as `FlowSchedulerKind` | avoids a name clash with D3's `scheduler::Kind` |
| trace switch | `-Djllm.wan.trace=true` | environment variable `JLLM_WAN_TRACE=true` (or `1`, `TRUE`) | no JVM properties in the Rust binary; the printed stages are the same (magnitudes and non-finite counts) |
| constructor names | `WanPipeline(dir, devices, q8)` and `(…, textCache)` | `WanPipeline::new` and `WanPipeline::with_cache` | no overloading in Rust |
| UMT5 cache call | `new Umt5Encoder(dir, q8, cache)` | `Umt5Encoder::with_cache(dir, q8, cache)` | D2's existing constructor naming |
| `WanVae` arrays | `latentsMean`, `latentsStd` public | `latents_mean`, `latents_std` public `Vec<f32>` | Rust naming; same values and defaults |
| config / tensor rounding | Java `float` casts and loops | identical loops; `f32::exp_m1`, `ln`, `cos`, `sin`, `powf` are libm, matching Java's `Math.*` to the last bit in these tests | values agree within the limits in 30.8 |
| settings helpers | methods inside `VideoCli` | `is_wan_folder`, `wan_frames`, `request_from_settings` in `wan_pipeline.rs` | D6 owns the video CLI; D5 exposes the Wan boundary it needs, with an explicit seed |

## 30.8 How it is checked

Fixtures are committed under `rust/fixtures/media/diffusion/` (all files under 1 MB). D1–D3 already had the tiny Wan
text encoder/tokenizer and `ref-wan-t5`; D5 adds the copied tiny transformer/VAE and the diffusers references:

| Fixture | What it is |
|---|---|
| `repo/tiny-wan/{model_index.json,scheduler/,transformer/,vae/}` | the tiny random Wan 2.1 pipeline from `scripts/diffusion/make-tiny-wan.py` (2 blocks, 2 heads × 24 channels, patch 1×2×2, `freq_dim=16`, `text_dim=32`, 4 latent channels; transformer weights 167 KB, VAE 422 KB, both float16-rounded in the checkpoint, read as float32) |
| `ref/ref-wan-dit`, `ref/ref-wan-dit2` | diffusers transformer input `x.f32` / `text.f32` and output `out.f32` plus `ref.json` (shapes/timestep) |
| `ref/ref-wan-vae`, `ref/ref-wan-vae2` | diffusers causal VAE inputs `z.f32` and decoded `video.f32` |
| `ref/ref-wan-pipe`, `ref/ref-wan-pipe2` | full pipeline references (`prompt_embeds.f32`, `negative_embeds.f32`, `step_i.f32`, `latents.f32`, `video.f32`, `ref.json` with prompt, negative, steps, guidance, seed) |
| `ref/ref-wan-t5`, `ref/ref-wan-realtok` | tokenizer cases and UMT5 embeddings (D2 fixture + real-vocabulary cases for the skipped check) |

`cargo test -p jllm-media --test wan`: **8 tests** (all pass; the real-vocabulary one prints its skip when the model
is not on disk) in `crates/jllm-media/tests/wan.rs`, ported from `WanTest` and `WanCompare` CPU checks with the same
inputs, limits and PSNR assertion:

| Test | Oracle and numbers |
|---|---|
| `flow_scheduler_sigmas_and_timesteps_match_diffusers` | `WanTest.scheduler`: 5-step flow sigmas/timesteps `999, 923, 818, 667, 429` and sigmas equal diffusers within `1e-7`; `Kind.parse` aliases and error text; `solver_order 3` refused; Euler step `x + dt·v` |
| `wan_t5_tokenizer_and_encoder_equal_reference` | `WanCompare.t5`: all 14 `ref-wan-t5` token cases exact; UMT5 float embeddings relative max **`3.372e-7`** (limit `1e-5`), int8 q8 **`1.192e-2`** (WanTest limit `5e-2`) |
| `wan_transformer_equals_diffusers` | `WanCompare.dit`: `ref-wan-dit` relative max **`3.477e-7`**, `ref-wan-dit2` **`3.052e-7`** (limit `1e-5`); bad patch shape refused with Java message |
| `wan_vae_decoder_equals_diffusers` | `WanCompare.vae`: `ref-wan-vae` relative max **`4.008e-6`** (PSNR **132.7 dB**), `ref-wan-vae2` **`2.346e-6`** (**135.0 dB**), limit `1e-4`; `latents_mean` / `latents_std` config values |
| `wan_pipeline_equals_diffusers` | `WanCompare.pipe` for `ref-wan-pipe` / `ref-wan-pipe2`: padded text embeddings **`3.285e-7` / `3.159e-7`** (pipe) and **`2.740e-7` / `3.159e-7`** (pipe2); latents **`2.279e-6` / `4.056e-7`**, video **`3.576e-6` / `2.325e-6`** (limit `1e-4`), PSNR **130.7 dB / 134.4 dB** (need `> 100`, as in `WanTest`), final-step hook matches `step_i.f32` (all steps `≤ 2.279e-6` relative); progress steps `0..=steps`; frames have the requested size; `Devices` / `is_wan_folder` / `wan_frames` / `request_from_settings` boundary checks |
| `wan_pipeline_validation_cancellation_and_euler` | validation error messages for width/height, frames and steps; listener cancellation returns `Cancelled`; one Euler step on a 1-frame latent runs the whole CPU path and produces one finite 32×32 frame |
| `gelu_tanh_preactivations_in_the_hundreds_are_finite` | the CPU part of `WanTest.geluTanhHuge`: GELU-tanh with pre-activations in the hundreds has no NaN/inf and agrees with the scalar formula (`≤ 1e-4` relative) |
| `wan_real_vocabulary_tokenizer_when_present` | `WanTest`'s real 256 000-piece tokenizer check (`JLLM_WAN_DIR` or `models/Wan-AI_Wan2.1-T2V-1.3B-Diffusers`); prints a skip when `tokenizer.json` is not on disk |

`WanTest.textCache` is already re-expressed by `umt5_cache_roundtrip` in `tests/diffusion.rs` (D2): nothing is written
with the cache off, the first encoder writes `jllm-q8.bin` + `.json` and gives the same bits, the next reads the
cache, a changed mtime / truncated `.bin` / version-0 index are rejected, and a float encoder never reads it.

`cargo test -p jllm-media --test diffusion` still passes all **17** D1–D3 tests (including the UMT5 cache and the
existing Wan text-encoder checks). The existing unrelated A3 failures in the whole-crate run are described in
[chapter 25 §25.8](25-diffusion.md#258-how-it-is-checked).

## 30.9 Not done and uncertain

* **Metal / float16 (D7).** `Devices::open("metal", …)` returns `Error::Unsupported(... WP D7)`. The `f16` Metal
  checks of `WanTest` (`dit`/`vae`/`pipe` at `f16`) and the tanh-GELU-on-Metal half of `geluTanhHuge` are not run
  here; only the CPU float32 reference is ported.
* **Image and video packages (D4 / D6).** `Imaging` / `ImageApi` / `ImageStore` and `VideoEncoder` (GIF / WebP / MP4,
  `VideoCli`) are not in this package. `WanPipeline::generate` returns V1 `Rgb` frames and exposes `last_pixels`;
  writing a video file is D6, and the API server / console / chat tool wiring is SV4/W5. `request_from_settings`
  covers the Wan settings defaults but takes the seed explicitly.
* **Wan VAE encoder.** Java's `WanVae` has only the decoder; no video-to-video / image-to-video encoder is ported or
  invented.
* **Real weights.** The real `Wan2.1-T2V-1.3B` transformer/VAE and the 22.7 GB float32 UMT5-XXL text encoder are not
  on disk here; the real-vocabulary tokenizer test skips, and no real clip was generated. The tiny pipeline checks
  cover every stage with synthetic weights (and the Java docs' real-weight numbers are quoted from docs/23).
* **Performance.** The CPU path uses D1's scalar attention / norms and ordinary row-major weights (`gemm` for dense
  products); it is the correctness reference, not tuned like the Java packed-panel CPU path. No `WanBench` numbers
  were measured.
* **Precision edges.** `f32::cos` / `sin` / `exp` / `tanh` / `powf` are Rust libm; the observed differences here
  are `≤ 4.1e-6` relative (VAE) and `≤ 1.2e-6` (transformer/pipeline latents), far below the `1e-4` / `1e-5`
  checks.
