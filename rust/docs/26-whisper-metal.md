# 26 Whisper on Metal: the encoder, the decoder and their kernel library

This chapter covers work package A6 of `crates/jllm-media`: `WhisperMetal` and `WhisperMetalLoader` (the Java
`audio/WhisperMetal.java` and `audio/WhisperMetalLoader.java`), their `audio.metal` kernels (`wh_*`), and the
`WhisperCpu.sessionOf` path used for word timestamps. The architecture of Whisper, its shapes and the CPU code are
[chapter 15](15-whisper.md); the Java chapter is [docs/21 §21.3 and §21.6](../../docs/21-audio.md#216-whisper-on-the-gpu);
the device seam and kernel writers are [chapter 7](07-metal-device.md). Rules for the files: [AGENTS.md](../AGENTS.md).

Contents: [26.1 In plain words](#261-in-plain-words) · [26.2 The pieces](#262-the-pieces) · [26.3 How it works](#263-how-it-works) ·
[26.4 Decisions and differences from Java](#264-decisions-and-differences-from-java) · [26.5 How it is checked](#265-how-it-is-checked) ·
[26.6 Not done and uncertain](#266-not-done-and-uncertain)

---

## 26.1 In plain words

🧸 The CPU Whisper of chapter 15 reads the log-mel picture and writes notes on the CPU cores. Those cores are fine for a
1-second test and too slow for a real recording. Whisper on Metal asks a graphics chip (or, without one, the practice
kitchen of [chapter 7](07-metal-device.md)) to do the same arithmetic in one large batch: upload the weights once,
upload the sound picture, and hand the GPU a recipe of a few dozen dispatches. The encoder makes the notes for the
whole 30-second window and also the keys and values that the decoder will look up; a decoder session owns its caches
and then writes one token at a time, or up to 64 at once, with one command buffer per chunk.

Everything the CPU chapter says about *what* the numbers are is still true. This chapter is about *where* the numbers
live (GPU buffers), *in what order* the dispatches run, and how the exact same test outputs are reproduced through the
emulator without an Apple GPU.

## 26.2 The pieces

📐 `jllm_media::audio`:

| Java | Rust | What it is |
|---|---|---|
| `WhisperMetal` | `whisper_metal::WhisperMetal` | the GPU encoder, the `GpuSession` decoder, the CPU fallback session for `d_model < 768` |
| `WhisperMetal.Gm`, `GLayer`, `DLayer` | private `Gm`, `GLayer`, `DLayer` | a weight matrix on the GPU (buffer, half/float, shape, bias) and the layer weight records |
| `GpuCtx` (in `audio/`) | the same jobs on `MetalKernels` + `Buffer` | compile `audio.metal` through `Metal`, upload/read shared buffers, dispatch the `wh_*` writers |
| `WhisperMetalLoader` | `whisper_metal_loader::{try_create, try_create_with, exact, gpu_decoder, decoder_on_gpu}` | creates the Metal net when a GPU or the emulator is available, else `Ok(None)` |
| `audio.metal` (`wh_*` kernels) | the Java resource is still the shader (`shader::AUDIO`); the dispatch writers are in `jllm-metal/src/kernels/writers.rs` and `params.rs` | kernels, parameter structs, grids |
| `WhisperCpu.sessionOf` | `WhisperCpu::session_of` | a CPU decoder session on an encoder output computed elsewhere (the GPU's), with the GPU's cross-attention keys and values |

New in `jllm-metal` (the X2 extension): `WhGemmParams`, `WhLnParams`, `WhConvParams`, `WhSplitParams`,
`WhSoftmaxParams`, `WhCopyParams`, `WhEmbedParams` in `params.rs`; `WH_BR = 64`, `WH_BT = 32`, `WH_THREADS = 128`,
`WH_ROW_THREADS = 256`, `WH_BIAS = 1`, `WH_GELU = 2`, `WH_ACC = 4` in `constants.rs`; the methods `wh_gemm`,
`wh_layernorm`, `wh_im2col_mel`, `wh_im2col_s2`, `wh_split_heads`, `wh_softmax`, `wh_add` and `wh_embed` on
`MetalKernels` in `kernels/writers.rs`. `DispatchParam` lets the same `MetalKernels::dispatch` path send the
`kernels.metal` structs and the `audio.metal` structs (the latter are checked against `shader::AUDIO` in
`tests/params.rs`).

## 26.3 How it works

### 26.3.1 The memory picture (buffers made once per net)

Let `d = d_model`, `T = source_pos` (1 500 for released models, 50 in the fixtures), `F = 2 T` mel frames, `h = enc_heads`,
`hd = enc_head_dim`, `Ld = dec_layers`, `C = 64` (`DEC_CHUNK`). All buffers are uninitialised scratch (`Metal.newBuffer(
max(16, bytes), zero=false)`), because every byte read was written by an earlier dispatch in the same pass.

Encoder buffers, one window:

```
mel     [n_mels][F]        uploaded by the host (80 x 3000 floats for small)
col1    [F][n_mels * 3]    wh_im2col_mel  patches of conv1
h1      [F][d]             linear(conv1, GELU)
col2    [T][d * 3]         wh_im2col_s2  patches of conv2 (stride 2)
x       [T][d]             encPos uploaded first, then conv2+positions (GELU | ACC)
xn      [T][d]             layer norm scratch
qb,kb,vb[T][d]             projections            qh, kh, vt[T][d]  split heads (q scaled, kh rows, vt columns)
scores  [h][T][T]          S = Q K^T              ctx[T][d]          P V / output projection target
hid     [T][max(enc_ffn,1)] feed-forward hidden   encOut[T][d]       final norm
crossK/V   up(w.dec[i].cross.k/v)             crossKh/Vt [Ld][T][d]  keys / transposed values (CPU decoder only)
```

GPU decoder buffers (made only when `gpu_decoder`):

```
embed [vocab][d] (Gm, bias none)    decPos [target_pos][d]   ln g/b [d]
dx, dxn, dq, dk, dv, dqh, dctx     [C][d]
dhid   [C][dec_ffn]                dscores [dec_heads][C][max(T, target_pos)]
tokBuf [C] int32                   lastLn [d]                logitsBuf [vocab]
```

Per session (both decoder kinds own self-attention caches `[Ld]` of `[target_pos][d]`; a GPU session also owns its
cross-attention keys and values, so the next encode cannot overwrite a live session's data):

```
selfK[li] [target_pos][d] keys, layout [head][pos][hd]       selfVt[li] [target_pos][d] transposed [head][hd][pos]
crossK[li] / crossVt[li] [T][d] keys / transposed values     (GPU decoder session only; CPU path allocates them once per encode)
```

`Gm` is Java's `record Gm(Buffer w, boolean half, int rows, int cols, Buffer bias)`. A weight matrix is uploaded from
`WhisperWeights`'s `Mat`: its `w` floats are converted to a half buffer or an f32 buffer, its optional bias is a float
buffer. The element type of the *weight* buffer and the element type of the *threadgroup weight tile* choose one of
the four shader instantiations:

```
wh_gemm_hh  WT=half,  TT=half     wh_gemm_hf  WT=half,  TT=float
wh_gemm_fh  WT=float, TT=half     wh_gemm_ff  WT=float, TT=float
```

(Shapes of the kernel are in [docs/21 §21.6](../../docs/21-audio.md#216-whisper-on-the-gpu); the only rule to keep in
mind here is that `half` of the weight buffer means "round to 11 bits when staged into the half tile", while an f32
buffer with half tiles rounds to half at staging too. `WhisperMetal` never uses `wh_gemm_fh` with the current loader:
`half` and the exact flag pick `hh` or `ff` as below.)

### 26.3.2 One encoder window

`WhisperMetal::encode(mel)` holds the single state mutex for the whole call, exactly as Java holds its `ReentrantLock`
around `encodeLocked`. Then:

1. Check `mel` is `n_mels x F` (Rust also checks every row; the Java Metal message is `mel must be <nm> x <F>`).
   Upload each row into `mel_buf` with `write_f32(i*F, row)`. Upload the first `T*d` values of `w.enc_pos` into `x`.
2. If `gpu_decoder`, allocate a fresh `crossK/V[Ld]` pair for the session; otherwise use the net's persistent
   `crossKh/Vt`.
3. `begin()` one command buffer, then issue:

| dispatch | count | what it computes |
|---|---|---|
| `wh_im2col_mel` | 1 | `col1[t][ch*3+k] = mel[ch][t+k-1]`, zero outside |
| `linear(conv1, col1 -> h1, F, GELU)` | 1 | conv1 + bias + exact GELU |
| `wh_im2col_s2` | 1 | `col2[t][ch*3+k] = h1[2t+k-1][ch]` |
| `linear(conv2, col2 -> x, T, GELU \| ACC)` | 1 | **accumulates** the conv2 result onto the uploaded `encPos` |
| per encoder layer: `wh_layernorm` | 2 | `x -> xn` before attention and before FFN |
| `linear(q/k/v)` | 3 | projections into `qb,kb,vb` |
| `wh_split_heads` | 1 | `qb,kb,vb` -> `qh[h][T][hd]` (scaled), `kh[h][T][hd]`, `vt[h][hd][T]` |
| `attention` | 3 | `wh_gemm_ff` for `S = Q K^T` (batched over heads, strides `cap*hd, n*hd, n*len`), `wh_softmax`, `wh_gemm_ff` for `O = P V` (strides `hd*cap, n*len, d`) |
| `linear(out, ctx -> x, T, ACC)` | 1 | residual |
| `linear(fc1)`, `linear(fc2, ACC)` | 2 | FFN (fc1 has GELU) |
| final `wh_layernorm` | 1 | `x -> encOut` |
| per decoder layer: `linear(crossK[i])`, `linear(crossV[i])`, `wh_split_heads` | 3 `Ld` | cross-attention keys/values of every decoder layer, from `encOut` |

   `COMMIT_LAYERS = 3` is reproduced exactly: before encoder layers `0, 3, 6, …`? Java's counter starts at 0 and
   commits when `layerNo++ % 3 == 2`, which commits before layers `2, 5, 8, …` (after the first two layers, then every
   three). Rust uses the same `layer_no % 3 == 2`.
4. On any dispatch error inside the `begin`…`commit` stretch Rust calls `abort()` and releases a GPU decoder
   session's fresh cross buffers; after `commit_and_wait()` it reads `encOut` back into a `Vec<f32>`.
5. If `gpu_decoder`: allocate and return a `GpuSession` owning `encOut`, the fresh cross buffers, and new self caches
   `selfK/Vt[Ld]` (`4 * target_pos * d` bytes each). Otherwise read the persistent `crossKh/Vt` into flat
   `Vec<Vec<f32>>` per layer and return `WhisperCpu::session_of(&enc, Some(&ck), Some(&cv))`. That CPU session is the
   Java `cpu.sessionOf(encArr, ckArr, cvArr)` path: it takes the cross keys/values as given instead of recomputing
   them, so the CPU decoder is bit-for-bit the same code it would run after a CPU encoder except for the GPU's encoder
   output.

Transient command-buffer failures (`CommandBuffer` whose display text contains `command buffer failed`) retry the
whole pass up to three attempts (0, 1, 2), sleeping 250 ms and 500 ms and printing
`whisper: the GPU refused a command buffer, trying again`, as Java does on macOS's "Impacting Interactivity" kills.

### 26.3.3 One decoder chunk

`GpuSession::decode(tokens, pos, logits)` checks the position window (`pos .. pos + n <= target_pos`; Rust also checks
the logits length, vocabulary bounds of tokens, and returns early for an empty token slice), locks the state mutex and
walks `tokens` in chunks of at most `DEC_CHUNK = 64`. Each chunk is one `begin`…`commitAndWait` command buffer (also
retried transiently per chunk):

1. Write the chunk's token ids as int32 into `tokBuf`; `wh_embed_{h,f}` computes
   `dx[t][i] = E[tok[t]][i] + decPos[pos + t][i]` for the `n` tokens (the embedding is a `Gm` so the kernel is
   `wh_embed_h` for half and `wh_embed_f` for float; Java ignores `scale_embedding` here and so does Rust).
2. For each decoder layer `li`:
   - `wh_layernorm(dx -> dxn)`; `linear(sq,sk,sv)` into `dq,dk,dv`; `wh_split_heads` writes the new keys/values at
     positions `pos .. pos+n` of `selfK[li]` / `selfVt[li]` and `dqh` (scaled).
   - `attention(dqh, selfK, selfVt, …, n, len = pos+n, causal, pos0 = pos)` over the self cache.
   - `linear(so, dctx -> dx, ACC)`.
   - `wh_layernorm(dx -> dxn)`; `linear(cq, dxn -> dq)`; another `wh_split_heads` with `doKV = false` writes only the
     scaled query into `dqh` (the other outputs are ignored, exactly the Java call).
   - `attention(dqh, crossK[li], crossVt[li], …, n, len = T, causal = false, pos0 = 0)`.
   - `linear(co, dctx -> dx, ACC)`; `wh_layernorm`; `linear(fc1, GELU)`; `linear(fc2, ACC)`.
3. If this is the last chunk and logits were requested: `wh_layernorm` **at byte offset `4*(n-1)*d`** of `dx` into
   `lastLn` (the last token's row), then `linear(embed, lastLn -> logitsBuf, ntok = 1, flags = 0)` — the tied output
   projection over all `vocab` rows.
4. `commitAndWait`; if logits were requested, copy `vocab` floats from `logitsBuf` into the caller's buffer.

`wh_gemm` is the only linear kernel: `out[t][r] (+)= act(bias[r] + Σ_k x[t][k] * w[r][k])`. The grid is
`(ceil(rows/64), ceil(ntok/32), batch)`, threads `(128,1,1)`, and `flags` carries `WH_BIAS | WH_GELU | WH_ACC`. The
attention calls are the same kernel with `batch = heads` and the strides from Java's `attention(...)` argument
list: for `S = Q K^T`, rows=`len`, cols=`hd`, ntok=`n`, `ldw=hd`, `ldx=hd`, `ldo=len`, `wStrideZ=cap*hd`,
`xStrideZ=n*hd`, `oStrideZ=n*len`; for `O = P V`, rows=`hd`, cols=`len`, ntok=`n`, `ldw=cap`, `ldx=len`, `ldo=d`,
`wStrideZ=hd*cap`, `xStrideZ=n*len`, `oStrideZ=hd`. The second set is why the Rust writer takes `ldw, ldx, ldo`
separately instead of assuming `cols, cols, rows`.

`wh_softmax` runs one threadgroup (256 threads) per `(query t < n, head h < heads)` row; the row is the first `len`
floats of `S[h][t]`, causal visibility is `min(len, pos0 + t + 1)` when causal, else all `len`; exponentials use
`precise::exp(x - max)`, divide by the sum, and the masked tail is set to 0. Its grid is `(n, heads, 1)`.

### 26.3.4 Worked example (the tiny checkpoints)

The `fixtures/media/whisper-tiny` checkpoint has `d = 64`, `T = 50`, `F = 100`, 80 mel bins, 4 encoder and decoder
heads (`hd = 16`), 2 + 2 layers, encoder FFN 128, vocabulary 100, target positions 32, and six prefix tokens
`[50, 12, 7, 33, 88, 4]`. Its shapes in this code:

```
mel [80][100] -> col1 [100][240] -> h1 [100][64] -> col2 [50][192] -> x [50][64]
one encoder layer: q/k/v [50][64] -> qh/kh/vt [4][50][16]; scores [4][50][50] = 4*50*50*4 = 40 000 bytes
                   hid [50][128]; x [50][64] floats = 12 800 bytes
decoder chunk n=6: dx/dxn/dq/dk/dv/dqh/dctx each [6][64]; dscores [4][6][50]; lastLn [64]; logitsBuf [100]
```

The first `wh_im2col_mel` element at frame `t=0, ch=0, k=0` is `mel[0][t-1] = 0`; at `t=1, k=0` it is `mel[0][0]`, at
`t=1, k=1` it is `mel[0][1]`, and the `col1` row `t=1` is the flattened 3-tap patch of every mel channel in `(ch, k)`
order. `linear(conv2, ...)` uses `WH_GELU | WH_ACC` so its output `x` starts from the uploaded sinusoidal
`encoder.embed_positions.weight` row and adds `gelu(bias + dot)` to it; no separate add dispatch is issued.

A `wh_gemm` tile with `rows=70, cols=100, ntok=37` uses grid `(ceil(70/64)=2, ceil(37/32)=2, 1)`; each threadgroup
stages a 64-row × 32-column weight tile and a 32-token × 32-column activation tile into threadgroup memory. For a
half weight matrix (`wh_gemm_hh`) the weight tile is 64·32·2 = 4 096 bytes and the float activation tile is
32·32·4 = 4 096 bytes; for a float weight tile (`wh_gemm_ff`) the weight tile is 8 192 bytes. The staging loop runs
`ceil(cols/32) = 4` k-steps and the epilogue writes only the in-bounds `t0+t < 37`, `row0+r < 70` cells, so ragged
shapes are exact.

### 26.3.5 Weight loading and the `exact` flag

`WhisperWeights::load` converts every checkpoint tensor to floats and records whether each matrix's source tensor was
`F32` (`Mat::source_f32`). `WhisperMetal.up(m)` reproduces Java's `up(Mat)` decision without keeping raw tensor
bytes:

| checkpoint matrix | `exact` | Java buffer / kernel | Rust buffer / kernel |
|---|---|---|---|
| F32 (`source_f32 = true`) | false | half (`floatToFloat16`) / `wh_gemm_hh` | half / `wh_gemm_hh` |
| F32 (`source_f32 = true`) | true | f32 wrapped / `wh_gemm_ff` | f32 copy / `wh_gemm_ff` |
| F16 or other (`source_f32 = false`) | false | half wrapped (or converted) / `wh_gemm_hh` | half / `wh_gemm_hh` |
| F16 or other (`source_f32 = false`) | true | half wrapped / `wh_gemm_hf` | half / `wh_gemm_hf` |
| raw floats (`Mat::new`, Java `t == null`) | any | half / `wh_gemm_hf` or `_hh` | half; `source_f32 = false` gives the same |
| embedding | as its matrix | `wh_embed_h` (half) / `wh_embed_f` (f32) | same |

The numeric effect of the missing zero-copy wrap is none for an f16 checkpoint: `f16 -> f32 -> f16` is exact for
every f16 value (NaNs canonicalise through Java's `Float.float16ToFloat`/`Float.floatToFloat16` the same way as
`jllm_formats::halves`), and the f32 exact path stores the same f16 values. Only the memory and the zero-copy
mapping differ (see §26.4). Example: `0.1f` is `0x3dcccccd`; as half it is `0x2e66`, `0.099975586`; the default path
writes the two little-endian bytes `66 2e` and runs `wh_gemm_hh`, while `metal-exact` on an F32 checkpoint writes the
four bytes `cd cc cc 3d` and runs `wh_gemm_ff`.

`WhisperMetalLoader` mirrors Java's factory: a `JLLM_METAL_EMULATOR=1`/emulator library or a macOS GPU is required;
if not available it returns `Ok(None)` so the caller falls back to the CPU, and `try_create_with` returns the error if
the shader cannot be compiled or the buffers cannot be allocated. `exact` comes from `JLLM_AUDIO_METAL_EXACT=true`
(Java `-Djllm.audio.metalExact=true`); the decoder mode comes from the `decoder` argument, overridden by
`JLLM_AUDIO_METAL_DECODER` (Java `-Djllm.audio.metalDecoder`): `on`, `auto` (GPU decoder when `d_model >= 768`) or
`off`.

### 26.3.6 Word timestamps: `sessionOf` and cross-attention

`GpuSession::cross_attention(tokens, heads)` locks the state only long enough to copy the session's `crossK/Vt`
(`[Ld][T][d]` each) out of the shared buffers into vectors, releases the lock, builds a temporary CPU session with
`WhisperCpu::session_of(&enc, Some(&ck), Some(&cv))`, and asks it for the probabilities of the requested
`(layer, head)` pairs. This is exactly Java's `GpuSession.crossAttention`: a CPU decoder run from position 0 using
the GPU's encoder output and cross-attention keys/values, so word alignment produces the same weights as a CPU decode
while using the GPU's encoder numbers. `WhisperCpu::session_of` checks lengths (encoder `T*d`; keys and values both
`Ld` layers of `T*d`) and returns argument errors instead of Java's later index exceptions; with both `None` it
computes the cross keys/values from the weights, the one-argument Java `CpuSession(enc)` path.

## 26.4 Decisions and differences from Java

| | Java | Rust | Why / effect |
|---|---|---|---|
| GPU state lock | `ReentrantLock` around `encodeLocked`, each chunk loop and `close` | one `Mutex<GpuState>`, held for the same spans; poisoned locks recover via `into_inner` | one lock serialises dispatch state; Rust's `Mutex` is not reentrant but no call re-enters |
| device errors | `IllegalStateException` / `IllegalArgumentException` | `jllm_metal::MetalError` wrapped in `Error::Other` for hardware, `Error::InvalidArgument` for bad shapes/positions/vocabulary | the trait is in `jllm_media` and cannot mention Metal on CPU builds; transient retry still checks the message text |
| weight storage | f16/f32 tensors mapped zero-copy, half conversion for the rest | A2 weights are resident floats; upload converts/copies, preserving `Mat::source_f32` so the chosen buffer type and kernel instantiation match | same numbers, more host memory and one copy at start-up; no `SafeTensors` lifetime in the net |
| `audio.metal` loading | `GpuCtx` compiles its own `Metal` from the resource | `Metal::create_from_source(&opts, shader::AUDIO)` + `MetalKernels::new`; writers on `MetalKernels` | reuses the X1/X2 device, parameter and dispatch infrastructure; a separate Metal instance for audio is still kept |
| kernel writers | `GpuCtx.run` packs `Object[]` parameters at each call | typed `Wh*Params` structs and `MetalKernels::wh_*` methods | parameter layout checked against the shader text by `tests/params.rs`; no `unsafe` in `jllm_media` |
| dispatch defaults | Java's `WhisperMetal.linear` selects kernel by `Gm.half`/`exact` | same four-way selection; grid and `flags` identical | same kernels, grids and rounding order; `ldw/ldx/ldo` are explicit for batched attention |
| error input checks | Metal checks only positions; CPU checks mel/vocabulary/logits length | Metal checks mel shape, logits length, token range and empty token slice too, with the same messages as the CPU port | prevents out-of-bounds host memory reads on the emulator; `n == 0` after validation is a no-op as Java's loop |
| release of session buffers | `GpuSession.close` releases cross/self buffers; `WhisperMetal.close` releases owned plus Metal context | `Drop` for `GpuSession` releases the four buffer sets; `MetalKernels`/`Metal` drop releases the rest | no `close()` in the Rust `WhisperNet` trait; sessions borrow the net so they drop first |
| `scale_embedding` | not applied in `WhisperMetal.chunk` (embed kernel adds only position) | same (ignored) | released checkpoints have it false; documented Java behaviour kept |
| CPU fallback session | `cpu.sessionOf(encArr, ckArr, cvArr)` | `WhisperCpu::session_of(&enc, Some(&ck), Some(&cv))` | enables word timestamps and small-model decode exactly as Java |
| unsupervised retry | `pause(attempt)` prints and sleeps 250 ms · (attempt+1) up to 3 attempts | same loop, same message, same delays | macOS transient command-buffer kills are idempotent to retry |

The kernel library itself (`audio.metal`) is not copied or changed: `shader::AUDIO` includes the Java resource, and
the emulator's transpiled copy comes from it. The `wh_*` writers are the only added Rust Metal code, plus the
`DispatchParam` trait in `params.rs` so `MetalKernels::dispatch` accepts both shader families.

## 26.5 How it is checked

`cargo test -p jllm-metal` checks the new parameter structs and constants against `audio.metal` in `tests/params.rs`
(`audio_parameter_structs_match_audio_metal`: all 7 structs, kinds, field names and byte sizes; `audio_constants_match_audio_metal`:
all 7 `WH_*` defines). Existing `tests/params.rs` still checks the 43 `kernels.metal` structs.

`cargo test -p jllm-media` adds two test files (and one ignored timing test):

* `tests/whisper_metal_kernels.rs`: the `audio.metal` kernels driven through the new `MetalKernels` writers against
  scalar f64 references on the emulator:
  - all four `wh_gemm` instantiations (`hh`, `hf`, `fh`, `ff`) with bias on a ragged 70 × 100 × 37 shape, half
    rounding of weights for the `fh` tile case, and the GELU + accumulate path (`flags = 2 | 4`) with no bias;
  - `wh_layernorm` normal and in-place, with bias and an input byte offset (the decoder's last-token row),
    tolerance 3e-5;
  - both `im2col` kernels and `wh_split_heads` (query scaling, key rows, transposed value columns, untouched
    positions) bit-exact; `wh_softmax` causal and non-causal against exp-of-max f64, 1e-6; `wh_add` and `wh_embed`
    half and float bit-exact.
* `tests/whisper_metal.rs`:
  - `audiotest_tiny_whisper_metal_checks` (from `AudioTest.tinyWhisper`, on the repository's
    `src/test/resources/audio/tiny-whisper`, `d=32`, 2 + 2 layers, 2 heads, vocab 400, read in place): all three
    Metal backends — `metal` (half tiles, CPU decoder), `metal-exact` (float tiles), `metal-gpu-decoder` (half tiles,
    GPU decoder) — encoder output vs `tiny-whisper-ref.json` (tolerances 1.5e-2 / 2e-3 / 1.5e-2, as AudioTest),
    decoder logits after 5 tokens in one call, token-by-token decode against the KV cache, and cross-attention rows
    summing to 1 within 1e-4.
  - `audiotest_tiny_whisper_metal_transcriber_checks`: the transcriber part of AudioTest.tinyWhisper for the same
    three backends: greedy determinism (two runs), segment and word times ordered, timestamps-off single segment,
    empty audio empty transcript, 3 s audio longer than one window. This exercises `GpuSession::cross_attention`,
    `session_of`, multiple windows and the CPU/GPU decoder paths end to end through the emulator.
  - `cpu_equals_metal_within_tolerance` (the work-package A6 acceptance check, on
    `fixtures/media/whisper-tiny`, `d=64`, tokens `[50, 12, 7, 33, 88, 4]`): compares the Metal encoder output,
    token-by-token logits, one-call logits and two-call logits (positions 0..3 then 3..6) against the CPU net with
    the same tolerances as the Java chapter (21.6) and the measured table below.
  - `audio_bench_whisper_metal_stages` (`#[ignore]`, no assertions): the stage-timing loop of `AudioBench.stt`
    (load, encoder + cross-attention, one decoder step) on the tiny fixture, run explicitly with
    `cargo test -p jllm-media --test whisper_metal -- --ignored --nocapture` when measuring.
* `tests/whisper_cpu.rs` adds `session_of_on_an_external_encoder_output_equals_encode`: `WhisperCpu::session_of`
  with no cross arrays reproduces the CPU `encode` decoder logits exactly, and a wrong encoder length is an argument
  error.

Measured on the emulator (`cargo test -p jllm-media --test whisper_metal`, 4 threads, 4-core x86-64):

| comparison | max absolute | tolerance used |
|---|---|---|
| tiny-whisper Metal encoder vs transformers (half, CPU decoder) | 3.18e-3 | 1.5e-2 (AudioTest) |
| ... logits / token-by-token (half, CPU decoder) | 3.62e-3 / 3.62e-3 | 1.5e-2 |
| tiny-whisper Metal exact encoder vs transformers | 2.62e-6 | 2e-3 |
| ... exact logits / token-by-token | 2.86e-6 / 3.81e-6 | 2e-3 |
| tiny-whisper Metal encoder vs transformers (half, GPU decoder) | 3.18e-3 | 1.5e-2 |
| ... logits / token-by-token (half, GPU decoder) | 5.32e-3 / 5.32e-3 | 1.5e-2 |
| fixtures media tiny d64 encoder, Metal exact vs CPU | 1.19e-6 | 2e-3 |
| ... exact decoder logits vs CPU (CPU decoder / GPU decoder) | 1.43e-6 / 2.50e-6 | 2e-3 |
| ... encoder, Metal half vs CPU | 8.65e-4 | 2.5e-3 |
| ... logits, Metal half CPU decoder vs CPU | 1.22e-3 | 2.5e-3 |
| ... logits, Metal half GPU decoder vs CPU | 2.84e-3 | 5e-3 (half-rounded weights accumulate over layers) |
| kernel `wh_gemm` all variants vs f64 scalar | within 2e-5 relative | 2e-5 relative |
| `wh_layernorm` (3e-5), `wh_softmax` (1e-6), `im2col` / `split_heads` / `embed` / `add` (exact) | within tolerances | as listed |

The emulator build is the same one as chapter 7: `scripts/build-metal-emu.sh` (1022 kernels, about 64 s on this
machine; writes `target/native/libjllm_metal_emu.{so,dylib}`; the tests search `rust/fixtures/cache/metal-emu/` and
`target/native/`). Tests print `SKIP: ... libjllm_metal_emu not found` (or `skipped: ... tiny-whisper` when the
in-place Java test resource is not in the checkout) and pass when the library is absent. They serialise on
`jllm_metal::emu_lock()` because the emulator's process-global fiber scheduler does not allow two dispatches at once.
Runtime is dominated by the emulator: the three active checks of `tests/whisper_metal.rs` take about 95 s together on
this machine (transcriber about 44 s, CPU = Metal about 40 s, AudioTest numeric about 7–10 s); the numeric kernel tests
take about 1 s.

## 26.6 Not done and uncertain

* **Real Apple GPU parity** was not run: all checks here used the CPU emulator, which executes every Metal kernel but
  ignores simdgroup scheduling and concurrent groups. `MetalDevice`/`jllm_metal.m` compile on macOS but the
  hardware paths have only been exercised through `EmuDevice`.
* **Zero-copy weight wrapping** (`Metal.wrapRange` over the mapped safetensors file, `gpuEncoder` model loading)
  is not done; A2 keeps resident floats and `up` copies/converts as described. `audio.resident-mb` /
  `audio.metalExact` are not wired to settings yet (A5/SV*).
* **Decoder chunks longer than 64 tokens** and multiple windows are exercised only up to the tiny fixtures'
  `target_pos` (32/40), so the `DEC_CHUNK` loop's second chunk is not hit by a real checkpoint here; the chunking
  loop matches Java line for line but has no large fixture.
* **Transient command-buffer retry** (`pause`, 250/500 ms) is ported but no test forces a failed command buffer.
* **`scale_embedding`** checkpoints decode without embedding scaling on Metal, as Java's GPU path does; no fixture has
  it enabled.
* **AudioBench** is timing-only; the ignored `audio_bench_whisper_metal_stages` ports its stage loop on the tiny
  fixture, not real audio or real speech models, and its timings on the emulator are meaningless for speed.
* **Actual performance on Apple Silicon** (the Java real-GPU numbers in docs/21 §21.6/21.13) is not measured.
* **`WhisperModel`/`AudioSettings` wiring** is now done: media's `WhisperModel::load` and the server's
  `WhisperModel::load_with` call `whisper_metal_loader::select_net` with Java's backend rules (`cpu`, `metal`, and `auto`
  falling back to the CPU with `whisper: Metal not used (<error>), falling back to the CPU`), and `AudioModels` passes
  `audio.backend`, `audio.metal.decoder`, `audio.threads` and `audio.resident-mb` (the last is still ignored because A2
  keeps resident floats). The model and the Metal net share one `Arc<WhisperWeights>`, so a failed GPU build leaves the
  CPU fallback's weights intact. `audio.metalExact` remains the `JLLM_AUDIO_METAL_EXACT` environment variable (Java's
  `-Djllm.audio.metalExact`) and `audio.metal.decoder` is passed to the loader (Java's `-Djllm.audio.metalDecoder`
  override is `JLLM_AUDIO_METAL_DECODER`). `sessionOf` is wired through `WhisperCpu::session_of` for word timestamps.
* **f16 or BF16 checkpoint fixtures** are not committed; the `source_f32` branch and the `hf`/`fh` writers are
  checked by the kernel test and the weight-selection table but not against a real f16 Whisper checkpoint on the
  emulator.
