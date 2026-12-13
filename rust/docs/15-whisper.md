# 15 Whisper on the CPU: the encoder, the decoder, its two caches and cross-attention

This chapter covers work package A2 of `crates/jllm-media`: `audio/WhisperConfig`, `WhisperWeights`, `WhisperNet` and
`WhisperCpu` (the numerical part of speech-to-text), and the element-wise and dense kernels they use from `audio/Dense`.
The Java side is [docs/21 §21.3](../../docs/21-audio.md#213-whisper-an-encoder-and-a-decoder) (the architecture, the
sizes, the worked cross-attention example); the work package list is [docs/30 §30.9.4](../../docs/30-rust-rewrite.md).
The protocol around the network (language, special tokens, timestamps, windows) is `WhisperTranscriber`, package A3, not
here. Rules for the files: [AGENTS.md](../AGENTS.md).

Contents: [15.1 In plain words](#151-in-plain-words) · [15.2 The pieces](#152-the-pieces) ·
[15.3 How it works](#153-how-it-works) · [15.4 Decisions](#154-decisions) · [15.5 Differences from Java](#155-differences-from-java) ·
[15.6 How it is checked](#156-how-it-is-checked) · [15.7 Not done](#157-not-done) · [15.8 Reproducing the fixtures](#158-reproducing-the-fixtures)

---

## 15.1 In plain words

🧸 Whisper reads a sound picture (the log-mel spectrogram of 30 seconds, 80 rows of 3 000 columns) in two steps. The
**encoder** turns the picture into 1 500 notes, one for every 20 ms, by a few convolutions and a stack of attention blocks.
The **decoder** then writes words one at a time, and before each word it looks at the notes and at the words it has already
written. Two things make that fast enough: the notes are computed once per window and kept (the **cross-attention cache**),
and the keys and values of the words already written are kept too (the **self-attention cache**), so each new word only
computes its own row.

This port computes exactly those numbers on the CPU, with the same rounding order where it matters and the same file
formats, and checks them against the Java engine and against a numpy reference on a small random Whisper.

## 15.2 The pieces

📐 `jllm_media::audio`:

| Java | Rust | What it holds |
|---|---|---|
| `WhisperConfig` (record, `parse`) | `whisper_config::WhisperConfig` | the `config.json` sizes and the Hugging Face defaults |
| `WhisperWeights` (`load`, `isWhisper`, `sinusoids`) | `whisper_weights::{WhisperWeights, Layer, Attn, is_whisper, sinusoids}` | every tensor as floats, in the layouts the products need |
| `Dense` (`Mat`, `mul`, `layerNorm`, `gelu`, `erf`, `add`) | `dense::{Mat, layer_norm, gelu, erf, add_in_place, scale_in_place}` | the dense matrix, the element-wise kernels |
| `WhisperNet` (interface) | `whisper_net::{WhisperNet, WhisperSession}` | the device seam: `encode` returns a session, `decode`, `cross_attention`, `encoder_output` |
| `WhisperCpu` (encoder, `CpuSession`, `attend`, `keysByHead`, `valuesByHead`) | `whisper_cpu::WhisperCpu` (the session, `HeadCache` and `attend` are private to the module) | the CPU implementation |

The JSON reader is `jllm_base::json` (the `Json.num` and `Json.bool` of the Java code are `Value::num` and `Value::bool`).
The products are `jllm_cpu::dense::matmul_f32` (the `gemm` crate, docs/30 §30.5) and `jllm_cpu::vector::{dot, softmax_exp}`
(the 8-lane kernels of [chapter 5](05-cpu-kernels.md)). The checkpoint is read with `jllm_formats::SafeTensors`
([chapter 2](02-formats.md)).

## 15.3 How it works

📐 **Shapes.** `d` is the model width, `T = 1 500` encoder positions (50 in the tiny checkpoint), `Ld` decoder layers,
`h` heads of width `hd = d / h`, `V` the vocabulary. The mel input is `[80][3000]`.

**Encoder** (`WhisperCpu::encoder`):

1. `conv1` (kernel 3, pad 1, `80 → d`) is an im2col and one product. The patch row of position `t` is
   `X[t][ch·3 + k] = mel[ch][t + k − 1]` (zero outside), and the weight `[d][80·3]` is read in the same `(channel, tap)`
   order, so `conv1 = gelu(X · Wᵀ + b)`. `conv2` (stride 2) is the same with `X[t][ch·3 + k] = h1[2t + k − 1][ch]`.
2. `+ enc_pos[0..T]` (the sinusoids, stored in the checkpoint).
3. `L` times: `x ← x + Wo · attn(LN(x))`, `x ← x + W₂ · gelu(W₁ · LN(x))`. The query is scaled by `1/√hd` before the
   scores; `k_proj` has no bias.
4. A final `LN`.

**Attention** (`attend`): a query row of width `d` is `h` slices of `hd`. For one head and a block of 32 queries:
`S[t][j] = q_t · k_j` over the visible keys, the softmax over each row (`softmax_exp` returns the sum; the row is scaled
by `1/sum`, and the keys that are not visible are set to 0), then `O[t][e] = Σ_j P[t][j] · V[j][e]`. The keys of a head are
stored `[head][pos][hd]` and the values **transposed** `[head][hd][pos]`, so both products are rows of the same dot
kernel. The (head, block) pairs are tasks of the thread pool; each writes its context block into its own slot, and the caller
copies the slots into the token-major output after the pool returns.

*Worked example of the softmax, with the tiny checkpoint's numbers (the same arithmetic as one row of `S`).* The first row of
the Java logits (`java-logits.f32`, after the prefix token `50`) has the top three values `91: 7.4927`, `50: 6.7958`,
`96: 6.1827`. Subtracting the maximum, as `softmax_exp(x, max)` does, gives `0`, `−0.6969`, `−1.3100`; the exponentials are
`1`, `0.4981`, `0.2698`, their sum is `1.7679`, and the probabilities `0.566`, `0.282`, `0.153`. Subtracting the maximum first
is why the probabilities never overflow, even for a long row of scores.

**Decoder** (`CpuSession::run`): for `n` tokens at positions `pos..pos+n`:

1. `x[t] = E[token_t] + P[pos + t]` (the token row of the tied embedding and the position table).
2. Each of the `Ld` layers: causal self-attention against the **self cache** (`[layer][head][maxPos][hd]` keys, the
   values transposed `[layer][head][hd][maxPos]`); the new keys and values are written at `pos..pos+n` first, then the
   query of token `t` sees positions `0..pos + t + 1`. Then cross-attention against the **cross cache** (made once per window:
   `[layer][head][T][hd]` keys and the transposed values, from the encoder output). Then the feed-forward block.
3. `logits = LN(x_last) · Eᵀ`: one product of the `[V][d]` embedding with the last row.

The cross cache costs `Ld · 2 · T · d` floats (for the tiny checkpoint 2 · 2 · 50 · 64 · 4 bytes = 51 KB; for `small`, 110 MB
as Java's chapter says). The self cache is allocated for `target_pos` positions per layer and filled as the text grows.

*Worked example of the cache.* The prefix `50, 12, 7, 33, 88, 4` can be decoded in one call, or token by token with the
cache. In the Java harness the two agree exactly (its last row differs by `0.0`). In Rust, `the_whole_prefix_in_one_call_and_in_two_calls_equal_the_token_by_token_rows`
decodes `50, 12, 7` at position 0 and `33, 88, 4` at position 3, and the last row is within `2e-6` of the Java row (the
second call reads the first three keys and values back from the cache: `put_keys(&k, n, pos)` writes them at positions `3..6`, and
`attend(…, len = pos + n, Some(pos))` lets query `t` see positions `0..pos + t + 1`). The top logit of that row is id 51 with
`7.7507`.

**Cross-attention weights** (`WhisperSession::cross_attention`): `run` from position 0 with a capture flag on the requested
`(layer, head)` pairs. Each attention task returns its probabilities `[nq][T]` with its context, and the caller copies them
to `out[i][t · T + p]`, as Java does. Word timestamps (A3) read these.

## 15.4 Decisions

* **The dense products are `gemm` (`matmul_f32`), the attention is the 8-lane dot.** The plan (docs/30 §30.5) names `gemm` for
  dense f32 weights. `gemm` runs its own `for_range` on the pool, so it cannot be called inside a pool task (that deadlocks,
  as nested `for_range` does in Java): the products therefore run between the tasks, and the attention tasks use
  `vector::dot`, which is the same row-dot shape as Java's attention blocks. The Java register tile (`Dense.rowGroup`, 4 × 4 with
  16 accumulators) is not ported: it is the reason Java has its own product, and `gemm` replaces it.
* **Bias and residual after the product.** `Mat::apply` computes `W · x` into a buffer, then adds the bias, then adds the result
  to the output for a residual (`out = out + (dot + bias)`, the same two roundings as `Dense.mul`). One extra buffer per call;
  the products dominate.
* **Attention results through slots, not raw pointers.** Each task owns a `Mutex` slot for its output, locked once. The pool
  is `Sync`, the lock is uncontended, and no `unsafe` is needed in this module (`#![forbid(unsafe_code)]`).
* **The mel input is `&[Vec<f32>]`** (`[n_mels][frames]`), the shape `LogMel::compute` returns, so A3 can pass the front end's
  output straight in. A wrong shape is an `InvalidArgument` with Java's message.
* **Errors are values.** Java's `IllegalArgumentException`s (positions past the end, a wrong mel shape, a wrong buffer size)
  are `Error::InvalidArgument` with the same messages. A token outside the vocabulary is an index exception in Java; here it is
  an `InvalidArgument` with its own message.
* **The session is `&mut self` for `decode`.** Java's `Session` says "not thread-safe" and the net takes a lock; here the
  borrow checker says the same, and the net itself is shared (`WhisperNet: Send + Sync`) because the pool serialises its
  callers.

## 15.5 Differences from Java

| | Java | Rust |
|---|---|---|
| dense product | `Dense.mul`, a 4 × 4 Vector-API tile, the register layout of §21.3 | `gemm` via `jllm_cpu::dense::matmul_f32`, bias and residual after |
| attention | blocks of 32 queries, `softmaxExp`, V transposed | the same blocks and layout, row dots from `jllm_cpu::vector` |
| weights | memory-mapped and converted per use above `audio.resident-mb` | always resident, as floats (the output is the same, the memory is not) |
| `name()` | `cpu (N threads, Vector API 512-bit)` | `cpu (N threads, 8-lane float kernels)` |
| `erf`, GELU | the float rational form, vector and scalar tails differ in fused multiply-adds | the same coefficients, plain multiply and add (differences in the last bit) |
| `Session.close` | `AutoCloseable` | `Drop` |
| pool lock | a `ReentrantLock` around every encoder and decoder call | the pool's own caller lock (the pool serialises callers) |

The differences in the last bit are not visible in the checks: every number below agrees to about 3 × 10⁻⁷.

## 15.6 How it is checked

📐 Three oracles, each a separate test:

**1. The tiny checkpoint** (`fixtures/media/whisper-tiny/`, 836 KB, under the 1 MB rule). `rust/xtask/py/make_tiny_whisper.py`
writes a random Whisper with the names and layouts of a released checkpoint (`model.` prefix, `k_proj` without bias, sinusoid
positions stored, tied embedding, float32): d 64, 2 encoder and 2 decoder layers, 4 heads, FFN 128, 80 mel bins, vocabulary 100,
50 encoder positions, 32 decoder positions. It writes the mel input and a numpy reference: a float64 forward pass that follows
`WhisperModel` line by line (conv im2col, positions, pre-norm blocks, exact GELU, causal and cross attention).

**2. Java 21** (`java-encoder.f32`, `java-logits.f32`). A scratch harness (not in the repository) compiles unmodified copies of
`WhisperConfig`, `WhisperWeights`, `WhisperNet`, `WhisperCpu` and `Dense` against the repository's own sources through
`-sourcepath`, with `--add-modules jdk.incubator.vector` and `--enable-preview` (§15.8). It runs the encoder, then the logits
token by token with the KV cache. The Java and numpy outputs agree with each other to `9.5e-7` (encoder) and `1.4e-6` (logits).

**3. The repository's AudioTest resource** (`src/test/resources/audio/tiny-whisper`, d 32, 2 + 2 layers, 2 heads, vocabulary 400,
read in place). The `WhisperCpu` assertions of `AudioTest.tinyWhisper` are ported with their inputs and their tolerance (2e-4
absolute for the CPU):

| AudioTest check | Rust test |
|---|---|
| encoder output equals transformers | `audiotest_tiny_whisper_cpu_checks`: first 32 channels of 50 positions |
| decoder logits after 5 tokens in one call | the same test: last row of the reference |
| token-by-token decoding with the KV cache equals transformers | the same test: one row per token |
| cross-attention rows are probabilities | the same test: a row sums to 1 within 1e-4 |

The transcriber checks of `tinyWhisper` (greedy determinism, timestamps, windows) are A3, and the Metal backends are A6.

**Measured** (`cargo test -p jllm-media --test whisper_cpu`, 4 threads):

| comparison | max absolute | relative to the largest reference value | tolerance |
|---|---|---|---|
| encoder vs Java | 1.3e-6 | 3.0e-7 | 1e-4 |
| encoder vs numpy | 1.2e-6 | 2.7e-7 | 1e-4 |
| logits vs Java (token by token) | 1.5e-6 | 2.0e-7 | 1e-4 |
| logits vs numpy (token by token) | 1.2e-6 | 1.5e-7 | 1e-4 |
| one call of the whole prefix, last row | 1.4e-6 | 1.8e-7 | 1e-4 |
| two calls (positions 0..3, then 3..6), last row | 1.5e-6 | 2.0e-7 | 1e-4 |

**Unit tests** (`cargo test -p jllm-media --lib`): the attention against a scalar f64 reference, causal and not, with 40
queries across two blocks and a cache longer than the sequence; the captured probabilities summing to 1; `erf` against an f64
Taylor series over `[-4, 4]` (worst error below `1e-6`); `gelu` against `x · Φ(x)`; `layer_norm` against the formula; `Mat`
(bias, residual, wrong size); the sinusoid table; the config defaults and the missing-`d_model` message; the mel shape error.

Result: `cargo test -p jllm-media` passes: the 11 unit tests of this package, the 7 tests of `tests/whisper_cpu.rs`, and the
34 tests of the earlier packages (2 in the library, 16 in `tests/audio.rs`, 14 in `tests/vision.rs`). `cargo clippy -p jllm-media --all-targets` is clean.

## 15.7 Not done

* **Metal** (`WhisperMetal`, `WhisperMetalLoader`, WP A6). The `gpuEncoder` flag of `WhisperWeights.load` is not here.
* **`WhisperCpu.sessionOf`** (a decoder on an encoder output computed elsewhere, with cross-attention keys from the GPU) is
  `unimplemented!` (WP A6): only the Metal encoder makes such sessions.
* **Memory-mapped weights** (`audio.resident-mb`). Every tensor is read into floats. Output is the same; a 1.6 GB f16
  checkpoint (large-v3-turbo) takes twice its file size in memory. Needs a single-threaded product (the per-task conversion of
  four rows) that `jllm_cpu::dense` does not expose yet.
* **Speed.** Not measured on a real checkpoint: the tiny model runs in milliseconds, and the Java comparison of §21.13 is not
  repeated. The decoder runs `gemm` with one token, which is the case the Java tile was written for; expect the decoder to be
  slower than Java's tile until a row-group kernel is added to `jllm-cpu`.
* **Sharded checkpoints** are refused, as in Java.
* **A3 and up**: `WhisperTranscriber`, `WordAligner`, `Transcript`.

## 15.8 Reproducing the fixtures

```sh
# 1. the checkpoint, the mel input and the numpy golden (numpy only)
python3 rust/xtask/py/make_tiny_whisper.py rust/fixtures/media/whisper-tiny

# 2. the Java outputs: the harness lives in the scratchpad, never in the repository.
#    It holds unmodified copies of WhisperConfig, WhisperWeights, WhisperNet, WhisperCpu and Dense, and a main that
#    loads the checkpoint, runs encode(mel) and decodes the 6 prefix tokens one at a time, writing LE float32 files.
javac --enable-preview --release 21 --add-modules jdk.incubator.vector -d classes \
      -sourcepath src/main/java  <scratch>/src/org/robomiri/jllm/audio/*.java
java --add-modules jdk.incubator.vector --enable-preview -cp classes \
      org.robomiri.jllm.audio.WhisperHarness rust/fixtures/media/whisper-tiny 50,12,7,33,88,4
```

The harness prints `whole-call vs token-by-token last row max diff 0.0`: one call and the token-by-token rows are the same
numbers in Java as well.
