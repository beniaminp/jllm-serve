# 40 Media parity harness: diffusers, whisper.cpp and llama.cpp

This chapter covers work package **D8** of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages):
the repeatable scripts, examples and tests that check the Rust media stack against Hugging Face diffusers,
transformers / whisper.cpp and llama.cpp (or the committed tiny fixtures where an external tool or model is not
present). The Java side is the set of comparison programs in `src/test/java/org/robomiri/jllm/`:
`diffusion/DiffusionCompare`, `diffusion/VideoCompare`, `diffusion/WanCompare`, `vision/VisionDump`,
`AudioTest` and `AudioTranscribeDir`; the reference generators are `scripts/diffusion/reference*.py`,
`scripts/audio-accuracy.py`, `scripts/audio-ref-bench.py`, `scripts/vision-llamacpp-check.cpp` and
`scripts/gguf-tokenizer-check.sh`. The media implementations themselves are
[chapter 25](25-diffusion.md), [chapter 29](29-image-pipeline.md), [chapter 30](30-wan.md),
[chapter 34](34-video-pipeline.md), [chapter 24](24-vision.md), [chapter 28](28-vision-metal.md),
[chapter 22](22-audio-transcriber-tts.md) and [chapter 15](15-whisper.md).

Contents: [40.1 In plain words](#401-in-plain-words) · [40.2 What the harness consists of](#402-what-the-harness-consists-of) ·
[40.3 The parity matrix](#403-the-parity-matrix) · [40.4 Commands and measured results](#404-commands-and-measured-results) ·
[40.5 Java mapping](#405-java-mapping) · [40.6 Rust differences and boundaries](#406-rust-differences-and-boundaries) ·
[40.7 What is left undone or uncertain](#407-what-is-left-undone-or-uncertain)

---

## 40.1 In plain words

🧸 The port has dozens of small tests hidden inside cargo test binaries: each one loads a tiny fake checkpoint, runs one
piece of the media pipeline, and compares the floats with a file produced by Java, numpy, transformers or diffusers
earlier. A person reviewing the port still wants one door to knock on: *did everything that can be checked on this
machine agree with the reference, and what was skipped because the model or tool is not installed?*

D8 builds that door. It has three kinds of parts:

1. **Rust twin programs** for the Java comparison tools that still had stubs or had no Rust counterpart:
   `diffusion_compare` (D4), `video_compare` (D6), `wan_compare` (D5), `vision_dump` (V2), `audio_transcribe_dir`
   (A3) and the shared comparison helper `examples/common/mod.rs`. They take the same arguments as the Java programs,
   print one line per stage, accept the Java tolerance/quiet switches through environment variables, and exit
   non-zero when a stage exceeds its limit.
2. **Cargo tests** for the remaining `VisionTest` checks that need the real CPU text-model backend rather than the
   recording mock: `tests/media_parity.rs` (four tests: bidirectional picture attention, embeddings == token ids,
   explicit/shifted M-RoPE positions, Qwen3-VL deepstack, and the tiny Qwen2.5-VL model end to end).
3. **Shell harnesses** under `scripts/`:
   `rust-diffusion-compare.sh` runs the diffusion / video / Wan examples against every committed diffusers reference;
   `rust-audio-accuracy.sh` runs the audio test binaries and examples and optionally the live transformers /
   whisper.cpp checks; `media-arch-check.sh` is the one-command gate and also checks the vision projector dump
   against the Java 21 oracle and llama.cpp's tokenizer ids.

An external program or model that is not installed is printed as `SKIP <case>: <reason>` and does not fail the
run. A comparison that runs and disagrees prints `FAIL` and makes the script exit 1. No case reports success by
skipping.

The `jllm` binary's media subcommands are still behind the CLI wiring package CL1 (`image`, `video` and `transcribe`
in `crates/jllm-cli` call the crates once CL1 lands); the harness therefore invokes the built crate examples and
`xtask`, exactly as the Java scripts invoke classes with `java -cp`. It does not pretend the CLI subcommands exist.

## 40.2 What the harness consists of

📐 New or completed files:

| File | Role |
|---|---|
| `rust/crates/jllm-media/examples/common/mod.rs` | raw f32/i32 readers, layout transposes (`NCHW→NHWC`, `BCFHW→BFHWC`, `NCFHW→FHWC`), PSNR, and the `Comparator` (`JLLM_COMPARE_TOL=stage=limit,...`, `JLLM_COMPARE_QUIET=true`) shared by the three comparison examples |
| `rust/crates/jllm-media/examples/diffusion_compare.rs` | `DiffusionCompare`: tokens (+ `tok_cases`), text / pooled embeddings, initial noise, one UNet evaluation (4- or 9-channel), VAE decode/encode, and the full txt2img / img2img / inpaint pipelines including `inpaint_hook` / `step_hook` when the reference has those files |
| `rust/crates/jllm-media/examples/video_compare.rs` | `VideoCompare`: noise, whole-clip UNet evaluation, every step's latents, final latents and frames, timings and PSNR |
| `rust/crates/jllm-media/examples/wan_compare.rs` | `WanCompare`: `dit`, `vae`, `t5`/`tok`, `pipe` stages across `ref-wan-*` |
| `rust/crates/jllm-media/examples/vision_dump.rs` | `VisionDump`: preprocesses an image, encodes each chunk with the CPU or Metal vision encoder, writes `<prefix>.<chunk>.f32` (interleaved embeddings and deepstack features per token) and `<prefix>.<chunk>.pix.f32` |
| `rust/crates/jllm-media/examples/audio_transcribe_dir.rs` | `AudioTranscribeDir`: transcribes every `*.wav` in a folder with a loaded Whisper model and writes `{ "clip": "text" }` JSON |
| `rust/crates/jllm-media/tests/media_parity.rs` | real-`CpuModel` ports of the remaining `VisionTest` checks (synthetic Q8_0 weights built for the tiny GGUF architectures, like `VisionTest.writeText`) |
| `scripts/rust-diffusion-compare.sh` | runs all committed diffusion / video / Wan reference cases with explicit per-stage limits; optionally runs a fresh diffusers reference when `torch` + `diffusers` + `transformers` and `JLLM_DIFFUSION_MODEL` are supplied; skips the real Wan tokenizer unless `JLLM_WAN_DIR` is supplied |
| `scripts/rust-audio-accuracy.sh` | runs the audio test binaries, `audio_bench` and `audio_transcribe_dir` twice for determinism; runs `scripts/audio-accuracy.py --rust` when transformers and `JLLM_WHISPER_DIR` exist; runs a whisper.cpp smoke when `whisper-cli` and a ggml model exist; otherwise skips each with the reason |
| `scripts/media-arch-check.sh` | all of the above plus `cargo test -p jllm-media`, the `vision_dump` vs Java 21 oracle check (2e-3 relative), the llama.cpp tokenizer fixture (`gguf-tokenizer-llama-cpp verify`) and the optional llama.cpp vision check (needs libmtmd headers and `JLLM_VISION_MODELS`) |
| `scripts/audio-accuracy.py` | added `--rust` (uses `rust/target/release/examples/audio_transcribe_dir` or `JLLM_AUDIO_TRANSCRIBE`; the default Java path is unchanged) |
| `rust/crates/jllm-media/Cargo.toml` | dev-dependency `jllm-kv` for the real CPU backend test |

Three existing tests were also corrected for the merged D7 Metal backend, which had left stale "Metal is
`Unsupported(... WP D7)`" assertions in `tests/diffusion_d4.rs`, `tests/video.rs` and `tests/wan.rs`; they now accept a
working Metal device with a Metal description or the clear `the Metal backend is not available on this machine`
error, and `tests/diffusion.rs` drops borrowed Metal handles before `Devices::close()` (the borrow checker errors under
Rust 1.97).

## 40.3 The parity matrix

The limits are **relative max difference**: `max |got − ref| / max |ref|` (the denominator is at least `1e-12`; Java's
`DiffusionCompare.report` uses the same measure, and the cargo tests use it too except where an absolute tolerance is
noted). `exact` means byte/element equality.

### Diffusion, video and Wan (diffusers references, CPU float32)

| Case (model) | Signals compared with diffusers | Limit | Measured relative max | Result |
|---|---|---|---|---|
| `ref-txt2img-euler` (`tiny-sd`) | tokens exact; text `3.832e-7`; noise exact; UNet `1.412e-6`; VAE decoder `1.699e-6`, mean `2.248e-6`, std `3.517e-7`; latents `8.775e-7`; image `2.191e-6`; PSNR 130.80 dB | `1e-5` (noise `1e-6`) | as listed | PASS |
| `ref-txt2img-dpm` (`tiny-sdxl`, UNet read from `src/test/resources/diffusion`) | tokens exact; pooled `3.665e-7`; text `5.139e-7`; noise exact; UNet `1.248e-6`; latents `1.237e-6`; image `1.208e-6`; PSNR 135.67 dB | `1e-5` | as listed | PASS |
| `ref-img2img-eulera` (`tiny-sd`) | latents `9.019e-7`; image `1.933e-6`; PSNR 130.87 dB | `1e-5` | as listed | PASS |
| `ref-inpaint-dpm` (`tiny-sd`) | latents `1.155e-6`; image `1.920e-6`; PSNR 130.76 dB | `1e-5` | as listed | PASS |
| `ref-inpaint9` (`tiny-inpaint`, 9-channel UNet) | latents `9.122e-7`; image `1.262e-6`; PSNR 133.85 dB | `1e-5` | as listed | PASS |
| `video/ref-video-ddim` (`tiny-sd` + `tiny-motion-adapter`) | noise exact; UNet `1.104e-6`; step 0/1/2 `1.672e-6`/`1.664e-6`/`1.663e-6`; latents `1.663e-6`; frames `1.753e-6`; PSNR 130.48 dB (worst frame 129.05 dB) | `1e-5` (noise `1e-6`) | as listed | PASS |
| `video/ref-video-euler` | noise exact; UNet `1.190e-6`; latents `3.237e-6`; frames `3.565e-6`; PSNR 126.24 dB | `1e-5` | as listed | PASS |
| `video/ref-video-dpmpp_2m` | noise exact; UNet `9.681e-7`; latents `2.507e-6`; frames `2.039e-6`; PSNR 129.86 dB | `1e-5` | as listed | PASS |
| `wan/ref-wan-dit`, `ref-wan-dit2` (`tiny-wan`) | transformer output `3.477e-7` / `3.052e-7` | `1e-5` | as listed | PASS |
| `wan/ref-wan-vae`, `ref-wan-vae2` | decoder output `4.008e-6` / `2.346e-6`; PSNR 132.68 / 134.99 dB | `1e-4` | as listed | PASS |
| `wan/ref-wan-t5` | tokenizer cases exact; UMT5 embeddings `3.372e-7` | tokens exact, embeddings `1e-5` | as listed | PASS |
| `wan/ref-wan-pipe`, `ref-wan-pipe2` | prompt embeds `3.285e-7`/`2.740e-7`, negative embeds `3.159e-7`; latents `2.279e-6`/`4.056e-7`; video `3.576e-6`/`2.325e-6`; PSNR 130.66/134.37 dB | `1e-4` | as listed | PASS |
| `wan/ref-wan-realtok` | real-composition Wan tokenizer ids | exact | — | SKIP (real tokenizer missing; set `JLLM_WAN_DIR`) |
| diffusion live reference | fresh `reference.py` output against a real diffusers model | `1e-5` | — | SKIP (torch/diffusers/transformers absent; committed references ran instead) |

The stage files `ref.json`, `*.f32` and `*.i32` are produced by `scripts/diffusion/reference.py`,
`reference_video.py` and `reference_wan.py`; the committed tiny models and references live under
`rust/fixtures/media/diffusion/{repo,ref}/`. The `ref-wan-t5` tokenizer cases are checked inside `wan_compare t5`;
`wan_compare tok` checks only the tokenizer (used for the real-tokenizer case).

### Vision (Java 21 oracle and real CPU backend)

| Check | Compared with | Tolerance | Measured | Result |
|---|---|---|---|---|
| `vision_dump` tiny Qwen2.5-VL (`mmproj-tiny-vl.gguf`, 20×12 image → 32×24 px, 12 tokens) | `fixtures/media/vision/tiny/tiny-vl.embd.f32` (Java `VisionTest` encoder oracle) | relative `< 2e-3` (Java CPU check; Metal oracle uses `< 0.02 * max(scale, 1)`) | max abs `2.936e-6`, relative `4.284e-7` | PASS |
| `vision_dump` tiny Qwen3-VL (`mmproj-tiny-q3vl.gguf`) | `q3vl.embd.f32` + `q3vl.deepstack0.f32`, interleaved per token (`[main, deepstack]`) | relative `< 2e-3` | max abs `4.768e-6`, relative `7.289e-7` | PASS |
| `media_parity::vision_test_bidirectional_real_cpu_backend` (`VisionTest.bidirectional` set oracle on `CpuModel`) | same picture rows permuted with shared picture position, both-ways vs causal `forward_embeds_bidirectional` | both-ways order diff `< 1e-4`; causal and both-vs-causal `> 1e-3` | both-ways `7.153e-7`, causal `7.846e-1`, both vs causal `4.319e-1` | PASS |
| `media_parity::vision_test_forward_embeds_and_rope_positions_real_cpu_backend` (`VisionTest.tinyModel`) | `forwardEmbeds` (dequantized rows) == `forward(ids)`; explicit identity M-RoPE == plain, bit for bit; shifted positions differ and report `rope_positions_custom`; reset restores plain | exact bits | exact | PASS |
| `media_parity::vision_test_qwen3vl_deepstack_changes_logits_real_cpu_backend` (`VisionTest.qwen3Vl`) | deepstack span from `VisionContext` changes logits; argmax moves | non-equal | max `|plain|` 3.508, max `|with|` 2.453; argmax 145 vs 106 | PASS |
| `media_parity::vision_test_tiny_model_real_cpu_backend_end_to_end` (`VisionTest.tinyModel`) | `MediaChat.render` token/vision framing, 8-token greedy runs deterministic, picture cached by hash (`cached_tokens = prompt len − 1`), another picture changes next-token logprob (`> 1e-6`), text after an M-RoPE request equals a fresh engine | exact / `1e-6` logprob | all assertions pass | PASS |
| `cargo test --test vision_v2_v3` (existing V2/V3 tests) | tiny projector CPU embeddings vs Java (`2e-3` relative), context prompt tokens/identity/rope, mock engine end to end | `2e-3` relative | pass (13 tests) | PASS |

The tiny text checkpoints in `fixtures/media/vision/tiny/` contain only the embedding tensor and tokenizer metadata
(the Java oracle did not need transformer weights). `media_parity.rs` builds deterministic random Q8_0 weights for the
architecture parsed from those files, as `VisionTest.writeText` does, and drives the real `CpuModel`, `VisionContext`
and `MediaChat` paths. A real llama.cpp vision dump (`scripts/vision-llamacpp-check.cpp` compared with
`vision_dump` on a real text/mmproj model pair) is skipped on this machine: libmtmd headers and
`JLLM_VISION_MODELS` are absent.

### Audio (transformers, whisper.cpp, Java 21 AudioTest)

| Check | Compared with | Tolerance / rule | Result |
|---|---|---|---|
| `cargo test --test audio` (16 tests) | Java 21 WAV/AIFF/AU readers/writers, FFT, resampler; transformers WhisperFeatureExtractor log-mel (`rust/fixtures/media/audio/mel-ref.f32` etc.) | fixtures/Java exact or the test's documented small float tolerance; real ffmpeg round-trips | PASS |
| `cargo test --test audio_speech` (7 tests) | Python `outetts` TextProcessor on 20 sentences, `inflect` on 420 numbers, AudioTest `stretch`/speech timing checks; WavTokenizer PyTorch reference (`codec-codes.json`/`codec-ref.wav`, SNR > 60 dB) if `JLLM_WAVTOKENIZER` is present | exact text/numbers; pitch within 12 Hz; SNR > 60 dB | PASS; codec case logs its skip (WavTokenizer GGUF absent) |
| `cargo test --test audio_api` (8 tests) | AudioTest `api()` speech/transcription/streaming cases, settings and model resolution on tiny-whisper | exact statuses/format assertions | PASS |
| `cargo test --test whisper_cpu` (9 tests) | Java 21 and numpy tiny-whisper encoder/token-by-token logits (`tiny-whisper-ref.json`, read from `src/test/resources/audio/tiny-whisper`) | absolute `2e-4` (AudioTest CPU tolerance) | PASS |
| `cargo test --test transcriber` (6 tests) | Java 21 transcriber renderings/verbose JSON/decode traces (`fixtures/media/transcriber/`) and AudioTest tiny-whisper checks | JSON keys/order/strings exact; numbers within `1e-5` rounding | PASS |
| `audio_bench stt tiny-whisper cpu` (1 synthetic 1 s tone) | exercises the Rust example path (load, log-mel, encoder, decode, transcriber) | exit 0 and finite report | PASS (19 tokens, RTF 0.002; random tiny model text is gibberish, as expected) |
| `audio_transcribe_dir` on the same clip twice | deterministic output JSON from the Rust example | `cmp` byte-identical | PASS |
| `scripts/audio-accuracy.py --rust` live LibriSpeech WER vs transformers | transformers transcripts | WER comparison | SKIP (torch/transformers/soundfile/pyarrow/scipy absent) |
| whisper.cpp smoke / WER | `whisper-cli` + ggml model | smoke exit 0; WER needs real clips | SKIP (whisper-cli present, no `ggml-{tiny,base,small}.bin`; set `WHISPER_GGML_DIR`) |
| WavTokenizer codec | PyTorch reference waveform | SNR > 60 dB | SKIP (large GGUF absent; set `JLLM_WAVTOKENIZER`) |

The optional `--rust` mode of `scripts/audio-accuracy.py` invokes
`rust/target/release/examples/audio_transcribe_dir` (override with `JLLM_AUDIO_TRANSCRIBE`) with the same arguments as
the Java `AudioTranscribeDir`; the default path remains Java.

### llama.cpp (tokenizer and vision)

| Check | Compared with | Result |
|---|---|---|
| `cargo run -q -p xtask -- gguf-tokenizer-llama-cpp verify fixtures/tokenizer/synthetic-llama-cpp.txt.gz` | committed llama.cpp `llama-tokenize --ids --no-bos` output on 29 synthetic vocabularies | PASS: 19,691 of 19,691 strings match |
| live `gguf-tokenizer-llama-cpp check` | installed `llama-tokenize` | SKIP in the automatic gate (it generates 29 vocabularies and takes about a minute; can be run by hand) |
| `vision-llamacpp-check.cpp` + `vision_dump` | llama.cpp libmtmd dump of a real text/mmproj pair | SKIP (no libmtmd headers / `JLLM_VISION_MODELS`; committed Java 21 tiny projector oracle checked instead) |

## 40.4 Commands and measured results

Run from the repository root:

```sh
export PATH="$HOME/.cargo/bin:$PATH"

# 1. the full all-in-one gate (about 1–2 minutes on the arm64 Mac)
scripts/media-arch-check.sh
#   cargo test -p jllm-media: 170 passed, 1 ignored (whisper_metal's emulator-only case)
#   rust-diffusion-compare.sh: 15 passed, 0 failed, 2 skipped
#   rust-audio-accuracy.sh:    9 passed, 0 failed, 3 skipped
#   vision_dump vs Java 21 oracle: tiny-vl 4.284e-7 relative, tiny-q3vl 7.289e-7 (limit 2e-3)
#   llama.cpp tokenizer ids: 19,691 of 19,691 strings
#   media-arch-check: 7 passed, 0 failed, 2 skipped
#   exit status 0

# 2. the individual harnesses
scripts/rust-diffusion-compare.sh   # 15 passed, 0 failed, 2 skipped (exit 0)
scripts/rust-audio-accuracy.sh      # 9 passed, 0 failed, 3 skipped (exit 0)

# 3. the Rust examples directly, as the Java programs are run
rust/target/release/examples/diffusion_compare \
  rust/fixtures/media/diffusion/repo/tiny-sd rust/fixtures/media/diffusion/ref/ref-txt2img-euler cpu f32
rust/target/release/examples/video_compare \
  rust/fixtures/media/diffusion/repo/tiny-sd rust/fixtures/media/diffusion/repo/tiny-motion-adapter \
  rust/fixtures/media/diffusion/ref/ref-video-ddim cpu f32
rust/target/release/examples/wan_compare pipe \
  rust/fixtures/media/diffusion/repo/tiny-wan rust/fixtures/media/diffusion/ref/ref-wan-pipe cpu f32
rust/target/release/examples/vision_dump \
  rust/fixtures/media/vision/tiny/mmproj-tiny-vl.gguf image.png /tmp/vision-vl
rust/target/release/examples/audio_transcribe_dir \
  src/test/resources/audio/tiny-whisper clips/ out.json cpu en

# 4. build, test and lint used to check this chapter
cargo build --workspace
cargo test -p jllm-media
cargo clippy -p jllm-media --all-targets
```

The stage limits are passed through `JLLM_COMPARE_TOL`; for example the diffusion script sets
`tokens=0,text=1e-5,pooled=1e-5,noise=1e-6,unet=1e-5,vae_decode=1e-5,vae_mean=1e-5,vae_std=1e-5,latents=1e-5,image=1e-5,inp_mask=1e-5,inp_masked=1e-5`.
The video script uses the analogous `noise=1e-6,unet=1e-5,latents=1e-5,frames=1e-5,step 0=1e-5,step 1=1e-5,step 2=1e-5`;
Wan uses `dit=1e-5`, `vae=1e-4`, `umt5=1e-5`, and `1e-4` for the text/latent/video/steps of `pipe`. A stage
name missing from `JLLM_COMPARE_TOL` is reported without a limit and cannot fail; the shell scripts always pass the
full documented set. `JLLM_COMPARE_QUIET=true` suppresses the per-stage lines, as `-Dcompare.quiet` does in Java.

## 40.5 Java mapping

| Java | Rust | Command shape / differences |
|---|---|---|
| `diffusion/DiffusionCompare` | `examples/diffusion_compare.rs` | `diffusion_compare MODEL_DIR REF_DIR [cpu\|metal] [f16\|f32]`. `-Dcompare.tol` → `JLLM_COMPARE_TOL`, `-Dcompare.quiet` → `JLLM_COMPARE_QUIET`. Reads `ref.json` including `tok_cases`; supports SD 1.x, SDXL, img2img, inpaint and 9-channel inpaint hooks, VAE tiling untouched (defaults) |
| `diffusion/VideoCompare` | `examples/video_compare.rs` | `video_compare BASE_DIR ADAPTER_DIR REF_DIR [cpu\|metal] [f16\|f32]`; same stage names and PSNR line |
| `diffusion/WanCompare` | `examples/wan_compare.rs` | `wan_compare dit\|vae\|t5\|tok\|pipe MODEL_DIR REF_DIR [cpu\|metal] [f16\|f32]`; `t5` also runs the tokenizer cases from `ref.json` |
| `vision/VisionDump` | `examples/vision_dump.rs` | `vision_dump MMPROJ_GGUF IMAGE OUT_PREFIX [THREADS]`; backend from `JLLM_VISION_BACKEND` (`cpu` default, `metal`/`auto` honored), `JLLM_VISION_NO_METAL=true` forces CPU. Writes one f32 file per chunk plus `.pix.f32`; Qwen3-VL chunks interleave main and deepstack rows per token |
| `AudioTranscribeDir` | `examples/audio_transcribe_dir.rs` | `audio_transcribe_dir WHISPER_DIR CLIPS_DIR OUT_JSON [cpu\|metal\|auto] [LANG]`; used by `audio-accuracy.py --rust` |
| `AudioBench` | existing `examples/audio_bench.rs` example (unchanged) | `audio_bench stt ...`; the audio script runs the CPU tiny case |
| `VisionTest` mock/CPU checks | `tests/vision_v2_v3.rs` (existing) + `tests/media_parity.rs` (new real-CPU cases) | the new file fills the blob-oracle checks that require `CpuModel`; both skip nothing, all tiny fixtures are committed |
| `AudioTest`, `DiffusionTest`, `VideoTest`, `WhisperCpu`, `Transcriber` | existing `tests/audio*.rs`, `audio_speech.rs`, `whisper_cpu.rs`, `transcriber.rs`, `diffusion.rs`, `diffusion_d4.rs`, `video.rs`, `wan.rs` | all run inside `cargo test -p jllm-media` |
| `scripts/audio-accuracy.py` | `scripts/audio-accuracy.py --rust` | same downloads/clips/WER calculation; `--rust` selects the Rust example and `JLLM_AUDIO_TRANSCRIBE` |
| `scripts/vision-llamacpp-check.cpp`, `scripts/gguf-tokenizer-check.sh` | `scripts/media-arch-check.sh` (detection/skips and committed tokenizer verify), `vision_dump` | llama.cpp comparisons need the external build/models; the committed Java/llama.cpp fixtures are always checked |

## 40.6 Rust differences and boundaries

* **CLI boundary (CL1).** There is no `jllm media-compare` subcommand yet, and `jllm image` / `jllm video` still wait
  for CL1 wiring in this tree. The harness invokes the crate examples and `xtask` directly. When CL1 exposes media
  commands, the scripts can point at `target/release/jllm` without changing the reference formats.
* **Environment shims for Java system properties.** `-Dcompare.tol` / `-Dcompare.quiet` become
  `JLLM_COMPARE_TOL` / `JLLM_COMPARE_QUIET`; `JLLM_VISION_BACKEND` and `JLLM_VISION_NO_METAL` select the projector
  encoder; `JLLM_AUDIO_TRANSCRIBE` overrides the Rust example path for `audio-accuracy.py --rust`. `JLLM_WAN_DIR`
  points at a real Wan 2.1 Diffusers folder for `ref-wan-realtok`; `JLLM_VISION_MODELS` points at real llama.cpp
  vision inputs.
* **Real CPU vision tests use synthetic weights.** The committed tiny vision GGUFs carry the embedding table and
  tokenizer metadata, not the transformer layers. `media_parity.rs` creates random Q8_0 weights for the parsed
  architecture (the Rust counterpart of `VisionTest.writeText`), so the tests exercise `CpuModel` paths (real
  attention, M-RoPE, bidirectional spans, deepstack) without shipping a model checkpoint. They prove dispatch and
  agreement between code paths, not a real model's language output.
* **D7 Metal assertions.** The old tests expected `Devices::open("metal", "f32", false)` to be
  `Unsupported(... WP D7)`. With D7 merged, `Devices::open("metal")` returns a working Metal backend when available and
  the documented `the Metal backend is not available on this machine` error otherwise; the tests now accept either
  and the comparison scripts run the committed cases on CPU (Metal f16 comparisons already live in
  `tests/diffusion.rs` and `tests/vision_metal.rs`).
* **`vision_dump` output format.** Java's `VisionDump` writes chunk embeddings; the Rust example also writes the
  preprocessed pixels (`<prefix>.<chunk>.pix.f32`) and uses `JLLM_VISION_BACKEND` / `JLLM_VISION_NO_METAL` in place of
  JVM properties. The interleaving of Qwen3-VL main and deepstack rows is for a single-file comparison; the committed
  Java oracle keeps them in separate files and the harness un-interleaves them for comparison.
* **Audio example resolution.** `audio_transcribe_dir` loads the model with `WhisperModel::load` and the default
  opts; `audio-accuracy.py --rust` builds the example automatically if `rust/target/release/examples/audio_transcribe_dir`
  is missing (by running `cargo build --release`), or uses `JLLM_AUDIO_TRANSCRIBE`.

## 40.7 What is left undone or uncertain

* **Live external runs are skipped on this machine.** Diffusers/transformers live reference generation, whisper.cpp
  transcription/WER, the real Wan tokenizer, WavTokenizer codec and the llama.cpp vision comparison were not
  executed here because their executables/headers/models are not installed. The harness detects each and prints a
  clear `SKIP`; when those inputs are supplied, the corresponding command path is wired but has not been re-run in
  this environment.
* **WER parity is unmeasured.** `audio-accuracy.py --rust` is wired to the Rust transcriber example, but without
  transformers or LibriSpeech clips no WER number was produced; the committed tiny-whisper logits/transcripts are the
  measured audio evidence here.
* **Real-model media parity.** All metrics above use the committed tiny random checkpoints (`tiny-sd`, `tiny-sdxl`,
  `tiny-inpaint`, `tiny-wan`, `tiny-vl`, `tiny-q3vl`, `tiny-whisper`); no large diffusers/Wan/Whisper model was run on
  this machine.
* **CLI wiring.** The comparison programs are examples, not `jllm` subcommands; once CL1 wires `jllm image` /
  `jllm video` / `jllm transcribe`, a follow-up can add `JLLM_BIN` mode to the scripts if the reference scripts need
  to drive the binary instead of the examples.
* **Metal on CI.** The comparison scripts run the committed CPU cases; Metal emulator/GPU checks are covered by the
  existing `diffusion.rs` / `vision_metal.rs` / `whisper_metal.rs` cargo tests, which skip when the emulator library or
  GPU is absent (one `whisper_metal` test is `#[ignore]`d as noted by its own test).
