# 31 The `jllm` command line: `Main`, the launcher and the ten subcommands

This chapter covers work package **CL1** of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages): the
Rust `jllm` binary in `crates/jllm-cli`, replacing the Java `Main.java` and the `./jllm` shell launcher. The settings
layer underneath is [01 Base crate](01-base-json-settings.md), the loader is [20 Loader and budget](20-loader-and-budget.md),
the server is [18 API server](18-api-server.md), the engine and slots are [14 Engine](14-engine.md), the audio command
glue is [22 Audio](22-audio-transcriber-tts.md), the picture and video front ends are [24 Vision](24-vision.md) and
[25 Diffusion](25-diffusion.md). The Java behaviour is explained in
[docs/10 §10.10–10.11](../../docs/10-engine-and-server.md#1010-configuration),
[docs/28](../../docs/28-best-settings.md) (the recommended commands), and the command sections of
[docs/21 §21.11](../../docs/21-audio.md) and [docs/22 §22.12](../../docs/22-image-generation.md),
[docs/23 §23.9](../../docs/23-video-generation.md).

Contents: [31.1 In plain words](#311-in-plain-words) · [31.2 The command map and dispatch](#312-the-command-map-and-dispatch) ·
[31.3 Settings, flags and exit codes](#313-settings-flags-and-exit-codes) · [31.4 Text commands: run, chat, bench](#314-text-commands-run-chat-bench) ·
[31.5 Serve: HTTP, slots and media routes](#315-serve-http-slots-and-media-routes) · [31.6 The media commands](#316-the-media-commands) ·
[31.7 A worked invocation](#317-a-worked-invocation) · [31.8 Mapping from Java and the launcher](#318-mapping-from-java-and-the-launcher) ·
[31.9 Differences from Java and why](#319-differences-from-java-and-why) · [31.10 How it is checked](#3110-how-it-is-checked) ·
[31.11 What is left undone or uncertain](#3111-what-is-left-undone-or-uncertain)

---

## 31.1 In plain words

🧸 The Java program was a **switchboard** with one operator. The `./jllm` shell script started a JVM with the right
heap and direct-memory limits, compiled the code if needed, loaded the native libraries and called
`org.robomiri.jllm.Main` with the words you typed. `Main` read the command (`run`, `serve`, `config`, ...), let
`Settings` combine the bundled defaults, a properties file and `--key value` flags, checked every setting, built the
model loader and called one of ten methods.

In Rust the shell script disappears: the `jllm` executable is already compiled and native. The operator is still the
same switchboard, now split into small modules:

| Rust file | What it is |
|---|---|
| `crates/jllm-cli/src/main.rs` | process entry: collect arguments and return the exit status |
| `crates/jllm-cli/src/cli.rs` | the Java `Main.usage()` text byte for byte, `Settings` loading/validation, `config`, exit-code mapping, dispatch to the ten commands |
| `crates/jllm-cli/src/fmt.rs` | Java-compatible `%.Nf` statistics formatting and `BufferedReader.readLine` line endings |
| `crates/jllm-cli/src/text.rs` | `run` (with the `--image` path), `chat` REPL and `bench` |
| `crates/jllm-cli/src/serve.rs` | `serve`: `ModelLoader::load_slots`, extra engines, `SlotPool`, `ApiServer`, audio routes, startup lines and cleanup |
| `crates/jllm-cli/src/media.rs` | `download` (media branches), `image`, `video`, `transcribe`, `speak` |

The switchboard does not contain a second copy of the engine. Every model, tokenizer, chat template, HTTP connection,
audio disk decoder and OuteTTS/Whisper network is the crate already described in the other chapters. The CLI only
checks the command line, loads the settings, calls those pieces in Java's order, prints the same lines and turns
errors into the same process exit codes.

## 31.2 The command map and dispatch

📐 `main.rs` calls `cli::run(args)`. With no arguments, `-h` or `--help`, it prints `USAGE` to **stderr** and exits 0,
exact byte-for-byte with `Main.usage()`. Otherwise the first argument is the command. `Settings::load(args)` layers the
bundled `jllm.properties`, then `--config <file>` / `$JLLM_CONFIG` / `./jllm.properties`, then command-line flags
([01 Base crate](01-base-json-settings.md)); `validate_all()` runs before any weights are touched and errors print to
stderr with exit status 2 for bad arguments/settings, 1 for I/O or runtime failures.

The ten commands of Java `Main` and what each does:

| command | Java entry point | Rust path and main calls |
|---|---|---|
| `config` | `s.describe()` | prints the effective settings and each value's source (`Settings::describe`); no model, no Hub |
| `download` | `ModelLoader.download` (or `ImageModels.resolve` / `VideoModels.resolveAdapter` when a media model is set) | `ModelLoader::download` for text/GGUF; image and video branches return the named WP D4 / D6 boundary |
| `chat` | `Main.chat(load(...), s)` | interactive REPL over `Engine::render_chat` and `Engine::generate`, `/clear`, `/quit` |
| `run` | `Main.run(load(...), s)` | one chat-templated (or `--raw`) completion streamed to stdout, stats to stderr; `--image` uses `MediaChat` |
| `serve` | `Main.serve(load(slots), model, s, hub)` | `ModelLoader::load_slots`, `ModelLoader::extra_engine`, `SlotPool`, `ApiServer::on_slots`, optional `AudioRoutes` |
| `image` | `Main.image(s, hub)` → `ImageCli.run` | usage check, then the clear WP D4 boundary (the D4 pipeline is not in this tree) |
| `video` | `Main.video(s, hub)` → `VideoCli.run` | usage check, `video.enabled` check, then the clear WP D6 boundary |
| `transcribe` | `AudioCli.transcribe` | `jllm_media::audio::audio_cli::transcribe` (A3/A4/A5) |
| `speak` | `AudioCli.speak` | `jllm_media::audio::audio_cli::speak` (A4/A5) |
| `bench` | `Main.bench(load(...), s)` | `bench.prompt-repeat` repeated sentences, warm-up, per-round prefix eviction, printed prefill/decode rates |

The switchboard:

```
args
 │
 ├─ empty / -h / --help ───────────────► USAGE to stderr, exit 0
 │
 ├─ cmd = args[0]
 ├─ Settings::load(args).validate_all() ──► error to stderr, exit 2 (settings) / 1 (I/O)
 ├─ ModelLoader::hub(&s) ────────────────► hub.endpoint/token/timeout
 │
 └─ dispatch(cmd, &s, &hub, s.model.repo)
       ├─ "config"    → print!(s.describe())
       ├─ "download"  → ModelLoader::download / clear D4-D6 boundary
       ├─ "chat"      → load(1 slot) → REPL
       ├─ "run"       → load(1 slot) → template or raw → generate → stats
       ├─ "serve"     → load_slots(n) → extra engines → SlotPool → ApiServer → serve
       ├─ "image"     → usage / D4 boundary
       ├─ "video"     → usage / video.enabled / D6 boundary
       ├─ "transcribe"→ AudioCli::transcribe
       ├─ "speak"     → AudioCli::speak
       ├─ "bench"     → load(1 slot) → warm-up → rounds
       └─ default     → "unknown command: <cmd>" + USAGE, exit 2
```

`config` is deliberately before any model work; `download` never loads weights; all other text commands load one
`Loaded` model (except `serve` with `--model none`, which serves media/audio routes only). `ModelLoader::hub` reads
`hub.timeout-ms` and `hub.endpoint`/`hub.token`; invalid settings there fail with exit 1 after validation.

## 31.3 Settings, flags and exit codes

📐 The flag parser is the Java-compatible `jllm-base::Settings`, not a new hand-written one. All three layers and all
aliases work unchanged:

```
bundled <crate>/src/main/resources/jllm.properties    (every key and default)
        overridden by
--config FILE, else $JLLM_CONFIG, else ./jllm.properties
        overridden by
--key value / --key=value, short aliases (--model, --dir, --quant, --backend, --ctx,
--batch, --threads, --temp, --top-k, --top-p, --min-p, --rep-penalty, --seed,
--max-tokens, --speculative, --draft-model, --draft-tokens, --think, --system,
--host, --port, ...)
```

A boolean flag stands alone (`--think` = true), takes a literal (`--think false`), and never swallows a non-boolean
argument; stray positionals and unknown keys are Java's errors. A few keys are per-command inputs read through
`cli(s, key)`: `prompt`, `raw`, `config`, `audio`, `language`, `translate`, `format`, `words`, `voice`, `speed`, `out`,
`image`. They are still validated by `Settings` (unknown key / bad text), then read only by the command that uses them.

**Exit codes** follow `Main` and the launcher:

| condition | Java | Rust |
|---|---|---|
| `--help`, no arguments, `config` success | 0 | 0 |
| unknown command | 2 after message + usage | 2 after message + usage |
| `Settings` / `Settings.validate()` `IllegalArgumentException` (unknown option, stray arg, bad typed value) | message to stderr, 2 | message to stderr, 2 |
| `HuggingFaceHub.GgufSelectionException` (missing GGUF, no/multiple file match) | message to stderr, 2 | message to stderr, 2 (detected through `GgufSelectionError`) |
| bad media command usage (`image` without `--image.model`, `video` without `--video-model`, `video.enabled=false`) | message, 2 | message, 2 |
| `speak` without `--prompt`, `transcribe` without `--audio`, unparsable `--speed` | `IllegalArgumentException` message, exit 2 | same message, exit 2 |
| missing `--config` file / other I/O or unexpected runtime error | JVM exits 1 (uncaught exception or IOException) | message to stderr, 1 |
| unsupported unported package (WP D4/D6 boundary, WP C5 paged CPU cache, WP X3 metal, etc.) | Java runs it when present | clear `unsupported: ...` message naming the package, 1 |

The launcher's JVM-only knobs are gone: `JLLM_XMX`, `JLLM_DIRECT_MEMORY`, `JAVA_OPTS`, `JLLM_NO_BUILD`, `JLLM_CPU_NATIVE`
and `scripts/jvm-memory.sh` do not apply to the native binary. The Rust code uses process memory directly and
`ContextBudget` reads physical memory (chapter 20); the environment names used by the ported engine modules remain
(`JLLM_CPU_DETERMINISTIC`, `JLLM_METAL_AUTO_BATCH`, `JLLM_ENGINE_*`, `JLLM_VISION_DEBUG`, etc.).

## 31.4 Text commands: run, chat, bench

📐 `run` follows `Main.run` line for line:

```
loaded = ModelLoader::load(s, hub, model)
text   = s["prompt"] if present else "Hello"
if --image present:
    decode comma-separated files with ImageDecoder::decode_with_limit(max = vision.max-image-pixels)
    "-" or blank entries skip; prepend U+FFFC marks, append strip_marks(text)
    mp = MediaChat.render(engine, [user(content)], chat.thinking, images)
    generate_media(mp, sampling, debugging? logprobs : NONE, 1, PrintSink)
else:
    prompt = raw ? tokenizer.encode(text) : engine.render_chat([user(text)], chat.thinking)
    generate(prompt, sampling, PrintSink) — stdout, flush each piece
stdout println
stderr: stats line + ", finish=" + finish_reason
```

The statistics line is `fmt::stats_line`: `prompt tok (cached), prefill N ms, generated in N ms = N tok/s`, plus the
speculation suffix when `drafted_tokens > 0`; `%.0f`/`%.1f` use `jllm_metal::java::fixed` (Java HALF_UP formatting).
The image branch prints `N image(s) -> N prompt tokens, 0 ms to encode (0 new)` while the loader still refuses an
attached projector (see §31.11) and the debug (`JLLM_VISION_DEBUG=true`, Java `-Djllm.vision.debug`) prompt / top-5 /
token listing uses the same text.

`chat` reads stdin with Java `readLine` semantics (`\n`, `\r`, `\r\n`), prints `\n> `, handles `/quit`, `/clear`, blank
lines, keeps `chat.system` as the first system message, renders with `chat.thinking`, streams the answer, prints
`[stats]` to stderr and appends the assistant's text to history. `bench` repeats
the sentence `The quick brown fox jumps over the lazy dog. ` `bench.prompt-repeat` times, renders it as a user message, uses
`bench.max-tokens`, runs one warm-up, then each round evicts the prefix cache with a one-token `warm i` request and
prints `prefill N tok in N ms (N tok/s), decode N tok in N ms (N tok/s)`.

Speculation is wired through `ModelLoader`: the bundled default `engine.speculative=ngram` enables
`Speculator` on the CPU engine and prints `Speculative decoding: ngram, up to 16 tokens per pass`; `draft` loads the
configured draft model (same tokenizer check), `mtp` uses the model's own head when present, and `off` leaves the plain
loop. The `Engine` and sampler already guarantee greedy/sampled output equality with plain decoding (chapter 19).

## 31.5 Serve: HTTP, slots and media routes

📐 `serve` mirrors `Main.serve` in order:

1. `imageSource = image.model`, `videoSource = video.enabled ? video.model : null`.
2. If `model == "none"` and neither media source exists: error `--model none needs --image.model or --video.model`
   (IllegalArgumentException, exit 2).
3. Read `server.port`, `server.host`, `AudioSettings::of(s)`, `server.read-timeout-ms`, `write-timeout-ms`,
   `max-connections`, `server.cors-origin`. `max-body-bytes` is raised to `audio.max-upload-bytes` when audio is on and
   to 64 MiB when video is on; `HttpServer::Options::new` validates them with Java's messages.
4. `ApiServer::Options` gets `sampling()`, `chat.thinking`, `engine.max-prompt-bytes`, `server.request-timeout-ms` and
   the HTTP options.
5. A text model (`model != none`) is loaded with `ModelLoader::load_slots(s, hub, model, server.slots)`; if `slots > 1`,
   `server.slots - 1` more engines are created by `ModelLoader::extra_engine`. A `SlotPool` is built with the slots, the
   mixed config when `ModelLoader::mixed_wanted` says so, and `enable_paged_housekeeping(server.kv-idle-release-seconds)`.
   With `slots > 1` the Java startup line is printed:
   `Slots: N engines on the shared weights, context C each, paged KV cache shared through its prefix tree|own KV caches, mixed scheduler (one queue, mixed passes)|decode steps batched across slots|decoding one slot at a time`.
6. Media models: image and video pipeline loading belong to WP D4 / D6 and are not in this tree; if configured, the
   command returns a clear `unsupported: ... WP D4/D6` error before accepting connections (nothing is stubbed).
7. `ApiServer::on_slots` binds `host:port`; image limits are set from `vision.max-image-bytes`,
   `vision.max-image-pixels`, `vision.allow-private-urls`.
8. When `audio.stt-model` / `audio.tts-model` is set, each repository is loaded in order (download via
   `ModelLoader::download` when `config.json` is absent, detect Whisper / OuteTTS, build the server's `WhisperModel` or
   OuteTTS speech adapter, print `Audio model <description>`), and `AudioRoutes` (plus `/api/audio/models`) is attached.
9. Print
   `Listening on http://<host>:<port>  (chat UI at /, API at /v1/chat/completions)`, then `server.serve()` blocks until
   the process is stopped; cleanup closes the server, stops the pool, closes extra engines and the first engine.

`run`/`chat`/`bench` own the loaded engine; `serve` moves the shared engine out of `Loaded` with `Loaded::into_engine`
(so dropping the loader handle cannot close a slot the pool still uses). The `ApiServer` handler and media route
details are in [18 API server](18-api-server.md); `SlotPool`, `Admission`, `Priority` in [14 Engine](14-engine.md).

## 31.6 The media commands

📐 **download.** With `image.model` or `video.model` set, Java calls the image/video model resolvers. Those resolvers
(`ImageModels`, `DiffusersRepo`, `VideoModels`) are WP D4 / D6 and are not in this tree; the Rust command returns an
`unsupported` error naming the package. Without a media source it calls `ModelLoader::download(s, hub, model)`, which
handles a local GGUF, a GGUF repository with file/quant selection, or a safetensors repository (the same function the
Java command calls).

**image.** Missing `image.model` prints the exact Java usage line to stderr and exits 2. Otherwise `ImageCli` /
`ImageModels` / `ImagePipeline` / `Imaging` (all D4) are not ported, so the command reports
`unsupported: image generation for '<source>' (... — WP D4) is not available in this build` and exits 1. The lower
diffusion layers merged here (`CpuOps`, `ClipText`, `ClipTokenizer`, `Umt5Encoder`, `Scheduler`, `UNet`, `Vae`, `Rng`,
`WavTokenizer`/audio decoder) are not a complete `ImagePipeline`, so pretending with a fake pipeline would be wrong.

**video.** Missing `video.model` prints Java's usage and exits 2; `video.enabled=false` prints
`video generation is switched off (video.enabled=false)` and exits 2. Otherwise the AnimateDiff / Wan pipeline
(`VideoModels`, `VideoPipeline`, `VideoEncoder`, `VideoCli`) belongs to WP D6 and the command returns the named
unsupported error.

**transcribe.** `Main` passes `AudioCli.transcribe(s, hub, model, --audio, --language, --translate == "true",
--format (default "text"), --words == "true")`. The Rust command calls `jllm_media::audio::audio_cli::transcribe` and
gets the A3/A4/A5 implementation: local checkpoint lookup under `model.dir/<repo with / -> _>` (or
`ModelLoader::download` when missing), model detection, `AudioDecoder::decode16k` (WAV/AIFF/AU or ffmpeg), Whisper
transcription with `audio.stt.fallback` / `condition-on-previous` defaults, one of `text/json/srt/vtt/verbose_json`
to stdout and the timing line `[<backend>: N s of audio in N s, real-time factor N, language xx]` to stderr. Missing
`--audio` fails with Java's `transcribe needs --audio <file>` before any model is loaded.

**speak.** `Main` parses `--speed` with `Double.parseDouble` (default 1.0) and passes prompt, voice, speed and out.
The Rust command calls `audio_cli::speak`; missing/blank `--prompt` fails with `speak needs --prompt "text"` and a bad
speed with `For input string: "<v>"` (both exit 2). `AudioCli.load` now uses `ModelLoader::download`, and
`jllm-media`'s `OuteTts::load` is wired to `ModelLoader::load` plus `WavTokenizerDecoder` from
`audio.codec-repo`/`audio.codec-file` (the previous stub returned "WP L1 not ported"); `Speech::synthesize_long` applies
the A4 WSOLA `time_stretch` and writes a 16-bit WAV at the model's sample rate. The server's `/v1/audio/speech` path
also uses `time_stretch` now instead of the old WP A4 "speed adjustment" error.

**serve audio models.** `serve.rs` loads `audio.stt-model` and `audio.tts-model` through the same `ModelLoader::download`
order and registers adapters over the media `WhisperModel` / `OuteTts` in the server's `AudioModels`. Whisper's
`audio.backend=metal` still fails with A6's clear "Metal backend is not available"; `auto`/`cpu` use `WhisperCpu`.

## 31.7 A worked invocation

Using the committed 633 KB tiny Qwen2 fixture (`rust/fixtures/cli/tiny-qwen2`; vocab 258, byte-level tokenizer, random
weights, converted once to `jllm-q4_0.bin` in a temporary directory in the tests):

```sh
$ cargo run -p jllm-cli -- run \
    --dir fixtures/cli --model tiny-qwen2 \
    --backend cpu --ctx 128 --batch 16 --temp 0 --max-tokens 3 --prompt hi --raw
```

The first run prints to stderr:

```
Model: Qwen2ForCausalLM dim=64 ffn=96 layers=4 heads=2/1 headDim=32 vocab=258 theta=1000000 bias window=6@2
Converting to Q4_0: ... Converted Qwen2ForCausalLM to Q4_0 in 0s (1 MB) -> <temp>/tiny-qwen2/jllm-q4_0.bin
Mapped Qwen2ForCausalLM weights (Q4_0, 1 MB) in 0.00s
Backend: cpu (neon-dotprod, int8 activations, ... threads), ctx=128, batch=16, kv=f32
Speculative decoding: ngram, up to 16 tokens per pass
```

to stdout the three decoded argmax tokens (the random weights give arbitrary bytes), and finally the Java-format
statistics line:

```
2 prompt tok (0 cached), prefill 2 ms, 3 generated in 1 ms = ... tok/s, finish=length
```

A second run skips the conversion and prints `Mapped ...` directly. `chat` with the same model prints
`Type a message, /clear to reset, /quit to exit.`, prompts `\n> `, answers and prints `[2 prompt tok ...]` on stderr;
`bench --ctx 256 --bench.max-tokens 2 --bench.rounds 1 --bench.prompt-repeat 1` prints one
`prefill 142 tok in ... ms (... tok/s), decode 2 tok in ... ms (... tok/s)` line. `serve --port 18099` prints
`Listening on http://127.0.0.1:18099  (chat UI at /, API at /v1/chat/completions)`; `GET /health` answers
`{"status":"ok","model":"tiny-qwen2","slots":1,"busy_slots":0,"queued":0}` and `POST /v1/chat/completions` uses the
same tiny model. `transcribe --dir ../src/test/resources/audio --model tiny-whisper --audio fixtures/server/media/tiny.wav
--format text --audio.backend cpu --audio.ffmpeg off` transcribes with the Java test's tiny Whisper checkpoint and
prints the timing line to stderr.

## 31.8 Mapping from Java and the launcher

| Java / shell | Rust | Notes |
|---|---|---|
| `./jllm` launcher | `crates/jllm-cli/src/main.rs` (`[[bin]] name = "jllm"`) | no Maven/JVM/`JAVA_OPTS`/heap or direct-memory flags; native binary |
| `scripts/jvm-memory.sh` | — | JVM heap / `-XX:MaxDirectMemorySize` are meaningless here; `ContextBudget` reads physical memory |
| `Main.main` | `cli::run` | same 10 commands, same help, validation before load, exit codes |
| `Main.usage` | `cli::USAGE` | byte-equal to the Java text block (checked in tests) |
| `Main.cli(Settings, key)` | `cli::cli(s, key)` | same per-command optional flags |
| `Main.run` / `Main.runWithImages` | `text::run` / `run_with_images` | `MediaChat.render`, `Engine::generate_media`, formatting |
| `Main.chat` | `text::chat` | Java `readLine` and `trim` semantics |
| `Main.bench` | `text::bench` | same prompt, warm-up, eviction and printf line |
| `Main.serve` | `serve::serve` | `ApiServer::on_slots`, `SlotPool::new`, `extra_engine`, audio routes, cleanup |
| `Main.image` / `Main.video` | `media::image` / `media::video` | exact usage and switch; pipeline boundaries WP D4/D6 |
| `Main.download` media branches | `media::download` | text/GGUF through `ModelLoader::download`; media branches D4/D6 |
| `AudioCli.transcribe` / `speak` | `media::transcribe` / `speak` → `jllm_media::audio::audio_cli` | A5 glue; `AudioCli.load` uses `ModelLoader::download` |
| `Main.statsLine` | `fmt::stats_line` | same format and speculation suffix |
| `String.format("%.Nf")` | `fmt::fixed` → `jllm_metal::java::fixed` | HALF_UP of the shortest round-trip decimal, like Java |
| `BufferedReader.readLine` | `fmt::read_java_line` | `\n`, `\r`, `\r\n`, UTF-8 replacement |
| `ModelLoader.Loaded` | `loader::Loaded` | `engine_arc` / `into_engine` let the CLI share the engine without `unsafe`; `extra_engine`, draft and ngram/MTP speculation wired |
| `AudioSettings.of` / `AudioCli.load` | `jllm_media::audio::{audio_settings, audio_cli}` / `outetts::OuteTts::load` | full `audio.*` validation; OuteTTS download/stub replaced with the loader |

## 31.9 Differences from Java and why

| Java | Rust | Why |
|---|---|---|
| `./jllm` compiles with Maven, starts a JVM, sets heap/direct memory and native library paths | one native executable | Rust has no JVM; the native kernels and Metal library are built by Cargo build scripts, memory limits are OS limits |
| `Main` `catch (HuggingFaceHub.GgufSelectionException)` and lets other exceptions escape with a stack trace | `DispatchError` prints the message and maps `Error::exit_code()` (2 for `InvalidArgument`/`Json`, 1 otherwise) | same exit status without Java's stack trace noise; error texts are the crate's Java messages |
| `Main.image` exits 2 after usage, `Main.video` missing model exits 2; `video.enabled` check | same strings and codes via `DispatchError::usage` | exact compatibility |
| `System.exit(2)` inside `Main.image`/`video` | returned error goes through the single exit-status path | easier to test and no abrupt process exit inside a helper |
| `Main.serve` builds `ImageHttp`/`VideoHttp` and loads D4/D6 pipelines | returns a clear `unsupported` error naming WP D4/D6 when `image.model`/`video.model` is set | the D4/D6 packages are not merged; the server/media route code is ready but has no real pipeline to load |
| `ImageCli.run` / `VideoCli.run` | named WP D4/D6 boundary | D1–D3 operations exist but `ImagePipeline`, `Imaging`, `VideoPipeline`, `VideoEncoder` do not |
| `Engine.vision().lastEncodeMs()` in `run --image` | prints `0 ms to encode (0 new)` | `MediaVision` trait has no counters until the loader/V3 attachment is wired; the loader currently returns the clear WP V2/V3 boundary when a projector is found (C6b CPU embeddings are not merged) |
| Java `-Djllm.vision.debug` property | `JLLM_VISION_DEBUG=true` environment variable | Rust modules use environment variables for JVM properties (see chapters 07, 12, 14, 24) |
| `OuteTts.load` / `AudioCli.load` used the Java `ModelLoader` | wired to Rust `ModelLoader::load` / `ModelLoader::download`; `OuteTts::load` now really loads the codec and language model | the earlier Rust stub returned "WP L1 not ported"; L1 is merged now |
| server audio speed | `AudioRoutes` calls `jllm_media::audio::time_stretch::stretch` | A4 is merged; the old WP A4 error is gone |

## 31.10 How it is checked

`cargo test -p jllm-cli`:

* **Unit (`src/fmt.rs`) — 1 test**: Java `BufferedReader.readLine` line endings (`\n`, `\r`, `\r\n`), EOF, and
  `fixed` rounding (2.5 -> 3, 2.675 -> 2.68), `is_java_blank`.
* **Integration (`tests/cli.rs`) — 9 tests** with the binary `CARGO_BIN_EXE_jllm`:
  1. `help_unknown_command_and_exit_codes`: empty / `-h` / `--help` produce the exact Java `usage` text on stderr and
     exit 0; an unknown command prints `unknown command: bogus` + usage and exits 2.
  2. `config_prints_defaults_and_sources_like_java`: `config` output is byte-equal to the Java `Settings.describe()`
     golden `fixtures/settings/defaults.txt`; flags show `(command line)`.
  3. `settings_errors_match_java_messages_and_exit_2`: unknown option, stray argument, bad integer and missing
     `--config` file (exit 1, path in the message) match the Java texts.
  4. `download_and_media_boundaries`: missing local `.gguf` exits 2 with `no such GGUF file: ...`; `download` media
     branches name D4/D6; `image`/`video` usage exits 2; `video.enabled=false` exits 2; configured image/video models
     return the named WP D4/D6 `unsupported` error; `serve --model none` without media exits 2.
  5. `audio_command_arguments_before_loading`: `speak` missing prompt and bad speed and `transcribe` missing audio give
     Java's messages and exit 2 without a Hub request.
  6. `run_chat_and_bench_on_the_tiny_model`: copies `fixtures/cli/tiny-qwen2` to a temporary `--dir`, runs `run --raw`
     (cache written, startup lines, `2 prompt tok`, `3 generated`, `finish=length`, spec decoding line), `chat` (stdin
     script `/clear`, `/quit`, prompt marker and stats) and `bench` (prefill/decode output line).
  7. `serve_starts_and_answers_health`: starts `serve` on a free loopback port, waits for `GET /health`, checks the
     JSON fields and the exact `Listening on http://...` line plus `Backend: cpu`, kills the child.
  8. `transcribe_tiny_whisper_when_present`: runs `transcribe` with `src/test/resources/audio/tiny-whisper` and
     `fixtures/server/media/tiny.wav` when present, checks JSON output and the timing/language stderr line; prints a
     clear `SKIPPED: ...` message if the Java test resource is absent.
  9. `speak_needs_the_codec_fixture`: skips with a clear message unless the large WavTokenizer GGUF and an OuteTTS
     checkpoint are in `fixtures/cache/models` (then runs `speak` into a temporary WAV).

Additional checks run during this package: `cargo build --workspace`, `cargo clippy -p jllm-cli` (no warnings in the
CLI crate), `cargo test -p jllm-engine --test loader` (10 tests, after wiring ngram/MTP/draft speculation), and
`cargo test -p jllm-media --test audio_api` (4 tests, after `AudioCli.load` / `OuteTTS::load` wiring). The CLI tests
use the committed tiny fixture `rust/fixtures/cli/tiny-qwen2` (`config.json`, `model.safetensors` 633 KB,
`tokenizer.json` 4 KB — byte-level vocab 256 + two added chat tokens, generated by `scripts/make-tiny-model.py` with
`qwen2` and reduced widths); tests that need large models or the WavTokenizer/OuteTTS cache skip with the messages
above.

## 31.11 What is left undone or uncertain

* **Image and video commands.** `jllm image` and `jllm video` (and the image/video branches of `jllm download`) are
  blocked by WP D4 (`ImageModels`, `DiffusersRepo`, `ImagePipeline`, `Imaging`, `ImageStore`, `ImageApi`) and WP D6
  (`VideoModels`, `VideoPipeline`, `VideoEncoder`, `VideoCli`, `VideoApi`); D1–D3 operation/text/scheduler/UNet/VAE code
  is merged but there is no pipeline to drive it. The CLI returns an explicit `unsupported` error naming the package
  instead of a stub result, after the exact Java usage / switch checks.
* **`serve --image-model` / `--video-model`.** Same D4/D6 boundary: the server routes (`ImageHttp`, `VideoHttp`) and
  validation are in `jllm-server`, but no real pipeline can be loaded, so `serve` stops with the named error before
  binding the socket. `serve --model none --audio.stt-model ...` works (audio-only server) once an audio model is
  provided; `--model none` with no media/audio is Java's `IllegalArgumentException`.
* **Vision projectors.** `run --image` has the Java decode/mark/render/debug path wired to `jllm-media::vision`, but
  `ModelLoader::attach_vision` still returns the clear WP V2/V3 boundary when a projector is found and V3/C6b would be
  needed for the CPU backend to accept embeddings (`CpuModel::supports_embeds` is false); the encode-milliseconds line
  therefore prints 0 rather than the Java VisionContext counters. `vision.debug` is `JLLM_VISION_DEBUG=true`.
* **Paged / multi-slot serving on the CPU.** `ModelLoader::load_slots` with `server.slots >= 2` and
  `backend.kv-paged=auto|true` returns the clear WP C5 boundary (the paged KV slots are not wired into `CpuModel`); a
  plain flat cache with `--server.slots N --backend.kv-paged false` creates N engines via `extra_engine`, but the CPU
  model has no batched/paged pass yet so the `Slots:` line says `own KV caches, decoding one slot at a time` rather
  than the Java batched line. `engine.scheduler=mixed` returns the WP E3/C5 boundary in the loader.
* **Metal.** `--backend metal` returns WP X3's clear error; `audio.backend=metal` fails with A6's "Metal backend is not
  available"; `backend=auto` selects CPU when no Metal library is present.
* **Speak without large fixtures.** The `speak` integration check skips because the WavTokenizer GGUF and OuteTTS
  checkpoint are not committed (they live in the git-ignored cache / Hub). The Rust `OuteTts::load` path is wired to
  `ModelLoader::load` and `WavTokenizerDecoder`, and `AudioCli.speak` uses A4/A5 code already checked by
  `jllm-media` tests with the fake tone model; a real OuteTTS end-to-end run needs those fixtures.
* **Server audio Whisper / OuteTTS.** The routes are wired, and `WhisperModel` transcription works on the tiny Whisper
  fixture; Whisper on Metal (A6) and real OuteTTS synthesis need the unported/absent pieces above. The server-side
  speech path uses its own `synthesize_long` splitting (the existing SV4 route code) and now stretches speed with A4's
  `time_stretch`; it was not compared against the Java `AudioTest` tone with speed != 1 because the route tests are in
  `jllm-server` and were left unchanged.
* **JVM-only launcher features.** `JAVA_OPTS` `-Djllm.*` switches are not forwarded to Rust; equivalent environment
  variables are as documented in the chapters that own each feature (`JLLM_METAL_AUTO_BATCH`,
  `JLLM_CPU_DETERMINISTIC`, `JLLM_VISION_DEBUG`, `JLLM_ENGINE_*`, ...). `scripts/jvm-memory.sh` is not used.
* **Exact uncaught-exception stack traces.** Java prints a Java stack trace for an uncaught `IOException` or
  `RuntimeException`; the Rust binary prints only the message to stderr and exits 1 (the message text is the Java
  exception message where the crates preserve it). Hidden scripts that grep a Java stack trace would need the message
  instead.
