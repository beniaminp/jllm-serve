# 38 Release: the Rust binary, launcher, Docker image and builds

This chapter covers work package **R2** of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages):
packaging the ported command of [31 The CLI](31-cli.md) as a native executable, a host launcher, release builds for
Linux x86-64 / arm64 and macOS arm64, and a Docker image and entrypoint equivalent to the Java ones of
[docs/19](../../docs/19-docker.md). The settings it reads are in [01 Base crate](01-base-json-settings.md), the
server and routes in [18 API server](18-api-server.md), the memory planner in
[20 Loader and budget](20-loader-and-budget.md). The Java release notes are
[docs/19 §19.2–19.4](../../docs/19-docker.md#192-for-you-build-and-push) (Docker) and the release sections of
[docs/28](../../docs/28-best-settings.md).

Contents: [38.1 In plain words](#381-in-plain-words) · [38.2 Build matrix and release script](#382-build-matrix-and-release-script) ·
[38.3 The launcher `./jllm-rust`](#383-the-launcher-jllm-rust) · [38.4 The Docker image and entrypoint](#384-the-docker-image-and-entrypoint) ·
[38.5 Environment variables and argument rules](#385-environment-variables-and-argument-rules) ·
[38.6 Worked commands](#386-worked-commands) · [38.7 Mapping from Java and the Rust differences](#387-mapping-from-java-and-the-rust-differences) ·
[38.8 How it is checked](#388-how-it-is-checked) · [38.9 What is left undone or uncertain](#389-what-is-left-undone-or-uncertain)

---

## 38.1 In plain words

🧸 In Java, "release" means three moving parts: Maven builds the engine jar and the web console jar, you need a JDK
26 to run them, the `./jllm` shell script builds the class files, sets the JVM's heap and direct-memory boxes and
calls `Main`, and `Dockerfile` packs the jars and a JDK into an image. In Rust there is no JVM and no jar: `jllm` is
one native executable with the CPU kernels compiled into it (`crates/jllm-cli`, binary `jllm`). So the release pieces
become:

| piece | Java | Rust (R2) |
|---|---|---|
| build | `mvn compile` / `package` | `cargo build --release -p jllm-cli`; `scripts/rust-release.sh` adds target flags, stripping and checksums |
| host launcher | `./jllm` | `./jllm-rust` |
| container build | `Dockerfile`, `scripts/docker-build.sh` | `Dockerfile.rust`, `scripts/docker-build-rust.sh` |
| container entrypoint | `docker/entrypoint.sh` | `docker/entrypoint-rust.sh` |
| configuration | bundled `jllm.properties` / `$JLLM_CONFIG` / flags; JVM `-Djllm.*` in `JAVA_OPTS` | the same properties names and flags; Rust `JLLM_*` environment variables in place of JVM properties |
| image runtime | JDK 26, `jllm-web.jar`, native `libjllm_cpu.so` | `debian:bookworm-slim`, `/opt/jllm/jllm`, curl, ffmpeg; no JVM, no separate native library |

What the Rust image **is not yet**: the Spring web console (`jllm-web`, work packages W1–W7) is not in the Rust
tree. The Rust image runs `jllm serve`: the OpenAI-compatible HTTP API (`/v1/...`, `/health`) and the minimal
single-file chat page at `/` (the same page `WebUi.java` serves below the console). It has no console management UI,
no API-key filter (`JLLM_API_KEY` is ignored with a warning), no `JLLM_AUTOLOAD` multi-model loading, and `jllm image` /
`jllm video` / `serve --image-model` / `--video-model` still return the explicit unported WP D4 / D6 errors. Everything
about the CLI commands, settings files, model directories and `/data` volume is the same design as Java.

## 38.2 Build matrix and release script

🧸 One binary per target: the Rust build compiles the CPU kernels for the target architecture, so a Linux x86-64
image needs an x86-64 binary, a Linux arm64 image an arm64 binary, and a Mac an arm64 binary. The Metal shim is only
compiled when the target is macOS (`crates/jllm-metal/build.rs`); Linux builds are CPU-only, as a container must be.

| platform | Rust target triple | how R2 builds it | checked here (2026-12-17) |
|---|---|---|---|
| macOS arm64 (host) | `aarch64-apple-darwin` | `cargo build --release -p jllm-cli`; `scripts/rust-release.sh` | **built and checked** on the arm64 Mac (rustc 1.97.0) |
| Linux x86-64 | `x86_64-unknown-linux-gnu` | Docker build (`Dockerfile.rust`, `scripts/docker-build-rust.sh --platform linux/amd64`) or a Linux x86-64 machine / cross linker | not built here (target not installed; Docker daemon not running) |
| Linux arm64 | `aarch64-unknown-linux-gnu` | Docker build (`--platform linux/arm64`, natively on an arm64 builder) or a Linux arm64 machine / cross linker | not built here (target not installed; Docker daemon not running) |

### The `jllm` release build

From `rust/` (Rust 1.97 or newer; the workspace sets `rust-version = "1.97"` and edition 2024):

```sh
cargo build --workspace
cargo build --release --locked -p jllm-cli
target/release/jllm --help
```

The release profile in `rust/Cargo.toml` is `debug = 1`, `codegen-units = 1`, `lto = "thin"`; the required command
produces `rust/target/release/jllm` (11 MB on macOS arm64, with `debug = 1`). `scripts/rust-release.sh` builds the
same profile with `CARGO_PROFILE_RELEASE_STRIP=symbols` (unless `--no-strip`), copies the binary to the output
directory and writes a `.sha256` file:

```sh
scripts/rust-release.sh                             # host target, default out rust/target/dist/
scripts/rust-release.sh --target aarch64-apple-darwin
scripts/rust-release.sh --target x86_64-unknown-linux-gnu --out dist
scripts/rust-release.sh --all                      # all three matrix targets
scripts/rust-release.sh --no-strip --out dist --target aarch64-apple-darwin
```

Outputs: `<out>/jllm-<triple>` and `<out>/jllm-<triple>.sha256` (default `rust/target/dist`, which is git-ignored
with `target/`). On the arm64 Mac the stripped artifact is `rust/target/dist/jllm-aarch64-apple-darwin`, 9,225,760 bytes,
SHA-256 `33929efe8742ab34457ca0adb86fc0478e1c48c9d0e6a6d507c86149a7095fe7`.

`--all` does **not** pretend: it asks `rustup target list --installed` for each foreign target and skips/reports any
that is missing with a non-zero exit status. A foreign target also needs a linker/toolchain after
`rustup target add <triple>`: for example `aarch64-linux-gnu-gcc` on a Linux host, `cargo-zigbuild` / `zig cc`, or
`osxcross` for a Mac target from Linux. The source tree needs `src/main/java/org/robomiri/jllm/server/WebUi.java` at
build time because `crates/jllm-server/build.rs` extracts its text block into the binary; on macOS
`crates/jllm-metal/build.rs` also compiles `src/main/native/jllm_metal.m` with the system C compiler and links
Metal/Foundation. On Linux the build needs a C compiler, CMake, `pkg-config`, zlib headers (`zlib1g-dev`) and
`nasm` (aws-lc-sys for rustls, libz-sys for flate2's Java-exact zlib); `Dockerfile.rust` installs those in the build
stage. No Java/JDK is needed for the Rust build, only that one Java source file.

The crate version is `rust/Cargo.toml`'s `version = "0.1.0"` (`cargo metadata --no-deps --format-version 1` shows it).
Note that Java `Main` has no `--version` command, so `jllm --version` is still rejected as an unknown option with exit
status 2; use `--help` for the command list (and the Cargo version for the release artifact).

### Docker multi-platform notes

Unlike Java bytecode, the Rust binary is architecture specific: in `Dockerfile.rust` the `build` stage has no
`--platform=$BUILDPLATFORM`, so it runs on each target platform (native for the Docker builder's architecture, QEMU
emulated for the foreign platform of a `linux/amd64,linux/arm64` buildx build). The runtime stage is
`debian:bookworm-slim` on the target platform. `scripts/docker-build-rust.sh --push` uses a `docker-container` builder
named `jllm-rust`; the same `HTTP(S)_PROXY`, `EXTRA_CA_CERT` (a BuildKit secret added only to the build stage's CA
store) and `BUILDX_CREATE_OPTS` handling as `scripts/docker-build.sh` apply. See
[docs/19 §19.4](../../docs/19-docker.md#194-rust-binary-image-work-package-r2).

## 38.3 The launcher `./jllm-rust`

The Java launcher `./jllm` starts a JVM, compiles with Maven, builds native libraries and sets heap/direct-memory
options before calling `org.robomiri.jllm.Main`. The Rust launcher `./jllm-rust` (at the repository root) is much
smaller because there is nothing to configure in a JVM:

```sh
./jllm-rust --help                       # same 19-line usage as Java, on stderr, exit 0
./jllm-rust config --ctx 1024            # same settings output and sources as Java
./jllm-rust run --model <repo> --prompt "Why is the sky blue?"
./jllm-rust serve --port 8080
```

What it does:

- Takes the binary from `JLLM_BIN`, default `<repo>/rust/target/release/jllm`.
- If that binary is missing and `JLLM_NO_BUILD` is unset, runs
  `cargo build --release --locked -p jllm-cli` in `rust/` (stderr shows the build; `CARGO` overrides `cargo`). With
  `JLLM_NO_BUILD=1` it exits 1 with the build command to run. It does not rebuild an existing binary on every call;
  run `cargo build --release -p jllm-cli` (or `scripts/rust-release.sh`) after changing code.
- Passes `"$@"` through unchanged, including `-h`, `--help`, no arguments and unknown commands. The binary's usage
  text, stdout/stderr split and exit codes (0 / 1 / 2) are therefore exactly the CLI's of [31 §31.3](31-cli.md#313-settings-flags-and-exit-codes).
- Leaves the environment alone: `JLLM_CONFIG`, `JLLM_XMX`, `JLLM_DIRECT_MEMORY`, `HF_TOKEN`, `HF_ENDPOINT` and the
  other `JLLM_*` variables reach the binary as they are; the binary reads them itself.
- Does not change the working directory, so relative paths (`--dir`, `--config`, `./jllm.properties`, propagated files)
  resolve against the directory you run it from, as with `./jllm`.

`JAVA_OPTS`, `JLLM_CPU_NATIVE` and the JVM memory options are not translated: there is no JVM to receive them. `JLLM_XMX`
and `JLLM_DIRECT_MEMORY` are still meaningful to the Rust context planner (`ContextBudget` reads them so existing
`JLLM_XMX=8g ./jllm-rust ...` commands plan the same `backend.ctx=auto` budget), but they do not limit the process's RSS;
the OS/container limit does. For JVM `-Djllm.*` switches, use the `JLLM_*` environment variables documented in the
chapter owning the feature and summarized in [docs/28 §28.2](../../docs/28-best-settings.md#282-how-a-setting-reaches-the-engine)
and §38.5 below.

The container does not use `./jllm-rust`; its entrypoint calls `/opt/jllm/jllm` directly, but the argument and
environment semantics are the same.

## 38.4 The Docker image and entrypoint

### Files

| file | what it is |
|---|---|
| `Dockerfile.rust` | two-stage image: `rust:1.97-bookworm` (build) → `debian:bookworm-slim` (runtime); copies the binary, installs `ca-certificates curl ffmpeg zlib1g passwd`, creates user `jllm` (uid 10001), `/data`, `/opt/jllm` |
| `docker/entrypoint-rust.sh` | `ENTRYPOINT`: `cd /data`, inserts the container host/port defaults for `serve`, passes `--help` and other commands through, warns about ignored Java-only variables |
| `scripts/docker-build-rust.sh` | builds `jllm-serve:rust` locally, or `linux/amd64,linux/arm64` with `--push`; wraps `docker build -f Dockerfile.rust` / `docker buildx` |
| `scripts/jllm-rust` | host launcher (see §38.3) |
| `scripts/rust-release.sh` | native release builds + stripping + checksums (see §38.2) |

The Java `Dockerfile`, `docker/entrypoint.sh`, `scripts/docker-build.sh` and `docker-compose.yml` are untouched and
still build the Java web console image. The Rust image has the separate name `Dockerfile.rust` / `jllm-serve:rust`.

### Image layout

```
/opt/jllm/jllm             stripped release binary of crates/jllm-cli (cargo build --release -p jllm-cli)
/opt/jllm/entrypoint-rust.sh   entrypoint script
/data                      WORKDIR and VOLUME, owned by jllm (uid 10001)
/data/models               default model.dir=models -> <repo with '/' as '_'> downloads and converted caches
/data/jllm.properties      optional external settings file, probed by the binary when JLLM_CONFIG is unset
```

The build stage copies `rust/` and `src/main/java/org/robomiri/jllm/server/WebUi.java` (needed by
`crates/jllm-server/build.rs`; no Java build runs). The runtime installs Debian's **ffmpeg** and **curl**:
`audio.ffmpeg=auto` and `video.ffmpeg=auto` find `/usr/bin/ffmpeg` for non-WAV audio uploads, speech output formats
other than WAV/PCM, and MP4 video (this differs from the Java image, which leaves ffmpeg out per docs/19 §19.3).
`ca-certificates` is for Hub downloads; `zlib1g` matches libz-sys; `curl` serves the health check:

```
EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${JLLM_PORT:-8090}/health" >/dev/null || exit 1
USER jllm
WORKDIR /data
VOLUME ["/data"]
ENTRYPOINT ["/opt/jllm/entrypoint-rust.sh"]
```

The `/health` endpoint answers `{"status":"ok","model":"...","slots":N,"busy_slots":M,"queued":Q}` once the model is
loaded and the listener is up. The minimal chat page is at `/` (no console UI, no settings/model management, no
API-key login).

## 38.5 Environment variables and argument rules

### Environment variables in the Rust image

| variable | default | what it does |
|---|---|---|
| `JLLM_HOST` | `0.0.0.0` | host passed to `serve` by the entrypoint; a later `--host` / `--server.host` overrides it |
| `JLLM_PORT` | `8090` | port passed to `serve`; a later `--port` / `--server.port` overrides it; the healthcheck uses it too |
| `JLLM_CONFIG` | unset (then `./jllm.properties` in `/data` if it exists) | external properties file over the bundled defaults; `--config <file>` still wins; relative paths resolve in `/data` after the entrypoint `cd` |
| `JLLM_XMX` | unset (planner default 4 GiB) | `ContextBudget` flat-cache budget for `backend.ctx=auto` (parity with Java's `-Xmx`; no JVM heap cap) |
| `JLLM_DIRECT_MEMORY` | unset (physical/container memory) | `ContextBudget` paged-cache budget (`16g`, `8192m`, `default`; no JVM direct-memory cap) |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | unset | Hugging Face authentication for gated/private downloads |
| `HF_ENDPOINT` | `https://huggingface.co` | Hub endpoint/mirror override |
| `JLLM_API_KEY` | unset | **not supported yet**: entrypoint warns and ignores it; the Rust server has no key filter |
| `JLLM_AUTOLOAD` | unset | **not supported yet**: entrypoint warns and ignores it; pass `--model <repo>` or set `model.repo` |
| `JLLM_HEAP_PERCENT`, `JLLM_XMN` | — | Java-image variables, no effect on the Rust binary |
| `JAVA_OPTS`, `JLLM_CPU_NATIVE` | — | Java launcher variables, no effect on the native binary |
| `JLLM_DATA_DIR`, `JLLM_BIN` | `/data`, `/opt/jllm/jllm` | entrypoint overrides used by local tests; normally unset in the image |

Other Rust engine switches are read directly from the environment (they have no `properties` key or JVM flag):
`JLLM_CPU_FASTMATH`, `JLLM_CPU_DETERMINISTIC`, `JLLM_GGUF_REQUANTIZE`, `JLLM_CTX_SHARE`, `JLLM_METAL_AUTO_BATCH`,
`JLLM_METAL_LIB`, `JLLM_METAL_EMULATOR`, `JLLM_VISION_DEBUG`, `JLLM_KV_Q4_ROTATE`, `JLLM_ENGINE_SPEC_DEBUG`,
`JLLM_ENGINE_ADAPTIVE_NGRAM`, `JLLM_AUDIO_TRACE`, `JLLM_WAN_TRACE`. The complete list and their Java
`-Djllm.*` counterparts are in the chapters that own each feature and summarized in
[docs/28 §28.2](../../docs/28-best-settings.md#282-how-a-setting-reaches-the-engine).

### Entrypoint argument rules (`docker/entrypoint-rust.sh`)

```sh
docker run --rm jllm-serve:rust                       # serve on 0.0.0.0:8090 (JLLM_HOST/JLLM_PORT)
docker run --rm jllm-serve:rust --help                # exec jllm --help: usage on stderr, exit 0
docker run --rm jllm-serve:rust config --ctx 1024     # exec jllm config --ctx 1024 unchanged
docker run --rm jllm-serve:rust serve --port 9000     # jllm serve --host 0.0.0.0 --port 8090 --port 9000 (last wins)
docker run --rm jllm-serve:rust --server.port=9000    # Java-image style: jllm serve --host 0.0.0.0 --port 8090 --server.port=9000
docker run --rm jllm-serve:rust bogus                 # exec jllm bogus: unknown command, exit 2
```

The cases in order:

1. No arguments: `exec "$BIN" serve --host "$HOST" --port "$PORT"` after `cd "$DATA_DIR"` (default `/data`).
2. `-h` or `--help` as the first argument: `exec "$BIN" "$@"` unchanged (no warnings, no server, exit 0).
3. `serve` as the first argument: `exec "$BIN" serve --host "$HOST" --port "$PORT" "$@"` with the first word shifted
   off; the settings parser keeps the last value for a repeated key, so `serve --port 9000` binds 9000.
4. Any other known command (`download`, `chat`, `run`, `image`, `video`, `transcribe`, `speak`, `bench`, `config`):
   `exec "$BIN" "$@"` unchanged.
5. First argument starts with `-` (Java-image style flags after the image name): treated as `serve` options with the
   container defaults in front (`--server.port=9000` overrides `--port 8090` by last-wins).
6. Anything else (unknown command word): passed through unchanged so the binary prints `unknown command: ...
   usage: ...` and exits 2.

`JLLM_API_KEY` and `JLLM_AUTOLOAD` warnings are printed to stderr only in the serve paths (1, 3, 5), not for `--help`
or other commands. Relative `JLLM_CONFIG` resolves under `/data` because the entrypoint changes to `/data` first;
the binary itself uses `JLLM_CONFIG` exactly as in [01 §01](01-base-json-settings.md) and [31 §31.3](31-cli.md#313-settings-flags-and-exit-codes).

## 38.6 Worked commands

Native host (macOS arm64, in this repository):

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cd rust
cargo build --workspace
cargo build --release -p jllm-cli
target/release/jllm --help                     # usage on stderr, exit 0
target/release/jllm config                     # byte-equal to fixtures/settings/defaults.txt
cd ..
./jllm-rust --help                             # same output through the launcher
./jllm-rust config --ctx 1024 --server.port 9000
JLLM_CONFIG=my.properties ./jllm-rust config   # server.port from my.properties, source shown

# release artifact (stripped, checksummed) in rust/target/dist/
scripts/rust-release.sh --target aarch64-apple-darwin
rust/target/dist/jllm-aarch64-apple-darwin --help
```

Tiny model smoke test without a large download (uses the committed 633 KB Qwen2 fixture; the first run converts it to
the Q4_0 cache in a temporary directory):

```sh
tmp=$(mktemp -d)
mkdir -p "$tmp/models/tiny-qwen2"
cp rust/fixtures/cli/tiny-qwen2/{config.json,model.safetensors,tokenizer.json} "$tmp/models/tiny-qwen2/"
rust/target/release/jllm run --dir "$tmp/models" --model tiny-qwen2 \
    --backend cpu --ctx 128 --batch 16 --temp 0 --max-tokens 3 --prompt hi --raw
```

It prints `Model: Qwen2ForCausalLM ...`, `Backend: cpu (neon-dotprod, int8 activations, fastmath, N threads)...`,
`2 prompt tok (0 cached), ... 3 generated in ... finish=length` and writes `$tmp/models/tiny-qwen2/jllm-q4_0.bin`.

Docker (when a daemon is running):

```sh
scripts/docker-build-rust.sh                              # jllm-serve:rust for this machine
docker run -d --name jllm -p 8090:8090 -v jllm-data:/data jllm-serve:rust
docker logs jllm
curl -fsS http://127.0.0.1:8090/health
docker run --rm jllm-serve:rust --help
docker run --rm -e JLLM_CONFIG=/data/settings.properties -v "$PWD/settings.properties:/data/settings.properties:ro" jllm-serve:rust
docker run --rm -e JLLM_XMX=8g -e JLLM_DIRECT_MEMORY=16g -m 8g jllm-serve:rust
scripts/docker-build-rust.sh -t <you>/jllm-serve:1.0-rust --push   # linux/amd64 + linux/arm64
```

## 38.7 Mapping from Java and the Rust differences

| Java / Docker | Rust (R2) | why |
|---|---|---|
| `./jllm` (Maven compile, JVM, heap/direct-memory flags, native library paths) | `./jllm-rust` (one native executable; builds only when missing) | no JVM; CPU kernels and macOS Metal shim are compiled by Cargo, and memory is ordinary process memory |
| `Main.usage()` / `jllm` exit codes | same text and exit codes in `crates/jllm-cli`; launcher and entrypoint pass arguments unchanged | the binary is the CLI of chapter 31 |
| `JAVA_OPTS` with `-Djllm.*` | `JLLM_*` environment variables (for example `JLLM_GGUF_REQUANTIZE`, `JLLM_CPU_FASTMATH`, `JLLM_CTX_SHARE`, `JLLM_METAL_AUTO_BATCH`, `JLLM_VISION_DEBUG`) | Rust modules read environment variables instead of JVM system properties |
| `JLLM_XMX` / `JLLM_DIRECT_MEMORY` set JVM `-Xmx` / `-XX:MaxDirectMemorySize` | read by `ContextBudget` as `backend.ctx=auto` budgets only; no process cap | no managed heap or direct-memory arena; OS/cgroup limits are real |
| `Dockerfile` (Maven + JDK 26 + `jllm-web.jar` + `libjllm_cpu.so`) | `Dockerfile.rust` (`rust:1.97-bookworm` build → `debian:bookworm-slim`; `/opt/jllm/jllm`) | native binary; per-target build stage because the binary is architecture specific |
| `docker/entrypoint.sh` starts Spring console on 8090 with API key/CA/heap options | `docker/entrypoint-rust.sh` starts `jllm serve` on 0.0.0.0:8090, passes `JLLM_CONFIG`, warns for ignored `JLLM_API_KEY`/`JLLM_AUTOLOAD` | Spring console (W1–W7) is not ported; the Rust binary has `serve`, no console/API-key filter |
| Java image has no ffmpeg (docs/19 §19.3) | Rust image installs Debian `ffmpeg` | the Rust audio/video code shells out to ffmpeg for non-WAV formats and MP4 (`audio.ffmpeg`, `video.ffmpeg`); the image is larger, set them `off` if unwanted |
| `scripts/docker-build.sh` defaults to `jllm-serve:latest`, builder `jllm` | `scripts/docker-build-rust.sh` defaults to `jllm-serve:rust`, `Dockerfile.rust`, builder `jllm-rust` | keep the Java paths working; clearly versioned Rust image |
| Maven bytecode built once on the build machine | Rust build stage runs per target platform (QEMU emulated for a foreign platform in buildx) | the native binary differs by architecture; document that multi-platform arm64 builds are slow under emulation |
| `Dockerfile` copies `docker/maven-proxy.sh`; JDK trust store secret | build stage appends the `extra_ca` BuildKit secret to the system CA store before apt/cargo; runtime image does not trust it | same TLS-intercepting proxy workflow, adapted to Debian/rustls/cargo |
| `jllm image` / `jllm video` run D4/D6 pipelines | Rust commands print the named WP D4 / D6 `unsupported` error and exit 1 | those pipelines are not ported yet; no stub is shipped |

## 38.8 How it is checked

Checked on 2026-12-17 on an arm64 Mac (Darwin 27.2.0, rustc/cargo 1.97.0, host `aarch64-apple-darwin`, only that
Rust target installed):

| command | result |
|---|---|
| `cd rust && cargo build --workspace` | exit 0 (after fixing a duplicate `as_any` method in `crates/jllm-kv/src/storage.rs` left by the merged base commit — see §38.9) |
| `cd rust && cargo build --release -p jllm-cli` | exit 0; `rust/target/release/jllm` 11 MB |
| `cd rust && cargo clippy -p jllm-cli -p jllm-kv` | exit 0, no warnings in either crate (only an existing C warning in `jllm_metal.m`) |
| `cd rust && cargo test -p jllm-cli` | 1 unit + 9 integration tests passed, 0 failed (`tests/cli.rs`: help, config golden, errors, boundaries, tiny run/chat/bench, serve health, transcribe skip/pass, speak skip) |
| `rust/target/release/jllm --help` | exit 0; stdout 0 bytes, stderr 19 lines = Java usage |
| `rust/target/release/jllm config` | exit 0; byte-equal to `rust/fixtures/settings/defaults.txt` |
| `rust/target/release/jllm config --ctx 1024 --server.port 9000` | shows `backend.ctx = 1024 (command line)` and `server.port = 9000 (command line)` |
| `rust/target/release/jllm run` on the tiny Qwen2 fixture | exit 0; startup `Model: ...`, `Backend: cpu (neon-dotprod, ...)`, `2 prompt tok (0 cached)`, `3 generated`, `finish=length`; writes `jllm-q4_0.bin` |
| `./jllm-rust --help` / `./jllm-rust config --ctx ...` | same output/exit codes through the launcher; lazy build path not needed because release binary existed |
| `JLLM_CONFIG=my.properties ./jllm-rust config` (in a temp dir) | `server.port = 9123 (my.properties)` |
| `scripts/rust-release.sh --target aarch64-apple-darwin` | exit 0; `rust/target/dist/jllm-aarch64-apple-darwin` 9,225,760 bytes stripped, `.sha256` written, `--help` exit 0 |
| `scripts/rust-release.sh --all` | exit 1 as expected here: reported `x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu` not installed, built only host; no foreign build claimed |
| `docker/entrypoint-rust.sh` with a fake `JLLM_BIN` | verified argument injection: no args → `serve --host 0.0.0.0 --port 8090`; `--help` → `--help`; `serve --port 9000` → `serve --host 0.0.0.0 --port 8090 --port 9000`; `--server.port=9000` → `serve --host 0.0.0.0 --port 8090 --server.port=9000`; `config --ctx 1` / `bogus` pass through; `cwd` = data dir; env `JLLM_CONFIG`, `JLLM_XMX`, `JLLM_DIRECT_MEMORY` preserved |
| `docker/entrypoint-rust.sh` with real binary, `JLLM_BIN`/`JLLM_DATA_DIR` temp | `--help` exit 0 with 19-line usage; `config --ctx 1024` exit 0 with `model.dir = models` |
| `sh -n jllm-rust docker/entrypoint-rust.sh scripts/rust-release.sh scripts/docker-build-rust.sh` | syntax ok |
| `docker info` | **failed**: daemon socket `/Users/beniaminp/.docker/run/docker.sock` not available; the Rust Docker image was **not** built or run here. Dockerfile/entrypoint/build-script syntax was checked statically only |

No Docker build was run, no Linux binaries were built, and no model requiring a large download was loaded. The Java
`Dockerfile`, `docker/entrypoint.sh`, `scripts/docker-build.sh` and `docker-compose.yml` were not changed.

## 38.9 What is left undone or uncertain

- **Pre-existing build break fixed in this worktree.** `rust/crates/jllm-kv/src/storage.rs` from the merged base commit
  declared `fn as_any(&self)` twice in the `KvStorage` trait (E0428, duplicate definition), so `cargo build
  --workspace` failed before R2 ran. R2 removed the duplicate second declaration (the first, using `std::any::Any`
  imported at the top, remains). If the coordinator's branch already has a different fix, keep that one instead.
- **Docker image not built here.** The Docker daemon was not running (`docker info` failed), so `Dockerfile.rust` and
  `scripts/docker-build-rust.sh` were not exercised by Docker. In particular the `rust:1.97-bookworm` /
  `debian:bookworm-slim` image tags, the Linux build dependencies (CMake/aws-lc-sys/libz-sys/nasm), ffmpeg against
  audio/video, and the healthcheck should be built and run on an x86-64 and an arm64 machine/CI runner first. If the
  `rust:1.97-bookworm` tag is not yet published on the registry used, pin an available 1.97 tag with
  `--build-arg RUST_VERSION=...` or change the `FROM`.
- **Linux x86-64 / arm64 binaries were not built.** Only `aarch64-apple-darwin` is installed in rustup here;
  `scripts/rust-release.sh --all` printed the missing targets and returned 1 without faking builds. Add the targets
  and cross linkers (or use a Linux builder / `Dockerfile.rust`) to produce and test them.
- **No web console in Rust (W1–W7).** The Rust image is `jllm serve` only: no Spring console UI, no model manager,
  no saved conversations, no `/api/memory`, no API-key authentication, no `JLLM_AUTOLOAD`, no MCP tools. The
  `JLLM_API_KEY` / `JLLM_AUTOLOAD` entrypoint warnings make this visible instead of silently pretending they work.
  Implementing API-key authentication (or the console) is future work outside R2.
- **Media boundaries.** `jllm image`, `jllm video` and `serve --image-model` / `--video-model` still return the WP D4 /
  D6 errors, so the Java image's console/media features beyond `serve` audio and text are not available in the Rust
  image. The Rust image does install ffmpeg for the audio routes (`/v1/audio/*`, `transcribe`, `speak`) and future
  MP4 output; `speak` end-to-end still needs the large WavTokenizer/OuteTTS fixtures as in chapter 31.
- **No `--version` command.** To stay byte-compatible with Java `Main` (and its help/exit tests), the Rust CLI still
  has no `--version`/`-V`; release scripts name artifacts by target and print the Cargo package version
  (`0.1.0` from `rust/Cargo.toml`).
- **No CI workflow was added.** The repository has no `.github/workflows` files; the build matrix and release script
  are ready for a Linux + macOS runner but not wired into CI here. `scripts/rust-release.sh --all` is the matrix
  entry point once the targets/linkers are installed.
- **Docker healthcheck on a cold first start.** The image keeps the Java image's 60 s healthcheck start period (3
  retries, 30 s interval), but `jllm serve` downloads and converts the default model before it binds the port. A
  container whose `/data` volume is empty may therefore show `starting`/`unhealthy` while the first download runs and
  become healthy once `/health` answers; pre-download with `docker run --rm -v jllm-data:/data jllm-serve:rust download`
  or raise `--start-period` on the derived Dockerfile if that matters to the orchestrator.
- **Java-only launcher knobs.** `JAVA_OPTS`, `JLLM_HEAP_PERCENT`, `JLLM_XMN`, `JLLM_CPU_NATIVE` are not emulated;
  `JLLM_XMX` / `JLLM_DIRECT_MEMORY` affect only `ContextBudget` planning. `scripts/jvm-memory.sh` remains Java-only.
  Documentation in docs/19 §19.4 and docs/28 §28.2 / §28.7 marks these differences.
- **Performance.** R2 did not benchmark the Rust binary against the Java numbers of docs/28; speed parity is package C8.
  The startup `Backend: cpu (...)` line and the same flags/settings are in place for that comparison.
