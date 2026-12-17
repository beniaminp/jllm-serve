# 38 Release: the Rust binary, launcher, Docker image and builds

This chapter covers work packages **W1–W7** (the ported web console, [32](32-console.md), [39](39-console-chat.md),
[41](41-console-tools.md), [42](42-console-media.md), [44](44-console-mcp.md), [45](45-console-frontend.md)),
**CL1** ([31 The CLI](31-cli.md)) and **R2** of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages):
packaging the ported commands as native executables, host launchers, release builds for Linux x86-64 / arm64 and macOS
arm64, and a Docker image plus entrypoint equivalent to the Java ones of [docs/19](../../docs/19-docker.md). The settings
it reads are in [01 Base crate](01-base-json-settings.md), the server and routes in [18 API server](18-api-server.md),
the memory planner in [20 Loader and budget](20-loader-and-budget.md). The Java release notes are
[docs/19 §19.2–19.4](../../docs/19-docker.md#192-for-you-build-and-push) (Docker) and the release sections of
[docs/28](../../docs/28-best-settings.md).

Contents: [38.1 In plain words](#381-in-plain-words) · [38.2 Build matrix and release script](#382-build-matrix-and-release-script) ·
[38.3 The launchers `./jllm-rust` and `./jllm-web-rust.sh`](#383-the-launchers-jllm-rust-and-jllm-web-rustsh) ·
[38.4 The Docker image and entrypoint](#384-the-docker-image-and-entrypoint) ·
[38.5 Environment variables and argument rules](#385-environment-variables-and-argument-rules) ·
[38.6 Worked commands](#386-worked-commands) · [38.7 Mapping from Java and the Rust differences](#387-mapping-from-java-and-the-rust-differences) ·
[38.8 How it is checked](#388-how-it-is-checked) · [38.9 What is left undone or uncertain](#389-what-is-left-undone-or-uncertain)

---

## 38.1 In plain words

🧸 In Java, "release" means three moving parts: Maven builds the engine jar and the web console jar, you need a JDK
26 to run them, the `./jllm` shell script builds the class files, sets the JVM's heap and direct-memory boxes and
calls `Main`, `./jllm-web/run.sh` starts the Spring Boot console on port 8090, and `Dockerfile` packs the jars and a
JDK into an image. In Rust there is no JVM and no jar: there are two native executables built from `crates/jllm-cli`:

* `jllm` — the Java-exact ten-subcommand CLI of `Main` ([31 The CLI](31-cli.md));
* `jllm-console` — the standalone launcher for the ported web console (`ConsoleServer`, W1–W7), with the same
  configuration surface as Spring Boot's `JllmWebApplication` (`--server.port`, `--server.address`, `--jllm.web.*`,
  `application.properties`, relaxed `JLLM_WEB_*` environment variables) and graceful Ctrl-C/SIGTERM shutdown.

The CPU kernels are compiled into both binaries. The release pieces become:

| piece | Java | Rust (R2) |
|---|---|---|
| build | `mvn compile` / `package` | `cargo build --release --locked -p jllm-cli --bins`; `scripts/rust-release.sh` adds target flags, stripping and checksums |
| host CLI launcher | `./jllm` | `./jllm-rust` |
| host console launcher | `jllm-web/run.sh` | `./jllm-web-rust.sh` |
| container build | `Dockerfile`, `scripts/docker-build.sh` | `Dockerfile.rust`, `scripts/docker-build-rust.sh` |
| container entrypoint | `docker/entrypoint.sh` (Spring console, `--server.address=0.0.0.0`) | `docker/entrypoint-rust.sh` (`jllm-console` by default; `jllm` CLI still available) |
| configuration | bundled `application.properties` / `jllm.properties` / `$JLLM_CONFIG` / flags / `JAVA_OPTS -Djllm.*` | the same properties names and Spring options; `JLLM_WEB_*` / `JLLM_*` environment variables instead of `-Djllm.*` |
| image runtime | JDK 26, `jllm-web.jar`, native `libjllm_cpu.so` | `debian:bookworm-slim`, `/opt/jllm/jllm-console` + `/opt/jllm/jllm`, curl, ffmpeg; no JVM, no separate native library |

**The Rust image now runs the ported console (W1–W7), not a reduced server.** It serves the unchanged console page
(the 25 embedded static files, byte-identical to `jllm-web`), the `/api/*` management/tools/MCP/settings/logs/KV-cache
routes, `/v1/*` OpenAI endpoints with `reasoning_content` streaming and the tool loop, image/video/audio controllers
(ported D4/D6/A3–A5 pipelines), `JLLM_API_KEY` authentication (with the Java entrypoint's generated
`/data/.jllm-api-key`), `JLLM_AUTOLOAD`, saved conversation caches, and the `jllm` CLI for `serve` and the other nine
subcommands. The `JLLM_EXTRA_CA_CERT` trust-bundle workflow is implemented for Rust's `ureq`/`rustls` stack through a
combined `SSL_CERT_FILE`, and ffmpeg is installed for non-WAV audio and MP4 video. What remains different is listed in
§38.7 and §38.9.

## 38.2 Build matrix and release script

🧸 One binary pair per target: the Rust build compiles the CPU kernels for the target architecture, so a Linux x86-64
image needs x86-64 binaries, a Linux arm64 image arm64 binaries, and a Mac arm64 binaries. The Metal shim is only
compiled when the target is macOS (`crates/jllm-metal/build.rs`); Linux builds are CPU-only, as a container must be.

| platform | Rust target triple | how R2 builds it | checked here (2026-12-17) |
|---|---|---|---|
| macOS arm64 (host) | `aarch64-apple-darwin` | `cargo build --release --locked -p jllm-cli --bins`; `scripts/rust-release.sh` | **built and checked** on the arm64 Mac (rustc/cargo 1.97.0) |
| Linux x86-64 | `x86_64-unknown-linux-gnu` | Docker build (`Dockerfile.rust`, `scripts/docker-build-rust.sh --platform linux/amd64`) or a Linux x86-64 machine / cross linker | not built here: target not installed (`rustup target list --installed` has only `aarch64-apple-darwin`), no `x86_64-linux-gnu-gcc` / `zig` / `cargo-zigbuild`, Docker daemon not running |
| Linux arm64 | `aarch64-unknown-linux-gnu` | Docker build (`--platform linux/arm64`, natively on an arm64 builder) or a Linux arm64 machine / cross linker | not built here: target not installed, no `aarch64-linux-gnu-gcc` / `zig` / `cargo-zigbuild`, Docker daemon not running |

### The `jllm` and `jllm-console` release builds

From `rust/` (Rust 1.97 or newer; the workspace sets `rust-version = "1.97"` and edition 2024):

```sh
cargo build --workspace --all-targets
cargo build --release --locked -p jllm-cli --bins
target/release/jllm --help
target/release/jllm-console --help
```

The release profile in `rust/Cargo.toml` is `debug = 1`, `codegen-units = 1`, `lto = "thin"`; the release command
produces `rust/target/release/jllm` and `rust/target/release/jllm-console`. `scripts/rust-release.sh` builds both with
`CARGO_PROFILE_RELEASE_STRIP=symbols` (unless `--no-strip`), copies them to the output directory and writes a `.sha256`
file for each:

```sh
scripts/rust-release.sh                             # host target, default out rust/target/dist/
scripts/rust-release.sh --target aarch64-apple-darwin
scripts/rust-release.sh --target x86_64-unknown-linux-gnu --out dist
scripts/rust-release.sh --all                      # all three matrix targets
scripts/rust-release.sh --no-strip --out dist --target aarch64-apple-darwin
```

Outputs: `<out>/jllm-<triple>`, `<out>/jllm-<triple>.sha256`, `<out>/jllm-console-<triple>` and
`<out>/jllm-console-<triple>.sha256` (default `rust/target/dist`, which is git-ignored with `target/`). On the arm64 Mac
(2026-12-17) the stripped artifacts are:

| artifact | bytes | SHA-256 |
|---|---|---|
| `rust/target/dist/jllm-aarch64-apple-darwin` | 11,635,328 | `c758deb7ff8b606c34bd141efc390f7a7dcfd611a6cbdc33912853d2755139ca` |
| `rust/target/dist/jllm-console-aarch64-apple-darwin` | 13,040,432 | `cb3b27c7d4aca9f99be797a440f39b78b30b2dca6de75a9a9c90f2f8156c95eb` |

`--all` does **not** pretend: it asks `rustup target list --installed` for each foreign target and skips/reports any
that is missing with a non-zero exit status. A foreign target also needs a linker/toolchain after
`rustup target add <triple>`: for example `aarch64-linux-gnu-gcc` on a Linux host, `cargo-zigbuild` / `zig cc`, or
`osxcross` for a Mac target from Linux. None of those targets, linkers or emulators are installed on this machine, so
the Linux binaries were not built here; `scripts/docker-build-rust.sh` on a Linux builder (or Docker Desktop with
buildx) is the intended path. The source tree needs `src/main/java/org/robomiri/jllm/server/WebUi.java` at build time
because `crates/jllm-server/build.rs` extracts its text block into the binary; on macOS `crates/jllm-metal/build.rs`
also compiles `src/main/native/jllm_metal.m` with the system C compiler and links Metal/Foundation. On Linux the build
needs a C compiler, CMake, `pkg-config`, zlib headers (`zlib1g-dev`) and `nasm` (aws-lc-sys for rustls, libz-sys for
flate2's Java-exact zlib); `Dockerfile.rust` installs those in the build stage. No Java/JDK is needed for the Rust
build, only that one Java source file; the console's static assets come from the committed
`rust/crates/jllm-server/static/` tree.

The crate version is `rust/Cargo.toml`'s `version = "0.1.0"` (`cargo metadata --no-deps --format-version 1` shows it).
Java `Main` has no `--version` command, so `jllm --version` is still rejected as an unknown option with exit status 2;
use `--help` for the command list (and the Cargo version for the release artifact). `jllm-console` has its own
`--help` (usage on stderr, exit 0) and accepts `--server.port`, `--server.address` and `--jllm.web.*`.

### Docker multi-platform notes

Unlike Java bytecode, the Rust binaries are architecture specific: in `Dockerfile.rust` the `build` stage has no
`--platform=$BUILDPLATFORM`, so it runs on each target platform (native for the Docker builder's architecture, QEMU
emulated for the foreign platform of a `linux/amd64,linux/arm64` buildx build). The runtime stage is
`debian:bookworm-slim` on the target platform. `scripts/docker-build-rust.sh --push` uses a `docker-container` builder
named `jllm-rust`; the same `HTTP(S)_PROXY`, `EXTRA_CA_CERT` (a BuildKit secret added only to the build stage's CA
store) and `BUILDX_CREATE_OPTS` handling as `scripts/docker-build.sh` apply. See
[docs/19 §19.4](../../docs/19-docker.md#194-rust-binary-image-work-package-r2).

## 38.3 The launchers `./jllm-rust` and `./jllm-web-rust.sh`

The Java launcher `./jllm` starts a JVM, compiles with Maven, builds native libraries and sets heap/direct-memory
options before calling `org.robomiri.jllm.Main`; `./jllm-web/run.sh` does the same for the Spring Boot console. The Rust
launchers are smaller because there is nothing to configure in a JVM:

```sh
./jllm-rust --help                       # same 19-line usage as Java, on stderr, exit 0
./jllm-rust config --ctx 1024            # same settings output and sources as Java
./jllm-rust run --model <repo> --prompt "Why is the sky blue?"
./jllm-rust serve --port 8080            # the CLI's own OpenAI API server

./jllm-web-rust.sh                       # console at http://127.0.0.1:8090/ (Spring defaults)
./jllm-web-rust.sh --server.port=9000 --server.address=0.0.0.0
./jllm-web-rust.sh --jllm.web.api-key=secret --jllm.web.autoload=Qwen/Qwen3-0.6B
```

What `./jllm-rust` does (unchanged from CL1/R2):

- Takes the binary from `JLLM_BIN`, default `<repo>/rust/target/release/jllm`.
- If that binary is missing and `JLLM_NO_BUILD` is unset, runs `cargo build --release --locked -p jllm-cli` in `rust/`
  (stderr shows the build; `CARGO` overrides `cargo`). With `JLLM_NO_BUILD=1` it exits 1 with the build command to run.
- Passes `"$@"` through unchanged, including `-h`, `--help`, no arguments and unknown commands. The binary's usage
  text, stdout/stderr split and exit codes (0 / 1 / 2) are therefore exactly the CLI's of
  [31 §31.3](31-cli.md#313-settings-flags-and-exit-codes).
- Leaves the environment alone and does not change the working directory, so `--config`, `./jllm.properties`,
  propagated files and relative paths behave as with `./jllm`.

What `./jllm-web-rust.sh` does (new for W1–W7/R2):

- Takes the console binary from `JLLM_CONSOLE_BIN`, default `<repo>/rust/target/release/jllm-console`.
- If it is missing and `JLLM_NO_BUILD` is unset, runs
  `cargo build --release --locked -p jllm-cli --bin jllm-console` in `rust/`; with `JLLM_NO_BUILD=1` it exits 1 with
  the command. `CARGO` overrides `cargo`.
- Passes every argument through unchanged to `jllm-console`, preserving the working directory and environment. The
  console reads the same Spring configuration as `jllm-web/run.sh`:
  - defaults from `application.properties` (`server.port=8090`, `server.address=127.0.0.1`, WebProperties defaults);
  - optional `./application.properties` and `./config/application.properties` (server and `jllm.web.*` keys);
  - environment variables with Spring relaxed binding (`SERVER_PORT`, `SERVER_ADDRESS`, `JLLM_WEB_APIKEY`,
    `JLLM_WEB_AUTOLOAD`, `JLLM_WEB_KV_CACHE`, ...; `JLLM_API_KEY` / `JLLM_AUTOLOAD` are accepted as fallbacks);
  - command-line options `--server.port=...`, `--server.address=...` and every `--jllm.web.<key>=...` (or `--key value`).
- Engine settings still layer exactly as in Java's `SettingsService`: bundled `jllm.properties` < `--config` (not a
  console option; use `JLLM_CONFIG` or `./jllm.properties`) / `$JLLM_CONFIG` / `./jllm.properties` < overrides in
  `jllm.web.settings-file` (default `jllm-web.properties`, edited by the Settings tab). Those files are read by
  `SettingsService`, not treated as Spring Boot config; `server.port` in `jllm.properties` does not move the console.
- Installs the vision projector opener (`jllm_media::vision::vision_context::install_loader()`) before any model load,
  prints `Listening on http://<host>:<port>/  (web console at /, API at /v1, status at /api/status)` to stderr (and the
  console log buffer), and on Ctrl-C/SIGTERM closes the HTTP server and drops the managers so loaded models save their
  KV caches and MCP transports shut down before exit 0.
- If the binary cannot parse the options/settings it prints the message to stderr and exits 2 (Java `Main`'s bad
  option/`IllegalArgumentException` convention); runtime failures (bind failure, unreadable settings file) exit 1.

`JAVA_OPTS`, `JLLM_CPU_NATIVE`, `JLLM_HEAP_PERCENT` and the JVM memory options are not translated: there is no JVM to
receive them. `JLLM_XMX` and `JLLM_DIRECT_MEMORY` are still meaningful to the Rust context planner (`ContextBudget`
reads them so existing `JLLM_XMX=8g ./jllm-rust ...` commands plan the same `backend.ctx=auto` budget), but they do not
limit the process's RSS; the OS/container limit does. For JVM `-Djllm.*` switches, use the `JLLM_*` environment
variables documented in the chapter owning the feature and summarized in
[docs/28 §28.2](../../docs/28-best-settings.md#282-how-a-setting-reaches-the-engine) and §38.5 below.

The container does not use the host launchers; its entrypoint calls `/opt/jllm/jllm-console` (or `/opt/jllm/jllm` in
CLI mode) directly, but the argument and environment semantics are the same.

## 38.4 The Docker image and entrypoint

### Files

| file | what it is |
|---|---|
| `Dockerfile.rust` | two-stage image: `rust:1.97-bookworm` (build) → `debian:bookworm-slim` (runtime); builds both `jllm` and `jllm-console` (`cargo build --release --locked -p jllm-cli --bins`), copies them to `/opt/jllm`, installs `ca-certificates curl ffmpeg zlib1g passwd`, creates user `jllm` (uid 10001), `/data`, `/opt/jllm` |
| `docker/entrypoint-rust.sh` | `ENTRYPOINT`: `cd /data`; generates/loads the API key, maps `JLLM_AUTOLOAD`, prepares the CA bundle, starts the console on `JLLM_HOST:JLLM_PORT` by default; keeps `jllm` CLI access via `jllm ...` or subcommands |
| `scripts/docker-build-rust.sh` | builds `jllm-serve:rust` locally, or `linux/amd64,linux/arm64` with `--push`; wraps `docker build -f Dockerfile.rust` / `docker buildx` |
| `jllm-rust`, `jllm-web-rust.sh` | host launchers for the CLI and the console (§38.3) |
| `scripts/rust-release.sh` | native release builds of both binaries + stripping + checksums (§38.2) |

The Java `Dockerfile`, `docker/entrypoint.sh`, `scripts/docker-build.sh` and `docker-compose.yml` are untouched and
still build the Java web console image. The Rust image has the separate name `Dockerfile.rust` / `jllm-serve:rust`.

### Image layout

```
/opt/jllm/jllm-console        stripped release binary of crates/jllm-cli (the console; default entrypoint target)
/opt/jllm/jllm                stripped release binary of crates/jllm-cli (the ten-subcommand CLI)
/opt/jllm/entrypoint-rust.sh  entrypoint script
/data                         WORKDIR and VOLUME, owned by jllm (uid 10001)
/data/models                  default model.dir=models -> <repo with '/' as '_'> downloads and converted caches
/data/jllm.properties         optional external engine settings file, probed by the binary when JLLM_CONFIG is unset
/data/jllm-web.properties     engine settings changed in the console UI
/data/jllm-web-tools.json     tools and MCP servers
/data/kv-cache/               saved conversation KV caches
/data/.jllm-api-key           generated console/API key when JLLM_API_KEY is unset
```

The build stage copies `rust/` and `src/main/java/org/robomiri/jllm/server/WebUi.java` (needed by
`crates/jllm-server/build.rs`; no Java build runs). The console static files are embedded from
`rust/crates/jllm-server/static`. The runtime installs Debian's **ffmpeg** and **curl**: `audio.ffmpeg=auto` and
`video.ffmpeg=auto` find `/usr/bin/ffmpeg` for non-WAV audio uploads, speech output formats other than WAV/PCM, and
MP4 video (this differs from the Java image, which leaves ffmpeg out per docs/19 §19.3). `ca-certificates` is for Hub
downloads; `zlib1g` matches libz-sys; `curl` serves the health check:

```
EXPOSE 8090
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD curl -fsS "http://127.0.0.1:${JLLM_PORT:-8090}/" >/dev/null || exit 1
USER jllm
WORKDIR /data
VOLUME ["/data"]
ENTRYPOINT ["/opt/jllm/entrypoint-rust.sh"]
```

`/` is the public console page even when an API key is configured (`/api/*` and `/v1/*` need the key), so the
healthcheck works without exposing the key. `/api/status` returns `apiKeyRequired`, `loadedModels`, etc. and
`/health` belongs to the `jllm serve` CLI server, not the console.

### Environment variables in the Rust image

| variable | default | what it does |
|---|---|---|
| `JLLM_HOST` | `0.0.0.0` | bind address passed to the console as `--server.address`; a later option overrides it |
| `JLLM_PORT` | `8090` | bind port passed to the console as `--server.port`; a later option overrides it; the healthcheck uses it too |
| `JLLM_API_KEY` | unset → generated | the key the console and `/v1` require. Unset: a random key is generated on first start into `/data/.jllm-api-key`, printed to the log, reused on restart. `none`: no key with a warning (only behind your own authenticating proxy). Any other value: used as the key. Exported as `JLLM_WEB_APIKEY` (Spring relaxed binding; not in the process list) |
| `JLLM_AUTOLOAD` | unset | models loaded at startup, comma separated (`Qwen/Qwen3-0.6B,unsloth/Qwen3-4B-GGUF:Q4_K_M`); exported as `JLLM_WEB_AUTOLOAD` |
| `JLLM_WEB_*` | defaults | every `WebProperties` key with Spring relaxed binding: `JLLM_WEB_APIKEY` / `JLLM_WEB_API_KEY`, `JLLM_WEB_AUTOLOAD`, `JLLM_WEB_SETTINGS_FILE` / `JLLM_WEB_SETTINGSFILE`, `JLLM_WEB_LOG_LINES`, `JLLM_WEB_TOOLS_FILE`, `JLLM_WEB_REASONING_FORMAT`, `JLLM_WEB_KV_CACHE`, `JLLM_WEB_KV_CACHE_DIR`, `JLLM_WEB_KV_CACHE_MAX_GB`, `JLLM_WEB_KV_CACHE_MIN_TOKENS`, `JLLM_WEB_KV_CACHE_SAVE_AFTER_MS`, `JLLM_WEB_MODEL_DIRS`, `JLLM_WEB_KV_SPILL`, `JLLM_WEB_KV_SPILL_MAX_GB`, `JLLM_WEB_KV_IDLE_RELEASE_SECONDS`; `SERVER_PORT` / `SERVER_ADDRESS` also bind |
| `JLLM_EXTRA_CA_CERT` | unset | path inside the container of a PEM file with the CA of a TLS-intercepting proxy. The entrypoint checks it contains a certificate (`jllm: no certificate in <path>` if not), copies the system CA bundle (`/etc/ssl/certs/ca-certificates.crt` etc.) and appends the extra PEM to `${TMPDIR:-/tmp}/jllm-ca-bundle.crt`, then exports `SSL_CERT_FILE` and `CURL_CA_BUNDLE`. The Rust Hub (`ureq`/`rustls`) and `ImageFetcher` read `SSL_CERT_FILE`; the JDK-trust-store `keytool` workflow is not used. On a host run, set `SSL_CERT_FILE` to a combined PEM directly |
| `JLLM_CONFIG` | unset (then `./jllm.properties` in `/data` if it exists) | external engine properties file over the bundled defaults; `--config <file>` on the `jllm` CLI still wins; relative paths resolve in `/data` after the entrypoint `cd` |
| `JLLM_XMX` | unset (planner default 4 GiB) | `ContextBudget` flat-cache budget for `backend.ctx=auto` (parity with Java's `-Xmx`; no JVM heap cap) |
| `JLLM_DIRECT_MEMORY` | unset (physical/container memory) | `ContextBudget` paged-cache budget (`16g`, `8192m`, `default`; no JVM direct-memory cap) |
| `HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` | unset | Hugging Face authentication for gated/private downloads |
| `HF_ENDPOINT` | `https://huggingface.co` | Hub endpoint/mirror override |
| `JLLM_HEAP_PERCENT`, `JLLM_XMN`, `JAVA_OPTS`, `JLLM_CPU_NATIVE` | — | Java-image variables, no effect on the Rust binaries |
| `JLLM_DATA_DIR`, `JLLM_CONSOLE_BIN`, `JLLM_BIN` | `/data`, `/opt/jllm/jllm-console`, `/opt/jllm/jllm` | entrypoint path overrides used by local tests; normally unset in the image |

Other Rust engine switches are read directly from the environment (they have no `properties` key or JVM flag):
`JLLM_CPU_FASTMATH`, `JLLM_CPU_DETERMINISTIC`, `JLLM_GGUF_REQUANTIZE`, `JLLM_CTX_SHARE`, `JLLM_METAL_AUTO_BATCH`,
`JLLM_METAL_LIB`, `JLLM_METAL_EMULATOR`, `JLLM_VISION_DEBUG`, `JLLM_KV_Q4_ROTATE`, `JLLM_ENGINE_SPEC_DEBUG`,
`JLLM_ENGINE_ADAPTIVE_NGRAM`, `JLLM_AUDIO_TRACE`, `JLLM_WAN_TRACE`. The complete list and their Java `-Djllm.*`
counterparts are in the chapters that own each feature and summarized in
[docs/28 §28.2](../../docs/28-best-settings.md#282-how-a-setting-reaches-the-engine).

### Entrypoint argument rules (`docker/entrypoint-rust.sh`)

```sh
docker run --rm jllm-serve:rust                          # console on 0.0.0.0:8090 (JLLM_HOST/JLLM_PORT)
docker run --rm jllm-serve:rust --server.port=9000       # console option with the container defaults in front (last wins)
docker run --rm jllm-serve:rust --jllm.web.api-key=secret
docker run --rm jllm-serve:rust console --server.port=9000  # explicit console mode
docker run --rm jllm-serve:rust --help                   # console usage on stderr, exit 0
docker run --rm jllm-serve:rust jllm --help              # 19-line CLI usage on stderr, exit 0
docker run --rm jllm-serve:rust jllm config --ctx 1024   # the jllm CLI
docker run --rm jllm-serve:rust serve --port 9000        # jllm's own OpenAI API server (not the console)
docker run --rm jllm-serve:rust config --ctx 1024        # jllm subcommand passthrough
docker run --rm jllm-serve:rust bogus                    # jllm unknown command, exit 2
```

The cases in order:

1. No arguments: after key/autoload/CA setup, `exec "$CONSOLE_BIN" --server.address="$HOST" --server.port="$PORT"`
   (defaults `0.0.0.0:8090`).
2. `-h` or `--help` as the first argument: `exec "$CONSOLE_BIN" "$@"` unchanged (no key generation, no server; console
   usage on stderr, exit 0).
3. `console` as the first argument: shift; `console --help` passes to the console without key generation; otherwise
   start the console with the container address/port defaults in front and the remaining options after.
4. `jllm` as the first argument: shift and `exec "$CLI_BIN" "$@"` unchanged (e.g. `jllm --help`, `jllm config`,
   `jllm serve ...`).
5. Any other known CLI command (`download`, `chat`, `run`, `serve`, `image`, `video`, `transcribe`, `speak`, `bench`,
   `config`): `exec "$CLI_BIN" "$@"` unchanged (preserves the previous Rust image's `serve` mode). No key generation
   or console defaults apply.
6. First argument starts with `-`: Java-image style options for the console, with the container defaults in front
   (`--server.port=9000` overrides `--server.port=8090` by last-wins).
7. Anything else (unknown command word): passed to `jllm` unchanged so the CLI prints `unknown command: ...
   usage: ...` and exits 2.

`JLLM_API_KEY`/`JLLM_AUTOLOAD`/`JLLM_EXTRA_CA_CERT` setup runs only in the console paths (1, 3, 6), not for
`--help`, `console --help` or CLI commands. Relative `JLLM_CONFIG` resolves under `/data` because the entrypoint
changes to `/data` first. The binary itself reads `JLLM_CONFIG` exactly as in [01](01-base-json-settings.md) and
[31 §31.3](31-cli.md#313-settings-flags-and-exit-codes).

## 38.5 Environment variables and argument rules

### Console configuration (`jllm-console`)

The standalone console binary mirrors `jllm-web`'s Spring Boot `JllmWebApplication`:

* `application.properties` defaults: `server.port=8090`, `server.address=127.0.0.1`; `spring.*`, compression,
  multipart and logging keys are implemented by the static-asset/HTTP code or are irrelevant to the Rust console and
  are ignored in property files. Optional `./application.properties` and `./config/application.properties` override
  only `server.port`, `server.address` and `jllm.web.*` (other Spring keys ignored as in Java).
* `JLLM_WEB_*` Spring relaxed binding plus `SERVER_PORT` / `SERVER_ADDRESS`. Values are trimmed where the Java record
  or properties parser trims; booleans accept `true/false/yes/no/on/off/1/0`; comma-separated `autoload` and
  `model-dirs` are split and trimmed; numeric parse/validation errors use the Java record messages (`WebProperties`
  checks in `console/web_properties.rs`).
* `--server.port`, `--server.address`, `--jllm.web.<key>` in `--key=value` or `--key value` form; camel-case and
  underscore relaxed spellings (`--jllm.web.apiKey`, `--jllm.web.api_key`) are accepted; unknown options and stray
  arguments print an error and exit 2.
* `JLLM_API_KEY` and `JLLM_AUTOLOAD` are accepted as fallbacks when `JLLM_WEB_APIKEY` / `JLLM_WEB_AUTOLOAD` are not
  set (`JLLM_API_KEY=none` disables the key); the entrypoint exports the canonical `JLLM_WEB_*` names.

### CLI (`jllm`) settings

`jllm` keeps the Java four-layer settings of [31 §31.3](31-cli.md#313-settings-flags-and-exit-codes): bundled
`jllm.properties` < `--config FILE` / `$JLLM_CONFIG` / `./jllm.properties` < command-line flags/`--key value`; unknown
keys and bad values exit 2. `jllm-console`'s engine settings layer through `jllm.properties` / `$JLLM_CONFIG` /
`jllm.web.settings-file` as Java's `SettingsService`: `jllm.properties` (`$JLLM_CONFIG` if set) < `jllm-web.properties`
overrides from the UI, exposed and edited by `/api/settings`.

### Environment variables in the Rust image

The table is in §38.4. Java-only variables (`JAVA_OPTS`, `JLLM_HEAP_PERCENT`, `JLLM_XMN`, `JLLM_CPU_NATIVE`) are
accepted and ignored; they never fail startup. `JLLM_XMX` / `JLLM_DIRECT_MEMORY` only affect `ContextBudget` planning.
`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `HF_ENDPOINT`, and the Rust `JLLM_*` switches listed in §38.4 are read by the
engine/Hub/media crates.

## 38.6 Worked commands

Native host (macOS arm64, in this repository):

```sh
export PATH="$HOME/.cargo/bin:$PATH"
cd rust
cargo build --workspace --all-targets
cargo build --release --locked -p jllm-cli --bins
target/release/jllm --help                     # 19-line usage on stderr, exit 0
target/release/jllm config                     # byte-equal to fixtures/settings/defaults.txt
target/release/jllm-console --help             # console usage on stderr, exit 0
cd ..
./jllm-rust --help                             # same CLI output through the launcher
./jllm-rust config --ctx 1024 --server.port 9000
JLLM_CONFIG=my.properties ./jllm-rust config   # server.port from my.properties, source shown
./jllm-web-rust.sh --server.port=9000          # console at http://127.0.0.1:9000/
JLLM_WEB_APIKEY=secret JLLM_WEB_AUTOLOAD=/data/models/my.gguf ./jllm-web-rust.sh

# release artifacts (stripped, checksummed) in rust/target/dist/
scripts/rust-release.sh --target aarch64-apple-darwin
rust/target/dist/jllm-aarch64-apple-darwin --help
rust/target/dist/jllm-console-aarch64-apple-darwin --help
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

Small console smoke test with the committed 336 KB llama GGUF fixture (no Hub download, temporary data dir):

```sh
tmp=$(mktemp -d)
mkdir -p "$tmp/models" "$tmp/kv-cache"
cp rust/fixtures/golden/gguf-families/llama.gguf "$tmp/llama.gguf"
cat > "$tmp/jllm.properties" <<EOF
model.dir=$tmp/models
backend=cpu
backend.ctx=256
backend.batch=16
backend.threads=2
backend.cpu.int8-activations=false
engine.speculative=off
EOF
cd "$tmp"
JLLM_WEB_APIKEY=secret JLLM_WEB_AUTOLOAD="$tmp/llama.gguf" \
  "$OLDPWD/rust/target/release/jllm-console" --server.port=0
# stderr: Listening on http://127.0.0.1:<port>/  (web console at /, API at /v1, status at /api/status)
#         Loading llama (...), Loaded llama ...
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:<port>/api/status          # 401
curl -s -H 'Authorization: Bearer secret' http://127.0.0.1:<port>/api/status         # {"apiKeyRequired":true,"loadedModels":1,...}
kill -TERM <pid>                                                                    # exit 0 after Saving/Shutdown
```

Docker (when a daemon is running):

```sh
scripts/docker-build-rust.sh                              # jllm-serve:rust for this machine
docker run -d --name jllm -p 8090:8090 -v jllm-data:/data jllm-serve:rust
docker logs jllm                                          # prints the generated API key on first start
curl -fsS http://127.0.0.1:8090/                          # public console page -> 200
curl -s http://127.0.0.1:8090/api/status                  # 401 without the key
docker run --rm jllm-serve:rust --help                    # console usage, exit 0
docker run --rm jllm-serve:rust jllm --help               # CLI usage, exit 0
docker run --rm -e JLLM_API_KEY=secret -e JLLM_AUTOLOAD=Qwen/Qwen3-0.6B -p 8090:8090 -v jllm-data:/data jllm-serve:rust
docker run --rm -e JLLM_CONFIG=/data/settings.properties -v "$PWD/settings.properties:/data/settings.properties:ro" jllm-serve:rust
docker run --rm -e JLLM_XMX=8g -e JLLM_DIRECT_MEMORY=16g -m 8g jllm-serve:rust
docker run --rm -v "$PWD/ca.pem:/tmp/ca.pem:ro" -e JLLM_EXTRA_CA_CERT=/tmp/ca.pem jllm-serve:rust
scripts/docker-build-rust.sh -t <you>/jllm-serve:1.0-rust --push   # linux/amd64 + linux/arm64
```

## 38.7 Mapping from Java and the Rust differences

| Java / Docker | Rust (W1–W7 / R2) | why |
|---|---|---|
| `./jllm` (Maven compile, JVM, heap/direct-memory flags, native library paths) | `./jllm-rust` (one native executable; builds only when missing) | no JVM; CPU kernels and macOS Metal shim are compiled by Cargo; memory is ordinary process memory |
| `Main.usage()` / `jllm` exit codes | same text and exit codes in `crates/jllm-cli` (binary `jllm`); launcher and entrypoint pass arguments unchanged | the binary is the CLI of chapter 31 and was not changed by the console work |
| `jllm-web/run.sh` + `JllmWebApplication` + `application.properties` | `./jllm-web-rust.sh` + `jllm-console` (`console/launch.rs`) + same Spring options/env/files | native console launcher; engine/static/services are the W1–W7 port |
| `docker/entrypoint.sh` starts Spring console on 8090 with key generation, autoload, CA truststore | `docker/entrypoint-rust.sh` starts `jllm-console` on `0.0.0.0:8090`; same `JLLM_API_KEY`, `JLLM_AUTOLOAD`, `JLLM_EXTRA_CA_CERT`; CLI also present | W1–W7 console and D4/D6/A3–A5 media are ported; Rust uses `SSL_CERT_FILE` instead of JDK truststore |
| `JLLM_API_KEY` generated in `/data/.jllm-api-key`, exported as `JLLM_WEB_APIKEY`; `none` disables | same shell behavior in `entrypoint-rust.sh`; `jllm-console` reads `JLLM_WEB_APIKEY` with Spring relaxed binding | API-key filter is W1 (`console/api_key.rs`) |
| `JLLM_AUTOLOAD` exported as `JLLM_WEB_AUTOLOAD` | same; `jllm.web.autoload` starts load jobs through `ModelManager` | W2 autoload |
| `JAVA_OPTS` with `-Djllm.*` | `JLLM_*` environment variables (e.g. `JLLM_GGUF_REQUANTIZE`, `JLLM_CPU_FASTMATH`, `JLLM_CTX_SHARE`, `JLLM_METAL_AUTO_BATCH`, `JLLM_VISION_DEBUG`) | Rust modules read environment variables instead of JVM system properties |
| `JLLM_XMX` / `JLLM_DIRECT_MEMORY` set JVM `-Xmx` / `-XX:MaxDirectMemorySize` | read by `ContextBudget` as `backend.ctx=auto` budgets only; no process cap | no managed heap or direct-memory arena; OS/cgroup limits are real |
| `Dockerfile` (Maven + JDK 26 + `jllm-web.jar` + `libjllm_cpu.so`) | `Dockerfile.rust` (`rust:1.97-bookworm` build → `debian:bookworm-slim`; `/opt/jllm/jllm-console` + `/opt/jllm/jllm`) | native binaries; per-target build stage because binaries are architecture specific |
| `docker/entrypoint.sh` uses `keytool` on JDK cacerts for `JLLM_EXTRA_CA_CERT` | `docker/entrypoint-rust.sh` builds `${TMPDIR:-/tmp}/jllm-ca-bundle.crt` from the system CA bundle + PEM and exports `SSL_CERT_FILE`/`CURL_CA_BUNDLE` | `ureq`/`rustls` and `curl` read PEM env vars, not the JVM truststore |
| Java image has no ffmpeg (docs/19 §19.3) | Rust image installs Debian `ffmpeg` | Rust audio/video code shells out to ffmpeg for non-WAV formats and MP4; set `audio.ffmpeg`/`video.ffmpeg` to `off` if unwanted |
| `scripts/docker-build.sh` defaults to `jllm-serve:latest`, builder `jllm` | `scripts/docker-build-rust.sh` defaults to `jllm-serve:rust`, `Dockerfile.rust`, builder `jllm-rust` | keep the Java paths working; clearly versioned Rust image |
| `jllm image` / `jllm video` run D4/D6 pipelines | the Rust `image`/`video` commands and `serve --image-model`/`--video-model` run the ported D4/D6 pipelines; console media tabs/controllers are W6 | CL1/W6 merged |
| Spring Boot/Tomcat HTTP server | SV1 `HttpServer` on OS threads; embedded static assets with gzip/304; SSE streaming implemented by W3/W6 controllers | no async framework; wire formats and headers match Java tests |
| Java `LogBuffer.install()` wraps `System.out`/`System.err` | console messages and startup line go through `LogBuffer`; engine/Hub direct `eprintln!` output is not captured in `/api/logs` | Rust has no safe API to replace process stderr |
| Java console error pages / startup failure | unparseable option/`WebProperties` validation message to stderr, exit 2; bind/IO failure exit 1; graceful SIGINT/SIGTERM closes HTTP, saves caches, exits 0 | matches the project's Java CLI exit-code convention; Spring's stack traces/banner are not reproduced |

## 38.8 How it is checked

Checked on 2026-12-17 on an arm64 Mac (Darwin 27.2.0, rustc/cargo 1.97.0, host `aarch64-apple-darwin`, only that
Rust target installed; Docker daemon not running):

| command | result |
|---|---|
| `cd rust && cargo build --workspace --all-targets` | exit 0 (two pre-existing warnings: variable `b` set but not used in `jllm_metal.m`, and unused import `jllm_server::console::Tool` in `console_tools.rs`) |
| `cd rust && cargo test -p jllm-server -p jllm-cli -p jllm-engine` | exit 0; 293 passed, 0 failed, 2 ignored (the 24 h soak tests in engine/server are ignored by default); includes `jllm-cli` 1 unit + 10 `tests/cli.rs` + 3 `tests/console.rs`; `jllm-server` 53 lib (incl. 3 `console::launch` + web-properties parser tests) + 109 integration; `jllm-engine` 117 + 1 ignored |
| `cd rust && cargo clippy -p jllm-server -p jllm-cli` | exit 0; no Rust warnings in `jllm-cli`/`jllm-server` (only the shell/C `jllm_metal.m` warning from the build script) |
| `cd rust && cargo build --release --locked -p jllm-cli --bins` | exit 0; `rust/target/release/jllm` 11.6 MB, `rust/target/release/jllm-console` 13.0 MB |
| `./jllm-web-rust.sh --help` | exit 0; stdout 0 bytes; console usage on stderr |
| `./jllm-rust --help` | exit 0; stdout 0 bytes; 19-line Java usage on stderr |
| `scripts/rust-release.sh --target aarch64-apple-darwin` | exit 0; wrote `rust/target/dist/jllm-aarch64-apple-darwin` (11,635,328 B, SHA-256 `c758deb7…39ca`) and `jllm-console-aarch64-apple-darwin` (13,040,432 B, SHA-256 `cb3b27c7…c95eb`) plus `.sha256` files |
| `scripts/rust-release.sh --all` | exit 1 as expected here: reported `x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu` not installed; no foreign build claimed; no cross linkers (`x86_64-linux-gnu-gcc`, `aarch64-linux-gnu-gcc`, `zig`, `cargo-zigbuild`) on the machine either |
| `cargo test -p jllm-cli --test console` | 3 passed: real `jllm-console` HTTP on tiny `llama.gguf` with `JLLM_WEB_APIKEY`/`JLLM_WEB_AUTOLOAD`, 401/200 `/api/status`, public `/`, `jllm.properties`+`jllm-web.properties` layering via `/api/settings`, loaded model, SIGTERM exit 0; bad option/help exit codes 0/2; `docker/entrypoint-rust.sh` fake-binary key generation/reuse/`none`, CA bundle, CLI passthrough |
| real `docker/entrypoint-rust.sh` with release binaries, temp `JLLM_DATA_DIR`, `JLLM_PORT=0`, `JLLM_API_KEY=secret`, `JLLM_AUTOLOAD=<llama.gguf>` | printed `Listening on http://127.0.0.1:<port>/ ...`, loaded llama, `/api/status` 401 without key and 200 with key (`apiKeyRequired:true`, `loadedModels:1`), SIGTERM exit 0 |
| `sh -n jllm-web-rust.sh docker/entrypoint-rust.sh scripts/rust-release.sh scripts/docker-build-rust.sh` | syntax ok |
| `docker info` | **failed**: daemon socket not available; the Rust Docker image was **not** built or run here. `Dockerfile.rust` was checked statically only |

No Docker build was run, no Linux binaries were built, and no model requiring a large Hub download was loaded. The
Java `Dockerfile`, `docker/entrypoint.sh`, `scripts/docker-build.sh` and `docker-compose.yml` were not changed.

## 38.9 What is left undone or uncertain

- **Docker image not built here.** The Docker daemon was not running (`docker info` failed), so `Dockerfile.rust` and
  `scripts/docker-build-rust.sh` were not exercised by Docker. In particular the `rust:1.97-bookworm` /
  `debian:bookworm-slim` image tags, the Linux build dependencies (CMake/aws-lc-sys/libz-sys/nasm), ffmpeg against
  audio/video, the copied `jllm-console` binary and the `/` healthcheck should be built and run on an x86-64 and an
  arm64 machine/CI runner first. If `rust:1.97-bookworm` is not published on the registry used, pin an available 1.97
  tag with `--build-arg RUST_VERSION=...` or change the `FROM`.
- **Linux x86-64 / arm64 binaries were not built.** Only `aarch64-apple-darwin` is installed in rustup here;
  `rustup target list --installed` confirms no Linux target, and no cross linker (`aarch64-linux-gnu-gcc`,
  `x86_64-linux-gnu-gcc`, `zig`, `cargo-zigbuild`) is present. Adding targets alone would not link the C dependencies
  (`aws-lc-sys`, `zlib`, Metal/host shims) without a cross toolchain, so no fake build was attempted.
  `scripts/rust-release.sh --all` prints the missing targets and returns 1. Use a Linux builder or `Dockerfile.rust`.
- **Console binary vs Spring Boot.** `jllm-console` implements the Spring Boot configuration surface used by
  `run.sh`/Docker (server port/address, `application.properties`, relaxed `JLLM_WEB_*`, every `WebProperties` key) and
  graceful signal shutdown, but it does not ship Spring Boot's embedded server, banner, actuator, or arbitrary
  `spring.*` beans. Unknown command-line options are rejected with exit 2 (rather than ignored as Spring might);
  `spring.*`, compression and multipart keys in property files are ignored because their behavior is implemented by
  the Rust HTTP/static/media code. `jllm-console` is a second binary; the `jllm` ten-subcommand help text and exit
  codes are unchanged.
- **Log capture.** Java tees `System.out`/`System.err`; Rust only tees messages sent through
  `console::log_buffer::{err,out}` (including the console startup line and MCP/console messages). Direct `eprintln!`
  lines from engine/Hub/model loading are visible in container logs but not in `/api/logs` (docs/32 §32.9).
- **`JLLM_EXTRA_CA_CERT` scope.** Supported in the Docker entrypoint via `SSL_CERT_FILE`/`CURL_CA_BUNDLE` and in
  `jllm-model`'s Hub / `jllm-media`'s `ImageFetcher`; the host launcher does not synthesize a bundle (set
  `SSL_CERT_FILE` to a combined PEM), and tools that spawn `curl` (healthcheck) inherit the env inside the container.
  Other system binaries/`keytool` trust stores are not modified.
- **Media/large-model checks still fixture-gated.** D4/D6/A3–A5 and W6 tests run on tiny committed fixtures or skip
  with a clear message when large checkpoints/ffmpeg/Playwright are absent; the Rust image is CPU-only and cannot use
  Metal, so Metal parity/perf remains host-only (C8).
- **No `--version` on `jllm`.** To stay byte-compatible with Java `Main` (and its help/exit tests), the CLI still has
  no `--version`/`-V`; release scripts name artifacts by target and print the Cargo package version (`0.1.0`).
  `jllm-console` has `--help` but likewise no `--version`.
- **No CI workflow was added.** The repository has no `.github/workflows` files; the build matrix and release script
  are ready for a Linux + macOS runner but not wired into CI here. `scripts/rust-release.sh --all` is the matrix entry
  point once the targets/linkers are installed.
- **Docker healthcheck on a cold first start.** The image keeps the Java image's 60 s healthcheck start period (3
  retries, 30 s interval), but `/` answers as soon as the console binds (autoload runs as background jobs); the
  console can be healthy while `autoload` models are still downloading/loading. Pre-download with
  `docker run --rm -v jllm-data:/data jllm-serve:rust jllm download ...` or watch `/api/models/loaded` if that matters
  to the orchestrator.
- **Java-only launcher knobs.** `JAVA_OPTS`, `JLLM_HEAP_PERCENT`, `JLLM_XMN`, `JLLM_CPU_NATIVE` are not emulated;
  `JLLM_XMX` / `JLLM_DIRECT_MEMORY` affect only `ContextBudget` planning. `scripts/jvm-memory.sh` remains Java-only.
- **Performance.** R2 did not benchmark the Rust console or CLI against the Java numbers of docs/28; speed parity is
  package C8. The startup `Backend: cpu (...)` line and the same flags/settings are in place for that comparison.
