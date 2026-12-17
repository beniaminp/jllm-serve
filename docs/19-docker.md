# 19. Docker: one image with everything

The image contains the engine and the web console (`jllm-web`): load models from Hugging Face, chat, manage
settings, saved conversations, tools and integrations, and the OpenAI-compatible API, all from a browser.

| file | what it is |
|---|---|
| `Dockerfile` | Java image: multi-stage build, compiles the engine and the console, runtime on a JDK 26 image |
| `docker/entrypoint.sh` | starts the Java console in the container: data in `/data`, API key, heap size, extra CA |
| `docker/maven-proxy.sh` | lets the build's Maven use `HTTP(S)_PROXY` |
| `scripts/docker-build.sh` | builds the Java image for this machine, or for `linux/amd64` + `linux/arm64` and pushes |
| `docker-compose.yml` | the Java image as a compose service |
| `Dockerfile.rust` | Rust image (work packages W1–W7 / R2): multi-stage Rust build of `jllm-console` and `jllm`, runtime on `debian:bookworm-slim` with curl and ffmpeg; CPU kernels compiled in, no JVM |
| `docker/entrypoint-rust.sh` | starts the Rust console in the container: data in `/data`, `JLLM_API_KEY` key generation, `JLLM_AUTOLOAD`, `JLLM_EXTRA_CA_CERT`, host/port 8090; keeps `jllm` CLI access |
| `scripts/docker-build-rust.sh` | builds the Rust image for this machine, or for `linux/amd64` + `linux/arm64` and pushes |
| `jllm-rust`, `jllm-web-rust.sh`, `scripts/rust-release.sh` | Rust CLI launcher, console launcher and stripped release builds (see [rust/docs/38-release.md](../rust/docs/38-release.md)) |

> **CPU only.** A container cannot use Apple's Metal GPU, not even under Docker Desktop on a Mac (it runs a Linux
> VM). The image always runs the CPU backend (Vector API: AVX2 / AVX-512 on x86, NEON on ARM). On a Mac, run
> `./jllm-web/run.sh` natively to get the GPU ([README](../README.md#web-console-jllm-web)). There is no NVIDIA
> backend.

> **Java console or Rust console.** The paths and commands of 19.1–19.3 and `Dockerfile`/`scripts/docker-build.sh`
> build and run the **Java console** image (`jllm-serve:latest`). Section [19.4](#194-rust-binary-image-work-package-r2)
> describes the **Rust** image (`Dockerfile.rust`, `scripts/docker-build-rust.sh`, `jllm-serve:rust`): it runs the
> ported Rust console (W1–W7, `jllm-console`) with the API-key filter, autoload, saved KV caches, tools/MCP and media
> tabs on the CPU backend, is a drop-in for `jllm-web`, and also includes the `jllm` CLI for `jllm serve` and the
> other nine subcommands. Everything below about `/data`, model directories and environment variables applies equally
> to the Rust image; the few differences are listed in §19.4.

---

## 19.1 For people who use the image

```sh
docker pull <you>/jllm-serve:latest
docker run -d --name jllm -p 8090:8090 -v jllm-data:/data <you>/jllm-serve:latest
docker logs jllm          # shows the API key, e.g.  jllm:   lAWvUZuXJuqcfTTEF7OP57WEJ5jcymb
```

Open <http://localhost:8090/>. The console asks for the key once and keeps it in the browser. From the
**Models** tab, load a model (`Qwen/Qwen3-0.6B` is a good first one: 1.5 GB to download, converted once). Then chat
in the **Chat** tab, or point any OpenAI client at `http://localhost:8090/v1` with the key as its API key.

Everything the console writes goes to the `/data` volume, so it survives restarts and upgrades:

```
/data/models/<owner>_<name>/   downloads and their converted, memory-mapped caches
/data/kv-cache/                saved conversations (so long prompts are not processed again after a restart)
/data/jllm-web.properties      engine settings changed in the console
/data/jllm-web-tools.json      tools and MCP servers
/data/.jllm-api-key            the generated API key
```

Upgrade: `docker pull` the new image, `docker rm -f jllm`, and run it again with the same volume.

### Settings (environment variables)

| variable | default | |
|---|---|---|
| `JLLM_API_KEY` | generated | the key the console and `/v1` require. Unset: generated on first start, kept in `/data/.jllm-api-key`, printed to the log. `none`: no key (only behind your own authentication) |
| `JLLM_HEAP_PERCENT` | 60 | Java heap as a share of the container's memory limit |
| `JLLM_DIRECT_MEMORY` | the container's limit | the limit of the memory outside the heap that a paged CPU KV cache (docs/24) uses (`-XX:MaxDirectMemorySize`, set by `/opt/jllm/jvm-memory.sh` from the cgroup limit, else the host's memory); a size such as `16g`, or `default` for the JVM's own (the heap size) |
| `JLLM_AUTOLOAD` | | models to load at start, comma separated (`Qwen/Qwen3-0.6B,unsloth/Qwen3-4B-GGUF:Q4_K_M`) |
| `HF_TOKEN` | | Hugging Face token for gated or private models |
| `JLLM_EXTRA_CA_CERT` | | path (inside the container) of a PEM file with the CA of a TLS-intercepting proxy |
| `HTTPS_PROXY` | | not read by Java; add `JAVA_OPTS="-Dhttps.proxyHost=… -Dhttps.proxyPort=…"` instead |
| `JLLM_CPU_NATIVE` | auto | `backend.cpu.native` when the console's settings leave it unset: `auto` uses the image's native int8 CPU kernels (`/opt/jllm/native/libjllm_cpu.so`) when they load and pass their self-check, `true` requires them, `false` uses the Java kernels |
| `JAVA_OPTS` | | extra JVM options |

Arguments after the image name go to the console, e.g. `… <you>/jllm-serve --server.port=9000`.

### Memory

🧸 The model's weights are a big book on a shelf. They aren't copied into the program's memory; the program
reads the pages it needs, and the operating system keeps recently used pages in RAM. What the program does keep in
its own memory is its notes about the conversation, the KV cache.

📐 The weights are memory-mapped (page cache, outside the Java heap), while the CPU backend's KV caches live on the
heap (one per slot). Give the container at least

```
memory ≥ weights file  +  heap,     heap = JLLM_HEAP_PERCENT % of the limit  ≥  slots · KV cache
KV cache = layers · ctx · kvDim · 2 · (4 bytes f32 | 2 bytes f16)
```

A **paged** KV cache (`backend.kv-paged`, docs/24; on by default with two or more slots) lives outside the heap instead, in
memory the entrypoint lets grow up to the container's limit (`JLLM_DIRECT_MEMORY`); `backend.ctx=auto` sizes it from that
limit (docs/10 §10.13), so then `memory ≥ weights + heap in use + paged cache`, and a smaller `JLLM_HEAP_PERCENT` leaves it more room.

For example, Qwen3-0.6B Q4_0 has 452 MB of weights. At `--ctx 4096` with an f32 cache its KV cache is
28 · 4096 · 1024 · 2 · 4 B = 0.94 GB, so `--memory 4g` is comfortable. A 30B-A3B MoE at Q4_0 (19.4 GB) needs about
24 GB. `docker run --memory …` sets the limit and the heap follows it.

### Security

The management API can download models and delete files. Keep the key, or publish the port only to this machine
with `-p 127.0.0.1:8090:8090`. For access from other machines put a TLS reverse proxy in front: the console speaks
plain HTTP.

## 19.3 Pictures, audio, images and video in the container

The console also has tabs for pictures as input ([20](20-vision.md)), speech ([21](21-audio.md)), image generation ([22](22-image-generation.md))
and video generation ([23](23-video-generation.md)). They load through the same **Models** tab, download into `/data/models/`, and run on the CPU kernels
in the image (`vision.backend`, `audio.backend`, `image.backend` and `video.backend` are `auto`; a container has no Metal library, so `auto` resolves to the CPU). What differs from running natively on a Mac:

* **Speed.** Not measured in a container. The CPU numbers of the chapters are from the M1 Pro's ten cores (for example, 512 x 512 sd-turbo in float32 takes 12.2 s for one step and
  24.3 s for four on the CPU against 1.68 s / 2.92 s in float16 on the GPU, [22 §22.14](22-image-generation.md#2214-measured-speed-and-memory)); a container on other hardware will differ.
* **Memory.** The image weights are mapped or held outside the Java heap (sd-turbo in float32: 4.3 GB outside the heap, 2 - 2.7 GB of heap in use at 512 x 512), so size
  `--memory` for weights plus the heap, as in 19.1; `JLLM_HEAP_PERCENT` still sets only the heap.
* **No ffmpeg in the image.** Without it only WAV, AIFF and AU can be uploaded as audio (the console converts other formats to WAV in the browser; the API says 400),
  speech comes out as WAV or raw PCM, and a video is a lossless animated WebP or a GIF instead of an MP4 (`output_format: mp4` is a 400). To get the rest, derive an image:

  ```dockerfile
  FROM <you>/jllm-serve:latest
  USER root
  RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
  USER jllm
  ```

  `audio.ffmpeg` and `video.ffmpeg` are `auto` (look it up on the PATH) in the bundled `jllm.properties`; a path or `off` can be set from the console's Settings page. This is documented from the chapters'
  descriptions of those settings; a derived image has not been built here.
* **Downloads.** Image and video models come from Hugging Face like any other (`HF_TOKEN`, the proxy and CA settings above apply) and land in the same volume.


---

## 19.2 For you: build and push

```sh
scripts/docker-build.sh                                   # jllm-serve:latest for this machine
docker run -d -p 8090:8090 -v jllm-data:/data jllm-serve  # try it

docker login                                              # Docker Hub account
scripts/docker-build.sh -t <you>/jllm-serve:1.0 --push    # linux/amd64 + linux/arm64, pushed
scripts/docker-build.sh -t <you>/jllm-serve:latest --push
```

Multi-platform images are built with `docker buildx`; the script creates a builder named `jllm` once. Java
bytecode is the same on every platform, so the build stage runs once on the build machine's own platform
(`FROM --platform=$BUILDPLATFORM`) and its jar is copied into each platform's runtime image. Only that runtime
stage's `apt-get` runs under emulation for the foreign platform (Docker Desktop has QEMU built in; on Linux run
`docker run --privileged --rm tonistiigi/binfmt --install arm64` once).

The one piece of C, the native int8 CPU kernels `libjllm_cpu.so` ([07 §7.16](07-cpu-backend.md#716-native-int8-kernels-libjllm_cpu-nativecpu)),
is built in its own stage, `native`, for each target platform: that stage has no `--platform`, so like the runtime
stage it runs on the target platform (emulated in a cross-platform build; it is one gcc call of a few seconds). It
starts from the runtime image's base, so the library links against the same C library, and one binary covers every
SIMD level of its architecture (x86-64: AVX2, AVX-VNNI, AVX512-VNNI; arm64: NEON, dotprod), chosen when it loads. The
runtime image copies it to `/opt/jllm/native/` and `entrypoint.sh` passes `-Djllm.cpu.nativeLib` when the file is
there. If the stage cannot build it (`build-native-cpu.sh --optional` exits 0 without output), the image still works
with the Java kernels; the log says which kernels run (`native CPU kernels: avx512-vnni (...)` or `... using the Java
kernels`), and so does the backend name.

Behind a TLS-intercepting proxy:

```sh
EXTRA_CA_CERT=/path/ca.pem scripts/docker-build.sh …        # the build's Maven trusts it (the image does not)
BUILDX_CREATE_OPTS="--buildkitd-config buildkitd.toml" …   # registry CA for the multi-platform builder
```

`docker compose up -d` builds and runs the same with the settings of `docker-compose.yml`.

### What was verified

- **amd64:** the image was built and run on a 4-core x86 Linux machine. It became healthy, printed and kept its
  generated key across a restart, and rejected requests without the key (401). It loaded Qwen3-0.6B from the
  volume (CPU backend, AVX-512) and answered a chat completion through `/v1/chat/completions`.
- **native kernels (amd64):** the `native` stage alone (`docker buildx build --target native`) compiled
  `libjllm_cpu.so` in 4.4 s, and `NativeCpuCheck` run inside that image against it passed (678 checks, levels
  scalar / avx2 / avx512-vnni). The full image with this stage has not been rebuilt here. For arm64 the same C code
  was cross-compiled and run under qemu-aarch64 (`src/test/native/jllm_cpu_levels.c`, NEON and dotprod against
  scalar), but not as a Docker build.
- **arm64:** the image was built (650 MB amd64, 673 MB arm64) but could not be run on that machine. Run it on an
  ARM machine or a Mac before publishing.

---

## 19.4 Rust binary image (work package R2)

`Dockerfile.rust` packages the ported Rust binaries from `crates/jllm-cli`: `jllm-console` (the full web console
backend of `jllm-web`, W1–W7) and `jllm` (the Java-exact ten-subcommand CLI of [rust/docs/31-cli.md](../rust/docs/31-cli.md)).
It is a drop-in for the Java console image of §19.1–19.3: the same console tabs, model management (Hugging Face links,
downloads, load/unload, autoload), settings/logs, saved KV caches, API-key filter, built-in tools and MCP client,
integration configs, and image/video/audio controllers and pipelines (D4/D6, A3–A5). The CPU kernels are compiled into
the binaries (x86-64: AVX2 / AVX-VNNI / AVX-512 VNNI; arm64: NEON / dotprod), so there is no JVM, no native library stage
and no separate `jllm-web.jar`.

### Files and commands

```sh
scripts/docker-build-rust.sh                              # jllm-serve:rust for this machine (docker build -f Dockerfile.rust .)
docker run -d --name jllm -p 8090:8090 -v jllm-data:/data jllm-serve:rust
docker logs jllm                                          # first start prints the generated key, e.g. jllm:   lAWvUZu...
open http://localhost:8090/
curl -s -H "Authorization: Bearer $(cat /var/lib/docker/volumes/... )" http://localhost:8090/api/status
# (no key: the static page at / is public; /api/* and /v1/* require the key)

# Java-image-style options after the image name go to the console:
docker run --rm -p 9000:9000 jllm-serve:rust --server.port=9000 --server.address=0.0.0.0
docker run --rm jllm-serve:rust --help                    # console usage on stderr, exit 0
docker run --rm jllm-serve:rust --jllm.web.autoload=Qwen/Qwen3-0.6B
docker run --rm jllm-serve:rust console --server.port=9000 # explicit console mode

# The jllm CLI is still in the image (for `jllm serve` and the rest):
docker run --rm jllm-serve:rust jllm --help               # 19-line Java usage on stderr, exit 0
docker run --rm jllm-serve:rust jllm config --ctx 1024
docker run --rm jllm-serve:rust serve --model Qwen/Qwen3-0.6B --port 8080
docker run --rm jllm-serve:rust config --ctx 1024         # subcommands also pass straight to jllm
docker run --rm jllm-serve:rust bogus                     # jllm unknown command, exit 2

# Host console launcher (equivalent to ./jllm-web/run.sh):
./jllm-web-rust.sh --server.port=9000 --jllm.web.api-key=secret
./jllm-web-rust.sh --jllm.web.autoload=Qwen/Qwen3-0.6B

# multi-platform (linux/amd64 + linux/arm64) and push:
docker login
scripts/docker-build-rust.sh -t <you>/jllm-serve:1.0-rust --push
```

`./jllm-rust` (at the repository root) remains the native CLI launcher; `./jllm-web-rust.sh` is the native console
launcher and runs `rust/target/release/jllm-console`, building it with
`cargo build --release --locked -p jllm-cli --bin jllm-console` when missing (unless `JLLM_NO_BUILD` is set). It passes
arguments through unchanged and keeps the environment. On a Mac use `./jllm-web-rust.sh` directly for Metal
(`image.backend=auto` / `video.backend=auto` / `audio.backend=auto`); a Linux container cannot use Metal and resolves
`auto` to the CPU backend.

### Image layout

| path / setting | value |
|---|---|
| binaries | `/opt/jllm/jllm-console` (the console, default entrypoint target) and `/opt/jllm/jllm` (the CLI), both stripped release builds of `jllm-cli --bins` |
| entrypoint | `/opt/jllm/entrypoint-rust.sh` (`ENTRYPOINT`) |
| user / workdir | `jllm`, uid 10001, `WORKDIR /data` |
| volume | `/data` (`VOLUME`, `chown jllm:jllm`); default `model.dir=models` resolves to `/data/models` |
| generated state | `/data/.jllm-api-key` (random key when `JLLM_API_KEY` is unset), `/data/jllm-web.properties` (UI engine overrides), `/data/jllm-web-tools.json` (tools/MCP), `/data/kv-cache/` (saved conversations), `/data/models/` |
| config | `JLLM_CONFIG` if set; otherwise `/data/jllm.properties` when it exists, over the bundled defaults embedded in the binary |
| port | `EXPOSE 8090`; the entrypoint passes `--server.address=${JLLM_HOST:-0.0.0.0}` and `--server.port=${JLLM_PORT:-8090}` to the console |
| healthcheck | `curl -fsS http://127.0.0.1:${JLLM_PORT:-8090}/` every 30 s (start period 60 s, 3 retries); `/` is the public console page even when an API key is required |
| runtime packages | `debian:bookworm-slim`, `ca-certificates`, `curl`, `ffmpeg`, `zlib1g`, `passwd` (for `useradd`) |
| build stage | `rust:1.97-bookworm` with `build-essential`, `cmake`, `pkg-config`, `zlib1g-dev`, `nasm`; `cargo build --release --locked -p jllm-cli --bins` with `CARGO_PROFILE_RELEASE_STRIP=symbols`; the Java `src/main/java/org/robomiri/jllm/server/WebUi.java` is copied because `jllm-server/build.rs` extracts the chat page text block, but no Java build runs (the console's static tree is embedded from `rust/crates/jllm-server/static`) |

The Rust build is architecture specific, so unlike the Java build stage it runs on the target platform (natively on an
arm64 machine, under Docker Desktop/QEMU emulation for the foreign platform in a `linux/amd64,linux/arm64` build).
`scripts/docker-build-rust.sh` uses a buildx builder named `jllm-rust`; the same proxy variables and `EXTRA_CA_CERT`
secret as `scripts/docker-build.sh` are accepted (the CA is added to the build stage only, not the final image).

**ffmpeg is in the Rust image.** The Java image leaves ffmpeg out (`19.3`); the Rust runtime installs Debian's
`ffmpeg` so `audio.ffmpeg=auto` / `video.ffmpeg=auto` find `/usr/bin/ffmpeg`, non-WAV audio uploads decode, and MP4
video output works. Set `audio.ffmpeg=off` / `video.ffmpeg=off` in the config if you do not want it used. The image is
therefore larger than the Java image.

### Environment variables and entrypoint behaviour

| variable | default | Rust image behaviour |
|---|---|---|
| `JLLM_HOST` | `0.0.0.0` | passed as the console's `--server.address` (a later `--server.address=...` overrides it by last-wins) |
| `JLLM_PORT` | `8090` | passed as the console's `--server.port` (a later `--server.port=...` overrides it; the healthcheck follows `JLLM_PORT`) |
| `JLLM_API_KEY` | unset → generated | the key the console and `/v1` require. Unset: a random key is generated on first start into `/data/.jllm-api-key`, printed to the log, reused afterwards; `none`: no key (with the Java warning); any other value: used as the key. Exported as `JLLM_WEB_APIKEY` (Spring relaxed binding, not visible in the process list) |
| `JLLM_AUTOLOAD` | unset | models loaded at start, comma separated (`Qwen/Qwen3-0.6B,unsloth/Qwen3-4B-GGUF:Q4_K_M`); exported as `JLLM_WEB_AUTOLOAD`. Modelled on `jllm.web.autoload` |
| `JLLM_EXTRA_CA_CERT` | unset | path (inside the container) of a PEM file with the CA of a TLS-intercepting proxy. The entrypoint checks it has a certificate, copies the system CA bundle (**`/etc/ssl/certs/ca-certificates.crt`** etc.) to `${TMPDIR:-/tmp}/jllm-ca-bundle.crt` and appends the extra PEM, then exports `SSL_CERT_FILE` and `CURL_CA_BUNDLE`; the Rust Hub (`ureq`/`rustls`) and `ImageFetcher` trust that bundle. On the host, set `SSL_CERT_FILE` directly. A file with no PEM certificate fails with `jllm: no certificate in <path>` |
| `JLLM_WEB_*` | defaults | Spring relaxed binding for every `WebProperties` key: `JLLM_WEB_APIKEY` (`JLLM_WEB_API_KEY`), `JLLM_WEB_AUTOLOAD`, `JLLM_WEB_SETTINGS_FILE`/`JLLM_WEB_SETTINGSFILE`, `JLLM_WEB_LOG_LINES`, `JLLM_WEB_TOOLS_FILE`, `JLLM_WEB_REASONING_FORMAT`, `JLLM_WEB_KV_CACHE`, `JLLM_WEB_KV_CACHE_DIR`, `JLLM_WEB_KV_CACHE_MAX_GB`, `JLLM_WEB_KV_CACHE_MIN_TOKENS`, `JLLM_WEB_KV_CACHE_SAVE_AFTER_MS`, `JLLM_WEB_MODEL_DIRS`, `JLLM_WEB_KV_SPILL`, `JLLM_WEB_KV_SPILL_MAX_GB`, `JLLM_WEB_KV_IDLE_RELEASE_SECONDS`; `SERVER_PORT` / `SERVER_ADDRESS` also bind |
| `JLLM_CONFIG` | `/data/jllm.properties` if present | engine settings file layered over bundled defaults, as in the CLI (`--config <file>` on the `jllm` CLI still wins); because the entrypoint `cd`s to `/data`, a relative name resolves there |
| `JLLM_XMX` | unset (planner default 4 GiB) | read by the Rust context planner as the flat-cache budget for `backend.ctx=auto`; there is no JVM heap, so this does **not** cap process memory |
| `JLLM_DIRECT_MEMORY` | unset (the machine/container physical memory) | read by the Rust context planner as the paged-cache budget (`16g`, `8192m`, or `default`); no `-XX:MaxDirectMemorySize` option exists |
| `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` | unset | Hugging Face token for gated or private downloads (same as Java) |
| `HF_ENDPOINT` | `https://huggingface.co` | Hub mirror override, as in the CLI |
| `JLLM_HEAP_PERCENT`, `JLLM_XMN`, `JAVA_OPTS`, `JLLM_CPU_NATIVE` | — | Java-image variables; no effect on the Rust binaries (the Rust binaries are native and use `JLLM_*` variables in place of `-Djllm.*`; see [rust/docs/38-release.md](../rust/docs/38-release.md)) |
| `JLLM_DATA_DIR`, `JLLM_CONSOLE_BIN`, `JLLM_BIN` | `/data`, `/opt/jllm/jllm-console`, `/opt/jllm/jllm` | entrypoint path overrides used by local tests/non-standard images; normally unset in the image |

Entrypoint argument rules (`docker/entrypoint-rust.sh`):

- **no arguments** — start `jllm-console --server.address=$JLLM_HOST --server.port=$JLLM_PORT`; key generation, autoload
  mapping and CA bundle setup run first.
- **`-h` / `--help`** — console usage on stderr, exit 0 (no key generation, no server).
- **`console [...]`** — start the console with the container address/port defaults in front of the options (except
  `console --help`, which prints console usage).
- **flags without a command** (`--server.port=9000`, `--jllm.web.api-key=...`, ...) — the same console options, with the
  container defaults in front (a later `--server.port`/`--server.address` wins).
- **`jllm [...]`** — run the `jllm` CLI; `jllm --help` prints the 19-line Java usage. No key generation and no console
  defaults are applied.
- **`serve`, `download`, `chat`, `run`, `image`, `video`, `transcribe`, `speak`, `bench`, `config`** — run that `jllm`
  CLI subcommand unchanged (the previous Rust-image behavior; e.g. `serve` runs `jllm`'s own OpenAI API server, not
  the console).
- **any other first word** — passed to `jllm` unchanged, so it prints `unknown command: ...` and exits 2.

### Memory in the Rust image

The Java image needs `JLLM_HEAP_PERCENT` and `JLLM_DIRECT_MEMORY` because the JVM heap and direct memory are limits
inside Java. The Rust process has no managed heap: mapped weights are page cache outside the process RSS, and active
KV caches, activations and scratch are ordinary allocations. Give the container at least the weights file plus the KV
cache of its slots/conversations (the same formula as §19.1 still applies: f32/f16/q8/q4 bytes per token; e.g.
Qwen3-0.6B Q4_0 is 452 MB of weights and 0.94 GB of f32 KV at 4 096 tokens; the 30B-A3B MoE needs about 24 GB).
`docker run --memory ...` is the real bound; `JLLM_XMX` and `JLLM_DIRECT_MEMORY` only tell the context planner what
budget to plan with, matching the Java launcher's variable names so existing `docker run` commands keep working.

### What was verified (R2 / console entry point, 2026-12-17)

- Native release build on an arm64 Mac (`aarch64-apple-darwin`, rustc 1.97.0): `cargo build --workspace`,
  `cargo build --release --locked -p jllm-cli --bins` and `scripts/rust-release.sh --target aarch64-apple-darwin`
  passed; the stripped artifacts are `rust/target/dist/jllm-aarch64-apple-darwin` and
  `rust/target/dist/jllm-console-aarch64-apple-darwin` (with `.sha256` files). `jllm --help` and `jllm-rust --help`
  exit 0 with the 19-line Java usage on stderr and empty stdout; `jllm config` matches
  `rust/fixtures/settings/defaults.txt` byte for byte; the tiny Qwen2 fixture runs and writes its Q4_0 cache.
- Console entry point: `cargo test -p jllm-cli --test console` (3 tests) runs the real `jllm-console` on the tiny
  llama GGUF fixture with `JLLM_WEB_APIKEY`/`JLLM_WEB_AUTOLOAD`, checks 401/200 `/api/status`, public `/`, the engine
  `jllm.properties` + `jllm-web.properties` layering via `/api/settings`, loaded-model listing, and clean SIGTERM exit
  0; it also tests `docker/entrypoint-rust.sh` key generation/reuse/`none`, CA bundle creation, CLI passthrough and bad
  options with fake binaries. `sh -n docker/entrypoint-rust.sh jllm-web-rust.sh` passes.
- `scripts/rust-release.sh --all` reported the two Linux Rust targets as not installed and built only the host target
  (exit 1); Linux x86-64 / arm64 binaries were **not** built on this machine (only `aarch64-apple-darwin` is installed
  and no cross linkers are present). The Rust Docker image was **not** built here because the Docker daemon was not
  running (`docker info` failed to connect to the socket): `Dockerfile.rust`, `docker/entrypoint-rust.sh`,
  `scripts/docker-build-rust.sh` and `scripts/rust-release.sh` pass `sh -n`, and the entrypoint's argument injection /
  `JLLM_API_KEY` / `JLLM_AUTOLOAD` / `JLLM_EXTRA_CA_CERT` / CLI passthrough behaviour was exercised with fake binaries
  and the real console binary. Build and run the image on an amd64 and an arm64 machine before publishing it.

### Differences from the Java image

- No JVM and no `-Xmx` / direct-memory boxes; `JAVA_OPTS`, `JLLM_HEAP_PERCENT`, `JLLM_XMN` and `JLLM_CPU_NATIVE` are
  ignored. The context planner still reads `JLLM_XMX` / `JLLM_DIRECT_MEMORY` for `backend.ctx=auto`.
- The console backend is the hand-written Rust `HttpServer` (docs/11) instead of Spring MVC/Tomcat: routes, JSON/SSE
  formats and headers match, but there is no Spring banner or actuator; static files are embedded and gzip uses the
  same rules (`docs/32-console.md`, `rust/docs/32-console.md`).
- The console `eprintln!` lines from engine/Hub crates that bypass `console::log_buffer` are not captured in
  `/api/logs` (docs/32 §32.9); console load/unload/autoload/MCP messages and the startup `Listening on ...` line are.
- `JLLM_EXTRA_CA_CERT` is handled by building a combined `SSL_CERT_FILE` PEM bundle instead of editing the JDK trust
  store with `keytool`; `ureq`/`rustls` (Hub and image fetcher) and `curl` in the healthcheck use it. `HTTPS_PROXY` /
  `HTTP_PROXY` / `NO_PROXY` are read by `ureq` directly (loopback is never proxied), so no `maven-proxy`-style bridge
  is needed.
- `ffmpeg` is installed in the Rust image (not in the Java image), so non-WAV audio and MP4 video work out of the box.
- Large-model and GPU tests for the console/media paths still skip when fixtures are absent; the image is CPU-only and
  cannot use Metal.
