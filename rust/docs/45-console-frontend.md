# 45. Console front end (W7)

## 🧸 In plain words

Work package W7 keeps the browser page exactly as the Java build served it. The Rust console embeds the same
HTML, CSS and JavaScript files from `jllm-web/src/main/resources/static` and answers the API routes those scripts
call on the nine console tabs. No front-end file was changed: the page, its editors, the streaming chat view and
the audio editor run unchanged, and the existing browser-side JavaScript tests run against the same files.

## 📐 How it is checked

* **Static tree.** `crates/jllm-server/build.rs` copies and embeds the static tree into
  `static_assets::assets()`. A test walks `jllm-web/src/main/resources/static`, requires the same file names, and
  compares every byte (`tests/console_w7.rs::embedded_console_front_end_is_byte_identical_to_jllm_web`).
  `diff -rq jllm-web/src/main/resources/static rust/crates/jllm-server/static` also reports no differences.
* **HTTP delivery.** The first test also fetches `/` and every embedded asset from a live `ConsoleServer`; each
  response is 200 and byte-identical to the embedded file. Headers, gzip and `304` caching are covered by the W1
  console tests (`tests/console.rs`).
* **Tab endpoints.** The second test starts a real `ConsoleServer` on a temporary directory and checks the routes
  behind the nine tabs: chat (`/api/chat`, `/v1/chat/completions`, `/v1/completions`, W3), models and slots
  (`/api/models`, `/api/models/loaded`, `/api/memory`, W2), status/settings/logs/tools (`/api/status`,
  `/api/settings`, `/api/logs`, `/api/tools` and `/api/tools/mcp*`, W1/W4/W5), saved KV caches (`/api/kv`, W2),
  images (`/api/images`, `/v1/images/*`, W6), video (`/api/video/*`, `/v1/videos/*`, W6) and audio
  (`/api/audio/*`, `/v1/audio/*`, W4/W6). The per-feature suites exercise the request bodies and responses in
  depth: `console*.rs`, `console_chat.rs`, `console_tools.rs`, `console_mcp.rs`, `console_media.rs` and `media.rs`.
* **JavaScript tests.** Run unchanged from `jllm-web`:
  * `node jllm-web/src/test/js/audio-edit-test.js` — 25 tests passed (audio clip editing helpers).
  * `node jllm-web/src/test/js/markdown-stream-test.js` — 8 tests passed (streaming Markdown renderer).
  * `node jllm-web/src/test/js/chat-stream-bench.js` needs Playwright with Chromium (`npm i playwright`) and is not
    installed on this machine; it is the browser performance/error bench documented in docs/29 §29.5, not a unit
    test.
* **Runnable entry point.** `cargo test -p jllm-cli --test console` starts the real `jllm-console` binary on the
  tiny GGUF fixture, checks API-key auth, autoload, `/api/status`, the static page and engine-settings layering,
  verifies SIGTERM shutdown exits 0, and tests `docker/entrypoint-rust.sh` argument/environment mapping with fake
  binaries.

## Runnable console entry point

The static front end is served by the standalone `jllm-console` binary (same crate as `jllm`, `crates/jllm-cli`) with
the Rust `ConsoleServer` backend. Start it on the host with `./jllm-web-rust.sh` (defaults to
`http://127.0.0.1:8090/`) or in the container image (`docker/entrypoint-rust.sh`, default `0.0.0.0:8090`); both pass
`--server.port`, `--server.address`, `--jllm.web.*`, `application.properties` and `JLLM_WEB_*` through to the binary.
The `jllm` CLI remains separate and unchanged (`./jllm-rust`), and the container keeps a CLI path via
`docker run ... jllm-serve:rust jllm ...` or subcommands such as `serve`, `config` (see
[38 Release](38-release.md) and [docs/19 §19.4](../../docs/19-docker.md#194-rust-binary-image-work-package-r2)).

## Commands

```sh
scripts/rust-console-w7-check.sh
# or individually
node jllm-web/src/test/js/audio-edit-test.js
node jllm-web/src/test/js/markdown-stream-test.js
diff -rq jllm-web/src/main/resources/static rust/crates/jllm-server/static
(cd rust && cargo test -p jllm-server --test console_w7)
(cd rust && cargo test -p jllm-cli --test console)
```

## Java mapping and Rust differences

| Java (jllm-web) | Rust |
|---|---|
| static resources in `src/main/resources/static`, served by Spring Boot `ResourceHttpRequestHandler` | embedded unchanged by `crates/jllm-server/build.rs`, served by `console/static_assets.rs` with the same caching/gzip rules |
| Spring controllers for `/api/*`, `/v1/*` | `crates/jllm-server/src/console/*_controller.rs`, `routes.rs`, `api.rs`, `media_http.rs` |
| no node tests wired into Maven | the two pure JS tests run directly with Node; the W7 cargo test covers byte identity and HTTP delivery |

There are no front-end changes in Rust and no changed browser scripts. The browser bench (`chat-stream-bench.js`)
and a real-browser click-through of the nine tabs are not run headlessly here because Playwright/Chromium are not
installed; the API and JavaScript logic paths they exercise are covered by the cargo suites and the two node tests.
