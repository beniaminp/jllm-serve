# 32 The web console backend: static files, settings, logs, models and saved KV caches

This chapter covers work packages **W1** (console skeleton) and **W2** (`ModelManager`, `LoadedModel`, `KvStore`,
download jobs, `/api/memory`) of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages), the Rust port of
the Spring Boot module `jllm-web`. The page itself (HTML, CSS, JavaScript) is described in
[docs/29](../../docs/29-web-console.md); here is the server side: how the 25 static files reach the browser, how the
engine settings are edited and stored, how a model is downloaded / loaded / unloaded, how its slots and saved
conversation caches work, and what is still an explicit `Unsupported(... WP Wn)` answer.

| | | where |
|---|---|---|
| [32.1](#321-in-plain-words) | the idea, told as a story | |
| [32.2](#322-architecture-and-routes) | `ConsoleServer`, the shared services, the route table and the API-key filter | `crates/jllm-server/src/console/` |
| [32.3](#323-static-assets-cache-headers-and-gzip) | how the files are embedded, `Cache-Control`, `304`, gzip: a worked example | `console/static_assets.rs`, `build.rs` |
| [32.4](#324-settings-and-logs) | `SettingsService` (bundled defaults, external file, UI overrides) and `LogBuffer` | `console/settings_service.rs`, `console/log_buffer.rs` |
| [32.5](#325-models-slots-and-jobs) | `ModelManager`, `LoadedModel`, `HfLink`, `Job`, local models, `/api/memory` | `console/model_manager.rs`, `console/loaded_model.rs`, `console/job.rs` |
| [32.6](#326-saved-conversation-caches) | `KvStore`: fingerprint, save/skip/replace, binary-search restore, LRU eviction, paged block spill | `console/kv_store.rs` |
| [32.7](#327-what-differs-from-java) | differences and why | |
| [32.8](#328-how-it-is-checked) | the ported Java tests and the tiny fixtures | `crates/jllm-server/tests/console*.rs` |
| [32.9](#329-not-done) | endpoints and behaviours owned by later packages or left out | |

---

## 32.1 In plain words

🧸 A library with a reading room and a storage room. The **reading room** is the console page: a fixed bundle of 25
sheets (one HTML index, five style sheets, nineteen scripts) that never change between requests once printed. The
librarian does not hand the whole 465 kB bundle over raw every time: if a visitor says they can accept a compressed
parcel (`Accept-Encoding: gzip`), the big sheets are handed over in a vacuum bag (about a third of the size); if the
visitor already has the latest print (the `If-Modified-Since` date matches), the librarian only says "unchanged"
(`304 Not Modified`) and nobody walks through the pages again. Papers on the reference desk (JSON of `/api/*`,
streamed chat answers) are never put into a vacuum bag, because someone reads them a line at a time and a bag
would hold every line back until the bag is full.

The **storage room** holds the engines' settings and models. A person edits the settings card catalogue at the
desk; the changes are written to one small file (`jllm-web.properties`) and tried on a copy of the catalogue
before anything is saved — a typo does not break a running server. Models are big crates: asking for one starts a
**job** (first carrying the crate in from Hugging Face, then opening it in the engine); two carriers can fetch at
once, one crate is unpacked at a time. A loaded model is a crate on the table with one or more **slots** (chairs):
a request sits at a chair whose previous conversation already holds the beginning of its prompt. When a crate is
put away, first whoever is reading it is told to stop, then the librarian waits at most a minute, then the
conversation caches can be written to an index card on disk (`KvStore`) so the next visitor with the same long
instructions does not have to read them again.

## 32.2 Architecture and routes

📐 The console lives in `crates/jllm-server/src/console/` and is started by `ConsoleServer::new(props, host, port,
Options)` (the SV1 `HttpServer` with a `Handler` implementation around `routes::handle`). `ConsoleState` is the Rust
equivalent of the Spring beans of `JllmWebApplication`:

| Java class | Rust module | role |
|---|---|---|
| `WebProperties` | `console/web_properties.rs` | `jllm.web.*` properties, validation, relaxed Spring keys and `--jllm.web.*` argument parsing |
| `JllmWebApplication` / `application.properties` | `console/launch.rs`, `crates/jllm-cli/src/bin/jllm-console.rs` | `jllm-console` binary: `--server.port`, `--server.address`, `--jllm.web.*`, `application.properties`, `JLLM_WEB_*` environment and graceful shutdown |
| `ApiKeyFilter` | `console/api_key.rs` | optional `Authorization: Bearer` check on `/v1/**` and `/api/**` |
| `LogBuffer`, `LineSplitter` | `console/log_buffer.rs` | last `jllm.web.log-lines` lines, pending `\r` progress line |
| `SettingsService` | `console/settings_service.rs` | views (`Scope`, `View`), validation, `jllm.web.settings-file` |
| `ManagementController` | `console/routes.rs`, `console/mod.rs` | `/api/status`, `/api/settings`, `/api/logs`, models, jobs, kv-cache, memory |
| `HfLink` | `console/hf_link.rs` | repository / tree / blob / `:QUANT` / local `.gguf` links |
| `Job` | `console/job.rs` | `Job.View`, expected-file progress, two worker pools (2 downloads, 1 load) |
| `ModelManager` | `console/model_manager.rs` | `LoadRequest`/`DownloadRequest`, local scans, delete, inspect, unload |
| `LoadedModel` | `console/loaded_model.rs` | shared weights + `SlotPool`, lease, statistics, `View` |
| `KvStore` | `console/kv_store.rs` | saved conversation caches, fingerprint directory, block store |
| `ApiErrors` | `console/error.rs`, `routes.rs` | `{"error":"..."}` with 400/404/409/502/503; 501 for W3–W6 |
| `application.properties` static handling | `console/static_assets.rs`, `build.rs` | embedded files, `no-cache`, `Last-Modified`/`304`, gzip |

`ConsoleServer::with_managers` takes injected `SettingsService`, `KvStore` and `ModelManager` (tests register a
model with `ModelManager::register_for_test` or load a tiny GGUF); `ConsoleServer::new` builds the defaults from
`WebProperties` and runs `autoload` after binding.

**Routes** (JSON field order follows the Java records / `LinkedHashMap`s):

| Method and path | behaviour |
|---|---|
| any static path in the manifest, `/` = `index.html` | file with `Cache-Control: no-cache`, `Last-Modified`, conditional `304`, optional gzip (32.3) |
| `GET /api/status` | `uptimeMs, java, processors, heapUsed, heapMax, weightBytes, loadedModels, runningJobs, apiKeyRequired, settingsFile, thermalState` |
| `GET /api/models/loaded`, `DELETE /api/models/loaded?id=` | `LoadedModel.View` list; unload returns `{"unloaded": id}` |
| `GET /api/memory` | `[{"model","slots","report"}]`; `report` is `Backend.memoryReport()` (null for a flat CPU cache) |
| `POST /api/models/load`, `POST /api/models/download` | starts a job and returns `Job.View` immediately |
| `GET /api/jobs`, `DELETE /api/jobs`, `POST /api/jobs/{id}/cancel` | newest first; cancel returns `{"cancelled": id}`; clear `{"cleared": true}` |
| `GET /api/models/local`, `DELETE /api/models/local?path=` | models in `model.dir` + `jllm.web.model-dirs`; delete returns `{"deleted": path}` |
| `GET /api/hub/inspect?source=&revision=` | `RepoInfo`: repo, revision, file, quant, defaultId, gguf, files, ggufFiles, diffusers, imageFiles, video |
| `GET /api/kv-cache`, `POST /api/kv-cache/save`, `DELETE /api/kv-cache` | `KvStore.View`; clear returns `{"deleted": n}` |
| `GET /api/settings`, `PUT /api/settings` | settings views; update `{changes, reset}` returns the new views |
| `GET /api/logs?after=n` | `{"lines":[{"seq","time","stream","text"}],"pending","last"}` |
| `GET /v1/models`, `GET /v1/models/{id}` | loaded text models (`id, object:"model", created, owned_by:"jllm-serve", kind:"text", contextLength, backend, quant`); 404 `model_not_found` |
| `POST /v1/chat/completions`, `POST /v1/completions`, `POST /api/chat` | validation before resolving the model (`415`, `400 invalid JSON`, `404 model_not_found`); with a model loaded: `501 Unsupported(... WP W3)` |
| `/v1/audio/*`, `/v1/images/*`, `/v1/videos/*`, `/api/audio/*` | `501 Unsupported(... WP W6)` |
| `/api/tools*` | `501 Unsupported(... WP W4)` (or `WP W5` for `/api/tools/mcp*`) |
| `/api/integrations/*` | `409` with Java's "no model is loaded" message without a model; `501 Unsupported(... WP W4)` with one |
| `/api/images` | `501 Unsupported(... WP W4/W6)` |

**API-key filter.** With `jllm.web.api-key` non-blank, `/v1/` and `/api/` paths require `Authorization: Bearer
<key>` (scheme case-insensitive, key `trim()`med, constant-time byte comparison); `OPTIONS` is never filtered and
`GET /v1/images/files/*` and `GET /v1/videos/files/*` stay public capabilities, exactly as `ApiKeyFilter`. The
failure is `401`, `WWW-Authenticate: Bearer`, Content-Type `application/json` and
`{"error":{"message":"missing or invalid API key","type":"invalid_request_error","code":"invalid_api_key"}}`. The
static console itself never needs the key.

## 32.3 Static assets: cache headers and gzip

📐 The 25 files of `jllm-web/src/main/resources/static/` are copied unchanged into `crates/jllm-server/static/` (the
build script `build.rs` walks that directory, writes a table of path, `include_bytes!` and the file's modification
time into `OUT_DIR/static_assets.rs`, and re-runs when a file changes or is added). W7 keeps the front end
byte-identical; the unit test `copy_matches_the_java_web_static_tree_when_present` checks the copy against the Java
tree while it exists. Embedding means the console runs from one binary without a resource directory; the cost is
that a change to a JavaScript file needs a rebuild of `jllm-server`, which the build script triggers.

Spring Boot's static handling rules of [docs/29 §29.4](../../docs/29-web-console.md#294-what-the-page-asks-when-nobody-types)
and `application.properties` become:

* content type by extension: `.html` `text/html`, `.css` `text/css`, `.js` `text/javascript`;
* `Cache-Control: no-cache` on every file;
* `Last-Modified: EEE, dd MMM yyyy HH:mm:ss GMT` (the file mtime, seconds); an `If-Modified-Since` at or after it
  gets `304 Not Modified` with **no body, no `Content-Length` and no `Content-Encoding`**, only
  `Cache-Control`, `Last-Modified` and the connection header;
* gzip when all three hold: the content type is one of `text/html`, `text/css`, `text/javascript`; the file is at
  least 2048 bytes (`server.compression.min-response-size`); `Accept-Encoding` allows `gzip` with `q > 0`. The
  compressed body is cached in memory per asset (a `OnceLock` table); the response adds `Content-Encoding: gzip`
  and `Vary: Accept-Encoding`. JSON, streamed answers and small files are never compressed.

Worked example — `GET /js/chat.js` with `Accept-Encoding: gzip, deflate` (the real embedded file is 29 801 bytes,
gzip is 9 328 bytes at level 6; an older `Last-Modified` is 2026-12-17):

```
HTTP/1.1 200 OK
Content-Type: text/javascript
Content-Length: 9328
Cache-Control: no-cache
Last-Modified: Thu, 17 Dec 2026 12:00:00 GMT
Content-Encoding: gzip
Vary: Accept-Encoding
Connection: keep-alive

<1f 8b 08 ...>                 gzip of js/chat.js; gunzip gives the 29 801 original bytes
```

The same file without `Accept-Encoding` sends the 29 801 bytes with no `Content-Encoding`. A request with
`If-Modified-Since: Thu, 17 Dec 2026 12:00:00 GMT` gets:

```
HTTP/1.1 304 Not Modified
Cache-Control: no-cache
Last-Modified: Thu, 17 Dec 2026 12:00:00 GMT
Connection: keep-alive
```

The date formatter/parser in `static_assets.rs` is a small RFC 1123 implementation (civil-date arithmetic, no
chrono dependency); `parse_http_date` also accepts asctime for lenient clients. A `POST` to an asset path is 405;
an unknown path is 404 JSON from the server's fallback.

## 32.4 Settings and logs

📐 `SettingsService` keeps the bundled default of every key and the comment block above it as `help` (parsed with
Java's `line.trim()`, `"^#+\\s?"` stripping and wrapped-line joining), then the overrides in
`jllm.web.settings-file` (`java.util.Properties` syntax). `views()` asks `jllm_base::Settings` for sorted keys, the
effective value (bundled < `$JLLM_CONFIG` / `./jllm.properties` < overrides, with overrides passed as
`--key=value` flags exactly like `SettingsService.build`), the source (`default`, the external file path, or `web`
for Java's `"command line"`), the group (text before the first `.`), `Scope` and help. `Scope` is the Java rule:
`image.*` mostly `CLI` except `backend`/`precision`/`turbo`/`vae-tile*` = `LOAD`; `video.*` split the same way with
`ffmpeg`/`format`/`enabled` = `LIVE`; `sampling.*`, `chat.*`, `hub.*` and the request limits = `LIVE`; `bench.*`
and most `server.*` = `CLI`; everything else `LOAD`.

`update(changes, reset)` applies the reset and the unknown-key check (`unknown setting <k>`), removes overrides
equal to the plain default, builds and validates the whole settings object with `jllm_engine::settings::SettingsExt`
(the Java `validate()` checks plus the typed checks owned by the engine/formats/kv/media crates), and only then
writes the properties file sorted with Java `Properties.store` escaping. A failed validation leaves both memory
and the file untouched. The HTTP body is `{changes?: {key: string}, reset?: [key]}`; a non-string change is a 400.

`LogBuffer` is the global process buffer (`OnceLock<LogBuffer>`), capacity at least 100, sequence numbers starting
at 1, and the same line splitter: `\n` flushes a line and clears pending, `\r` resets the current line, a line over
64 KiB is flushed to keep memory bounded and the pending line is exposed by `/api/logs`. The Rust port cannot
replace `std::io::stderr` safely (Java wraps `System.out`/`System.err` with `TeePrintStream` in
`LogBuffer.install()`); `log_buffer::err`/`out` tee the console's own messages, while `eprintln!` calls deep in the
engine and Hub crates are not captured (see 32.9).

## 32.5 Models, slots and jobs

📐 `HfLink::parse` implements the accepted forms (plain `owner/name`, `https://huggingface.co/...` and `hf.co`,
`/tree/<revision>`, `/blob|resolve/<revision>/<file>.gguf`, `owner/name:QUANT`, local paths ending in `.gguf` with
`~` expansion) with Java's validation and `defaultId()` (repository, plus the GGUF file / `:quant`; local file name
without `.gguf`). `ModelManager::target` merges the link with explicit revision/file/quant/id; an exact file clears
the quant label; `settingsFor` rejects `model.repo`, `model.revision`, `model.gguf-file`, `model.gguf-quant` in
`settings` and fills them from the target, dropping blank requested values.

`locate` looks through `modelRoots()` (the current `model.dir` followed by `jllm.web.model-dirs`, existing
directories only, de-duplicated by real path) for an existing usable copy of the repository directory: a diffusers
index or a motion adapter with weights, the chosen GGUF file, a GGUF directory with a label/without safetensors, or
safetensors with its quantized cache (`jllm_model::quant_file::exists`) or every weight shard present. A partial
directory is remembered so an interrupted download finishes in the same folder. `isVideoModel`/`isImageModel`
inspect the local directory first and otherwise ask the Hub (`list_files`, `ensure config.json` for a motion
adapter); Hub failures return false so the normal path reports them. Image (diffusers) and video (motion adapter)
models, and audio models recognised after download, belong to W6 and answer `501 Unsupported(... WP W6)` instead of
starting a media job.

Jobs run on two small OS-thread pools (`jllm-download-1/2` and `jllm-load`, daemon-like: dropping the manager
stops queued work and detaches a blocked download, as Java's daemon executors do). A job starts `QUEUED` with phase
`queued`; on a worker it becomes `RUNNING` / `starting`; `cancel` marks a queued job `CANCELLED` immediately and a
running one `cancelling` + cancellation flag (checked between download and load, and after loading; a running
Hub transfer or weight conversion cannot be interrupted mid-call in this port, so it finishes or fails and is then
reported `CANCELLED`). `Job.View` computes `downloadedBytes` from the expected files on disk including
`<name>.incomplete`, and `totalBytes` from the Hub sizes, exactly like `Job.sizeAtDisk`; `planProgress` picks the
expected files the way `ModelLoader.resolve` does (shards of an existing checkpoint, selected GGUF file and its
split parts, or metadata + `.safetensors`), ignoring Hub errors so the download itself reports them.

`ModelManager::load` validates the settings before queueing, checks slots 1..16, rejects a loaded id or an
in-flight load of the same id with 409, and runs: resolve hub, `planProgress` + `download` unless `model.low-disk`
or `cacheReady` (config.json + tokenizer.json + quantized cache), `ModelLoader::load_slots` for the first slot,
`extra_engine` for slots 2..N, snapshot the `LOAD`-scope settings plus `"slots"`, build `LoadedModel`, attach the
paged block store if configured, enable paged housekeeping (`jllm.web.kv-idle-release-seconds`) and publish the
model. A cancel after loading closes all engines and does not publish. `LoadedModel` owns the shared
`ModelLoader::Loaded` (now with an `Arc<Engine>` first engine), a `SlotPool` with mixed config read from the load
settings (`engine.scheduler=mixed` → `Admission.Config` from `engine.max-running`, `engine.preempt`,
`engine.session-max-running`, `engine.age-promote-ms`), and a `Restorer` closing over `KvStore`. `lease()` is the
read/write lock equivalent: it refuses with `ConsoleError::Unavailable` (503) once closing, counts `active` and
`requests`; `pick_with` passes `closing || client gone` to the slot pool; `record_slot` updates the token counter
and the last tokens/s and calls `KvStore.after_request`; `close(timeout_ms)` sets closing, stops the pool, waits for
active leases (up to 60 s), saves caches on unload, closes slots 1..N and the first loaded engine. `view()` builds
the Java `View` fields in order (`lastTokensPerSecond` rounded to one decimal, `projector` null because the Rust
`MediaVision` trait has no description method yet).

`/api/memory` calls `Backend::memory_report()` on each loaded model's first engine: the default implementation
returns `SlotState::kv_sequence().pool_report()` (`KvReports::pool`), so a paged model reports the `kv` tree with
`mode: "paged"`, hot/warm/cold tiers and traffic counters; a flat CPU cache reports `null`, matching docs/26.

Local scanning (`localModels`) lists root `.gguf` files (first split part only, size of that file), repository
directories (`diffusers` when `model_index.json`, `video-adapter` when `config.json` is a `MotionAdapter`, safetensors
when `config.json` exists with `jllm-*.bin` caches, plus GGUF files inside with their `mmproj*.gguf` projectors);
`repoOf` reads `.jllm-web.json` (written after downloads/loads), then `jllm-*.json` markers, then guesses
`owner/name` from the first `_`; `loadedAs` comes from currently loaded model sources. Deleting checks the path is
inside a model root and not loaded, deletes a directory tree, or a GGUF file with all its split parts.

## 32.6 Saved conversation caches

📐 `KvStore` mirrors `jllm-web`'s `KvStore` on top of `jllm_engine::engine::cache_file` and `jllm_kv::FileSpill`:

* **Fingerprint** = `model.source()` plus the load settings sorted by key, excluding `slots`, `backend.ctx`,
  `backend.batch`, `backend.threads`, `server.*` and `engine.*`, joined by `|key=value`. Files live in
  `<kv-cache-dir>/<first 12 bytes of SHA-256 of fingerprint, 24 hex chars>/<millis>-<tokenCount>-<slot>.kv` plus
  `model.txt` (`<modelId>\n<fingerprint>\n`) so a restart indexes the directory from its subdirectories.
* **Index**: per fingerprint a `BTreeMap<Vec<i32>, Arc<Entry>>` sorted lexicographically by token list (the Rust
  equivalent of `TreeMap<int[], Entry>` with `Arrays::compare`). Scanning a directory reads every `.kv` header,
  keeps entries of the matching fingerprint, removes duplicates, and ignores unreadable files with the Java log line.
* **Restore** (the `SlotPool` restorer, called before a request runs on the chosen slot): skip when disabled, the
  engine cannot persist, prompt length ≤ 256 (`MIN_GAIN`), or the model uses block sessions (`backend.kv-tier=true`
  with a pool spill store). Take `have = engine.cached_prefix(prompt)`; find the entry with the longest common
  prefix using `longest_prefix` (the floor and ceiling entries around `prompt` in the sorted map); clamp to
  `prompt.len() - 1`; if `best_len - have < 256` stop. Otherwise save the slot's current cache (mode
  `BeforeRestore`), then `engine.load_cache_prefix(file, fp, best_len)` loads only the prefix and skips the rest of
  the file; successful restore clears the used timestamp and touches the file; a failure logs and deletes the file.
* **Save** (`AfterRequest`, `BeforeRestore`, `Now`): skip under `jllm.web.kv-cache-min-tokens`; look at the
  ceiling entry: if a saved list starts with all cached tokens (same or longer), just touch it and stop. In
  `AfterRequest` mode compute the longest saved prefix shorter than the cache; skip when `len - covered <
  max(minTokens, covered / 4)`. Otherwise create directories and `model.txt`, call `engine.begin_save(file, fp)`
  (holds the engine only to copy the token list; rows go through a `StateReader`/snapshot in a background OS thread
  for `AfterRequest`/`BeforeRestore`, synchronously for `Now`). `finish_save` writes the rows, logs the Java format
  (`saved N tokens of id (slot i, why) to file, X MB in Y s (the slot was held Z ms)`), removes older entries whose
  tokens are a strict prefix of the new list, publishes the new entry, deletes stale files and evicts
  least-recently-used entries over `kv-cache-max-gb` (`(long)(gb * 1e9)` bytes).
* **Saved `backend.kv-tier` sessions** (`blockSessions`): save uses `pool.persist(tokens, len)` + `flush_spill()`
  instead of a `.kv` file, so the pool's block files are the store; none of the file-index logic runs.
* **Paged block spill** (`attach_spill`): with `jllm.web.kv-spill=true` and positive `kv-spill-max-gb`, if the
  model's slot has a paged `KvSequence` whose pool has no spill yet, `FileSpill::new(<kv-cache-dir>/blocks,
  fingerprint + "|" + pool.format(), max bytes)` is installed on the pool; evicted blocks survive a restart and are
  found by path hash like any other block file.

Worked example: `jllm.web.kv-cache-min-tokens=512`, `save-after-ms=0`, a fake backend whose state is token ids,
a first prompt of 1200 tokens generating 4 tokens. The slot caches 1203 tokens → saved file `...-1203-0.kv` with
1203 tokens; next turn adds 100 tokens → 1303 cached, growth 103 < `max(512, 1203/4=300)` → no save; +700 tokens
→ 2003 cached, saved, old file (strict prefix) removed, still one file; another conversation 900 tokens → second
file; a prompt sharing 1500 tokens with the first conversation restores `min(1500, len-1)` tokens from the first
file into the slot (`backend.load_state_prefix` called with `n=1500`, `stored=2003`, skipping 4·503 bytes), leaving
the slot with 1500 cached tokens.

## 32.7 What differs from Java

* **HTTP stack.** Spring MVC / Tomcat is replaced by the SV1 `HttpServer` (`docs/11-http-server.md`). Spring's
  global error page and content negotiation do not exist; the console handler produces Java's `ApiErrors` shape
  `{"error":"..."}` for management routes, OpenAI error objects for `/v1/*` and `ChatSupport`'s error object for
  `/api/chat` validation/none-found, and a 404 JSON for unknown static paths. Asynchronous streaming (chat SSE) is
  not in W1/W2; W3 will use `Response.start_stream`.
* **Static resources.** Files are embedded in the binary instead of read from a JAR/classpath; gzip uses
  `flate2` with the zlib-rs backend and an in-memory cache instead of Tomcat's compression valve per response; the
  compression rules (`text/html`, `text/css`, `text/javascript`, min 2048) and `no-cache`/`304` headers are the
  same. `Last-Modified` comes from the copied file's mtime, not the JAR entry time.
* **Threads.** Java uses virtual threads and daemon executors; Rust uses one OS thread per connection, per worker
  and per background cache save. Cancellation is a checked flag rather than `Thread.interrupt()`, so a download or
  load blocked inside the Hub or converter cannot be stopped mid-call; the job reports `CANCELLED` once the call
  returns and loading checks the flag before publishing. Dropping `ModelManager` closes loaded models and detaches
  queued/running workers.
* **Log capture.** Java replaces `System.out`/`System.err`; Rust has no safe API for that, so only messages sent
  through `console::log_buffer::{err,out}` appear in `/api/logs` (console load/unload/kv-cache lines, autoload
  errors), not the engine's or Hub's own `eprintln!` lines.
* **Settings validation.** `SettingsService::build` calls `Settings::load` + `SettingsExt::validate_all`; the
  generic checks and messages are B1's port, typed checks live with the crates that own the types (docs/30 §30.9.2),
  so if two settings are invalid at once the reported message can come from a different check order than Java's
  single `validate()`.
* **LoadedModel weights.** `ModelLoader::Loaded.engine` is an `Arc<Engine>` so `SlotPool` and `LoadedModel` can
  share slot 0; this is a small signature change in `jllm-engine`'s loader and does not change Java's behaviour.
  `from_engines` exists for tests (Java's `new ModelLoader.Loaded(null, engine)`); such a model has empty
  description/quant/weight bytes and `view()` is only meaningful for real loaded models.
* **Media hooks.** Image/video model unloading and listing in `ManagementController.loaded/status/unload` are
  absent until W6; `LoadedModel.View.projector` is null because the Rust `MediaVision` trait has no `describe()`.

## 32.8 How it is checked

The tests use the tiny committed `rust/fixtures/server/tokenizer.json` (with a Qwen3 `Core` of dim 64 / one layer)
and the fake backends of the engine tests; large Qwen3 fixtures are not needed.

| test file | what it checks | Java origin |
|---|---|---|
| `console` unit tests in `console/hf_link.rs` | repository forms, `/tree` revision, `/blob` + `/resolve` GGUF files, `owner/name:QUANT`, local path, rejections and messages | `HfLinkTest` (4 tests) |
| `console/web_properties.rs` | defaults, four validation messages (incl. NaN), `from_args` parsing | `WebProperties`, `application.properties` |
| `console/settings_service.rs` | `group`/`scope` table, bundled help/defaults, update round trip, atomic rejection, reset, reload, `with` override | `SettingsService` / `WebApiTest.settingsRoundTrip` |
| `console/log_buffer.rs` | line splitting, pending progress, `\r`, capacity floor, long lines, UTF-8 | `LogBuffer` |
| `console/static_assets.rs` | manifest size and mime types, gzip negotiation, HTTP-date round trips, copy equals `jllm-web/src/main/resources/static` when present | docs/29 §29.4 |
| `console/job.rs` | `Job.View` progress with complete and `.incomplete` files, state/phase transitions | `Job` |
| `console/kv_store.rs` | 200-round longest-prefix index against a linear scan; fingerprint/hash constants | `KvStoreTest.sortedIndexFindsTheLongestPrefix` |
| `tests/console.rs` | `GET /` + `/index.html`, asset list, gzip on/off, min size, JSON not gzipped, `If-Modified-Since` 304, all 25 assets, API-key filter (401/200/OPTIONS/capability/static public), `/api/kv-cache` + `/api/memory` empty, settings endpoints, load validation + jobs, unsupported stubs 501/409, local model listing/split GGUF/diffusers/deletion, real tiny GGUF load → `/api/models/loaded`, `/v1/models`, `/api/memory`, duplicate 409, unload, W3 stub | `WebApiTest` (all cases, with W4/W5 endpoints as explicit 501) |
| `tests/console_kv.rs` | `KvStore` end to end on a fake state backend: save after request, skip small growth, replace grown file, restore only the shared prefix (`lastLoadN=1500`, `lastLoadStored=cachedA3.len()`), clear; fingerprint stable | `KvStoreTest.saveSkipReplaceAndPartialRestore` |
| `crates/jllm-cli/tests/console.rs` + `console/launch.rs` tests | `jllm-console` over HTTP on the tiny llama GGUF: `JLLM_WEB_APIKEY`/`JLLM_WEB_AUTOLOAD`, `jllm.properties` + `jllm-web.properties` layering via `/api/settings`, 401/200 `/api/status`, public `/`, loaded model and clean SIGTERM exit 0; bad options exit 2; `docker/entrypoint-rust.sh` key generation/reuse/`none`, CA bundle, CLI passthrough with fake binaries; parser layering tests in `console/launch.rs` | `WebApiTest`, `application.properties`, `JllmWebApplication`, `docker/entrypoint.sh` |
| `tests/console_paged.rs` | `LoadedModel` with a paged fake backend: shared prefix stored once + rows equal, idle slot releases blocks and conversation found again, full pool asks idle slots, `attach_spill` evicts/spills/reloads from disk, `/api/memory` report is `mode: "paged"` | `PagedSlotsTest` (4 tests) |

The Rust tests skip with a `SKIPPED:` message when `fixtures/server/tokenizer.json` (or the tiny
`fixtures/golden/gguf-families/llama.gguf` for the load test) is absent, mirroring the Java `assumeTrue` skips.
The static-file comparison test skips when the Java module is absent from a trimmed checkout.

Run in `rust/`:

```
cargo build --workspace
cargo test -p jllm-server
cargo clippy -p jllm-server --all-targets
```

## 32.9 Not done

* **W3** owns `/api/chat` streaming with the tool loop and `<think>` splitting and the OpenAI controller
  (`/v1/chat/completions`, `/v1/completions`); here those routes validate JSON/content type and model resolution and
  then answer `501 Unsupported(... WP W3)`. `CancellationTest` needs the W3 chat endpoint and is not ported yet.
* **W4 / W5** own tools, MCP and integration YAML (`/api/tools*`, `/api/integrations/*`); they are explicit 501
  stubs (409 for integrations without a model, as Java). `/api/images` upload for tools is 501.
* **W6** owns image, video and audio models: `ModelManager` refuses diffusers / motion-adapter / audio models with
  `501 Unsupported(... WP W6)`; `loaded`, `status`, `unload`, `/api/memory` cover text models only; `inspect`
  returns `501 Unsupported(... WP W6)` for a diffusers repository or a motion-adapter file listing (the Java
  `DiffusersRepo.select` / `VideoModels` inspection waits for W6); `LoadedModel.View.projector` is null.
* **Mixed batching tests** (`MixedSlotsTest`) need the Java `BatchGroup.Mixed` pass batching, which is not part of
  this worktree; `SlotPool`'s admission queue and `LoadedModel::admission` exist, but the four mixed-pass cases are
  not ported.
* **Log capture** of engine/Hub `eprintln!` output (see 32.7); only console messages are in `LogBuffer`.
* **Cancellation mid-download / mid-conversion** cannot interrupt the blocking Hub or converter call; it takes
  effect at the next checkpoint.
* **CLI/launcher wiring.** `ConsoleServer` remains the library entry point used by tests; the runnable
  `jllm-console` binary (in `crates/jllm-cli`) adds the Spring-Boot-compatible launcher without changing the
  Java-exact `jllm` CLI. It reads `--server.port`, `--server.address`, every `--jllm.web.*` key,
  `application.properties` and `JLLM_WEB_*` Spring-relaxed environment variables, installs the vision projector
  loader, prints `Listening on http://<host>:<port>/ ...`, and catches Ctrl-C/SIGTERM to close the server and let
  the model managers save/close cleanly. `./jllm-web-rust.sh` launches it on the host and
  `docker/entrypoint-rust.sh` in the container (see [38 Release](38-release.md)).
* **Gzip** is implemented for the static console files only; `Accept-Encoding` compression of other compressible
  responses (there are none in W1/W2 besides HTML/CSS/JS) is not a general HTTP-server feature.
