# 41 Console tools and coding-agent configs: the tool box, its schemas and the generated configs

This chapter covers work package **W4** of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages): the
port of the built-in tools of `jllm-web`'s `web/tools` package (`BuiltinTools`, `Html`, `DescribeImageTool`,
`AudioTools`, `GenerateImageTool`, `EditImageTool`, `ImageToolSupport`, `GenerateVideoTool`), the settings and
registry layers around them (`ToolsConfig`, `Tool`, `ToolRegistry`), the image upload endpoint (`POST /api/images`,
`chat/ImageStore`) and the coding-agent configuration controller (`IntegrationsController`: OpenCode, Continue,
Aider and Cline). It builds on the W3 chat loop of [39 Console chat](39-console-chat.md) and the console services of
[32 Console backend](32-console.md); it does not include the MCP client (W5), the media model loading and media
controllers (W6) or the browser front end (W7).

| | | where |
|---|---|---|
| [41.1](#411-in-plain-words) | the story: a tool box, a translator, and four travel guides | |
| [41.2](#412-modules-and-routes) | files, `ConsoleState`, the route table and the W5/W6 edges | `crates/jllm-server/src/console/` |
| [41.3](#413-tool-settings-and-the-registry) | `ToolsConfig`, tool schemas, `ToolRegistry::call`, timeout and truncation | `console/tools.rs`, `builtin_registry.rs` |
| [41.4](#414-the-built-in-tools) | web search, `fetch_url`, calculator, clock, HTML to text | `console/builtin_tools.rs` |
| [41.5](#415-image-video-audio-and-vision-tools) | `generate_image`, `edit_image`, `describe_image`, `generate_video`, `transcribe_audio`, `speak` | `image_tools.rs`, `describe_image.rs`, `video_tool.rs`, `audio_tools.rs` |
| [41.6](#416-coding-agent-integrations) | OpenCode, Continue, Aider and Cline config file layouts, headers and warnings | `console/integrations.rs` |
| [41.7](#417-mapping-from-java) | class-by-class translation table | |
| [41.8](#418-what-differs-from-java-and-why) | small differences and the reasons | |
| [41.9](#419-how-it-is-checked) | unit tests and the HTTP/tiny-fixture suite | `tests/console_tools.rs` |
| [41.10](#4110-what-is-left) | W5, W6, W7 and the remaining rough edges | |

---

## 41.1 In plain words

🧸 The console has a **tool box** on its counter. The page lists the tools in the box; when the user asks the model a
question and ticks some tools, the model may write a small slip of paper asking for one of them:

```json
{"name": "calculator", "arguments": {"expression": "17.5 * 3 / 4"}}
```

The server takes the slip to the box, hands the arguments to the right tool, and puts whatever the tool says back on
the slip for the model to read. Some tools look things up on the internet (`web_search`, `fetch_url`), one does exact
arithmetic (`calculator`), one reads the clock (`current_time`). Others borrow the console's other machines: a
vision-language model answers questions about a picture (`describe_image`), an image model draws or edits a picture
(`generate_image`, `edit_image`), a video model makes a short clip (`generate_video`), and Whisper/OuteTTS give the
model ears and a voice (`transcribe_audio`, `speak`). Each tool publishes a **label** — a name, a description and a
JSON schema of its arguments — so the model knows how to fill in the slip.

A second counter is the **travel desk** (`/api/integrations/*`). Programmes people use to write code — OpenCode,
Continue, Aider and Cline — can all talk to an OpenAI-compatible server, but each wants its own map: a JSON file for
OpenCode, a YAML file for Continue, three files for Aider, and a handful of form values for Cline. The desk reads the
loaded models from the Models page, writes a fresh map for each traveller, and pastes a yellow sticky note on it when
the model is too small for the agent's instructions, has only one slot, or is a model family that follows tool formats
poorly. The maps are pure functions of the loaded models, the request's base URL and the console's API-key switch;
they are not stored anywhere.

The tool box has two rules that the **receptionist** applies before running a slip. First, a disabled built-in is
invisible: it stays in the settings file but is neither offered to the model nor findable by `/api/tools/call`.
Second, every call is wrapped in an **egg timer** (`agent.timeoutSeconds`, or the tool's own request for more time,
such as `generate_video`'s 30 minutes): if it runs over, the reply to the model is "the tool did not finish within
N s"; if the tool throws an error, the error text is handed back as an error result; and any reply longer than
`agent.maxResultChars` is cut with a `[truncated at … characters]` note. The model sees errors as ordinary text so it
can correct itself, while the page's Tools tab can still tell success and failure apart.

## 41.2 Modules and routes

📐 The new modules live beside W1–W3 in `crates/jllm-server/src/console/`:

| module | Java origin | role |
|---|---|---|
| `tools.rs` (extended) | `ToolsConfig.java`, `Tool.java`, `ToolRegistry.java` | full `ToolsConfig` (`setGeneral`, `mcpServers` entries, `pretty`), `Tool` trait with schema/`spec`, `ToolRegistry` trait and `call_with_limits`, `GeneralInput` request parsing |
| `builtin_tools.rs` | `BuiltinTools.java`, `Html.java` | `WebSearch`, `FetchUrl`, `Calculator`, `CurrentTime`; HTML title/text/entity decoding; DuckDuckGo/SearXNG/Brave parsing |
| `builtin_registry.rs` | built-in half of `ToolRegistry.java` | the default `ToolRegistry`: the ten built-ins in Java's order, `disabledBuiltins`, `video.enabled`; MCP tools are appended by W5 |
| `describe_image.rs` | `DescribeImageTool.java` | `describe_image` through V3's `MediaChat` and the engine's `generate_media` |
| `chat_images.rs` | `chat/ImageStore.java` | decoded pictures uploaded to `POST /api/images`, LRU by 128 MiB |
| `image_tools.rs` | `ImageToolSupport.java`, `GenerateImageTool.java`, `EditImageTool.java` | `generate_image` / `edit_image`, D4 `ImageApi`, region masks and the inline image text |
| `image_service.rs` | `images/ImageService.java` (W4 seam) | in-memory image pipelines and `ImageStore`; `register` / `resolve` / `unload` / `lease` |
| `video_tool.rs`, `video_service.rs` | `GenerateVideoTool.java`, `video/VideoService.java` (W4 seam) | `generate_video`, D6 `VideoApi`, ffmpeg/format config cache |
| `audio_tools.rs`, `audio_service.rs` | `AudioTools.java`, `audio/AudioService.java`, `AudioStore.java` (W4 seam) | `transcribe_audio` / `speak`, clip store, SV4 `AudioModels` and decoder settings |
| `integrations.rs` | `api/IntegrationsController.java` | config generation for `opencode`, `continue`, `aider`, `cline` |

`ConsoleState` now owns `image_service`, `video_service`, `audio_service` and `chat_images`; `ConsoleServer::new`
installs a `BuiltinToolRegistry` over them instead of `EmptyTools`. The W3 seam (`set_tool_registry`,
`tool_registry`) remains for tests and for W5, which will add MCP tools to a registry of the same shape.

**Routes** (all `/api/*` routes are behind the W1 API-key filter when one is configured):

| Method and path | behaviour |
|---|---|
| `GET /api/tools` | `{"tools":[…],"settings":{…},"servers":[],"file":"/abs/path"}`; tools include disabled built-ins marked `enabled:false`; `generate_video` is omitted while `video.enabled=false` |
| `PUT /api/tools/settings` | validates and writes the general settings (`search`, `fetch`, `agent`, `disabledBuiltins`), returning the same overview; errors `{"error":"…"}` 400 |
| `POST /api/tools/call` | `{"name":"…","arguments":{…}}` → `{"content":"…","error":false,"millis":1}`; unknown or disabled tool → 404 `{"error":"no tool NAME"}`; tool failures are still HTTP 200 with `error:true` |
| `POST /api/tools/mcp`, `POST|DELETE /api/tools/mcp/…` | explicit `501 Unsupported(… WP W5)` until W5 |
| `POST /api/images` | raw picture bytes; over `vision.max-image-bytes` → 413 `{"error":{"message":"the picture is larger than the limit of N bytes (vision.max-image-bytes)","type":"invalid_request_error"}}`; undecodable → 400 with the decoder message; success → `{"id":"img-…","bytes":N}` |
| `GET /api/integrations/{opencode\|continue\|aider\|cline}` | generated configs; 409 with Java's "no model is loaded…" message when none is loaded; 404 when `model=` names an unloaded model |
| `/v1/images/*`, `/v1/videos/*`, `/v1/audio/*`, `/api/audio*`, `/api/video*` | explicit `501 Unsupported(… WP W6)` until W6 |

The integration controller honours `X-Forwarded-Proto` / `X-Forwarded-Host`, falling back to `Host` (default port
omitted for `http:80` / `https:443`), and derives `baseUrl` as `origin + "/v1"` unless `?baseUrl=` is given (trailing
slashes stripped). Query parameters are form-decoded, as Spring's `@RequestParam` does (`+` becomes a space).

## 41.3 Tool settings and the registry

### The settings file

🔧 `jllm.web.tools-file` (default `jllm-web-tools.json` in the working directory) is a JSON object exactly in the
Claude Desktop / Cursor shape for MCP, so entries can be pasted as-is:

```json
{
  "search": {"provider": "auto", "searxngUrl": "", "braveApiKey": "", "maxResults": 5},
  "fetch": {"allowPrivateAddresses": false, "maxChars": 8000},
  "agent": {"maxRounds": 6, "maxResultChars": 8000, "timeoutSeconds": 60},
  "disabledBuiltins": ["calculator"],
  "mcpServers": {"files": {"command": "npx", "args": ["-y", "server-files"]}}
}
```

`ToolsConfig::general()` reads the sections with Java's defaults and clamps (`maxResults` 1..20, `maxChars`
500..200000, `maxRounds` 1..50, `maxResultChars` 200..200000, `timeoutSeconds` 1..3600). `PUT /api/tools/settings`
parses a request where boxed fields may be omitted (they keep the current effective value), then:

* `search.provider` must be one of `auto`, `duckduckgo`, `searxng`, `brave` (default `auto`), else
  `search provider must be auto, duckduckgo, searxng or brave`;
* `search.searxngUrl` is trimmed; when non-empty it must match `https?://.+` (case-insensitive), else
  `the SearXNG URL must start with http:// or https://`;
* `braveApiKey` is trimmed;
* `fetch` and `agent` fall back to the current clamped values for omitted fields;
* `disabledBuiltins` omitted becomes `[]`, replacing the old list;
* unknown top-level keys and `mcpServers` are preserved.

The file is written atomically through `<name>.tmp`: maps are pretty-printed with two spaces per level, while a list
containing only scalars stays on one line (`["calculator"]`) and a list with maps/lists is expanded; the writer matches
Java's `ToolsConfig.pretty` byte for byte (tested). `mcpServers()` / `putMcpServer` / `removeMcpServer` are the storage
half of W5; W4 exposes them on `ToolsConfig` but no route uses them yet.

### Tool schema and the OpenAI entry

🔧 Every tool implements the `Tool` trait:

```rust
fn name(&self) -> &str;                    // [A-Za-z0-9_-]{1,64}
fn description(&self) -> &str;
fn description_dynamic(&self) -> String;   // default: description(); Speak adds " Voices: a, b …"
fn parameters(&self) -> Value;             // JSON Schema object
fn source(&self) -> &str;                  // "builtin" or the MCP server name
fn timeout_seconds(&self, configured: i32) -> i32; // default: configured
fn call(&self, arguments: &IndexMap<String, Value>) -> Result<String, String>;
fn spec(&self) -> Value;                   // {"type":"function","function":{"name","description","parameters"}}
```

The schemas are built in insertion order; a `schema(...)` helper takes `(name, type, description, required)` groups
and yields `{"type":"object","properties":{…},"required":[…]}`. Descriptions, parameter names and required lists are
copied verbatim from Java (for example `web_search` has `query` (required) and `max_results` (optional, "default 5"),
`fetch_url` has `url` (required) and `max_chars`, and `generate_video` has the long motion/scene prompt note and its
30-minute minimum timeout). `Tool::spec()` is what the chat loop renders into the `<tools>` system block through
`ToolCallFormat::tools_block` (W3).

### Running a call: timeout, errors, truncation

📐 `BuiltinToolRegistry::call` reads the current `agent` settings and calls `call_with_limits`:

1. run `tool.call(arguments)` on a detached thread (Java uses a virtual thread per task; Rust uses `std::thread`
   because a timed-out call is abandoned and the result channel is dropped);
2. wait up to `tool.timeout_seconds(agent.timeout_seconds)` seconds; timeout → error text
   `the tool did not finish within N s`;
3. a returned `Err(message)` becomes `error:true` with that message; a panic becomes an error text as well;
4. count UTF-16 code units as Java's `String.length()` and, past `agent.maxResultChars`, append
   `\n[truncated at N characters]`;
5. return `ToolOutcome { content, error, millis }`.

`available()` filters `disabledBuiltins` and drops `generate_video` while `video.enabled` is false; `describe()` keeps
disabled built-ins with `enabled:false` and skips `generate_video` entirely when video is off, matching Java's Tools
tab. `select(names)` walks `available()` in registry order (not in the request's order), skipping unknown names, so an
old conversation naming a tool that was switched off still works. `find(name)` returns 404's `no tool NAME` when the
name is unknown or disabled.

The W3 chat loop needs no change: it already calls `select`, `spec`, `call` and records the returned text and error
flag in the `tool_call` / `tool_result` SSE events.

## 41.4 The built-in tools

### `web_search`

`provider=auto` selects SearXNG when `searxngUrl` is set, else Brave when `braveApiKey` is set, else DuckDuckGo.
`max_results` is `max(1, min(20, arg or config))`; an empty/blank `query` is an error (`query is required`).

* **DuckDuckGo** tries the HTML endpoint (`POST https://html.duckduckgo.com/html/` with `q=…&kl=wt-wt`), then the
  lite endpoint, then the Instant Answer JSON API. The HTML parser splits on `<div class="result `, skips
  `result--ad`, extracts `result__a` links and `result__snippet` text, decodes entities and unwraps
  `//duckduckgo.com/l/?uddg=<url>` links (ads pointing at `y.js` are skipped). If all three give nothing, the error
  lists the attempts: `DuckDuckGo returned no results (html: …; lite: …); configure a SearXNG instance or a Brave API
  key in the Tools tab for reliable search`.
* **SearXNG** calls `<base>/search?format=json&q=…`, expects an object starting with `{` (else the long
  "did not answer in JSON: add json to search.formats…" message), and reads `results[].title/url/content`. HTTP 403
  adds the hint to enable json under `search.formats`.
* **Brave** calls `https://api.search.brave.com/res/v1/web/search?count=N&q=…` with `X-Subscription-Token` and reads
  `web.results[].title/url/description`.

Results are formatted as:

```text
Results for: rust 1.97

1. Rust 1.97 release notes
   https://example.org/rust-1-97
   The release notes for Rust 1.97.
```

An empty result list is the plain text `No results for: <query>`.

### `fetch_url`

🔧 `fetch_url` refuses anything that is not `http` or `https` (`only http and https URLs can be fetched`), URLs with
no host, and — unless `fetch.allowPrivateAddresses` is true — any host whose DNS answers include loopback, RFC 1918
site-local, link-local, unique-local IPv6 (`fc00::/7`), multicast or unspecified addresses. The message is Java's:
`<host> is a private address; fetching it is turned off (Tools tab, fetch: allow private addresses)`.

Redirects are checked hop by hop (at most six; a seventh or a 3xx without `Location` is `too many redirects`), and
each hop runs the same scheme/host check. Up to 3 MiB of the body is read; HTTP ≥ 400 becomes `HTTP 404 from <URL>`.
The content type picks the handling:

* `html` / `xml`: title from `<title>…</title>`, body through `Html::to_text` (`<main>`/`<article>` when its inner
  text is over 500 characters; scripts, styles, nav, footers, forms and comments dropped; block tags become newlines;
  tags stripped; entities decoded; lines collapsed and stripped);
* `text/*` or `json`: the body as text (charset from `content-type`, UTF-8 and Latin-1/CP-1252 handled locally);
* anything else: `unsupported content type <type> at <URL>`.

`max_chars` is clamped to at least 200 and at most `fetch.maxChars`. The reply is:

```text
Title: Test & Page
URL: http://127.0.0.1:8123/final

Hello
One two
three
```

and if the text was cut, `\n\n[truncated at 200 characters]` is appended.

### `calculator`

Recursive-descent arithmetic with Java's precedence: `+ - * / %`, unary signs, `^` right-associative and binding
tighter than unary minus (`-2^2 = -4`, `2^3^2 = 512`), parentheses, underscores in numbers, `e`/`E` scientific
notation, `×`/`÷`/`**` normalised to `*`/`/`/`^`, and functions `sqrt`, `abs`, `ln`/`log`, `log10`, `log2`, `exp`,
`sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `floor`, `ceil`, `round`, `min`, `max`, `pow`, with constants `pi` and `e`.
Integral values below 10¹⁵ are printed without `.0` (`1234.5 * 678 / 9 = 92999`), other values with Java's
`Double.toString` format (`pi = 3.141592653589793`). Syntax errors are model-readable (`unexpected ')' at position 2`,
`expected ')' at position 2`, `unknown function foo`, `foo takes 1 argument`).

### `current_time`

Without `timezone` it uses the process's system zone; otherwise `ZoneId` names are accepted: `UTC`/`GMT`, fixed
offsets such as `+05:30`, `UTC+02:00`, and IANA names found in `/usr/share/zoneinfo` (or macOS's zoneinfo path).
The output format is Java's `EEEE, d MMMM yyyy, HH:mm:ss` with English names plus the zone and offset:

```text
Thursday, 17 December 2026, 11:42:08 (Europe/Bucharest, UTC+02:00)
```

An unknown zone is `unknown time zone Mars/Olympus`.

## 41.5 Image, video, audio and vision tools

### Pictures from the chat: `POST /api/images`

The console's chat model may be text-only. `POST /api/images` takes the raw bytes of a PNG, JPEG, GIF or BMP picture
(no multipart wrapper), rejects anything larger than `vision.max-image-bytes` with 413 before decoding, and stores the
decoded RGB pixels in `ChatImageStore`. The id is `img-` followed by the first 12 hex digits of the pixel hash, so
uploading the same picture twice returns the same id. The store holds at most 128 MiB and evicts least-recently-used
pictures first. `describe_image` accepts this id as its `image` argument.

### `describe_image`

`describe_image` picks a loaded model with a vision projector: the named `model` if given (error `model 'x' is not
loaded` or `model 'x' cannot see images: it was loaded without a vision projector`), otherwise the first loaded model
that has one. With none loaded the error is:

```text
no vision model is loaded: load a vision-language GGUF model together with its mmproj file (Models tab) and try again
```

The picture reference is an `img-…` id from the upload endpoint, a `data:` URL, or an http(s) URL fetched under
`fetch.allowPrivateAddresses`, `vision.max-image-bytes` and `vision.max-image-pixels` (V1 `ImageParts::load`). The
question defaults to `Describe this image in detail.` The tool renders a one-message `MediaChat` prompt with the
picture mark (`\u{FFFC}` before the stripped question) through V3 `media_chat::render`, caps new tokens at
`max(1, min(512, context - prompt - 1))`, samples with `temperature=0.2, top_k=20, top_p=0.9, min_p=0,
repetition_penalty=1.05, seed=-1`, picks a slot with `LoadedModel::pick`, calls `generate_media` on that slot and
returns the stripped text (or `(the vision model returned no text)`).

### `generate_image` and `edit_image`

`generate_image` takes `prompt` (required, stripped), optional `negative_prompt`, `size`, `steps`, `seed`.
`edit_image` additionally takes an `image` link (`/v1/images/files/<24 hex>.png` or just the id), `prompt`,
`strength` (default 0.6, or 1.0 with a region, clamped 0.05..1.0) and an optional `region` object
`{x, y, width, height}` in fractions of the picture (clamped 0..1, rounded to pixels). The tool finds the stored PNG
by the 24-hex id in `image`:

* malformed/no id → `image must be the link of a picture generated earlier (/v1/images/files/<id>.png)`;
* id not in the recent store → `that picture is no longer available (the server keeps the latest ones): generate it again`.

With a region, `ImageToolSupport::region_mask` decodes the picture, paints a black image with the white rectangle
`(round(x*w), round(y*h)) … (round(min(1,x+width)*w), round(min(1,y+height)*h))` and re-encodes it as PNG for the mask.
`edit_image` always sets `size=auto` (an edit keeps the input size), copies `n=1` and calls D4's `image_api::run`
with `response_format=url`, the image bytes and optional mask. No model gives:

```text
no image model is loaded; ask the user to load one on the Models page (for example stabilityai/sd-turbo)
```

On success the tool counts the pictures on the model and returns:

```text
Generated 1 image with tiny-sd (64x64, seed 7, 0.2 s):
![generated image 1](/v1/images/files/0252bda4568daf40bb432015.png)
The picture is shown to the user in the chat. Pass its link as `image` to edit_image to change it.
```

(Plural `Generated N images` for several.) The chat front end turns the markdown image link into an inline picture.
The `/v1/images/files/…` route itself belongs to W6 and currently answers the W6 `501 Unsupported` stub; the tool's
worked example is exercised in tests with a registered tiny-sd pipeline and the picture id is read from the reply.

### `generate_video`

`generate_video` is gated by `video.enabled`: when false the tool is omitted from `/api/tools` and from the registry
(finding it by name is 404), and a direct call says `video generation is switched off (video.enabled=false)`. The
schema arguments are `prompt` (required), `negative_prompt`, `num_frames`, `fps`, `size`, `steps`, `seed`. The tool's
timeout is `max(configured, 1800)` seconds. With no video model loaded:

```text
no video model is loaded; ask the user to load one on the Models page (for example guoyww/animatediff-motion-adapter-v1-5-2)
```

It builds the D6 request with `n=1`, `response_format=url`, resolves the video model, obtains the cached ffmpeg and
format config from `VideoService::config` (`video.ffmpeg`, `video.format`), and calls `video_api::generate`. A
validation error from D6 (for example `size must be a multiple of 64 on both sides for this model, got 65x65`) is
returned as the tool's error text. Success returns:

```text
Generated a video with tiny-video (64x64, 1 frames at 8.0 fps, seed 7, 0 s):
![generated video](/v1/videos/files/0252bda4568daf40bb432015.webp)
The clip is shown to the user in the chat.
```

### `transcribe_audio` and `speak`

Both tools use the console's `AudioService`: the shared SV4 `AudioModels` registry (tests/W6 register fake or real
Whisper/OuteTTS models there), `AudioSettings` from the current console settings, and the `AudioStore` of clips (each
a complete WAV file with a 16-hex id, 512 MiB budget, 6-hour TTL, LRU eviction). Messages refer to a clip as
`[audio:ID]`.

* `transcribe_audio` (`audio_id` required, optional `language`, `translate`, `timestamps`) strips `[audio:…]` if
  present, looks up the clip (`no audio clip ID (clips are kept for a few hours)`), resolves the single
  speech-to-text model (or `no speech-to-text model is loaded: load one (a Whisper checkpoint such as
  openai/whisper-small for speech-to-text, OuteAI/OuteTTS-0.3-500M for text-to-speech)`), decodes the WAV to 16 kHz
  with ffmpeg/WAV handling under `audio.ffmpeg` / `audio.max-seconds`, transcribes via the model, and returns the
  text (`(no speech detected)` when empty). With `timestamps:true` every segment is one line:
  `[00:01.25] Hello there`.
* `speak` (`text` required, optional `voice`, `speed`) resolves the text-to-speech model, treats `voice:"default"` as
  the default voice, checks `speed` in 0.25..4 (`speed must be between 0.25 and 4`), checks the voice against the
  model's list (`unknown voice 'zz'; available: [a, b]`), synthesises through `Speech::synthesize_long` with
  `audio.tts.max-chars`, writes a 16-bit PCM WAV and stores it. It returns:

  ```text
  Spoke 5 characters (0.3 s of audio). [audio:0123456789abcdef]
  ```

  While a TTS model is loaded, the tool's description gets the current voice note dynamically:
  ` Voices: a, b (omit voice for the default).`

No audio models at all gives the two Java "no … model is loaded: load one (a Whisper checkpoint such as
openai/whisper-small for speech-to-text, OuteAI/OuteTTS-0.3-500M for text-to-speech)" messages, which are tool errors
(HTTP 200 with `error:true`).

## 41.6 Coding-agent integrations

All four endpoints share `views(model)`: no loaded models → 409 with

```text
no model is loaded: load one first (Models page; for coding use a context of 32768 and 2 slots)
```

and `?model=NAME` moves that model first or returns 404 `model 'NAME' is not loaded`; a blank `model=` is ignored.
`?baseUrl=` overrides the origin-derived URL (trailing `/` removed). The maximum output tokens for every config is
`max(256, min(8192, contextLength / 4))`.

### OpenCode — `GET /api/integrations/opencode`

Returns JSON with `file` (the pretty JSON text), `warnings`, `baseUrl` and `apiKeyRequired`. `?raw=true` returns only
the file, `Content-Type: application/json`, `Content-Disposition: inline; filename="opencode.json"`.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "jllm": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "jllm-serve (local)",
      "options": {
        "baseURL": "http://localhost:8090/v1",
        "timeout": false,
        "apiKey": "{env:JLLM_API_KEY}"
      },
      "models": {
        "qwen3-8b": {
          "name": "qwen3-8b (jllm)",
          "limit": {"context": 32768, "output": 8192},
          "tool_call": true,
          "reasoning": false
        }
      }
    }
  },
  "model": "jllm/qwen3-8b",
  "small_model": "jllm/qwen3-8b"
}
```

`apiKey` is present only when the console requires an API key. `reasoning` is true for `chatml-qwen3` and
`deepseek*` templates; `chatml-qwen3` also gets `"options": {"enable_thinking": false}`. Warnings per model:
context `< 16384` (opencode's instructions are about 11 000 tokens), `slots < 2` (its title requests evict the
conversation cache), and a template not starting with `chatml-qwen` (tool-call format caveat).

### Continue — `GET /api/integrations/continue`

Returns `{file, warnings, baseUrl, apiKeyRequired}`; `?raw=true` returns just the YAML with
`Content-Type: application/yaml;charset=UTF-8` and `Content-Disposition: inline; filename="config.yaml"`.

```yaml
# Continue configuration for jllm-serve (http://localhost:8090/v1)
# Save as ~/.continue/config.yaml, or copy the models into the one you have.
name: jllm-serve
version: 1.0.0
schema: v1
models:
  - name: "qwen3-8b (jllm)"
    provider: openai
    model: qwen3-8b
    apiBase: http://localhost:8090/v1
    apiKey: jllm
    roles:
      - chat
      - edit
      - apply
    capabilities:
      - tool_use
    defaultCompletionOptions:
      contextLength: 32768
      maxTokens: 8192
    requestOptions:
      timeout: 3600 # seconds: a long first prefill on a CPU takes minutes
```

Qwen3 templates add `extraBodyProperties: enable_thinking: false`. With an API key required the line becomes
`apiKey: REPLACE_WITH_JLLM_API_KEY # the console's jllm.web.api-key`. Warnings use agent `"Continue's agent mode"`,
5000 prompt tokens and check both context and slots.

### Aider — `GET /api/integrations/aider`

Without `?file=`, returns `{"files":{".aider.conf.yml":"…",".aider.model.metadata.json":"…",
".aider.model.settings.yml":"…"},"warnings":[…],"baseUrl":…,"apiKeyRequired":…}`. `?file=conf|metadata|settings`
returns that file raw with `Content-Disposition: inline; filename="…"` and `application/yaml;charset=UTF-8` for the
two YAML files or `application/json;charset=UTF-8` for metadata; any other value is 400
`file must be conf, metadata or settings`.

`.aider.conf.yml`:

```yaml
# aider configuration for jllm-serve (http://localhost:8090/v1): save in your repository as .aider.conf.yml
model: openai/qwen3-8b
weak-model: openai/qwen3-8b
openai-api-base: http://localhost:8090/v1
openai-api-key: jllm
model-metadata-file: .aider.model.metadata.json
model-settings-file: .aider.model.settings.yml
timeout: 3600 # seconds: a long first prefill on a CPU takes minutes
show-model-warnings: false
map-tokens: 1024
```

With an API key required, the `openai-api-key` line is replaced by a comment telling the user to export
`OPENAI_API_KEY`.

`.aider.model.metadata.json` is a pretty JSON map `openai/<id>` → `{max_tokens, max_input_tokens,
max_output_tokens, input_cost_per_token:0, output_cost_per_token:0, litellm_provider:"openai", mode:"chat"}`.

`.aider.model.settings.yml`:

```yaml
# aider model settings for jllm-serve: save in your repository as .aider.model.settings.yml
- name: openai/qwen3-8b
  edit_format: diff          # "whole" when weightBytes < 4 GB
  use_repo_map: true
  examples_as_sys_msg: true
  extra_params:
    max_tokens: 8192
    # for chatml-qwen3:
    extra_body:
      enable_thinking: false # true for hard problems (much slower)
```

Warnings use agent `"aider"`, 4000 prompt tokens, and only context + template (slots do not matter to Aider).

### Cline — `GET /api/integrations/cline`

Cline has no config file, so the endpoint returns the values to enter in its "OpenAI Compatible" provider:

```json
{
  "provider": "OpenAI Compatible",
  "baseUrl": "http://localhost:8090/v1",
  "apiKey": "jllm",
  "models": [{"modelId": "qwen3-8b", "contextWindow": 32768, "maxOutputTokens": 8192, "thinkingTemplate": true}],
  "supportsImages": false,
  "supportsComputerUse": false,
  "warnings": [],
  "apiKeyRequired": false
}
```

With an API key required `apiKey` is `(your jllm.web.api-key)`. Warnings use agent `"Cline"`, 12 000 prompt tokens,
context + slots + template, plus a Qwen3 note that Cline cannot send `enable_thinking` and the user should set
`chat.thinking=false` for speed on a CPU.

YAML scalars use Java's rule: plain only when the whole string matches `[A-Za-z0-9_./:@-]+` and is not a boolean /
null / number word (`true`, `yes`, `null`, `1.5`, `1e3`, …), otherwise JSON double-quoted (`"qwen3 (jllm)"`).

## 41.7 Mapping from Java

| Java | Rust | notes |
|---|---|---|
| `web/tools/ToolsConfig.java` | `console/tools.rs` (`ToolsConfig`, `GeneralInput`) | full read/write, clamps, pretty writer, MCP entry storage |
| `web/tools/Tool.java` | `console/tools.rs::Tool` | `description_dynamic` for `Speak`'s voice note; `spec()` default |
| `web/tools/ToolRegistry.java` | `console/tools.rs::ToolRegistry`, `builtin_registry.rs::BuiltinToolRegistry` | default registry installed in `ConsoleState`; `EmptyTools` kept for tests; MCP list is empty until W5 |
| `web/api/ToolsController.java` | `console/routes.rs` (`/api/tools`, `/settings`, `/call`) | overview field order, validation messages, 404 unknown tool; `/mcp*` is the W5 501 |
| `web/tools/BuiltinTools.java` | `console/builtin_tools.rs` | web search, fetch, calculator, clock; exact schemas and messages |
| `web/tools/Html.java` | `console/builtin_tools.rs::Html` | title, `to_text`, `clean`, entities |
| `web/tools/DescribeImageTool.java` | `console/describe_image.rs` | V3 `media_chat::render` + engine `generate_media` |
| `web/chat/ImageStore.java` | `console/chat_images.rs::ChatImageStore` | 128 MiB LRU; hash-based ids |
| `web/api/ImagesController.java` | `console/routes.rs` (`POST /api/images`) | raw body, 413/400 error envelope, success id/bytes |
| `web/tools/ImageToolSupport.java`, `GenerateImageTool.java`, `EditImageTool.java` | `console/image_tools.rs` | D4 `image_api::run`, region masks, image links |
| `web/tools/GenerateVideoTool.java` | `console/video_tool.rs` | D6 `video_api::generate`, `video.enabled`, 1800 s timeout |
| `web/tools/AudioTools.java` | `console/audio_tools.rs` | SV4 `AudioModels` + `Speech` + WAV; `AudioStore` |
| `web/audio/AudioService.java`, `AudioStore.java` | `console/audio_service.rs` | clip store, settings snapshot, decoder |
| `web/images/ImageService.java`, `web/video/VideoService.java` | `console/image_service.rs`, `video_service.rs` | W4 seams: in-memory pipelines, leases, `ImageStore`/`VideoStore`, ffmpeg config cache |
| `web/api/IntegrationsController.java` | `console/integrations.rs` | origin forwarding, YAML/JSON formats, raw/file modes, warnings |

## 41.8 What differs from Java and why

* **HTTP client.** Java uses `java.net.http.HttpClient`; Rust uses `ureq` 3 with `http_status_as_error(false)` and no
  automatic redirects (so `fetch_url` checks each hop). UA, timeouts, headers and request bodies are identical.
  `fetch_url`'s private-address check resolves hosts with `ToSocketAddrs` and applies the same IPv4/IPv6 range rules
  (including IPv4-mapped IPv6); the DNS-rebinding window between the check and the connection is the same as Java's.
* **Charset decoding.** `fetch_url` decodes UTF-8, US-ASCII, Latin-1 and Windows-1252 locally; other charset names
  fall back to UTF-8 instead of Java's `Charset.forName` table (no encoding-conversion dependency was added). Most
  pages are UTF-8; this is documented as a known edge.
* **Threads.** `ToolRegistry::call` uses a standard thread per call instead of Java's virtual thread executor; a
  timed-out call is abandoned on its own thread, exactly as Java's `Future.cancel(true)` cannot stop a blocking
  HTTP call. There is no global thread pool cap; the agent timeout bounds the caller's wait.
* **Time zones.** `current_time` checks `/usr/share/zoneinfo` (and macOS's zoneinfo directory) and asks `date` under
  `TZ=<zone>` for the offset, because Rust's standard library has no IANA zone parser; fixed offsets, `UTC`/`GMT` and
  `UTC±HH:MM` are computed directly. `chrono` is used for civil-date formatting.
* **Regex.** HTML, DuckDuckGo and charsets use `fancy-regex` (the same Java-semantics engine as the tokenizer) so
  lazy `.*?`, backreferences and `(?is)` behave like Java; small helpers (`find_ranges`, `captures_ranges`) replace
  `Matcher.find`/`group`.
* **Image/video/audio services are W4 seams, not the full W6 services.** `ImageService`/`VideoService` here store
  registered pipelines, leases, stores and ffmpeg config; `LoadedModelView` kind/defaults for media models, model
  downloading/loading jobs, `/v1/images|videos|audio/*` controllers and file serving stay W6. Tests and W6 register
  pipelines with `register(...)`; without one the tools return Java's "no … model is loaded" errors. `AudioService`
  reuses the SV4 `AudioModels` registry and creates a fresh decoder per call instead of Java's keyed cache.
* **Model listing order.** `BuiltinToolRegistry` lists the ten built-ins in exactly Java's `ToolRegistry` order.
  Since MCP is W5, `/api/tools` `servers` is `[]` for now; `ToolsConfig` already reads/writes `mcpServers`.
* **JSON parsing of tool settings.** `GeneralInput::from_json` accepts Spring/Jackson's common coercions (strings
  for integer fields, null sections) and reports missing sections with Java's message; malformed JSON type errors
  may not carry Jackson's exact wording. Valid requests produce byte-identical files and overviews.
* **UTF-16 truncation.** Result truncation and `fetch_url` text cutting count UTF-16 code units like Java but never
  split a surrogate pair; a boundary cutting a 4-byte character differs from Java by one replacement character.
* **Unsafe.** All new modules carry `#![forbid(unsafe_code)]` (crate-level in `console/mod.rs`).

## 41.9 How it is checked

Unit tests live beside the modules and run in `cargo test -p jllm-server --lib`:

* `console/builtin_tools.rs`: calculator cases from `BuiltinToolsTest` (including `-2^2`, `2^3^2`, `round(pi*100)`,
  errors), DuckDuckGo HTML/lite/Instant Answer parsing, `Html::to_text`/title, private-address refusal (loopback,
  10.x, ::1, `file:`), timezone formatting and rejection.
* `console/integrations.rs`: `IntegrationsYamlTest` scalars and the context/slot/template warning branches.
* `console/tools.rs`: default/clamped settings, validation messages, exact pretty file output, MCP server round-trip.

`tests/console_tools.rs` (8 tests) runs a real `ConsoleServer`:

| test | checks |
|---|---|
| `web_api_tools_matches_java_web_api_test` | `/api/tools` names/order/settings/file, calculator call, 404 unknown tool, settings validation/update/disable, MCP 501 |
| `builtin_tools_and_local_http_fetch` | blank query, `current_time`, private-address refusal over HTTP, local redirect/HTML/text/truncation/unsupported/404 fetch, settings toggle |
| `console_chat_uses_the_builtin_registry_by_default` | `/api/chat` offers selected built-ins in registry order, runs `calculator` through the loop, sees result `6*7 = 42`, answers `It is 42.`; disabled tool disappears from `start.tools` |
| `integrations_match_java_configs` | 409 without a model; exact opencode JSON, Continue YAML, Aider conf/metadata/settings, Cline values; raw headers; baseUrl/proxy/query handling; warnings; API-key mode |
| `image_upload_and_image_tools` | same picture keeps id, garbage 400, oversize 413, absent-model and argument errors, tiny-sd `generate_image` + region `edit_image` via `/api/tools/call` (skips if `fixtures/media/diffusion/repo/tiny-sd` is absent) |
| `describe_image_uses_a_vision_projector_and_media_chat` | uploads a PNG built from the tiny vision RGB fixture, opens `VisionContext` on `mmproj-tiny-vl.gguf`, registers a scripted embedding model, calls `describe_image` and gets `cat` (skips if tiny vision fixtures are absent) |
| `audio_tools_transcribe_and_speak_with_fakes` | absent SP/TTS errors, fake STT transcription with timestamps, fake tone TTS speak output and stored clip, default/unknown voice, speed/text errors, dynamic voices description |
| `generate_video_tool_with_tiny_pipeline_and_disabled_switch` | absent-model error, tiny-sd + tiny-motion-adapter `generate_video` (webp setting), 65x65 validation error, `video.enabled=false` hides the tool and direct call refuses (skips if tiny video fixtures are absent) |

Runs in this tree (`rust/`):

```text
cargo build --workspace
cargo test -p jllm-server          # 46 lib tests + 8 console_tools + 10 api + 24 connection + 8 console
                                   # + 4 console_cancel + 4 console_chat + 3 console_kv + 6 console_openai
                                   # + 4 console_paged + 1 differential + 9 media, all passed
cargo clippy -p jllm-server --all-targets
```

## 41.10 What is left

* **W5 (MCP).** The MCP client (stdio, HTTP, SSE), `/api/tools/mcp*` routes (currently 501 `WP W5`), live server
  status in `/api/tools` `servers`, MCP tool sources in `available()` / `describe()`, and connecting/draining servers
  on settings changes. `ToolsConfig` already stores and returns `mcpServers` entries.
* **W6 (media controllers and model management).** Loading/unloading image, video and audio models through
  `ModelManager`/jobs, `/api/models/loaded` media views with `kind`/`defaults`, `/api/audio/*`, `/api/video/*`,
  `/v1/images/*` (including `/v1/images/files/<id>.png`), `/v1/videos/*`, `/v1/audio/*`, reference-image uploads,
  and the wiring that registers real pipelines into `ImageService`/`VideoService` and audio models into
  `AudioService`. Until then those endpoints return explicit `Unsupported(... WP W6)` and the media tools work only
  with models registered programmatically (tests use the committed tiny fixtures or fakes).
* **W7 (front end).** No static asset changed; the existing Tools tab and integration buttons talk to these routes
  once W5/W6 fill in their parts.
* **Known edges.** Non-UTF-8/Latin-1/CP-1252 charsets in `fetch_url` fall back to UTF-8; `current_time` with no
  `TZ` env relies on `/etc/localtime` or `/usr/share/zoneinfo`; tool-setting malformed-type errors do not copy
  Jackson's wording; UTF-16 truncation avoids splitting surrogate pairs; `AudioService` does not cache the ffmpeg
  decoder between calls.
