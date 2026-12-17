# 42 Console media: image, video and audio controllers

This chapter covers work package **W6** of
[docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages): the Rust port of the media parts of the
`jllm-web` console — `ImageGenerationController`, `ImagesController`, `ImageService`, `ImageStore`,
`VideoGenerationController`, `VideoService`, `AudioController`, `AudioService`, `AudioStore`, the image, video and
audio chat tools (`ImageToolSupport`, `GenerateImageTool`, `EditImageTool`, `GenerateVideoTool`, `AudioTools`,
`DescribeImageTool`), and the media branches of `ModelManager` (image/video/audio load jobs, downloads and
`/api/hub/inspect`). The pages themselves are described in
[docs/29](../../docs/29-web-console.md); the engine's media protocols are
[29 Image pipeline](29-image-pipeline.md), [34 Video pipeline](34-video-pipeline.md) and
[22 Audio protocol, text-to-speech and the API glue](22-audio-transcriber-tts.md). The shared management routes are
[32 Console backend](32-console.md); console chat and tools are [39 Console chat](39-console-chat.md).

| | | where |
|---|---|---|
| [42.1](#421-in-plain-words) | a studio with three workbenches and a gallery | |
| [42.2](#422-modules-and-routes) | files, routes, shared state and the API-key rule | `crates/jllm-server/src/console/` |
| [42.3](#423-images) | generation, edits, masks, streaming, files and the picture store | `image_controller.rs`, `image_service.rs`, `image_store.rs`, `images_controller.rs` |
| [42.4](#424-video) | AnimateDiff clips, GIF / WebP / MP4, encode, streaming and the clip store | `video_controller.rs`, `video_service.rs` |
| [42.5](#425-audio) | transcription, translation, speech, the clip store and audio models | `audio_controller.rs`, `audio_service.rs`, `audio_store.rs` |
| [42.6](#426-model-management-and-hubinspect) | media load/download jobs, unloading, local listings and `RepoInfo` | `model_manager.rs`, `routes.rs` |
| [42.7](#427-chat-tools) | the five media tool implementations and their schemas | `media_tools.rs` |
| [42.8](#428-mapping-from-java) | class-by-class translation table | |
| [42.9](#429-what-differs-from-java-and-why) | Rust-specific seams and small differences | |
| [42.10](#4210-how-it-is-checked) | the ported web tests and the tiny fixtures | `tests/console_media.rs` |
| [42.11](#4211-what-is-not-done) | what is left to W4/W5 or external models | |

---

## 42.1 In plain words

🧸 The console is a studio with three workbenches beside the text chat:

* **Pictures** — a person describes a scene, and a loaded Stable Diffusion pipeline paints it. They may also hand
  in an existing picture (or only a rectangle of it) to change it into something else. Finished pictures are put
  in a small **gallery**; the URL `/v1/images/files/<id>.png` is the ticket to look at one, and works in an `<img>`
  tag without an API key because an image tag cannot send one.
* **Video** — a loaded AnimateDiff motion adapter turns text into a few frames; an encoder packs the frames as WebP
  or GIF without external tools, or as MP4 with `ffmpeg`. The same workbench can take a list of pictures and turn
  them into a clip (the browser editor's export button).
* **Audio** — a recording is sent to Whisper for a transcript (JSON, text, SRT, VTT, verbose JSON, or a stream of
  events as each 30-second window is read); text-to-speech turns a sentence into a WAV or compressed file. Uploaded
  and generated clips live in a short-lived clip box (`/api/audio/files/<id>`), which the chat tools can name.

A single **reception desk** (`ModelManager`) also serves this studio: loading a diffusers folder or a motion adapter
is a `LOAD` job just like a text model; if the folder is a Whisper checkpoint or an OuteTTS model, the job hands it
to the audio registry instead of the text loader. A **lookup desk** (`/api/hub/inspect`) can tell before a download
which Hub files belong to a diffusers pipeline or a motion adapter (and which base model a video adapter needs).

## 42.2 Modules and routes

📐 New modules live in `crates/jllm-server/src/console/` and wrap the merged media crates (`jllm-media` D4/D6/A3–A5):

| module | Java origin | role |
|---|---|---|
| `image_controller.rs` | `images/ImageGenerationController.java` | `/v1/images/generations`, `/edits` (JSON or multipart), `/v1/images/files/<id>.png` |
| `image_service.rs` | `images/ImageService.java` | loaded `ImagePipeline`s, leases, views, unload, `/api/models/loaded` |
| `image_store.rs` | `chat/ImageStore.java` | uploaded chat pictures (`img-<12 hex>`), 128 MB LRU |
| `images_controller.rs` | `api/ImagesController.java` | `POST /api/images` |
| `video_controller.rs` | `video/VideoGenerationController.java` | `/v1/videos/generations`, `/encode`, `/v1/videos/files/<id>.<ext>` |
| `video_service.rs` | `video/VideoService.java` | loaded `VideoPipeline`s, `VideoStore`, cached `ffmpeg` resolution |
| `audio_controller.rs` | `audio/AudioController.java` | `/v1/audio/transcriptions`, `/translations`, `/speech`, `/api/audio/models`, `/voices`, `/files` |
| `audio_service.rs` | `audio/AudioService.java` | A5 `AudioModels`, `AudioDecoder` cache, settings snapshot |
| `audio_store.rs` | `audio/AudioStore.java` | 16-hex-id WAV clips, 512 MB / 6 h LRU |
| `media_http.rs` | shared bits of `ChatSupport.Sse` and `ClientGone` | lazy SSE start, error event, base URL, Java rounding |
| `media_tools.rs` | `tools/ImageToolSupport.java`, `GenerateImageTool.java`, `EditImageTool.java`, `GenerateVideoTool.java`, `AudioTools.java`, `DescribeImageTool.java` | W3 `Tool` implementations, ready for W4/W5 registration |

`ConsoleState` now holds `chat_images: Arc<Mutex<ImageStore>>`; the three services are owned by `ModelManager`
(`images()`, `videos()`, `audio()`) so `/api/models/loaded`, `/v1/models`, `/api/status`, `/api/models/local` and
`DELETE /api/models/loaded` see all model kinds in one place. `ConsoleServer::images()`, `videos()`, `audio()` and
`chat_images()` expose them for tests.

**Routes** (dispatched from `console/routes.rs::handle`, after the API-key filter and before the generic `/api/`
and `/v1/` handlers):

| Method and path | behaviour |
|---|---|
| `POST /v1/images/generations` | `ImageApi.run` through the loaded model; `stream: true` sends SSE |
| `POST /v1/images/edits` | image-to-image (`image`) or inpainting (`image` + `mask`), JSON base64/data URL or multipart |
| `GET /v1/images/files/<id>.png` | PNG bytes, `Cache-Control: private, max-age=3600`; public capability for GET |
| `POST /v1/videos/generations` | `VideoApi.generate`; `video.enabled=false` answers 404 `code: disabled` |
| `POST /v1/videos/encode` | frames (base64/data URLs) to a WebP / GIF / MP4 file; needs no model |
| `GET /v1/videos/files/<id>.<ext>` | clip bytes with the clip's `mime_type`; public capability for GET |
| `POST /v1/audio/transcriptions`, `/translations` | multipart file + fields through A5 `AudioApi`; `stream=true` SSE |
| `POST /v1/audio/speech` | JSON body through A5 `AudioApi.speech` |
| `GET /api/audio/models` | loaded audio models: `id, kind, source, backend, description, loadedAt, loadSeconds`, plus TTS `voices, sampleRate` or STT `multilingual, languages` |
| `GET /api/audio/voices?model=` | `{model, voices, sampleRate}`; 404 `{"error":...}` without a TTS model |
| `POST /api/audio/files?label=` | raw WAV/AIFF/AU bytes → `{id, seconds, sampleRate, bytes, label, url}`; garbage 400 |
| `GET /api/audio/files/<id>`, `DELETE ...` | WAV bytes (`audio/wav`, inline filename); delete `{deleted: bool}` |
| `POST /api/images` | raw picture bytes (PNG/JPEG/GIF/BMP) → `{id, bytes}`; over `vision.max-image-bytes` 413 |
| `/v1/models`, `/api/models/loaded` | text models plus image (`kind: "image"`), video (`kind: "video"`) and audio (`speech-to-text` / `text-to-speech`) entries |
| `/api/status` | counts text + image + video models; adds image and video weights to `weightBytes` |

Errors on the OpenAI media routes use the OpenAI-style envelope
`{"error":{"message":...,"type":"invalid_request_error"|"server_error","code":...}}`; `/api/audio/files` upload
and `/api/audio/voices` errors use the plain `{"error":"..."}` shape of the controller; management routes keep
`{"error":"..."}` from W1/W2. The API-key filter (`jllm.web.api-key`) protects every `/v1/**` and `/api/**` route;
only `GET /v1/images/files/*` and `GET /v1/videos/files/*` are public capabilities.

## 42.3 Images

🧸 A request says what to draw, how many pictures, what size, how many denoising steps, a guidance number, a seed
and a scheduler. The pipeline paints each picture with seed `seed + k`, and the controller puts it either inline as
base64 (`response_format: "b64_json"`, the default) or in the in-memory gallery (`response_format: "url"`), yielding
`http://<host>/v1/images/files/<24 hex>.png`. A seeded repeated request yields byte-identical pictures.

📐 `POST /v1/images/generations` (JSON or multipart) and `/v1/images/edits`:

* Content-Type `application/json` (case-insensitive, `; charset` allowed) or `multipart/form-data`; anything else
  is `415 {"error":{"message":"Content-Type must be application/json or multipart/form-data","type":"invalid_request_error"}}`.
  Broken JSON / multipart is `400 invalid request body: ...`.
* Multipart text fields are coerced to numbers/booleans by `field()` (Java's `stream`, `preview`, `n`, `steps`,
  `seed`, `clip_skip`, `partial_images`, `guidance`, `guidance_scale`, `strength`); unparseable text stays a string.
  Each file part is capped at `vision.max-image-bytes` (default 33,554,432) and each text part at 1 MiB; over the
  limit is `413` naming the part/limit. Query parameters (a container's parameter map) fill fields not present as
  parts.
* `model` picks a loaded image model by id; when the field is absent or unknown and exactly one image model is
  loaded, that one is used. None → `404 model_not_found` with Java's message `no image model is loaded: load one in
  the web console (Models tab), e.g. stabilityai/sd-turbo`; several with an unknown id names `image model '<id>' is
  not loaded; loaded: ...`.
* `ImageApi.run` validates `prompt` (required unless an edit has an image), `n` 1..10, `response_format`
  `b64_json`|`url`, `size` (`auto` or `WxH`, multiple of the model's `size_multiple`, default auto; an input image
  keeps its rounded size, up to 1024 on a side), `steps`, `guidance`/`guidance_scale`, `seed` (random in
  `[0, 2^31)` when omitted), `scheduler`, `clip_skip`, `strength` (default 0.8, 0.35 with `upscale > 1`, 1.0 with a
  mask), `image`/`mask` as base64 or `data:` URLs (URLs are refused: the server does not fetch on request),
  `upscale` 1..4, `negative_prompt`, and `stream` / `preview` / `partial_images`.
* Edits require an image (`image is required`); a mask requires an image (`a mask needs an image`). The uploaded
  mask's white (or transparent alpha) area is repainted.
* The response keeps Java's key order:
  `{created, model, data:[{url|b64_json, seed, width, height, revised_prompt?}], usage:{images, steps}, timing:{seconds, text_s, unet_s, vae_s}}`.
  `revised_prompt` is present only for a non-blank prompt. Timings come from the D4 `ImagePipeline` (`*_ns / 1e9`).

**Streaming** (`"stream": true`): headers are sent lazily on the first event by `media_http::SseState`:
`Content-Type: text/event-stream;charset=UTF-8`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`. Events are
`data: <compact JSON>\n\n`:

| event | keys in order | when |
|---|---|---|
| `image_generation.progress` | `type, image, step, steps` | each step reported by the pipeline |
| `image_generation.partial_image` | `type, image, step, steps, width, height, b64_json` | after progress when `preview` is true (default) and `partial_images > 0` |
| `image_generation.completed` | `type, image, ...item keys` | one per finished image (`url`/`b64_json`, `seed`, `width`, `height`, `revised_prompt`) |
| `image_generation.done` | `type, usage, timing, model` | end of request, followed by `data: [DONE]` |
| `error` | `type, error:{message, type}` | failure after the stream started, followed by `data: [DONE]` |

A validation error before the first event is an ordinary JSON 400. A cancelled pipeline returns
`{created, model, data: [], cancelled: true}` as Java does.

**Worked request** (tiny-sd, CPU):

```sh
curl -s localhost:8090/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"prompt":"a cat on a sofa","n":2,"size":"64x64","steps":2,"guidance":4,"seed":5,"scheduler":"euler_a"}'
# 200
# {"created":1760000000,"model":"tiny-sd","data":[
#   {"b64_json":"iVBORw0K...","seed":5,"width":64,"height":64,"revised_prompt":"a cat on a sofa"},
#   {"b64_json":"iVBORw0K...","seed":6,"width":64,"height":64,"revised_prompt":"a cat on a sofa"}],
#  "usage":{"images":2,"steps":2},
#  "timing":{"seconds":0.21,"text_s":0.02,"unet_s":0.16,"vae_s":0.03}}
```

with `"response_format":"url"` the data item is `{"url":"http://localhost:8090/v1/images/files/<24 hex>.png",
"seed":1,"width":64,"height":64,"revised_prompt":"a dog"}`, and `GET /v1/images/files/<id>.png` returns the PNG
without an API key.

**Picture store and services.** `ImageService` keeps loaded pipelines in insertion order; a request takes a lease
(`ImageLease`), counts its generated images (`generatedTokens` in the view), and unloading waits up to 120 s for
running leases while new requests get `503 model_unavailable`. `ImageStore` keeps up to 128 pictures / 512 MB,
with 24 lowercase hex ids from `/dev/urandom`; `get` marks an entry most recently used and the oldest entries are
evicted when either budget is exceeded. `POST /api/images` (chat upload) decodes the picture with
`vision.image-max-pixels` and stores it under `img-<first 12 hex of Rgb.hash()>` in the separate 128 MB chat store,
answering `{"id":"img-…","bytes":N}`; bad pixels are `400`, over `vision.max-image-bytes` is `413`. Both views
(`ImageView` / `VideoView`) expose the text-model fields plus `kind`, `defaults`, `sizeMultiple`, `inpaintUnet` and
`memoryBytes`.

## 42.4 Video

🧸 Video is AnimateDiff on top of a Stable Diffusion 1.x pipeline. The controller accepts a prompt, frame count
(default 16, capped by the motion adapter), fps, size, steps, guidance, seed and output format (`webp`, `gif`, `mp4`
or `auto`), encodes each clip with D6's `VideoEncoder`, and either returns it as base64 or stores it in `VideoStore`
for `/v1/videos/files/<id>.<ext>`. `POST /v1/videos/encode` does only the encoding step, without any loaded video
model, so the browser editor can export edited frames.

📐 Routes:

* `POST /v1/videos/generations` (JSON only; wrong Content-Type is `415 Content-Type must be application/json`).
  If `video.enabled` is false the route is `404 {"error":{"message":"video generation is switched off
  (video.enabled=false)","type":"invalid_request_error","code":"disabled"}}`, checked before parsing.
* `VideoApi.generate` accepts `n` 1..4, `response_format` `b64_json`|`url`, `output_format`/`format` (default
  `video.format`, normally `auto`; `auto` is MP4 when `ffmpeg` resolves and `video.ffmpeg` is not `off`, otherwise
  WebP), `size`, `num_frames`/`frames`, `fps` (0..60), `steps`, `guidance`/`guidance_scale`, `seed`, `scheduler`,
  `clip_skip`, `negative_prompt`, `include_frames` (`png`/`jpeg`/`false`), `stream`/`preview`.
* A clip item has `url|b64_json, format, mime_type, width, height, frames, fps, duration, bytes, seed,
  revised_prompt, [frame_images]`. The response is `{created, model, data, usage:{videos, frames, steps},
  timing:{seconds, text_s, unet_s, vae_s, encode_s}}`.
* `POST /v1/videos/encode` takes `frames` (1..256 base64/data-URL pictures, resized to the first frame's size, at
  most 4096 a side), `fps` (default 8), `response_format`, `output_format`; it returns
  `{created, model:"jllm-video-encoder", data:[item], timing:{seconds}}`. Empty frames, bad base64 or bad fps are
  400.
* `GET /v1/videos/files/<id>.<ext>` returns the stored clip with its MIME type and `Cache-Control: private,
  max-age=3600`; unknown/evicted ids are 404 `not_found`.

**Streaming** follows the image controller's headers. Events are `video_generation.progress` (`type, video, step,
steps`), `video_generation.partial_image` (`type, video, step, steps, width, height, b64_json`),
`video_generation.decoding` (`type, video, frame, frames`), `video_generation.completed` (`type, video, ...item`),
then `video_generation.done` (`type, usage, timing, model`) and `data: [DONE]`; a failure after start emits `error`
and `[DONE]`.

**Services.** `VideoService` mirrors `ImageService`: `VideoLoaded` holds the `VideoPipeline` behind a mutex with a
lease gate, `configured ffmpeg` is resolved once per setting string in `VideoService.config` (cached in a map),
and the clip store `VideoStore` keeps 32 clips / 512 MB. Views report `description` as `"<pipeline description>
(base <video.base-model>)"`, `quant` `f16`/`f32` from the description, and `defaults` from `VideoPipeline.info()`.

**Worked request** (tiny-sd + tiny-motion-adapter):

```sh
curl -s localhost:8090/v1/videos/generations -H 'Content-Type: application/json' \
  -d '{"prompt":"a balloon over a hill","size":"64x64","num_frames":4,"fps":8,"steps":2,"seed":5,
       "output_format":"webp","include_frames":"jpeg"}'
# 200 with data[0] = {"b64_json":"UklGR...","format":"webp","mime_type":"image/webp",
#   "width":64,"height":64,"frames":4,"fps":8.0,"duration":0.5,"bytes":...,"seed":5,
#   "revised_prompt":"a balloon over a hill","frame_images":["/9j/4AAQ...", ...]},
#   usage":{"videos":1,"frames":4,"steps":2}
```

## 42.5 Audio

🧸 Upload a recording and the console hands it to `AudioApi` (A5) and Whisper (A2/A3); the result is text, a
subtitle file, a verbose JSON or an SSE stream of progress/segments. Send text to `/v1/audio/speech` and OuteTTS
(A4) writes speech through the WavTokenizer codec and optional WavEncoder. The console's own `/api/audio/*` routes
list loaded audio models, the voices of a speech model, and keep short WAV clips for chat messages (`[audio:ID]`).

📐 The OpenAI routes follow `AudioApi` exactly (see [22 Audio protocol](22-audio-transcriber-tts.md)):

* `POST /v1/audio/transcriptions` and `/translations` require `multipart/form-data` with a `file` part and text
  fields `model`, `language`, `prompt`, `response_format` (`json|text|srt|vtt|verbose_json`, default `json`),
  `temperature` (0..1), `timestamp_granularities[]` (`word` adds word timings) and `stream=true`. The upload limit
  is `audio.max-upload-mb` (default 100); over it is `413` with `code: file_too_large` before decoding. A missing
  model is `404 model_not_found`; a bad format/temperature/file/English-only translation is a 400 `Reply` with
  `error.message/type/param/code`. `translations` implies `translate=true`. Repeated `timestamp_granularities[]`
  values are joined with commas. `stream=true` emits `transcript.progress`, `transcript.text.segment` and
  `transcript.text.done` (with the verbose transcript) as `data:` events, ending in `data: [DONE]`; errors after
  start are an `error` event.
* `POST /v1/audio/speech` requires `application/json` (`415` otherwise), validates `input`, `response_format`
  (`wav|pcm|mp3|opus|aac|flac`, default `wav`), `speed` 0.25..4, `voice` (a known model voice or `default`),
  `temperature`, `seed`, and calls `AudioApi.speech`, which splits long text, synthesizes with `Speech::synthesize_long`
  and encodes; compressed formats need `audio.ffmpeg` (else a clear 400). `Content-Type` is `AudioEncoder`'s type
  with `rate=<model sample rate>` for PCM.
* Console routes:
  * `GET /api/audio/models` returns `[]` with none loaded; otherwise objects in load order with `id, kind,
    source, backend, description, loadedAt, loadSeconds` plus `voices` / `sampleRate` for TTS or `multilingual` /
    `languages` for STT.
  * `GET /api/audio/voices?model=` returns `{model, voices, sampleRate}`, or `404 {"error":"..."}`.
  * `POST /api/audio/files?label=` reads raw WAV/AIFF/AU, computes duration, stores a clip and returns
    `{id, seconds, sampleRate, bytes, label, url:"/api/audio/files/<id>"}`; invalid audio is
    `400 {"error":"not a WAV, AIFF or AU file: ..."}`.
  * `GET /api/audio/files/<id>` sends `audio/wav` with `Content-Disposition: inline; filename="<id>.wav"`, unknown
    ids are `404 {"error":"no audio clip ..."}`
  * `DELETE /api/audio/files/<id>` always 200 `{"deleted":true|false}`.
  * Wrong methods on the audio routes answer 405; wrong Content-Types answer 415.
* `AudioStore` is bounded by 512 MB and a 6-hour TTL: every `put` removes expired clips and least-recently-used
  clips until the budget fits (keeping one), ids are 16 lower-case hex characters, `get` refreshes recency.
* `AudioService` caches one `AudioDecoder` keyed by `audio.ffmpeg|audio.max-seconds` from `AudioSettings::of`,
  maps STT/TTS kind errors from `jllm-media`'s `AudioModelError` to 404 `model_not_found`, and releases all models on
  drop.

**Worked request** (tiny-whisper, `audio.backend=cpu`):

```sh
curl -s localhost:8090/v1/audio/transcriptions \
  -F file=@a.wav -F model=whisper-1 -F response_format=verbose_json \
  -F 'timestamp_granularities[]=word'
# 200 {"task":"transcribe","language":"english","duration":1.5,"text":"...","segments":[...],
#      "language_probabilities":{...},"words":[...]}
```

## 42.6 Model management and `/api/hub/inspect`

📐 `ModelManager` gained the three media services (`images`, `videos`, `audio`):

* `load` checks video first (`VideoModels.isAdapterDir` / Hub `looksLikeAdapter` + `config.json`), then image
  (`model_index.json` in a local folder or Hub listing), otherwise the text path. A video load requires
  `video.enabled=true` else `409 video generation is switched off (video.enabled=false)`. Both media paths reject
  duplicate ids and an in-progress load job with the same `409` messages as text models, then spawn the one
  single-thread load job. The image job downloads only missing diffusers components via `DiffusersRepo`, then loads
  `ImageModels` and registers the pipeline in `ImageService`; the video job fetches the adapter (config + fp16 or
  plain safetensors) and its `video.base-model` diffusers folder, then loads `VideoModels` and registers in
  `VideoService`. Load-time settings snapshots contain `image.*` or `video.*` keys whose scope is `LOAD`.
* The text load path (after any download, phase `loading`) calls `AudioService::is_audio(path)`; a Whisper or
  OuteTTS folder is loaded by `AudioModels.load` (with `audio.backend`, `audio.threads`, `audio.resident-mb`,
  `audio.metal.decoder`, `audio.tts.*`) and logged as `Loading <id> (<repo>) as an audio model` /
  `Loaded <id>: <kind>, <backend>`.
* `download` (no load) has media branches too: video adapter (+ base model diffusers files) and image diffusers
  files; progress estimates use `Job::expect` with the selected files.
* `inspect(source, revision)` now returns `RepoInfo` fully: `diffusers` is true when the listing has
  `model_index.json`, `imageFiles` lists the files `DiffusersRepo.select` would fetch (fetched `model_index.json`
  parsed from a unique temp folder); a motion adapter repository (`config.json` + diffusers weights, no
  `model_index.json`, and a fetched `config.json` with `_class_name: "MotionAdapter"`) sets `video: true` and
  `imageFiles` to `config.json` plus the fp16 (if present) or plain safetensors file; `gguf` is false for both;
  temp folders are removed afterwards. A local `.gguf` source is still the 400 `a local file: nothing to look up on
  the Hub`.
* `unload` checks image, video then audio services before text models; each service's unload waits for leases and
  logs `Unloaded <id>`. `local_models` collects `loadedAs` users from all four registries, so a local folder in use
  by an image, video or audio model is protected from deletion.

## 42.7 Chat tools

📐 `console/media_tools.rs` implements Java's built-in media tools on the W3 `Tool` trait:

| factory | tools | behaviour |
|---|---|---|
| `media_tools::image_tools(images)` | `generate_image`, `edit_image` | run `ImageApi.run` with `response_format: "url"`, return Markdown `![generated image N](/v1/images/files/<id>.png)`; `edit_image` accepts a link, `strength` clamped 0.05..1, and an optional `region` turned into a white-on-black PNG mask; missing model/picture errors match Java |
| `media_tools::video_tool(videos, settings)` | `generate_video` | refuses when `video.enabled=false`, runs `VideoApi.generate` with URL response and returns the `![generated video](...)` text; timeout at least 1800 s |
| `media_tools::audio_tools(audio)` | `transcribe_audio`, `speak` | accepts `[audio:ID]` or bare id in the clip store; formats optional timestamp prefixes; `speak` resolves a TTS model, validates voice/speed and stores a WAV clip returning `Spoke N characters (X.X s of audio). [audio:<id>]`; description adds `Voices: a, b (omit voice for the default).` when a TTS model is loaded |
| `media_tools::describe_image_tool(models, settings, chat_images, config)` | `describe_image` | picks a vision model, loads an `img-…` upload or URL/data URL under the fetch rules, renders `MARK + question` through `MediaChat`, samples `(0.2, top_k 20, top_p 0.9, repetition 1.05, max_tokens ≤ 512)` and returns the stripped text or `(the vision model returned no text)` |

W4/W5 own the tool registry and `/api/tools*` endpoints; W6 provides the factories registered by the default W4 registry; `console/tools.rs`,
`console/chat.rs` and `console/tool_call_format.rs` untouched. The factory functions are the hand-off point for the
registry to add these tools.

## 42.8 Mapping from Java

| Java | Rust |
|---|---|
| `web/images/ImageGenerationController` | `console/image_controller.rs` (`handle`) |
| `web/images/ImageService`, `Loaded`, `View`, `Lease` | `console/image_service.rs` (`ImageService`, `ImageLoaded`, `ImageView`, `ImageLease`) |
| `diffusion/ImageStore` (pipeline store) | `jllm-media::diffusion::image_store::ImageStore` owned by `ImageService` |
| `web/chat/ImageStore` (chat uploads) | `console/image_store.rs` (`ImageStore`) |
| `web/api/ImagesController` | `console/images_controller.rs` |
| `web/video/VideoGenerationController` | `console/video_controller.rs` |
| `web/video/VideoService`, `Loaded`, `View`, `Lease`, `Config` | `console/video_service.rs` |
| `diffusion/VideoStore` | `jllm-media::diffusion::video_store::VideoStore` owned by `VideoService` |
| `web/audio/AudioController` | `console/audio_controller.rs` |
| `web/audio/AudioService` | `console/audio_service.rs` (wraps `jllm-media::audio::AudioModels`) |
| `web/audio/AudioStore`, `Clip` | `console/audio_store.rs` |
| `web/tools/ImageToolSupport`, `GenerateImageTool`, `EditImageTool`, `GenerateVideoTool`, `AudioTools`, `DescribeImageTool` | `console/media_tools.rs` |
| `web/models/ModelManager` media branches & `inspect` | `console/model_manager.rs` |
| `web/openai/OpenAiController` `/v1/models` media entries | `console/routes.rs::handle_v1` |
| `web/api/ManagementController` status/loaded | `console/routes.rs` (`status_value`, `/api/models/loaded`) |

## 42.9 What differs from Java and why

* **Locking without `unsafe`.** Java uses `ReentrantReadWriteLock` for image/video leases and synchronized methods
  for the registry. Rust uses `Mutex` + `Condvar` lease gates (`active` count, `closing` flag) and a
  `Mutex<Vec<Arc<Loaded>>>` registry; the pipeline itself is `Mutex<Option<Pipeline>>` so unload drops the heavy
  network objects inside the service rather than requiring self-referential lifetimes. Behaviour (503 while
  unloading, 120 s wait, cancellation observed by the pipeline/events trait) is the same.
* **Stores.** `ImageStore`, `VideoStore` and `AudioStore` use `Vec` LRU order instead of Java's access-ordered
  `LinkedHashMap`; access refreshes move the hit to the end and eviction keeps the same budgets. The chat
  `ImageStore` and the generated-picture `ImageStore` are separate types, as in Java.
* **SSE writer.** `media_http::SseState` replaces `ChatSupport.Sse` for media controllers, using the SV1
  `Response::start_stream` writer; headers and event framing are identical. Client-gone detection is the SV1
  request cancellation flag (`Request::cancel`) instead of Tomcat's coyote probe.
* **Audio streaming headers** use `text/event-stream;charset=UTF-8` (Tomcat's result of
  `setContentType("text/event-stream")` + `setCharacterEncoding("UTF-8")`) and 405/415 checks where Spring's
  `consumes` annotations used to answer before the controller method ran.
* **Media tools are factories** registered in the default W4 `BuiltinToolRegistry`; the
  `Speak` description is recomputed dynamically (cached and leaked only when it changes) so a TTS model loaded
  after startup appears in the voice note.
* **Settings names** are untouched: `vision.max-image-bytes`, `vision.max-image-pixels`, `image.*`, `video.enabled`,
  `video.ffmpeg`, `video.format`, `video.base-model`, `video.backend`, `video.precision`, `video.decode-chunk`,
  `audio.backend`, `audio.threads`, `audio.resident-mb`, `audio.ffmpeg`, `audio.max-seconds`,
  `audio.max-upload-mb`, `audio.tts.max-chars`, `audio.tts.*`, `audio.stt.*`, `hub.endpoint`, `hub.timeout-ms`.

## 42.10 How it is checked

`crates/jllm-server/tests/console_media.rs` ports the three Java web test classes and exercises the new paths on
committed tiny fixtures; every test prints `SKIPPED:` and returns when its fixture is absent (large real models are
never needed):

* `images_api_edits_streaming_models_and_tools` (port of `ImagesApiTest`): no-model 404, seeded base64 generation and
  PNG decode, determinism, URL fetch without API key, 404 unknown file, SSE progress/partial/completed/done,
  JSON edit, multipart inpainting with mask, missing image 400, oversized multipart text field 413, validation 400s,
  401/415, `/v1/models` and `/api/models/loaded` image entries, `generate_image`/`edit_image` tool runs and unload.
* `videos_api_encode_streaming_models_and_tool` (port of `VideosApiTest`): WebP/GIF generation with `include_frames`,
  duration/usage checks, determinism, MP4 when `ffmpeg` is present (skipped with a message otherwise), URL/files,
  SSE progress/partial/decoding/completed/done, `/v1/videos/encode` and validation, `/v1/models`,
  `/api/models/loaded` video defaults, `generate_video` tool and error.
* `audio_api_transcribe_stream_speech_clips_models_and_tools` (port of `AudioApiTest`): empty audio models, 404
  model errors, malformed speech JSON 400, tiny-whisper STT loaded through `AudioService`, `/api/audio/models` and
  `/v1/models` entries, JSON/verbose/SRT/VTT/stream transcription, invalid format/missing file/English-only
  translation/mp3 garbage 400s, clip upload/download/delete and bad upload 400, `transcribe_audio`/`speak` tool
  results/errors, unload, and `/api/audio/voices` 404.
* `media_model_load_and_unload_jobs_from_local_folders`: copies tiny-sd, tiny-motion-adapter and tiny-whisper into
  a temp `model.dir`; verifies HTTP `LOAD` jobs for image, video (on `video.base-model`) and audio detection
  (Whisper handed to `AudioService`), the resulting `/v1/models` / `/api/models/loaded` kinds, defaults and unload.
* `chat_image_upload_and_describe_tool_validation`: `POST /api/images` decodes a PNG into an `img-<12 hex>` id
  with the byte count, garbage is 400, and `describe_image` reports `no vision model is loaded` / missing `image`.
* `hub_inspect_lists_diffusers_and_motion_adapter_image_files`: a local fake Hub serves a diffusers listing plus
  `model_index.json` and a motion-adapter listing plus `config.json`; checks `/api/hub/inspect` sets
  `diffusers`/`video`/`gguf` and returns the exact `imageFiles` selection (fp16 preference, skipped safety components).
* `hub_download_jobs_for_image_and_adapter`: `/api/models/download` on the fake Hub downloads every selected
  diffusers file of `org/sd` into `model.dir/org_sd`, and the motion adapter (config + weights) into
  `model.dir/org_adapter` on a local `video.base-model`.
* `media_model_validation_and_inspect_local_errors`: local adapter is listed as `video-adapter`; `video.enabled=false`
  refuses a load with 409; `/api/hub/inspect` on a local `.gguf` is 400.

`cargo test -p jllm-server` also re-runs W1/W2's updated `tests/console.rs`, where the old `501 WP W6` expectations
for `/api/audio/models` and `/v1/images/generations` now assert the real behavior (`200 []` and 404
`model_not_found`). The SV4 protocol tests in `tests/media.rs` remain unchanged because they exercise the engine's
own `ApiServer` routes.

## 42.11 What is not done

* The `/api/tools` listing and `/api/tools/call` endpoint (Java `ToolsController`) belong to W4; W6 provides the
  media `Tool` factories and leaves `console/tools.rs` as the seam.
* Real large models (SDXL, AnimateDiff with real weights, Whisper small/medium, OuteTTS + WavTokenizer codec) are
  not present in the checkout; those tests skip with a clear message. The Rust code paths call the same D4/D6/A4/A5
  loaders which have their own fixture-or-skip tests.
* Metal diffusion (`Devices::open("auto")` may pick Metal when available) is inherited from D4/D6; there is no
  W6-specific GPU test. Tests pin CPU where determinism matters.
* Java's web page JavaScript (W7) is unchanged; no static assets were edited.
