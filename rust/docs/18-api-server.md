# 18 API server: OpenAI endpoints, structured output, media routes

This chapter covers `crates/jllm-server` as of work packages SV2, SV3 and SV4: the port of
`server/ApiServer.java` (741 lines), `server/OpenAiFeatures.java` (421), `server/ImageHttp.java`,
`server/VideoHttp.java`, `server/AudioRoutes.java`, the two `Multipart` readers, and the
protocol/validation halves of `diffusion/ImageApi.java`, `diffusion/VideoApi.java` and
`audio/AudioApi.java`. The HTTP connection layer underneath is [11 HTTP server](11-http-server.md);
the engine is [14 Engine](14-engine.md); sampling and constraints are [06 Sampling](06-sampling.md).
The Java semantics are in [docs/10 §10.3–10.5](../../docs/10-engine-and-server.md#103-endpoints-and-the-openai-shape),
[21 §21.11](../../docs/21-audio.md#2111-the-api-the-command-line-and-the-console),
[22 §22.12](../../docs/22-image-generation.md#2212-api-command-line-console-and-chat-tools) and
[23 §23.9](../../docs/23-video-generation.md#239-api-command-line-console-and-chat-tool); this
chapter explains the Rust shape, exact wire contracts and the work-package boundaries.

Contents: [18.1 In plain words](#181-in-plain-words) · [18.2 The API server and its routes](#182-the-api-server-and-its-routes) ·
[18.3 OpenAI extras](#183-openai-extras-openai-features) · [18.4 Media routes](#184-media-routes-image-video-audio) ·
[18.5 The shared multipart reader](#185-the-shared-multipart-reader) · [18.6 Mapping from Java](#186-mapping-from-java) ·
[18.7 What differs from Java and why](#187-what-differs-from-java-and-why) · [18.8 How it is checked](#188-how-it-is-checked) ·
[18.9 What is not done](#189-what-is-not-done)

---

## 18.1 In plain words

🧸 A language-model server has two jobs. The lower one (chapter 11) is the doorman: sockets, HTTP lines, timeouts. The
upper one, in this chapter, is the *front desk*.

A guest arrives at `/v1/chat/completions` with a JSON request. The desk checks that the order makes sense before
bothering the kitchen: is the JSON well formed? Is `temperature` a finite number? Is `top_k` an integer that fits? Is
`n` between 1 and 16? If `response_format` asks for a JSON schema, can the kitchen actually enforce every keyword?
Does the prompt fit in the model's context once the BOS token is counted? Every refusal is a small JSON envelope
`{"error":{"message":…,"type":…}}` with a status code (400, 404, 405, 415, 503). Then the desk hands the prepared
request to the appropriate kitchen slot, collects the tokens, and writes them either as one JSON object or as a
server-sent-event stream whose last line is `data: [DONE]`.

Some guests get a reserved table: the header `X-Jllm-Priority: background` (or the request field `"priority":
"background"`) puts a batch job in the background queue; everyone else is interactive. A background request must not
make a person wait, so the priority travels through `SlotPool::pick` into the scheduler.

The same front desk also serves three media counters:

* **pictures** — `POST /v1/images/generations` and `/v1/images/edits` (JSON or multipart upload), with streaming
  progress events and a small in-memory gallery served at `/v1/images/files/<id>.png`;
* **video** — `POST /v1/videos/generations` and `/v1/videos/encode` (pictures in, a clip out), with the same streaming
  shape plus a frame-decoding event, and `/v1/videos/files/<id>.<ext>`;
* **audio** — `POST /v1/audio/transcriptions`, `/v1/audio/translations` and `/v1/audio/speech`, plus the model list at
  `/api/audio/models`. Whisper transcription (A2/A3, now with the A6 Metal backend and Java's CPU/Metal/auto fallback)
  and OuteTTS speech synthesis (A4: `OuteTts`, `Speech::synthesize_long`, `TimeStretch`, `AudioEncoder`) are wired
  through `jllm-media`; image and video generation/encoders are wired through the merged D4/D6 adapters
  (`MediaImagePipeline`, `MediaVideoPipeline`, `MediaVideoEncoder`).

## 18.2 The API server and its routes

📐 `ApiServer` owns an `Arc<Inner>` and an `HttpServer`. It is created with one engine (`ApiServer::new`) or with
`server.slots` engines (`ApiServer::on_slots`, `None` = media only). The constructor builds an `HttpServer` with
`ApiServer`'s handler; media handlers can be attached before `serve()` with `with_images`, `with_video`, `set_audio`
and image limits with `image_limits`. Java uses `volatile` fields set after construction; Rust uses `Mutex<Option<…>>`
because the HTTP handler must be `Send + Sync` and is given at `HttpServer::bind` time.

Request flow in `api::handle`:

```
method == OPTIONS?  -> CORS preflight headers (only if server.cors-origin is set), 204 text/plain ""
images.handle(path)? -> answered by ImageHttp
video.handle(path)?  -> answered by VideoHttp
audio.handle(path)?  -> answered by AudioRoutes
"/" | "/index.html"  -> 200 text/html; charset=utf-8 (WebUi.HTML, extracted from WebUi.java)
"/health"            -> 200 application/json
"/v1/models"         -> 200 application/json (text, image, video, audio entries in that order)
"/v1/chat/completions" -> completion(chat = true)
"/v1/completions"      -> completion(chat = false)
otherwise            -> 404 {"error":{"message":"not found: <path>","type":"invalid_request_error"}}
```

`path` is the target before `?` (SV1 `Request::path`). `/health` is `{"status":"ok","model":…}` without a text model
and adds `"slots"`, `"busy_slots"`, `"queued"` with a `SlotPool`. `/v1/models` entries:

| kind | keys, in order |
|---|---|
| text | `id, object="model", owned_by="jllm-serve", kind="text"` |
| image | `id, object, owned_by, kind="image", description, defaults, size_multiple, inpainting_unet` |
| video | `id, object, owned_by, kind="video", description, defaults, size_multiple, formats` |
| audio | `id, object, created, owned_by, kind, backend` (from `AudioApi.modelObjects`) |

The response wrapper is `{"object":"list","data":[…]}`, key order `object, data`.

### Completion request, step by step

`completion()` mirrors `ApiServer.completion` line for line:

```
no text model             -> 404 "no text model is loaded (this server was started with --model none)"
method != POST            -> 405 "use POST"
Content-Type not JSON     -> 415 "Content-Type must be application/json"   (media type before ';', trimmed, case-insensitive)
parse body                -> 400 "invalid JSON: <error>"
X-Jllm-Priority header    -> inserted into body as "priority" unless the body has one (blank header ignored)
checkUnsupported:         -> non-empty "tools" -> 400 "'tools' is not supported"
                             "tool_choice" other than "none" -> 400 "'tool_choice' is not supported"
                             completions prompt array != [string] -> 400
OpenAiFeatures.parse      -> n, best_of, logprobs, top_logprobs, echo, suffix, logit_bias, response_format, priority
chat:
  messages required       -> 400 "'messages' is required"
  multi-part content      -> only {"type":"text","text":…}; any other type is 400
  think flag               -> enable_thinking, or chat_template_kwargs.enable_thinking; one note for non-Qwen3 templates
  renderChat              -> family template ids
completions:
  suffix?                 -> check raw prefix+suffix byte limit, FIM tokens (<|fim_prefix|>prefix<|fim_suffix|>suffix<|fim_middle|>)
  else                    -> raw prompt bytes limit, tokenizer.encode
preparePrompt             -> family BOS in front when the tokenizer asks for one
prompt.len() >= ctx       -> 400 code "context_length_exceeded"
params()                  -> sampling defaults overlaid with request fields; max_tokens clamped to ctx - prompt.len()
pick slot                 -> priority scope, SlotPool::pick; 503 code "overloaded"; disconnect while queued
generate                  -> non-stream JSON or SSE stream
```

Byte limits: `maxPromptBytes` is `Options::max_prompt_bytes` when > 0, else `16 × context_length`; it is checked in
UTF-8 bytes (`utf8Length`, with surrogate pairs counted as 4) before tokenizing and after every cumulative chat
message pair (`role` + `content`).

Sampling fields (`params`):

| field | default | validation |
|---|---|---|
| `temperature`, `top_p`, `min_p`, `repetition_penalty`, `presence_penalty`, `frequency_penalty` | `SamplingParams::defaults()` | `SamplingParams::new`: all finite; `temperature >= 0`, `top_k >= 0`, `0 < top_p <= 1`, `0 <= min_p <= 1`, `repetition_penalty > 0` |
| `top_k` | default | integer in `[0, i32::MAX]`; fractions/negatives/strings are 400 naming the key |
| `seed` | -1 | `Number.longValue()` |
| `max_tokens`, `max_completion_tokens` | default 2048 | `max_completion_tokens` wins if it is a number; at least 0 with `echo`, else 1; clamped to `room` |
| `stop` | empty | string, or array of any values (`String.valueOf`), strings not returned |

Response objects (key order is the Java `Json.obj` order):

```
non-stream: {"id":"chatcmpl-<hex time>-<counter>" | "cmpl-…",
             "object":"chat.completion" | "text_completion",
             "created":<seconds>,"model":<id>,"choices":[…],"usage":{…}}
chat choice:   {"index":0,"message":{"role":"assistant","content":"…"},["logprobs":…],"finish_reason":"stop"|"length"}
completion choice: {"index":0,"text":"…",["logprobs":…],"finish_reason":…}
usage: {"prompt_tokens":P,"completion_tokens":G,"total_tokens":P+G,"cached_tokens":C,
        "prompt_tokens_details":{"cached_tokens":C},"prefill_ms":…,"decode_ms":…,
        "drafted_tokens":…,"accepted_draft_tokens":…,"forced_tokens":…,"tokens_per_second":…}
```

`usage` for `n > 1` / `best_of` sums completion tokens, prefill and decode times of **all** generated sequences
(including discarded `best_of` candidates), while the prompt is counted once. `tokens_per_second` is
`round(tokPerSec * 10) / 10.0` and the millisecond fields use Java's `Math.round`.

Streaming (`"stream": true`):

* Headers go out lazily on the first event (`start_stream(200, "text/event-stream; charset=utf-8")`) so a queue timeout
  before the first token is still a 503 JSON response.
* Chat: one role chunk per index (`delta: {"role":"assistant","content":""}`), one chunk per emitted text piece
  (`delta: {"content":"…"}`), then a finish chunk (`delta: {}`, `finish_reason`); choices are generated one after the
  other, every chunk tagged with its choice's `index`.
* Completions: no role chunk; with `echo: true` the echoed prompt is the first chunk of each choice (with echo
  logprobs when requested).
* `stream_options` absent: legacy inline `usage` rides on the last choice's finish chunk. `stream_options` present:
  `include_usage` defaults to false, true sends the usage in a final chunk with `"choices":[]` and no inline usage.
* The stream ends with `data: [DONE]\n\n`. A backend failure after headers were sent emits
  `data: {"error":{"message":"internal server error","type":"server_error"}}\n\n` and ends **without** `[DONE]`, as
  the OpenAI SDKs expect an in-band error event.
* A request deadline (`requestTimeoutMs > 0`) starts at the first poll inside the engine (time queued does not count);
  when it fires the cancelled result is reported as `finish_reason: "length"`.

The error envelope used by the API layer is always

```json
{"error":{"message":"…","type":"invalid_request_error"}}
```

with `"code"` added where present (`context_length_exceeded`, `overloaded`, `model_not_found`, `not_found`,
`cancelled` in the audio/media replies). It is *not* the HTTP layer's `error_json` (which has no `param` key); the
media `AudioApi.Reply` also adds `"param": null`, matching Java's `AudioApi`.

## 18.3 OpenAI extras (`OpenAiFeatures`)

📐 `openai.rs` is a direct port of `OpenAiFeatures.java`. `openai::Options` holds the parsed fields:

| field | meaning |
|---|---|
| `n` (1..16) | choices returned; choice `i` samples with `seed + i` when seeded |
| `best_of` (1..16, completions; `>= n`; not with `stream`) | sequences generated; return the `n` with highest sum of token logprobs |
| `logprobs` (bool on chat, integer 0..20 on completions) | include token logprobs |
| `top_logprobs` (0..20, chat only; needs `logprobs:true`) | alternatives per position |
| `echo` (completions only; not with `suffix`) | return the prompt in front and score its tokens; allows `max_tokens: 0` |
| `suffix` (completions only) | fill-in-the-middle prompt |
| `logit_bias` | object `{token id string: -100..100}` → dense `Vec<f32>` of vocabulary size |
| `response_format` | `text` (none), `json_object` (`Schema::any_object()`), `json_schema` (`Schema::compile`) |
| `priority` | `"interactive"` default / `"background"`, also from `X-Jllm-Priority` header |

`Options::count()` is `max(n, best_of)`; `Options::decoding(tok)` builds `Decoding`:

```
logit_bias    = option vector
logprobs      = logprobs || best_of > n
top_logprobs  = top
prompt_logprobs = echo && logprobs        (bypasses prefix cache; forward_all)
constraint    = Some(|| JsonConstraint::new(&schema, TokenTable::for_tokenizer(tok), Some(MaskCache::new())))
```

The `MaskCache` is shared by the choices of one request; `TokenTable` is built once per request just as Java builds it
per request (`JsonConstraint.tokenTable(tok)`). `JsonConstraint`, `Schema`, `MaskCache`, `TokenTable` and the sampler's
constrained path come from `jllm-engine` (S2/S3, chapter 06).

Worked logprob example (`ServerTest.logprobs`, fake logits `1` for `" hello"` and `0` elsewhere over vocabulary `V`):

```
Z = log(Σ_j e^{z_j}) = log(e^1 + (V-1)·1)
logprob(" hello") = 1 - Z        logprob(other) = 0 - Z
```

The logprobs are always the log-softmax of the **raw** model logits before penalties, bias, temperature, truncation or
constraints (`TokenLogprob::of`), so they are comparable across sampling settings. Response shapes:

* Chat: `choices[i].logprobs = {"content":[{"token","logprob","bytes","top_logprobs":[{"token","logprob","bytes"},…]},…],
  "refusal": null}`. `token` is the token bytes decoded as UTF-8 with JDK replacement rules (`javatext::decode_utf8`);
  `bytes` is the raw byte list `0..255`.
* Completions: `{"tokens":[…],"token_logprobs":[…],"top_logprobs":[{token:text→logprob},…],"text_offset":[…]}`;
  each `top_logprobs` object contains the top alternatives plus the chosen token (`putIfAbsent`) so `logprobs: 0`
  still reports it; `text_offset` advances by the UTF-16 length of each token's text.
* `echo`: prompt tokens from `echoFrom` (skipping an engine BOS) come first; the first prompt token has `null`
  logprob; with `max_tokens: 0` only the prompt is scored.
* Streamed: `drain_logprobs` returns the tokens accumulated since the previous chunk (or `null`), and clears the list.

`fim_prompt(tok, prefix, suffix)` uses `tokenId` for `<|fim_prefix|>`, `<|fim_suffix|>`, `<|fim_middle|>`; a tokenizer
without those tokens gives Java's 400 message mentioning `fim_prefix`.

`select(all, o)`: with `best_of <= n` returns all; otherwise stable-sorts by `cumulative_logprob()` descending and takes
`n`. `total(all)` sums generated/drafted/accepted/forced tokens and prefill/decode ms over all results, keeping the
first result's prompt/cached token counts. Both match Java on ties and key order.

Validation messages are identical to Java, e.g. `'n' must be between 1 and 16`, `'best_of' (2) must be at least 'n' (3)`,
`'best_of' cannot be used with 'stream'`, `'logit_bias' token id … is outside the vocabulary [0, V)`,
`'response_format' type must be text, json_object or json_schema (got "xml")`, `response_format: …` for schema compile
errors, and `'priority' must be "interactive" or "background"`.

## 18.4 Media routes (image, video, audio)

All three handlers return `Ok(true)` when the path is theirs (even if the answer is 404/405/415) and `Ok(false)` when
`ApiServer` should continue with its own routes. They write via `Response` (`send` or `start_stream`/`write`/`end`), so
head/SSE framing is the SV1 layer unchanged.

### Image routes (`ImageHttp` + protocol half of `ImageApi`)

```
GET  /v1/images/files/<id>[.png]  -> 200 image/png with Cache-Control: private, max-age=3600
                                    404 {"error":{"message":"no such image (it may have been evicted)","type":"not_found"}}
POST /v1/images/generations       -> JSON or multipart body, generate from text
POST /v1/images/edits             -> JSON or multipart, input image required; mask optional
other methods on the two POST routes -> 405 "use POST"
Content-Type neither JSON nor multipart/form-data -> 415
```

Body parsing: multipart (through the lenient `parse_form`) strips a trailing `[]` from each field name, keeps the
first `image` and first `mask` file parts, and coerces text fields to JSON values:

* `n, steps, seed, clip_skip, partial_images` → `Long` when `Long.parseLong(trim)` succeeds, else the original string;
* `guidance, guidance_scale, strength` → `Double` when `Double.parseDouble(trim)` succeeds, else the original string;
* `stream, preview` → bool: `trim` equals `1` or `true` case-insensitively;
* everything else stays a string.

JSON bodies are parsed as objects; a parse error is `400 invalid request body: …`.

`ImageApi.run` validation (all 400 `invalid_request_error` unless noted):

| field | rule |
|---|---|
| `prompt` | required and not blank unless `/v1/images/edits` |
| `n` | 1..10, default 1 |
| `response_format` | `b64_json` default or `url` |
| `image`/`mask` | base64 or data URL (mime decoder, URL rejected, list takes first); decodable picture; edits require an image; a mask needs an image |
| `size` | `WxH` each a multiple of `size_multiple` and at least it; `auto`/blank uses the input picture rounded down ≤1024 or the pipeline default |
| `upscale` | >1 needs an image, 1..4; output size `max(mult, round(w*upscale/mult)*mult)`; default strength 0.35 |
| `steps`, `guidance`/`guidance_scale`, `clip_skip`, `seed`, `scheduler`, `strength`, `negative_prompt` | defaults from the pipeline; `steps` 1..200, `guidance` 0..50, `strength` 0..1; scheduler names checked (`euler`, `euler_a`, `dpmpp_2m`, `dpmpp_2m_karras`, `ddim` and aliases) |
| area | `w*h <= 2048*2048` |

Note the Java quirk kept: `guidance`/`strength` use `< 0 || > 50` / `< 0 || > 1` comparisons, so a JSON NaN (if parsed)
passes validation; Rust uses the same comparisons rather than a range `.contains` that would reject NaN.

Response (non-stream, key order): `{"created":<s>,"model":<id>,"data":[{"b64_json"|"url", "seed", "width", "height",
"revised_prompt"?},…],"usage":{"images":N,"steps":S},"timing":{"seconds":R,"text_s":…,"unet_s":…,"vae_s":…}}`.
`seed` is `seed + i` for image `i`; a random seed in `[0, 2^31)` is drawn when absent. `seconds` is rounded to 3 decimals.
`url` is `http://<Host header or 127.0.0.1>/v1/images/files/<24 hex id>.png`; the store is a bounded LRU (64 pictures,
256 MB).

Streaming (`"stream": true`): headers are sent on the first event, so validation errors are still plain 400 JSON.
Events: `image_generation.progress {type,image,step,steps}`, `image_generation.partial_image {type,image,step,steps,width,height,b64_json}`
(only with `preview != false` and `partial_images > 0`), `image_generation.completed {type,image,url|b64_json,seed,width,height,revised_prompt}`,
then `image_generation.done {type,usage,timing,model}` followed by `data: [DONE]`. Cancellation returns
`{"created":…,"model":…,"data":[…],"cancelled":true}`.

D4 wiring: `MediaImagePipeline` wraps the merged `jllm_media::diffusion::ImagePipeline` (txt2img, img2img,
inpainting, previews and timings) behind the server's `Send + Sync` `ImagePipeline` trait, converting requests,
pre-decoded inputs and masks (through `Imaging`/`decode_mask`), progress previews (PNG), timings and PNG outputs. `serve`
builds it with `MediaImagePipeline::from_settings` from `image.model`; `ImageHttp::new` accepts the real or a fake
pipeline. The legacy `UnavailableImagePipeline` remains only as an explicit test/fallback seam with the old WP D4 error;
it is not on the production path. All validation above still runs first.

### Video routes (`VideoHttp` + protocol half of `VideoApi`)

```
GET  /v1/videos/files/<id>[.ext] -> 200 clip mime with Cache-Control private, max-age=3600
                                    404 {"error":{"message":"no such video (it may have been evicted)","type":"not_found"}}
POST /v1/videos/generations      -> JSON
POST /v1/videos/encode           -> JSON, pictures in / clip out
```

`VideoConfig { ffmpeg, default_format }`: `ffmpeg_available()` selects `"mp4"` in the model `formats` list and allows
`output_format: "mp4"`; without ffmpeg `mp4` is a 400 `mp4 output needs ffmpeg on the server (video.ffmpeg); use webp or gif`
and `auto` resolves to `webp`. `VideoFormat::parse` aliases: `auto`/empty, `mp4`/`h264`, `webp`/`awebp`, `gif`.

Generation validation: `prompt` required; `n` 1..4; `response_format` `b64_json`/`url`; `size` multiple of
`size_multiple` and `w*h <= 1024*1024`; `num_frames` (or `frames`) 1..`max_frames`; `fps` `> 0 && <= 60`;
`steps` 1..200; `guidance` 0..50; scheduler names (`ddim` plus the image list); `include_frames` `png`, `jpeg`, `jpg`,
`true` (= jpeg) or `false`/empty. Response item keys order: `url|b64_json, format, mime_type, width, height, frames,
fps, duration, bytes, seed, revised_prompt, frame_images?`; `duration = round3(frames / fps)`; summary has
`usage: {videos, frames, steps}` and `timing: {seconds, text_s, unet_s, vae_s, encode_s}`. Clip streams use
`video_generation.progress {type,video,step,steps}`, `video_generation.partial_image`, `video_generation.decoding
{type,video,frame,frames}`, `video_generation.completed {type,video,item…}`, `video_generation.done`, `[DONE]`; a
cancellation returns the partial `data` with `"cancelled":true`.

`POST /v1/videos/encode`: `frames` non-empty list of base64/data-URL pictures (≤256 entries), `fps` 1..60, `response_format`,
`output_format`; decodes every frame with the V1 `ImageDecoder`; frames of other sizes are resampled to frame 0's size
with the merged D4 `Imaging::resize_image`; frames over 4096 px per side are 400. `include_frames` uses the pre-encoded
PNG/JPEG bytes when the pipeline supplies them and otherwise encodes on demand with `Imaging::png` / `Imaging::jpeg`.
The response is `{created,model,data:[item],timing:{seconds}}` (no `usage`).

D6 wiring: `VideoPipeline` (generation) and `VideoEncoder` (GIF/WebP/MP4 writing) are traits; `MediaVideoPipeline`
wraps the merged `jllm_media::diffusion::VideoPipeline` (converting requests/listener/previews and attaching PNG/JPEG
frames) and `MediaVideoEncoder` calls the merged `video_encoder::encode`. `serve` builds both with
`VideoHttp::with_encoder(..., Arc::new(MediaVideoEncoder), ...)` from `video.model` / `video.format` /
`resolve_ffmpeg(video.ffmpeg)`. `VideoHttp::new` keeps `UnavailableVideoEncoder` only for the legacy SV4 fallback test;
production uses `with_encoder`.

### Audio routes (`AudioRoutes` + protocol half of `AudioApi`)

| route | method | behavior |
|---|---|---|
| `/v1/audio/transcriptions` | POST | multipart; transcribe uploaded audio |
| `/v1/audio/translations` | POST | same with `translate = true` |
| `/v1/audio/speech` | POST | JSON; synthesize speech |
| `/api/audio/models` | GET | JSON list of loaded audio models: `id,kind,source,backend,description,[voices,sampleRate]` |

`AudioModels` keeps loaded entries by id and kind (`speech-to-text` / `text-to-speech`). `resolve(kind, id)`: an
explicit id of that kind wins; otherwise **exactly one** model of that kind is used regardless of the name (Java's
single-model convenience); none gives the 404 `model_not_found` message explaining what to load; several with an
unknown/absent name gives `model '<id or null>' is not a loaded <kind> model; loaded: …`.

Transcription protocol: POST only (405), `multipart/form-data` required (400), strict `multipart::parse` errors become
`invalid multipart body: …`; the `file` part (bytes) and `model` text field; `response_format` default `json`, one of
`json,text,srt,vtt,verbose_json` (400 otherwise, message lists formats); `temperature` default 0 in [0,1] (400 for bad
number or range); `language` and `prompt` trimmed/blank-to-null; `timestamp_granularities[]` parts joined with commas
(also accepted under the singular name in `field` lookup), containing `word` enables word timestamps; `stream=true`
(case-insensitive) switches to SSE. The `AudioDecoder` (`audio.ffmpeg`, `audio.max-seconds`) decodes to 16 kHz mono;
unreadable files/long audio are 400 `cannot read the audio: …`.

Transcription result uses `Transcript.render(format)` and `Transcript.content_type(format)` from `jllm-media` (A3):
JSON `{"text":…}`, text with newline, SRT/VTT, verbose JSON with rounded times and optional words. `stream=true`:
`transcript.progress {type,progress}` after each window, `transcript.text.segment {type,id,start,end,text}` per
segment, final `transcript.text.done {type,text,language,duration,transcript:<verbose>}`, then `data: [DONE]`; errors in
the middle become `{"type":"error","error":{"message":…,"type":"invalid_request_error"}}`. Cancellation is 499
`cancelled` in the non-stream reply. `WhisperModel::load_with` wires the A2 `WhisperCpu` / A6 `WhisperMetal` through
`jllm_media::audio::metal_loader::select_net` with Java's backend rules (`cpu`, `metal` failing with
`the Metal backend is not available`, `auto` falling back to the CPU with the Java message) and the
`WhisperTranscriber`/tokenizer; `AudioSettings` supplies `audio.stt.fallback` and `audio.stt.condition-on-previous`.
`AudioModels::load_whisper_with` takes `backend`, `resident_mb` and `metal_decoder`; the legacy `load_whisper` helper
uses CPU.

Speech protocol: JSON body; `input` non-blank required; `response_format` default `wav` in
`wav,pcm,mp3,opus,aac,flac`; `speed` default 1 in [0.25,4]; `voice` blank or `"default"` allowed, otherwise must be in
the model's voices (400 otherwise); `temperature` default 0.1 and `seed` default -1 if present; `audio.tts.max-chars`
(settings, default 4096) rejects longer input. The route maps the JSON object to `Value::Object` and calls
`jllm_media::audio::audio_api::speech` exactly as Java's `AudioRoutes` calls `AudioApi.speech`: `Speech.split` cuts at
sentence ends then commas/spaces into 220-char pieces joined by 250 ms silence, `Speech::synthesize_long` synthesizes
each piece (real `OuteTts` when loaded, or a test/fake `SpeechModel`), the speed change (`TimeStretch` WSOLA) is
applied, and `AudioEncoder.encode` writes WAV/PCM in Rust or calls ffmpeg for mp3/opus/aac/flac (400 when ffmpeg is
unavailable). Content type rate is rewritten from 24000 to the model's sample rate. Errors: `400` for bad
input/format/voice/speed/encoder failure, `499` for cancellation. There is no `WP A4` boundary or `UnavailableSpeechModel`
any more; the server `SpeechModel`/`SpeechOptions` are re-exports of the A4 types from `jllm_media`. Tests use a fake
`SpeechModel` (a tone) to verify the real stretch/synthesis pipeline, a fake `SpeechToText` plus the tiny Whisper
checkpoint for transcription, and an optional real OuteTTS model test that prints `SKIPPED` when the model/codec are
absent.

## 18.5 The shared multipart reader

`multipart.rs` merges the two Java classes `diffusion/Multipart.java` and `audio/Multipart.java` while keeping both
behaviors selectable:

| API | Java origin | behavior |
|---|---|---|
| `is(ct)` | audio | `ct.to_lowercase().starts_with("multipart/form-data")` |
| `parse(ct, body)` | audio | strict: missing boundary → error; boundary not found → error; malformed part headers or unterminated part → error; LF-only lines accepted; repeated parameter escapes (`\"`) honored; all parts kept in order |
| `find(parts, name)`, `field(parts, name)` | audio | first part by name, text decoded with JDK UTF-8 replacement |
| `boundary(ct)` | diffusion | finds `boundary=` among `;` pieces, strips surrounding quotes; `None` for non-multipart |
| `parse_form(body, boundary)` | diffusion | lenient: ignores missing headers/unterminated tail, CRLF only, first part of each name wins (insertion order kept) |

Both readers scan bytes for `--<boundary>`, walk `Content-Disposition`/`Content-Type` headers, strip an optional `\r\n`
before the next delimiter, and copy the part body. `Part` has `name`, `filename: Option<String>`,
`content_type: Option<String>`, `data: Vec<u8>`, `text()`.

Worked example (the `AudioTest.multipart()` fixture):

```
-- ----XYZ\r\n
Content-Disposition: form-data; name="model"\r\n\r\nwhisper-1\r\n
-- ----XYZ\r\n
Content-Disposition: form-data; name="file"; filename="a b.wav"\r\n
Content-Type: audio/wav\r\n\r\n
RIFF\r\n\0\1--x\r\n
-- ----XYZ--\r\n
```

→ two parts: `model` text `"whisper-1"`; `file` filename `"a b.wav"`, content type `"audio/wav"`, data exactly
`RIFF\r\n\0\x01--x` (binary preserved, trailing delimiter CRLF removed).

## 18.6 Mapping from Java

| Java | Rust | notes |
|---|---|---|
| `server/ApiServer.java` | `src/api.rs` (`ApiServer`, `Options`, `ApiHandler`) | same routes, JSON key order, validation order, error strings |
| `ApiServer.Deadline` | `Deadline` | starts at first poll; maps cancelled→length when expired |
| `ApiServer.RequestError` | `RequestError` | carries status/message/type/code |
| `server/OpenAiFeatures.java` | `src/openai.rs` | options, parse, priority, logit_bias, format, fim_prompt, select, total, logprob renderers |
| `server/ImageHttp.java` + `diffusion/ImageApi.java` | `src/image_http.rs` (`ImageHttp`, `ImagePipeline` trait, `MediaImagePipeline` real adapter, `UnavailableImagePipeline` test fallback) | D4 wired through `MediaImagePipeline` |
| `server/VideoHttp.java` + `diffusion/VideoApi.java` | `src/video_http.rs` (`VideoHttp`, `VideoPipeline`, `VideoEncoder` traits, `MediaVideoPipeline`, `MediaVideoEncoder`, unavailable fallback in `new`) | D6 wired through the `Media*` adapters |
| `server/AudioRoutes.java` + endpoint parts of `audio/AudioApi.java` | `src/audio_routes.rs` (`AudioRoutes`, `AudioModels`, `SpeechToText`, `SpeechModel`, `WhisperModel`, `AudioSettings`, `Reply`) | Whisper A2/A3/A6 wired; speech calls `jllm_media::audio::audio_api::speech` with A4 `OuteTts`/`Speech`/`TimeStretch` |
| `diffusion/Multipart.java`, `audio/Multipart.java` | `src/multipart.rs` | one module, both semantics |
| `diffusion/ImageStore.java`, `diffusion/VideoStore.java` | `media_common::MediaStore<T>` | bounded LRU by count and bytes, access-order |
| `audio/Transcript.java` renderings | `jllm-media/src/audio/transcript.rs` (used directly) | exact byte output already checked by A3 |
| `engine/Priority` + `X-Jllm-Priority` | `openai::parse`, `api::pick` (`priority::enter`) | priority scope inside slot pick as in Java |
| `sampling/JsonConstraint`, `Sampler`, `TokenLogprob`, `Engine` | existing `jllm-engine` / `jllm-tokenizer` | no second implementation in the server crates |

`Cargo.toml` adds `jllm-engine`, `jllm-tokenizer`, `jllm-media`, `jllm-model`, `base64`, `indexmap`. No `unsafe` is used
in any new module; each module starts with `#![forbid(unsafe_code)]`.

## 18.7 What differs from Java and why

| Java | Rust | effect / why |
|---|---|---|
| `ApiServer` sets `volatile` media fields after constructing `HttpServer` | `Arc<Inner>` with `Mutex<Option<…>>` set before `serve()` | Rust's handler is shared immutably by threads; the HTTP server takes its handler at `bind` time |
| `ServerTest` uses the real Qwen3 tokenizer (`tokenizer.json`) | `tests/api.rs` uses `fixtures/server/tokenizer.json`, a 274-entry tiny byte-level BPE tokenizer with `true`/`false` low ids, `" hello"`, `" world"`, `<|fim_*|>`, `<|im_start|>`, `<|im_end|>` | the assertions are the same inputs/assertions of `ServerTest`; token ids and prompt lengths in the transcript fixtures are the fixture's. The free tokenizer gaps (ids 2..255) reproduce the Qwen property that the greedy constrained top-256 pool contains `true`/`false` before whitespace |
| `System.nanoTime()` in `Deadline` | monotonic `Instant` elapsed nanos from a process-wide origin | same clock semantics |
| Java `Engine.renderChat` uses `promptCache` when configured | `Engine::render_chat(..., None)` | the Rust `Engine` does not own a `PromptCache` (borrows the tokenizer; E1 design); ids are identical, only tokenization cache reuse differs |
| `Engine.vision()` / `ImageParts.extract` / `MediaPrompt` for picture messages | 400 `cannot see images` when the model has no vision; otherwise explicit 400 naming `WP V2/V3` | still open in the API server: the loader attaches a `VisionContext` (V2/V3 wired) and `MediaChat::render` exists in `jllm-media`, but `api.rs` does not yet extract/decode `image_url` parts into `generate_media` |
| `Request.bodyText()` uses `new String(bytes, UTF_8)` | `Request::body_text`, `multipart::Part::text`, `openai::token_text` use `javatext::decode_utf8` (JDK replacement rules) | exact Java decoding, fixes the approximate replacement noted in chapter 11 |
| Java `Json` numbers: `Long` / `Double`; `Float` for `logprob`, `bytes` ints, `tokens_per_second` | `Value::Long` / `Double` / `Float` with `Json.write` matching `Double.toString`/`Float.toString` | byte-identical JSON output |
| `ImagePipeline` / `Imaging` | `ImagePipeline` trait + `MediaImagePipeline` over the merged D4 pipeline | protocol/validation unchanged; `UnavailableImagePipeline` is only a legacy test fallback |
| `VideoPipeline` / `VideoEncoder` | traits + `MediaVideoPipeline` / `MediaVideoEncoder` | D6 merged; encode of different-sized frames resizes with `Imaging::resize_image` |
| `OuteTts`, `WavTokenizerDecoder`, `TimeStretch` | re-exported `jllm_media::audio::{SpeechModel, SpeechOptions, SpeechHooks}`; `audio_api::speech` drives `Speech::synthesize_long` and WSOLA `TimeStretch` | A4 is real; `OuteTts::load` uses `ModelLoader` and Hub codec download; speed 2 returns stretched audio as in Java |
| `Speech.split` indexes UTF-16 chars | Rust iterates characters; `split` follows the punctuation/space algorithm | ASCII/latin cases match; exotic UTF-16 edge cases around max-length cuts may differ in index arithmetic |
| Image/Video streaming error after headers were sent: Java catches `ApiException`, calls `res.send`, which throws `IllegalStateException` and cuts the connection | returns `io::Error` after start so SV1 closes the connection (no chunk terminator) | deterministic cut-off, same client-visible result |
| `ImageStore`/`VideoStore` use `SecureRandom` | 12 bytes from `/dev/urandom` (fallback time/pid/hash) | unguessable ids still; no crypto crate dependency needed |
| Java `Multipart` classes two files | one `multipart.rs` with `parse` (audio, strict) and `parse_form` (diffusion, lenient) | shared parsing code, both contracts kept |
| Java `AudioRoutes` catches `IOException` from ffmpeg encodes into a 400 `AudioApi.Reply.bad` | same: map `Error::Io` / non-supported errors of `encoder::encode` to 400 | same status/body shape |
| Java `tools` on its own server: 400 `'tools' is not supported` (the web console implements tools) | same 400; `ToolCallConstraint` is used by W3 later | `checkUnsupported` is deliberately kept exact; docs/10 §10.3 says tool calling is the console's job |
| Unsupported `response_format` / missing `response_format` | exact Java messages | checked in `bad_requests` |

No wire format or settings key changed: the server reads the same `server.*` options through `crate::Options`,
`audio.stt.*`, `audio.tts.max-chars`, `audio.tts-model`, `audio.stt-model` (settings validation of other audio keys is
A5's `AudioSettings`), and `video.ffmpeg`/`video.format` through `VideoConfig` constructed by the caller.

## 18.8 How it is checked

`cargo test -p jllm-server` (111 tests: 36 unit, 24 `connection`, 1 `differential`, 10 `api`, 11 `media` and 29 console tests).

### `tests/api.rs` — port of `ServerTest.java`

A deterministic fake `Model` (`FakeModel`, the same behaviour as Java's `FakeBackend`: default logits `1` for the
`" hello"` token and `0` elsewhere, optional noisy logits, delay, failure-after, first-token capture) is built with the
real `Engine`, `SlotPool`, `ChatTemplate`, `JsonConstraint` and the tiny tokenizer. The 10 tests re-express the Java
checks with the same request bodies and assertions:

* `basics`: `/health`, non-stream chat 5 completion tokens, empty prompt becomes one EOS token, streamed chat is chunked
  SSE ending in `[DONE]` with `"finish_reason":"length"`.
* `bad_requests`: infinite temperature, unknown route, bare `HttpServer` fallback 404, `top_k` ranges (`1e10`, `1.5`,
  `-1`, `"5"`), chunk overflow 413, 70 KB header 431, duplicate `Content-Length` / `Transfer-Encoding`, image content
  without projector, `tools` unsupported, and every `OpenAiFeatures` invalid field (logit_bias key/value/id, best_of vs
  stream/n, n range, logprobs range, echo+suffix, echo on chat, top_logprobs without logprobs / range, response_format
  xml / missing schema / unsupported `pattern` / overlapping `anyOf`).
* `logprobs_and_logit_bias`: exact `log(e + V - 1)` values, chat/completion shapes, text offsets, streamed 4 entries,
  `logit_bias +50` forces `" world"`, `-100` removes the favourite.
* `multiple_choices_best_of_echo_and_suffix`: `n=3` different samples, prompt prefilled once (`fed == prompt + 3*4 - 1`),
  seeded repeat equal, choice 0 equals single request, streamed `n=2` role/content/finish/usage per index; `best_of=4`
  picks highest cumulative logprob and counts all 12 tokens; `echo` with logprobs (first null), `max_tokens: 0`,
  streamed echo; `suffix` FIM prompt and missing-FIM-token error.
* `json_output_and_json_constraint_unit`: the 15 schema automaton cases, number rules (`-12.5e+3`, `1.`, leading zero),
  nested array/minItems/whitespace caps, full `ServerTest.jsonOutput` (noisy logits, `json_schema` object validating
  keys/types, streamed identical text, `json_object` n=2 valid prefixes, boolean schema -> `true`/`false` and `stop`).
* `keep_alive_disconnect_slow_and_failure_cases`: keep-alive two requests, stalled stream client cancelled and served in
  < queue timeout, disconnect detection non-stream and stream (next request < 1500 ms, stops within a few tokens), slow
  408, idle keep-alive closed silently near read timeout, mid-stream failure emits in-band error event without `[DONE]`
  and the server keeps serving.
* `bos_context_check`: `ctx-1` prompt + BOS is 400 `context_length_exceeded`; `ctx-2` + BOS is served with one token of
  room.
* `priority_checks_of_agent_defaults_test`: field, header, body-wins, bad string/number rejected, `Decoding` keeps priority.
* `stop_strings_and_stop_arrays`: stop string on completions, stop array on streamed chat, non-string stop array values
  accepted as `String.valueOf` (SV3 stop cases).
* `replay_recorded_transcripts`: replays the three committed normalized transcripts in
  `fixtures/server/transcripts/{chat,completion,chat_stream}.json` (request, response/event list with volatile
  `id`/`created`/timing fields normalized) and compares byte-for-byte JSON including key order. Missing fixtures print
  `SKIPPED:` and pass.

### `tests/media.rs`

* `multipart_audio_and_diffusion_rules`: the `AudioTest.multipart()` case verbatim (binary file part preserved), strict
  errors, LF-only and escaped-quote names, quoted boundary, repeated-name first-wins and lenient diffusion parsing.
* `image_http_protocol_and_validation`: `/v1/models` image entry exact string, CORS preflight, JSON generation b64 and
  url, file store hit/miss, streaming progress/partial/completed/done/[DONE], multipart edits with repeated/`[]` fields
  and binary image, 15 validation cases, 405/415/400 invalid JSON, and the legacy `UnavailableImagePipeline` returning
  500 naming `WP D4` after validation still returning 400. `image_http_generates_through_the_real_tiny_diffusers_pipeline`
  loads the committed `tiny-sd` diffusers fixture through `MediaImagePipeline`, requests a 64×64 image over HTTP and
  fetches the stored PNG; it skips if the fixture is absent.
* `video_http_protocol_and_validation`: video model entry exact string (ffmpeg formats), generation default mp4, url and
  file hit, streaming events, `/v1/videos/encode` with two tiny PNG frames, 15 validation cases, no-ffmpeg mp4 refusal and
  webp default, and the legacy unavailable pipeline/encoder naming `WP D6`. `video_http_generates_through_the_real_tiny_animatediff_pipeline`
  loads the committed tiny SD + motion-adapter fixtures through `MediaVideoPipeline` + `MediaVideoEncoder`, requests a
  1-frame GIF over HTTP with `include_frames: png`, and checks the response and GIF signature (skips if fixtures are absent).
* `audio_routes_speech_and_models`: `/api/audio/models`, `/v1/models`, speech wav sample count 6000 and pcm byte count
  12000 (the `AudioTest.Tone` fake), speed 2 succeeds through real A4 WSOLA time stretch (~3000 samples), five validation
  400s, mp3 without ffmpeg 400, 405s, model resolution (single model by any name, no STT 404 `model_not_found`, two
  models unknown name 404 naming loaded models).
* `audio_transcription_protocol_with_fake_stt`: real HTTP multipart with `fixtures/server/media/tiny.wav`, JSON/text/
  verbose_json with `timestamp_granularities[]=word`, srt/vtt, streaming progress/segment/done/[DONE], bad request still
  plain 400 before streaming, format/temperature/no-file/unreadable errors.
* `audio_whisper_wiring_with_tiny_checkpoint`: loads `src/test/resources/audio/tiny-whisper` (skips if absent), real
  `WhisperModel::load` via `WhisperCpu`, transcribes `tiny.wav` over HTTP, verbose JSON, klingon language 400 and
  English-only translation 400.
* `whisper_backend_selection_metal_auto_cpu`: on the tiny Whisper checkpoint checks the server `WhisperModel::load_with`
  and `AudioModels::load_whisper_with` backend rules: `cpu` is CPU, `auto` is Metal when `metal_loader::metal_available()`
  else CPU, explicit `metal` succeeds on Metal or fails with `the Metal backend is not available`; registers the
  `auto` model in the registry with the matching backend name.
* `audio_speech_uses_real_outetts_when_the_model_is_present`: if `JLLM_OUTETTS_DIR` or
  `models/OuteAI_OuteTTS-0.3-500M` and the codec are present, loads real `OuteTts` through `OuteTts::load`, registers it
  in the server `AudioModels`, calls `/v1/audio/speech` and asserts a non-empty WAV; otherwise prints a clear `SKIPPED`
  message and passes.
* `replay_media_validation_fixture`: reads `fixtures/server/media/replay.json` (16 cases: method/path/content-type/body
  → status + error substring over all three media handlers; plus expected image/video model objects) and replays them;
  missing fixture skips with a message. The former `WP A4` speech case now expects 200 with `speed: 2` through the real
  stretch path.

Committed tiny fixtures: `fixtures/server/tokenizer.json` (4 KB), `fixtures/server/transcripts/*.json`,
`fixtures/server/media/tiny.png` (4×4 red, 73 bytes), `tiny.wav` (0.2 s 440 Hz, 16 kHz), `replay.json`.
`fixtures::require` style skips are printed as `SKIPPED: fixture … not present` so a fresh clone passes.

## 18.9 What is not done

* **Media pipelines** — D4/D6 are wired: `MediaImagePipeline` (including mask decoding through `Imaging::decode_mask`
  and inpaint validation), `MediaVideoPipeline` and `MediaVideoEncoder` are the production adapters used by `serve`;
  the tiny end-to-end HTTP tests above run the real CPU pipelines on the committed fixtures. `Unavailable*` adapters
  remain only as explicit legacy/test fallback seams; real large checkpoint/ffmpeg-specific bytes and GPU runs depend
  on available fixtures/machines. The speech path is real A4 (`OuteTts`, `Speech::synthesize_long`, `TimeStretch`)
  through `audio_api::speech`; loading a real OuteTTS model skips unless its large checkpoint/codec are present.
* **Vision picture messages** (`engine.vision()`, `ImageParts.extract` + `MediaPrompt` build): the loader now attaches
  a `VisionContext` to the engine when a GGUF model has an mmproj (V2/V3/V4), but the API server's `api.rs` does not
  yet extract/decode `image_url` parts into `MediaChat::render` + `Engine::generate_media`; a request with an
  `image_url` still returns 400 `cannot see images` without a projector, and the explicit stale `WP V2/V3` error when
  the model supports embeds. This is a remaining integration item outside the SV4 media routes.
* **`ServerSlotsTest`** (multiple engines / paged cache over HTTP with real Qwen3 weights) — the loader now builds
  real paged pools, batch groups and extra engines (`ModelLoader::load_slots`); the real-Qwen3 HTTP slot test still
  needs the large cached model, while `SlotPool` logic is tested in `jllm-engine` and `ApiServer::on_slots` uses
  `/health` slot counters.
* **Real Qwen3 tokenizer transcript replays**: the server code is tokenizer-agnostic; tests use the tiny fixture
  tokenizer instead of downloading the 11 MB Qwen tokenizer. With `fixtures/cache/models/Qwen3-0.6B-Q8_0.gguf` present,
  a later integration test can run the same transcript tests against the real vocabulary.
* **Web console** (`W1–W7`) reusing `OpenAiFeatures` and `AudioApi`/`ImageApi`/`VideoApi` protocols: not here.
* **A5 audio settings/loading**: the full typed `audio.*` validation, `AudioModels::load` for Whisper/OuteTTS folders,
  `OuteTts::load` through `ModelLoader` and `AudioCli` live in `jllm-media` (A5) and are wired to this server's
  `AudioModels` entries (`load_whisper_with`, `add_tts` with a real `OuteTts`); the SV4 route module keeps its smaller
  `AudioSettings { stt_fallback, stt_condition_on_previous, tts_max_chars }` for request handling, and the server's
  startup/config loader (`serve --audio.*`) remains a CLI/server assembly step outside this crate.
* **Multipart streaming/spooling**: both Java readers keep the body in memory bounded by `server.max-body-bytes`; Rust
  does the same. Large uploads above that limit are rejected by SV1 with 413 before reaching the handler.
* **No unsafe** in these modules; all new modules are `#![forbid(unsafe_code)]`.
