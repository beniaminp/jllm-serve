# 22 Audio protocol, text-to-speech and the API glue: the transcriber, OuteTTS, the decoder, settings and model registry

This chapter covers work packages A3, A4 and A5 of `crates/jllm-media::audio`:

* **A3**: `WhisperTranscriber`, `WordAligner`, `Transcript`, `Languages` — the decoding protocol on top of the Whisper
  net of [chapter 15](15-whisper.md), word timestamps from cross-attention, and the `json` / `text` / `srt` / `vtt` /
  `verbose_json` renderings.
* **A4**: `OuteText`, `NumberWords`, `OuteTts`, `WavTokenizerDecoder`, `TimeStretch`, `Speech` / `SpeechModel` — the
  Latin-script text front end, the OuteTTS prompt, the WavTokenizer vocoder, WSOLA time stretching, silence trimming and
  long-text piece splitting.
* **A5**: `AudioApi`, `AudioCli`, `AudioModels`, `AudioSettings` (plus `WhisperModel`) — the OpenAI audio functions as
  plain values (no HTTP routes; those are SV4), the CLI glue, the in-memory model registry and the typed `audio.*`
  settings.

The Java chapters are [docs/21 §21.4–21.11](../../docs/21-audio.md): §21.4 (tokens, language detection, timestamps,
windows, fallback), §21.5 (word timestamps), §21.8 (text front end and prompts), §21.9 (WavTokenizer), §21.10 (WSOLA,
silence, long text, formats), §21.11 (API, CLI, settings). The work package list is
[docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages). The front end (`Wav`, `LogMel`, `Fft`, `Resampler`,
`AudioDecoder`, `AudioEncoder`) is [chapter 12](12-media-front-ends.md); the network is [chapter 15](15-whisper.md).

Contents: [22.1 In plain words](#221-in-plain-words) · [22.2 A3: the transcriber](#222-a3-the-transcriber) ·
[22.3 A4: text-to-speech](#223-a4-text-to-speech) · [22.4 A5: the API glue](#224-a5-the-api-glue) ·
[22.5 Decisions](#225-decisions) · [22.6 Differences from Java](#226-differences-from-java) ·
[22.7 How it is checked](#227-how-it-is-checked) · [22.8 Not done](#228-not-done)

---

## 22.1 In plain words

🧸 Whisper turns sound into logits; the **transcriber** (A3) is the recipe that turns logits into text with times:
which special tokens to prime the decoder with, how to forbid invalid next tokens (timestamps come in pairs and never go
backwards), when to retry a window ("this text repeats itself, try a higher temperature"), how to cut a long recording
into 30-second windows, and how to turn the cross-attention of a few decoder heads into word start / end times. The
**transcript** then prints that result as plain text, JSON, SRT or WebVTT.

🧸 Text-to-speech (A4) is the reverse: the text front end rewrites a sentence the way OuteTTS was trained to read it
(lower case, numbers spelled out, punctuation as control tokens like `<|comma|>`), the Qwen2 language model continues a
reference voice with `<|1234|>` codec tokens, and the **WavTokenizer decoder** turns each code into 320 samples of 24 kHz
audio. **TimeStretch** changes the speed without changing the pitch, and `Speech` cuts long text into sentence pieces.

🧸 The API glue (A5) is everything a server or CLI needs around those two models but no HTTP: the three OpenAI audio
endpoints as functions returning status / content type / bytes, the model registry by id, the typed `audio.*` settings
and validation, and the CLI printing helpers.

## 22.2 A3: the transcriber

📐 `jllm_media::audio::{whisper_transcriber, word_aligner, transcript, languages}`

| Java | Rust | What it holds |
|---|---|---|
| `WhisperTranscriber` (`Options`, `Cancelled`, `transcribe`, `detectLanguage`, `decodeWithFallback`) | `whisper_transcriber::{WhisperTranscriber, Options, TranscribeHooks, NoHooks, Cancelled, JavaRandom, compression_ratio, is_cancelled}` | the decoding protocol |
| `WordAligner` (`Timing`, `align`, `tidy`, `mergePunctuations`, `splitWords`, `splitOnUnicode`, `medianFilter`, `dtw`) | `word_aligner::{Timing, align, tidy, dtw}` (the rest module-private) | word timestamps from cross-attention |
| `Transcript` (`Segment`, `Word`, `FORMATS`, `render`, `verbose`, `srt`, `vtt`, `contentType`, `stamp`) | `transcript::{Transcript, Segment, Word, FORMATS, stamp}` | the five renderings |
| `Languages` (`NAMES`, `code`) | `languages::{NAMES, code, name}` | 100 codes / English names / aliases |

The protocol, line for line from `WhisperTranscriber.java`:

1. **Mel and windows.** `LogMel::compute(audio, windowFrames * HOP)` once for the whole recording plus 30 s of zeros;
   `contentFrames = frames - windowFrames`; a window is copied at `seek`; `stride = windowFrames / sourcePos` (1500
   positions per window); `timePrecision = stride * HOP / 16000` seconds. The window advances by the last complete
   timestamp pair, or by a whole window without one; `seek` never stays put (`seek <= previousSeek` moves by `segSize`).
2. **Special tokens.** `WhisperTranscriber::new` reads `generation_config.json` when present: `decoder_start_token_id`,
   `eos_token_id`, `no_timestamps_token_id` (through the tokenizer first, then the config fallback), `prev_sot_token_id`,
   `max_initial_timestamp_index` (default 50), `lang_to_id` (or the multilingual `Languages::NAMES` tokens), `alignment_heads`
   (default: all heads of the last half of the decoder), `suppress_tokens`; the task, previous-text, `<|startoflm|>` and
   no-speech tokens are always suppressed. `blank_id` is the single token of `" "` or -1.
3. **Language.** With no language the first window runs the decoder on `[sot]` and softmaxes over the language token
   ids: top five probabilities, stable sort as Java's object `Arrays.sort`, picked for the whole recording. An
   English-only model requires `en` and refuses `translate`.
4. **Per window.** The prompt is `[prevId] promptTokens [sot]`, then `[lang, transcribe|translate, notimestamps?]`;
   `maxNew = min(maxTokens, targetPos/2, targetPos - pos)`. At every step the filters apply (blank and eot suppressed at
   the first step, the suppress list, timestamp pairs, non-decreasing timestamps, first timestamp bounded, and a
   timestamp forced when the total timestamp probability mass beats the best text token). Sampling is `argmax` at 0, or
   the cumulative `exp((logit-max)/temperature)` with `JavaRandom` (the Java 48-bit LCG) and `BEST_OF = 5` draws.
5. **Fallback.** A window whose `compression_ratio > 2.4` or `avg_logprob < -1` is decoded again at 0.2, 0.4 ... 1.0
   (unless it is silence: `no_speech > 0.6 && avg_logprob < -1`); `BEST_OF` picks the attempt with the best
   `sum_logprob / max(1, tokens.len())`.
6. **Word timestamps.** `add_word_timestamps` runs one decoder pass over `[sot, lang, task, notimestamps, text, eot]`,
   takes the cross-attention of the alignment heads (`used = min(sourcePos, numFrames/2)`), and `WordAligner::align`
   renormalises over used frames, standardises per column, median-filters width 7 with reflect padding, averages heads,
   runs DTW (`cost = -mean`, steps diagonal / down / right with ties to the right) and cuts words with
   `splitOnUnicode` / `splitWords` (CJK per character; punctuation kept as its own piece then merged into neighbours by
   `tidy`). Segment edges are extended / clipped to the words at their edges.
7. **Transcript.** Text is `sum(segment.text).strip()`; `verbose_json` rounds times to 5 decimals (`Math.round(v *
   100000) / 100000`), `srt` numbers cues with `HH:MM:SS,mmm`, `vtt` starts `WEBVTT\n\n` with `.` milliseconds, `json`
   is `{"text":"..."}`, `text` is the text plus `\n`; `contentType` is `text/plain; charset=utf-8` for text / srt / vtt and
   `application/json` otherwise.

**Worked example of a compression ratio that changed a decision.** For `short_03s` the temperature-0.8 decode has
tokens `[263, 135, 135, 135, 135, 135, 123, 358, 358, 165, 135, ...]`; its text is four U+FFFD, U+02FF (`˿`) and eleven
U+FFFD: 47 UTF-8 bytes. Java's `Deflater` (zlib) compresses those to 21 bytes, `47 / 21 = 2.2381`, below the 2.4 limit,
so the window is accepted at temperature 0.8 and no fallback happens (`short_03s.verbose.json` has `temperature` 0.8).
The port first used `flate2`'s `zlib-rs` backend, which encodes the same string in **19** bytes: `47 / 19 = 2.4737 > 2.4`,
so it thought the decode was repetitive and fell back to temperature 1.0, whose text differs completely. The exact fix
is the C `zlib` backend of `flate2` (the same zlib implementation Java's `Deflater` uses); Java's byte counts now match
bit for bit (`47 -> 21`, the 60-byte test sentence `60 -> 64`, the repeated `"Thank you. "` `220 -> 22`). The old unit
test itself had wrong expected numbers (`62 / 66`); it was corrected to the Java outputs.

**Float rounding in `verbose_json`.** Two segments in the fixtures (`mixed_3s_nots` segment 2 and `long_31s_words`
segment 27) print a different fifth decimal of `avg_logprob` (`-0.79778` vs `-0.79779`, `-0.8689` vs `-0.86889`). The
CPU net's logits agree with Java to about `2e-7` (chapter 15 §15.6) and these two values sit within `2e-7` of the
half-unit of `Math.round`, so the 1e-5 rounding flips. `assert_json_close` in `tests/transcriber.rs` requires every
key, key order, string, integer token and boolean to be equal and allows only numeric values (all 1e-5-rounded fields)
to differ by at most `2e-5` (one printed unit). Every other rendering and the complete decode trace are compared byte for
byte.

## 22.3 A4: text-to-speech

📐 `jllm_media::audio::{oute_text, number_words, outetts, wav_tokenizer_decoder, time_stretch, speech}`

| Java | Rust | What it holds |
|---|---|---|
| `OuteText` (`Word`, `PUNCT`, `process`, `promptText`, `wakati`, `asciify`) | `oute_text::{Word, PUNCT, process, prompt_text, wakati, asciify}` | text front end |
| `NumberWords` (`of`, `integer`, `three`) | `number_words::{of, integer}` | inflect-style English names |
| `OuteTts` (`isOuteTts`, `load`, `prompt`, `synthesize`, `generateTokens`, `codesOf`, `generateCodes`) | `outetts::OuteTts` implementing `SpeechModel` | Qwen2 prompt, sampling, retry, codec |
| `WavTokenizerDecoder` (`new`, `decode`, `backbone`, `samplesFor`, `istft`, `attention`, `groupNorm`, `resample` / `im2col`) | `wav_tokenizer_decoder::WavTokenizerDecoder` | 4096-code vocoder, 320 samples per code |
| `TimeStretch` (`stretch`) | `time_stretch::stretch` | WSOLA speed change |
| `Speech` (`synthesizeLong`, `trimSilence`, `split`) and `SpeechModel` (`Options`) | `speech::{synthesize_long, trim_silence, split, SpeechModel, SpeechOptions, SpeechHooks, NoSpeechHooks}` | long text, trimming, the model trait |

**OuteText.** `process` deletes `'` and `` ` ``, runs `wakati` (letters — including marks — runs, ASCII digit runs,
single symbols; a quote next to `.,!?` joins it as MeCab does), joins with two spaces between words and one before
punctuation tokens, removes isolated whitespace, runs `asciify` (ASCII kept; ß -> ss, Æ -> AE, ø -> O, Ł -> L, Ð -> D,
Þ -> Th; others NFKD and ASCII-only; curly quotes / dashes mapped; CJK dropped), turns dashes into spaces, lower-cases,
spells numbers with `NumberWords`, removes everything outside `a-zA-Z`, non-ASCII BMP, the known punctuation and white
space, collapses whitespace, strips, and attaches `<|comma|>`-style tokens from the original text as `before` / `after`
on each word. `prompt_text` joins words with `<|space|>`. Worked example: `Hello, world.` →
`hello<|comma|><|space|>world<|period|>`; `3.14` → `three<|period|><|space|>fourteen`; `Straße` → `strasse`;
`Wait... what? Really?! No way!` → `wait<|period|><|period|><|period|><|space|>what<|question_mark|><|space|>really<|question_mark|><|exclamation_mark|><|space|>no<|space|>way<|exclamation_mark|>`.
`NumberWords::of("3.14")` → `three point one four`; `"1234"` → `one thousand, two hundred and thirty-four`;
`"1010"` → `one thousand and ten`; `"101"` → `one hundred and one`; more than 36 digits are read digit by digit.

**OuteTts load and prompt/synthesis.** `OuteTts::load(s, hub, dir)` follows Java line for line: it validates
`AudioSettings::of(s)`, loads the 10 embedded speakers (`outetts-speakers.json`, skipping a profile whose words differ
from `OuteText::process(text)` with the Java message), finds `audio.codec-repo` / `audio.codec-file` first under
`dir.abs().parent()/<repo with / → _>/` and then under `model.dir/<repo with / → _>/`, downloads it through
`HuggingFaceHub::ensure` into the first folder when neither exists, opens `WavTokenizerDecoder` with
`AudioSettings::cpu_threads(s)`, then builds the Qwen2 model through `ModelLoader::load` with the same settings
overrides as Java (`model.dir = dir.abs().parent()`, `model.repo = dir.file_name()`, `model.quant = audio.tts.quant`,
`backend.ctx = audio.tts.ctx`, empty `model.gguf-file` / `model.gguf-quant`, `model.revision = main`). The loaded
engine's description (`lm.weights().arch.core().architecture`, `engine.model().name()`) and the engine's
`Arc<Engine>` are kept together with the `ModelLoader::Loaded` ownership so dropping `OuteTts` closes the engine as
Java's `close` closes `lm`; a constructor failure drops both `lm` and the codec. `OuteTts::new` remains for callers
with an `Arc<Engine>` and codec already built.

`is_oute_tts` checks `config.json`, `tokenizer_config.json` containing
`<|audio_start|>`, `<|text_start|>`, `<|space|>` and not `<|c1_0|>`, and `tokenizer.json`. The 10 reference voices are
embedded from `fixtures/media/audio/outetts-speakers.json`; each profile's words must equal `OuteText::process` of its
text, else it is skipped with the Java message. `prompt(text, voice)` builds
`<|im_start|>\n<|text_start|>{words}<|text_end|>\n<|audio_start|>\n`, with `<|space|>{new words}` after the speaker's
words and the speaker's audio as `the<|t_0.23|><|235|>...<|space|>\n` per word (`%.2f` duration). `synthesize`
selects `audio.tts.voice` / first voice when blank, encodes the prompt with special tokens allowed, computes
`maxNew = min(maxFrames>0 ? maxFrames*2 : 4096, ctx - ids.len() - 8)` (at least 64), runs the ordinary `Engine` with
`SamplingParams(temperature, topK, topP, 0, repetitionPenalty, 0, 0, seed, maxNew, [])` up to 3 attempts (seed `seed +
7919*attempt`), filters tokens in `[audioBase, audioBase+4100)` into codes, decodes them, trims silence
(`trim_silence`) and retries when `trimmed/24000 - 0.32 < 0.08*words` or `frames/75 > 2*words + 3` unless greedy / last.
`generate_tokens` / `generate_codes` / `codes_of` / `prompt_ids` / `prompt_text` are the tools/tests entry points.

**WavTokenizerDecoder.** Weights come from llama.cpp's `WavTokenizer-Large-75-F16.gguf` (`architecture =
wavtokenizer-dec`; F16 / F32 tensors expanded with `jllm_formats::codec::dequantize_row`). `samples_for(frames) =
frames * 320`. Shapes: codebook `[4096][512]`, `embed` Conv1d 512→768 k7 pad 3, `pos_net` two ResBlocks (GroupNorm 32
groups of 24 channels over all frames, swish, Conv1d k3) → one 768-wide self-attention (Q/K/V/out 1x1 convs, scale
1/√768, softmax of 32-row blocks) → two ResBlocks → GroupNorm, LayerNorm (`eps = 1e-6`), 12 ConvNeXt blocks
(depthwise k7 pad 3 with bias, LayerNorm, 768→2304, exact GELU, 2304→768, learned `gamma`, residual), final LayerNorm,
head 768→1282. `istft`: 641 magnitudes `exp(min(m, 100))` and 641 phases `p`, DC / Nyquist imaginary parts zeroed,
mirrored conjugate spectrum into a 1280-point forward FFT (`rustfft`), `/ 1280` times a periodic Hann window,
overlap-add at hop 320, divide by the squared-window envelope, trim 480 samples at both ends: `(T-1)*320 + 1280 - 960 =
320*T` samples. 75 codes give 24 000 samples = 1.00 s at 24 kHz. Codes are clamped to `0..=4095`. The decoder is
`Sync`; `decode` takes an internal mutex like Java's `ReentrantLock`; optional `enable_trace` / `take_trace` replaces the
public `trace` list.

**TimeStretch (WSOLA).** Hop `hs = max(8, rate/100)` (10 ms), frame `2 hs` (20 ms), search ±`hs/2`, output length
`round(len/speed)`, Hann `0.5 - 0.5 cos(2π(i+0.5)/n)`. Frame `k` targets `round(k*hs*speed)`; from frame 1 onward the
offset `d` in `[-tol, tol]` maximising `dot / sqrt(1e-9 + Σ a²)` against the samples that would naturally follow the
previous frame (`prev + hs`) is chosen; frames are windowed and overlap-added, then cut to `out_len`. Speed 1 (or fewer
than 4 samples) returns the input. Worked example (`rate 24000`, `speed 1.5`): `hs = 240`, `n = 480`, `tol = 120`,
1 s (24 000 samples) becomes 16 000 samples = 67 frames; a 440 Hz tone stays at 440 Hz for 0.5, 1.5 and 2.0.

**Speech.** `trim_silence`: 10 ms RMS windows, threshold `max(0.003, 0.08 * max)`, first / last above threshold, keep
12 windows before (0.12 s) and 20 after (0.2 s), linear fade `rate/200` (5 ms) at both ends. `split(text, max)`: strip,
collapse Java ASCII whitespace to spaces, break after `.!?。！？\n` when followed by space or end; sentences longer than
`max` are split at `,;:` then spaces; pieces are joined up to `max`. `synthesize_long`: reject text longer than
`max_chars` (UTF-16 length, Java message), split into pieces of 220 characters, synthesize each with speed 1, insert
250 ms of zeros, concatenate, then `stretch` to `speed`.

## 22.4 A5: the API glue

📐 `jllm_media::audio::{audio_api, audio_cli, audio_models, audio_settings, whisper_model}`

| Java | Rust | Notes |
|---|---|---|
| `AudioApi` (`Reply`, `WhisperDefaults`, `transcribe`, `transcribeStream`, `speech`, `modelObjects`) | `audio_api::{Reply, WhisperDefaults, transcribe, transcribe_stream, speech, model_objects}` | plain values; no HTTP types |
| `AudioCli` (`load`, `transcribe`, `speak`) | `audio_cli::{load, transcribe, speak}` | prints to stdout / stderr, returns `Result` |
| `AudioModels` (`Kind`, `Entry`, `detect`, `load`, `list`, `has`, `get`, `resolve`, `unload`, `close`, `looksLikeAudio`) | `audio_models::{AudioModels, Kind, Entry, AudioModelError}` | `Mutex<Vec<Entry>>`, insertion order |
| `AudioSettings` (`of`, `cpuThreads`, `require`) | `audio_settings::{AudioSettings, validate_audio}` | typed `audio.*` validation |
| `WhisperModel` (`load`, fields) | `whisper_model::WhisperModel` | `transcriber()` builds on demand |

`Reply` is `{ status, content_type, body: Vec<u8> }` with `Reply::json`, `Reply::error` (OpenAI's
`{"error":{"message","type","param":null,"code"}}`) and `Reply::bad` (400 `invalid_request_error`).
`AudioApi::prepare` validates the upload (missing / empty file, `response_format` in `json,text,srt,vtt,verbose_json`,
`temperature` numeric and 0..1), decodes with `AudioDecoder`, builds `Options` (language / prompt trimmed, blank → null,
translate, words from `timestamp_granularities[]` or `timestamp_granularities` containing `word`), applies
`WhisperDefaults::of(AudioSettings)` and returns a 400 `Reply` on the first error. `transcribe` returns 200 with
`Transcript::content_type` and the rendered body; `Cancelled` becomes 499 with code `cancelled`; other argument errors
are 400. `transcribe_stream` returns `Some(400)` for a bad request and otherwise emits:
`{"type":"transcript.text.segment","id","start","end","text"}` per segment, `{"type":"transcript.progress","progress"}`
after each window (`Math.round(f*1000)/1000.0`), and a final
`{"type":"transcript.text.done","text","language","duration","transcript":<verbose object>}` (or `{"type":"error", ...}`).
`speech` validates `input`, `response_format` (`wav,pcm,mp3,opus,aac,flac`), speed 0.25..4, voice in `model.voices()` or
`default`, reads `temperature` / `seed`, synthesizes long, encodes, and replaces `rate=24000` in the content type with
the model's sample rate. `model_objects` gives `id`, `object: "model"`, `created: loaded_at / 1000`, `owned_by:
"jllm-serve"`, `kind`, `backend`.

`AudioModels` detects a Whisper folder (`config.json` `model_type = whisper`) or an OuteTTS folder; `load` checks
settings, loads the model (Whisper on the selected backend, or OuteTTS through `OuteTts::load`), rejects duplicate ids
with `AudioModelError::AlreadyLoaded` (Java's `IllegalStateException`) and resolve / unload misses with `NoSuchModel`
(Java's `NoSuchElementException`), so a server can downcast and answer 404 `model_not_found`. `resolve(kind, id)`
returns the named model of that kind, or the only loaded model of that kind when the id is missing or unknown, or the
Java error text. `AudioSettings::of` validates
every `audio.*` key with Java's messages (backend / metal decoder / threads / resident MB / max seconds / upload MB
1..4096 / max chars 16..100000 / quant via `QType::parse` / ctx ≥ 1024 / temperature 0..2 / top-k / top-p /
repetition penalty / ffmpeg / codec file `.gguf`), resolves `backend=auto` to `cpu` when `backend=cpu`, and computes
`max_upload_bytes = MB << 20`; `cpu_threads` follows Java's `audio.threads → backend.threads → all processors`.
`AudioCli::load` computes `model.dir/<repo with / → _>`, and when `config.json` is missing downloads through
`ModelLoader::download` with the Java overrides `model.repo`, empty `model.gguf-file` and `model.gguf-quant` before
`AudioModels::load`; `AudioCli::speak` therefore runs the whole `OuteTts::load` → `Speech::synthesize_long` →
`Wav` pipeline, and `AudioCli::transcribe` loads Whisper through the same `AudioModels::load`.

`WhisperModel::load` accepts the Java backend names and applies Java's exact selection: `"cpu"` builds `WhisperCpu`;
any other name tries `WhisperMetalLoader` (`jllm_metal::metal::available` with the default options, compiling
`audio.metal` through the A6 loader, exact from `JLLM_AUDIO_METAL_EXACT`, decoder mode from `audio.metal.decoder` or
`JLLM_AUDIO_METAL_DECODER`); `"metal"` propagates a Metal build error or fails with `the Metal backend is not
available` when the loader returns `None`; `"auto"` prints
`whisper: Metal not used (<error>), falling back to the CPU` and uses `WhisperCpu`. The weights are one
`Arc<WhisperWeights>` shared by the CPU fallback net and the Metal net (the Rust analogue of Java keeping one
`WhisperWeights` across a failed `tryCreate` and the CPU net), so `WhisperModel::weights()` is the model's weights
regardless of backend; `transcriber()` builds the `WhisperTranscriber` on demand over the chosen net. The server
route module (`jllm-server/src/audio_routes.rs`) uses the same selector for its `WhisperModel::load_with` /
`AudioModels::load_whisper_with`, calls the real A4 `OuteTts`, `Speech::synthesize_long` and `TimeStretch` through
`audio_api::speech` for `POST /v1/audio/speech`, and has no `WP A4` boundary left.

## 22.5 Decisions

* **A3 compression ratio: C zlib, not `zlib-rs` or `miniz_oxide`.** Java's `Deflater` is zlib's default deflate; only
  the C zlib backend reproduces its byte count on the repeated-U+FFFD text that decides the fallback (see §22.2). The
  crate depends on `flate2` with `default-features = false, features = ["zlib"]` (`libz-sys`).
* **A3/A4 use the A2/A1 helpers, not new math.** Dense products are `dense::Mat` (`gemm`), attention scores / context in
  WavTokenizer use `jllm_cpu::dense::matmul_f32`, softmax / swish use `jllm_cpu::vector` (`exp_fast`, `softmax_exp`), FFT
  is `rustfft` through `audio::Fft`, GELU / LayerNorm / GroupNorm are the Java formulas in `f32`/`f64`. No `unsafe` in
  any new module.
* **A4 text processing uses `unicode-normalization` and `unicode-general-category`** for Java's `Normalizer.Form.NFKD`
  and `Character.getType` in `wakati`; the 20-sentence and 420-number Python fixtures are the check.
* **A5 is HTTP-free.** `AudioApi` returns `Reply` values and takes a `field` closure, exactly the seam both Java servers
  share; the server `AudioRoutes` calls `audio_api::speech` directly and adapts its `Reply`.
* **The transcriber is built when asked.** `WhisperModel` stores `Arc<dyn WhisperNet>`, the tokenizer and the shared
  `Arc<WhisperWeights>` and returns a borrowing `WhisperTranscriber`; no self-referential struct or `unsafe` is needed.
* **Registry errors are typed.** `AudioModelError::{NoSuchModel, AlreadyLoaded}` inside `Error::Other`, with
  `AudioModelError::of(&Error)`, preserving Java's distinction between `NoSuchElementException` and
  `IllegalStateException` for the HTTP layer.
* **`OuteTts::load` uses the L1 loader.** `ModelLoader::load` returns `Loaded { weights, engine: Arc<Engine> }` so
  `OuteTts` can keep the engine shared with its methods and still drop `Loaded` (which closes the engine and forgets
  the paged decision) when the TTS model is released, matching Java's `OuteTts.close`. `AudioCli::load` calls
  `ModelLoader::download` with the Java overrides when the local folder has no `config.json`.

## 22.6 Differences from Java

* **Compression ratio:** fixed to Java (C zlib backend). `verbose_json` numeric comparison allows the 1e-5 rounding
  flips from the CPU's ~2e-7 logit difference; all other formats and the trace are exact.
* **Exceptions are `Result` values/errors.** `Cancelled` is an `Error::Other` wrapping `Cancelled`, recognised by
  `whisper_transcriber::is_cancelled`; invalid arguments are `Error::InvalidArgument` with Java's messages; I/O is
  `Error::Io`; `AudioModelError` distinguishes registry errors.
* **`OuteTts::load` error wrapping.** Rust propagates `ModelLoader::load`'s error directly; Java rethrows `IOException`
  / `RuntimeException` unchanged and wraps other checked exceptions as `cannot load <name>: <message>`. The loader's
  Rust errors are the workspace `Error` values (`InvalidArgument`, `Io`, `Format`, `Other`) and no extra wrapping is
  added, so settings, missing files and Hub errors show the same messages.
* **Whisper Metal (`WhisperModel` backend `metal` / `auto`)** uses the A6 `WhisperMetal` and its loader with Java's
  fallback rules; the remaining difference is that `audio.resident-mb` is still ignored (A2 keeps all weights as
  resident floats, with no mapped-file lazy conversion), and `audio.metalExact` is the environment variable
  `JLLM_AUDIO_METAL_EXACT` rather than a JVM property.
* **`OuteTts` trace** reads environment variable `JLLM_AUDIO_TRACE` instead of Java system property
  `jllm.audio.trace`; the `Engine::Result.stats()` trace line of Java is not printed (only the frames / codec timing line).
* **`Speech.split`** works on Unicode `char` counts; Java counts UTF-16 `char` units, so supplementary-plane characters
  could split differently. ASCII/Unicode BMP text is identical (fixtures included). The whitespace collapse matches
  Java's default `\s` (ASCII).
* **`WavTokenizerDecoder`** is always 24 kHz with 320 samples per code, as Java. Its inverse-STFT overlap-add is
  sequential in Rust (Java parallelised the per-frame FFTs over its pool; the frames are independent). FFT (`rustfft`)
  and dense products (`gemm`) round differently in the last bits from Java's hand tile and FFT (documented in chapters 12
  and 15); the committed codec fixture compares SNR > 60 dB when the GGUF is present.
* **`AudioModels::load` duplicate** drops the newly loaded model rather than calling an explicit `close`; Rust's drop
  releases the pools and mappings. `AudioModels::looks_like_audio` catches panics like Java catches runtime exceptions.
* **`AudioApi` catches** any model error while Java only catches `IllegalArgumentException` / `IOException`; the response
  messages for the expected cases are identical. `transcribeStream` emits an `error` event for any failure (Java only
  catches argument / cancellation; other failures would escape).
* **`AudioCli::transcribe` / `speak`** return `Result<()>` and print the same lines; the Rust CLI crate (CL1) calls
  them. Stdout is not explicitly flushed after `print!` (process exit flushes, as in tests).

## 22.7 How it is checked

`cargo test -p jllm-media`:

* **`tests/transcriber.rs` (6 tests)**: the 16 manifest cases on the repository's `tiny-whisper` (tones, chirps, noise,
  silence, empty audio, 33 s multi-window, temperature sampling, prompt, max tokens, words, 31.5 s words, language
  detection, three errors) compared with the Java 21 fixtures in `fixtures/media/transcriber/` in all five renderings and
  the full decode trace (every encoder / decoder / cross-attention call); 6 hand-built `formats.tsv` transcripts
  (rounding, hours, negative times, non-finite values) in all renderings; the AudioTest `tinyWhisper` transcriber
  assertions; word timestamps top-level duplication; the 30-second + fallback-path coverage check; unknown format error.
  `verbose_json` uses the 2e-5 numeric check described above.
* **`tests/audio_speech.rs` (7 tests)**: `OuteText` / `promptText` equals the Python `outetts` TextProcessor on 20
  sentences; `NumberWords::of` equals `inflect` on 420 numbers; language names/codes; AudioTest `stretch` and `speech`
  cases (WSOLA lengths / 440 Hz pitch, speed 1 identity, silence trim length and fade, long-text split); `Speech`
  `synthesize_long` with a fake tone model (piece split, 250 ms pauses, max chars error); WavTokenizer codec check
  against `codec-ref.wav` with SNR > 60 dB **skipped gracefully** when `WavTokenizer-Large-75-F16.gguf` is not on disk
  (searched via `JLLM_WAVTOKENIZER`, `models/...`, `fixtures/cache/`); wrong-architecture GGUF error message.
* **`tests/audio_api.rs` (8 tests)**: AudioTest `api()` speech cases with the `Tone` model (wav 6000 samples, raw pcm
  12000 bytes, speed 2 ~3000 samples, five 400 cases, mp3 ffmpeg-or-400, format/content-type, 499 cancellation); the
  tiny-Whisper transcription cases (json default, verbose_json with words gran, srt content type, missing file, unknown
  format, temperature > 1, unreadable file, stream events incl. done/progress/segments and bad-request 400, unknown
  language 400, translate English-only 400, cancellation 499); `AudioModels` detect, resolve missing-kind message,
  local load/description/duplicate/unload/`modelObjects`, `looks_like_audio`; `AudioSettings` defaults and four bad
  settings with `audio.` in the error; `AudioCli::transcribe` on a local `tiny-whisper` folder and its missing `--audio`
  error. New A4/A5 path checks: `outetts_load_resolves_a_local_codec_before_the_language_model` copies the committed
  `tiny-qwen3-f32.gguf` as a fake codec in a temporary model layout and verifies `OuteTts::load` reaches
  `WavTokenizerDecoder` with the local candidate (and no longer returns the `WP L1` placeholder);
  `outetts_load_and_cli_speak_end_to_end_when_the_model_is_present` loads a real OuteTTS checkpoint and runs
  `AudioCli::speak` when `JLLM_OUTETTS_DIR` or a `models/OuteAI_OuteTTS-0.3-500M` folder is present, otherwise prints
  `SKIPPED: ...` and passes; `audio_cli_speak_validates_the_prompt_and_model_kind` checks the Java `speak needs
  --prompt "text"` error and the wrong-kind error on the local tiny-whisper folder; and
  `whisper_model_selects_metal_and_falls_back_like_java` checks CPU, `auto` Metal-or-CPU fallback and `metal`
  success/`the Metal backend is not available` against the tiny Whisper checkpoint.
* **Library unit tests (37 total)**: new ones cover `NumberWords` examples, `OuteText` known sentences, the 10 built-in
  voices load and match their text, the prompt for a voice (`en_male_1` and `Hello, world!`), `OuteTts::is_oute_tts`
  false on tiny Whisper, `TimeStretch` speed 1 and tone test,
  `Speech` trim/split, `WavTokenizerDecoder::samples_for` and `im2col` padding, plus the A3 compression-ratio zlib
  checks and the A6 loader `decoder_on_gpu` threshold test.

Measured counts (this worktree): `tests/transcriber.rs` 6 passed; `tests/audio_speech.rs` 7 passed (codec test skipped
with its note); `tests/audio_api.rs` 8 passed (the real-checkpoint OuteTTS load/speak test skipped with its note);
library unit tests 37 passed (plus 16 `tests/audio.rs`, 14 `tests/vision.rs` and 9 `tests/whisper_cpu.rs`): 97 tests
passed in all in those audio/vision groups. `cargo clippy -p jllm-media -p jllm-server --all-targets` is clean.
`cargo build --workspace` passes.

**Fixtures committed** (`rust/fixtures/media/audio/`): `outetext-ref.json`, `numbers-ref.json`, `codec-codes.json`,
`codec-ref.wav`, `outetts-speakers.json` (copied verbatim from Java `src/test/resources/audio/` and
`src/main/resources/org/robomiri/jllm/audio/`; each < 1 MB).

## 22.8 Not done

* **Real OuteTTS checkpoint and WavTokenizer GGUF end-to-end**: `OuteTts::load` and `AudioCli::speak` are wired to
  `ModelLoader::load`, the Hub codec download and the A4 synthesis path; the full fixture is not committed (the
  WavTokenizer GGUF is 130 MB and OuteTTS weights are separate), so the end-to-end test skips with a clear message
  unless `JLLM_OUTETTS_DIR` / `models/OuteAI_OuteTTS-0.3-500M` and the codec are present. The deterministic
  `tiny-qwen3-f32.gguf` test exercises the local codec resolution and decoder construction without needing them.
* **WavTokenizer against the real GGUF / PyTorch reference**: the test skips because the 130 MB GGUF is not in the
  worktree; the code path is a line-for-line port and the small unit tests cover `im2col`, `samples_for` and the
  architecture error, but no SNR number was reproduced here.
* **OuteTts prompt token ids against the Hugging Face tokenizer**: needs the OuteTTS model/tokenizer; `OuteText`
  outputs and the 10 speaker profiles are checked against the Python fixtures.
* **Metadata-only OuteTTS check of `AudioApi`**: the server speech route (`AudioRoutes`) calls `audio_api::speech` and
  uses the real A4 `OuteTts` / `Speech` / `TimeStretch`; the server test uses the `Tone` fake for the audio bytes and
  loads a real OuteTTS model only when a checkpoint is present (otherwise skips). Console controllers W6 are still
  outside this crate.
* **Memory-mapped Whisper weights / `audio.resident-mb`**: accepted and ignored (A2 keeps all weights resident as
  floats); `audio.metal.decoder` now selects the A6 GPU decoder (`auto` = `d_model >= 768`), with the JVM property
  replaced by `JLLM_AUDIO_METAL_DECODER` / `JLLM_AUDIO_METAL_EXACT`.
* **`OuteTts` stats trace** (`Engine::Stats` timing line) is not printed; only the codec/frame trace line goes to
  stderr under `JLLM_AUDIO_TRACE`.
