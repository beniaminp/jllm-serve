# 12 Media front ends: audio files, log-mel, resampling, picture decoding and preprocessing

This chapter covers the front ends of `crates/jllm-media`: work packages A1 (`audio/Wav`, `AudioDecoder`,
`AudioEncoder`, `Fft`, `LogMel`, `Resampler`) and V1 (`vision/ImageDecoder`, `Preprocess`, `Resize`, `ImageParts`,
`ImageFetcher`, `Rgb`, the parsing half of `MediaChat`). The models behind them (Whisper, CLIP, TTS) are later
packages. Java side: [docs/21](../../docs/21-audio.md), [docs/20](../../docs/20-vision.md); plan:
[docs/30 §30.5, §30.9.4](../../docs/30-rust-rewrite.md).

Contents: [12.1 In plain words](#121-in-plain-words) · [12.2 Audio](#122-audio) · [12.3 Pictures](#123-pictures) ·
[12.4 Decisions](#124-decisions) · [12.5 Differences from Java](#125-differences-from-java) ·
[12.6 How it is checked](#126-how-it-is-checked) · [12.7 Not done](#127-not-done)

---

## 12.1 In plain words

🧸 A model never sees a file. It sees numbers: 16 000 sound samples a second, or a grid of normalised pixels. This
crate turns what a client uploads into those numbers, and the numbers have to be the ones the Java engine (and
llama.cpp, and Hugging Face) produce, otherwise the same photo is "seen" differently by the two engines.

## 12.2 Audio

📐 `jllm_media::audio`

| Java | Rust | Note |
|---|---|---|
| `Wav.read / recognizes / write16 / writeFloat` | `wav::read / recognizes / write16 / write16_channels / write_float` | `Audio { channels: Vec<Vec<f32>>, sample_rate }`, `mono()` borrows for one channel |
| `AudioDecoder` | `AudioDecoder::{new, decode16k, ffmpeg_path}` | `audio.ffmpeg` = `auto` / `off` / path |
| `AudioEncoder` | `encoder::{encode, content_type, FORMATS}` | |
| `Fft` | `Fft` over `rustfft` | same call shape (`forward(xr, xi, yr, yi)`) |
| `LogMel` | `LogMel::{new, compute, filters}` | `realfft` for the 400-point frames, frames on scoped threads |
| `Resampler.resample` | `resampler::resample` | hand port |

**Files.** WAV chunks are walked as in Java (odd chunks padded, `data` size 0 / `0xFFFFFFFF` / too big means "to the
end"); `WAVE_FORMAT_EXTENSIBLE` takes the first two bytes of the sub-format GUID as the format. 8-bit WAV is unsigned
(`(b - 128) / 128`), AIFF and AU 8-bit are signed (`b / 128`); 24-bit is sign-extended and divided by 2^23.
A-law / mu-law use the same 8-bit expanders as Java and divide by 32768. The AIFF sample rate is an 80-bit float:
`mantissa >> 11` scaled by `2^(exp - 16383 - 52)`; `0x400E AC44 0000 0000 0000` is 44100. An empty data chunk is
never an error, even for an unsupported format (Java only notices when it reads the first sample).

**Log-mel**, worked numbers for Whisper: 16 kHz, `n_fft = 400`, `hop = 160`: 1.1 s = 17 600 samples plus 462 400 zeros
of padding is 480 000 samples, so `480000 / 160 = 3000` frames of 80 mels (the centred STFT has 3001 frames, the last
is dropped). Each frame reflects the signal around both ends (`i < 0 -> -i`, `i >= total -> 2 (total-1) - i`), applies
a periodic Hann window, takes the 201 power bins, multiplies by the Slaney filters (double precision), `log10(max(x,
1e-10))`, then `max(x, max - 8)` and `(x + 4) / 4`. Silence is every power `< 1e-10`, so every value is
`(-10 + 4) / 4 = -1.5`.

**Resampler.** Rates are reduced by their gcd: 44100 -> 16000 is `L/M = 160/441`. Each of the 160 output phases is a
Kaiser-windowed sinc FIR of `2 * ceil(24 / 0.345) = 140` taps (cutoff `0.95 * 16000/44100`), normalised to unit gain at
DC, stored as `f32`; output `j` uses phase `(j * 441) mod 160` at input position `j * 441 / 160`. When `L > 4096`
(44100 -> 16001) the nearest of 4096 phases is used.

**ffmpeg** runs with the Java arguments (`-nostdin -hide_banner -loglevel error -protocol_whitelist file,pipe
-format_whitelist <demuxers> -i <temp file> -vn -f f32le -acodec pcm_f32le -ac 1 -ar 16000 pipe:1`; encoding uses
`-f mp3 -c:a libmp3lame` etc.), a 60 s wait for the exit, and the same messages. Tests that need it skip when it is
absent or cannot encode a format.

## 12.3 Pictures

📐 `jllm_media::vision`

| Java | Rust |
|---|---|
| `Rgb` | `Rgb { width, height, data }`, `hash()` = SHA-256 of `"<w>x<h>:"` + pixels |
| `ImageDecoder.decode / dataUrlBytes` | `image_decoder::{decode, decode_with_limit, data_url_bytes}` |
| `Resize` | `resize::{resize, crop, calc_size_preserved_ratio}`, `Algo`, `Pad`, `Size`, `SizeRule` |
| `Preprocess(ClipModel, ...)` | `preprocess::preprocess(&VisionParams, &Rgb, Limits)`; V2 builds `VisionParams` from the mmproj |
| `ImageParts` | `image_parts::{has_images, extract, load}` on `jllm_base::Value`; `BadImage` |
| `ImageFetcher` | `ImageFetcher::{new, fetch}`, `image_fetcher::check`, `Uri` |
| `MediaChat.MARK / stripMarks` | `media_chat::{MARK, strip_marks}` |

**Decoding.** The header is read first and `w * h > 100 000 000` is refused with
`the image is WxH pixels, more than the limit of N`, before any pixel buffer exists (PNG: IHDR bytes; JPEG: SOF; GIF:
logical screen and frame; BMP: header). Alpha is dropped, gray is replicated, 16 bits are cut to the high byte.
PNG is `png` with `EXPAND` (palette, tRNS, 1/2/4-bit gray become 8-bit; 1-bit gray is 0 / 255, 2-bit `* 85`, 4-bit
`* 17`), JPEG is `zune-jpeg` (limits raised to 65535), GIF is `gif` (first frame, at its own size, palette index
colour even when it is the transparent one), BMP is a 200-line reader (1/4/8-bit palettes, RLE4/RLE8, 16-bit 5-5-5 or
bit fields, 24, 32, OS/2 core header, top-down). Bit-field components are scaled like `DirectColorModel`:
`(int)(c * (255f / maxval) + 0.5f)`.

**Resize** is Pillow's: weights from `support * max(scale, 1)`, normalised, `round(w * 2^22)` truncated, horizontal pass
then vertical, `+ 2^21`, `>> 22`, clamp. Worked check: Bilinear 13x9 -> 5x4 of the synthetic picture has SHA-256
`6271f4d3...`, Pillow's bytes. The size rules use `f32` arithmetic exactly as the Java code: 640x480 with align 28
and 6272..3 211 264 pixels gives 644x476, 10x10 is lifted to 84x84.

**Preprocess**: Gemma 3 = bilinear to a square, ceil-padded black; Qwen-VL = `calc_size_preserved_ratio` then
bicubic, ceil-padded; idefics3 = either the processor recipe (Lanczos, longest side, whole tiles, overview) or the
llava-uhd slicing (bicubic). `(v/255 - mean) / std` in `f32`.

**URLs.** `data:` URLs decode like `Base64.getMimeDecoder()` (non-alphabet characters skipped, padding optional,
Java's error texts including `incorrect ending byte at N`) or, without `;base64`, like `URLDecoder` (`+` is a space,
`%-1` is an error, `%+4` is 4). `ImageFetcher` allows only http(s), re-checks every redirect hop (6 at most), refuses
loopback / `10/8` / `172.16/12` / `192.168/16` / `169.254/16` / `fe80::/10` / `fec0::/10` / `fc00::/7` / any-local /
multicast and IPv4-mapped IPv6 of those (not `100.64/10`, as in Java), and cuts the download at `maxBytes + 1`.
Through a proxy: `HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY` and `NO_PROXY` (names, suffixes, CIDR); loopback never
goes through one; TLS trusts `SSL_CERT_FILE`, else `/root/.ccr/ca-bundle.crt` if present, else the built-in roots.

## 12.4 Decisions

| Question | Decision | Evidence |
|---|---|---|
| `Fft` -> `rustfft`? | yes | Java vs Rust FFT of sizes 1..1280 differ by < 1e-9 * n; the log-mel output is bit-equal to Java on every fixture (max abs diff 0) |
| `LogMel` -> `mel_spec`? | no, hand port with `realfft` | the filters, window and flooring must be Whisper's; filters equal Java's to 1e-12 |
| `Resampler` -> `rubato`? | no, hand port | rubato has no Kaiser window and different phase / cutoff / edge conventions; not a drop-in for numbers the Whisper tests depend on. The port equals Java (max abs diff 0 on 12 rate pairs (13 with the equal-rate case)). Not benchmarked against rubato |
| Image crate? | `png` + `zune-jpeg` + `gif` + own BMP | smaller than `image`, header sizes available before decoding |

## 12.5 Differences from Java

* 16-bit colour PNG: Java's `getRGB` gives `round(v * 255 / 65535)` (up to 1 above); Rust cuts to the high byte as the
  class comment says, as the Java gray path does, and as stb_image / llama.cpp do.
* Gray + alpha PNG: ImageIO converts the gray colour space (up to 73 levels off); Rust replicates the gray.
* JPEG: zune-jpeg vs libjpeg: mean abs diff 0.03 to 0.4, max 4 levels on the five test files.
* A huge BMP header is refused by the limit check (ImageIO says `Invalid width/height`).
* Damaged AIFF / AU headers are `IOException`-style errors (Java: runtime exceptions); `channels > 65535` is refused.
* ffmpeg: output capped at the longest accepted recording; a 15 minute watchdog on the read (Java waits for ever).
* `127.1` / `2130706433` hosts: Rust resolves them with `getaddrinfo` (both are loopback and refused); Java's `URI`
  gives no host for `127.1`.
* WAV / AIFF / AU files with a sample rate above 768 000 Hz are refused (the resampler's filter table would need over
  100 GB at 2^31-1 Hz: Java dies with an `OutOfMemoryError`, Rust would abort the process).
* `Resampler` with a non-positive rate returns a copy (Java divides by zero). `Fft::new(0)` panics.
* `ImageFetcher` refusals are `FetchError::Refused` (Java `IllegalArgumentException`); `ImageParts::load` turns them into
  `BadImage` with the message as is.

## 12.6 How it is checked

`cargo test -p jllm-media`: `tests/audio.rs` (15 tests) and `tests/vision.rs` (13) plus 2 unit tests, against the
fixtures of [fixtures/media](../fixtures/media/README.md): every audio file and error text equal to Java, writers
byte-equal, FFT, resampler and log-mel against Java and against `mel-ref.f32`; every lossless picture equal to the
true pixels, JPEG within mean 1 / max 6, resize and preprocess hashes equal, data URL and address-rule answers equal,
and a local HTTP server for the fetcher (redirect, loop, 404, size limits, private refusal). The front-end parts of
`AudioTest` (mel, fft, files, resampling) and `VisionTest` (resize, size rules, decoding, image parts, fetch rules) are
re-expressed there.

## 12.7 Not done

* `MediaChat.render` (needs the engine and chat template), `Mmproj.isMmproj / choose` (V2), CLIP encoders (V2).
* BMP: embedded JPEG/PNG, alpha bit fields, 2-bit and OS/2 64-byte headers. EXIF orientation (not applied in Java either).
* Public-internet fetch over HTTPS through the sandbox proxy was not exercised (only the local server).
