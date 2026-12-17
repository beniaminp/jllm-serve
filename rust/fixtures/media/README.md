# Media fixtures (A1, V1, V2, V3)

Written by the Java classes (`Wav`, `Fft`, `LogMel`, `Resampler`, `AudioEncoder`, `ImageDecoder`, `Resize`, `Preprocess`,
`ImageFetcher.check`) copied into a scratch directory and compiled with Java 21 (`ClipModel` and `Tokenizer` replaced by
stubs holding the few fields used); the generator programs are not in the repo. Explained in
[docs/12](../../docs/12-media-front-ends.md) (V1) and [docs/24](../../docs/24-vision.md) (V2/V3).

| Path | What |
|---|---|
| `audio/index.json`, `audio/<case>.{wav,aiff,aifc,au}`, `<case>.f32` | 54 synthetic files (every WAV / AIFF / AU encoding, odd chunks, streamed and truncated sizes, 14 error cases) and the Java decode (planar little-endian f32) or error text |
| `audio/write16_*.wav`, `writefloat_stereo.wav`, `encode_pcm.raw` | bytes the Java writers produce for one signal |
| `audio/fft.{json,f64}` | Java `Fft` output (interleaved re, im doubles) for sizes 1, 2, 3, 4, 7, 15, 97, 400, 1280 |
| `audio/dsp.json`, `resample_*.f32`, `logmel_*.f32`, `melfilters_*.f64` | Java `Resampler` (13 rate pairs on integer noise), `LogMel` (80 / 128 bins, padded, short) and the mel filter banks |
| `audio/mel-ref.f32` | copy of `src/test/resources/audio/mel-ref.f32`: transformers' `WhisperFeatureExtractor` on the chirp |
| `vision/index.json`, `vision/<case>.{png,gif,bmp,jpg}`, `.rgb`, `.java.rgb` | 50 pictures (hand-written PNG of every colour type / depth / Adam7, GIF, BMP incl. RLE and bit fields, ImageIO JPEG), `.rgb` = the true pixels, `.java.rgb` = what ImageIO gave when that differs |
| `vision/resize.json`, `crop.json`, `sizerule.json` | SHA-256 of Java `Resize` results (261 cases), the smart-resize sizes (126) |
| `vision/preprocess.json`, `preprocess_qwen2vl_tiny.f32` | Java `Preprocess` for 11 model settings: tile sizes, grids, SHA-256 of the float tensors, one full tensor |
| `vision/dataurl.json`, `fetch_check.json` | Java `dataUrlBytes` and `ImageFetcher.check` answers |
| `vision/tiny/{tiny-vl,tiny-q3vl}.gguf`, `mmproj-tiny-{vl,q3vl}.gguf`, `*-image*.rgb`, `*.f32`, `oracles.json` | V2/V3 tiny Qwen2.5-VL and Qwen3-VL text/projector GGUFs (model weights omitted except the embedding shape; tokenizer metadata present), random pictures, Java 21 `ClipCpu` embeddings / deepstack and `VisionContext.build` prompt tokens, span hashes and M-RoPE positions |
| `vision/vmath.json` | Java 21 `VMath` outputs (layer/RMS norm, activations, gated, add, attention full/windows, `rope2d`, GEMM with bias and stride) |
