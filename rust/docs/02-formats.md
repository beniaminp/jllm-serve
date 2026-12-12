# 2. Formats: ggml block types, quantized tensors, GGUF and safetensors files

The crate `jllm-formats` is the Rust twin of the Java classes that decide **what the bytes of a model mean**:
`model/QType`, `Ggml`, `Q2K`, `Q6K`, `QTensor`, `TensorSource`, `gguf/GgmlType`, `GgmlCodec`, `GgufFile` and
`safetensors/SafeTensors` (work packages F1b, F2 and F3 of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md)). The math of the
formats is not repeated here: it lives in [docs/06 §6.12](../../docs/06-quantization.md#612-the-other-ggml-block-formats-read-in-place-from-gguf-files),
[docs/13](../../docs/13-q2k-quantization.md) and [docs/16](../../docs/16-gguf.md). Rules for the files:
[AGENTS.md](../AGENTS.md).

| | | where |
|---|---|---|
| [2.1](#21-in-plain-words) | the idea | |
| [2.2](#22-the-pieces) | modules and the Java class each one replaces | `crates/jllm-formats/src/` |
| [2.3](#23-block-formats-and-dequantization) | layouts, the 17 `QType`s, a worked quantization | `ggml.rs`, `q2k.rs`, `q6k.rs`, `qtensor.rs` |
| [2.4](#24-the-qtensor-layout) | blocks, scales, padding: the offsets `QuantFile` will need | `qtensor.rs` |
| [2.5](#25-gguf-files) | the GGUF reader: validation, split files, a worked header | `gguf.rs` |
| [2.6](#26-safetensors-files) | the safetensors reader and the FP8 tables | `safetensors.rs` |
| [2.7](#27-what-is-different-from-java-and-why) | the differences | |
| [2.8](#28-how-it-is-checked) | the tests and their oracles | `tests/`, `xtask/` |
| [2.9](#29-not-done-and-uncertain) | what is left | |

---

## 2.1 In plain words

🧸 A model file is a very long list of numbers, but to save space the numbers are not written one by one. They are
packed in **boxes** of 32 or 256, and every box carries a note ("multiply what you find by 0.25"). This crate knows how to
open each kind of box (15 kinds, plus plain 16- and 32-bit numbers), how to read the file that holds the boxes (GGUF
from llama.cpp, safetensors from Hugging Face), and how to pack new boxes (four kinds: the ones the engine writes itself).
It never copies a model into memory: the file is mapped and every tensor is just "this many bytes starting here".

Everything the later packages need to *compute* with these boxes (SIMD kernels, Metal shaders) is checked against the plain,
slow, one-weight-at-a-time decoders in this crate, so they have to be right to the last bit.

## 2.2 The pieces

| Rust module | Java | What it holds |
|---|---|---|
| `qtype.rs` | `model/QType` | the 17 formats with block bytes, block size, scale bytes, "is a GGUF view" |
| `ggml.rs` | `model/Ggml` | layouts and scalar dequantizers of Q4_0, Q8_0, Q4_K, Q5_K, Q4_1, Q5_0, Q5_1, Q3_K, Q6_K, IQ4_NL, IQ4_XS, MXFP4, F16, BF16 (+ F32) |
| `q2k.rs`, `q6k.rs` | `model/Q2K`, `Q6K` | the Q2_K / Q6_K layouts, **quantizers**, dequantizers, scalar dot products |
| `qtensor.rs` | `model/QTensor` | `QTensor` (layout, `quantize`, `mapped`, `view`, `split`, `gather_experts`, `dequantize_row`), `QTensorBuilder` (the writable half of Java's `allocate` / `setRows`) |
| `ggml_type.rs`, `codec.rs` | `gguf/GgmlType`, `GgmlCodec` | the 32 ggml type ids with their geometry; which types are used in place, which are only dequantized |
| `gguf.rs` | `gguf/GgufFile` | the GGUF v2/v3 reader, split files, `MetaValue` |
| `safetensors.rs` | `safetensors/SafeTensors` | the safetensors reader, dtypes, FP8 tables, index.json |
| `tensor_source.rs` | `model/TensorSource` | the trait the weights loaders implement (M3 and G1 will) |
| `bytes.rs`, `mmap.rs` | `MemorySegment`, `FileChannel.map` | `Bytes` (shared sub-range of a mapping), `AlignedBuf` (16 KiB aligned zeroed memory), the one `unsafe` block |
| `halves.rs`, `javamath.rs` | `Float.float16ToFloat` ..., `Math.round` / `rint` / `min` | f16 / bf16 conversions and the Java rounding rules the quantizers depend on |

`QuantFile` (the quantized cache file) belongs to package M3 and is **not** here. Its layout functions are public so it
can be built on them: `qtensor::{PAGE, SCALE_ALIGN, align, blocks_per_row, scales_offset, byte_size}`, `QTensor::view`
(wrap a mapped page-aligned buffer) and `QTensor::data()`.

## 2.3 Block formats and dequantization

📐 Every format is `block_size` weights in `block_bytes` bytes. For the engine's two own formats the scale is *not* in the block:

```
QType     block (weights / bytes)   scale                       notes
Q4_0       32 / 16                  f32, separate region        nibbles: byte j = w[j] (low) | w[j+16] (high), (nibble - 8) * d
Q8_0       32 / 32                  f32, separate region        signed bytes, q * d
Q2_K      256 / 84                  inside (f16 d, dmin, 4-bit)  quantizer + dequantizer + dot (q2k.rs)
Q6_K      256 / 210                 inside (f16 d, i8 scales)    quantizer + dequantizer + dot (q6k.rs)
Q4_0G      32 / 18      Q8_0G 32 / 34      Q4_K 256 / 144      Q5_K 256 / 176      Q4_1 32 / 20     Q5_0 32 / 22     Q5_1 32 / 24
Q3_K      256 / 110     IQ4_NL 32 / 18     IQ4_XS 256 / 136    MXFP4 32 / 17       F16, BF16: "blocks" of 32 halves, 64 bytes
```

(`Q4_0G` / `Q8_0G` are llama.cpp's Q4_0 / Q8_0 with the f16 scale inside the block, used in place from a GGUF file.)
The decoders are in `ggml.rs`, one function per format, taking *the bytes of one row* (`&[u8]`, at least `cols / block_size *
block_bytes` long), `cols` and an output slice. They are written like the Java code, in the same order of float operations,
which is the definition of the result: Rust never fuses `a*b + c`, so the floats are the ones of `-ffp-contract=off` C.

**Worked example: quantizing to Q4_0, then decoding.** One row of 64 weights, built so the numbers are easy
(`fixtures/golden/quant/q4_0-grid.*`, produced by the Java engine). Block 0 is `(i - 8) * 0.25` for `i = 0..15` twice, so
`amax = 2.0` at the first value (-2.0). Then `d = max / -8 = -2.0 / -8 = 0.25`, `id = 1 / d = 4`, and a weight `x` becomes the
nibble `min(15, (int)(x * id + 8.5))`: -2.0 gives `(int)(-8 + 8.5) = 0`, 1.75 gives `(int)(7 + 8.5) = 15`. Byte `j` holds `x[j]` in
its low and `x[j+16]` in its high nibble, and here they are equal:

```
block 0 bytes   00 11 22 33 44 55 66 77 88 99 aa bb cc dd ee ff      scale 0.25  (f32, at byte 64 of the tensor)
decoded         (nibble - 8) * 0.25 = -2.0 -1.75 -1.5 ... 1.5 1.75   exactly the input
```

Block 1 has `d = 0.125` and one weight, -0.3125, that is exactly halfway between two levels: `-0.3125 * 8 + 8.5 = 6.0` gives nibble 6
(byte `46` in the file) and decodes to -0.25. The fraction is cut off, not rounded to even; Q8_0 uses `Math.round`
(halves up: 2.5 → 3, -2.5 → -2) where llama.cpp's `roundf` gives -3. `javamath.rs` implements Java's rules on purpose
([docs/30 §30.6](../../docs/30-rust-rewrite.md), "float → int casts" and `Math.round`), and `q8_0-ties` in the golden data pins them.

**Q2_K and Q6_K quantizers** (`q2k::quantize_block`, `q6k::quantize_block`) follow llama.cpp's `make_qkx2_quants` /
`make_qx_quants` with every float operation in Java's order (`w * l * l` is `(w * l) * l`; `(int) Math.rint(x)` is
`round_ties_even`; `Math.min` / `max` propagate NaN). The bytes they produce equal the Java engine's bit for bit, including
partial last super-blocks (a row of 320 weights is one full and one 64-weight super-block, the unused sub-blocks are zero bytes).

## 2.4 The QTensor layout

📐 A `QTensor` is `rows x cols` weights of one `QType` in one `Bytes`. The engine's layout is **blocks row-major, then the f32
scales (64-byte aligned), then zero padding to a multiple of 16 KiB**; the buffer itself starts on a 16 KiB boundary
(`AlignedBuf`) so Metal can wrap it without a copy. Two weights of the formulas:

```
blocks_per_row = ceil(cols / block_size)               row_offset(r)    = r * blocks_per_row * block_bytes
scales_offset  = align(rows * blocks_per_row * block_bytes, 64)
scale_offset(r)= scales_offset + r * blocks_per_row * 4
byte_size      = align(scales_offset + rows * blocks_per_row * scale_bytes, 16384)
```

Worked numbers (tested): Q4_0, 2 rows x 64 columns: 2 blocks of 16 bytes per row, blocks end at 64, `scales_offset = 64`, 4 scales of 4 bytes,
total 80 bytes padded to **16384**. Q8_0, 1000 x 4096: blocks 1000 * 128 * 32 = 4 096 000 bytes, scales 512 000, sum 4 608 000 =
281.25 pages, so `byte_size = 282 * 16384 = 4 620 288`. Q2_K and Q6_K have `scale_bytes = 0`: no scale region, just padding.

A **GGUF view** (`QTensor::mapped`) is different: exactly `rows * cols / block_size * block_bytes` bytes of the file, no
scales, no padding, no alignment. `QTensor::split(first, second, interleave)` presents two such views (a gate and an up
projection) as one logical matrix: with `interleave = m > 0` logical row `e*2m + k` is row `e*m + k` of the first view for `k < m`, else row
`e*m + k - m` of the second; `part_of` / `part_row` route a row. `gather_experts` copies chosen experts into new 16 KiB-aligned memory
(a split tensor is gathered view by view).

`QTensor::quantize(type, rows, cols, &row_source)` quantizes in parallel: `std::thread::scope`, one chunk of rows per available core,
each worker writing into its own slice of the blocks and of the scales (`split_at_mut`, no locks, no `unsafe`). `row_source(r, dst)` is
Java's `RowSource` and must be `Sync`.

## 2.5 GGUF files

📐 Byte layout: [docs/16](../../docs/16-gguf.md). `GgufFile::open(path)` maps every part (`name-00001-of-00003.gguf`: any part may be named, all must exist),
parses each header with bounds-checked reads and checks that **every tensor lies inside its file, is aligned to `general.alignment`, and does not overlap another**;
sizes are computed with `checked_mul`. A damaged file gives an error that names the file and the field, never a panic or an out-of-range read. The
error texts are the Java ones (the tests assert on pieces of them: `not a GGUF file`, `implausible counts`, `extends beyond the end`, ...).

**Worked header** (`fixtures/golden/tiny/tiny-qwen3-q4_0.gguf`): `GGUF`, version 3, 25 tensors, 19 key/values. After the key/values and the tensor
directory the header ends at byte 6616; alignment 32 rounds that up to 6624, which is where the first tensor, `token_embd.weight`
(`Q4_0`, `ne = [64, 256]`: 64 columns, 256 rows, 16384 weights = 512 blocks of 18 bytes = 9216 bytes), starts: `tensor.offset = 6624`. The next, `output_norm.weight`
(F32, 64 values = 256 bytes), is at 6624 + 9216 = 15840, the dump of `gguf_dump.py` says the same.

Rust shape: the mapping is a `Bytes` (an `Arc` of the mapped file) and a `Tensor` is `(name, dims, ggml_type, part, offset, size)`;
`GgufFile::data(&tensor)` returns a `Bytes` slice that keeps the mapping alive, so a `QTensor::mapped(...)` built from it does not borrow the
`GgufFile` (docs/30 §30.3). Metadata values are `MetaValue::{Int(i64), Float(f64), Bool, Str, Strings, Ints, Floats, Bools, Nested}`;
`num` / `dbl` / `str` / `bool` / `strings` / `longs` / `doubles` keep the Java defaults (`num` truncates a float like `Number.longValue()`).

`codec.rs`: `native_type(GgmlType)` is the in-place view (Q4_0 → `Q4_0G`, ..., F16, BF16), `dequantize_row` handles F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K ... MXFP4 and reports every other type
by name. Java keeps the "requantize these types to Q8_0 at load" set in a static fed by `-Djllm.gguf.requantize`; here it is a value, `RequantizePolicy`
(`from_property`, `backend_default(cpu)`, `native_type`), that the loader (G1) owns.

## 2.6 safetensors files

📐 `u64` little-endian header size N, N bytes of JSON, raw data. The header of the tiny fixture (`fixtures/golden/safetensors/tiny.safetensors`, 712 bytes: 8 + 608 + 96):

```
{"__metadata__":{"format":"pt","note":"tiny fixture"},"w_f32":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},
 "w_f16":{"dtype":"F16","shape":[4],"data_offsets":[24,32]}, "w_bf16":{... "shape":[2,2],"data_offsets":[32,40]}, ...,
 "scalar":{"dtype":"F32","shape":[],"data_offsets":[92,96]}, "empty":{"dtype":"F32","shape":[0,4],"data_offsets":[96,96]}}
```

`data_offsets` are relative to the end of the header, `end - begin` must be `numel * dtype bytes`, no two ranges may overlap, a name may not appear
twice (also across shards). The header is parsed with `jllm_base::json` (insertion order kept, so `tensors()` is in header order like Java's `LinkedHashMap`).
`SafeTensors::open` takes a file or a directory: with a `model.safetensors.index.json` it opens the distinct shard names of the `weight_map` (every one must
be a plain `*.safetensors` file name: no `/`, no `..`, so a downloaded index cannot point outside the directory); without one, all `*.safetensors` files, sorted.

`Tensor::to_float(start, dst)` converts F32, F16, BF16, F64 and both FP8 types to f32 from a flat element index; other dtypes are `Unsupported`.
The FP8 tables are built once (`E4M3`: bias 7, `0x7F` / `0xFF` are NaN, no infinity; `E5M2`: the upper byte of an IEEE half) and checked for all 256
codes against decoders written from the definition. `Tensor::computed(..., reader)` is the hook for MLX matrices (package M4): the floats come from a
`TensorReader`, the bytes stay the packed source.

## 2.7 What is different from Java and why

| Java | Rust | Why |
|---|---|---|
| `MemorySegment` slices, `Arena` | `Bytes` (`Arc<dyn Backing>` + offset + length), `AlignedBuf`, `memmap2` in `mmap.rs` | no self-referential structs; a tensor outlives the file object; the only `unsafe` is `Mmap::map` |
| 16 KiB aligned `arena.allocate(size, PAGE)` | over-allocate `size + PAGE` and start at the first aligned address | safe code, same alignment, tested |
| `float[] dst` + offset | `&mut [f32]` | slices carry the bounds; decoders panic on a short slice instead of reading wrong data (`QTensor` validates sizes at construction) |
| `IOException` / `IllegalArgumentException` | `jllm_base::Error::{Format, Io, InvalidArgument, Unsupported}` | same message text |
| `Math.round`, `rint`, `min`, `max`, `(int)` casts | `javamath.rs`, `f32::round_ties_even`, saturating `as` | the quantizers' bytes depend on them |
| `Float.floatToFloat16` | `halves::f32_to_f16` (round to nearest even), checked on all 65 536 halves | no `half` crate dependency for 40 lines |
| `ThreadLocal` scratch arrays | stack arrays (`[f32; 16]`, `[u8; 256]`), a per-worker `Vec` | no per-element or per-block allocation |
| `IntStream.parallel()` in `quantize` / `gatherExperts` | `std::thread::scope` over row chunks (`quantize`); `gather_experts` copies sequentially | rayon is not wanted (docs/30 §30.5); a memcpy of experts is bandwidth bound |
| `GgmlCodec` static requantize set from a system property | `RequantizePolicy` value | no mutable global |
| `QTensor.allocate` returns a writable tensor | `QTensorBuilder` (writable) then `finish()` → immutable `QTensor` | immutability is what makes `Bytes` sharing safe |
| `QTensor` fields `second`, `head`, `interleave` | `split: Option<Arc<Split>>` with `first`, `second`, `interleave` | same routing, no back pointer |
| regex for `-00001-of-00002.gguf` | a 15-character tail check | no `regex` dependency; same accepted names |

## 2.8 How it is checked

`cargo test -p jllm-formats`: **65 tests** (35 unit, 2 + 12 + 7 + 9 integration) and one ignored speed print.

| Test file | What | Oracle |
|---|---|---|
| `tests/dequant_golden.rs` | every block type bit-exact: 23 entries of random and quantized block bytes (`fixtures/golden/dequant-extra`, 4 rows x 512) through `codec::dequantize_row` **and** `QTensor::dequantize_row`; the 19 golden tensors of the real Qwen3 files (Q8_0, Q4_0, Q4_1, Q4_K, Q6_K) | `gguf.quants.dequantize` (Python twin of ggml); the Java `Ggml` class gives the same floats for the 22 entries that have a `QType` (`xtask/scripts/gen-quant-golden.sh`, JDK 21 here) |
| `tests/quantizers.rs` | Q4_0 / Q8_0 / Q2_K / Q6_K quantizer output, dequantized rows, `scales_offset` / `byte_size` / `row_offset` and Q2_K / Q6_K scalar dot products equal to the Java engine's, bit for bit, on 12 cases (mixed gaussian rows, zero, constant, spike, huge, tiny, on-grid rows, rows of 1024 and 320 weights, Q8_0 exact halves); `Q2KCheck` / `Q6KCheck` (exact round trip of on-grid rows, error bounds, zero row, layout); Q4_0 / Q8_0 against the `gguf` quantizer; `setRows`, `gatherExperts`, `split` | Java engine (`fixtures/golden/quant`), `gguf` |
| `tests/gguf_file.rs` | `GgufFileTest` ported (every value type, geometry, alignments 16 / 64 / 4096, split files, about 30 malformed inputs and every truncation of a file); the 9 tiny files and the 4 real files (when downloaded) against `gguf_dump.py`: all metadata and the whole tensor table (names, types, shapes, sizes, offsets); every matrix of each file wrapped as a `QTensor` and dequantized | `gguf` package (committed dumps in `fixtures/golden/gguf-dump`, plus a live run when Python is present) |
| `tests/safetensors.rs` | the numpy-made file (all dtypes, scalar, empty tensor, `__metadata__`); sharded directory and index; about 20 malformed headers; all 256 FP8 codes of both types; all 65 536 f16 / bf16 patterns | numpy (`fixtures/golden/safetensors/expected.json`) and independent decoders |
| unit tests in `src/` | f16 conversion over all 65 536 halves, Java rounding, geometry tables, the worked examples of docs/06 §6.12 (Q4_1, Q5_0, Q5_1, IQ4_NL, MXFP4, Q3_K, IQ4_XS decoded by hand) | hand-computed numbers of the docs |

Real-file tests print `SKIP: ... fetch-models` and pass when `fixtures/cache/models/` is empty. Speed of the reference path on this machine (release build, one core,
`cargo test --release -p jllm-formats -- --ignored dequant_speed`): **1.5 - 1.8 G weights/s** for Q8_0, Q4_0, Q4_K and Q6_K, 0.6 G weights of a model in 0.4 s. It is the
reference, not a kernel.

Regenerating the golden data: `python3 -I xtask/py/make_dequant_extra.py fixtures/golden/dequant-extra`, `python3 -I xtask/py/make_safetensors.py fixtures/golden/safetensors`,
`bash xtask/scripts/gen-quant-golden.sh` (needs a JDK; the three files `fixtures/golden/gguf-dump/*.json` come from `python3 -I xtask/py/gguf_dump.py FILE`).

## 2.9 Not done and uncertain

- **`QuantFile`** (package M3), `ModelWeights` and the GGUF weight loaders (G1) are not ported. `TensorSource` is only the trait.
- Q2_K / Q6_K quantizer bytes equal the **Java** engine's; no llama.cpp build was available, so equality with `quantize_row_q2_K_ref` itself is by the Java code's own claim.
  The Java Q8_0 quantizer is known to differ from llama.cpp on exact halves (kept on purpose).
- The Java side was run on a JDK 21 with `--enable-preview` for the FFM API (the project targets 26); the classes used here do not depend on the version.
- `gather_experts` is sequential. If model load shows it, split it over `std::thread::scope` like `quantize`.
- Dot products exist only for Q2_K / Q6_K (as in Java's `Q2K` / `Q6K`); the SIMD kernels of the other types are package C1 / C2.
- No `dequantize` for the other IQ / ternary types (`IQ2_*`, `IQ3_*`, `IQ1_*`, `TQ*`, `Q8_K`): they are listed in `GgmlType` and reported by name, like Java.
- The `__metadata__` values of a safetensors file are shown with `String.valueOf` rules only for strings, numbers and booleans (the format allows strings only).
