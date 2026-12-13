# 13. The converter: safetensors to the quantized cache

The module `model_converter.rs` (with `fp8_quant.rs` and `mlx_quant.rs`) is the Rust twin of `model/ModelConverter`,
`model/Fp8Quant` and `model/MlxQuant` (work package M4 of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md)). The Java
chapters it follows are [docs/03](../../docs/03-safetensors.md) (checkpoint formats, MLX, FP8, the cache) and
[docs/12](../../docs/12-mixture-of-experts.md) (how experts are stacked). The cache file itself is [08 §8.2](08-weights-gguf-hub.md);
the tensor formats are [02](02-formats.md). Rules for the files: [AGENTS.md](../AGENTS.md).

| | | where |
|---|---|---|
| [13.1](#131-in-plain-words) | the idea | |
| [13.2](#132-rules-and-units) | rules, units, the plan of each family, a worked tiny Llama | `model_converter.rs` |
| [13.3](#133-shards-and-low-disk-mode) | opening and releasing shards, `--low-disk`, resume | `model_converter.rs`, `shard_provider.rs` |
| [13.4](#134-fp8-checkpoints) | block-scaled FP8 | `fp8_quant.rs` |
| [13.5](#135-mlx-checkpoints) | MLX affine and microscaling | `mlx_quant.rs` |
| [13.6](#136-how-it-plugs-in) | the `Converter` trait | |
| [13.7](#137-what-is-different-from-java-and-why) | the differences | |
| [13.8](#138-how-it-is-checked) | byte-identical to Java: tables, tests, how to regenerate | `tests/`, `fixtures/model/convert/` |
| [13.9](#139-not-done-and-uncertain) | what is left | |

---

## 13.1 In plain words

🧸 A Hugging Face model is a pile of big tables with the names the authors liked. The engine wants *its* tables: the
query, key and value matrices already cut the way a layer needs them, gate and up glued together, 256 experts stacked in one
slab, every weight squeezed into small blocks. The converter is the kitchen that reads the pile **one shard at a time**,
cooks each cache tensor from the raw ones (cut, glue, stack, squeeze, or just copy as 32-bit numbers) and writes it into the
cache. After each layer it makes a bookmark, so a crash costs at most one layer; when a shard has been used up it is closed
and, in `--low-disk` mode, deleted before the next one is downloaded.

Checkpoints that were already squeezed by someone else (FP8 with a scale per 128 x 128 block, Apple's MLX 4-bit) are first
*unsqueezed* on the fly, number by number, and then squeezed into the engine's format like any other.

## 13.2 Rules and units

📐 Every cache tensor is one **rule**: the names of the checkpoint tensors it reads, in order, and a function that computes it.

```
quantize(name, type)                        2-D tensor -> blocks of `type`, same name
quantize_as(cache, source, type, rows, cols) the same, with the shape checked
split_rows(cache, source, type, start, rows, total, cols)    rows [start, start+rows) of a fused matrix (Phi-3 qkv, MLA kv_a)
stack(cache, sources, type, rows_each, cols) several matrices as one [sum rows, cols] (gate+up; all experts)
flatten3d(cache, source, type, [a, b, c])    [a, b, c] as [a*b, c]: fused expert tensors, no data moves
gather(cache, sources, type, rows, ...)       a row permutation (Qwen3-Next q/gate and in_proj)
transposed_experts(..) / mxfp4(..)            gpt-oss and Llama 4 experts, bf16 or MXFP4 as shipped
f32_of / f32_plus_one / neg_exp / zeros       norms, biases and gains kept as f32; Gemma 1+w; Mamba A = -exp(A_log)
```

Quantization blocks run along a row, so cutting rows out of a matrix and quantizing them gives exactly the bytes of
quantizing the whole matrix and cutting afterwards. That is why `split_rows`, `stack` and `gather` can read the source
row by row and never build the combined float matrix.

A **unit** is an ordered list of rules: `embed`, `layer.0` .. `layer.N-1`, `final` (the final norm and the untied LM head).
The units are the resume points. The `Planner` builds them from the `Architecture` (norms, attention variant, MLP variant)
and from *which tensors the checkpoint has* (fused `qkv_proj`, fused `gate_up_proj`, 3-D expert tensors, `feed_forward`
versus `mlp`, MXFP4 blocks): how a file spells a tensor is a property of the files, not of the model.

**Worked example.** A tiny Llama (`make-tiny-model.py llama --vocab 128`, dim 128, ffn 192, 2 layers, GQA 4/2 with head dim 32), q4, head q8
gives 19 cache tensors in 4 units; the first ones, as the Java converter writes them and Rust reproduces:

```
unit embed     model.embed_tokens.weight                     Q8_0  128x128   32768 bytes at 0       (head format)
unit layer.0   model.layers.0.input_layernorm.weight         F32     1x128   16384 bytes at 32768    (one page: the vector is padded)
               model.layers.0.post_attention_layernorm.weight
               model.layers.0.self_attn.q_proj.weight        Q4_0  128x128   16384 at 65536
               ...k_proj 64x128, v_proj 64x128, o_proj 128x128
               model.layers.0.mlp.gate_up                    Q4_0  384x128   32768 (gate rows 0..191, up rows 192..383)
               model.layers.0.mlp.down_proj.weight           Q4_0  128x192   16384
unit final     model.norm.weight (F32), lm_head.weight (Q8_0)
```

`gate_up` is `stack` of `gate_proj [192, 128]` and `up_proj [192, 128]`. A Qwen3-MoE layer instead stacks
`8 x gate, up, gate, up, ...` into `mlp.experts.gate_up [E * 2m, dim]` and the `E` down matrices into `mlp.experts.down [E * dim, m]`.

Each rule is checked on its shapes: a 3-D tensor where a matrix is expected stops the conversion with
`expected a 2-D tensor, got model.layers.1.self_attn.q_proj.weight F32[2, 16, 32]`, and nothing is left behind (the writer is
dropped, an unfinished cache with no committed unit is deleted).

## 13.3 Shards and low-disk mode

A shard is opened (`SafeTensors::open`, a mapping) when a rule first needs a tensor in it. Before the first unit the converter
counts, per shard, how many planned reads there are (derived from the rules, never from a second list). After each unit, every
input of the unit is `done`; when a shard's count reaches 0 it is closed and handed to `ShardProvider::release`. Tensors
nobody reads (a tied model's `lm_head.weight`, `rotary_emb.inv_freq`, `mtp.*`) are never counted, so they do not keep a shard
alive. The same `done` runs for the units a resumed conversion skips, so a low-disk provider deletes the shards that the
previous run had already consumed.

Which shard a tensor lives in comes from `model.safetensors.index.json` (every name checked by `check_name`: plain `.safetensors`
names only, because the low-disk provider deletes `dir/name`) or, with no index, from the contents of `model.safetensors`.
Multimodal prefixes are mapped to the plain names (`language_model.model.X`, `model.language_model.X` -> `model.X`).

`HubShards` (in `shard_provider.rs`, from `ModelLoader.shardProvider`) is the provider for downloaded models: `ensure` returns
the file when it is there and otherwise asks `HuggingFaceHub::ensure` (resumable, SHA-256 verified, token only to the Hub);
`release` deletes the shard only with `model.low-disk` and prints `deleted <name> (model.low-disk)`; `commit_sha` is the
listing's commit or `None` offline. `LocalShards` never deletes.

Resume is the `Writer`'s job ([08 §8.2](08-weights-gguf-hub.md)): the sidecar `jllm-<quant>.partial.json` lists the committed
units; if they are a prefix of the plan and the `.bin` is long enough, the converter skips them.

## 13.4 FP8 checkpoints

📐 A linear layer `X` is `X.weight` (`F8_E4M3` `[out, in]`) and `X.weight_scale_inv` (f32 `[ceil(out/bh), ceil(in/bw)]`), with
`[bh, bw]` from `quantization_config.weight_block_size` (128 x 128 if absent). `w[r][c] = fp8(weight[r][c]) * scale[r/bh][c/bw]`
(multiplied, despite the name). A scale with one element is a per-tensor scale. The converter detects the format by any name
ending in `.weight_scale_inv`, and `Sources::tensor` returns a *computed* tensor whose `to_float` multiplies on the fly, so every rule
works on it like on a bf16 tensor. Worked: FP8 byte `0x38` is 1.0; with scale 2.0 in block (1, 0) of a 2 x 4 matrix with 1 x 2
blocks, row 1 columns 0..1 read 2.0 (`fp8_quant::tests::block_scales_by_hand`).

The one thing that does not work is a *fused 3-D expert tensor* in FP8 or MLX: `flatten3d` refuses it with a message
(`... is MLX- or FP8-quantized: not supported, use the bf16 checkpoint`). The rule knows because a `Src` carries `computed`.

## 13.5 MLX checkpoints

📐 `X.weight` is `uint32` words of `bits`-wide codes (low bits first), `X.scales` and `X.biases` are `[out, in/group]` (f16 / bf16 / f32).
`w = scale * q + bias`. The bit width and the group size of each tensor follow from the shapes (the checkpoint's group size is
tried first, then 64, 32, 128; bits must come out 2, 4 or 8). Worked: the word `0x76543210` read as 4-bit codes is 0, 1, .. 7;
with groups of 4, scales 0.5 / 2.0 and biases -1 / 10 the row is `-1, -0.5, 0, 0.5, 18, 20, 22, 24` (`affine_four_bit_by_hand`).
`mode: mxfp4 | mxfp8` has no biases: `X.scales` is one `uint8` E8M0 exponent per 32 columns, `w = fp(q) * 2^(e-127)` (255 is NaN; byte 0
is the subnormal 2^-127), with `fp` the E2M1 table or the E4M3 table of [02 §2.6](02-formats.md). `nvfp4` is refused with
`MLX quantization mode 'nvfp4' is not supported`.

## 13.6 How it plugs in

`ModelConverter` is a unit struct that implements `model_weights::Converter`; `ModelWeights::load_with_head(.., &ModelConverter)`
converts when no cache exists and again when the existing one is stale (08 §8.2). `model_converter::convert(dir, arch, quant, head,
shards, identity)` and `convert_local` are the plain functions. `NoConverter` stays for tools that must never convert.

## 13.7 What is different from Java and why

| Java | Rust | why |
|---|---|---|
| one `Arena` per rule, closed after the write | the `QTensor` is dropped after `Writer::put` | ownership does the job; peak memory is the same (largest tensor) |
| `SafeTensors.Tensor.reader() != null` | `Src.computed` | the reader field of the `jllm-formats` tensor is private and the crate is not touched here |
| `QTensor.allocate` + `setRows`, `parallel()` stream for MXFP4 | `QTensorBuilder` + scoped threads over whole rows | same bytes; no shared mutable state |
| the row callback may throw | the first error is kept in a `Mutex` and returned after the quantizer joined | `QTensor::quantize`'s callback cannot fail; the bytes of a failed tensor are never written |
| `Math.exp` | `f64::exp` (libm) then `as f32` | the two can differ in the last bit of the double; after the cast to f32 no difference showed in the tables below, but it is the one place where Rust and HotSpot are not the same code |
| `System.err.printf("\r...")` progress | `eprint!` the same text | |

## 13.8 How it is checked

* **`tests/converter_java.rs`**: 328 conversions, every one with **identical `.bin` and `.json` SHA-256** to the Java 21 `ModelConverter`:
  41 checkpoints x quant (q4, q8, q2k, q6k) x head (q8, q6k). The checkpoints are all 31 families of `scripts/make-tiny-model.py`
  (llama, mistral, qwen2, llama3rope, glm, glmedge, glm4, phi3, phi3short, phi3mha, phi3nowin, gemma2, gemma3, gemma3mm, gemma4, mamba,
  mamba3, qwen3moe, qwen3moeall, deepseek v2 / v2q / v3, qwen3next, qwen3next2, gptoss, gptoss_mxfp4, llama4, llama4mix, granite, nemotronh,
  jamba), `llama --attention-bias`, `llama --head-dim 64`, and the synthetic ones of `gen_quantized.py` (numpy): `bf16-llama`,
  `f16-qwen3moe`, `fp8-llama` (default blocks, one per-tensor scale, scales in a second shard), `fp8-qwen3moe` (64 x 64 blocks, per-expert
  tensors), `mlx4-llama` (embedding and head quantized, one 8-bit layer), `mlx8-qwen3moe` (bf16 scales), `mlxfp4-llama`, `mlxfp8-llama`.
  The table is `fixtures/model/convert/hashes.tsv` (family, quant, head, bin hash, json hash, bin bytes; 50 KB); a `.json` hash covers the
  `model` description, the tensor order, offsets and sizes. The test regenerates the checkpoints with `gen.sh` into the git-ignored
  `fixtures/cache/tiny-hf/` (about 100 MB) when they are absent, and skips with a message if python3 / numpy are missing. It takes ~45 s in release.
  The Java side was run twice and gave the same table.
* **`tests/converter.rs`** (8 tests): the parts of `ConverterTest` that need no downloaded model, on a synthetic Qwen2 written by the test:
  resume after a crash (a provider that fails when layer 1 asks for shard B; the sidecar lists `embed, layer.0`; the resumed run opens
  only shard B; the final `.bin` and `.json` equal a fresh conversion), four stale caches (layout, unparseable index, missing tensor, corrupt
  entry) each reconverted once to the same bytes and a valid one mapped with zero `ensure` calls, identity recorded / checked (same, none,
  other revision, other repo), head format in the file name (`jllm-q4_0-h6k`), the Q8-head cache untouched, a renamed wrong-head cache replaced,
  low-disk release order (shard B after layer 1's biases, then A, each opened once), rank check, missing tensor, bad shard name, duplicate
  names and overlapping offsets. The config-default checks of `ConverterTest.configs` are M1 and live in `arch_checks.rs`.
* **unit tests**: `fp8_quant` (block scales, per-tensor scale, grid mismatch, config), `mlx_quant` (tables, affine, microscaling, config
  errors), `shard_provider::hub_shards_delete_only_in_low_disk_mode`.

To regenerate the oracle: `fixtures/model/convert/gen.sh` (checkpoints), then
`xtask/scripts/gen-convert-hashes.sh <scratch-dir> > hashes.tsv` (compiles `xtask/java/ConvAll.java` against `../src/main/java` with Java 21
`--enable-preview --add-modules jdk.incubator.vector`, output in the scratch directory, the repository sources are not modified).

## 13.9 Not done and uncertain

* The hub-backed low-disk path is tested against a local file and an unreachable Hub (`HubShards`), not an end-to-end download of a sharded
  repository (the downloader itself is H1, tested in `tests/hub_server.rs`).
* `ConverterTest.resumeAfterCrash` halts a child JVM; here the crash is an error return, which leaves the same files (the writer is dropped
  without `finish`), but a process kill in the middle of a `write` is not exercised beyond what `quant_cache.rs` does with the Java-made partial cache.
* The progress line is printed with `eprint!` and no terminal check.
* Real checkpoints (DeepSeek-V3 FP8, mlx-community models) were not downloaded; the FP8 / MLX coverage is synthetic, written by `gen_quantized.py`
  with random codes, so value *ranges* of real models (e.g. NaN FP8 codes, which the generator avoids) are not covered.
* `Math.exp` vs `f64::exp`: see 13.7. Only Mamba / Granite / Nemotron-H / Jamba / Qwen3-Next use it; their 120 table rows match.
