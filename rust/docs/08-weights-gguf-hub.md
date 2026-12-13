# 8. Weights: the quantized cache, GGUF models and the Hub downloader

Three work packages of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages), all in `crates/jllm-model`:

| Package | Java classes | Rust |
|---|---|---|
| M3 | `model/QuantFile`, `ShardProvider`, `ModelWeights` | `src/{quant_file,shard_provider,model_weights}.rs` |
| G1 | `gguf/GgufArchitecture`, `GgufFamilies`, `GgufWeights`, `GgufQwenNext`, `GgufModel` | `src/gguf/{architecture,families,weights,qwen_next,model,meta}.rs` |
| H1 | `hub/HuggingFaceHub` | `src/hub.rs` |

The Java side is [docs/03](../../docs/03-safetensors.md) (the cache file, §3.x), [docs/16](../../docs/16-gguf.md) (GGUF models, 16.12 the
families) and [docs/02](../../docs/02-download.md) (the downloader). The things these build on: [02](02-formats.md) (`QTensor`,
`TensorSource`, `GgufFile`, the codecs), [03](03-tokenizer.md) (`from_gguf`), [04](04-model-architecture.md) (`Architecture`,
the weight records). Rules: [AGENTS.md](../AGENTS.md).

| | | where |
|---|---|---|
| [8.1](#81-in-plain-words) | the idea | |
| [8.2](#82-m3-the-quantized-cache-file) | the two files, the byte layout, writing, resuming, staleness | `quant_file.rs` |
| [8.3](#83-m3-modelweights-and-shardprovider) | `ModelWeights::load` and its one-retry rule, the converter hook | `model_weights.rs`, `shard_provider.rs` |
| [8.4](#84-g1-from-gguf-metadata-to-an-architecture) | the metadata mapping and the three `jllm_gguf_*` keys | `gguf/architecture.rs`, `families.rs` |
| [8.5](#85-g1-tensor-names-and-what-is-read-in-place) | llama.cpp tensor names, views, split pairs, requantizing | `gguf/weights.rs`, `qwen_next.rs` |
| [8.6](#86-g1-ggufmodel) | `GgufModel`: open, describe, tokenizer, weights | `gguf/model.rs` |
| [8.7](#87-h1-the-hub-downloader) | redirects and the token, resume, hash, retries, the watchdog | `hub.rs` |
| [8.8](#88-what-is-different-from-java-and-why) | differences | |
| [8.9](#89-how-it-is-checked) | tests, oracles and how to regenerate the fixtures | `tests/` |
| [8.10](#810-not-done-and-uncertain) | what is left | |

---

## 8.1 In plain words

🧸 Reading a 4 GB checkpoint, quantizing it and finding the right bytes for "the query matrix of layer 7" takes minutes, so
jllm does it **once** and writes the result next to the model as a *cache*: one big file of ready-to-use blocks and a small
index that says where each tensor starts. After that, loading a model means mapping the file into memory; nothing is read or
converted. The index is written **last**, so a cache either is complete or has no index at all; a cache from an older version
of the program, or one made for another repository, is thrown away and made again, once.

A **GGUF** file is the other way to get a model: someone already quantized it, in llama.cpp's naming (`blk.7.attn_q.weight`
instead of `model.layers.7.self_attn.q_proj.weight`) and with its own metadata keys instead of a `config.json`. The GGUF loader
does two translations: the metadata into the config that a safetensors model of the same family would have had (so the same
family parser decides everything: defaults, validation, the one-line description), and the tensor names, **without copying**:
the engine's matrices are windows onto the mapped file.

The **Hub downloader** fetches the files of a repository from huggingface.co: first the small ones, then exactly the weight
files the index names. It can be interrupted at any point: the half-downloaded file keeps its bytes, and the next run asks the
server only for the rest. When a download is finished its SHA-256 must equal the one the Hub lists, and the secret access
token is only ever sent to the Hub itself, never to the download servers that the Hub redirects to.

## 8.2 M3: the quantized cache file

📐 Two files in the model directory, named by the quantization and, if the embedding / LM head is not Q8_0, by that:

```
jllm-q4_0.bin / .json          quant q4, head q8 (the default: no tag)
jllm-q8_0-h6k.bin / .json      quant q8, head q6k
jllm-q4_0.partial.json         exists only while a conversion runs (the resume sidecar)
```

The `.bin` is a series of blobs, each at a multiple of 16 KiB (`PAGE`, so Metal can wrap a blob without copying), each in
exactly the `QTensor` memory layout (blocks, then the f32 scales, then zero padding to the page). A float vector (a norm, a
bias) is an `F32` entry of one row, zero-padded to the page too. The `.json` is one line:

```
{"version":1,"layout":2,"quant":"Q4_0","model":"SynthModel dim=256 layers=1","head":"Q6_K",
 "repo":"org/tiny","revision":"main","sha":"0123...4567",
 "tensors":{"model.embed_tokens.weight":{"type":"Q6_K","rows":4,"cols":256,"offset":0,"size":16384},
            "model.layers.0.q.weight":{"type":"Q4_0","rows":4,"cols":64,"offset":16384,"size":16384}, ...}}
```

(a real fixture, `fixtures/model/cache/synthetic/complete`). `version` is the format of these two files, `layout` (2) what the
converter put into them (tensor names, which are fused or split), `model` the canonical description of the architecture, which
`ModelWeights::load` does **not** compare (it compares the identity and the shapes instead) but the resume does. `head` is absent
for Q8_0 so that the caches of the default head are the ones that existed before the key.

**Writing.** `Writer::open_or_resume(dir, quant, head, model, identity, planned_units)`; `put(name, &QTensor)` writes the
`QTensor`'s whole buffer, `put_floats(name, &[f32])` a padded vector; `commit_unit(id)` after each layer forces the data to disk and
atomically rewrites the sidecar (`.tmp` file, `sync_all`, `rename`); `finish()` syncs, writes the index the same atomic way and
removes the sidecar. A new writer first **deletes the index**, so a cache that is being rewritten is not "complete".

**Resuming.** After a crash the sidecar lists the finished units and their entries. `open_or_resume` trusts it only if all of this
holds, and otherwise says why on stderr and starts over: same file version and layout; same `quant`, `head`, `model` text; same
identity (repo and revision, and if both know a commit, the same commit; a cache of unknown commit does not contradict one that
records it); the units are a prefix of the plan; the entries are contiguous from byte 0 and well-formed; the `.bin` holds at least
that many bytes. A longer tail (the interrupted unit) is cut off. Dropping an unfinished writer keeps committed work and
removes an empty cache.

**Opening.** `QuantFile::open` parses the index and checks every entry against the file before mapping anything is trusted:

```
entry  rows 4, cols 64, Q4_0, offset 16384, size 16384
  non-negative fields?  offset % 16384 == 0?  size == page_aligned(blocks + scales) of 4x64 Q4_0 == 16384?  offset+size <= file size?
```

Any "no" is `CacheError::Stale(...)`; an unreadable or missing index is `CacheError::Other`. `QuantFile` implements
`TensorSource`: `tensor(name)` is `QTensor::view(type, rows, cols, mapping.slice(offset, size))` (no copy); `floats(name)` copies an
`F32` entry out.

## 8.3 M3: `ModelWeights` and `ShardProvider`

`ModelWeights::of(arch, quant, &dyn TensorSource, owner, bytes)` is the Java constructor: it loads the embedding, the LM head (the
embedding again when there is no `lm_head.weight`), one `LayerWeights` per layer *by what the layer spec asks* (`DecoderLayer`,
`MambaLayer`, `HybridLayer`, `Qwen3NextLayer` of 04) with the shape checks, the final norm, and the multi-token-prediction head if
the file has `model.layers.N.nextn.eh_proj`. Every mismatch is `InvalidArgument` with the text `... (stale cache)`.

`ModelWeights::load_with_head` is the cache loop. Worked example, a cache converted from another revision:

```
no jllm-q4_0.json  -> convert                                   (converted = true)
open: cache says org/tiny-llama@main, asked org/tiny-llama@v2  -> Stale("it was converted from org/tiny-llama@main, not ...@v2")
converted already?  -> error "the freshly converted cache ... does not match the config: ..."   (never a loop)
otherwise           -> "Reconverting jllm-q4_0.bin: ...", delete the files, convert, try once more
```

A stale index, a missing tensor, a shape that does not fit the config and an embedding of another format than the head are all
"stale" the first time and a real error the second. `ModelConverter` (package M4) is not ported, so the call goes through the
`Converter` trait; `NoConverter` is the default stand-in and fails with `unsupported: ... (ModelConverter, Fp8Quant, MlxQuant — WP M4)`.

`ShardProvider` is the trait the converter asks for shards (`ensure`, `release`, `commit_sha`); `check_name` is the guard for
names read from a downloaded `model.safetensors.index.json` (a plain `*.safetensors` name, no `/`, `\`, `..`, NUL), and `LocalShards`
the files-are-there provider.

## 8.4 G1: from GGUF metadata to an `Architecture`

`architecture::parse(&GgufFile)` reads `general.architecture` (24 families, `Family`), builds the Hugging Face config the file's
metadata describes (`config`, an insertion-ordered `IndexMap<String, Value>`), and hands it to `Architecture::parse`; a parser
error `x` becomes `unsupported GGUF model (<arch>): x`. A file of an architecture llama.cpp has but jllm cannot run (olmo2, falcon,
...) is refused with the reason in `unsupported_reason`.

Worked example, the metadata of `Qwen3-0.6B-Q8_0.gguf` and the config it becomes (compare `fixtures/model/gguf/Qwen3-0.6B-Q8_0.full.dump`):

```
qwen3.block_count 28   embedding_length 1024   attention.head_count 16   head_count_kv 8   key_length 128
qwen3.rope.freq_base 1000000.0   attention.layer_norm_rms_epsilon 9.999999974752427E-7   context_length 40960
qwen3.feed_forward_length 3072   token_embd.weight dims [1024, 151936]   (no output.weight)
   tokenizer.ggml.bos_token_id 151643   eos_token_id 151645
   =>  {"model_type":"qwen3","hidden_size":1024,"num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,
        "head_dim":128,"intermediate_size":3072,"vocab_size":151936,"rope_theta":1000000.0,"rms_norm_eps":9.999999974752427E-7,
        "max_position_embeddings":40960,"tie_word_embeddings":true,"bos_token_id":151643,"eos_token_id":[151645],"hidden_act":"silu","attention_bias":false}
```

(`vocab_size` is the **row count of `token_embd.weight`**, not a metadata key; `tie_word_embeddings` is "there is no `output.weight`".)

Three keys exist in no Hugging Face config; they say what llama.cpp's converter did to the weights (`crate::arch`):

| key | set for | meaning |
|---|---|---|
| `jllm_gguf_interleaved_rope` | `llama`, `mistral3`, Granite 4 with RoPE | the converter permuted the q / k rows to ggml's interleaved pairing (`2i`, `2i+1`); the rotary table pairs that way and the rows are **not** permuted back |
| `jllm_gguf_tiled_value_heads` | `qwen35`, `qwen35moe` | the Gated DeltaNet value heads were reordered to tiled; the kernels pick the key head `p % key_heads` |
| `jllm_gguf_grouped_ssm_norm` | Granite 4 with Mamba layers | llama.cpp normalizes the gated Mamba-2 output per group of `d_inner / n_groups` channels |

`families.rs` is the rest of `GgufFamilies`: Gemma 2/3/4 (layer pattern from `attention.sliding_window_pattern`, soft-caps, the
proportional RoPE fraction counted from the `1e30` tail of `rope_freqs.weight`), Phi-3 (LongRoPE from `rope_factors_long/short`),
Mamba, gpt-oss, Llama 4, Granite 4, Nemotron-H, Jamba (attention / expert layers recovered as period and offset) and DeepSeek-V2/V3
(MLA sizes, the router kind from the presence of `exp_probs_b.bias`). `rope_scaling` in `architecture.rs` handles `linear`, `yarn`
(with DeepSeek's `yarn_log_multiplier`), `rope_freqs.weight` as Llama 3.x (`matches_llama3` recomputes the table and compares with
tolerance `1e-4`) or else as a `longrope` table, and the Qwen-VL rotary sections.

## 8.5 G1: tensor names and what is read in place

`GgufWeights` implements `TensorSource` over a shared `GgufFile`. The canonical name goes through `resolve` (a table of 70 names)
to llama.cpp's:

```
model.layers.7.self_attn.q_proj.weight   ->  blk.7.attn_q.weight        (or rows [0, q_rows) of blk.7.attn_qkv.weight when fused)
model.layers.7.mlp.gate_up               ->  blk.7.ffn_gate.weight + blk.7.ffn_up.weight     (two tensors) or blk.7.ffn_up.weight (Phi-3: gate rows then up rows)
model.layers.7.mlp.experts.gate_up       ->  blk.7.ffn_gate_exps.weight + blk.7.ffn_up_exps.weight
model.layers.7.self_attn.kv_a_latent.weight -> rows [0, kv_lora) of blk.7.attn_kv_a_mqa.weight   (k_pe_proj: the last rope_dim rows)
model.embed_tokens.weight                ->  token_embd.weight           lm_head.weight -> output.weight     model.norm.weight -> output_norm.weight
```

What `tensor(name)` returns:

| the file's type | the engine gets |
|---|---|
| Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, MXFP4, F16, BF16 | `QTensor::mapped`: a slice of the mapping, no copy |
| the same types listed in `RequantizePolicy` (env `JLLM_GGUF_REQUANTIZE`; `for_backend(true)` lists Q5_1, Q3_K, F16, BF16) | Q8_0 made at load by `QTensor::quantize` from the dequantized rows |
| F32 | Q8_0 the same way |
| separate gate and up of a dense MLP (or MoE experts) | `QTensor::split(gate_view, up_view, interleave)`: two views, no copy; Q2_K / Q6_K are copied into one block |
| Qwen3-Next `attn_q` (query rows then output-gate rows per head) | gathered into `q_proj` and `q_gate` (a copy, page aligned) |
| `ssm_beta` + `ssm_alpha` / fused `ssm_ba` | one tiny Q8_0 matrix `[2 * value_heads, dim]` |

`floats(name)` is the norms, biases and the router: the elements of a float-typed tensor (the error for a quantized one names
the tensor). Two small facts worth knowing: a Mamba conv without a bias gives zeros, and gpt-oss's gate / up expert biases are
joined per expert (`[E][gate m | up m]`).

Worked example, `tiny-qwen3-q4_0.gguf`, layer 0 (hidden 128, dim 64): `gate_up` is a split tensor of `256` rows made of two
`Q4_0G` views of `128 x 64` (4,608 bytes each: 128 rows of two 18-byte blocks); `first().rows() == 128`, `interleave() == 0`; `summary()` says
`... MB of weights used in place, ... converted ... (requantized to Q8_0: 4 x F32, ...)` for the F32 norms.

## 8.6 G1: `GgufModel`

`GgufModel::open(path)` opens the file (and the other parts of a split model), resolves the architecture and keeps both. Then:
`architecture()`, `describe()` (`Qwen3 0.6B Instruct (qwen3, Q8_0, 639 MB)`), `tokenizer()` (= `jllm_tokenizer::gguf_tokenizer::from_gguf`;
`UnsupportedPreTokenizer` tells the caller to fetch the original model's `tokenizer.json`, `original_repo()` names it),
`chat_template_warning()` (the file's Jinja template lacks the family's marker, e.g. `<|im_start|>` for Qwen), `for_backend(cpu)`,
and `weights() -> ModelWeights`. The Java "transferred" flag is gone: the file is an `Arc` that the tensors share, so the mapping
lives exactly as long as something uses it.

## 8.7 H1: the Hub downloader

`HuggingFaceHub::{list_files, commit_sha, download, download_metadata, ensure, download_file, download_gguf}` and the pure helpers
(`is_metadata_file`, `weight_file_names`, `select_gguf`, `is_gguf_repo`, `local_gguf_names`, `matches_quant`).

**The token and the redirect.** `send` follows redirects by hand (ureq with `max_redirects(0)`, the 3xx response is returned). At
each hop the `Authorization: Bearer ...` header is added only if the hop's host is the endpoint's host *and* the scheme is https (or
the host is a loopback mirror):

```
GET http://hub/org/m/resolve/main/w.bin     Authorization: Bearer hf_...   ->  302 Location: http://cdn-host/blob?sig=1
GET http://cdn-host/blob?sig=1              (no Authorization)             ->  200 + body
```

**Resume.** The target `w.bin` is written as `w.bin.incomplete`. With `have` bytes on disk the hash is rebuilt from them, and the
request carries `Range: bytes=<have>-`. `206` appends; `200` (the server ignored the range) truncates and restarts the hash;
`416` with `have == size` means the file was already complete (with an unknown size the 416 alone is trusted); a partial file
longer than the file starts over. At the end the size must match, and when the Hub listed an LFS `sha256` it must match: on a
mismatch the partial file is deleted and the whole file is fetched once more, then it is an error. The final step is a rename.

**Retries.** Five attempts for listings and for transfers, waiting `n * 1 s` (or the server's `Retry-After`, at most 300 s). A 4xx
other than 429 is final. After an I/O failure the partial file is re-hashed and the next attempt resumes.

**Stall watchdog.** A thread reads the body into a channel; the downloading thread waits for each chunk at most `timeout`; no bytes
for that long is "no data received for N s", retried like any I/O failure. The request itself has `timeout_recv_response`; API calls
have a global timeout.

**Network setup.** The proxy is whatever `ALL_PROXY` / `HTTPS_PROXY` / `HTTP_PROXY` and `NO_PROXY` name (`ureq`'s
`Proxy::try_from_env`), except that loopback hosts are connected to directly. The trusted CA roots are the PEM bundle of
`SSL_CERT_FILE` (or `CURL_CA_BUNDLE`, `REQUESTS_CA_BUNDLE`), else the first system bundle found, else the Mozilla roots in `ureq`.
Behind this environment's TLS-intercepting proxy that is `/root/.ccr/ca-bundle.crt`, and the live test passes through it.

**What a listing gives.** `GET /api/models/<repo>/revision/<rev>?blobs=true`; for each sibling its name and size (the `lfs` entry's
size and `sha256` when it has one) and the top-level `sha`, which is the commit recorded in a cache's identity.

## 8.8 What is different from Java and why

* `StaleCacheException` is `CacheError::Stale`; `IllegalArgumentException` is `Error::InvalidArgument`, which is what makes
  `ModelWeights::load` able to tell "this cache does not fit" from "something is really wrong".
* `ModelWeights.close()` and the `Arena` / `AutoCloseable owner` are gone: tensors are `Arc`-backed `Bytes` that keep their mapping
  alive. `owner` is a `Box<dyn Any>` for what else must live as long (nothing needs it today).
* `ModelConverter` is a trait parameter (`Converter`) because M4 is a separate package.
* The Java statics (`GgmlCodec.requantize`, set from `-Djllm.gguf.requantize`) are a `RequantizePolicy` value that the `GgufModel`
  owns, read from the environment variable `JLLM_GGUF_REQUANTIZE` at `open`.
* `GgufWeights` counts what it converted behind a mutex because `TensorSource` methods take `&self`.
* The cache's `Json.write` is the port of 01 (compact, insertion order, Java's number formatting); that is what makes the files
  byte-identical.
* An invalid-UTF-8 index is a stale cache here (Java: a `MalformedInputException`, an `IOException`, propagates).
* The hub uses `ureq`, a reader thread for the stall watchdog and `fs4` for the free disk space (see 8.7). `Retry-After` in the form of
  an HTTP date is ignored in both.
* Java's `GgufModel.describe()` formats the size with `%.0f` (half up); `f0` does the same.

## 8.9 How it is checked

* **`tests/quant_cache.rs`** (11 tests) against caches written by Java 21 (`fixtures/model/cache/`, 596 KB): `synthetic/complete`
  (all four engine formats and an `F32` entry, Q6_K head, identity with a commit) is rewritten by the Rust `Writer` from the same
  deterministic rows (`seeded`) and the **`.bin` and `.json` are byte-identical**; `synthetic/partial` is that conversion killed
  (`Runtime.halt`) in its third unit: the Rust writer resumes it, cuts the tail and finishes with the identical files; a resume
  for another commit starts over. `llama-q4` is a cache `ModelConverter` wrote from a tiny random Llama (`make-tiny-model.py
  llama --vocab 128`, q4, head q8, identity `org/tiny-llama@main`): `ModelWeights::load` opens it **with `NoConverter`** (nothing
  is converted), and every entry copied through the Rust `Writer` gives identical bytes and the same `model` string as
  `arch.to_string()`. The load loop: a missing cache is converted once, seven kinds of stale cache (layout, broken index, repo,
  revision, local files versus repo, missing tensor, head type) are reconverted exactly once, a converter that writes a bad cache
  or a config the cache does not fit end in "the freshly converted cache ... does not match" (never a loop).
  Unit tests in `quant_file.rs` (11) cover every `Stale` message, resume refusals, `Drop` cleanup and the writer order.
* **`tests/gguf_golden.rs`**: 47 GGUF files, each compared line by line with a Java dump (8,847 lines): `family`, the mapped config
  as compact JSON (key order, types and number formats), the description, the `Architecture` dump of `tests/common` (without the
  cos / sin rows, which 04 checks), and for every canonical name the file has, `tensor` (format, shape, split, byte size, hash of the
  first and last 4 KiB) and `floats` (length, hash, or the error text). Files: the 9 tiny Qwen3 GGUFs of `fixtures/golden/tiny` (f32,
  f16, bf16, q4_0, q4_1, q5_0, q5_1, q8_0, tied), the 4 real Qwen3-0.6B files (Q8_0, Q4_0, Q4_K_M, Q6_K; skipped when absent from
  `fixtures/cache/models`), 31 tiny models of every family `HfToGguf` writes the way llama.cpp's converter does (Q8_0:
  llama, llama-bias, mistral3, fused qkv, qwen2, llama3rope, mistral, qwen3moe, gemma2/3/3mm, phi3 x3, glm, glm4, mamba x2, deepseek v2 x3
  and v3 x2 (one with fused gate-up experts), gpt-oss, gpt-oss-mxfp4, llama4 x2, granite4, nemotron-h, jamba) and the Gated DeltaNet
  hybrids (qwen3next-moe, qwen35, qwen35-moe, from the `GgufQwenNextTest` writer). 10 of the GGUF inputs (4.7 MB) are committed in
  `fixtures/golden/gguf-families/`; the others are in the git-ignored `fixtures/cache/gguf-families/` (a case whose file is absent is
  skipped with a message). The dumps (1.2 MB) are `fixtures/model/gguf/*.full.dump`.
* **`tests/gguf_model.rs`** (11 tests): the parts of `GgufModelTest`, `GgufFamiliesCheck` and `GgufArchSmoke` that need no backend:
  every family file opens and its `ModelWeights` loads with all shape checks; the metadata mapping with synthetic GGUFs (Llama 3.1's
  `rope_freqs.weight` recognised, another table becomes `longrope` and divides the frequencies, linear and yarn scaling, Mistral by
  name, sliding window, partial rotary, vocab from the embedding rows) and every rejection with its message (unknown scaling type,
  per-layer head counts, missing keys, olmo2, nemotron MoE, irregular Jamba layers, Granite without shared expert, missing layer tensors);
  the requantize policy on the tiny f16 / bf16 files; the dense split pair; tied and untied heads; `original_repo` and
  `chat_template_warning`; the tokenizer from a GGUF; the four real Qwen3 files (28 layers, dim 1024, vocab 151936, tied, the
  tokenizer round trip).
* **`tests/hub_server.rs`** (21 tests + 1 ignored) against a `std::net` server: listing (sizes, oid, commit, cache, `Authorization`
  to a loopback mirror), listing errors, 5xx / 429 retried and a final status, 404 not retried; downloads verified and atomic, resume
  with the exact `Range: bytes=123456-`, a server that ignores `Range`, a too-long partial file, 416 as complete (with and without a
  size) and 416 on a partial file of the wrong size, SHA-256 mismatch (second pass, then the error, nothing left on disk), size
  mismatch, a dropped connection that resumes, the watchdog (`no data received for 300 ms`, partial bytes kept, 5 attempts); the
  **redirect to another host without `Authorization`** (also for the resumed request), relative redirect keeping the token, redirect
  limits; `download` takes exactly the indexed shards (not `consolidated.safetensors`), reports a missing shard, the free-disk refusal;
  `download_gguf` takes the selected file and its parts only. The ignored one downloads `config.json` of `Qwen/Qwen3-0.6B` and
  asks for the commit, through the proxy: `cargo test -p jllm-model --test hub_server -- --ignored` (passes here, 1 s).
  `hub.rs` unit tests (12) port `GgufHubTest` (selection by label and file, split models, `isGgufRepo`) and test the URL, encoding,
  token and CA-bundle helpers.

Counts: `cargo test -p jllm-model`: 44 unit tests (11 `quant_file`, 2 `shard_provider`, 12 `hub`, 1 `gguf::model`, 18 of 04), the
integration tests of 04 (7 + 1 + 1 + 5 + 12 + 4) and **11 `quant_cache`, 1 `gguf_golden`, 11 `gguf_model`, 21 `hub_server`** (+1
ignored). Clippy clean (`--all-targets`).

**Regenerating the fixtures** (the Java harnesses are not in the repo: compile copies against `src/main/java` with Java 21,
`--enable-preview --release 21 --add-modules jdk.incubator.vector`):

```
caches:   scripts/make-tiny-model.py DIR llama --vocab 128; ModelConverter.convert(DIR, arch, Q4_0, Q8_0, ShardProvider.local(DIR), "org/tiny-llama@main")
          synthetic: QuantFile.Writer.openOrResume(..., Q4_0, Q6_K, "SynthModel dim=256 layers=1", Identity.parse("org/tiny@main", sha), units)
GGUFs:    scripts/make-tiny-model.py DIR <family> --vocab 272 ...; HfToGguf.convert(DIR, out, Options(Q8_0, ...))   (list: GgufFamiliesCheck.MODELS)
          hybrids: the tiny / write methods of GgufQwenNextTest
dumps:    a harness in package org.robomiri.jllm.gguf calling GgufArchitecture.parse, Dump.dump (by reflection) and GgufWeights.has/tensor/floats
```

## 8.10 Not done and uncertain

* **`ModelConverter`, `Fp8Quant`, `MlxQuant` (M4)**: `ModelWeights::load` of a model with no cache fails with `unsupported ... WP M4`; the
  `Converter` trait is the seam.
* `gguf-llamacpp-check.sh` and the llama.cpp logit comparisons of `GgufFamiliesCheck` need llama.cpp (none here); the safetensors-versus-GGUF
  logit comparisons (`GgufVsSafetensors`) need the CPU backend (C6) and the converter. What is checked instead is the *mapping*
  (config, names, shapes, bytes) against Java.
* `Settings` validation of `model.gguf-file` / `model.gguf-quant` (the last part of `GgufHubTest`) belongs to the typed settings of the CLI.
* `ModelLoader` (L1), which wires the hub, the cache and the GGUF together and owns the low-disk `ShardProvider`, is another package.
* `RealWeightsCheck` (real Hugging Face checkpoints, 411 lines) was not run: no checkpoint is cached here; the real-file check is the Qwen3-0.6B
  GGUFs.
* The watchdog leaves the reader thread blocked on a read that never returns until the connection ends (8.7).
* `describe()`'s `%.0f` is HALF_UP of a `double`; a size that is exactly `x.5 MB` after floating-point error could round differently.
* f32 metadata widened to f64 prints as Java prints a `Float`'s `doubleValue` (`9.999999747378752E-6`), which is what the config text
  carries and what the golden test compares; a file that stores a key as f64 would print shorter in both languages alike.
