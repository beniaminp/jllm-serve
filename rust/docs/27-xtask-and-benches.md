# 27. xtask and the benchmark / study programs

Work package **R1** of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages): the test tools and the
benchmark / study programs that used to be Java classes under `src/test/java/org/robomiri/jllm/`, now runnable
without a JVM. The four tools the shell checks need first (`GgufGreedy`, `GgufTokenize`, `GgufTinyWrite`,
`HfToGguf`) are `xtask` subcommands; the rest are `xtask` commands or examples of the crate that owns the code they
measure. Arguments, printed report formats and exit codes follow the Java classes.

| Package | Java classes | Rust |
|---|---|---|
| tools | `GgufTokenize`, `GgufTinyWrite`, `GgufWriter`, `GgufGreedy`, `HfToGguf`, `ChatRender`, `GgufTokenizerLlamaCpp`, `GgufFamiliesCheck`, `RealWeightsCheck`, `ArchRefCheck`, `ToolCallCheck` | `xtask/src/{gguf_tokenize,gguf_tiny_write,gguf_writer,gguf_greedy,hf_to_gguf,chat_render,gguf_tokenizer_llama_cpp,gguf_families_check,real_weights_check,arch_ref_check,tool_call_check}.rs`, `xtask/src/tok_corpus.rs` |
| engine studies | `ConstraintBench`, `SpecAgentBench`, `PriorityBench`, `TierStudy`, `TierDiskStudy`, `PagedKvBench` | `crates/jllm-engine/examples/{constraint_bench,spec_agent_bench,priority_bench,tier_study,tier_disk_study,paged_kv_bench}.rs` |
| CPU studies | `KvStudy`, `GgufProfile` | `crates/jllm-cpu/examples/{kv_study,gguf_profile}.rs` |
| media studies | `AudioBench`, `DiffusionBench`, `DiffusionCompare`, `VideoBench`, `VideoCompare`, `WanBench`, `VisionDump` | `crates/jllm-media/examples/{audio_bench,diffusion_bench,diffusion_compare,video_bench,video_compare,wan_bench,vision_dump}.rs` |

Build any example with `cargo build --release -p <crate> --example <name>`; run an `xtask` command with
`cargo run --release -p xtask -- <command> [args]`. The existing `fetch-models` and `golden` commands still start
their scripts unchanged.

## 27.1 In plain words

🧸 These are the rulers and the comparison sheets of the port. They are not used by a person chatting with the model.
They generate tiny fake checkpoints and GGUF files, ask two tokenizers or two engines the same question, print one line
per case, and exit non-zero when an answer differs. Keeping their command lines and printed columns the same means the
shell checks in `scripts/` and the recorded reports can be compared one to one. Where a program needs a model backend
that is another work package (Metal, the paged CPU backend, MoE/MLA, diffusion, Whisper on Metal), the command still
parses its arguments and stops at a clear `Unsupported(... WP <id>)` line instead of writing invented numbers.

## 27.2 The `xtask` tools

### 27.2.1 `gguf-tokenize` — ids in llama.cpp's format

```text
cargo run -p xtask -- gguf-tokenize model.gguf prompt1.txt prompt2.txt ...
```

Reads only the metadata of the GGUF (no weights) with `GgufFile::open`, builds the tokenizer through
`GgufModel::tokenizer` (the port of `GgufTokenizer.from_gguf`), and prints one line per file in Java
`Arrays.toString(int[])` form, which is also `llama-tokenize --ids --no-bos`'s format:

```text
$ cargo run -q -p xtask -- gguf-tokenize tiny.gguf prompt.txt
[151644, 872, 198, 3838, 374, 151645]
```

A missing file or an unbuildable tokenizer is an error on stderr and exit code 1, as the Java exception was.

### 27.2.2 `gguf-tiny-write` — the tiny Qwen3-Next / Qwen3.5 GGUFs

```text
cargo run -p xtask -- gguf-tiny-write qwen35|qwen3next out.gguf [q8|f32|deq [ba]] \
    [layers=N] [interval=N] [template=FILE] [focus] [allmoe] [zero=NAME,...]
```

This is `GgufTinyWrite` over the writer half of `GgufQwenNextTest`:

* `qwen35` (optional `moe` suffix via the name), `qwen3next` pick the architecture. `qwen35` without `moe` adds the
  extra MTP block and `nextn_predict_layers=1`, exactly as Java does.
* the third argument chooses the tensor type: `q8` (default) writes quantizable matrices as Q8_0 blocks; `f32` writes
  all as F32; `deq` first quantizes to Q8_0, then writes F32 tensors holding the dequantized Q8_0 values, so that a
  loader that requantizes them to Q8_0 gets the same blocks. `ba` also quantizes `ssm_beta`/`ssm_alpha`/`ssm_ba`.
* options: `layers=N`, `interval=N`, `focus` (scales four output rows ×6), `allmoe`, `zero=SUBSTR,...` (zeroes the
  matching tensors), `template=FILE` (stores the Jinja template in `tokenizer.chat_template`).
* a 96-token vocabulary is always written (`withVocab = true`) so llama.cpp can load the file.
* the size is determined by the fixed shapes (dim 128, 4 heads / 2 KV, head dim 64, concatenated GDN widths 2k/v).
  For `deq` the temporary `.tmp` file is removed before printing `wrote out.gguf`.

The tensor conversion is the port of `GgufQwenNextTest.convert`: `in_proj_qkvz` is flattened to `[q | k | v]` and
`z`, `A_log` becomes `-exp(A_log)`, zero-centred norms have `+1` folded in, experts are stacked, and for Qwen3.5 the
value heads are reordered from grouped to tiled (rows of v/z/b/a, the conv's v channels, `A`, `dt_bias` and the
**columns** of `out_proj`). The random Gaussian weights use Java's `java.util.Random` LCG and Box-Muller instead of
Java 17+'s ziggurat generator, so files are valid and deterministic but not byte-identical to Java's random draws.

Worked invocation (the same first step as `scripts/qwen35-llamacpp-check.sh`):

```text
$ cargo run --release -p xtask -- gguf-tiny-write qwen35 /tmp/q35.gguf deq ba
wrote /tmp/q35.gguf
$ cargo run --release -p xtask -- gguf-greedy /tmp/q35.gguf cpu -n 4 --kv f16 ids:1,2,3
arch: Qwen3NextForCausalLM ...
loaded in 0.0s
Unsupported: GgufGreedy needs Qwen3NextCpuBackend (the Qwen3-Next / Qwen3.5 CPU backend) — WP C7
```

### 27.2.3 `hf-to-gguf` — Hugging Face checkpoint to llama.cpp GGUF

```text
cargo run -p xtask -- hf-to-gguf <hf-dir> <out.gguf> f32|q8_0|deq-q8_0 \
    [--legacy-mla] [--fuse-qkv] [--fuse-gate-up-exps]
```

Port of `HfToGguf.java` (a reimplementation of llama.cpp's `convert_hf_to_gguf.py`, tag b11669, for the families
jllm runs). It reads `config.json` and all `*.safetensors` shards (sorted by name), merges `text_config` over the top
level, and dispatches on `architectures[0]`: `LlamaForCausalLM` / `MistralForCausalLM`, `Qwen2`, `Qwen3`,
`Qwen3Moe`, `Gemma2`, `Gemma3` (with or without the multimodal wrapper), `Phi3`, `Glm`, `Glm4`, `Mamba`,
`DeepseekV2/V3`, `GptOss`, `Llama4`, `GraniteMoeHybrid`, `NemotronH`, `Jamba`.

The rules match the Java converter:

* metadata keys (`{arch}.block_count`, `embedding_length`, `feed_forward_length`, attention head counts, RMS
  epsilon, rope base and scaling, expert counts, etc.) and `general.file_type = 1`;
* tensor names: HF names to llama.cpp names (`token_embd`, `output`, `output_norm`, `blk.N.attn_q` ...), with the
  q/k head permutation for Llama (and Granite/Nemotron attention), `+1` folded into Gemma norms, Gemma-3's language
  model prefix stripped, and Qwen3.5's `nextn` block kept only in the reader's metadata path;
* DeepSeek's `kv_b_proj` split into `attn_k_b` / `attn_v_b` unless `--legacy-mla`, fused experts when
  `--fuse-gate-up-exps`, fused q/k/v when `--fuse-qkv`;
* gpt-oss MXFP4 tensors get their 16 nibbles repacked into llama.cpp's 32-value block with the E8M0 scale byte;
* the output type: `f32` leaves everything float; `q8_0` quantizes matrices whose row length is a multiple of 32
  with a per-row 32-value block (`d = f16(amax / 127)`, `q = round_ties_away(x / d)`), F16 for rows that are not
  multiples of 32; `deq-q8_0` writes F32 values equal to what `q8_0` would dequantize to;
* a synthetic byte-level BPE vocabulary of the model's vocabulary size (256 byte symbols, 15 merges, config special
  tokens, `<|sep|>`, `<|usep|>`) and `add_bos_token`/`add_eos_token` follow the Java writer.
* prints `<out> : <architecture>` (`args[1] + ": " + arch`); usage on fewer than three arguments is exit code 2.

Worked invocation on a tiny Llama checkpoint:

```text
$ python3 scripts/make-tiny-model.py /tmp/tiny-llama llama
$ cargo run --release -p xtask -- hf-to-gguf /tmp/tiny-llama /tmp/llama-f32.gguf f32
/tmp/llama-f32.gguf: llama
```

The generated GGUF loads in `GgufModel` and `gguf-families-check` compares its logits against the Q8_0 safetensors
weights (`max relative logit diff 2.16e-7` for that tiny Llama in this tree).

### 27.2.4 `gguf-greedy` — greedy decoding from Qwen3-Next / Qwen3.5 weights

```text
cargo run -p xtask -- gguf-greedy model.gguf cpu|metal [-n 32] [--ctx 512] [--batch 512] \
    [--kv f16|f32] [--mtp] [--int8] MODE:prompt.txt ...
```

The argument parser and the first steps of `GgufGreedy` are ported: `MODE` is `ids` (comma separated ids after the
colon), `raw` (tokenize a file), `chat` / `think` (render a user message with the model's template). It opens the
GGUF, prints `no tokenizer: <reason>` when the tiny test vocabulary is not byte-level, prints `arch: ...` and
`loaded in %.1fs`, then asks for the backend:

* `cpu` needs `Qwen3NextCpuBackend` — **WP C7** (not in this tree). It returns
  `Unsupported: GgufGreedy needs Qwen3NextCpuBackend ... — WP C7` and exit code 1.
* `metal` needs `Qwen3NextMetalBackend` — **WP X4/X3**, returned the same way.

The full Java report per prompt (`prefill N tokens ...`, `top-5`, `decode ...`, `greedy ids: [...]`, `text: ...`,
optional `mtp: a of d guesses ...`) is specified by `GgufGreedy.java` and waits on those backends; the command line
and the pre-backend lines are already compatible with `scripts/qwen35-llamacpp-check.sh`.

### 27.2.5 `gguf-tokenizer-llama-cpp` (alias `gguf-tokenizer-check`)

```text
cargo run -p xtask -- gguf-tokenizer-llama-cpp gen DIR
cargo run -p xtask -- gguf-tokenizer-llama-cpp check [--dir DIR] [--randoms N] [--only TEXT] \
    [--gguf FILE ...] [--groups true|false] [--paragraphs DIR] [--show N] \
    [--sweep STEP] [--sweep-from N] [--sweep-to N]
cargo run -p xtask -- gguf-tokenizer-llama-cpp record FILE.gz
cargo run -p xtask -- gguf-tokenizer-llama-cpp verify FILE.gz
cargo run -p xtask -- gguf-tokenizer-llama-cpp stress DIR
```

Port of `GgufTokenizerLlamaCpp.java`. `writeAll` writes one vocabulary-only GGUF per `tokenizer.ggml.pre` value and
the absent key (byte-level BPE with a merge for every byte pair, plus the four SentencePiece kinds: Llama-2-like,
ties, Gemma with `add_space_prefix=false`, Phi-3-like). The corpus is the 191 hand-written strings (the same constants
as Java, copied into `tok_corpus.rs`), random strings over Unicode alphabets, and a code-point sweep in four contexts
(`aX`, ` Xb`, `X1`, `XX `) over `sweep-from..sweep-to`, leaving out code points that llama.cpp marks undefined
(`fixtures/tokenizer/llama-cpp-undefined.txt` is a copy of the Java resource) and unassigned code points newer than
the tables.

`check` joins the strings with `SEP = "<|sep|>"`, calls `llama-tokenize --ids --no-escape --log-disable --no-bos`
with `-f` and compares the split id lists, and also checks `--no-parse-special`. It then runs the BOS table (13
vocabularies with the key absent/false/true) and prints `PASS`/`FAIL` per vocabulary or `skipped` when
`llama-tokenize` is missing. Arguments and labels follow the Java class; `--groups true` collapses vocabularies with
identical (regexes, flags) to one.

`record` stores llama.cpp's ids for the fixed corpus as gzip, one `@label` line followed by one space-separated id
line per string. `verify` replays the stored labels against the Rust tokenizer and prints
`<pass> of <n> strings give the stored llama.cpp ids (<v> vocabularies)`; it needs no llama.cpp binary.
`stress` runs long single-character runs (100k characters each) through every pre-tokenizer and prints the slowest
input per vocabulary.

Worked invocation:

```text
$ cargo run --release -p xtask -- gguf-tokenizer-llama-cpp verify fixtures/tokenizer/synthetic-llama-cpp.txt.gz
19691 of 19691 strings give the stored llama.cpp ids (29 vocabularies)
```

### 27.2.6 `gguf-families-check`

```text
cargo run -p xtask -- gguf-families-check [--llama-cpp] [--keep DIR] [--hf DIR...] [name...]
```

Port of `GgufFamiliesCheck.java`: for each of the 31 tiny models in `GgufFamiliesCheck.MODELS` it runs
`scripts/make-tiny-model.py`, converts it to `f32`, `f32split` (DeepSeek), `q8_0`, `deq-q8_0` (and `deqf32` for
gpt-oss) with the Rust `HfToGguf`, loads both sides on the CPU backend and checks:

1. GGUF F32 vs the Q8_0 safetensors checkpoint, relative max logit difference < `tol = 2e-5`;
2. Q8_0 GGUF read in place vs the F32 file of the same dequantized values, < `2e-4`;
3. Q8_0 GGUF vs safetensors within quantization noise (< `0.05`, or `0.5` for >20 layers);
4. with `--llama-cpp` and a `llama-debug` on `PATH`/`LLAMA_DEBUG`, the same prompt ids against its saved logits.

Dense families supported by `CpuModel` (WP C6a) pass; Mamba, hybrids, MoE, MLA and gpt-oss/Llama 4 report the
`CpuModel` `Unsupported ... — WP C6b` boundary and count as failed checks, as the Java check would fail if the backend
were absent. A summary `gguf families: P checks passed, F failed` is printed and exit code is 1 when `F > 0`.

### 27.2.7 `chat-render`

```text
cargo run -p xtask -- chat-render model_type cases.json
```

Port of `ChatRender.java`: `cases.json` is an array of `{"messages": [{"role", "content", "reasoning_content"?}],
"think": true}`. An assistant message's `reasoning_content` is written as ` thinking...</think>` before the content,
the template is rendered with `add_generation_prompt=true`, and the resulting strings are printed as one compact JSON
array with `jllm_base::json::write`. Used by `scripts/qwen35-llamacpp-check.sh` to diff against llama.cpp's
`/apply-template`.

### 27.2.8 `real-weights-check`

```text
cargo run -p xtask -- real-weights-check <model-dir> <ref-dir> [quant]
```

Port of `RealWeightsCheck.java` (q8 by default). It loads the reference `ref.json` made by `scripts/real_ref.py`,
checks the tokenizer probes and the template ids, converts / loads the checkpoint with `ModelWeights::load` and the
converter (M4), and runs the CPU backend (`ctx=1024`, `batch=64`, `KvDtype::F32`, threads = all processors). For each
prompt it computes:

* free-running greedy: `mine[s] = argmax(logits)` (first `min(vocab, refVocab)` entries), feeding `mine[s]` back for
  the next step; `first_divergence` is the first `s` with `mine[s] != ref[s]`;
* `ref_margin = ref_logits[div][gen[div]] - ref_logits[div][mine[div]]`;
* teacher-forced logits for the reference ids via `forward_all`, `forced_match` = argmax equals the reference token,
  `top20_overlap` = mean intersection of the top-20 sets / 20, `pearson` over the vocabulary, and, when a `.q8.f32`
  file exists and quant is Q8_0, Pearson / max relative error / argmax agreement against it;
* the same table as Java (`prompt`, `ids`, `tmpl`, `greedy`, `1st-div`, `ref-margin`, `forced`, `top20`, `pearson`,
  `q8-pearson`, `q8-err`, `time`) and `result-<quant>[-prompt,...].json` with the exact keys;
* `JLLM_REAL_PROMPTS` selects a comma-separated subset (`-Dreal.prompts` in Java); `JLLM_REAL_LOW_DISK=true` deletes
  each shard after conversion (`-Dreal.lowDisk`).

`MambaArch` needs the Mamba CPU backend (`MambaCpuBackend`, not in C6a); `CpuModel::new` then returns the
`Unsupported ... WP C6b` boundary.

### 27.2.9 `arch-ref-check`

```text
cargo run -p xtask -- arch-ref-check <model-dir> <metal-lib | -> [quant]
```

Port of `ArchRefCheck.java`. Reads `<dir>/ref/ref.json` and `logits.f32`, builds `CpuModel` (`ctx=64`, `batch=16`,
4 threads, F32 KV) and compares at every position:

* max `|logit - reference|`, relative to max `|reference|`, must be `<= tol = 5e-5` and every argmax must agree;
* 12 free-running greedy ids from the prompt must equal the reference ids;
* chunking invariance: the prompt cut in chunks of 7 and 1 gives last-token logits within `tol` / `2·tol` of one pass.

`JLLM_ARCHREF_VERBOSE=true` prints per-position error. The Metal checks (F32 and F16 cache) and `HybridCpuBackend`
families stop at `Unsupported ... WP X3 / WP C6b`; the CPU path is the Java `CpuBackend` one.

### 27.2.10 `tool-call-check`

```text
cargo run -p xtask -- tool-call-check --backend cpu|metal --model Qwen/Qwen3-0.6B \
    [--check-draft A,B] [--check-max 64] [--check-rounds 1] [--check-table] [settings...]
```

Port of `ToolCallCheck.java` (the Java `ToolCallTest.TOOLS` schemas and the two scenarios `weather` / `read_file`
are copied verbatim). Modes run in order: `warm-up`, `off`, `ngram`, then one `draft <repo>` per `--check-draft`
item. For each scenario, `required ∈ {false, true}` and `jump ∈ {false, true}` it renders the conversation with
`Engine::render_chat`, builds a `Decoding` with a `ConstraintFactory` that creates a fresh `ToolCallConstraint` per
sequence (the token table is `TokenTable::for_tokenizer`), generates greedily with `SamplingParams(0, 0, 1, 0, 1,
0, 0, seed=1, max, [])` and records either the table row
`| mode | scenario/required=.../jump=... | N (F forced) | accepted/drafted | ms | verdict |` or the Java text row.
`off` is the reference; another mode's verdict is `identical` or `DIFFERENT`; any difference prints
`<bad> constrained greedy outputs differ with speculation on` and exits 1.

In this tree the `off` and warm-up modes run on the CPU engine; `ngram` and `draft` require WP E5 (`Speculator` /
`NgramIndex` / `DraftModel`) and return `Unsupported ... WP E5` when `ModelLoader::load` builds the engine.

## 27.3 Engine examples

### 27.3.1 `constraint_bench`

```text
cargo run --release -p jllm-engine --example constraint_bench -- [--quick] [model-dir] [rounds]
```

Port of `ConstraintBench.java`. Loads `tokenizer.json` (default `models/Qwen_Qwen3-0.6B`), compiles the Java
`JSON_SCHEMA` (a tool-call argument object with `path`, `content`, `line`, `overwrite`, `mode`), builds the token
table once and runs a teacher-forced loop along the reference `TEXT` (the exact string in Java). At each of the
`TEXT` tokens the logits are synthetic: Gaussian noise ×2, then one of four shapes:

* `unconstrained`: argmax token gets logit 20, sampled by plain `Sampler::sample`;
* `agree`: the reference token gets `+3`, so it is normally the argmax and no JSON trie mask is needed;
* `distracted`: 40 random tokens get `15..19`, the reference gets 14 (forces the mask);
* `disagree`: the reference gets logit 20 while the constraint may disallow it.

For temperatures `greedy (0)` and `T=0.7`, the best of `rounds` runs is printed as microseconds per token
(`time_ns / reference_len / 1000`), plus `mask_stats()` (trie masks and nodes visited). `--quick` reduces rounds to
2 and asserts: sampled tokens are allowed, greedy steps pick the highest-logit allowed token, the disagreeing case
needs at least one trie mask, and a mask visits at most 5000 nodes on average. `JLLM_CONSTRAINT_WARM=true`
(`-Dwarm=true`) shares one `MaskCache` across rounds.

### 27.3.2 `spec_agent_bench`

```text
cargo run --release -p jllm-engine --example spec_agent_bench -- \
    [--rounds 3] [--max-tokens 192] [--file src/.../Foo.java] [settings...]
```

Port of `SpecAgentBench.java`. Builds the three agent conversations (a source file to rewrite, the exact `TOOLS`
prompt with `read_file`/`search_code`/`run_tests` JSON schemas, and a prose question), renders them with
`Engine::render_chat(..., false)`, warms up once, then generates `rounds` times greedily with
`SamplingParams = st.sampling().with_max_tokens(max_tokens)`. Prints one line per scenario:

```text
SPEC scenario=edit prompt=1234 generated=192 decode_tok_s=42.1 (min 39.8 max 44.0) drafted=0 accepted=0 md5=7d1e2a4c
```

`md5` is the first four bytes of MD5 over the UTF-8 output text (`MessageDigest("MD5")` in Java). Defaults add `--ctx
6144` and `--temp 0` unless the settings already set them.

### 27.3.3 `priority_bench`

```text
cargo run --release -p jllm-engine --example priority_bench -- [--rounds 5] [--long-tokens 1500] [settings...]
```

Port of `PriorityBench.java`. Loads a two-slot model (`--ctx 4096`, `--temp 0`, speculation off), creates a second
engine with `ModelLoader::extra_engine`, warms both, then for `job ∈ {background, interactive}` runs `rounds`
rounds: slot A generates a long filler prompt plus "Summarize..." with max-tokens 96 under `Priority::Background` /
`Priority::Interactive` (both via `Decoding::priority` and `priority::enter`), slot B starts 150 ms later with a
short interactive prompt (max-tokens 24) and records the time to the first streamed text piece and the whole request.
Output (`PRIO`) prints median, min, max of first-token and total latency and the median job time.

### 27.3.4 `tier_study`

```text
cargo run --release -p jllm-engine --example tier_study -- <model-dir> 2048,8192,16384 [settings...]
```

Port of `TierStudy.java`. Adds `--model.dir <parent>` and `--engine.speculative off` to the settings, loads one
engine, builds a filler sentence until it has at least `max(lengths)*9` bytes, tokenizes it, and for each target
length runs a greedy 32-token request. Per row it prints the context length, new-token prefill rate
`fresh / (prefill_ms/1000)` where `fresh = prompt_tokens - cached_tokens`, decode rate
`generated / (decode_ms/1000)`, the backend's `experts.onCpuBytes / 1e9`, `kv.hot.capBlocks / committedBlocks`,
and `kv.mode`. At the end, if `memoryReport().plan` is an object it prints `plan: {k=v, ...}` in Java `Map.toString`
order.

### 27.3.5 `tier_disk_study`

```text
cargo run --release -p jllm-engine --example tier_disk_study -- <model-dir> [f16|f32]
```

Port of `TierDiskStudy.java`. The flat engine computes a 700-token conversation (64-token chunks) and 48 greedy
continuation tokens as the reference. For each disk format `native`, `q8`, `q4` it loads a second engine with the
tier enabled in a temp directory (`--backend.kv-tier true`, `--backend.kv-host-mb 0`, `--backend.kv-disk-format fmt`,
`--backend.kv-tier-dir tmp`, `--backend.kv-stream off`), computes the same prompt, publishes the tokens, clears the
sequence (blocks become cached) and calls `pool.evict_all_cached()` so every block spills to disk. It then measures:

* `bytes per block = spill_bytes / spill_files`, and `vs native = per_block / native_per_block`;
* `max |dlogit|` between the re-adopted logits and the flat reference;
* `KL(flat || tier) = Σ p_i ln(p_i / q_i)` over tokens with `p_i > 1e-12`, with both distributions softmaxed (`q_i`
  clamped at `1e-300`);
* greedy tokens equal out of 48 and the first index that differs;
* `(adopted G tokens)` from `match_prefix(ids, n-1)` and `adopt`.

The table header is the Java one. Needs the paged CPU backend (`CpuModel` currently has a flat cache only, WP C6b),
so the tier load returns that `Unsupported` boundary.

### 27.3.6 `paged_kv_bench`

```text
cargo run --release -p jllm-engine --example paged_kv_bench -- <model-dir> [settings...]
```

Port of `PagedKvBench.java` (`JLLM_BENCH_ONLY=memory,ttft,speed` selects sections; `-Dbench.only` in Java):

1. **memory**: for N = 1, 2, 4, 8 slots, N conversations share a 4096-token system prompt and 64 own tokens each;
   prints allocated flat bytes `N * KvCache::bytes(dt, layers, &shape, 8192) / 1e6`, positions in use
   `used * KvCache::bytes(dt, layers, &shape, 1) / 1e6`, `pool.stats().resident_bytes / 1e6`, the ratio and the last
   prefill time. `HeadShape` comes from the decoder's GQA attention (`heads`, `kv_heads`, `head_dim`).
2. **TTFT**: a conversation, its next turn in the same slot, then another conversation takes the slot and the first
   one is resent to slot 1; compares prefill milliseconds and reused tokens for flat and paged.
3. **speed**: flat and paged engines warmed up, then 5 rounds of a 2000-token prompt and 64 generated tokens each;
   prints medians of prefill and decode tokens/s.

The loader and pool must support the paged CPU cache (WP C6b); otherwise the load reports that boundary.

## 27.4 CPU examples

### 27.4.1 `kv_study`

```text
cargo run --release -p jllm-cpu --example kv_study -- accuracy|needle|decodeppl|decodespeed|sparsecheck \
    model=<dir> backend=cpu|metal variants=f32,f16,q8,q4:0,q4:128 [steps=300] [ctx=8192] [batch=64] \
    [text=<file>] [ppl=2048] [doc=<file>] [doctokens=3000] [lens=4096,8192] [trials=3] [depths=3] \
    [tail=N] [q4:R] [share=true] [check=true] [rounds=3] [warm=8] [int8=false] [only=0,1]
```

Port of `KvStudy.java`. Loads the tokenizer/chat template through `ModelLoader` (`--backend.ctx 256`, f16, speculation
off, batch decode off) and builds the study backends directly with `CpuModel::new(weights, CpuOptions { ctx, max_batch:
batch, threads, kv_dtype, int8: false })`. A variant is `f32`, `f16`, `q8`, `q8r` (`set_q8_rotate(true)`), `q4:R`
(`set_q4_recent(R)`) or a paged/sparse variant with `+` (unsupported here, see below).

* `accuracy`: for each prompt (code, prose, and the long document if `doc` is given; `only` filters numbers),
  f16 generates `steps` greedy tokens as the reference (stop tokens excluded from argmax). Each other variant is
  measured free-running (first divergence and fraction of identical tokens) and teacher-forced on the reference
  tokens (mean absolute logit difference, top-20 mean difference, max difference, `KL(reference || variant)`, argmax
  agreement). With `text=<file>`, the first `ppl` tokens are scored by `forward_all` in chunks of `batch`: mean
  log-probability, perplexity `exp(-mean)` and differences against f16. The table headers and `%.Nf` columns match
  Java.
* `decodeppl`: for each `lens` context, prefill the first `len - tail` tokens, then score the last `tail` tokens one
  decode step at a time: mean log-prob, perplexity, difference of mean log-prob vs the first variant, mean absolute
  logit difference, mean KL, argmax agreement.
* `needle`: random haystacks from Java's `java.util.Random` sequences (`(1000 + len + d*31 + t)` seeds, pass key
  `10000 + r0.nextInt(90000)`, filler templates), depths split the haystack; each variant answers greedily 14 tokens
  and the table counts answers containing the key, per depth. `tail=N` makes the last N prompt tokens decode steps
  (sparse-friendly).
* `decodespeed` / `needle share=true` / `sparsecheck` need the paged CPU pool, `copy_state_from`, Metal and
  `recordSparseSelection`; the argument checks are ported and these modes return clear `Unsupported(... WP ...)`
  lines (`WP C6b`, `WP C6b/C8/X3`). `backend=metal` returns `WP X3`.

Worked invocation (small fixture, one variant, CPU):

```text
$ cargo run --release -p jllm-cpu --example kv_study -- accuracy \
    model=/tmp/tiny/Qwen_Qwen3-0.6B variants=f32,f16,q8 steps=16 ctx=256
# KvStudy accuracy backend=cpu rotate=false ctx=256 model=Qwen_Qwen3-0.6B
| prompt | cache | first divergence | identical tokens | ... |
```

(`model=<dir>` must point at a directory whose parent is `model.dir`, as in the Java program: the loader joins `parent`
and the directory name with `_` turned into `/`.)

### 27.4.2 `gguf_profile`

```text
cargo run --release -p jllm-cpu --example gguf_profile -- model.gguf metal|cpu [reps]
```

Port of `GgufProfile.java` (prefill speed at 8/32/128/512 tokens, plain decode step, two-token verification pass
with optional `checkpoint_state`/`rollback_state`, MTP draft time). It opens the GGUF and checks the backend name,
then returns `Unsupported: ... Qwen3NextCpuBackend — WP C7` or `Qwen3NextMetalBackend — WP X4/X3` (the Qwen3-Next
backends are not in this tree). The formulas Java would print (`median(ns)/1e6`, tok/s = `n / (median/1e3)`) are in
the Java mapping; formatting waits on the backend.

## 27.5 Media examples

### 27.5.1 `audio_bench`

```text
cargo run --release -p jllm-media --example audio_bench -- stt <whisper-dir> <audio-file> [cpu|metal] \
    [decoder auto|on|off] [reps]
cargo run --release -p jllm-media --example audio_bench -- tts <OuteTTS-dir> "text" [voice] [reps] [--key=value ...]
cargo run --release -p jllm-media --example audio_bench -- codec <WavTokenizer.gguf> [frames] [reps]
```

Port of `AudioBench.java`. The `stt` CPU path is complete on A2/A3: loads `WhisperWeights` (config + safetensors),
builds `WhisperCpu` with all processors, decodes the audio with `AudioDecoder::decode16k`, computes log-mel frames
(`LogMel::compute` padded to `window_frames*160`), and for `reps+1` rounds measures log-mel ms, encoder +
cross-attention key/value ms, and decoder step ms (`20` decoder calls on the start prompt); medians drop the first
(warm-up) round. Then it transcribes through `WhisperTranscriber` `reps+1` times and prints median seconds,
real-time factor `median / seconds`, segment and token counts, and the first 100 characters of the text in quotes.
`metal` returns `WP A6`; `tts` and `codec` return `WP A4` (OuteTTS / WavTokenizerDecoder) with the Java usage
accepted.

### 27.5.2 Diffusion / video examples

These accept the Java command lines and return the work-package boundary of the missing media stack:

| Example | Java | Arguments | Boundary |
|---|---|---|---|
| `diffusion_bench` | `DiffusionBench` | `MODEL_DIR [backend] [precision] [steps] [width] [height] [reps] [guidance]` | `Unsupported: ... WP D1/D3/D4` |
| `diffusion_compare` | `DiffusionCompare` | `MODEL_DIR REF_DIR [cpu\|metal] [f16\|f32]` | `Unsupported: ... WP D2/D3/D4` |
| `video_bench` | `VideoBench` | `BASE_DIR ADAPTER_DIR backend precision steps width height frames reps [guidance [scheduler [outFile]]]` | `Unsupported: ... WP D5/D6` |
| `video_compare` | `VideoCompare` | `BASE_DIR ADAPTER_DIR REF_DIR [cpu\|metal] [f16\|f32]` | `Unsupported: ... WP D5/D6` |
| `wan_bench` | `WanBench` | `MODEL_DIR backend precision latent-frames height width` | `Unsupported: ... WP D5` |
| `vision_dump` | `vision/VisionDump` | `MMPROJ_GGUF IMAGE OUT_DIR` | `Unsupported: ... WP V2/V3` |

The numeric parts of `DiffusionCompare` (`diff` returns max absolute, mean absolute, max reference magnitude;
`psnr(a,b) = 10·log10(1/mse)` with pixels clamped to `[0,1]` after `x/2 + 0.5`) are specified in the Java class and
wait for `Devices`/`ImagePipeline` (D1/D3/D4) and `VideoPipeline` (D5/D6).

## 27.6 Java mapping and what is different in Rust

* **Module placement.** Java has all test tools in one package; Rust puts developer commands in `xtask` and benchmarks
  in the crate that owns the measured type (`jllm-engine`, `jllm-cpu`, `jllm-media`). The command-line strings and
  report columns stay the same.
* **Imports of sibling work packages.** A program that only needs a type another crate owns calls the public Rust API:
  `ModelLoader::load_slots` / `extra_engine`, `Engine::{generate_choices, render_chat, with_backend}`, `CpuModel`,
  `GgufModel::open`, `ModelWeights::load`, `WhisperCpu`. Java static fields maps to explicit inputs: `real.prompts` ->
  `JLLM_REAL_PROMPTS`, `real.lowDisk` -> `JLLM_REAL_LOW_DISK`, `bench.only` -> `JLLM_BENCH_ONLY`,
  `archref.verbose` -> `JLLM_ARCHREF_VERBOSE`, `warm` -> `JLLM_CONSTRAINT_WARM`.
* **Backend boundaries instead of panics.** Java constructs `Qwen3NextCpuBackend`, `MetalBackend`, `HybridCpuBackend`,
  paged CPU pools and diffusion pipelines directly; in this tree those are packages not yet ported. The examples
  return `Unsupported(... WP <id>)` and exit 1. That is the only intentional difference from Java right now; no
  numbers are invented for a missing backend.
* **`GgufWriter` and `HfToGguf`.** `GgufWriter` is `xtask/src/gguf_writer.rs`: typed metadata, tensors with explicit
  dims and alignment, `overwrite_duplicates()` (gguf-py's "Duplicated key name, overwriting it"), and a
  `to_bytes()` that writes header, KV entries, tensor headers and padded tensor data. `HfToGguf` reads safetensors
  through `jllm_formats::safetensors`, uses `jllm_formats::halves` for f16 conversion, and uses the Rust `IndexMap`
  for insertion order (Java `LinkedHashMap`). The Q8_0 quantizer is the same formula (round half away from zero,
  f16 scale) and the JSON/config handling is `jllm_base::json`.
* **`GgufTokenizerLlamaCpp` corpus.** Hand-written strings and alphabets were copied mechanically from the Java class
  into `tok_corpus.rs`; the undefined-code-point table is copied to `fixtures/tokenizer/llama-cpp-undefined.txt` and
  the recorded ids to `fixtures/tokenizer/synthetic-llama-cpp.txt.gz` (both under 1 MB). Java's `Arrays.sort` of
  sorted labels and its `HashMap` map are replaced by `BTreeMap`/`IndexMap`; the printed report is the same.
* **Unicode category in the sweep.** Java checks `Character.isDefined`; Rust uses the `unicode-general-category`
  crate and treats `Unassigned` as not assigned. This is why `--groups`/sweep output matches on the recorded data set
  rather than relying on a JDK table.
* **Escaped string output.** `GgufTokenizerLlamaCpp.show()` prints control characters, whitespace and combining marks
  as `\u{....}` in the Rust port; the Java class prints `"..."` with its own escaping. The comparison logic
  (`llama.cpp ids == ours`) is identical and is what `verify` checks.
* **Random weights in `GgufTinyWrite`.** Java's `Random.nextGaussian` (JDK 17+ ziggurat) is replaced by Box-Muller
  over the same LCG stream, so shapes, metadata and names are identical to Java, but random weights differ in bytes.
  `GgufTinyWrite` is a fixture generator for llama.cpp comparisons, not a byte-for-byte regression fixture; the
  checked `gguf_model` fixtures stay the Java-generated fixtures.
* **Threads and timing.** Java uses `Thread` and `System.nanoTime`; Rust uses `std::thread::scope`, `Instant`, and
  `SplittableRandom` for random prompt text where the exact Java stream does not affect a checked value. `PriorityBench`
  prints `PRIO ...` with the same fields; the seed of the filler text is fixed at 1.

## 27.7 How it is checked

* `cargo test -p xtask` (4 tests):
  * `gguf_tokenize::tests::java_array_format_matches_arrays_tostring` — `[]`, `[1]`, `[1, 2, 3]`, `[-5, 0, 17]`;
  * `hf_to_gguf::tests::q8_blocks_match_the_gguf_layout` — 34-byte block, f16 scale `1/127`, `+127/-127/64` codes and
    dequantization;
  * `hf_to_gguf::tests::byte_chars_is_gpt2_bytes_to_unicode` — 256 distinct symbols and the byte 0/32/127/255
    mapping;
  * `gguf_tokenizer_llama_cpp::tests::recorded_llama_cpp_ids_match_the_current_tokenizer` — replays the committed
    `fixtures/tokenizer/synthetic-llama-cpp.txt.gz` against the Rust tokenizer: **19,691 of 19,691 strings over 29
    vocabularies**, no llama.cpp needed.
* `cargo run -q -p xtask -- gguf-tokenizer-llama-cpp verify fixtures/tokenizer/synthetic-llama-cpp.txt.gz` — the same
  check as a command (exit 0, 3.4 s).
* `cargo run -q -p xtask -- gguf-families-check --hf <tiny-llama-dir>` — tiny Llama safetensors vs our `hf-to-gguf`
  output: `4 checks passed, 0 failed` (`F32 vs safetensors 2.16e-7`, `Q8_0 in place vs F32 0.00e0`, `vs safetensors
  5.73e-4`). Full `gguf-families-check` converts all 31 families; dense C6a families pass, Mamba/hybrid/MoE/MLA rows
  print their `WP C6b` boundary.
* `cargo run -q -p xtask -- gguf-tiny-write qwen35 /tmp/q35.gguf deq ba` and `qwen3next` — writes valid GGUFs
  (3.8 MB / 2.9 MB) that `GgufModel::open` loads; `gguf-greedy` reaches its documented `WP C7` boundary.
* `cargo check --workspace --all-targets` — every new example and `xtask` compiles; `cargo clippy -p xtask`,
  `cargo clippy -p jllm-engine -p jllm-cpu -p jllm-media --examples` report no warnings in the new code
  (`docs/27` media diffusions and boundaries compile but their numeric checks need the D/V packages).
* The Java-side oracles (`scripts/gguf-tokenizer-check.sh` with llama.cpp, `scripts/qwen35-llamacpp-check.sh`,
  `scripts/hf-arch-check.sh`, `scripts/tool-call-check.sh`, `scripts/real-weights-check.sh`) still call Java classes;
  their Rust counterparts have the same arguments and output where the underlying backend exists.

## 27.8 What is left undone or uncertain

* **Backends in other work packages.** `GgufGreedy` and `GgufProfile` wait for `Qwen3NextCpuBackend` (C7) and
  `Qwen3NextMetalBackend` (X3/X4); their greedy loops, top-5 log-prob table and MTP statistics are therefore not
  exercised at runtime here. `KvStudy` paged/sparse/`decodespeed` modes wait for the paged CPU pool (C6b/C8), and its
  `backend=metal` for X3. `PagedKvBench`, `TierStudy` memory rows and `TierDiskStudy` need the tiered/paged CPU
  backend (C6b). `ToolCallCheck` `ngram`/`draft` modes need E5 speculation.
* **Media models.** `AudioBench` `tts`/`codec` wait for A4; `metal` STT waits for A6. `DiffusionCompare`,
  `VideoCompare`, `WanBench`, `DiffusionBench`, `VideoBench`, `VisionDump` wait for D1–D6 and V2/V3. Their argument
  parsers and boundary messages are in place.
* **Random tiny weights.** `GgufTinyWrite` is deterministic but not byte-identical to Java's JDK 17+ ziggurat
  Gaussians; if a future check diffs generated files byte-for-byte, port `Random.nextGaussian`'s ziggurat algorithm.
* **Not ported micro-benchmarks.** Java classes that measure native/Metal kernel internals directly
  (`cpu/NativeCpuBench`, `disk`-specific `GgufMetalBench`, `diffusion/KernelBench`, `vision/AttnBench`,
  `vision/GemmBench`) are tied to the Java FFM/Vector API or Metal dispatch harness; the Rust equivalents are kernel
  tests / benches in `jllm-cpu` and `jllm-metal` (C1–C3, X2), not R1 command-line programs.
* **Formatting of Java `%.3g`.** `ArchRefCheck` prints numbers with Rust's `{:.3e}` rather than Java's `%.3g` for the
  per-position verbose lines and relative-error columns; the pass/fail thresholds and the values are the same, and the
  normal table columns use the same widths and decimal counts as Java. `GgufTokenizerLlamaCpp.show()` escapes a few
  more control/format characters than Java's print.
* **`scripts/*.sh`.** They were not rewritten to call `cargo run -p xtask` / examples; the programs accept the same
  arguments so the scripts can switch when the remaining backends (X3, C6b, C7, E5, D/V/A) land. The README and
  `PORTING.md` rows are reported by the work package, not edited here.
* **`TierStudy` memory report fields** are read with the same names (`experts.onCpuBytes`, `kv.mode`, `kv.hot.capBlocks`,
  `kv.hot.committedBlocks`, `plan`); if a backend emits a different JSON tree the columns print `-`, not an error (as
  Java's null checks did).
