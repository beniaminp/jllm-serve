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
| shell checks | scripts that drove the Java classes (`gguf-tokenizer-check.sh`, `hf-arch-check.sh`, `gguf-llamacpp-check.sh`, `arch-smoke.sh`, `real-weights-check.sh`, `tool-call-check.sh`, `qwen35-llamacpp-check.sh`, `audio-bench.sh`, `mac-validate.sh`) | `--rust` mode on each script (or `scripts/rust-*.sh` it dispatches to), `scripts/audio-accuracy.py --rust`, `scripts/rust-converter-check.sh` |

Build any example with `cargo build --release -p <crate> --example <name>`; run an `xtask` command with
`cargo run --release -p xtask -- <command> [args]`. The existing `fetch-models` and `golden` commands still start
their scripts unchanged. Default modes of the shell scripts remain the Java checks; add `--rust` as the first
argument to run their Rust equivalents without a JVM.

## 27.1 In plain words

🧸 These are the rulers and the comparison sheets of the port. They are not used by a person chatting with the model.
They generate tiny fake checkpoints and GGUF files, ask two tokenizers or two engines the same question, print one line
per case, and exit non-zero when an answer differs. Keeping their command lines and printed columns the same means the
shell checks in `scripts/` and the recorded reports can be compared one to one. All backends these programs measure
(C7/X4 family backends, C5/C6b paged and sparse CPU caches, D1–D7 diffusion/video/Wan, A2–A6 Whisper/OuteTTS and
V2–V4 vision, E5 speculation) are merged; the commands now run with real behavior. A genuinely missing piece or
external model/library is reported clearly (or skipped by a shell check) instead of writing invented numbers: the one
remaining boundary is `kv_study sparsecheck` comparing against the Metal backend's sparse selection, which X3
currently keeps dense-paged only.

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
no tokenizer: cannot build the tokenizer of the GGUF file: vocab is missing byte-level symbol for byte 255
arch: Qwen3NextForCausalLM ...
loaded in 0.0s
backend: cpu (neon-dotprod, fastmath, N threads), ctx=512, batch=512, kv=f16
== ids:1,2,3
prompt ids (3): [1, 2, 3]
prefill 3 tokens in 0.00s = ... tok/s
top-5 (id logit logprob token):
  ...
decode 3 tokens in ...s = ... tok/s
greedy ids: [...]
text: -
```

(The `gguf-tiny-write` vocabulary is the Java writer's `t0..t95`, a loadable but non-byte-level vocabulary, so
`gguf-greedy` reports `no tokenizer` and prints ids only, exactly as `GgufGreedy.java` does for that file. The
Qwen3-Next CPU backend is selected by `CpuModel::new`; `metal` builds `Qwen3NextMetalBackend`.)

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

The argument parser is the Java one: `MODE` is `ids` (comma separated ids after the colon), `raw` (tokenize a file),
`chat` / `think` (render a user message with the model's template). It opens the GGUF, prints
`no tokenizer: <reason>` when the tiny test vocabulary is not byte-level (and continues with `text: -`), prints
`arch: ...` and `loaded in %.1fs`, then selects the backend:

* `cpu` uses `CpuModel::new`, which selects `Qwen3NextModel` (the C7 `Qwen3NextCpuBackend` port) for a Qwen3-Next /
  Qwen3.5 architecture; `--int8` sets the CPU int8-activation option.
* `metal` builds `Qwen3NextMetalBackend` (X4) on `OpenOptions::default()` (`JLLM_METAL_EMULATOR` / macOS Metal).

For each prompt it runs the same report as Java: prompt ids, `prefill N tokens in ...s = ... tok/s`, the top-5
log-softmax table, greedy decoding, `greedy ids: [...]`, `text: ...` and, with `--mtp`, the draft statistics
`mtp: accepted of drafted guesses were the next token: 101...`. It is exercised by
`scripts/qwen35-llamacpp-check.sh --rust` and by the `xtask` test on `tiny-qwen3nextmoe.gguf`.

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

`scripts/gguf-tokenizer-check.sh --rust [--only TEXT|--groups true|--randoms N|--gguf FILE...|...]` runs `check`
through `cargo run -p xtask` without a JVM; `--rust verify FILE.gz` (and `gen|record|stress`) dispatches the chosen
subcommand. Without `llama-tokenize` the script still prints its skip message and exits 0.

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

All 31 families now run through `CpuModel` (dense, Mamba, hybrids, Qwen3-Next, MoE/MLA and gpt-oss/Llama 4), so every
row prints its F32 / Q8_0 / dequantized comparisons; a backend error is still a failed check. A summary
`gguf families: P checks passed, F failed` is printed and exit code is 1 when `F > 0`. With `--llama-cpp` and
`llama-debug` on `PATH`/`LLAMA_DEBUG`, the `deq-q8_0` and F32 files are also compared against llama.cpp's logits.
`scripts/gguf-llamacpp-check.sh --rust [name...]` runs the same check without a JVM.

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

`CpuModel::new` selects the matching CPU backend for every architecture (dense, Mamba, hybrids, Qwen3-Next), so the
check runs for all of them; the shell wrapper skips a checkpoint when the Python transformers reference cannot be
built (`scripts/real-weights-check.sh --rust` checks `torch`/`transformers`/`numpy` first).

### 27.2.9 `arch-ref-check`

```text
cargo run -p xtask -- arch-ref-check <model-dir> <metal-lib | -> [quant]
```

Port of `ArchRefCheck.java`. Reads `<dir>/ref/ref.json` and `logits.f32`, builds `CpuModel` (`ctx=64`, `batch=16`,
4 threads, F32 KV) and compares at every position:

* max `|logit - reference|`, relative to max `|reference|`, must be `<= tol = 5e-5` and every argmax must agree;
* 12 free-running greedy ids from the prompt must equal the reference ids;
* chunking invariance: the prompt cut in chunks of 7 and 1 gives last-token logits within `tol` / `2·tol` of one pass.

`JLLM_ARCHREF_VERBOSE=true` prints per-position error. With a non-`-` second argument, the Metal checks run too:
`MetalBackend` (F32 then F16 cache, tolerance `1e-4` / `1e-2`), or `HybridMetalBackend` for a hybrid architecture;
the `lib` argument is passed to `OpenOptions::lib` (the emulator library when `JLLM_METAL_EMULATOR=1`; on macOS the
real shim is linked by `build.rs`). `scripts/hf-arch-check.sh --rust [family...]` builds the transformers tiny models
and drives this command; it skips with a message when the Python lacks torch/transformers/numpy.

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

All modes now run through the E5 engine (`Speculator` / `NgramIndex` / `DraftModel`); `JLLM_ENGINE_ADAPTIVE_DRAFT=false`
and `JLLM_CPU_DETERMINISTIC=true` correspond to the Java script's JVM flags. `scripts/tool-call-check.sh --rust
[cpu|metal|all]` runs this command without a JVM.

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

The table header is the Java one. The paged CPU pool and tiered spill (C5/K2/C6b) are used by the loader when the
settings enable `backend.kv-tier`; a model whose cache cannot be paged (or a recurrent architecture) reports
`no paged KV sequence on this backend` instead of inventing rows.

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

The loader and paged CPU pool (C5/C6b) are wired; the memory rows report the actual pool bytes, and the TTFT/speed
sections reuse the paged cache through `extra_engine` as in Java.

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
batch, threads, kv_dtype, int8: false })` for flat variants, `MetalBackend` for `backend=metal`, and
`CpuModel::new_with_pool` / `MetalBackend::new_kv_pool` for paged variants. A variant is `f32`, `f16`, `q8`, `q8r`
(`set_q8_rotate(true)`), `q4:R` (`set_q4_recent(R)`), `base+p` (paged, dense attention) or
`base+sK[:sink[:window[:denseLayers]]]` (paged sparse decode attention, `KvSparse`).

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
* `decodespeed`: paged variants of one cache type, one shared prefill in whole chunks (`batch`-sized), then
  `rounds` × `warm + steps` teacher-forced decode steps per variant with `int8` activations optional; prints
  `decode tok/s` medians and ms per step. The Rust port uses the shared `KvPool` with `copy_state_from` (the
  prefilling and variant models may differ in int8 flag, so it calls `Model::copy_state_from` directly: DenseModel
  checks the `ModelWeights` identity like Java).
* `needle share=true` (`check=true`): prefills each haystack once into a pool that keeps the sparse summaries; each
  variant copies that prefix with `copy_state_from`, feeds the rest and answers greedily; `check` also runs the first
  haystack alone for each variant and compares the tokens.
* `backend=metal` uses `MetalBackend` (flat or paged through `MetalBackend::new_kv_pool`); `lib=<path>` sets
  `OpenOptions::lib` for the emulator. A `s...` sparse variant on Metal reports a clear unsupported message because
  the Rust Metal backend currently keeps paged attention dense.
* `sparsecheck` still reports a clear unsupported line: it needs `recordSparseSelection` / sparse decode attention on
  the Metal backend, which X3 does not wire in this tree (CPU `record_sparse_selection` / `last_sparse_selection`
  exist for the CPU side).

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
with optional `checkpoint_state`/`rollback_state`, MTP draft time). It opens the GGUF and its tokenizer, then builds
`CpuModel::new` (the C7 Qwen3Next backend) for `cpu` or `Qwen3NextMetalBackend` (X4, with `OpenOptions::default()`)
for `metal`. It runs the prompt prefill timings (median of 3) and, with the head off and on, `reps` repetitions of the
single-token step, the two-token `forward_all` verification (+ checkpoint / rollback when supported) and, with MTP, the
head draft timing, printing the same `prefill N tokens: ... ms = ... tok/s`, `head off/on: ...` and
`head draft (one row + logits): ...` lines as Java. The input is a real Qwen3.5/Qwen3-Next GGUF with a byte-level
vocabulary (the tiny writer's `t0..` vocabulary intentionally has none).

## 27.5 Media examples

### 27.5.1 `audio_bench`

```text
cargo run --release -p jllm-media --example audio_bench -- stt <whisper-dir> <audio-file> [cpu|metal] \
    [decoder auto|on|off] [reps]
cargo run --release -p jllm-media --example audio_bench -- tts <OuteTTS-dir> "text" [voice] [reps] [--key=value ...]
cargo run --release -p jllm-media --example audio_bench -- codec <WavTokenizer.gguf> [frames] [reps]
```

Port of `AudioBench.java`. `stt <whisper-dir> <audio-file> [cpu|metal] [decoder auto|on|off] [reps]` loads through
`WhisperModel::load` (A2 CPU or A6 Metal; `decode16k`, log-mel padded to `window_frames*160`), measures log-mel,
encoder + cross-attention keys/values and the decoder step (20 calls) for `reps+1` rounds dropping the first, then
transcribes through `WhisperTranscriber` and prints median seconds, real-time factor, segments, tokens and the first
100 characters in quotes. `tts <OuteTTS-dir> "text" [voice] [reps] [--key=value ...]` builds `Settings` from the
trailing `--key=value` settings, loads `OuteTts::load` (A4: engine LM + WavTokenizer codec), synthesizes `reps+1`
times with `SpeechOptions::default()` and prints load time and the median real-time factor (first run excluded).
`codec <WavTokenizer.gguf> [frames] [reps]` draws `frames` (default 750) codes with Java `Random(1)` and times
`WavTokenizerDecoder::decode` `reps+1` times, printing `codec: N frames = ... s of audio in ... s, real-time factor
...`. Missing model directories/GGUF files are normal load errors; `scripts/audio-bench.sh --rust` skips absent
model folders with a message.

### 27.5.2 Diffusion / video examples

These implement the Java programs against the merged D1–D7/V2–V4 crates:

| Example | Java | Arguments | Behaviour |
|---|---|---|---|
| `diffusion_bench` | `DiffusionBench` | `MODEL_DIR [backend] [precision] [steps] [width] [height] [reps] [guidance]` | Opens `Devices::open(backend, precision, xl)` and `ImagePipeline::new`, reports `loaded <name> in %.1f s (<description>)`, generates `reps` images (seed `42+i`, Euler, guidance) and prints the same `first/warm  WxH, N step(s), guidance ...: total = text + unet (s/eval) + vae + other` line; `JLLM_DIFFUSION_PROFILE=true` prints the per-dispatch GPU profile, then `heap used 0 MB (Rust), GPU buffers ... MB (peak ... MB)`. |
| `diffusion_compare` | `DiffusionCompare` | `MODEL_DIR REF_DIR [cpu\|metal] [f16\|f32]` | Stage-by-stage comparison against diffusers `ref-*` files (`ids.i32`, `text.f32`, `pooled.f32`, `noise.f32`, UNet, VAE decode/encode, pipeline latents/image, inpainting hooks), with `JLLM_COMPARE_TOL` / `JLLM_COMPARE_QUIET` and absent stages skipped; exit 1 on a failure. |
| `video_bench` | `VideoBench` | `BASE_DIR ADAPTER_DIR [backend] [precision] [steps] [width] [height] [frames] [reps] [guidance] [scheduler] [outFile]]` | Loads `VideoPipeline::new(base, adapter, Devices::open)`, generates clips (`first/warm WxH, F frames ... = text + unet (s/step) + vae (s/frame) + other`), supports `JLLM_BENCH_PROGRESS=true` and `JLLM_DIFFUSION_PROFILE`; with `outFile` writes GIF/WebP/MP4 (`VideoEncoder::parse/resolve_ffmpeg/encode`) and every fourth frame as `<out>.fN.png`. |
| `video_compare` | `VideoCompare` | `BASE_DIR ADAPTER_DIR REF_DIR [cpu\|metal] [f16\|f32]` | AnimateDiff stage comparison with the same comparator/tolerances; skips absent stages. |
| `wan_bench` | `WanBench` | `MODEL_DIR backend precision latent-frames height width [reps [text-tokens]]`, or `MODEL_DIR t5 cache(true\|false) [tokens]` | Times `WanTransformer::forward` and `WanVae::decode` on seeded `Rng::new(1)` inputs, printing `loaded in ... (desc, ... GB of weights on disk)`, `first/warm transformer ...` and `first/warm vae decode ...`; `t5` times `Umt5Encoder::with_cache(dir, true, cache)` twice and reports load/encode times, int8 weight GB and whether mapped from the cache. |
| `wan_compare` | `WanCompare` | `dit\|vae\|t5\|tok\|pipe MODEL_DIR REF_DIR [cpu\|metal] [f16\|f32]` | Wan dit/vae/t5/tokenizer/pipeline comparison against `ref-wan-*`; skips absent stages. |
| `vision_dump` | `vision/VisionDump` | `MMPROJ_GGUF IMAGE OUT_PREFIX [THREADS]` | Decodes/preprocesses/encodes image chunks on CPU or Metal (`JLLM_VISION_BACKEND`), writes `<out>.<i>.f32` embeddings (tiles first, overview last, deepstack concatenated) and `.pix.f32` pixels, prints projector/layer/embd and per-chunk timings. |

The numeric parts of `DiffusionCompare` (`diff` returns max absolute, mean absolute, max reference magnitude;
`psnr(a,b) = 10·log10(1/mse)` with pixels clamped to `[0,1]` after `x/2 + 0.5`) follow the Java class.
`scripts/rust-diffusion-compare.sh` runs the committed tiny-SD / motion-adapter / Wan reference cases and checks
`diffusion_bench` / `video_bench` / `wan_bench` on the tiny fixtures (optionally a full diffusers run when
`JLLM_DIFFUSION_MODEL` and torch/diffusers are present).

## 27.6 Shell checks without a JVM

Each Java-driving script keeps its default Java path unchanged and accepts `--rust` as its first argument, then
runs the Rust tool/example without `mvn` or a JVM. Scripts that need external tools or large models skip with a
clear message instead of failing (and still work on a fresh clone):

| Script | `--rust` command / behaviour |
|---|---|
| `scripts/gguf-tokenizer-check.sh --rust [verify\|record\|stress\|gen\|check ...]` | `cargo run --release -p xtask -- gguf-tokenizer-llama-cpp check ...` (or the subcommand given) with `llama-tokenize`; skips loudly and exits 0 if `llama-tokenize` is absent. `verify FILE.gz` needs no llama.cpp. |
| `scripts/hf-arch-check.sh --rust [family...]` | Builds tiny transformers models with `scripts/hf-arch-ref.py` and runs `xtask arch-ref-check <dir> <lib|-> q8` on CPU (and Metal on macOS / emulator with `METAL_EMU=1`); skips if `REF_PYTHON` lacks torch/transformers/numpy. |
| `scripts/gguf-llamacpp-check.sh --rust [name...]` | Runs `xtask gguf-families-check --llama-cpp [names]` (tiny checkpoints with `scripts/make-tiny-model.py`, Rust `hf-to-gguf`, CPU logits vs safetensors and optionally `llama-debug`). |
| `scripts/arch-smoke.sh --rust` | Runs `scripts/rust-arch-smoke.sh`: `cargo test -p jllm-cpu --test dense_families --test c6b --test c7`, `xtask gguf-families-check` (all 31 families through `hf-to-gguf` and `CpuModel`), and the Metal family/kernel emulator tests (`METAL_EMU=1`) or macOS hardware-parity tests; prints a skip line when no Metal path is available. |
| `scripts/real-weights-check.sh --rust <repo\|dir> [quant]` | Runs `scripts/real_ref.py` then `xtask real-weights-check <model> <out> <quant>`; maps `LOW_DISK=1` to `JLLM_REAL_LOW_DISK=true`; skips before loading when the Python lacks torch/transformers/numpy. |
| `scripts/tool-call-check.sh --rust [cpu\|metal\|all] [flags...]` | Builds/runs `xtask tool-call-check --backend ... --ctx 1024 --check-draft ...` with `JLLM_CPU_DETERMINISTIC=true` / `JLLM_ENGINE_ADAPTIVE_DRAFT=false` for the CPU row; skips with a message when `models/Qwen_Qwen3-0.6B` has no weights and no `--dir`/`--model` was passed. |
| `scripts/qwen35-llamacpp-check.sh --rust` | Runs `scripts/rust-qwen35-llamacpp-check.sh`: `xtask gguf-tiny-write`, `xtask gguf-greedy`, `xtask chat-render` against a local `llama-server` (skips when absent). |
| `scripts/audio-bench.sh --rust <speech.wav> [options]` | Runs `scripts/rust-audio-bench.sh` using `target/release/examples/audio_bench` over `models/` (skips missing model folders / WavTokenizer GGUF). |
| `scripts/mac-validate.sh --rust [flags]` | Dispatches to the existing separate `scripts/mac-validate-rust.sh` (X8); the Java macOS validation remains the default. |
| `scripts/audio-accuracy.py --rust <whisper-dir> [work]` | Already present (D8): uses `audio_transcribe_dir` and `JLLM_AUDIO_TRANSCRIBE`. |
| `scripts/rust-converter-check.sh` | New: `cargo test -p jllm-model --test converter --test converter_java --test quant_cache` (Java-identical converter bytes and resume/quant-cache checks, no JVM). |
| `scripts/media-arch-check.sh`, `scripts/rust-diffusion-compare.sh`, `scripts/rust-audio-accuracy.sh`, `scripts/rust-soak.sh`, `scripts/rust-release.sh` | Existing Rust harnesses from D8/E9/R2 (unchanged). |

## 27.7 Java mapping and what is different in Rust

* **Module placement.** Java has all test tools in one package; Rust puts developer commands in `xtask` and benchmarks
  in the crate that owns the measured type (`jllm-engine`, `jllm-cpu`, `jllm-media`). The command-line strings and
  report columns stay the same.
* **Imports of sibling work packages.** A program that only needs a type another crate owns calls the public Rust API:
  `ModelLoader::load_slots` / `extra_engine`, `Engine::{generate_choices, render_chat, with_backend}`, `CpuModel`,
  `GgufModel::open`, `ModelWeights::load`, `WhisperCpu`. Java static fields and properties map to explicit inputs:
  `real.prompts` -> `JLLM_REAL_PROMPTS`, `real.lowDisk` -> `JLLM_REAL_LOW_DISK`, `bench.only` -> `JLLM_BENCH_ONLY`,
  `archref.verbose` -> `JLLM_ARCHREF_VERBOSE`, `warm` -> `JLLM_CONSTRAINT_WARM`, `jllm.diffusion.profile` ->
  `JLLM_DIFFUSION_PROFILE`, `bench.progress` -> `JLLM_BENCH_PROGRESS`, `jllm.cpu.deterministic` ->
  `JLLM_CPU_DETERMINISTIC`, `jllm.engine.adaptiveDraft` -> `JLLM_ENGINE_ADAPTIVE_DRAFT`.
* **Real backends instead of stubs.** The examples select the merged backends by architecture: `CpuModel::new`
  dispatches dense / Mamba / hybrid / Qwen3-Next, `MetalBackend` / `HybridMetalBackend` / `MambaMetalBackend` /
  `Qwen3NextMetalBackend` are used for `metal`, `Devices::open` selects CPU `CpuOps` or `MetalOps`, and
  `WhisperModel::load` selects CPU or Metal Whisper. The remaining boundary is `kv_study sparsecheck` and sparse
  paged variants on the Metal backend, which report a clear message (no invented numbers); missing models or
  external tools are skipped by the shell checks with a clear message.
* **`GgufProfile` / `KvStudy` placement.** They live in `crates/jllm-cpu/examples` as the Java classes do; the CPU
  crate's dev-dependencies include `jllm-metal` for the `metal` backend path and the Metal paged pool.
* **Shared paged pool in `KvStudy`.** Java's `Backend.copyStateFrom` checks the `ModelWeights` identity; Rust
  `Backend::copy_state_from` additionally requires the same `Model` `Arc`. `needle_shared` therefore creates one
  shared `CpuModel` over the pool and several slots of it; `decode_speed` calls `Model` / `SlotState` directly so the
  prefilling model (`int8=false`) and timing models (optional `int8`) can differ while still sharing the weights
  identity check.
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

## 27.8 How it is checked

* `cargo test -p xtask` (10 tests, all passing):
  * `gguf_tokenize::tests::java_array_format_matches_arrays_tostring` — `[]`, `[1]`, `[1, 2, 3]`, `[-5, 0, 17]`;
  * `gguf_tokenize::tests::missing_model_is_an_error` — the missing-file error path;
  * `gguf_tokenize::tests::tokenizes_a_prompt_with_the_tiny_fixture_tokenizer` — tokenizes a prompt with the tiny
    Qwen3.5 fixture tokenizer (or skips with a message if the fixture is missing / has no byte-level tokenizer);
  * `hf_to_gguf::tests::q8_blocks_match_the_gguf_layout` — 34-byte block, f16 scale `1/127`, `+127/-127/64` codes and
    dequantization;
  * `hf_to_gguf::tests::byte_chars_is_gpt2_bytes_to_unicode` — 256 distinct symbols and the byte 0/32/127/255
    mapping;
  * `gguf_tokenizer_llama_cpp::tests::recorded_llama_cpp_ids_match_the_current_tokenizer` — replays the committed
    `fixtures/tokenizer/synthetic-llama-cpp.txt.gz` against the Rust tokenizer: **19,691 of 19,691 strings over 29
    vocabularies**, no llama.cpp needed;
  * `gguf_greedy::tests::argmax_keeps_the_first_of_equal_logits` — argmax tie rule;
  * `gguf_greedy::tests::greedy_on_the_tiny_qwen3next_fixture` — run the full `gguf-greedy` command on the committed
    `tiny-qwen3nextmoe.gguf` (Qwen3-Next CPU backend, ids prompt, 3 tokens);
  * `gguf_tiny_write::tests::tiny_qwen35_q8_file_opens_as_a_qwen3next_model` — writes q8/ba tiny GGUF, opens it with
    `GgufModel::open`, checks architecture and tensor bytes;
  * `gguf_tiny_write::tests::bad_arguments_return_an_error`.
* `cargo run -q -p xtask -- gguf-tokenizer-llama-cpp verify fixtures/tokenizer/synthetic-llama-cpp.txt.gz` — the same
  check as a command (exit 0).
* `cargo run -q -p xtask -- gguf-families-check --hf <tiny-llama-dir>` — tiny Llama safetensors vs our `hf-to-gguf`
  output: `4 checks passed, 0 failed` (`F32 vs safetensors 2.16e-7`, `Q8_0 in place vs F32 0.00e0`, `vs safetensors
  5.73e-4`). Full `gguf-families-check` converts all 31 families; all rows use `CpuModel` (dense, Mamba, hybrids,
  Qwen3-Next, MoE/MLA) after C7/C6b.
* `scripts/gguf-llamacpp-check.sh --rust llama` — ran the Rust converter + CPU + llama.cpp check without a JVM:
  `gguf families: 8 checks passed, 0 failed` (llama.cpp top token same on the Q8_0-rounded F32 file, float Q8 floor
  row reported).
* `scripts/gguf-tokenizer-check.sh --rust` — ran `xtask gguf-tokenizer-llama-cpp check` with `llama-tokenize`:
  **86 of 86 vocabularies pass** (14,903 of 14,903 strings per vocabulary, 191 hand-written + 1,500 random, plus the
  `no-parse-special` check) and **13 of 13 BOS rules pass**; without `llama-tokenize` it prints its skip message and
  exits 0.
* `scripts/arch-smoke.sh --rust` — CPU family tests 23 passed (2 `dense_families` + 8 `c6b` + 13 `c7`),
  `xtask gguf-families-check`: **124 checks passed, 0 failed** across all 31 families, and the 5 macOS hardware-parity
  tests passed; `METAL_EMU=1` runs `family_smoke` + `gguf_metal_check` on the emulator instead.
  `scripts/hf-arch-check.sh --rust`, `scripts/real-weights-check.sh --rust` and
  `scripts/qwen35-llamacpp-check.sh --rust` skip with clear messages when torch/transformers/numpy or
  `llama-server` are absent (this checkout's `python3` lacks torch/transformers/numpy and `llama-server` is present;
  the Rust `qwen35` check passed against `llama-server`: greedy ids identical on all three prompts, MTP draft bits
  identical at 60 positions (16 hits), chat template identical for all conversations). `scripts/audio-bench.sh
  --rust <wav>` skips absent model folders/GGUF.
* `scripts/rust-converter-check.sh` — `cargo test -p jllm-model --test converter --test converter_java --test
  quant_cache` passes without a JVM.
* Media examples checked on the committed tiny fixtures (CPU): `diffusion_bench` on `tiny-sd` (`32x32`, 1 step),
  `video_bench` on `tiny-sd + tiny-motion-adapter` (`32x32`, 1 frame), `wan_bench` on `tiny-wan` (3×4×6 latent,
  transformer 18 tokens, VAE 9 frames of 48×32), and `audio_bench` `stt`/`codec` paths (invalid/non-WavTokenizer file
  reports the Java error; `tts`/`codec` with large fixtures not run here).
* `cargo check --workspace --all-targets`, `cargo build --workspace --all-targets`, `cargo test --workspace` and
  `cargo clippy` for the touched crates: see the final report for exact counts; no new warnings in the new code.

## 27.9 What is left undone or uncertain

* **`KvStudy sparsecheck` and sparse Metal variants.** The CPU backend records sparse block selections
  (`record_sparse_selection` / `last_sparse_selection`) and supports `base+s...` variants; the Rust Metal backend
  currently keeps paged attention dense and does not record selections (X3). `sparsecheck` and `s...` paged variants
  with `backend=metal` return a clear unsupported message rather than comparing against a fake Metal result. Running
  the full CPU/Metal sparse parity check needs the Metal sparse selection path wired (X3 follow-up).
* **Large models and external tools.** No Qwen3.5/Qwen3-Next real GGUFs, OuteTTS WavTokenizer codec GGUF, full
  Stable Diffusion / Wan checkpoints, or `llama.cpp`/transformers Python stacks are in this checkout, so the `tts`
  and `codec` audio probes, real-model `gguf-greedy` / `gguf-profile` / `real-weights-check` / `hf-arch-check` runs,
  the media benchmarks on full weights, and live llama.cpp comparisons skip or were not measured here. The scripts
  print clear skips for the missing Python packages, `llama-server`, model folders and GGUF files.
* **`GgufTinyWrite` random weights.** It is deterministic but not byte-identical to Java's JDK 17+ ziggurat Gaussians
  (Box-Muller over the same LCG stream); shapes, metadata, tensor names and the 96-token `t0..t95` vocabulary match
  Java. If a future check diffs generated files byte-for-byte, port `Random.nextGaussian`'s ziggurat algorithm.
* **Not ported micro-benchmarks.** Java classes that measure native/Metal kernel internals directly
  (`cpu/NativeCpuBench`, `disk`-specific `GgufMetalBench`, `diffusion/KernelBench` beyond the Rust
  `diffusion_kernel_bench` CPU reference, `vision/AttnBench`, `vision/GemmBench`) are tied to the Java FFM/Vector API
  or Metal dispatch harness; the Rust equivalents are kernel tests / benches in `jllm-cpu` and `jllm-metal`
  (C1–C3, X2), not R1 command-line programs. `vision_dump`/`wan_compare`/`video_compare`/`diffusion_compare` cover the
  numerical media checks instead.
* **Formatting of Java `%.3g`.** `ArchRefCheck` prints numbers with Rust's `{:.3e}` rather than Java's `%.3g` for the
  per-position verbose lines and relative-error columns; the pass/fail thresholds and values are the same, and the
  normal table columns use the same widths and decimal counts as Java. `GgufTokenizerLlamaCpp.show()` escapes a few
  more control/format characters than Java's print. The Rust `diffusion_bench`/`video_bench`/`wan_bench` print
  `heap used 0 MB (Rust)` because there is no JVM heap.
* **Scripts' default modes.** The Java paths of the scripts are untouched (the default without `--rust` still calls
  Maven/Java); only the new `--rust` paths and the `scripts/rust-*.sh` harnesses run without a JVM. `scripts/jvm-memory.sh`
  and the Java native-library build scripts remain Java-only by nature; `scripts/mac-validate.sh --rust` delegates to
  `scripts/mac-validate-rust.sh`.
* **`TierStudy` memory report fields** are read with the same names (`experts.onCpuBytes`, `kv.mode`,
  `kv.hot.capBlocks`, `kv.hot.committedBlocks`, `plan`); if a backend emits a different JSON tree the columns print
  `-`, not an error (as Java's null checks did). `ArchRefCheck` on a Metal library is tested on macOS/emulator when
  available; its `lib` argument only selects an emulator library for the Rust seam (the real shim is linked in on
  macOS).
