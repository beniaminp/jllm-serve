# 16. CPU backend: the dense path

Work package C6a of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md): the dense part of `cpu/CpuBackend.java`, in
`crates/jllm-cpu/src/cpu_backend.rs`. It is the first place where the `Model` / `SlotState` split of docs/30 §30.4 meets
real arithmetic: a Qwen3 GGUF file goes in, token ids come out. The math is in [docs/05](../../docs/05-transformer-math.md)
and the Java backend in [docs/07](../../docs/07-cpu-backend.md) (§7.4 matmul, §7.14 why prefill and decode differ); the
kernels are in [chapter 05](05-cpu-kernels.md), the caches in [chapter 10](10-cpu-kv-cache.md), the model description and
the trait in [chapter 04](04-model-architecture.md) and the GGUF loader in [chapter 08](08-weights-gguf-hub.md). Rules for the
files: [AGENTS.md](../AGENTS.md).

| | | where |
|---|---|---|
| [16.1](#161-in-plain-words) | the idea | |
| [16.2](#162-the-pieces) | the items and the Java they replace | `cpu_backend.rs` |
| [16.3](#163-one-pass-step-by-step) | what a forward pass does, with the Qwen3-0.6B shapes | |
| [16.4](#164-the-model-and-the-slot) | what is shared and what belongs to one conversation | |
| [16.5](#165-what-is-different-from-java-and-why) | the differences | |
| [16.6](#166-speed) | decode tokens per second on Qwen3-0.6B | `examples/greedy.rs` |
| [16.7](#167-how-it-is-checked) | the tests and their oracles, with the numbers | `tests/dense_golden.rs`, `tests/dense_families.rs` |
| [16.8](#168-tolerance-review-c6a-finished) | C6a tolerance review: no ignored tests | |
| [16.9](#169-not-done) | what is left (WP C7; C6b/C5 in chapter 21) | |

---

## 16.1 In plain words

🧸 A language model is a stack of identical steps. Each step looks at the words so far, mixes what it sees, and then passes
every word through a small two-layer network; the last step turns the final word into a score for every word of the
vocabulary, and the best score is the next word. This module is that stack for the CPU, for dense decoders without a mixture of experts or latent
attention: Qwen3, and the families that share its code. It does not decide
anything about a conversation: the engine owns the prompt, the sampling and the queue. The module answers two questions,
"what are the scores after these tokens" and "what do these tokens leave in the cache".

## 16.2 The pieces

| Rust | Java | What it holds |
|---|---|---|
| `CpuOptions` | the constructor arguments of `CpuBackend` | context, rows per pass, threads, KV dtype, int8 activations, deterministic |
| `CpuModel` (`impl Model`) | `CpuBackend` (its weights, pool and rope tables) | `weights: Arc<ModelWeights>`, `pool: Arc<ThreadPool>`, `ropes: Vec<Rope>`; `forward`, `forward_all`, the saved-state methods |
| `CpuSlot` (`impl SlotState`) | the per-backend fields of `CpuBackend` (`kStage`, `x`, `xb`, `q`, `att`, `gateUp`, `hidden`, `mm`, `kv`) | one `KvCache` of all layers, one `CpuMatmul`, the activation rows of `max_batch` tokens |
| `run` | `CpuBackend.run` | the embedding, the layers in order, the logits |
| `layer` | `GqaStep.run`, `DenseGlu.run`, the `LayerPlan` record | attention, the residual add, the gated MLP, the layer scalar |
| `logits` | the tail of `run`, `lmHeadAll` | final norm, LM head (last row or every row), soft-cap |
| `norm_rope`, `add_proj`, `add_bias`, `rmsnorm` | `normRopeHeads`, `addPlain`, `addPostNormed`, `addBias`, `rmsnorm` | the per-head steps and the residual rules |
| `check_supported` | the `Attention` / `Mlp` `switch` of `plan` | refuses non-decoder models (hybrids / Mamba: WP C7) with the Java feature named |

C6b and C5 extended this module with `MoeFfn` / `MoeExperts`, `MlaCpu`, `PagedKv`, the batched passes, embeddings,
custom rope positions, rollback and the saved-state hooks; they are described in [chapter 21](21-cpu-moe-mla-paged.md).

## 16.3 One pass, step by step

📐 The Qwen3-0.6B shapes of this file (`qwen3.*` metadata): 28 layers, width `dim` 1024, 16 query heads and 8 key/value
heads of 128, a gated MLP of 3072, RoPE with theta 1e6 over the whole head, RMSNorm with `eps` from the file, tied
embeddings (the LM head is the embedding matrix), vocabulary 151 936.

For `n` tokens at positions `pos..pos+n` (`n <= max_batch`), `run` does this, with Java's order kept:

1. **Embedding.** Row `tok` of the token-embedding tensor is dequantized into `x[t]`. A Q8_0 block holds 32 values in 34
   bytes, so one row of 1024 values is 32 blocks, 1 088 bytes read per token.
2. **Per layer `l`**, `x` is the residual stream:
   - `xb = rmsnorm(x) * attn_norm`.
   - `q = xb · Wq` (2048 rows), `k = xb · Wk` (1024), `v = xb · Wv` (1024); biases if the family has them.
   - Per head: RMSNorm of `q` and `k` (Qwen3's QK-norm, weights of 128), then the rotary embedding on the first `rotary_dim`
     values. **Worked example**: head dimension 128, `rotary_dim` 128, so 64 pairs (`i`, `i + 64`) with frequency
     `theta^(-2i/128)`; for `i = 0` the frequency is 1. At position 1 the angle is 1 rad, `cos = 0.5403`, `sin = 0.8415`,
     so a pair `(a, b) = (1.0, 0.0)` becomes `(a cos - b sin, b cos + a sin) = (0.5403, 0.8415)`. The table is
     `Rope::new(table, ctx)`, computed once, indexed by `position * 64 + i`.
   - The `n` rows of `k` and `v` go into the cache at `pos..`, then each query attends to the keys of its causal past
     through `KvCache::attention` (grouped-query: 2 query heads share one key head).
   - `x += Wo · attn` (1024 rows of 2048 columns).
   - `xb = rmsnorm(x) * ffn_norm`; `gate_up = xb · Wgu` (6144 rows: the first 3072 are the gate, the rest the up
     projection); `hidden = silu(gate) * up`; `x += Wdown · hidden`.
   - If the layer has a scalar, `x *= scalar` (Gemma 4; 1 for Qwen3).
3. **Logits**, only where asked: `xb = rmsnorm(x_last) * final_norm`, then `logits = Wlm · xb` over the 151 936 rows,
   soft-capped if the model says so (not for Qwen3). `forward_all` does this for every row.

A worked number for the cache, per token: f32 stores `2 (K, V) * 28 layers * 1024 * 4 bytes = 229 376 bytes` (224 KiB), so a
4 096-token conversation takes 896 MiB; q8 takes 1 056 bytes per row instead of 4 096 (about a quarter), q4 and f16 less
again. The activation rows of one slot at `max_batch = 64` take about 4.3 MiB (the gate/up rows are the largest:
64 x 6144 x 4 bytes).

The matmuls are `CpuMatmul` ([chapter 05, §5.6](05-cpu-kernels.md#56-the-matmul)): for one token with int8 activations the
activation is quantized once and each thread takes a range of weight rows; for several tokens without int8 the rows are
dequantized four at a time into thread-local scratch.

## 16.4 The model and the slot

📐 `CpuModel` holds what does not change during a pass: the weights (an `Arc`, so every slot and the engine share one
mapping of the file), the thread pool (one per model, shared by its slots), the rope tables and the state format string.
`CpuSlot` holds what one conversation changes: its `KvCache` (the rows of all 28 layers) and the buffers of a pass. A
`forward` takes `&CpuModel` and `&mut dyn SlotState`; the slot is downcast to `CpuSlot` (`as_any_mut`), which is one
type-id comparison per call.

Two slots of one model are two distinct `&mut` borrows, so `copy_state_from(dst, src, n)` is a plain method on the model:
it copies the first `n` positions of one cache into another (`KvCache::copy_from`, which refuses a different format).

## 16.5 What is different from Java and why

| Java | Rust | Why |
|---|---|---|
| one `CpuBackend` object per slot; `forward(...)` on it | `CpuModel` (shared) and `CpuSlot` (per slot), `Model::forward(&self, slot, ...)` | docs/30 §30.4: the batched passes need two slots borrowed at once |
| `ThreadLocal<float[]>` scratch, `CpuMatmul` per backend | `CpuMatmul` per slot (its own activation quantizer), thread-local scratch in the matmul | the activation buffers of a quantized matmul are per call; the pool is shared |
| `Rope`, `RopeTable`, `InterleavedRope` and `VectorKernels.rope` | the same functions of `jllm-model::rope` and `jllm-cpu::vector` | the port of those classes is already there |
| `lmHeadAll` writes into `float[]` with `stride` | `SegmentLogits::Rows { out, stride }` | the same contract, checked with the slice length |
| `run` throws `IllegalArgumentException` for a bad `n` or `pos` | `Err(Error::invalid(..))` | Rust errors are values; the engine can report them |
| `kv.write(n, channel)` / `loadState` on channels | `Write` / `Read` trait objects | docs/30 §30.3: `WritableByteChannel` becomes `std::io` |
| `DETERMINISTIC` read from a system property | `CpuOptions::deterministic` | the settings crate is not ported yet; the caller decides |
| `ownsPool` closes the pool in `close()` | the pool is an `Arc` and goes when the last slot does | `Drop` replaces `AutoCloseable` |
| MoE, MLA, paged, batched, embeddings, rollback and the state hooks in the same class | implemented in C6b / C5, [chapter 21](21-cpu-moe-mla-paged.md); only hybrids and Mamba remain refused (WP C7) | the dense path stays the baseline the other families share |

Two behaviours are kept on purpose: the rounding order of every float operation as Java writes it (`x += xb + bias` for an
output bias, `x += rmsnorm(proj + bias) * norm` for the post-norm families), and the choice of the last row's logits
(`forward` computes only row `n - 1`, `forward_all` every row, as in Java's `stride == 0` test).

## 16.6 Speed

Machine: 4 vCPUs (Intel Xeon with AVX-512 VNNI), `cargo run --release -p jllm-cpu --example greedy -- <gguf> <ids> --n=64
--threads=4`: a 5-token prompt ("The capital of France is"), 64 generated tokens, the decode time of the last 63 (the first
token comes from the prefill), idle machine, two or three repetitions:

| Qwen3-0.6B Q8_0 (read in place as GGUF blocks, `Q8_0G`) | threads | tokens/s |
|---|---|---|
| int8 activations (the example's default) | 4 | 27.2 - 28.0 |
| int8 activations | 2 | 15.8 |
| f32 activations (the float row dots) | 4 | 11.2 - 11.3 |

The prefill of the 5 prompt tokens took 0.3 - 0.6 s (the first run also pages the file in). Q4_0, Q4_K_M and Q6_K were
run once each on a busy machine (another test binary was using a core): 36, 19 and 12 tokens/s. They are indicative only.
Not profiled yet: the gap between these numbers and the weight-bandwidth bound of [chapter 05, §5.8](05-cpu-kernels.md#58-speed)
(about 600 MB of weights per token; a 50 GB/s pool would read them in about 12 ms, the measured decode takes 36 ms with
int8). The Q8_0 tensors are read as the GGUF block layout (`Q8_0G`), which benchmarks at about half the engine layout's
bandwidth, so part of the gap is the format and not the pass.

## 16.7 How it is checked

`cargo test -p jllm-cpu --test dense_golden` (run with `-- --nocapture` for the errors) and `--test dense_families`.

| Test | What | Oracle | Result |
|---|---|---|---|
| `tiny_*_greedy` (9 files) | 3 prompts each: the 16 greedy ids equal | numpy reference (`fixtures/golden/tiny`) | all 9 pass, all 27 prompts exact |
| `tiny_*_top10` (7 native-format files) | the golden top-10 of the first position: same order, each logit within 1e-3 relative | the same | f16 1.8e-7 to 3.2e-7, bf16 1.8e-7 to 5.4e-7, q4_0 / q4_1 / q5_0 / q5_1 / q8_0 1.3e-7 to 4.3e-7 (max relative error): pass |
| `java_tiny_f32_top10_and_greedy`, `java_tiny_f32_tied_top10_and_greedy` | the F32 files' first-position top-10 and 16 greedy ids against the Java CPU backend fixture (they are requantized to Q8_0 at load, as Java does) | `fixtures/cpu/dense/tiny-qwen3-f32*.java.json` | pass: max relative error 3.84e-7 / 3.50e-7 |
| `qwen3_0_6b_q8_0_f32_activations_greedy` | 3 prompts, 16 greedy ids each, the real file | `fixtures/golden/qwen3-0.6b-q8_0-greedy.json` | pass (skipped when `fixtures/cache` is absent) |
| `qwen3_0_6b_q8_0_f32_activations_top10` | the same top-10 check | the same | pass: max relative error 8.5e-7, 2.1e-6, 2.8e-6 |
| `qwen3_0_6b_q8_0_int8_activations_greedy` | greedy ids with int8 activations | the same | pass: all 48 ids equal |
| `qwen3_0_6b_q8_0_int8_matches_java_int8` | int8 activations top-10 and greedy ids against the Java CPU backend's int8 output | `fixtures/cpu/dense/qwen3-0.6b-q8_0-int8.java.json` | pass on the tiny fixture checks; the real-file branch skips here because `fixtures/cache` is absent |
| `forward_all_rows_match_single_token_passes` | every row of `forward_all` equals a single-token pass of the same position (1e-4 relative) | the single-token path of this module | pass |
| `saved_and_copied_state_continue_identically` | state saved and loaded, and a prefix copied, continue with bit-identical logits; the saved format string is `kv f32 layers=` | this module | pass |
| `refuses_hybrid_and_mamba_models_and_runs_deepseek_moe_mla` | `deepseek-v3` (MLA + MoE) now runs; `qwen35moe`, `qwen3nextmoe` (hybrids) and `mamba` are refused naming WP C7 | the fixtures of `gguf-families` | pass |
| `dense_families_run_and_stay_finite` | `llama`, `llama-fused-qkv`, `glm` (post-norms, interleaved pairs), `mistral3`, `phi3-short` and `phi3-long` (LongRoPE) load, prefill and decode with finite logits | none: no reference here | pass |

The golden tests open the tiny files with the requantize policy `none`, so every weight is read in place. The CPU default
(Q5_1, Q3_K, F16 and BF16 become Q8_0 at load, `jllm-formats::codec::cpu_default`) is what the example and the engine use;
it is not what the per-type tests check.

Java 21 was not run here. The numbers are the numpy reference of `xtask/py` and the golden files made from it.

## 16.8 Tolerance review (C6a finished)

The three logit-tolerance tests that were previously `#[ignore]`d are resolved and no test in `dense_golden.rs` is
ignored:

* **F32 files (`tiny-qwen3-f32`, `tiny-qwen3-f32-tied`)** are requantized to Q8_0 at load in Java and Rust alike
  (`GgufWeights`: "F32 matrices … quantized to Q8_0 in memory"; `GgmlCodec.nativeType(F32)` is null), so the numpy f32
  logits are not their oracle. Their greedy ids remain checked against the numpy golden; their first-position top-10
  logits and greedy ids are checked against the Java CPU backend fixtures `fixtures/cpu/dense/tiny-qwen3-f32*.java.json`
  (`max relative error 3.84e-7` and `3.50e-7`), which is a genuine oracle for a loader that requantizes at load.
* **Q8_0 with int8 activations (`Qwen3-0.6B-Q8_0`)** no longer asserts against the float-activation numpy golden (int8
  activation rounding is not a faithful oracle for float logits); it is checked against the Java CPU backend's own int8
  output (`qwen3_0_6b_q8_0_int8_matches_java_int8`, 1e-4 relative fixture tolerance, and the greedy ids remain checked
  against the shared golden). The real-file branches skip gracefully when `fixtures/cache/models` is not downloaded.

## 16.9 Not done

The dense backend is complete; the hybrid / Mamba families are implemented in chapter 35
(`HybridCpuBackend`, `MambaCpuBackend`, `Qwen3NextCpuBackend` and MTP on the C7 tiny fixtures), while their Metal
backends remain X4. C6b and C5 are described in [chapter 21](21-cpu-moe-mla-paged.md), including the real-backend
loader/engine/HTTP checks and what the synthetic special-family tests do not verify. Dense families other than Qwen3
still have no numerical oracle here: `llama`, `glm`, `mistral3` and `phi3` run and give finite logits, and
`deepseek-v3.gguf` runs MLA + MoE prefill, but their numbers are not compared with an independent reference in this
checkout. No large checkpoints (`fixtures/cache/models`) were available here, and the 24 h soak was not run.
