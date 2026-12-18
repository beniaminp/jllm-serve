# 21. CPU backend: MoE, MLA, paged KV and sparse attention

Work packages **C6b** and **C5** of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md): the rest of
`cpu/CpuBackend.java`, `cpu/MoeExperts.java` and `cpu/MlaCpu.java`, and `cpu/PagedKv.java`, `cpu/PagedKernels.java` with
`model/KvSparse.java`'s sparse decode attention. It builds on the dense backend of [chapter 16](16-cpu-backend.md), the
flat caches and `CpuKvStorage` of [chapter 10](10-cpu-kv-cache.md), the pool and block store of [chapter 09](09-kv-pool.md)
and the architecture / weight records of [chapter 04](04-model-architecture.md). The Java math is in
[docs/07](../../docs/07-cpu-backend.md), [docs/24](../../docs/24-paged-kv.md) and [docs/27](../../docs/27-sparse-attention.md).
Rules for the files: [AGENTS.md](../AGENTS.md).

| | | where |
|---|---|---|
| [21.1](#211-in-plain-words) | the idea | |
| [21.2](#212-the-pieces) | modules and the Java class each one replaces | `src/kv/{paged,paged_kernels,sparse}.rs`, `src/{moe,mla}.rs`, `cpu_backend.rs` |
| [21.3](#213-data-layouts-and-formulas) | blocks, summaries, experts, latent rows, with worked numbers | |
| [21.4](#214-the-batched-and-replay-passes) | `forward_batch` / `forward_mixed`, rollback, saved state, greedy pipe | `cpu_backend.rs` |
| [21.5](#215-what-is-different-from-java-and-why) | differences and their reasons | |
| [21.6](#216-how-it-is-checked) | the cargo tests, oracles and numbers | `tests/paged_kv.rs`, `tests/c6b.rs`, `tests/dense_*` |
| [21.7](#217-what-is-left-and-uncertain) | what is not done and what is open | |

---

## 21.1 In plain words

🧸 Three additions, one library shelf:

* **Paged KV (C5)** — a conversation's notes are no longer one long private notebook. A shared **library** holds fixed-size
  boxes (blocks) of 16 positions; each conversation keeps a small **table** saying which box holds which part of its
  history. Two conversations with the same prompt point at the same boxes (copy on write only when one writes into a
  shared box), and a box can move to disk when the shelf is full. The attention reads rows straight out of the boxes by
  lookup, exactly as if they were one notebook.
* **Mixture of experts and MLA (C6b)** — instead of always running the same dense MLP, a **receptionist** (router) picks the
  top few **specialist** networks for each token and weights their answers; DeepSeek's MLA packs every token's keys and
  values into one small **suitcase** row (`c | k_pe`), and multiplies the suitcases' contents back into per-head values
  after the softmax instead of storing them expanded.
* **Sparse decode (C5/C6b)** — when a conversation gets long, each box also keeps a tiny **index card**: the minimum and
  maximum of every key channel inside it. A query compares the card with its own vector to get a cheap upper bound
  (`q · k ≤ Σ max(q_i lo_i, q_i hi_i)`) and opens only the best boxes, the first (sink) ones and the newest (window)
  ones. The answer is the exact attention over those chosen keys, not an approximation of their values.

## 21.2 The pieces

| Rust | Java | What it holds |
|---|---|---|
| `kv/paged.rs` (`PagedKv`) | `PagedKv` (extending `KvCache`, implementing `KvCache.RowCodec`) | block table `PagedSequence`, storage `Arc<dyn KvStorage>` (a `CpuKvStorage`), geometry, direct-decode flag, decode scores, optional selected-block record |
| `kv/paged_kernels.rs` | `PagedKernels` and `PagedKv`'s direct score / accumulate kernels | `score_block`, `accumulate_block`, `gather_keys`, `gather_values`: FMA chains in the flat kernel's exact order |
| `kv/sparse.rs` | `PagedKv.attentionSparseRows`, `sparseHead`, `blockBound` | per-head upper bounds, `jllm_kv::summary::top`, exact attention over the selected blocks (gather keys / values) |
| `moe.rs` (`MoeScratch`, `activate`, `token`, `batched`, `route`, `moe_layer`) | `CpuBackend.MoeFfn`, `MoeExperts`, `DeepSeekRouter` | per-slot expert scratch, the three routers (softmax, top-logits, DeepSeek), expert matmul and combine |
| `mla.rs` (`MlaTables`, `MlaCache`, `run_layer`) | `MlaCpu` | absorbed `W_kb_k^T` / `W_kb_v` tables per layer, the latent cache (f32 / f16 / q8), score / softmax / value kernels |
| `cpu_backend.rs` (`CpuModel`, `CpuSlot`, `KvSlot`) | the rest of `CpuBackend` | paged pool construction (`new_kv_pool`, `new_kv_pool_with_tier`), per-layer caches (Gemma 4 head shapes), batched and mixed passes, embeddings / deepstack / bidirectional, custom rope positions, rollback, snapshots, readers, greedy pipe |
| `jllm_kv::PagedSequence` / `KvPool`, `CpuKvStorage: KvStorage` | `KvSequence` / `KvPool`, `CpuKvStorage` | the block tree, refcounts, copy on write, spill and tiers; from C4/K1, wired here through `KvRows` and `KvStorage::as_any` |

`KvSlot` is the slot's cache enum: `Flat(KvCache)`, `Paged(PagedKv)`, `PerLayer(Vec<KvCache>)` (Gemma 4's differing full /
sliding head shapes) and `Mla(MlaCache)`. `CpuModel::new_with_pool` builds the matching slot; `CpuModel::new_kv_pool`
returns `None` for non-uniform shapes, MLA and q4, as Java's `newKvPool` returns `null`. `KvSeq` methods reach the engine
through `SlotState::kv_sequence` / `kv_sequence_mut`, so prefix adoption and publishing need no backend-specific API.

## 21.3 Data layouts and formulas

### 21.3.1 Paged blocks (`CpuKvStorage`)

📐 A slab holds up to `1024` blocks or `16 MiB` (whichever is smaller), each block `B` positions of every layer (Java
`CpuKvStorage`):

```text
slab:  [block][layer][K region | V region | key summary]
f32 K: f32 [kv_heads][head_dim][B]      V: f32 [B][kv_dim]
f16 K: u16 [kv_head][head_dim][B]       V: u16 [B][kv_dim]        (plain halves, not packed ints)
q8  K: i8  [kv_head][head_dim][B]       V: i8  [B][kv_dim]
       + f32 K scales [kv_head][B]      + f32 V scales [B][kv_heads]
summary: u32 [kv_head][2][pairs], pairs = ceil(head_dim / 2)
```

⚠️ Rust keeps f16 as `u16` values and widens with `half_fast`, the same bit-exact shift / mask arithmetic as
`F16.lowHalf / highHalf`; the file format is always natural element order. Sizes: for a 2-layer model, 4 kv heads x 64,
`B = 16`, f32: K = `4 * 64 * 16 * 4 = 16 384` B, V = `16 * 256 * 4 = 16 384` B, layer 32 KiB, block 64 KiB; with summaries
`4 * 2 * 32 * 4 = 1 024` B extra per layer (32 768 + 2 048 B per block). A Qwen3-0.6B-style layer (8 heads x 128,
`kv_dim = 1024`, `B = 16`) has K 65 536 B and V 65 536 B in f32; q8 has K `16 384 + 8*16*4 = 16 896` B and V `16 384 + 8*16*4 = 16 896` B (plus 64-byte region padding).

`PagedKv` implements `KvRows` for the shared tiled and decode kernels: `expand_keys` copies runs of `B` keys into the
transposed `[head_dim][32]` scratch, `expand_values` copies V rows, `expand` reads a single row through `CpuKvStorage`.
For a decode step (`n == 1`, vectorized, no sinks / chunk) `attention_decode_direct` reads the block memory in place:
the scores of a block are `acc = fma(k[i], q[i], acc)` for `i` ascending, times `scale`; the output adds V rows in
ascending key order; softmax runs over `block_scores[first .. len]`. Both paths produce the same bit chains as the flat
cache. `write` / `read_prefix` emit and consume the canonical rows of chapter 10, so a paged cache and a flat cache have
identical saved bytes and can load each other's files.

Worked example of a rewind: a sequence published positions `0..150` in 16-position blocks. Another sequence adopts the
nine full blocks `0..143` (`9 * 16 = 144` tokens); the tail `144..149` is written into its own last block. If the first
sequence later rewrites positions `70..99`, `begin_write(70, 30)` finds logical block `4` shared, copies its 16 rows
(and summary) to a private block, and writes there; the second sequence still reads the old block. Prefix copy
(`share_from`) pins the source blocks and makes the destination sequence share them; the pool's reference counts and
copy-on-write counters (`copies_on_write`) expose this in `KvPool::stats()`.

### 21.3.2 Sparse block attention

📐 With `KvSparse` enabled, a store updates the touched blocks' summaries from their valid rows (also after a rewind):
over each block, each kv head and each key channel `i`, `lo[g][i] = min key_value`, `hi[g][i] = max key_value`, stored as
f16 halves rounded outwards (`down(lo)`, `up(hi)`), packed two channels per `u32` (low half = even channel, high half =
odd channel), first all minima then all maxima for the head. A query head group's bound for a candidate block is

```text
bound(block) = Σ_pairs max(q_even * lo_even, q_even * hi_even)
             + max(q_odd  * lo_odd,  q_odd  * hi_odd)
```

computed per pair in 8-lane accumulators (Rust's fixed lane model) with the scalar tail adding even then odd. The forced
sets are `sink = ceil(sink_tokens / B)` leading blocks and `window = max(1, ceil(window_tokens / B))` trailing blocks;
the candidates are the blocks in between. `summary::top` ranks `(score, block)` by float order, ties to the lower block,
and returns the selected block numbers ascending. The exact attention then scores `sink + blocks + window` blocks as one
contiguous, ascending key array (the last block truncated at `p % B + 1`), applies soft cap / softmax and accumulates V
rows in ascending key order.

Worked example (`blocks = 6`, `sink_tokens = 16`, `window_tokens = 32`, `B = 16`): `sink = 1`, `window = 2`, budget
`1 + 2 + 6 = 9` blocks. At position `p = 805` (block 50), candidates are blocks `1..47` (`m = 47`); suppose the six chosen
are `{3, 7, 12, 20, 33, 44}`. The selection is `[0, 3, 7, 12, 20, 33, 44, 48, 49]`, `keys = 8 * 16 + (805 % 16 + 1) = 134`.
For channel pair `(q = 2, q = -0.5)` with `lo = (-1, 0)`, `hi = (1, 2)`: `max(-2, 2) = 2` and `max(0, -1) = 0`, bound
contribution `2`. `summary::top` over bounds `[0.1, 0.9, 0.5, 0.9, -1.0, 0.7]` returns blocks `[11, 13, 15]` for
`base = 10, k = 3`.

Sparse runs only for layers `>= dense_layers`, `window == 0`, `n < MAX_ROWS` (`16`), vectorized geometry, and only when
the context exceeds the budget; chunks are prefill and always dense. `record_sparse_selection` / `last_sparse_selection`
(the Java `recordSelection` / `lastSelection` hooks) expose the selected blocks of the last sparse row for studies and
tests.

### 21.3.3 Mixture of experts

📐 A dense MLP is `x += down(act(gate(x)) * up(x))`. A MoE layer routes each token to its `top_k` experts:

```text
logits[i] = router[i] · x_b                            (for i < experts)
route weights:  softmax -> top-k probabilities        (Router::Softmax, optional norm_top_k)
                top-k raw (+ bias) -> softmax or sigmoid  (Router::TopLogits: gpt-oss / Llama 4)
                DeepSeek: sigmoid (V3) or softmax (V2), groups, noaux_tc bias, routed_scale
x += Σ_k w_k * expert_{e_k}(x_b)                        (+ shared dense SwiGLU when present)
```

The per-expert activation is plain `silu(g) * u` (`expert.hidden = act(gate) * up`), or for gpt-oss / Llama 4
(`ExpertSpec::special()`):

* gate/up biases are added first if present;
* `weight_input` (Llama 4) multiplies `g` and `u` by the routing weight before activation;
* clamped SwiGLU (gpt-oss): `g = min(g, limit)`, `u = clamp(u, -limit, limit)`,
  `hidden = (u + 1) * g / (1 + exp(-alpha * g))`;
* `down_bias` is added to the expert's down output.

Worked example of the clamped activation (`limit = 7`, `alpha = 1.702`, bias `[0.5, -0.5, 0.25, 0.75]`, gate/up row
`[8, -2, 0, 10]`): channel 0 has `g = min(8.5, 7) = 7`, `u = clamp(10.75, -7, 7) = 7`;
`(u + 1) * g / (1 + e^{-alpha g}) = 8 * 7 / (1 + e^{-11.914}) = 56 / (1 + 6.70e-6) ≈ 55.999625`.
Llama 4's `weight_input`: routing weight 2, `gate = 1, up = 1`: `g = 2, u = 2`, `silu(2) * 2 = (2 / (1 + e^{-2})) * 2
≈ 3.523188`.

Scratch: `MoeScratch` holds `max_batch * max_top_k` slot rows (`gate_up [slots][2 * max_moe_dim]`, `hidden [slots][moe_dim]`,
`down [slots][dim]`, `assign`, `route_weight`, `expert_start`, `expert_fill`, `used_experts`, `slot_order`, and per-layer
router buffers `logits`, `work`, `idx`, `weight` — the Rust replacement for Java's per-thread `DsBuf`). A chunk of `n > 1`
non-deterministic tokens is grouped by expert with a counting sort, then `batched` calls `expert_matmul`: each expert's
rows are processed in groups of four (`dequant_row` once, then `dot4x4` on four slots at a time, `dot4` on a single slot
and `dot_row` for the remainder), matching Java's `expertMatmul` lane-for-lane. Single tokens (and deterministic passes)
use `token`: the quantized/int8 or float `dot_range` per expert slot, `silu_mul` / `activate`, then the combine
`x += Σ_k route_weight * (down_k + down_bias_k)` in slot order (or weight on the input for Llama 4).

### 21.3.4 DeepSeek MLA

📐 Per token, `MlaCpu` computes the query (`q_proj(x)` or `q_b(rmsnorm(q_a(x)))`), the latent `c = rmsnorm(kv_a(x))`
(`kv_lora_rank` values, RMS norm with `kv_a_layernorm`) and the shared rotary key `k_pe = k_pe_proj(x)` (`rope` values).
Each head has `[q_nope | q_pe]` (`nope` + `rope` = 32 + 32 = 64 in the tiny fixture). The cache stores one latent row
per token and layer:

```text
row_s = [c_0 .. c_{kv_lora-1} | rope(k_pe_0 .. k_pe_{rope-1})]        (aw = kv_lora + rope = 96 here)
score_h(s) = (W_kb_k[h]^T q_nope_h) · c_s + rope(q_pe_h) · rope(k_pe_s)
out_h      = W_kb_v[h] (Σ_s softmax(score_h(s)) * c_s)
```

The precomputed absorbed tables are `wk_t[l] = kv_b_keys(m, true)` (`[heads][kv_lora][nope]`, transposed per head) and
`wv[l] = kv_b_values(m, false)` (`[heads][v][kv_lora]`). Cache row size: tiny DeepSeek fixture `heads = 4, kv_lora = 64,
rope = 32, nope = 32, v = 32`: `aw = 96` floats = 384 B f32, 192 B f16, 96 B q8 + 4 B scale; expanded KV would be
`4 * (32 + 32 + 32) = 384` floats = 1 536 B f32, so 4x smaller. DeepSeek-V3 (`128 heads, kv_lora 512, rope 64,
nope 128, v 128`): 576 floats = 2 304 B vs `128 * 320 = 40 960` floats = 163 840 B, 71x smaller. f16 stores halves via
`f32_to_f16`; q8 uses one `scale = max|row| / 127` for the whole row (`KvDtype::q8_scale`), with `KvDtype::q8`
round-to-even, and is **not saved** (`format()` returns `None`, `state_format()` is `None`; Java behaves the same).

Worked numeric example (`nope = 2, kv_lora = 3, v = 2`): `W_kb_k = [[1, 2, 3], [0, 1, -1]]`, `q_nope = [2, -1]`:
`q_abs[0] = 1*2 + 0*(-1) = 2`, `q_abs[1] = 2*2 + 1*(-1) = 3`, `q_abs[2] = 3*2 + (-1)*(-1) = 7`, so `q_abs = [2, 3, 7]`.
With a single key latent `c = [1, 0, 2]`, score `= 2*1 + 3*0 + 7*2 = 16` (times `scale = (nope + rope)^-0.5`). If softmax
weight on that key is 0.5 and `W_kb_v = [[1, 0, 1], [0, 2, 0]]`, the weighted latent sum is
`0.5 * [1, 0, 2] = [0.5, 0, 1]` and `out = [0.5 + 1, 0] = [1.5, 0]`.

The attention tiles `(tile of tokens, head range)` and computes scores with `vector::dot(q_abs, row) * scale`, softmax
per `(token, head)` (`vector::softmax_exp_with`), weighted latent sums with `vector::axpy` in ascending `s` order, then
`W_kb_v` dots per head; Rust runs one task per layer sequentially, with the same per-element order as Java's parallel
tasks. RoPE is the interleaved rotation of `[q_pe | k_pe]` (`rotate_interleaved`), and the QKV projections go through the
slot's `CpuMatmul` (int8 activations when enabled), exactly like Java's `b.matmul`.

### 21.3.5 Special grouped-query attention

📐 `gqa_step` covers the GQA variations Java supports: per-layer `head_dim`, `kv_heads`, `out_dim` (Gemma 4's full layers
use `global_head_dim` 512 / one kv head while sliding layers use 256 / 8 in the real models; the tiny fixture uses 64/1
and 32/2); `k_eq_v` (Gemma 4: no `v_proj`, `v = k` then optional `v_proj.bias` skipped when absent); `v_norm`
(parameterless RMS norm of every value head, weights of ones, before the cache); `temp_floor > 0` (Llama 4: multiply
each query row by `temp_factor(pos + t) = 1 + ln(max(1, floor((p + 1) / temp_floor))) * temp_scale`, computed in f64
then cast to f32 as Java); `chunk` (Llama 4: query at `p` sees keys from `max(window_start, p / chunk * chunk)`,
enforced in `AttnOpts::first_key` and the attention kernels); `sinks` (gpt-oss: a learned logit per query head joins the
softmax as an extra key with zero value); `softcap` (`tanh(score / cap) * cap`, and final `final_softcap` on logits);
and Gemma 4's per-layer `layer_scalar` multiplying the residual stream after attention and after the MLP. The per-layer
shapes are loaded into `KvSlot::PerLayer`, one flat `KvCache` per layer; paging and batched passes are refused for them,
while MLA has `KvSlot::Mla` and refuses paging / batching the same way.

## 21.4 The batched and replay passes

📐 `forward_batch(rows)` takes one token per row, each row belonging to a distinct `CpuSlot` of the same `CpuModel`
(weights identity by `Arc` pointer; slots must be flat or paged, no custom rope positions, `pos < ctx`). All projections,
residual adds, MLP / MoE and the LM head run over the `n` rows at once with the shared `BatchState` under a mutex
(Java's lender fields); rotary, value norm, temperature, cache store and attention run per row in its own slot's cache
(`opts` with chunk / sinks). Paged rows call `begin_write(pos, 1)` before any kernel. Returns `Ok(false)` when the model
is MLA / per-layer or a row is invalid, so the engine can fall back.

`forward_mixed(segments)` takes `m` multi-token segments so each segment is one conversation's chunk at its own `pos`;
it requires all segments' caches to be the same kind (all flat or all paged), distinct slots, `rows = Σ lengths <=
max_batch`, no custom rope positions. Projections, residual, feed-forward and LM head run once over all rows while each
segment runs rotary (with `norm_rope` of its `cnt` rows), cache store, attention (Java's 8-argument overload: window,
scale, softcap — no sinks / chunk / temperature, as Java's `runSegments` does), and `begin_write(pos, cnt)` before
kernels. Only rows whose logits are requested (`Last` or `Rows`) go through the final norm and LM head; `Rows` with
`stride > 0` writes every row, `stride == 0` / `Last` writes the last row only. `selected = Σ (stride > 0 ? n : logits
present ? 1 : 0)`.

`forward_embeds(slot, embeds, n, pos, deepstack, logits)` writes the given `[n][dim]` rows directly into `x` (no
embedding lookup, no `embed_scale`, as Java: image embeddings are used as they are) and adds `deepstack[l]` (Qwen3-VL's
per-layer picture features) after layer `l`'s MLP and layer scalar. `forward_embeds_bidirectional` stores all `n` rows
and, for `n > 1`, runs each row's query as a decode step at `pos + n - 1`, so every row sees all rows (and window/chunk/
sink rules of the attention, as Java). `forward_embeds` is supported for every `CpuModel`; `supports_embeds` and
`supports_bidirectional_span` return true.

`set_rope_positions(from, Some(&RopePositions))` refills every rope table of the slot from `from` with the custom
positions and remembers the earliest custom row (`rope_custom_from`), which makes `forward_batch` / `forward_mixed`
return `false` until `set_rope_positions(from, None)` clears it; a paged slot sets `shareable(false)` while custom
positions are active. `RopePositions` is the M-RoPE record of chapter 04; `refill` recomputes `cos/sin` from
`RopePositions::position(slot, pair)` (`tail_shift` for positions past the known rows).

`checkpoint_state` arms the slot; the next forward pass records its start position; `rollback_state(slot, keep)` drops
everything after `pos + keep` for a paged slot (`PagedSequence::truncate`) and otherwise only forgets the armed
checkpoint, because flat / MLA caches are overwritten on the next pass. `greedy_pipe` returns a `CpuGreedyPipe` that
runs one-token steps into the slot, caches `pending` argmax results, yields them in order, and drains unread steps;
each piped step is bit-identical to a plain decode step. `state_format` / `save_state` / `load_state` /
`load_state_prefix` cover flat, paged (blocks written row by row through `PagedKv::write` / `read_prefix`, merging
sparse summaries as rows arrive), and f32 / f16 MLA; q8 MLA and per-layer shapes have no state format, as Java.
`can_save_while_serving` is true iff `state_format().is_some()`. `snapshot_state` exists for paged slots: it retains the
first `ceil(n / B)` blocks of the sequence via `PagedSequence::snapshot` and wraps a `PagedKv` view; the snapshot keeps
its bytes intact while the slot writes later positions. `state_reader` returns a detached `KvCache::clone_cache` (or
`MlaCache::clone`) for flat / MLA slots and a block snapshot for paged slots; another thread can call `write(n, out)`
while the slot serves positions `>= n`. `copy_state_from` checks same weights, matching state-format string and cache
kind: paged→paged shares blocks through `share_from`, flat→flat uses `KvCache::copy_from`, MLA→MLA uses
`MlaCache::copy_from` (both reject a format or context mismatch).

## 21.5 What is different from Java and why

| Java | Rust | Why |
|---|---|---|
| `CpuBackend` owns one slot and its `kv`/`seq`/`mla`/`kvs` fields | `CpuModel` (weights, pool, rope tables, batch scratch) and `CpuSlot` (cache, matmul, activations, rope copy, rollback) | docs/30 §30.4: `Model` / `SlotState` split; two slots can be borrowed together in batched and mixed passes |
| `MoeFfn` / `MoeExperts` per-thread `DsBuf` and `ThreadLocal` scratch | `MoeScratch` per slot and in `BatchState`; `MoeScratch` also holds the per-layer router buffers | no thread-locals to leak across slots; routing is deterministic per token, so sequential and parallel token loops agree bit for bit |
| Java's `MoeFfn.run` / `MoeExperts.batched` and `MlaCpu` parallelize over experts / tiles | Rust currently runs the per-expert and MLA loops sequentially (the matmul kernel itself still uses the thread pool) | simpler first port with the same per-element operation order; performance parity is C8 (numbers below are not speed claims) |
| Java `VectorKernels` lane count is the CPU's `FL` (4 on NEON, 8 on AVX2) | `vector.rs` fixes 8 lanes everywhere (`lane_sum8`) | bit-stable across machines and JIT tiers; matches Java on 8-float-lane CPUs; on 4-lane Java a sparse bound can round differently in the last bit and, on an exact tie, select a different block (documented, open) |
| Java `CpuKvStorage` f16 packs two halves per `int`; `PagedKv` widens with `F16.lowHalf/highHalf` | plain `u16` halves + `half_fast` | same exact widening, simpler layout; saved bytes are natural order in both |
| Java `PagedKv` direct decode is f32-oriented (the same code handles f16/q8 with scalar widening) | `attention_decode_direct` handles f32 / f16 / q8 in place and skips itself for sinks / chunk, falling back to the gather decode or tiled path | preserves the special GQA rules (chunk starts, sinks) rather than reproducing the direct path's omission of them |
| Java `PagedKv.attention(..., window, scale, softcap)` and `(... chunk, sinks)` overloads | `AttnOpts` (window, scale, softcap, chunk, sinks) passed explicitly | no mutable fields on the cache; the same option set reaches flat and paged kernels through `KvRows` |
| Java `-Djllm.cpu.pagedGather=true`, `jllm.cpu.paged*` properties | `JLLM_CPU_PAGED_GATHER=true`; `KvSparse::set` / `get` process-global; paged direct default on block multiples of 16 | Rust configuration comes from options / variables, not JVM system properties |
| Java `PagedKv.Q4` unsupported (`IllegalArgumentException`) | `CpuKvStorage::with_options` returns `Err(Error::invalid("the paged CPU cache has no q4 blocks yet"))` | same refusal as Java's `PagedKvTest` (paged q4 is not implemented) |
| Java `Backend.skipState` channel seek | `jllm_model::backend::skip_state` (dyn Read) for streams; `KvCache::read_prefix_seekable` for files | `std::io::Read` / `Seek` replace `ReadableByteChannel` |
| Java `close()` on pool / snapshot / sequence | `Drop` for sequences, pools, snapshots | Rust ownership |
| Java `CpuBackend` static `configureBatchInt8Rows`, `slabCounts`, `recordSparseSelection`, `lastSparseSelection` | `CpuModel::configure_batch_int8_rows`, `CpuModel::slab_counts`, `record_sparse_selection(slot)`, `last_sparse_selection(slot)` | methods take the slot where Java's backend *was* the slot |
| Java `CpuBackend.int8Activations("auto")` / `batchRows("auto")` timing probes | not ported; explicit `true` / `false` and numeric `configure_batch_int8_rows` work; defaults stay `int8=false`, `few_rows=3` | no timing probe in the CPU crate yet; see §21.7 |

## 21.6 How it is checked

`cargo test -p jllm-cpu` runs all of the following; the new files are `tests/paged_kv.rs` and `tests/c6b.rs`. Large
fixtures (`fixtures/cache/`) are skipped with a message when absent, as in the rest of the port.

| Test file / test | What | Oracle | Result |
|---|---|---|---|
| `tests/paged_kv.rs::paged_matches_flat_and_saved_bytes_for_every_type_shape_and_kernel` | every combination in the test: f32 / f16 / q8, head dimensions 32 / 64 / 128, kv-heads x group shapes `(2,1) (2,2) (8,2) (1,4) (16,2)`, block 16 / 32 / 64, windows 0 / 50, soft caps 0 / 30, repeated calls, a rewind, then `write` bytes equal and a saved flat cache loaded into a paged one attends identically; plus rotated q8 | flat `KvCache` kernels, bit for bit (`to_bits`) | pass |
| `tests/paged_kv.rs::paged_sharing_adoption_forks_and_rewinds` | f32 / f16 / q8: publish 150 rows, second sequence adopts 144 (9 blocks), tail and next token equal flat; fork shares 70 tokens and copies on write; a rewind in the first sequence leaves the second undisturbed; pool stats | flat `KvCache` + `KvPool` | pass |
| `tests/paged_kv.rs::paged_chunk_sinks_and_non_vectorized_paths_match_flat` | chunked attention (chunk 8) + sinks + soft cap on `n = 1` / `n = 8`, with one kv head and 4 threads (gather decode path) and a non-vectorized `head_dim = 20` | flat `KvCache`, bit for bit | pass |
| `tests/paged_kv.rs::sparse_selection_and_attention_match_the_reference` | f32 / f16 / q8, head dimensions 64 / 128, group shapes, blocks 16 / 32, soft caps 0 / 30 and rotated q8; checks summary minima/maxima against stored keys, selection = sinks + 6 + window, and the output against a float64 attention over exactly the selected keys (worst observed < 2e-4) | independent float64 sparse reference + stored summaries | pass |
| `tests/paged_kv.rs::sparse_saved_cache_restores_and_continues_with_the_same_selection` | save an f16 sparse cache (300 positions, above the 9-block budget), restore into a fresh paged cache row by row, compare the selected blocks and the next token's output bit for bit | the saved cache | pass |
| `tests/c6b.rs::synthetic_special_families_run_and_agree_across_paths` | in-memory models built from the `tiny-gptoss`, `tiny-llama4`, `tiny-gemma4`, `tiny-gemma3`, `tiny-qwen3moe`, `tiny-qwen2`, `tiny-llama`, `tiny-glm4`, `tiny-deepseek_v3`, `tiny-gemma2` configs: finite logits; prefill 16 vs cut into 4-token chunks within 1e-2 of the logit scale; deterministic mode; int8 activations vs float within 5% of the scale; `forward_batch` verdict = uniform GQA and logits within 1e-2; `forward_mixed` verdict and (for plain models) logits within 1e-2 | same model, alternate call shapes | pass |
| `tests/c6b.rs::embeddings_deepstack_custom_rope_rollback_greedy_pipe_and_state` | token vs embedding forward bit-equal; zero deepstack bit-equal, non-zero changes hidden state; custom `RopePositions` rejected in batch mode and cleared; verification pass + `rollback_state(keep=1)` bit-equal to plain prefix; greedy pipe equals plain greedy; save/load, prefix load, copy, and detached `state_reader` continue bit-identically | itself | pass |
| `tests/c6b.rs::paged_backend_through_cpu_model_matches_flat` | `CpuModel::new_paged` vs flat through `Model`: 48 rows with chunked prefill, 1-token decode, rewinds and `forward_all`, bit-equal logits; equal saved bytes; paged snapshot; a flat saved cache loaded into a paged slot continues identically and the snapshot survives further writes | flat `CpuModel` | pass |
| `tests/paged_kv.rs::sparse_attention_through_cpu_model_new_with_pool` | `SparseKvTest` through `CpuModel::new_kv_pool` / `CpuModel::new_with_pool`: 80-token prompt above a 3-block sparse budget, one selection per kv head = sink block 0 + chosen block + latest window block, finite deterministic decode, repeat bit-identical | itself and `KvSparse` selection | pass |
| `tests/paged_kv.rs::tiered_cpu_pool_through_cpu_model_matches_flat` | tiered CPU pool through `CpuModel::new_kv_pool_with_tier` / `CpuModel::new_with_pool`: 48 tokens with a 1-byte hot budget maps cold slabs (`slab_counts` cold > 0) and equals flat bit for bit | flat `CpuModel` | pass |
| `tests/c6b.rs::paged_model_sharing_adoption_forks_and_rewind` | two slots of one `CpuModel` through `SlotState::kv_sequence`: adoption `(32, 32)`, fork at 21 `(21, 21)` with copy on write, rewind, all bit-equal to the flat model | flat `CpuModel` | pass |
| `tests/c6b.rs::mixed_pass_checks_on_tiny_qwen3` | `MixedPassChecks` style: three conversations with the 8-step script (prefills, 18-token final chunk, decode steps, a 3-row `Rows` verification chunk) alone vs in `forward_mixed`, flat and paged, plus the alternate prefill cut; argmax equal, max logit difference **3.33786e-6** (bound `1e-4 * scale + 1e-5 = 1.5437935e-3`), 3 / 25 rows bit-identical, alternate cut within **2.861023e-6** | alone sequential runs | pass |
| `tests/c6b.rs::deepseek_gguf_fixture_runs_with_all_paths` | the tiny `deepseek-v3.gguf` fixture (MLA + MoE, 4 layers): f32 / f16 / q8 caches finite, deterministic mode, MLA refuses `forward_mixed`; f32 vs f16 diff **3.2422066e-2** and vs q8 **2.5078983** on logits of scale **1.7482937e1**; MLA f32 save/load, copy, state_reader; q8 has no state format; `new_kv_pool` returns `None`; greedy pipe equals plain decode | itself + relative cache tolerance (2% f16, 20% q8) | pass |
| `tests/c6b.rs::deepseek_ref_if_a_model_with_reference_logits_is_present` | `DeepSeekRef.java` port: any model directory from `JLLM_DEEPSEEK_REF_DIRS` or `fixtures/cache/models` with `ref-logits.json` gets the 12-token ArchSmoke prompt through `CpuModel` and must be within 2e-3 relative of the float64 reference | independent `scripts/deepseek-ref.py` fixture | **skipped**: no `ref-logits.json` in this checkout |
| `tests/c6b.rs::special_math_helpers` | clamped gpt-oss activation against hand-computed values, Llama 4 weight-on-input, skipped slot zeros | hand calculation | pass |
| `tests/dense_golden.rs` | 25 tests, 0 ignored: tiny f16 / bf16 / q8_0 / q4_0 / q4_1 / q5_0 / q5_1 top-10 (1e-3 relative) and greedy ids (exact); f32 and f32-tied greedy ids against numpy and top-10 + greedy against the Java CPU backend fixture (`max relative error 1.9e-7 .. 3.84e-7`); real Qwen3-0.6B tests skipped when `fixtures/cache/models` is absent | numpy goldens and `fixtures/cpu/dense/*.java.json` | 25 passed |
| `tests/dense_families.rs` | `deepseek-v3.gguf` now runs a MoE + MLA prefill with finite logits; `llama`, `llama-fused-qkv`, `glm`, `mistral3`, `phi3-short`, `phi3-long` run; `qwen35moe`, `qwen3nextmoe`, `mamba` still refused naming WP C7 | fixtures of `golden/gguf-families` | 2 passed |

Full-suite command counts (`cargo test -p jllm-cpu` in this environment, debug build): **107 passed, 0 failed, 1 ignored**
— lib 23, `c6b` 8, `c7` 13, `dense_families` 2, `dense_golden` 25, `int8_levels` 6, `java_parity` 4, `kv_cache` 8 (+ the
pre-existing memory-heavy `long_context_a_million_positions` ignored), `kv_java` 6, `matmul` 4, `paged_kv` 7. The
paged suite takes about 30 s in debug (the large shape matrix); everything else is well under a second.

The E3/E5/C5/C6b end-to-end checks through the real loader, engine and HTTP console/API live in
`jllm-engine/tests/real_backend.rs` (11 tests), `jllm-server/tests/real_api.rs` (1) and
`jllm-server/tests/console.rs::weighted_kv_cache_real_model_list_page_memory_unload` (paged + mixed slots, sparse
decode, tiered pool, `/api/memory`, completions with shared-prefix cache hits and unload); they load the committed
`fixtures/golden/gguf-families/llama.gguf` through `ModelLoader` on the real `CpuModel`.

Other checks run: `cargo build --workspace` (pass), `cargo clippy -p jllm-cpu --all-targets` (0 warnings),
`cargo test -p jllm-kv` (42 passed: 21 lib + 1 java_golden + 6 java_trace + 8 pool + 6 tier), `cargo test -p jllm-engine`
(all its existing mock / Java parity tests pass, including paged save snapshots and shared-prefix slots).

## 21.7 What is left and uncertain

* **Qwen3-Next / Qwen3.5 hybrids and Mamba (C7)** are selected through the `CpuModel` enum facade (chapter 35) rather
  than through the dense `CpuSlot`; Qwen3-Next MTP is implemented there (`MtpFeeder`, chunked draft and rollback).
* **`PagedEngineTest`**: its loader/engine/HTTP checks now run on the committed tiny `llama.gguf` through the real
  CPU backend in `jllm-engine/tests/real_backend.rs` (flat vs paged f32/f16/q8 logits and greedy tokens, shared
  prefix / fork / retry, eviction + disk spill, speculation rollback, batched mixed slots, flat↔paged saved caches)
  and in `jllm-server/tests/console.rs` / `real_api.rs` (console model load, `/api/memory`, two mixed paged slots
  serving completions and the second hitting the shared prompt cache). The Qwen3-0.6B checkpoints used by Java are
  absent from `fixtures/cache`; these checks use the tiny fixture, so they prove the real wiring and exactness
  invariants but not Qwen3-0.6B's scale, timing, or its disk-eviction working set. `tests/paged_kv.rs` and
  `tests/c6b.rs` still provide the model-level checks, including `CpuModel::new_with_pool` sparse/tiered paths.
* **Large fixtures**: `DeepSeekRef` and the real Qwen3-0.6B tests skip gracefully when `fixtures/cache/models` and
  `ref-logits.json` are absent; the tiny `deepseek-v3.gguf` fixture runs, but has no independent logit reference here.
  The real Gemma 4 12B Q4_K_M checkpoint was downloaded and runs on the CPU NEON backend (§21.8); sparse/tiered loader
  checks still use the tiny llama fixture; no real multi-billion MoE/MLA/sparse model was loaded here, and the 24 h
  soak was not run.
* **Sparse parity across SIMD widths**: Rust fixes the lane count at 8 for `blockBound` and `vector` functions; Java on
  this AArch64 machine uses 4-lane NEON. Outputs are exact over the chosen blocks against float64, but block selection
  can differ on a last-bit tie between the two lane orders (the same caveat as C1/C3, documented in §21.5).
* **Performance (C8)**: `MoeExperts::batched`, `MoeFfn` routing and `MlaCpu::run_layer` are sequential over experts /
  tiles in this port; the matmuls still parallelize over the pool. No benchmarks for MoE / MLA / paged decode are in this
  chapter. `new_kv_pool_with_tier` takes only `hot_bytes` and `tier_dir`; callers that want prefetch set it on the
  returned pool (`KvPool::set_prefetch`) — Java's `KvTierConfig` record also carries `prefetch`, which the caller can do
  the same way.
* **Probes**: `int8_faster` / `batch_rows` live in `probe.rs` and are wired by the loader (chapter 46); explicit
  booleans and numeric `configure_batch_int8_rows` came before them and still work.
* **Paged q4** remains unsupported, as in Java (`CpuKvStorage` rejects q4 blocks; `kvDtype = q4` falls back to q8 or
  rejects as in Java's `newKvPool` returning null; `CpuModel` q4 options for flat caches still work through `KvCache`).


## 21.8 Real Gemma 4 12B on the CPU NEON backend

The 7.1 GB `unsloth/gemma-4-12b-it-GGUF` **Q4_K_M** file (48 layers, hidden 3840, 16 heads, local 256-wide / 8 KV
heads, full 512-wide / 1 KV head, 5:1 local:full pattern, parameterless V-norm, K = V on full layers, proportional
RoPE 64 of 256 pairs, `layer_scalar`, soft-cap 30) was loaded through the normal `ModelLoader` and run on the
Apple M1 Pro CPU with the `neon-dotprod` level, int8 activations, 10 threads, `ctx=512`, `batch=32`,
`kv=f32`, `--engine.speculative off`. No code path was special-cased for the checkpoint:

- The GGUF reader produced the same description Java prints:
  `Gemma4ForCausalLM dim=3840 ffn=15360 layers=48 heads=16/8 headDim=256 vocab=262144 theta=1000000 window=1024
  postnorms gemma(softcap=0.0/30.0 qscalar=1.0 localRope=10000.0 layers=LLLLLG...LLLLLG) gemma4(fullDim=512
  fullKv=1 proportional=64)`.
- The `tokenizer.ggml.model = gemma4` vocabulary fell back to `google/gemma-4-12b-it`'s `tokenizer.json` as in
  Java; the chat template is the 20-format `gemma4` renderer (`render_chat`).
- `CpuModel` selected `PerLayer(Vec<KvCache>)`: one flat f32 cache per layer with that layer's head shape (47 local
  256-wide 8-KV-head caches and one 512-wide 1-KV-head cache); paged/batched/tiered KV remain unavailable for
  per-layer shapes as designed.
- Full layers took `k_eq_v`, `v_norm` and the 64-pair proportional RoPE; every layer took the O-proj and post-FFN
  norms and `layer_scalar`; the final soft-cap 30 applied before the LM head.

Checks and measurements (shared machine, load 2.8, release build):

| Run | Rust CPU NEON | Java 26 CPU (native `neon-dotprod`) |
|---|---|---|
| Left-to-right chat "What is the capital of France?" (greedy, 8 tokens) | `The capital of France is **Paris**.` | `The capital of France is **Paris**.` |
| 32-token chat continuation, median of 3 | prefill 2460 ms, decode **8.1 tok/s** | prefill 2865 ms, decode **8.3 tok/s** |
| Same generated text as Java (first paragraph) | identical | identical |

The single-token `batch int8 rows` probe selected 16 (one pass's matmuls) and int8 activations auto turned on; the
first `rows_q4_k` / `rows_q5_k` whole-row-range NEON entry points were added in `int8/arm.rs` (matching Java
`rows_q4_k` / `rows_q5_k`; `int8_levels` and `java_parity` pass on every level). The first 4-token raw continuation
was also checked (`--raw --prompt "The capital of France is"` -> `a<|channel>thought`), and the same checkpoint run
with `--backend metal` on the M1 Pro real GPU completed with `The capital of France is Paris.` (no crash; the 512-wide
tuner chose plain `attention_g1_d512`, logging the expected missing `attention_fb_d512` f32 flash kernel).

The committed acceptance test is `crates/jllm-engine/tests/gemma4_real.rs`; it skips cleanly unless
`JLLM_GEMMA4_GGUF` points at the checkpoint, asserts the 8 greedy ids `[818, 5279, 529, 7001, 563, 5213, 50429,
84750]` decode to `The capital of France is **Paris**.`, and `scripts/rust-gemma4-check.sh` runs it with the
checkpoint in `models/unsloth_gemma-4-12b-it-GGUF/`. The tokenizer files are cached under
`models/unsloth_gemma-4-12b-it-GGUF/tokenizers/google_gemma-4-12b-it` (not committed; large fixture).
