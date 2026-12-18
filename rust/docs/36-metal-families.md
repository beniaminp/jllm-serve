# 36. Metal model families: MLA, Mamba, hybrids and Qwen3-Next

This chapter covers work package **X4** of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages):
the Metal backends beyond the dense grouped-query decoder of [chapter 23](23-metal-backend.md). The Java
specification is `metal/MlaMetal.java`, `metal/MoeSplit.java`, `metal/HybridMetalBackend.java`,
`metal/MambaMetalBackend.java`, `metal/Qwen3NextMetalBackend.java` and the MoE / MLA / Mamba / Gated-DeltaNet
parts of `metal/kernels.metal` (Java chapters [docs/08](../../docs/08-metal-backend.md) and
[docs/14](../../docs/14-model-families.md)). The device seam and kernel writers are [chapter 07](07-metal-device.md);
the `Model` / `SlotState` split is [§30.4](../../docs/30-rust-rewrite.md#304-the-backend-interface-and-who-owns-what).

| Rust | Java | What it holds |
|---|---|---|
| `crates/jllm-metal/src/mla.rs` | `metal/MlaMetal.java` | `MlaMetal`: absorbed `kv_b` weights (`wk`, `wv`), projection/norm scratch, latent cache allocation and `run` / `run_rows`; `MlaShared` names the model's shared `q` / `att` / `scores` / `xb` buffers |
| `crates/jllm-metal/src/moe_split.rs` | `metal/MoeSplit.java` | `MoeSplit`, `AUTO`, `OFF`, `experts`, `parse_layers`, validation and `config()` |
| `crates/jllm-metal/src/mamba.rs` | `metal/MambaMetalBackend.java` | `MambaMetalBackend` (`Model`), `MambaSlot` (`SlotState`), the Mamba-1 forward pass and recurrent state contract |
| `crates/jllm-metal/src/hybrid.rs` | `metal/HybridMetalBackend.java` | `HybridMetalBackend`, `HybridSlot`: Granite 4 / Nemotron-H / Jamba (attention + Mamba-1/2 + dense / MoE FFN) |
| `crates/jllm-metal/src/qwen3next.rs` | `metal/Qwen3NextMetalBackend.java` | `Qwen3NextMetalBackend`, `Qwen3NextSlot`: Gated DeltaNet, gated full attention, dense / MoE MLP, saved state, rollback checkpoint and the Qwen3.5 MTP head |
| `crates/jllm-metal/src/backend.rs` | `metal/MetalBackend.java` | `MetalBackend` gained MLA layer plans and cache slots, the `MoePlan` / `MoeStep` path (GPU, CPU split and all-CPU experts), expert counters and statistics save, MLA state save / load / copy, and flat-cache batched decoding |
| `crates/jllm-metal/src/kernels/writers.rs` | `metal/MetalKernels.java` | the family writers already present from X2 and used unchanged: `mla_lat_store*`, `mla_absorb_q`, `mla_apply_v`, `router*`, `moe_*`, `mamba_*`, `m2_*`, `rms3`, `gdn_*`, `sigmoid_mul`, `shared_gate_add`, `vec_*`, `relu2` |
| `crates/jllm-engine/src/loader.rs` | `ModelLoader.java` | constructs `Qwen3NextMetalBackend`, `HybridMetalBackend`, `MambaMetalBackend` and `MetalBackend` with `MoeSplit`, pool and tier options |
| `xtask/src/gguf_greedy.rs` | `GgufGreedy.java` | the `gguf-greedy ... metal` path on `Qwen3NextMetalBackend` |

## 36.1 In plain words

🧸 A transformer is a stack of small factories that read every token. Three other families reuse most of those
factories but store their memory differently:

* **DeepSeek MLA** is a **compressed notebook**. Instead of keeping a whole key and value for every head, it keeps one
  short latent note per token (and a tiny rotary key). The query is bent into the notebook's shape before it is
  compared with the notes, and the value is bent back after the softmax. That is why `MlaMetal` uploads two absorbed
  matrices (`W_kb_k` and `W_kb_v`) and why the cache row is `kv_lora_rank + rope` numbers, not `heads × head_dim`.
* **Mamba** is a **rolling scratchpad**. Each channel keeps a convolution ring of the last `d_conv - 1` inputs and a
  small recurrent state `h[channel][state]`. A token updates the state in place; there is no cache of past tokens.
* **Hybrids** are **half transformer, half scratchpad**: some layers have ordinary attention with a KV cache, others
  have Mamba-1 or Mamba-2 states. Granite 4 also has mixture-of-experts layers and a shared dense expert.
* **Qwen3-Next / Qwen3.5** mixes **Gated DeltaNet** layers (a small matrix state per value head, updated by a delta
  rule with a convolution in front) and **gated full attention** layers. Its MoE MLP has a shared expert gated by
  `sigmoid(shared_gate · x)`. The optional multi-token-prediction head is one more gated-attention layer.

In Rust, as in X3, one **model librarian** owns the GPU context, weights and scratch; every conversation gets a small
**bookmark** (`SlotState`) with just its cache rows, recurrent states, MTP feeder and checkpoint. Java made a whole
backend per conversation; the Rust split lets `extra_engine` create another slot of the same compiled model.

## 36.2 Exact layouts and formulas

### 36.2.1 MLA (`mla.rs`)

Per layer the file has `kv_a` (`[kv_lora, dim]`), `k_pe` (`[rope, dim]`), `kv_a_layernorm` (`[kv_lora]`) and either
`kv_b` or the split `k_b` / `v_b`. `MlaMetal::new` dequantizes the key half into `wk[h][nope][kv_lora]` and the value
half into `wv[h][kv_lora][v_dim]` (f32, uploaded once). The query is either `q_proj` or `q_a_proj` → `q_a_layernorm` →
`q_b_proj`.

Per slot, each layer has one latent cache of `ctx` rows of `cache_row_bytes()`:

| cache dtype | one row (bytes) |
|---|---|
| f32 | `4 * (kv_lora + rope)` |
| f16 | `2 * (kv_lora + rope)` |
| q8 | `1 * (kv_lora + rope) + 4` (one f32 scale for the whole row) |

`mla_lat_store` writes `[c | k_pe]` at `pos * row_bytes`; `k_pe` and the rotary slice of every q head are rotated with
the **interleaved** rope path (the slice starts at `nope` in each q head, at 0 in `k_pe`). The absorbed attention is

```
q_abs[t, h] = [ W_kb_k[h]^T q_nope[t, h] | rope(q_pe[t]) ]        # kv_lora + rope wide
scores[t, h, s] = scale * (q_abs[t, h] · cache[t_layer, s])          # one shared KV head
out_lat[t, h] = sum_s softmax_s(scores[t, h])[s] * cache[s, 0..kv_lora]
att[t, h] = W_kb_v[h] * out_lat[t, h]
```

Kernels: `mla_lat_store[_h|_q8]` (grid `(n, 1, 1)`, threads `CHANNEL_THREADS = 64`), `mla_absorb_q` and `mla_apply_v`
(grid `(heads, n, 1)`, threads `ROW_THREADS = 256`), and the generic `attention_mla[_h|_q8]` with `n_kv_heads = 1`,
`qk_dim = kv_lora + rope`, `v_dim = kv_lora`. In `run()` the independent projections and norms are wrapped in
`begin_independent` / `end_independent` exactly where Java puts them; `run_rows()` does the same per batch row.

**Worked tiny example** (`kv_lora = 2`, `nope = 2`, `rope = 2`, `v_dim = 2`, one head, scale `1/sqrt(4) = 0.5`):
let `W_kb_k = [[1,0],[0,2]]`, `q_nope = [3,4]`, `q_pe` after rope `[0,1]`; latent `c = [1,2]` normalized, rotated
`k_pe = [0,1]`. Then `cache row = [1,2,0,1]`, `q_abs = [W_kb_k^T q_nope | q_pe] = [3,8,0,1]`, the dot product is
`3·1 + 8·2 + 0·0 + 1·1 = 20`, the scaled score is `10`; with only one cached position softmax is `1`, so
`out_lat = [1,2] = c`. `W_kb_v = identity` gives `att = [1,2]`. A second position only adds a softmax over the two
scores; the layout does not change.

The saved-state format is Java's: `"mla " + (f16|f32) + " layers=<n> width=<kv_lora+rope>"`, layer-major, positions
in order, one latent row per position; q8 is not saveable (`state_format()` is `None`) exactly as in Java. The Rust
`MlaReader` implements `SlotState::state_reader()` for background saves.

### 36.2.2 Mixture of experts and `MoeSplit` (`backend.rs`, `moe_split.rs`)

For each MoE layer the model uploads `router [experts][dim]`, optional `router_bias [experts]`, the stacked expert
weights `exp_gate_up [experts·2m][dim]` and `exp_down [experts·dim][m]`, and optional shared expert weights. The router
writes `assign[n·topK]` and `route_weight[n·topK]` (or `gassign` for a split layer) using `router_norm` / `router_ds_norm`
when `fuse` is on and `rmsnorm + router[_ds]` otherwise. The normalised input lands in `xb`.

* Per-slot path (`n < moe_mma_min` or `-Djllm.metal.moeMma=false`):
  `moe_up` grid `(ceil(m / simdgroups), n·topK, 1)`, threads `MM_THREADS = 256`, writes `hidden [n·topK][m]`;
  `moe_down` grid `(ceil(dim / simdgroups), n, 1)` accumulates into `x` in k order.
* Expert-grouped prefill (`moe_grouped_fits(n)`): `moe_sort` builds a stable counting-sort `order` and tiles of up to
  `MMA_BT = 32` slots per expert in `tiles[1 + 3·t] = (expert, first, count)`. `moe_up_mma` / `moe_down_mma` run the
  simdgroup-matrix core on gathered rows and `moe_out [n·topK][dim]`; `moe_combine` adds the rows in k order into `x`.
  The emulator keeps the f32 MMA kernels; hardware may choose the half-weight `_hmma` forms via the tuner on
  `MetalBackend`.

`MoeSplit` mirrors Java: `layers = AUTO (-1)` plans enough experts to fit `recommendedMaxWorkingSetSize` using the
statistics file; `0` / `OFF` is all GPU; `i32::MAX` is all CPU; a positive count takes the last layers;
`cold[l][e]` leaves named experts on the CPU. `Hot` experts are packed with `QTensor::gather_experts` and the router's
`map[e]` is `-1` for a CPU expert or its index among packed GPU experts. A split layer runs `router` with remap,
then the GPU's experts, then the CPU's (`jllm-cpu`'s `MoeScratch` / `CpuMatmul`, batched per chunk or per token),
and adds the CPU result to `x`; an all-CPU layer waits for the router and runs the whole routed expert block on the
host (with shared experts potentially overlapping through `wait_pending`, as Java does). Expert picks are counted in
`counts` every `COUNT_EVERY = 8` passes for GPU-only layers, every pass for split layers, and by the host for all-CPU
layers; `Drop` saves the delta with `expert_placement::add`.

**Worked tiny example** (`experts = 4`, `topK = 2`, `m = 2`, `dim = 4`): if `assign = [0, 2, 3, 0]` for two tokens and
`cold = [false, false, true, false]`, then `hot = [0, 1, 3]`, `map = [0, 1, -1, 2]`, `gassign = [0, -1, 2, 0]`.
`moe_up` / `moe_down` skip slots whose `gassign` is `-1` (token 0's second expert); the CPU sees only the slot with
`assign = 2`. The packed GPU expert tensor has rows for experts 0, 1, 3 in that order, and `router` counts the original
expert indices in `counts[2]`. The final sum is the same as the GPU-only run (verified: 0 difference on the tiny
DeepSeek fixture).

### 36.2.3 Mamba (`mamba.rs`)

Per layer the state is two buffers in the slot:

```
conv_state[l] : [d_inner][d_conv - 1] f32   (after the current chunk)
ssm_state[l]  : [d_inner][d_state]     f32
```

Scratch for a chunk of `n` tokens: `xz [n][2·d_inner]` (rows `[0, d_inner)` are the conv/SSM path `x`, the rest the
gate `z`), `xc [n][d_inner]`, `dbc [n][dt_rank + 2·d_state]` (dt, B, C), `y [n][d_inner]`. The layer dispatch order is
`rmsnorm` → `matmul(in_proj)` → `mamba_conv` → `matmul(x_proj)` → `mamba_scan` → `matmul(out_proj)` (accumulating
into `x`). `mamba_conv` (grid `ceil(d_inner/64)`, threads 64) reads the ring and writes the convolved `xc`; `mamba_scan`
computes, for each channel and token in order,

```
dt = softplus(dbc_dt + dt_bias)
h[t, s] = exp(dt * A) * h[t-1, s] + dt * B[s] * xc[t]
y[t] = sum_s C[s] * h[t, s] + D * xc[t]
z_gate = xz[t + d_inner] ; y_out[t] = y[t] * silu(z_gate)
```

`pos == 0` zeroes both state buffers; otherwise `pos` must equal the slot's stored `state_pos` or the error is
`"Mamba state holds N tokens, cannot continue at P"`. `supports_prefix_reuse` is false.

**Worked tiny example** (`d_inner = 1`, `d_state = 2`): let `h = [0,0]`, `dt = ln 2`, `A = -1`, `B = [1,0]`,
`C = [1,1]`, `xc = 1`, `D = 0`. `exp(dt·A) = 0.5`; `h = 0.5·[0,0] + ln 2 · [1,0] · 1 = [ln 2, 0]`; `y = 1·ln 2 + 0 = ln 2`.
The next token with the same inputs has `h = 0.5·ln 2 · [1,0] + ln 2 · [1,0] = 1.5 ln 2 · [1,0]`.

### 36.2.4 Hybrids (`hybrid.rs`)

Each slot has per attention layer `key_cache[ki]`, `val_cache[ki]` (`ctx` rows of `kvDim` values: f32 or, for f16,
half; q8 / q4 fall back to f16 with Java's note) and per Mamba layer the conv and SSM states. Mamba-2 state sizes are
`conv_dim * (conv_kernel - 1)` and `heads * head_dim * state`; Mamba-1 `d_inner * (conv_kernel - 1)` and
`d_inner * state`. The layer's `in_proj` produces `[z | x | B | C | dt]` of width `proj_dim`; `m2_conv` splits it,
`m2_scan` runs the state recurrence with `dt_min` / `dt_max` clamping and `m2_gnorm` applies the gated norm over
`di / norm_groups` (Granite uses `norm_groups = 1`, llama.cpp's GGUF uses `groups`). Mamba-1 adds `rms3` on `x_proj`'s
output (Jamba's dt/B/C norms) before `mamba_scan`.

The FFN block is written to a scratch `ffn_out` when the layer's residual multiplier is not 1 (then `vec_axpy` adds it
with the multiplier); with multiplier 1 the down projection accumulates directly into `x`. Dense FFN is
`swiglu` + down, or `matmul` + `relu2` + down (Nemotron-H). MoE FFN routes with `router_ds` for `TopLogits` (Granite)
or `router` otherwise, runs the routed experts (per-slot or grouped) and adds the shared expert when present. Attention
is `matmul3` (v straight into the f16 cache rows), `rope` (the identity table copies k and leaves q), `attention` with
`attention_g1_d{64,128,256}[_h]`, and `o_proj`. Logits are divided by `arch.logits_divisor` when it is not 1.

### 36.2.5 Qwen3-Next / Qwen3.5 (`qwen3next.rs`)

Per slot: one KV pair per full-attention layer **plus one slot for the MTP head** (the last KV layer index), and per
DeltaNet layer `conv_state[li]` (`conv_dim * (conv_kernel - 1)` f32) and `state[li]` (`value_heads * value_dim * key_dim`
f32). DeltaNet projections are one fused `in_proj [proj_dim, dim]` (`q | k | v | z | b | a` layout) or, for a GGUF
with separate tensors, `in_proj [conv_dim, dim]` plus `z [value_width, dim]` and `ba [2·value_heads, dim]`. The order is
`gdn_conv` (input `proj`, state ring, output `qkv [n][conv_dim]`, optional checkpoint snapshot), `gdn_rule` (delta rule
over `qkv`, `a`, `dt_bias`, state, output `o [n][value_width]`, optional snapshot), `gdn_norm_gate` (gated RMSNorm),
`matmul(out_proj)` accumulating into `x`. `gdn_conv` and `gdn_rule` take `conv_kernel <= 8` and `key_dim <=
GDN_MAX_KEY_DIM = 256`; the key head dim must be a multiple of 32. The state contract mirrors `Qwen3NextCpuBackend`:
`pos == 0` resets, otherwise `pos == state_pos`; saved state is the KV rows of the full layers (K then V per position,
layer-major) followed by each DeltaNet layer's conv state and recurrent state as raw little-endian f32, with format

```
qwen3next kv[<kvFormat>] gdn layers=<linear> conv=<convDim>x<convKernel-1> state=<heads>x<valueDim>x<keyDim> f32
```

and `<kvFormat>` = `none` when there are no full layers, else `f16|f32 layers=.. kvDim=.. headDim=..`.
`save_state` / `load_state` / `copy_state_from` work on the same bytes as Java.

Gated full attention: `rmsnorm`, `matmul3` (q, k to staging; v into cache), `matmul(gate)` on the same `xb`,
per-head `rmsnorm` on q and k (whole head rows), `rope` on the rotary slice (storing k into cache), attention with
`attention_g1_d{64,128,256}[_h]`, `sigmoid_mul(att, gate)`, `matmul(wo)` accumulating into x. The last `run_impl` step
adds the MLP: dense `swiglu` + down, or MoE with `router` (`norm_top_k`), routed experts (per-slot or grouped) and the
shared expert (`swiglu` → `down` into `shared_out`), then `shared_gate_add(xb, shared_gate, shared_out, x)` which adds
`sigmoid(shared_gate · xb) * shared_out` to `x`. The MoE non-grouped path starts independent router + shared `swiglu`,
then independent `moe_up` + shared down, then `moe_down`, matching Java's command grouping.

The MTP head is a gated-attention layer with its own KV slot and the last layer's MLP. `mtp_rows` builds
`mtp_in[t] = [rmsnorm(embed(token), enorm) | rmsnorm(hidden, hnorm)]` (`[n][2·dim]`), projects with `eh_proj`, runs
attention and MLP, and for a draft applies `rmsnorm(head_norm)` and the head matrix. `checkpoint_state` arms the next
two-token pass (`stride > 0`); `gdn_conv` / `gdn_rule` write the first token's states into `ck_conv` / `ck_state` via
their snapshot buffers, and `rollback_state(1)` swaps them back and truncates the feeder. `forward_all` with at most
`MAX_ALL_ROWS = 16` rows runs one pass and writes every row's logits; more rows loop over single tokens.

**Worked tiny example** (MTP row): `dim = 2`, embedding `[1, 0]`, hidden `[0, 3]`, `enorm = [1,1]`,
`hnorm = [1,1]`, `eps = 0`: `rmsnorm([1,0]) = [1,0]`, `rmsnorm([0,3]) = [0, 3 / 3] = [0,1]`, so
`mtp_in = [1,0,0,1]`; `eh_proj = [[1,0,1,0],[0,1,0,1]]` gives `x = [1,1]`. The rest is the ordinary gated-attention
block.

## 36.3 Java mapping and Rust differences

| Java | Rust | Difference and why |
|---|---|---|
| one `MetalBackend` / `MambaMetalBackend` / `HybridMetalBackend` / `Qwen3NextMetalBackend` per slot, each with its own `MetalKernels` and context | one `Model` per weights (`MetalBackend`, `MambaMetalBackend`, `HybridMetalBackend`, `Qwen3NextMetalBackend`) and a `SlotState` per conversation | §30.4: shader compilation, weights, scratch and expert placement are shared; slots hold only caches / recurrent state / MTP feeder / checkpoint |
| `MlaMetal` holds its `cache[]`, `qa`, ... fields and gets `MetalBackend mb` for shared `q` / `att` / `scores` | `MlaMetal` owns projections and per-model scratch; per-slot caches live in `MetalSlot.mla_cache`; `MlaShared` passes the shared activation buffers | the Rust `Model` / `SlotState` split cannot let `MlaMetal` borrow `MetalBackend`; the shared buffer handles are copied into `MlaShared` at each call |
| `MoeSplit` record with `boolean[][] cold` (null rows) | `Option<Vec<Option<Vec<bool>>>>` | Rust has no nullable rows; `None` means no cold experts in that layer; constructor validation and error strings are the same |
| `MoeStep` per backend; `gassign` and `counts[]` are fields on `MetalBackend` | `MoePlan` per layer inside `FfnPlan::Moe`; `MoeRuntime` holds stats state behind a `Mutex`, `assign` / `route_weight` scratch are model buffers | one model shared by slots needs the stats and the CPU expert scratch protected; `MoePlan` is cheap to clone into the batch / mixed closures |
| `Dynamic re-placement` (`rebalanceExperts`, `replaceExperts`, `HOT_EXPERTS` property) | `MetalBackend::rebalance_experts` / `replace_experts` with a shared placement ref map, per-layer `MoeDyn` state behind a `Mutex`, `HOT_EXPERTS` via `MetalOptions::hot_experts` or `JLLM_METAL_HOT_EXPERTS`, and the memory planner's `memory_tick` growing the hot cap and swapping experts | the Java `Placement` shared by slots on the same weights is an identity map with reference counts; Rust keeps the same reference-count rule and releases the old packed copies + bias buffers through `MetalKernels::release` when a layer moves. `rebalance_experts` is called every 30 min of use between passes and from `ArchSmoke`-style tests; `save_expert_stats` runs every 10 min and at close |
| `MtpFeeder.Head.rows` returns `void` and throws `RuntimeException` | `Head::rows` returns `jllm_base::Result<()>` | a Metal kernel failure must propagate instead of panicking; `MtpFeeder::after_pass` / `draft` return `Result` so the compiler checks every call site (`jllm-model` tests updated) |
| `MtpFeeder` constructed with `this::mtpRows` method reference | `Qwen3NextSlot.feeder` owns an `MtpFeeder`; a `HeadCtx` borrows `&mut Dev`, the KV slot and the model config for each call | avoids self-referential structs; `MtpFeeder` stays backend-agnostic as in Java |
| `MetalBackend` Java `forwardBatch` rejects `streaming` and supports flat + MLA | Rust `forward_batch` supports flat and paged slots, MLA via `MlaMetal::run_rows`, and MoE including CPU split | the Rust backend's existing batched path was paged-GQA only; X4 adds flat caches and MLA without changing the engine API |
| `Worker` / Java `MoeSplit.config()` package-private | `MoeSplit::config()` public, `checked` returns `Result<_, String>` while `with` asserts like the Java compact constructor | matches the workspace convention (`Error::invalid` for settings, panics only for internal invariants) |

No new parameter structures were needed: `MlaParams`, `MoeParams`, `MoeXParams`, `Router*Params`, `Mamba*Params`,
`M2*Params`, `Gdn*Params`, `Gate*Params`, `Rms3Params` and `Vec*Params` were already in `params.rs` from X1/X2 and
`tests/params.rs` checks them against `kernels.metal`. The writers in `kernels/writers.rs` were reused unchanged for
MLA store / absorb / apply, routers, MoE up/down/grouped, Mamba conv/scan, Mamba-2 conv/scan/gnorm, Gated DeltaNet and
the shared experts; their grids are the Java grids (for example `mla_lat_store` `(n,1,1) x 64`, `mla_absorb_q`
`(heads,n,1) x 256`, `mamba_conv` / `mamba_scan` `(ceil(channels/64),1,1) x 64`, `gdn_rule` `(value_heads, n, 1) x 256`).

## 36.4 Checks and numbers

The acceptance checks were ported as cargo tests in `crates/jllm-metal/tests/family_smoke.rs` (plus the existing
`moe_split` unit tests in `moe_split.rs`). They skip when the emulator or fixture is absent. The golden ids and logits
were produced by the Java emulator on the same tiny GGUF fixtures; the Java fixtures are generated with
`scripts/make-tiny-model.py` and the Java `hf-to-gguf` converter (or the existing `fixtures/golden/gguf-families`
files for Qwen3Next / Qwen3.5):

| family / fixture | Java emulator greedy ids | Rust ids | max logit difference vs Java |
|---|---|---|---|
| DeepSeek-V3 MLA + MoE, `tiny-deepseek_v3.gguf` (f32) | `[86, 502, 467, 109]` | same | ~1.7e-6 (first0 `-8.482737` vs `-8.4827366`; last0 `-0.58607626` vs `-0.5860746`) |
| Mamba, `tiny-mamba.gguf` | `[389, 389, 892, 269]` | same | 0 at printed precision (last0 `-7.6626363`) |
| Qwen3-Next MoE, `tiny-qwen3nextmoe.gguf` (f32) | `[92, 49, 78, 45]` | same | ~1e-7 (firstMax `2.6634524` vs `2.6634524`) |
| Qwen3.5 MoE, `tiny-qwen35moe.gguf` | `[92, 49, 78, 45]` | same | matches |
| Qwen3.5 MTP, `tiny-metal-qwen35-mtp.gguf` (enabled MTP) | `[24, 24, 55, 85, 35]`, MTP bits `0000` | same ids and bits | guesses `[33,28,29,82]` all differ from the next token, as Java |
| Granite 4 hybrid + MoE, `tiny-granite4.gguf` | `[42, 42, 42, 42]` | same | ~1e-6 |
| Jamba hybrid (Mamba-1 + attention), `tiny-metal-jamba.gguf` | `[806, 811, 197, 108]` | same | ~1e-6 |
| Nemotron-H hybrid (Mamba-2 + relu²), `tiny-nemotronh.gguf` | `[576, 566, 582, 452]` | same | ~1e-6 |

Additional checks and measured numbers:

* **DeepSeek caches**: f32 vs f16 max absolute logit difference `0.00989` (same greedy id); q8 latent cache vs f32
  max difference `0.296` (lossy int8 latent cache; same greedy id). MLA `state_format()` is `Some("mla f32 layers=4
  width=...")` for f32/f16 and `None` for q8, matching Java; save → load and copy produce bit-identical next-token
  logits; `state_reader` bytes equal `save_state`.
* **MLA batched decode**: two flat MLA slots at positions 3 and 5 in one `forward_batch` match their individual
  forwards with difference `0` for both rows.
* **MoE CPU split** (DeepSeek fixture, layer 0 one cold expert, layer 1 all cold): greedy logits differ from all-GPU
  by `0` on the test prompt; split `forward_batch` stays within `5e-3` of the full-GPU batched logits. `MoeSplit`
  parser / validation / `config()` unit tests check the Java messages (`must be auto, off, all or a number of layers,
  got '…'`, `bad MoE split …`).
* **Qwen3-Next state / MTP**: `forward_all` rows match sequential single-token forwards (`< 1e-4`); save / load diff
  `0`; two-token checkpoint + rollback leaves the state equal to a fresh slot that saw the first token (next-token
  diff `0`), and `mtp_ready` becomes false after the rollback; f16 cache vs f32 first-step max diff `0.000585`; q8
  request falls back to f16 with Java's note and the same ids; `copy_state_from` produces identical logits; continuing
  at position 3 when the state holds 4 returns `"Qwen3-Next state holds 4 tokens, cannot continue at 3"`.
* **Hybrid f16**: Granite f16 vs f32 first-step max diff `0.00103`, same ids; wrong continuation position returns
  `"the hybrid state holds 2 tokens, cannot continue at 3"`; reset at position 0 works.
* **Mamba**: reset at position 0 and wrong-position errors match Java; `has_mtp` is false.
* **Hardware**: the same Qwen3-Next fixture run on the real macOS arm64 Metal shim (Apple M1 Pro) gives the same
  greedy ids `[92, 49, 78, 45]` and the same top-5 log-probs as the emulator (`2.6635, 2.6447, ...`); Qwen3.5 MTP on
  the emulator reproduces Java's bits `0000`.

Run the tests with:

```sh
export PATH="$HOME/.cargo/bin:$PATH"
# emulator library (skip tests if absent)
scripts/build-metal-emu.sh
cargo test -p jllm-metal --test family_smoke -- --nocapture
cargo test -p jllm-metal moe_split
```

## 36.5 What is left

* **MLA batched `forward_mixed`** is not supported (Java rejects MLA in `forwardMixed` too); MLA batched decode works
  on flat caches, paged MLA remains unsupported as in Java.
* **Hybrid / Mamba / Qwen3-Next Metal** do not implement paged / streamed caches or `save_state` for Mamba/hybrids
  (Java does not either); Qwen3-Next saved state / copy / background reader follow Java. `HybridMetalBackend` does not
  use the prefill-matmul tuner (Java does not call it there); `MambaMetalBackend` calls it like Java.
* **Dynamic expert re-placement / memory planner**: `rebalance_experts`, `replace_experts`, the per-layer packed-hot
  expert swap, `memory_tick` hot-cap growth, `memory_report` and the working-set accounting are ported and tested on the
  emulator and hardware (`tests/metal_extensions.rs`, `tests/hardware_parity.rs`); the shared-placement reference count
  covers same-weights slots with the same `MoeSplit`, with Java's note when a second slot differs.
* **MTP** is covered on hardware by the tiny Qwen3.5 MTP greedy check; MTP state save / rollback / copy paths remain
  emulator-tested.
* `DeepSeekRef` / `Qwen3NextChecks` Java harnesses' full Metal assertions were not one-to-one ported as standalone
  binaries; their Metal parts are covered by the family fixtures and checks above (greedy ids, logits, cache variants,
  saved states, rollback, MTP, batching, CPU expert split, re-placement and planner growth).
