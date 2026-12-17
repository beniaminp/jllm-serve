# 35. Hybrid CPU backends: Mamba, Granite 4 / Nemotron-H / Jamba and Qwen3-Next

Work package **C7** of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md): `cpu/MambaCpuBackend.java`,
`cpu/HybridCpuBackend.java` and `cpu/Qwen3NextCpuBackend.java` with the helpers they call (`convStep`, `softplus`,
selective scan, the gated DeltaNet rule, chunked form, `MtpFeeder`). The models are `MambaForCausalLM` (`mamba`),
the attention / state-space hybrids `GraniteMoeHybridForCausalLM` (`granitemoehybrid`, GGUF `granitehybrid`),
`NemotronHForCausalLM` (`nemotron_h`), `JambaForCausalLM` (`jamba`), and `Qwen3NextForCausalLM` (`qwen3_next`,
including Qwen3.5 GGUF files with the multi-token-prediction head). The math of each family is in
[docs/14 §14.14 and §14.22](../../docs/14-model-families.md#1414-qwen3-next-hybrid-gated-deltanet--gated-attention--sparse-moe)
and [docs/15](../../docs/15-mamba.md); the Java backends in [docs/07](../../docs/07-cpu-backend.md). This chapter maps the
Java onto [chapter 04](04-model-architecture.md)'s `Model` / `SlotState` split and [chapter 21](21-cpu-moe-mla-paged.md)'s
MoE / KV building blocks, and records what is different and how it is checked. Rules for the files:
[AGENTS.md](../AGENTS.md).

| | | where |
|---|---|---|
| [35.1](#351-in-plain-words) | the idea and the three analogies | |
| [35.2](#352-the-pieces) | modules, functions and the Java classes they replace | `src/{mamba,hybrid,qwen3next}.rs`, `cpu_backend.rs`, `loader.rs` |
| [35.3](#353-data-layouts-and-formulas) | layouts, recurrences and worked tiny numbers | |
| [35.4](#354-state-save-load-copy-rollback-and-mtp) | the state contract, saved bytes, MTP feeder | |
| [35.5](#355-what-is-different-from-java-and-why) | the Rust differences | |
| [35.6](#356-how-it-is-checked) | cargo tests, Java oracle and measured numbers | `tests/c7.rs`, `examples/gguf_profile.rs`, `xtask/gguf_greedy.rs` |
| [35.7](#357-what-is-left-and-uncertain) | limits and open items | |

---

## 35.1 In plain words

🧸 The dense CPU backend of [chapter 16](16-cpu-backend.md) is a transformer: every new word gets a **page** in a
growing diary (the KV cache) and reads all earlier pages. C7 adds the families that replace most of the diary with a
**notepad of fixed size**.

* **Mamba** is only notepads. Each layer mixes the last few inputs with a tiny causal *convolution* (a window of four
  words), then keeps one row of numbers per channel (*the selective state*) and updates it once per word. A learned
  step size `Δ` decides how much of the old row to keep and how much new input to write; a learned read vector `C`
  turns the row into the layer's answer. The notepad is the same size after ten words or ten thousand.
* **Attention / state-space hybrids** alternate notepads and diaries. Granite 4, Nemotron-H and Jamba are lists of
  layers whose mixer is grouped-query attention (a real KV cache, only in those layers), Mamba-2 or Mamba-1 (a conv
  state and an SSM state per layer), or no mixer at all (Nemotron-H's ReLU-squared feed-forward layers). Each layer
  adds `residual × mixer(norm x)` and, when it has one, `residual × ffn(norm x)`.
* **Qwen3-Next / Qwen3.5** uses a different notepad called **Gated DeltaNet**: the state is a small matrix per head,
  and a new word first *reads what is already written under the key*, then writes only the correction
  `β (v − read)` there (the *delta rule*). A gate fades the whole board before each word. Every fourth layer (or the
  layers named `full_attention`) keeps an ordinary KV-cache attention layer with an output gate, and every layer's
  feed-forward block is a sparse mixture of experts plus one always-on shared expert. A Qwen3.5 GGUF may also carry
  one extra multi-token-prediction layer that acts as a small built-in draft model.

The engine sees all of them through the same [`Model`] trait as the dense backend. The difference is where the
memory lives: instead of a cache of rows, a slot holds fixed per-layer state vectors, which `pos == 0` resets and a
continuing pass can only append to (a recurrent state cannot be cut or shared between slots). Qwen3-Next is the
exception that can save, load and copy its whole state, because the state is a fixed set of floats.

## 35.2 The pieces

| Rust | Java | What it holds |
|---|---|---|
| `mamba.rs` (`MambaModel`, `MambaSlot`, `softplus`, `conv_step`, `scan_step`) | `MambaCpuBackend` and its static helpers | `MambaArch` shapes, per-slot `conv_state` / `ssm_state`, the layer step (`embed → norm → in_proj → conv+silu → x_proj → softplus(dt) → scan → D·u + silu(z) → out_proj`) and final norm / LM head |
| `hybrid.rs` (`HybridModel`, `HybridSlot`) | `HybridCpuBackend` | `HybridArch`, optional flat `KvCache` for the attention layers only, optional rope table, per-layer conv / SSM states, Mamba-1 and Mamba-2 mixers, dense / MoE / shared MLP |
| `qwen3next.rs` (`Qwen3NextModel`, `Qwen3NextSlot`, `sigmoid`, `l2norm`, `recurrent_step`, `MtpFeeder` inlined as `feeder`) | `Qwen3NextCpuBackend`, `MambaCpuBackend.convStep`, `model/MtpFeeder.java` | `Qwen3NextArch`, per-linear-layer conv / recurrent state, KV cache for full-attention layers and the MTP layer, Gated DeltaNet token loop and chunked form, gated attention, gated-shared-expert MoE, MTP head and feeder |
| `cpu_backend.rs` (`CpuModel`, `CpuModelInner`) | `ModelLoader.newBackend`'s CPU branch and `Backend.forwardAll` | enum facade over `DenseModel` (renamed from C6a's `CpuModel`), `MambaModel`, `HybridModel`, `Qwen3NextModel`; dispatches every `Model` method |
| `vector.rs` `rmsnorm_row_in_place` | `VectorKernels.rmsnormRow` in-place form | Qwen3-Next's per-head q / k norm and the gated DeltaNet output norm, same sum order as `rmsnorm_row` |
| `jllm-engine/src/loader.rs` | `ModelLoader.newBackend` | selects `CpuModel::new` for `Mamba` / `Hybrid` / `Qwen3Next` on `backend=cpu` (C7); records the same paged-cache notes, refuses `metal` with the `WP X4` boundary message and refuses other backend names |
| `xtask/src/gguf_greedy.rs`, `crates/jllm-cpu/examples/gguf_profile.rs` | `GgufGreedy.java`, `GgufProfile.java` | greedy GGUF comparison and the MTP timing profile, now runnable on the CPU backend |

The three backends share the existing kernels rather than adding SIMD code: `CpuMatmul` (quantized weights, optional
int8 activations, deterministic mode), `KvCache` + `KvRows` attention ([chapter 10](10-cpu-kv-cache.md)),
`moe::route` / `moe::token` / `moe::batched` ([chapter 21 §21.3.3](21-cpu-moe-mla-paged.md#2133-mixture-of-experts)),
`vector::rmsnorm_row`, `vector::rope`, `vector::silu` and the thread pool. Only the small recurrent helpers
(`conv_step`, `scan_step`, `softplus`, `l2norm`, `recurrent_step`, the chunked Gated DeltaNet step) live in the new
modules, written in the same scalar float order as Java.

`CpuModel` is now an enum, not the dense struct: `CpuModel::new(weights, opts)` parses the architecture variant and
constructs the matching model. `CpuModel::new_with_pool` / `new_paged` keep the dense paged-cache path and refuse a
paged pool for the recurrent families with a clear message (the loader prints Java's note and uses the flat path).
The loader resolves the backend settings (`backend.cpu.int8-activations`, `JLLM_CPU_DETERMINISTIC`,
`backend.threads`, `backend.kv-dtype`, `backend.batch`) into `CpuOptions` before calling `CpuModel::new`; Qwen3-Next's
KV cache is created only for the full-attention layers (and MTP layer), indexed by the rank among those layers.

## 35.3 Data layouts and formulas

### 35.3.1 Mamba-1 (`mamba`, and Jamba's Mamba-1 layers)

📐 Per layer and token, with `d_inner = expand · d_model`, `d_state = N`, `d_conv = 4`:

```text
h = RMSNorm(x) · norm
[xz | z] = in_proj · h                      xz, z of d_inner
u[c] = silu( conv_w[c,0]·s[c,0] + … + conv_w[c,k-1]·u_prev[c,k-1] + conv_bias[c] )
       and the conv state slides: s = (s[1], …, s[k-2], u_prev)      (oldest first)
[dt_raw | B | C] = x_proj · u                dt_rank, N, N per token
dt[c] = softplus(dt_proj · dt_raw + dt_bias[c])   softplus(x)=ln(1+eˣ, or x above 20)
s[c, n] ← exp(dt[c] · A[c,n]) · s[c,n] + dt[c] · B[n] · u[c]
y[c] = Σ_n s[c,n] · C[n] + D[c] · u[c] ;  y[c] *= silu(z[c]) ;  x += out_proj · y
```

Layouts per slot:

```text
conv_state[layer]: f32 [d_inner][k - 1]       (oldest first; zero at pos 0)
ssm_state [layer]: f32 [d_inner][d_state]     (row-major, one channel per row)
x, xb: f32 [max_batch][dim];  xz: [max_batch][2·d_inner];  xc: [max_batch][d_inner]
dbc: f32 [max_batch][dt_rank + 2·d_state];   y: [max_batch][d_inner]
```

Worked example (the `SmokeTest.mamba` numbers, checked in `tests/c7.rs`): one channel, `d_state = 2`, `Δ = 0.5`,
`u = 2`, `A = (−1, −2)`, `B = (1, 2)`, `C = (3, 4)`, state `s = (1, 0.5)`:

```text
s[0] = exp(−0.5)·1 + 0.5·1·2 = 0.6065 + 1 = 1.6065
s[1] = exp(−1.0)·0.5 + 0.5·2·2 = 0.3679·0.5 + 2 = 2.1839
y    = 1.6065·3 + 2.1839·4 = 13.5554
```

A second step with `Δ = 0` keeps the state and returns the same readout. The causal conv with weights
`(1, 2, 3, 4)`, bias `0.5`, state `(1, −1, 2)` and new input `3` computes `1 + 2·(−1) + 3·2 + 4·3 + 0.5 = 17.5`, then
`silu(17.5) ≈ 17.5`, and leaves state `(−1, 2, 3)`. Mamba-2 / hybrid layouts are below.

### 35.3.2 Mamba-2 (Granite 4 and Nemotron-H)

📐 A layer first projects to `[z | x B C | dt]` of width `2·d_inner + groups·N + groups·N + heads`
(`conv_dim = d_inner + 2·groups·N` channels share the depthwise conv, then `g = head / (heads / groups)`):

```text
[conv | z] = in_proj · norm(x) + (bias of the fused channels)
conv_row[c] = silu(conv_w[c] · last_k(conv_row, u_c) + conv_bias[c])
dt_h = clamp( softplus( dt_raw_h + dt_bias_h + … ), dt_min, dt_max )     clamp from HybridArch
A_h = -exp(A_log_h)
state[h][p][n] ← exp(dt_h · A_h) · state[h][p][n] + dt_h · x[h,p] · B[g,n]
y[tok][h,p] = Σ_n state[h][p][n] · C[g,n] + D[h] · x[h,p]
y = RMSNorm over each norm_group of channels( y * silu(z) ) · norm_weight
x += out_proj · y
```

Granite 4 passes `norm_groups = n_groups` (one gated RMSNorm per group of `d_inner / groups` channels, from its
`granitemoehybrid` GGUF layout); Nemotron-H also uses its groups; the Rust `Mamba2` record carries `norm_groups`
already from the architecture parser (transformers' gated norm spans all of `d_inner` only when the parser sets
`norm_groups = 1`; llama.cpp's GGUF is per group — the loader's existing note describes that difference). Layouts
per slot:

```text
conv_state[layer]: f32 [conv_dim][k - 1]        (conv_dim = d_inner + 2·groups·N)
ssm_state [layer]: f32 [heads·head_dim][N]      (one row per (head, channel position))
conv: f32 [max_batch][conv_dim];  proj: [max_batch][proj_dim]
```

The worked Mamba-2 example from [docs/14 §14.22.2](../../docs/14-model-families.md#14222--mamba-2-step-by-step) (head
dim 2, `N = 2`, `dt_raw + dt_bias = −0.2`, `A_log = ln 2`, `D = 1.5`, `S = [[1, 0.5], [0, 2]]`, `x = [1, −2]`,
`B = [0.5, 1]`, `C = [1, −1]`): `dt = softplus(−0.2) = 0.5981`, decay `exp(0.5981 · −2) = 0.3023`,
`S' = 0.3023·S + 0.5981·x·Bᵀ = [[0.6014, 0.7493], [−0.5981, −0.5916]]`, and `y = S'C + D·x = [1.352, −3.006]`
before the `silu(z)` gate and group norm. The recurrence is run token by token inside a chunk (Java's token loop;
the chunked SSD matrix form is not used). The causal conv step is the same Mamba-1 `conv_step` helper.

### 35.3.3 Gated DeltaNet (Qwen3-Next)

📐 `nk` key heads of `dk`, `nv` value heads of `dv` (`nv` a multiple of `nk`; `r = nv / nk` value heads share a key
head). `conv_dim = 2·nk·dk + nv·dv`. Per layer and token, with `in_proj_qkvz` producing `[q | k | v | z]` and
`in_proj_ba` producing `[b | a]` (or a single fused `in_proj` in a different layout):

```text
[q | k | v | z] = in_proj_qkvz · norm(x)
[b | a]         = in_proj_ba   · norm(x)
[q | k | v]     = silu(causal_conv1d([q | k | v], kernel=4, no bias))     state = last kernel-1 inputs per channel
q_h = q_h / sqrt(Σ q_h² + 1e-6) / sqrt(dk)     k_h = k_h / sqrt(Σ k_h² + 1e-6)
β_v = sigmoid(b_v)                             g_v = A_v · softplus(a_v + dt_bias_v),  A_v = -exp(A_log_v)
for each value head v with key head h = floor(v / r):
    S ← exp(g_v) · S                         S is [dk][dv], stored transposed [dv][dk]
    read = Sᵀ k_h
    d = β_v (v_h − read)                      the delta
    S ← S + k_h dᵀ
    o_v = Sᵀ q_h
o_v = RMSNorm(o_v, gated norm weight) · silu(z_v)       (not zero-centred)
x += out_proj · o
```

Layouts per slot:

```text
conv_state[linear_layer]: f32 [conv_dim][kernel - 1]     (oldest first)
state     [linear_layer]: f32 [value_heads][value_dim][key_dim]   ← the transposed per-column layout:
                                                                    column j of head h is contiguous dk floats
x, xb: [max_batch][dim]; proj: [max_batch][proj_dim]; qkv: [max_batch][conv_dim]
o: [max_batch][value_width]; decay, beta: [max_batch][value_heads]
```

Worked example (`Qwen3NextChecks.workedExample`, `tests/c7.rs`): `dk = 2`, `dv = 1`, state `s = (1, 0)`,
`γ = 0.5`, `k = q = (0.6, 0.8)`, `v = 2`:

```text
s ← 0.5·s = (0.5, 0);  s·k = 0.3
β = 1:   d = 2 − 0.3 = 1.7;  s = (0.5 + 1.7·0.6, 1.7·0.8) = (1.52, 1.36);  o = s·q = 2.0
β = 0.5: d = 0.85;           s = (1.01, 0.68);                           o = 1.15
```

The token loop in `qwen3next.rs` does exactly those operations per value column (`vector::scale`, `dot`, `axpy`,
`dot`), giving Java's scalar float order. For prefill (`n > 1`, not deterministic) it also has the chunked form of
[docs/14 §14.14.3](../../docs/14-model-families.md#14143--the-chunked-form-prefill): with cumulative log decays
`c_u = Σ_{t≤u} g_t`, `ws[u,j] = Sᵀk_u`, `qs[u,j] = Sᵀq_u`, Gram matrices `kk`, `qk`, and a forward-substitution loop
over tokens `u < L`:

```text
d_u = β_u (v_u − e^{c_u} ws_u − Σ_{v<u} e^{c_u − c_v} (k_u·k_v) d_v)
o_u = e^{c_u} qs_u + Σ_{v≤u} e^{c_u − c_v} (q_u·k_v) d_v
S   = e^{c_L} S + Σ_u e^{c_L − c_u} k_u d_uᵀ
```

Chunks are `JLLM_GDN_CHUNK` tokens (default 64, clamped to `max_batch`; Java `-Djllm.gdn.chunk=64`) and the chunked
form is on unless `JLLM_GDN_CHUNKED=false` (Java `-Djllm.gdn.chunked=false`). Each head's chunk is independent and
uses a `ChunkBuf` (`cum`, `ws`, `qs`, `kk`, `qk`, `delta`) allocated per slot when its chunk size changes; the
token loop runs otherwise. `Qwen3NextModel::set_recurrence(chunked, chunk)` (Java `setRecurrence`) switches the
strategy, clamped to `max_batch`.

### 35.3.4 Attention, MoE and feed-forward pieces

The full-attention layers of Qwen3-Next and the attention mixers of the hybrids reuse the existing `KvCache`:
`wk / wv` produce `kv_dim = kv_heads · head_dim`, `rmsnorm_row_in_place` normalizes each Qwen3-Next q / k head,
partial RoPE rotates the first `rotary_dim = partial_rotary_factor · head_dim` values of each head, `KvCache::store`
writes the `n` rows and `KvCache::attention` computes causal grouped-query attention; Qwen3-Next multiplies the
attention output by `sigmoid(gate)` before `o_proj`. Hybrid attention uses the architecture's attention shape and
optional rope table (`identity` for `nope`); Granite's `attention_multiplier` is the scale, Halved/partial tables are
already in `HybridArch`.

Qwen3-Next's MoE layer is the existing `Moe` (`Router::Softmax`, optional `norm_topk_prob`, `moe_dim` experts,
`shared_expert_intermediate_size` shared expert) plus its `shared_expert_gate`: `x += sigmoid(gate · xb) · shared(h)`.
The hybrids use `Mlp::Dense` (SwiGLU with scalar `silu(g)·u`, Nemotron-H `Relu2`: `down(relu(up(x))²)`),
`Mlp::Moe` with optional shared MLP (Granite, Jamba's plain softmax router, `norm_topk = false`), and no FFN on
Nemotron-H `-` layers (`L.mixer == None`, the layer only does its single norm + MLP). Residual multipliers (`r *`
from `HybridLayer.residual`, `embedding_multiplier`, `logits_scaling`) are applied exactly as Java
`HybridCpuBackend`: `x += r * mixer`, `x += r * ffn`, `logits /= divisor`; `1.0` skips the multiply. The layer's
`norm1` is before the mixer and `norm2` before the FFN; an FFN-only layer uses its single norm.

## 35.4 State, save / load / copy, rollback and MTP

The state contract ([docs/15 §15.5](../../docs/15-mamba.md), docs/14 §14.14.5): a pass at `pos == 0` resets all
conv / SSM / recurrent states (and the KV cache rows are simply overwritten from position 0); any other pass must
start at exactly the number of tokens already held (`state_pos`), otherwise the call is refused with Java's message
(`Mamba state holds N tokens, cannot continue at pos` / `the hybrid state holds …` / `the Qwen3-Next state holds …`).
`supports_prefix_reuse` is `false` for all three; `supports_rollback` is `false` for Mamba and hybrids and `true` for
Qwen3-Next (which stores a copy of its state at `checkpoint_state`).

**Saved state.** Mamba and the hybrids have no `state_format` / `save_state` / `load_state` / `copy_state_from`
(Java returns `null` and the default `Unsupported`), because a finite saved conversation would need the full KV and
recurrent contents across the hybrid; the loader's draft-model check rejects them. Qwen3-Next implements
`stateFormat()` as

```text
qwen3next kv[<kvformat>] gdn layers=<linearLayers> conv=<convDim>x<kernel-1> state=<nv>x<dv>x<dk> f32
```

where `<kvformat>` is `none` or `KvCache::format()` of the attention cache (for example `f32 layers=2 kvDim=128
headDim=64`, or `q4 recent=64 layers=2 …`). The saved bytes are, in order: the KV cache rows of every full-attention
layer and then the MTP layer (`KvCache::write` canonical rows), followed by each linear layer's `conv_state`
(`convDim · (kernel - 1)` little-endian f32) and `state` (`nv · dv · dk` little-endian f32), in layer order. Saving
`n` tokens is refused unless `state_pos == n` (the engine only asks for the exact length); `load_state` reads the
same bytes and sets `state_pos = n`, `copy_state_from` copies them and refuses a format mismatch; both invalidate the
MTP feeder (`valid = false`) because the head's KV cache no longer follows the main state. These rules and the byte layout follow `Qwen3NextCpuBackend`; `tests/c7.rs` exercises save → load and
`copy_state_from` bit-identically for f32 / f16 / q8 / q4, checks the `stateFormat` strings and the saved byte counts
(`44032`, `31744`, `25984`, `35296` for the tiny fixture) and Java's format string in the golden file. A
Java-written state file was not loaded separately in this package (the KV codec is the C4-tested one; the f32 tail is
plain little-endian floats).

**MTP (`Qwen3.5`).** The `mtp.*` / `nextn.*` layer is `mtp.fc` (`eh_proj`), one gated-attention layer, its own KV cache
(one extra layer slot in the same `KvCache` indexed after the full-attention layers), RMS norms and LM head. The
feeder (`MtpFeeder.java`) tracks which head rows have been run: a pass over `x_pos..x_{pos+n-1}` yields hidden
states `h_pos..h_{pos+n-1}` and completes `(h_t, x_{t+1})` for `t < pos+n-1`, plus the pending `(h_{pos-1}, x_pos)`
if it was not already drafted. `mtp_draft(token, logits)` runs the pending row early with the sampled token to get
the next-token guess, marks `done_token`, and the next pass skips the duplicate row. `checkpoint_state` snapshots the
pending hidden state / position / done token / valid flag together with the main recurrent state; `rollback_state(keep)`
restores them and replays the first `keep` tokens of the checkpoint pass (`armed_tokens`, `armed_pos`), then the next
pass resumes from there. `mtp_ready()` is `enabled && valid && pending_pos == state_pos - 1`; enabling the head on a
model without one returns a clear `Unsupported`, and drafting when not ready is refused with the Java state message.

## 35.5 What is different from Java and why

| Java | Rust | Why |
|---|---|---|
| one backend object per conversation with its state in fields and a constructor per model | `Model` (weights, pool, architecture, format string) + `SlotState` (`MambaSlot` / `HybridSlot` / `Qwen3NextSlot` with all mutable buffers) | the engine's shared model / per-slot split (`docs/30` §30.4): weights and thread pool are shared by all slots; a new slot is a fresh conversation |
| `ModelLoader.newBackend` chooses among four backend classes | `CpuModel` enum dispatches to `DenseModel`, `MambaModel`, `HybridModel`, `Qwen3NextModel`; loader builds `CpuModel::new` | keeps the engine generic over `Arc<dyn Model>` and the existing `CpuModel` API name, while allowing backend-specific slot types and options |
| `Vector API` `rmsnormRow` / `dot` / `axpy` / `exp` in the helpers | fixed 8-lane/f64 `vector.rs` scalar references; `conv_step` / `scan_step` / `recurrent_step` are plain loops in Java scalar order (`Math.exp` as f64 → f32, `softplus` f64) | matches Java's scalar helpers bit-for-bit on float lanes; avoids adding new SIMD kernels that are not hot enough to justify them |
| Java `Qwen3NextCpuBackend` uses `MambaCpuBackend.convStep` and its own `scan`/`delta` loops | same helper functions in `mamba.rs`, reused by `qwen3next.rs` and `hybrid.rs` | one tested copy of the conv and scan formulas |
| MTP feeder is a separate `model/MtpFeeder.java` object with callback `Head` | `MtpFeeder` struct inside `qwen3next.rs`, driven by `Qwen3NextSlot` helpers | no callback / borrow issue with the slot; same state fields and transitions, checked by the MTP tests |
| dynamic `int[]` token arrays and `float[]` scratch per backend | slices into fixed per-slot buffers sized by `max_batch` | no allocation in the forward loop and safe disjoint borrows; `ChunkBuf` reallocates only when the chunk changes |
| `GgufGreedy` / `GgufProfile` test programs were expected to run once C7 exists | `xtask gguf-greedy` and `examples/gguf_profile` run the Qwen3-Next CPU backend; the Metal branches still return the `WP X4` boundary | the CPU part is now usable for comparing with llama.cpp; the profile's timing numbers are intentionally not claimed as performance results here |
| Java's `CpuBackend` had one `forwardAll` loop | `Model::forward_all` default loops single tokens for Mamba/hybrids; Qwen3-Next and hybrids implement the batched row pass (`HybridModel::forward_all`, `Qwen3NextModel::forward_all`) | hybrid/Qwen3 row logits are used by verification and MTP; Mamba has no multi-row consumer and keeps the default exact single-token path |
| Java uses `-Djllm.gdn.chunked` / `-Djllm.gdn.chunk` system properties | `JLLM_GDN_CHUNKED` / `JLLM_GDN_CHUNK` environment variables with the same defaults (on / 64, clamped) | matches the port's environment convention (`JLLM_CPU_DETERMINISTIC`, `JLLM_Q4_SIM`, …); the switch is a study/tuning knob, not a config key |

The loader's notes are preserved: `backend.kv-dtype` is ignored for Mamba (no KV cache); `backend.kv-paged` prints
its note and uses the flat path for these recurrent/hybrid families; `backend.kv-dtype` applies to Qwen3-Next's
full-attention layers only (q4 with a recent window is reduced to q8 unless the head dimension supports q4); the
recurrent state itself is always f32. No new config keys were added.

## 35.6 How it is checked

The Java oracle for these packages is Java 21 (`-XX:UseAVX=2` / the compiled classes) with tiny random checkpoints
from `scripts/make-tiny-model.py`, converted by the GGUF tools where available (`hf-to-gguf`, `gguf-tiny-write`) and
loaded with the same `GgufModel` path the engine uses. Tiny fixtures committed under `fixtures/model/gguf/`:
`tiny-granite.gguf` (3 layers: Mamba-2, attention, Mamba-2, 1 group, MoE + shared MLP), `tiny-nemotron-h.gguf`
(6 layers: Mamba-2 / attention / ReLU-squared MLP, 2 groups, `time_step_min = 0`), `tiny-jamba.gguf` (2 layers with
Mamba-1 / attention and MoE), `tiny-mamba3.gguf` (Mamba-1 with `dt_rank = auto`, `d_state = 8`) and
`tiny-qwen35-mtp.gguf` (2 layers, Gated DeltaNet + full attention, MoE plus MTP head, `vocab = 96`). `fixtures/golden/c7/` holds the Java logits, greedy ids, state formats and the
MTP draft for each; tests skip with a message when a fixture file is absent.

`cargo test -p jllm-cpu --test c7` (`13 passed`):

| test | what it checks | measured against Java |
|---|---|---|
| `scan_step_softplus_and_conv_step_match_java` | the `SmokeTest` scan / softplus / conv values (`13.5554`, `17.5`, state slides, `dt=0` keeps state) | ≤ 1e-4 absolute |
| `delta_rule_worked_example_matches_java` | `Qwen3NextChecks` worked example (`s = (1.52, 1.36)`, `o = 2.0`; β = 0.5 gives `(1.01, 0.68)`, `o = 1.15`) | ≤ 1e-6 |
| `qwen3next_real_config_shapes` | the 80B Qwen3-Next config (`hidden 2048`, 48 layers, 12 attention / 36 DeltaNet, conv 8192 × 3, state 32·128·128 = 2 MiB per layer, MoE 512 experts top 10) | exact |
| `qwen3next_and_qwen35_golden_logits`, `mamba_and_hybrid_golden_logits` | the committed golden logits / greedy ids / state format / prefix-reuse flags for `mamba`, `mamba3`, `granite`, `nemotron-h`, `jamba`, `qwen3nextmoe`, `qwen35moe`, `qwen35-mtp` | relative max logit error 1.7e-7 – 1.7e-6 (see below) |
| `mamba_and_hybrids_chunk_invariance_and_state_errors` | one call vs chunks of 5 / 7 vs token by token; wrong next position error; `pos = 0` restart; `bad forward` range error | ≤ 1e-4 relative on the 1000-token prompts, bit-identical state resets |
| `hybrid_forward_all_matches_single_token_rows` | `forward_all` rows of Granite vs single-token passes | ≤ 1e-4 relative |
| `qwen3next_chunks_64_7_loop_and_token_by_token_agree` | 150-token prompt with chunks 64 / 7 / token loop / single-token calls (`set_recurrence`) | chunks 64 ≤ 6.1e-6, chunks 7 ≤ 7.0e-7, single tokens ≤ 1.8e-6 relative |
| `qwen3next_saved_loaded_and_copied_state_are_exact` | save at exact length, refuse another length; load and `copy_state_from` continue bit-identically; state format and byte counts for f32, f16, q8, q4 (q4 recent 64) | bit-identical continuation; byte counts equal Java (`44032`, `31744`, `25984`, `35296` for tiny-qwen35-mtp) |
| `qwen3next_rollback_restores_the_first_token_state` | `checkpoint_state` → 2-token `forward_all` → `rollback_state(1)` → feed the second token equals the plain pass | bit-identical logits; verification row ≤ 1e-3 relative |
| `qwen3next_embeddings_and_custom_rope_positions` | `forward_embeds` equals token `forward` bit for bit; deepstack refused; identity / shifted / plain M-RoPE positions | bit-identical restore; shifted changes logits |
| `qwen35_mtp_head_chunks_draft_rollback_and_golden` | MTP draft equal to Java golden logits; prompt chunking (12 / 5+4+3 / single) invariant; token dependence; disabled / missing head errors; rollback restores the pending state and draft | MTP relative error 7.0e-7; chunking ≤ 1e-5 absolute; rollback bit-identical |
| `qwen3next_attention_batch_style_state_reader_paged_notes` | no save-while-serving reader; `can_save_while_serving = false` | exact flags |

Golden relative logit errors (`max |java - rust| / max |java|`): `granite` 1.7e-7, `jamba` 4.6e-7, `nemotron-h`
7.7e-7, `qwen35-mtp` 9.5e-7, `mamba` 1.20e-6, `mamba3` 1.38e-6, `qwen35moe` 1.70e-6, `qwen3nextmoe` 1.71e-6; the
greedy ids agree for every family (e.g. `qwen3nextmoe` `[85, 63, 48, 68]`, `mamba` `[9, 9, 763, 749]`, `granite`
`[9, 9, 9, 9]`, `jamba` `[725, 317, 560, 849]`). The residual is the expected float32 matmul / vector-lane
difference between Java's 4-lane M1 Vector API and the fixed 8-lane Rust kernels, not a formula difference.

Other suites after the change: `cargo test -p jllm-cpu` runs `104 passed, 1 ignored` across the crate (23 unit,
`c6b` 8, `c7` 13, `dense_families` 2 including the existing `qwen35moe` / `qwen3nextmoe` / `mamba` fixtures now
selected by `CpuModel`, `dense_golden` 25, `int8_levels` 6, `java_parity` 4, `kv_cache` 8 + 1 ignored, `kv_java` 6,
`matmul` 4, `paged_kv` 5); `cargo test -p jllm-engine --tests` passes its loader, batch-group and engine suites;
`cargo clippy -p jllm-cpu --all-targets` has no warnings in the new code and `cargo build --workspace` succeeds.
(One pre-existing `jllm-engine` example `tier_disk_study.rs` does not compile under `cargo test -p jllm-engine`
with examples enabled; it is unrelated to C7 and is reported rather than edited. The Metal C7 backend remains
WP X4.)

## 35.7 What is left and uncertain

* **Metal**: `Qwen3NextMetalBackend` / `HybridMetalBackend` / `MambaMetalBackend` are WP X4, not part of C7;
  `xtask gguf-greedy -- metal` and `examples/gguf_profile -- metal` still return their named `Unsupported` message.
* **Mamba / hybrid state saving and copying** is not supported, matching Java (only Qwen3-Next saves state). The
  hybrid/Mamba families still cannot reuse a prefix or batch mixed conversations (the engine restarts from 0).
* **Mamba-2 chunked SSD** is not implemented (the token loop is used, as in Java CPU); Nemotron-H's MoE (`E` layers)
  stays rejected by the architecture parser with the existing explicit error; no real multi-billion checkpoints were
  run here, only the committed tiny fixtures and their Java oracle.
* **Performance** of the new paths was not benchmarked beyond the functional tests; the Qwen3-Next chunked form
  currently runs per head serially (Java parallelizes heads with the shared pool). `gguf_profile` is ported and
  compiles, but it needs a real tokenizer-bearing Qwen3.5 GGUF to run because the tiny fixture vocabulary has no
  byte-level tokenizer; its output is a timing profile, not a correctness oracle. The same fixture limitation keeps
  `tiny-qwen35-mtp.gguf` from `ModelLoader::load`; MTP speculation is checked at the `Engine` level, while the
  loader/console real-backend checks use the committed tiny `llama.gguf` fixture (no multi-billion checkpoint was run).
* The `jllm-engine` example `tier_disk_study.rs` compile error noted above is outside this package and untouched.
