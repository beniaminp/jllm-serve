# 4. Model architecture: configs, layer descriptions, the `Backend` trait, the KV dtypes

Three work packages of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages) in two crates:

| Package | Java classes | Rust |
|---|---|---|
| K0 | `model/KvDtype`, `KvQ4`, `KvSparse`; the `KvSequence` the backend interface refers to | `crates/jllm-kv/src/{dtype,q4,sparse,sequence}.rs` |
| M1 | `Architecture`, `Families`, `HybridArch`, `HybridParsers`, `MambaArch`, `Qwen3NextArch`, `LayerSpec`, `Scaling`, `Rope`, `RopeTable`, `RopePositions`, `InterleavedRope`, `GemmaMath` | `crates/jllm-model/src/{arch,families,hybrid,mamba,qwen3next,layer_spec,scaling,rope,gemma_math,attention,mlp,decoder,cfg,jfmt}.rs` |
| M2 | `Decoder`, `DecoderLayer`, `LayerWeights`, `Attention`, `AttnWeights`, `Mlp`, `MlpWeights`, `Router`, `DeepSeekRouter`, `MtpFeeder`, `MambaLayer`, `HybridLayer`, `Qwen3NextLayer`, `Qwen3NextMtp`, `Backend` | `crates/jllm-model/src/{weights,deepseek_router,mtp_feeder,backend}.rs` |

The Java side is described in [docs/14](../../docs/14-model-families.md) (families, §14.12 the typed model),
[docs/05](../../docs/05-transformer-math.md) (the math of a layer and RoPE, §5.5) and [docs/07 §7.13](../../docs/07-kv-cache.md)
(the q4 cache); the plan and the reason for the `Model` / `SlotState` split are
[docs/30 §30.4](../../docs/30-rust-rewrite.md#304-the-backend-interface-and-who-owns-what) and §30.9.2. Rules:
[AGENTS.md](../AGENTS.md). The two chapters before this one: [01](01-base-json-settings.md) (JSON, which the parsers read) and
[02](02-formats.md) (`QTensor` and `TensorSource`, which the weight records hold).

| | | where |
|---|---|---|
| [4.1](#41-in-plain-words) | the idea | |
| [4.2](#42-k0-the-kv-dtypes) | `KvDtype`, `KvQ4`, `KvSparse`, the `KvSequence` placeholder | `jllm-kv` |
| [4.3](#43-m1-from-config-json-to-an-architecture) | `Architecture`, the 22 parsers, the canonical description | `families.rs`, `hybrid.rs`, `qwen3next.rs` |
| [4.4](#44-the-layer-vocabulary-and-rope) | `LayerSpec`, `Attention`, `Mlp`, `Router`, `Scaling`, `RopeTable`, a worked RoPE example | |
| [4.5](#45-m2-the-weight-records-the-router-and-the-mtp-feeder) | what a layer's tensors are and how they are checked | `weights.rs` |
| [4.6](#46-the-backend-trait-java-method-to-rust-item) | all 36 `Backend` methods and where each went | `backend.rs` |
| [4.7](#47-design-note-model-and-slotstate) | why the split, how the CPU backend (thread pool, `BatchGroup`) and Metal (one device context per model) fit | |
| [4.8](#48-what-is-different-from-java-and-why) | differences | |
| [4.9](#49-how-it-is-checked) | tests and oracles | `tests/` |
| [4.10](#410-not-done-and-uncertain) | what is left | |

---

## 4.1 In plain words

🧸 A model download contains a small text file, `config.json`, that says "this is a Llama with 32 layers, 8 key/value heads
and a RoPE base of 500000". The engine does not want to look at that file every time it runs a layer, so it reads it once and
writes the answer as **a list of layer descriptions**: layer 0 has attention with a window of 4096 and this rotary table and
a dense MLP of width 14336, layer 1 has ... From then on nobody asks "which model is this?", they ask "what does *this layer*
do?". Twenty-two kinds of `model_type` are understood; each one is a small function that knows its family's defaults.

Then comes the part that runs the model. In Java one object is both "the model" and "one conversation using it", so
`forwardBatch` could say "run these other objects too". Rust does not let one `&mut self` method also borrow other objects of
the same kind, so the object is cut in two: a **`Model`** that is shared by everybody and never changes (weights, the
description above, the thread pool or the GPU) and a **`SlotState`** per conversation (its KV cache or recurrent state). Every
pass is a method of the model that is handed the slot or slots it works on. Two slots are two borrows, so "these slots must be
different" is checked by the compiler instead of by a sentence in a comment.

The KV dtypes (`f32`, `f16`, `q8`, `q4`) and their tiny arithmetic moved to the kv crate, because the model crate must be above
it (the cycle of docs/30 §30.9.2).

## 4.2 K0: the KV dtypes

📐 `jllm_kv::KvDtype` is the enum `F32 | F16 | Q8 | Q4` with `bytes()` (4, 2, 1, 1), `row_bytes(width, heads)` and
`row_stride`. A row is `width` values of one position:

```
KvDtype::row_bytes(width = 1024, heads = 8)
  F32 4096          F16 2048          Q8  1024 + 4*8 = 1056      (values, then one f32 scale per head)
  Q4  1024/2 + 2*(1024/32) = 576      (nibbles, then one half scale per group of 32)
```

* `q8(x, scale)` is `clamp(rint(x / scale), -127, 127)` with ties to even (`f32::round_ties_even`, Java's `Math.rint`), 0 for
  scale 0, NaN gives 0.
* `q4` (`KvQ4`): `rotate` is the unnormalized Walsh-Hadamard transform of each `block(head_dim)` = lowest set bit of `head_dim`
  values (butterflies of stride 1, 2, 4, ...; applying it twice multiplies by the block size), `quantize` writes per group of
  32 `d = half(max|x| / 7.5)` and codes `clamp(rint(x / d + 7.5), 0, 15)` with byte `j` = element `j` (low nibble) and `j+16`
  (high). Worked: a group with `max|x| = 7.5` has `d = 1`; its values `-7.5 ... 7.5` get codes `0 ... 15`.
* `KvSparse` is the `backend.kv-sparse*` record with `sink_blocks`, `window_blocks`, `budget`, `layer`; with the defaults
  and 16-token blocks `budget = 1 + 16 + 64 = 81`.
* **Process-wide settings.** Java keeps `q4Recent`, `q8Rotate` (`KvDtype`) and the current `KvSparse` in `static volatile`
  fields that the loader sets once. The port keeps exactly that: two atomics and an `RwLock` behind `q4_recent()` /
  `set_q4_recent()`, `q8_rotate()` / `set_q8_rotate()`, `KvSparse::get()` / `set()`. `-Djllm.kv.q4.rotate=false`, a JVM property
  of the accuracy study, becomes the environment variable `JLLM_KV_Q4_ROTATE=false`.
* **`KvSequence` is a trait, a placeholder for K1.** `Backend.kvSequence()` and the default `memoryReport()` are all the
  backend interface needs of `kv/KvSequence.java`: `block_tokens`, `max_positions`, `length` and `pool_report()` (the
  `KvReports.pool(pool())` tree as a `jllm_base::Value`). Everything the engine does with a sequence (`adopt`, `publish`,
  `truncate`, `suspend` ...) is package K1 and is added to this trait there; the model crate will not change. `Send`, because a
  slot moves between scheduler threads.

## 4.3 M1: from `config.json` to an `Architecture`

📐 `Architecture` (the Java sealed interface) is an enum with four variants and a shared `Core`:

```
Architecture::Decoder(Decoder { core, layers: Vec<LayerSpec>, rope_tables: Vec<RopeTable> })   Llama, Mistral, Qwen2/3 (+MoE), GLM, Phi-3,
                                                                                              Gemma 2/3/4, DeepSeek-V2/V3, gpt-oss, Llama 4
Architecture::Mamba(MambaArch)            Mamba v1
Architecture::Qwen3Next(Qwen3NextArch)    Gated DeltaNet + gated attention (+ MoE with a gated shared expert)
Architecture::Hybrid(HybridArch)          Granite 4, Nemotron-H, Jamba
```

`Architecture::parse(&Value)` (`Families.parse`) does what the Java does, in this order: unwrap a multimodal wrapper
(`text_config` is merged with the wrapper's `bos_token_id`, `torch_dtype` and the union of both `eos_token_id` lists; the
`gemma3` / `gemma4` / `gemma4_unified` model types are renamed to their `_text` forms), pick the `model_type` (or, when the
key is missing, the one whose architecture class is declared), check it against `architectures`, and call that family's
function. A family function sets switches on a `Draft` (`bias`, `qk_norm`, `norms`, `window`, `pairing`, the defaults of theta
and epsilon, per-layer vectors for Gemma 4 and Llama 4 ...) and `Draft::build` resolves them into layer specs. The 22 types
are in `families::SUPPORTED`.

Every message is Java's, word for word, because the quantized cache index stores the description and the tests compare error
text. Two helpers make that possible: `cfg.rs` (`Json.num/dbl/str/bool/list/map` on a possibly missing object, and
`java_to_string` for the `{rope_type=llama3, factor=-1.0}` fragments that error messages print) and `jfmt.rs` (`%g` and `%.0f`
as Java's `Formatter` does them: six significant digits without trailing-zero removal, `1.00000e-05`, half-up rounding of the
shortest digits).

Worked example, the canonical descriptions of real configs (they are the exact strings of the Java parser, checked in
`tests/arch_golden.rs`):

```
Qwen3-0.6B   Qwen3ForCausalLM dim=1024 ffn=3072 layers=28 heads=16/8 headDim=128 vocab=151936 theta=1000000
DeepSeek-V3  DeepseekV3ForCausalLM dim=7168 ffn=18432 layers=61 heads=128/128 headDim=192 vocab=129280 theta=10000
             experts=8/256 moeDim=2048 mla(q=1536 kv=512 nope=128 rope=64 v=128) shared=1 dense=3 noaux_tc yarnx40.0
gpt-oss-20b  GptOssForCausalLM dim=2880 ffn=2880 layers=24 heads=64/8 headDim=64 vocab=201088 theta=150000 experts=4/32
             moeDim=2880 bias obias window=128 rope=yarnx32.0 sinks layers=LGLG...LG experts(clamp7.0/1.702 bias )
             router=toplogits/softmax/bias yarn-notrunc
Granite 4    ... attn(12/4 x 128 scale=0.00781250 nope) mamba2(Mamba2[heads=64, headDim=48, groups=1, state=128,
             convKernel=4, normGroups=1, dtMin=0.0, dtMax=Infinity, normEps=1.0E-5]) mult(res=0.220000) experts=6/62 ...
```

(`theta=%.0f`, `scale=%g` of a float widened to a double, and the record `toString` with `Float.toString` all appear.)

**GGUF switches.** Three config keys that never occur in a Hugging Face file are set by the GGUF loader (G1):
`jllm_gguf_interleaved_rope` (llama and Granite: q/k rows were permuted, so the table pairs `2i, 2i+1`),
`jllm_gguf_tiled_value_heads` (Qwen3.5: the model type becomes `qwen3_5`) and `jllm_gguf_grouped_ssm_norm` (Granite: the gated
norm is per group). They are constants in `arch.rs` and covered by fixtures.

## 4.4 The layer vocabulary and RoPE

📐 One layer is `LayerSpec { attn: Attention, mlp: Mlp, norms: Norms }`.

* `Attention` is `Gqa` (heads, kv heads, head dim, window, rope table index, q/k norm, biases, scale, soft cap, gpt-oss
  `sinks`, Llama 4 `chunk` / `l2_norm` / temperature, Gemma 4 `k_eq_v` / `v_norm`) or `Mla` (DeepSeek latent attention).
  `first_key(p)`, `temp_factor(p)`, `special()`, `for_context(ctx)` are the Java methods; `window`, `chunk` and `temp_floor` stay
  `i32` because a config may hold a negative one and the Java tests are `> 0`.
* `Mlp` is `Dense { hidden, act }` or `Moe { experts, top_k, moe_dim, norm_top_k, router, shared, spec }`; `Router` is
  `Softmax`, `TopLogits { sigmoid, bias }` or `DeepSeek(DeepSeek { sigmoid, top_k, n_group, topk_group, routed_scale,
  scale_always })`; `ExpertSpec` carries the gpt-oss clamp and biases and Llama 4's input weighting.
* `Norms` is `Pre`, `SandwichGlm4` or `SandwichGemma` with the checkpoint names of the norms.
* `HybridArch` has per-layer `Mixer` (`Attention | Mamba2 | Mamba1 | None`) and optional `ffn`; `kind_index(l)` is the slot of
  a layer among the layers of its own kind (KV cache or recurrent state).

`RopeTable { rotary_dim, theta, scaling, pairing, mrope, mrope_interleaved, active_pairs }` plus `Scaling` (`None`, `Identity`,
`Linear`, `Llama3`, `LongRope`, `Yarn`) become cos/sin tables in `Rope::new(table, ctx)`:
`cos[p * half + i] = (cos(p * inv_freq[i]) * amplitude) as f32`. Worked example, Llama 3.1 8B (head 128, theta 500000, `llama3`
factor 8, low 1, high 4, original 8192): `inv_freq[0] = 1.0`; `inv_freq[1] = 500000^(-2/128) = 0.81...` is a short wavelength
(below `8192 / 4`) and is kept; the long wavelengths (above `8192 / 1`) are divided by 8; the band in between is blended with
`smooth = (8192 / wavelen - 1) / 3`. `Rope::rows` fills selected rows when Qwen-VL's `RopePositions` give the positions
(`axis_of(pair)`, `position(slot, pair)`), and `rotate_interleaved` is `InterleavedRope.rotate`.

## 4.5 M2: the weight records, the router and the MTP feeder

📐 `weights.rs` holds the tensors of one layer, `LayerWeights::{Decoder, Mamba, Qwen3Next, Hybrid}`, each with a `load(&dyn
TensorSource, prefix, spec)` that reads exactly the names the converter writes (`model.layers.N.self_attn.q_proj.weight`,
`mlp.gate_up`, `mlp.experts.gate_up` or the `gate` + `up` pair stacked with `QTensor::split` ...) and a `matches(spec, dim)`
that checks every shape, so that a converted cache from an older config fails at load with `... do not match config <description>
(stale cache)` instead of as an out-of-bounds read. Java's `QTensor.rows/.cols` are the methods `rows()` / `cols()`. Optional
tensors are `Option` (biases, norms, `sinks`, `layer_scalar` defaulting to 1). `MlaWeights::kv_b_keys / kv_b_values(m,
transposed)` dequantize the two halves of `kv_b_proj` (or of the split `k_b` / `v_b` of a GGUF) in either layout; the test checks
that the fused and the split form give the same matrices. `Qwen3NextMtp::load` reads the multi-token-prediction head and falls
back to the main model's embedding, head and final norm.

`deepseek_router::select` is `DeepSeekRouter.select` (scores, group selection, top-k, renormalization, scaling; ties to the
lower index; the `exp` is the f64 `exp` rounded to f32, as `(float) Math.exp`). `MtpFeeder` keeps the bookkeeping of the head's
rows. One change: Java's feeder owns a `Head` callback into the backend; here the head is the backend's own slot, so owning it
would be a self-reference, and the methods that run rows take `&mut dyn Head`.

## 4.6 The `Backend` trait: Java method to Rust item

📐 `crates/jllm-model/src/backend.rs`. Three kinds of things: **`Model`** (the shared trait, `Arc<dyn Model>`, all pass logic),
**`SlotState`** (per-conversation state), and the facade struct **`Backend`** (`Arc<dyn Model>` + `Box<dyn SlotState>` with
the Java method names for single-slot code). Token ids are `u32`, positions and counts `usize`, `(int[] tokens, int off, int n)`
is a slice, the `null` of "no logits wanted" is `Option<&mut [f32]>`, exceptions are `jllm_base::Result` (the message of an
`UnsupportedOperationException` is `unsupported: <name> cannot ...`).

| # | Java (`Backend`) | Rust |
|--:|---|---|
| 1 | `name()` | `Model::name` |
| 2 | `contextLength()` | `Model::context_length` |
| 3 | `maxBatch()` | `Model::max_batch` |
| 4 | `forward(tokens, off, n, pos, logits)` | `Model::forward(slot, tokens, pos, logits: Option<&mut [f32]>)`; `Backend::forward` |
| 5 | `forwardAll(...)` | `Model::forward_all(slot, tokens, pos, logits_out, stride)`, default = single-token steps |
| 6 | `supportsEmbeds()` | `Model::supports_embeds` |
| 7 | `forwardEmbeds(embeds, off, n, pos, logits)` | `Model::forward_embeds(slot, embeds, n, pos, None, logits)` (the two overloads are one method) |
| 8 | `forwardEmbeds(..., deepstack, logits)` | the same with `deepstack: Option<&[&[f32]]>` |
| 9 | `supportsBidirectionalSpan()` | `Model::supports_bidirectional_span` |
| 10 | `forwardEmbedsBidirectional(...)` | `Model::forward_embeds_bidirectional` |
| 11 | `setRopePositions(from, p)` | `Model::set_rope_positions(slot, from, Option<&RopePositions>) -> Result<bool>` |
| 12 | `ropePositionsCustom()` | `SlotState::rope_positions_custom` (it is slot state) |
| 13 | `forwardBatch(members, tokens, positions, logits)` | `Model::forward_batch(&mut [BatchRow { slot: &mut dyn SlotState, token, pos, logits }])`; `Backend::forward_batch(&mut [&mut Backend], ...)` |
| 14 | `forwardMixed(Segment[])`, `record Segment(owner, tokens, off, n, pos, logits, stride)` | `Model::forward_mixed(&mut [Segment { slot, tokens, pos, logits: SegmentLogits }])`; `SegmentLogits::{None, Last(&mut [f32]), Rows { out, stride }}` replaces `logits` + `stride` (`null` / `stride == 0` / `stride > 0`); `Backend::segment(..)` builds one |
| 15 | `checkpoint(tokens: Supplier, n, cancelled: BooleanSupplier)` | `Model::checkpoint(slot, &dyn Fn() -> Vec<u32>, n, &dyn Fn() -> bool) -> Result<usize>`, default returns `n` |
| 16 | `thermalState()` | `Model::thermal_state`, default -1 |
| 17 | `supportsPrefixReuse()` | `Model::supports_prefix_reuse`, default true |
| 18 | `hasMtp()` | `Model::has_mtp` |
| 19 | `enableMtp(on)` | `Model::enable_mtp(slot, on)` |
| 20 | `mtpReady()` | `SlotState::mtp_ready` |
| 21 | `mtpDraft(token, logits)` | `Model::mtp_draft(slot, token, logits)` |
| 22 | `supportsRollback()` | `Model::supports_rollback` |
| 23 | `checkpointState()` | `Model::checkpoint_state(slot)` |
| 24 | `rollbackState(keep)` | `Model::rollback_state(slot, keep)` |
| 25 | `stateFormat()` | `Model::state_format -> Option<String>` |
| 26 | `saveState(n, WritableByteChannel)` | `Model::save_state(&slot, n, &mut dyn Write)` |
| 27 | `loadState(n, ReadableByteChannel)` | `Model::load_state(&mut slot, n, &mut dyn Read)` |
| 28 | `loadState(n, stored, in)` | `Model::load_state_prefix(slot, n, stored, input)`, default only `n == stored` |
| 29 | `canSaveWhileServing()` | `Model::can_save_while_serving` |
| 30 | `saveStateWhileServing(n, out)` | `SlotState::state_reader() -> Option<Arc<dyn StateReader>>`, then `StateReader::write(n, out)` from the other thread |
| 31 | `kvSequence()` | `SlotState::kv_sequence` / `kv_sequence_mut` (`Option<&dyn jllm_kv::KvSequence>`) |
| 32 | `memoryReport()` | `Model::memory_report(&slot) -> Option<Value>`, default = the sequence's `pool_report()` |
| 33 | `snapshotState(n)`, `interface StateSnapshot` | `Model::snapshot_state(slot, n) -> Option<Box<dyn StateSnapshot>>`; `StateSnapshot::write`; `close()` is `Drop` |
| 34 | `copyStateFrom(other, n)` | `Model::copy_state_from(dst: &mut dyn SlotState, src: &dyn SlotState, n)`; `Backend::copy_state_from(&mut self, other: &Backend, n)` |
| 35 | `greedyPipe(vocab)`, `interface GreedyPipe` | `Model::greedy_pipe<'a>(&'a self, slot: &'a mut dyn SlotState, vocab) -> Option<Box<dyn GreedyPipe + 'a>>`; `GreedyPipe::{submit(Option<u32>, pos), next, pending, drain}` (`token < 0` is `None`) |
| 36 | `close()` | `Drop` of the `Box<dyn SlotState>` (the slot's memory) and of the `Model` (the device context, the thread pool) |

Also: `static skipState(in, bytes)` is `skip_state(&mut dyn Read, bytes)` and, for a seekable source, `skip_state_seek`; the nested
`Segment` and `StateSnapshot` / `GreedyPipe` interfaces are the items named above. New: `Model::new_slot()` (replaces
`ModelLoader.newBackend` per slot) and `SlotState::{as_any, as_any_mut}` for the downcast to the backend's own type.

## 4.7 Design note: `Model` and `SlotState`

📐 **The problem.** `forwardBatch(Backend[] members, ...)`, `forwardMixed(Segment[])` and `copyStateFrom(Backend other, ...)`
pass one backend the others. With `&mut self` plus `&mut members[i]` the borrows alias, and Java's "owners must be distinct,
idle backends" is a sentence in a Javadoc.

**The split.** `Model` owns everything that is shared and never changes during a pass: the weights (`Arc<ModelWeights>`), the
`Architecture`, the thread pool, on Metal the compiled pipelines and the device context, and the pass logic. `SlotState` owns
what one conversation changes: the KV sequence (paged) or flat cache, the recurrent state of a Mamba or DeltaNet layer, the
rotary table when custom positions are set, the scratch buffers of single-slot passes, the MTP feeder. A pass is a method of the
model taking the slots: `model.forward(&mut slot, ..)`, `model.forward_mixed(&mut [Segment { slot: &mut s1, .. }, Segment {
slot: &mut s2, .. }])`, `model.copy_state_from(&mut dst, &src, n)`. Distinct slots are distinct borrows, so the rule is checked
at compile time (the `mock_backend` test builds all of these at once). A pass that must not run while another is in flight on the
same slot cannot: the pipe of `greedy_pipe` holds the `&mut` borrow until it is dropped, which is exactly the Javadoc's "no other
method may be called while steps are in flight".

**Dynamic dispatch.** The engine chooses CPU or Metal at run time, so `Model` is object-safe and the slot is a trait object; the
backend downcasts it with `as_any_mut().downcast_mut::<CpuSlot>()`. A slot of another backend (or, for `forward_batch`,
of another model) is an `InvalidArgument` error; the facade checks `Arc::ptr_eq` of the models, which is the Java "same
`ModelWeights` object" rule.

**The lender goes away.** Java's batched passes borrow the activation buffers of one member (`this`, which "must be one of the
members" for `forwardBatch` and "need not be an owner" for `forwardMixed`). Those buffers (up to `max_batch` rows of hidden
state, q, k, v, MLP and logits scratch) belong to the model in Rust, as one `BatchGroup` behind the device lock. No argument names
a lender and no rule says who it may be.

**CPU.** `CpuModel { weights: Arc<ModelWeights>, pool: ThreadPool, group: Mutex<BatchGroup>, ... }`, `CpuSlot { kv: CpuKv |
PagedKv, rope: Option<Rope>, scratch: SingleScratch, mtp: Option<MtpFeeder> }`. The thread pool is today's `ThreadPool` shared
by the slots of one weights object; it moves into the model unchanged. `forward` runs on the slot's own scratch without taking the
group lock; `forward_batch` and `forward_mixed` take the `BatchGroup` mutex for the whole pass (this is the "device lock" of
the Java `BatchGroup`, which already serializes passes), split-borrow the rows' slots for rotary, cache store and attention, and
run the projections, the MLP and the LM head on the model's batch scratch once for all rows. No new locking is introduced.

**Metal.** Java opens a `Metal` context (and compiles the shader library) in every slot's constructor. In Rust the model owns the
one device context and the compiled pipelines (`MetalModel { dev: GpuDevice, pipelines, weights_on_gpu, group: Mutex<..> }`), so
the shaders are compiled once per model, which also lets the planner see all slots at once. `MetalSlot` holds the device buffers of
the slot (KV rows, recurrent state, its rotary table) and its command-buffer state; a `GreedyPipe` borrows the slot and keeps
the argmax token on the device between steps. `forward_batch` / `forward_mixed` encode one command buffer for all rows using the
model's batch buffers under the device lock.

**What the engine sees.** `SlotPool` holds `Backend`s (a model `Arc` and a slot); single-slot code calls the same-named methods
as before, the scheduler builds `BatchRow`s / `Segment`s from `backend.slot_mut()` of the slots it picked (`Backend::segment` is a
shorthand) and calls the model once. `Backend::forward_batch` additionally refuses (returns `false`, doing nothing, like the
Java default) members of different models and members with custom rope positions.

**One departure.** Java's `saveStateWhileServing(n, out)` lets another thread read a backend's rows while the owner serves.
A `&slot` cannot cross threads while the owner holds `&mut`, so the slot hands out a detached `Arc<dyn StateReader>` (an `Arc` of
its row store) and the other thread calls `write` on it; `can_save_while_serving` stays as the capability query.

## 4.8 What is different from Java and why

* **`Backend` is two traits and a facade** (§4.6, §4.7).
* **Process-wide statics** of the KV settings are atomics / an `RwLock`; the JVM property of the q4 study is an environment variable.
* **Unsupported-model message.** Java prints the list of supported types from `Map.ofEntries`, whose order changes on every JVM
  start; Rust prints it in the order of `families::SUPPORTED`. When the config has no `model_type` and the declared architecture
  `Gemma4ForCausalLM` fits two keys (`gemma4`, `gemma4_text`), Java takes whichever the map yields; Rust takes the first listed
  (`gemma4_text`).
* **Casts.** `(int) Json.num(..)` is `as i32` (wrapping), `Number.intValue()` of a double saturates, the int multiplications that
  can overflow (`expand * hidden_size`, `n_shared_experts * moe_dim`) are `wrapping_mul`. A negative or zero size that Java
  would carry into a record is rejected by the same checks Java has; a few unvalidated values (for example a negative
  `mamba_n_heads` that happens to satisfy the product test) are `usize` in Rust, which Java keeps as negative ints. They are
  invalid configs on both sides.
* **ClassCastException.** Java throws it for a non-number inside `rope_scaling.short_factor`, `no_rope_layers` or `moe_layers`;
  Rust returns an `InvalidArgument` with a message of its own for those three.
* **RoPE tables.** `Math.cos` / `sin` / `pow` of the JVM and `f64::cos` / `sin` / `powf` of Rust's libm both claim < 1 ulp but are not
  the same function. The tables are compared against Java in §4.9: of 888 cos/sin/inverse-frequency lines of the fixtures,
  18 differ in at least one value by one ulp of the `f32` (up to 4 on macOS arm64 libm; never more), the rest are bit-identical. The one-ulp cases are
  harmless for the model (the tables are `f32` inputs of a rotation), but a test must not demand bit identity from a table
  computed in Rust.
* **`Json.dbl` for `time_step_limit`** and similar `instanceof Number` tests use `cfg::float_value` / `int_value`, which accept
  `Long` and `Double` as Java's `Number` does.
* **Tokenizer dependency.** `jllm-model`'s `Cargo.toml` no longer lists `jllm-tokenizer`: nothing in M1 / M2 uses it, and another
  package is rewriting that crate. M4 (the converter, chat template names) adds it back.

## 4.9 How it is checked

* **`jllm-kv` `tests/java_golden.rs`**: `fixtures/model/kv/kv_cases.txt` is what Java 21 printed for copies of `KvDtype`, `KvQ4`
  and `KvSparse`: 300 random and edge-case groups through `quantize` / `dequantize` (nibbles, scale bits and dequantized floats bit
  for bit, including all-zero, exact-level and half-step ties), 18 Walsh-Hadamard rotations (head sizes 32, 64, 80, 96, 128,
  256), 400 q8 values (exact halves), the row-size table of all dtypes and shapes, `parse` including error messages, the sparse
  budget. Unit tests: worked examples, error bound `d/2`, the double Hadamard identity.
* **`jllm-model` `tests/arch_golden.rs`**: `fixtures/model/arch/<name>.json` (114 configs) with `<name>.dump` from Java 21. The
  Java harness (outside the repo: copies of `Architecture`, `Families`, `HybridParsers`, ... compiled with `javac` 21 in the
  scratchpad) prints, for every config, the core fields, the canonical description, every layer's spec with the derived accessors
  (`first_key`, `temp_factor`, `for_context`, `kind_index`, `max_*`), every rope table's parameters and for each table the inverse
  frequencies for contexts 64 and 131072 and the cos/sin rows 0..7 and the last two rows of a 131072-token table, with floats
  and doubles as raw bits. The Rust test writes the same lines from its types and compares them. Inputs: the 31 configs of
  `scripts/make-tiny-model.py` (every family, plus its variants), 35 hand-written configs shaped like the Hub's (Llama 3.1, Qwen3
  dense and MoE, Qwen2.5 YaRN, Mistral, Phi-3 and Phi-4-mini LongRoPE with 48-entry factor lists, GLM, the four Gemma configs of
  `GemmaChecks`, DeepSeek-V2-Lite / V2 group-limited / V3, gpt-oss-20b, Llama 4 Scout, Granite 4, Nemotron-H, Jamba, Qwen3-Next,
  Qwen3.5 with tiled heads and M-RoPE sections, Mamba, the three GGUF switches), and 48 configs that must be rejected. 66 parse
  and are equal in every line; 48 are rejected with the same message (the supported-type list excepted, §4.8). The 18 rope lines
  that differ by up to four ulps are counted and bounded by the test.
* **`tests/gemma_checks.rs`**: `GemmaChecks.java`: scalar math by hand, and the Hub configs of Gemma 2 2B, Gemma 3 1B and 4B
  (wrapper), the transformers-5 spelling, Gemma 4 12B (proportional RoPE, K = V, per-layer head shapes) with the same assertions.
* **`tests/arch_checks.rs`**: the config-only parts of `ArchSmoke` (`quantizable`, the family structure the smoke run relies on)
  and `ArchRefCheck` (gpt-oss: window, sinks, YaRN, biased clamped experts; Llama 4: chunks, NoPE layer, temperature, identity
  table). The comparisons of logits against the transformers reference and CPU against Metal need backends and weights (C6, X3).
* **`tests/deepseek_router_golden.rs`**: 240 random router cases against Java's `DeepSeekRouter.select`, indices exact, weights
  bit for bit.
* **`tests/weights.rs`**: loading by the converter's names for ten tiny families through a map-backed `TensorSource`, every
  `matches`, the stale-cache message, the MLA halves in both layouts and from both forms.
* **`tests/mock_backend.rs`**: a mock `Model` / `SlotState` whose "cache" is the token list, so a wrong slot or position gives wrong
  logits: `forward` with and without logits and re-writing earlier positions, the default `forward_all`, `forward_batch` over four
  distinct backends equal to one-by-one, a member with custom rope positions refused, `forward_mixed` of a prefill chunk plus two
  decode segments plus a three-row verification, too many rows refused, `copy_state_from`, saving / loading / snapshotting and a
  `StateReader` used from another thread, the greedy pipe against unpipelined decoding, rollback, `memory_report`, the defaults and
  their messages for a model that implements only the required methods, four threads over one `Arc<dyn Model>`, and batched passes
  from two threads serialized by the model's lock.
* Unit tests of `jfmt` (`%g`, `%.0f`), `rope`, `attention`, `mtp_feeder` (ported from the Java semantics: rows pair a state with the
  next token, drafts, snapshots, gaps).

Counts: `cargo test -p jllm-kv` 14 (13 unit, 1 golden), `cargo test -p jllm-model` 48 (18 unit, 7 `arch_checks`, 1 `arch_golden`, 1
`deepseek_router_golden`, 5 `gemma_checks`, 12 `mock_backend`, 4 `weights`). Clippy clean for both crates.

## 4.10 Not done and uncertain

* `ModelWeights`, `ShardProvider`, `QuantFile` (M3), the converter (M4) and the GGUF mapping (G1) are other packages. The weight
  records here are what they will fill.
* `SmokeTest.java` (about 1,800 lines of config and converter checks) is not ported; the differential fixtures cover the parsers.
  Its converter and weights parts belong to M3 / M4.
* `MtpFeeder` and `deepseek_router` unit semantics are checked (the router also against Java); the feeder has no Java differential.
* The trait is designed and exercised by a mock, not by a real backend: the `CpuModel` / `MetalModel` sketches of §4.7 are plans
  for C6 and X3. Two risks to watch there: the cost of the `downcast_mut` per call on the decode hot path (a pointer comparison, but it
  is per token), and whether `forward_batch` over `&mut dyn SlotState` rows lets the CPU backend split a slot's KV from its
  scratch without extra indirection.
* `KvSequence` is a placeholder (§4.2); K1 will add its methods.
* The tokenizer crate is not a dependency of `jllm-model` for now (§4.8).
