# 19 Batched passes and speculative decoding (E3, E5)

Work packages **E3** (`BatchGroup`) and **E5** (`Speculator`, `NgramIndex`, `DraftModel`) of
[docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages). Code: `crates/jllm-engine/src/engine/batch_group.rs`
(`BatchGroup`, `Member`, `MixedConfig`, `SlotBackend`) and `engine/{speculator,speculation,ngram,draft}.rs`. The Java side
is explained in [docs/10](../../docs/10-engine-and-server.md) (§10.9 speculative decoding, §10.9b batched decoding),
[docs/17 §17.1](../../docs/17-agent-speedups.md#171-prompt-lookup-tuned-for-agents) (prompt lookup) and
[docs/25](../../docs/25-scheduler.md) (mixed passes); this chapter says what is the same, why Rust needed another shape,
and how it is checked. The engine around these pieces is in [14](14-engine.md); the `Backend` trait they plug into is in
[04 §4.6–4.7](04-model-architecture.md#46-the-backend-trait-java-method-to-rust-item); the sampler's `verify` rule is in
[06](06-sampling.md).

| | | where |
|---|---|---|
| [19.1](#191-in-plain-words) | the two ideas | |
| [19.2](#192-map-of-the-files) | Java to Rust | |
| [19.3](#193-batchgroup-one-pass-for-several-slots) | device lock, leader, window, mixed passes, pause | `batch_group.rs` |
| [19.4](#194-speculation-one-pass-for-several-tokens) | propose, verify, prompt lookup, draft model, cost model | `speculator.rs`, `ngram.rs`, `draft.rs` |
| [19.5](#195-differences-from-java-and-why) | differences | |
| [19.6](#196-how-it-is-checked) | tests, real-backend checks and what remains | `tests/batch_group.rs`, `tests/speculation.rs`, `tests/real_backend.rs` |
| [19.7](#197-not-done-and-uncertain) | what is left | |

---

## 19.1 In plain words

🧸 **Batching (E3).** A teacher answers questions from one big book. Reading a page out loud takes almost all the time;
answering one child or three children from that page costs nearly the same. In *slots* mode every child's next word is a
page reading; when three children raise their hands at once, the teacher waits a tiny moment for the others and reads
the next page once for all of them. One child alone never waits: the moment the teacher sees the hand, the page is read.
The teacher holds a single bookmark on the book while reading (`device` lock): nobody else starts a reading in the middle
of one. A question that is still being read for the first time (*prefill*) is a bigger reading of its own; it takes the
same bookmark, so the three readers never fight over the book's scratch paper.

In *mixed* mode the teacher does not wait for separate turns: each reading carries one bite of the longest question being
read plus the next word of every child already answering (and every guessed word waiting to be checked), chosen by the
pass planner of [docs/25 §25.2.3](../../docs/25-scheduler.md). A child may be told to put the book down for a moment
(*pause*): the child's page markers go back to the shelf (and may be stored away), and another child takes the seat.

🧸 **Speculation (E5).** Reading one more word of an answer is as expensive as reading a page with several words on it.
So before reading, we *guess* the next few words: either by looking for the same phrase earlier in the conversation
(*prompt lookup*), by asking a small sidekick model (*draft model*), or by asking the big model's own built-in guess head
(*MTP*). Then the big model reads the guessed words in one pass and keeps the guesses it would have made itself
(*accepted*), plus the one word it chooses where the first guess was wrong. A wrong guess costs a whole pass, so the
engine keeps score of how right the guesses are and how long the passes take, and shrinks the guess length (or stops
guessing for a while) when guessing does not pay. Greedy and sampled outputs are token-for-token and distribution-for-
distribution the same as without guessing; the proofs and the worked examples are in
[docs/10 §10.9](../../docs/10-engine-and-server.md#109-speculative-decoding).

---

## 19.2 Map of the files

| Java (`engine/`) | Rust (`crates/jllm-engine/src/engine/`) | Notes |
|---|---|---|
| `BatchGroup`, `BatchGroup.Step`, `Member`, `MixedConfig` | `batch_group.rs` | `BatchGroup` is `Clone` over an `Arc`; `Member` is a cloneable handle; `SlotBackend` is the engine's backend adapter |
| `BatchGroup.Member.requestPause / awaitPaused / resume / paused` | `batch_group.rs` + `pause.rs` | `Member` (and its shared state) implements `PauseControl`; `Engine::builder` installs it automatically for a member |
| `BatchGroup.Member.checkpoint` | `batch_group.rs` (`member_checkpoint`) | paged `PagedSequence::suspend` / `resume`, the 50 ms cancellation wait, device lock around both |
| `BatchGroup.cpuPool(int)` | — | the Rust CPU model owns its `ThreadPool` (docs/04 §4.7) |
| `Speculator`, `Config`, `Mode`, `CostModel` | `speculator.rs` | concrete `Speculation` implementation; `CostModel` is public for `CostModelCheck` |
| `Speculator` seams in `Engine` | `speculation.rs`, `engine.rs` | `Speculation` trait; `Engine::enable_speculation` / `enable_speculation_with` and `set_speculation` |
| `NgramIndex` | `ngram.rs` | exact Java wrapping `long` hash and probe order |
| `DraftModel` | `draft.rs` | `Backend` owned in `Option` so `close` drops it before `afterClose`; `propose` returns `Result` |
| `Speculator.CostModelCheck` / `NgramIndexCheck` | `tests/speculation.rs` | re-expressed with the same inputs (including Java `Random(5)`) |

`SpeculationTest` and `DraftSpecTest` are re-expressed in `tests/speculation.rs`; `BatchDecodeTest`,
`MixedSchedulerTest` and `MixedPassChecks` in `tests/batch_group.rs`, with the real CPU backend checks of all four
programs (and `PagedEngineTest`) in `tests/real_backend.rs` and the HTTP server checks in `jllm-server/tests/`.

---

## 19.3 `BatchGroup`: one pass for several slots

📐 **The queue and the leader.** A `Member` wraps one slot's `Backend`. In slots mode:

* a one-token `forward` with logits (a decode step) calls `submit`: it records `member.last_decode = now`, counts the
  *other* members that decoded within `ACTIVE_NANOS = 200 ms` (`others`), appends a `Step` to the group's pending list
  and wakes the group's condition variable;
* the caller loops until `step.done`. When it can take the device lock with `try_lock`, it is the **leader**. It waits
  (on the group condition variable) until `pending.len() >= min(others + 1, raw max_batch)` or `WINDOW_NANOS = 2 ms`
  (`jllm.engine.batchWindowMicros`, default 2000 µs) has passed. A lone slot has `others == 0`, so it never waits;
* the leader sorts the pending steps: its own step first, then by priority (`Priority.rank()`: interactive 0 before
  background 1, when `priority_order`), stable within ties; it takes at most `raw max_batch` steps and removes them
  from pending;
* if at least two steps were taken and the leader's step is first, the leader calls
  `Model::forward_batch(&mut [BatchRow { slot, token, pos, logits }])` on **one** pass. If the backend answers `false`
  (cannot batch, different model, custom rope positions) the steps run one by one with the same error handed to all of
  them if one fails (Java catches one `RuntimeException` for the batch); the counters are `batches += 1` and
  `batchedSteps += batch.len()` only for a true batched pass;
* every other caller waits for its step's `done` on the condition variable (polling every 1 ms), then learns its result
  or error. Releasing the device lock wakes every waiter so the next step may become leader.

Worked example, three slots A, B, C all generating, `max_batch = 16`, default 2 ms window:

```
A submits step A1 (pos 12)  -> tries device lock -> leader, others = 2 (B and C decoded recently) -> waits for 3 steps
B submits step B1 (pos 8)   -> try_lock fails -> waits
C submits step C1 (pos 20)  -> try_lock fails -> waits -> pending has 3 -> A wakes
A runs forward_batch([A1, B1, C1])      batches = 1, batchedSteps = 3
A/B/C copy their own logits out of the step's owned buffer and continue
```

`stats()` returns `[batches, batchedSteps]`. `mixed_stats()` returns `[mixedPasses, riderRows, trimmedChunks, verifyRuns]`.

**Priorities at the lock.** With `priority_order` on, an interactive step increments `interactiveWaiting` while it
queues or leads, so a background step does not become leader while an interactive one waits (it may still ride in the
interactive leader's batch; it polls `try_lock` for at most `BACKGROUND_MAX_WAIT_MS = 2000 ms`,
`jllm.engine.backgroundMaxWaitMs`, then queues normally). Interactive waits use the fair mutex in order. The Java
`device.isHeldByCurrentThread()` reentrancy check is kept with a thread-local list of held group addresses.

📐 **Mixed passes** (`enable_mixed(MixedConfig { budget, reserve, min_chunk, age_promote, background_cap })`). Every
`forward` (any `n`) and every `forward_all` verification run with `n <= raw max_batch` joins the same queue. The leader
builds `PassPlanner::Item`s from the pending steps:

```
kind = stride > 0 ? Verify : n == 1 && logits wanted ? Decode : Chunk
rows = n - step.ran            (a chunk may have been run in parts)
rank = Priority.current().rank(), enqueued = step's queue time
budget = cfg.budget > 0 ? min(cfg.budget, raw max_batch) : raw max_batch
```

`PassPlanner::plan` ([docs/25 §25.2.3](../../docs/25-scheduler.md), implemented in `planner.rs`) returns the chunk
first (trimmed to the leftover budget when that is at least `min_chunk` or the chunk itself), then the riders by
effective class and arrival; aging lowers a class one per `age_promote` nanoseconds; a class-0 rider caps a lower-class
chunk at `background_cap` rows; if nothing fits, the oldest item goes alone. Each pick becomes a `Segment`:

```
tokens  = step.tokens[off + ran .. off + ran + rows]
pos     = step.pos + ran
logits  = stride > 0          -> SegmentLogits::Rows { out, stride }
          else last row       -> SegmentLogits::Last(out)   (only if the step wants logits)
          else                -> SegmentLogits::None
```

The pass itself (`m > 1 && some step not a decode`) calls `Model::forward_mixed(&mut segments)` on the leader's model.
If the backend returns `false` or an error, `runApart` batches the decode rows with `forward_batch` when there are at
least two of them and runs every other segment alone with `forward_all` (stride > 0) or `forward`; an error belongs to
the step that caused it, the other steps still finish. A chunk that was trimmed is put back at the end of pending with
its `ran` advanced; its caller keeps waiting. Counters: `mixedPasses` and `riderRows` when a chunk was first and `m > 1`,
`trimmedChunks` when a chunk first runs in parts and still has rows left, `verifyRuns` for each verify segment in a true
`forward_mixed` pass, and `batchedSteps` for decode rows in a true mixed pass plus rows in the apart `forward_batch`.

One subtle point, kept from Java: in mixed mode a one-token `forward` at the end of a cached prompt is a `Decode` step
(`n == 1` with logits), so it rides in the same batch as another slot's decode step rather than starting a pass of its
own.

📐 **Pausing.** `Member::request_pause()` checks that the group is mixed and the slot's cache is a suspendable paged
sequence (sharing on and `shareable`), then sets `pauseRequested`. At the next checkpoint (between prefill chunks and
between decode steps, `Engine` calls `SlotBackend::checkpoint`) `member_checkpoint`:

1. returns `n` when no pause was requested, or the cache is not paged/suspendable, or `n == 0` (the model's own
   `checkpoint` is not called for a member, exactly as `Member.checkpoint` overrides it in Java);
2. calls the `tokens` supplier, takes the device lock and `PagedSequence::suspend(tokens, n)` (full blocks are published
   and released to the pool, only the partly filled tail block is retained);
3. sets `paused`, notifies, and waits while `pauseRequested && !cancelled()`, in 50 ms slices so a client that leaves is
   noticed;
4. clears `paused`/`pauseRequested`, takes the device lock again and `PagedSequence::resume(held, tokens)`, returning the
   number of valid positions (the engine recomputes any rows the pool could not bring back). The resumed sequence
   reports `blocks() <= 1` while paused, as `MixedSchedulerTest` checks.

`await_paused(ms)` waits on the group condition variable until `paused` or the deadline (the slot pool uses 25 ms
slices up to `PAUSE_WAIT_MS = 3000`); `resume()` clears `pauseRequested` and wakes the waiter. `Engine::builder`
installs the member's `PauseControl` into the engine, so `SlotPool`'s preemption path calls it without knowing about
`BatchGroup`.

**`SlotBackend` instead of `Member implements Backend`.** In Java `Member` *is* a `Backend` and is passed to `Engine`.
In Rust `Backend` is a concrete struct (`Arc<dyn Model>` + `Box<dyn SlotState>`); a member has to share that struct
with whichever thread is leader. `SlotBackend` is a small enum:

```rust
pub enum SlotBackend { Plain(Backend), Member(Member) }
```

`Engine::builder(impl Into<SlotBackend>, …)` accepts either. `Member` holds `Arc<MemberShared>`, and `MemberShared`
holds the slot's `Backend` behind a `parking_lot::Mutex`; every `SlotBackend` method takes that mutex for the duration of
one operation (`with_slot_mut`, `with_slot`, `paged`, `paged_ref`, `forward`, `forward_all`, `save_state`,
`load_state`, `snapshot_state`, `copy_state_from`, MTP, …). The leader's pass locks the members it uses in step order,
takes disjoint `&mut dyn SlotState` references from the guards, and calls `Model::forward_batch` / `forward_mixed`
directly. `Member::max_batch()` subtracts the `reserve` given to `join_with_reserve`; `Engine` uses
`SlotBackend::max_batch()` for its prefill chunk and decode batch sizes, so the reserve stays free for riders just as
`Member.maxBatch()` hides it in Java. `join`/`join_with_reserve` return a cloneable handle; a drop registration removes
the member from the group when the last handle is gone (Java `Member.close`).

**Error sharing.** Java throws the same `RuntimeException` object to every step of a failed batch. Rust errors are not
`Clone`; a failed pass is copied into an internal `ErrorSnap` (variant plus message/IO kind) and rebuilt for each
waiting caller, preserving the message and error class.

---

## 19.4 Speculation: one pass for several tokens

📐 **The step.** `Speculator` implements `Speculation::step(backend, tok, pos, ctx, remaining, sampler, con)`. `tok`
has already been emitted and added to the history (`on_token`), and is about to be fed at `pos`. `remaining` is how many
tokens may still be generated. With `want = min(want_base, remaining - 1, ctx - pos - 1)`:

1. **Draft** `m <= want` tokens into `drafts`:
   * `Ngram`: `lookup(want)` (below);
   * `Draft`: `DraftModel::propose` (below);
   * `Mtp`: if `backend.mtp_ready()`, `backend.mtp_draft(tok, mtpLogits)`, take the argmax over `0..min(vocab, stride)`.
2. **Constraint** (when `con` is given): copy the constraint into `forks[0]` and check each drafted token in order:
   stop ids require `can_end()`, others `allows(d)`; after each accepted draft copy the previous fork, `accept(d)` and
   stop at `must_end()`. `m` is cut at the first refusal; if no draft survives, return `false` (plain step). Copies
   protect the caller's constraint; a constraint whose `copy()` returns `None` also falls back to a plain step.
3. **Verify** in one pass: if MTP, `backend.checkpoint_state()`; then
   `backend.forward_all(&[tok, d1..dm], pos, rows, stride)`.
4. **Decide** rows `j = 0..=m` (row `j` is the target distribution after `tok, d1..dj`): copy the row out, then
   `sampler.verify(row, d_j)` for `j < m` (with a constraint: `verify_constrained` against `forks[j]` and `stop_ids`), or
   `sampler.sample` / `sample_constrained` for `j == m`. A negative token stops (the constraint allows nothing). If a
   draft is accepted (`s == drafts[j]`), `acc++`; a stop id ends there; otherwise `sampler.accept(s)` lets the penalties
   see it before the next row, then continue. The first disagreement stops the loop and its sampled token is the
   correction. MTP rolls the recurrent state back to `acc + 1` when `acc < m`.
5. **Bookkeeping**: `cost.acceptance(acc, examined)`, adaptive length `kNow` (if the whole draft was accepted,
   `kNow = min(maxDrafts, max(kNow, 2m))`, else `max(1, min(kNow, acc + 1))`), misses/cooldown (a zero-accepted pass
   backs off 1, 3, 7, 15 plain steps), `preAccepted = acc`, `newPos = pos + 1 + acc`,
   `draftedTotal += m`, `acceptedTotal += acc`, `ready = [decided tokens]`, return `true`.

Worked example (`VOCAB = 40`, `k = 5`, `ngram_min = ngram_max = 3`, `want = 3`): history `1 2 3 4 5 6 1 2 3`, and
after emitting token `tok` at `pos`, the 3-token suffix ending at the end is `1 2 3`, whose earlier occurrence ends at
index 2; `lookup` proposes the first 3 tokens that followed it, `d1..dm = [4, 5, 6]`. The target runs one `forward_all`
of four tokens
`[tok, 4, 5, 6]`; rows 0..2 are compared with the drafts and accepted while equal; the first row whose argmax differs
yields the target's own token and the loop stops. If all three were accepted, three extra tokens came out of one pass;
the next pass may try `kNow = min(5, max(kNow, 6)) = 5` drafts. If none was accepted, `misses` becomes 1 and the next
`1` step is plain; then 3, 7, 15 if nothing is accepted again.

**Prompt lookup (`NgramIndex`).** `on_token` appends the token and, once `len >= 2`, adds all n-grams ending at
`len - 2` (never the suffix being looked up), so the search can find the same phrase earlier without matching the
history against itself. The hash of `(end, n)` is Java's:

```
x = 0x9E3779B97F4A7C15 · (n + 1)                    (wrapping u64)
for i in end-n+1 ..= end:
    x = (x XOR (h[i] + 1 as i32 widened to i64)) · 0xBF58476D1CE4E5B9   (wrapping)
    x XOR= x >>> 31                                  (logical shift)
key = x == 0 ? 1 : x                                 (0 marks an empty slot)
```

An open-addressing table of `1 << 12` slots, grown at 50 % load, stores the latest end for each n-gram; a hit checks
the history tokens (a collision costs a miss). `find(h, end, n)` returns the latest earlier `e < end` or `-1`;
`truncate(h, len)` rebuilds the table over `0..=len-2` when the history is cut back to a prefix for the next request.
`lookup(want)` tries `n = min(ngram_max, len - 1)` down to `ngram_min`; a match `e` must be more recent than the window
(`min = len - 1 - window` when `window > 0`, else `-1`) and copies `hist[e+1 .. e+1+min(want, len-1-e)]`. Worked
example, `hist = 1 2 3 4 5 6 1 2 3`, `ngram_min = 3`, `ngram_max = 3`, `len = 9`, `want = 5`: the suffix ending at
`end = 8` is `1 2 3`; its latest earlier occurrence ends at `e = 2`, so `m = min(5, 9 - 1 - 2) = 5` and the copy is
`hist[3..8] = 4 5 6 1 2` (the phrase that followed the earlier occurrence, whose last two tokens repeat the current
suffix). The invariant checked by `NgramIndexCheck` is: the returned `e` is always a real earlier occurrence
(`h[e-j] == h[end-j]`) and is the latest one whenever the table was not overwritten.

**Draft model (`DraftModel`).** It owns its own `Backend` and a `fed` list of the tokens its cache holds. `propose(hist,
len, want, out, vocab, stopIds)` first trims `want` to `ctx - len - 1` (0 when the draft's context is full), finds the
common prefix of `fed[..fed_len]` and `hist[..len-1]` (the last history token is always re-fed because its logits are
needed), and then:

* plain path: feeds chunks of at most the draft's `max_batch` from the common prefix through `len` (last chunk with
  logits), takes the argmax over `0..min(vocab, vocab_size)`, emits it, and while `m < want` feeds that token at
  `fed_len` and repeats; a stop token ends the proposal early;
* pipelined path (when `Model::greedy_pipe` returns a pipe, Java `jllm.engine.draftPipeline`): prefills up to
  `len - 1`, submits the last history token, then for each draft `j`: queues the next step (`None`, i.e. feed the argmax
  of the previous step at `len + j`) *before* reading step `j`, appends the token to `out`/`fed`, and drains the pipe if
  it is a stop token. The pipe is probed before the prefill and recreated after it because a Rust pipe borrows the slot
  mutably; the proposal sequence is identical (`draft_model_pipeline_and_plain_paths_propose_the_same_tokens`).

**Cost model (`CostModel`).** With acceptance probability `α` per position, a pass of `k` drafts produces on average
`E(k) = 1 + α + … + α^k` tokens (the accepted prefix plus the target's own) and costs `k·d + V(k+1)` where `d` is a
draft step time and `V(n) = a + b·(n − 1)` the verification pass time. `best_k(max)` maximizes
`E(k) / (k·d + a + b·k)` over `k = 1..max`, returns `0` when none beats plain decoding `1/p` (`p` the plain step time),
and `-1` before two verification passes and a draft measurement exist. Measurements decay (`DECAY = 0.9`):

```
acc = DECAY·acc + accepted          exam = DECAY·exam + examined
α = clamp(acc / exam, 0, 0.99)      priors: acc = 1.2, exam = 2.0  (α = 0.6, 2 positions)
d = first draft time per step, then 0.8·d + 0.2·new
p = first plain step, then 0.8·p + 0.2·new
V: weighted least squares over passes with x = n - 1:
   if var(x) > 0.25: b = cov(x, y)/var(x), a = mean(y) - b·mean(x)
   else if p > 0: a = min(p, mean(y)), b = mean(x) > 0 ? (mean(y)-a)/mean(x) : 0.36·a
   else: a = mean(y)/(1 + 0.36·mean(x)), b = 0.36·a
   if a is NaN or <= 0: a = max(mean(y)/(1 + mean(x)), 1); b = max(0, b)
```

`jllm.engine.adaptiveDraft=false` turns the cost-based length off (the doubling rule decides);
`jllm.engine.adaptiveNgram=false` turns the prompt-lookup gate off. The gate is on only when
`mode == NGRAM && adaptiveDraft && adaptiveNgram` (Java's `gated` uses both properties); while gated, a draft cost of
0 is entered, and a cost-model answer of `0` pauses lookups: every `PROBE_EVERY = 4`th decision tries a pass anyway,
and `strongMatch()` forces a try when the full `ngram_max` suffix occurred earlier in the window (the text is being
copied). `plainStep(nanos)` feeds `p` from the engine's plain steps. `CostModelCheck` fits synthetic costs and checks
the picked `k` against brute force.

**MTP mode.** When the mode is `MTP`, the constructor checks `has_mtp() && supports_rollback() && max_batch() >= 2`
and turns the head on (`enable_mtp(true)`); a step proposes one token from `mtp_draft`, checkpoints the state before
`forward_all` and calls `rollback_state(acc + 1)` when the draft was rejected. `Speculator::supported` refuses
speculation on a backend whose `supports_prefix_reuse()` is false (a recurrent state cannot be rewound), and MTP only
accepts a backend with the head and rollback.

**Environment switches.** Java system properties become environment variables (same defaults; camelCase is split with
underscores and the old concatenated spelling is also accepted):

| Java `-D` | Rust env | Default |
|---|---|---|
| `jllm.engine.batchWindowMicros` | `JLLM_ENGINE_BATCH_WINDOW_MICROS` | 2000 µs |
| `jllm.engine.backgroundMaxWaitMs` | `JLLM_ENGINE_BACKGROUND_MAX_WAIT_MS` | 2000 ms |
| `jllm.engine.adaptiveNgram` | `JLLM_ENGINE_ADAPTIVE_NGRAM` | true (only `"false"` turns it off) |
| `jllm.engine.adaptiveDraft` | `JLLM_ENGINE_ADAPTIVE_DRAFT` | true |
| `jllm.engine.specDebug` | `JLLM_ENGINE_SPEC_DEBUG` | false (`"true"`, case-insensitive) |
| `jllm.engine.draftPipeline` | `JLLM_ENGINE_DRAFT_PIPELINE` | true |

`SpeculatorOptions` and `BatchGroup::with_timing` / `DraftModel::new_with_pipeline` let tests set the same switches
without mutating process-wide env in parallel tests.

**Engine integration.** `Engine::enable_speculation(cfg, draft)` / `enable_speculation_with(cfg, draft, options)`
mirror `Engine.enableSpeculation`: `OFF` returns `false`; an unsupported backend prints the same note, closes the draft
and returns `false`; otherwise the engine locks, builds the concrete `Speculator` with `stride = model.vocab_size`,
`vocab = min(model.vocab_size, tokenizer.vocab_size)` and the engine's stop ids, closes any old speculator and installs
it. `Speculation::step` receives the engine's `&mut SlotBackend`, so a batched `forward_all` in a `Member` queues a
`Verify` step and is verified in a mixed pass (`MixedSchedulerTest`'s speculation case). The decode loop's existing
hooks (`begin`, `on_token`, `ready`, `pre_accepted`, `new_pos`, `plain_step`, `close`) are unchanged.
The engine never combines the greedy `GreedyPipe` with a speculator, as before.

---

## 19.5 Differences from Java and why

| Java | Rust | Why |
|---|---|---|
| `Member implements Backend`, inner `Backend` shared directly | `SlotBackend` enum (`Plain` / `Member`); inner `Backend` behind a `Mutex` | safe shared access for the leader thread; two `&mut` borrows cannot alias |
| Step holds the caller's `float[] logits` | Step owns a `Vec<f32>`; the caller copies its slice out after waking | a borrowed buffer cannot cross threads without `unsafe` |
| Same `RuntimeException` thrown to every step | `ErrorSnap`, rebuilt per caller | Rust errors are not `Clone` |
| `ReentrantLock` with `isHeldByCurrentThread()` | `ReentrantMutex` plus a thread-local list of held group addresses | same reentrancy and polling for priority |
| `Object.wait` / `notifyAll`, interrupt restores | `Condvar::wait_for` on the group state; the 50 ms pause loop polls cancellation | no interrupts; docs/30 §30.6 |
| `BatchGroup.cpuPool(threads)` | removed | `CpuModel` owns the shared thread pool (docs/04 §4.7) |
| `Member.greedyPipe` returns the inner pipe while alone | `SlotBackend::greedy_pipe` builds a `MemberGreedyPipe` when `members.len() == 1`: the model-side pipe state is owned (`Model::greedy_pipe_state`/`_submit`/`_next`/`_pending`/`_drain`) and `submit` lends the slot from the member mutex | a Rust `GreedyPipe` cannot hold a `MutexGuard` across calls; owned pipe state restores the lone-member GPU run-ahead safely. With two or more members it returns `None` as Java does |
| `Member.saveState/loadState/snapshotState/copyStateFrom/...` lock the device | same device lock in `SlotBackend`; `load_state_prefix` locks too | virtual default `loadState(n, stored, in)` in Java ends up in `Member.loadState` |
| `requestPause` reads `inner.kvSequence()` without the device lock | try-lock the member; use a `suspendable_hint` (set at join and updated on a successful try-lock) while a pass holds the mutex | same non-blocking check without `unsafe` (`request_pause` may be called while the slot is mid-pass) |
| `Speculator` holds the target `Backend` and calls it | target is passed to every `Speculation::step` (`&mut SlotBackend`) | the engine owns the backend under its lock; `Speculation` is installed in `Core` |
| `DraftModel` is shared between engines in `SpeculationTest` | one owned `DraftModel` per engine; `close` (or `Drop`) drops the backend before `afterClose` | Rust ownership; the Java test reused one draft across engines without closing them |
| `draft.propose` throws on backend error | returns `jllm_base::Result<usize>` and `step` propagates it | no unchecked panics in the engine |
| `draftPipeline` pipe created before history prefill | pipe probed, dropped, prefill chunks, pipe created again | a Rust pipe borrows the slot mutably; creation is side-effect free |
| `System.getProperty` read per `Speculator`/`DraftModel` | env read at construction; `SpeculatorOptions` / `new_with_pipeline` for tests | `std::env::set_var` is `unsafe` in Rust 2024 and parallel tests race on the environment |
| `Engine` calls `backend.maxBatch()` | `Engine` calls `SlotBackend::max_batch()` (member `reserve` hidden) | needed so mixed riders have buffer room |
| `TokenConstraint.copy()` always exists | `copy() -> Option<Box<dyn TokenConstraint>>`; `None` makes `step` return `false` (plain constrained step) | Rust trait has optional copy for constraints that cannot clone |
| MTP/recurrent support checked in `enableSpeculation` | `supported_mode` + `Engine::enable_speculation(_with)` | same checks and notes |
| Mixed scheduler needs `BatchGroup` members | `SlotPool` still takes `mixed: Option<admission::Config>`; a member engine already has its `PauseControl` installed | keeps existing tests and the E2 API; the caller decides mixed as before |

`unsafe` is forbidden in all these modules (`#![forbid(unsafe_code)]`); the engine's `Backend` trait was not changed.

---

## 19.6 How it is checked

`cargo test -p jllm-engine` (the new files are `tests/batch_group.rs` and `tests/speculation.rs`; all tests of the crate
must pass, many against the deterministic position-chained mock of `tests/mock/mod.rs`). The mock now implements
`forward_batch` and `forward_mixed` too: its row at a position is the rolling hash of the token prefix, so a wrong slot,
position, segment offset, trim or rollback shows up as different logits, and the shared pass is bit-identical to the
lone steps.

**`tests/batch_group.rs` (8 tests, E3) and `tests/real_backend.rs` (11 tests, real CPU):**

| Test | Java source / what it checks |
|---|---|
| `batched_decode_gives_the_same_answers_and_counts_shared_steps` | `BatchDecodeTest.run`: three member engines give their alone greedy tokens when run together; `group.stats()[1]` grows (shared decode steps); member count 3 |
| `batch_decode_test_on_real_cpu_backend_through_the_loader` | `BatchDecodeTest` on the real `CpuModel` loaded from `llama.gguf` through `ModelLoader` + `SlotPool`; greedy answers equal alone and shared decode passes grow |
| `forward_batch_logits_equal_lone_forward_bit_for_bit_on_the_mock` | `BatchDecodeTest.int8Rows` expressed on the mock: lone `forward` logits and `Backend::forward_batch` logits have the same raw bits; a model that answers `false` does nothing |
| `int8_batched_rows_match_lone_steps_on_the_real_cpu_backend` | `BatchDecodeTest.int8Rows` on the real CPU backend with int8 activations: `forward_batch` rows equal single-token logits bit for bit; `configure_batch_int8_rows` path |
| `mixed_passes_give_the_same_answers_riders_and_pause_resume` | `MixedSchedulerTest`: paged slots, long prompt prefills while two chats decode; answers equal alone; `mixedStats` shows passes and rider rows; a cached prompt's one-token final forward batches; a paused member suspends, resumes and gives the alone answer |
| `mixed_forward_segments_equal_the_alone_run_to_the_bit` | `MixedPassChecks`: the `SCRIPT` and `ALT` conversation scripts (prefill chunks, decode, a 3-row verification), larger segments first; every logits row equals the alone run (diff 0, bound `1e-4·max + 1e-5`), same arg max, all rows bit-identical |
| `mixed_passes_verify_speculative_drafts_together` | `MixedSchedulerTest.speculationCheck`: three slots with prompt-lookup speculation on a repeated script; drafts accepted, `verifyRuns` grows (verified in shared mixed passes), answers equal alone |
| `paged_engine_same_as_flat_logits_and_greedy_tokens` | `PagedEngineTest.sameAsFlat`: real CPU flat vs paged (`f32`, `f16`, `q8` rotated) prefill/decode/rewind/verification logits bit-equal; same saved-cache format; greedy tokens equal |
| `paged_engine_sharing_fork_rewind_and_retry` | `PagedEngineTest.sharing`: 3 slots share one `KvPool`; the second reuses the 112-token prefix without storing it twice; retry reuses the whole prompt; a mid-block fork copies on write; both conversations still equal flat |
| `paged_engine_eviction_spill_and_speculation` | `PagedEngineTest.evictionAndSpill` + `speculation`: 30-block pool evicts, spills and reloads via `FileSpill`; prompt-lookup speculation on the paged cache equals flat |
| `paged_engine_batched_slots_answer_like_flat` | `PagedEngineTest.batched`: three mixed `BatchGroup` slots on a shared paged pool answer like flat; shared batch steps grow |
| `paged_engine_saved_caches_round_trip` | `PagedEngineTest.savedCaches`: flat save loads into paged, paged snapshot save while serving loads into flat, continuations match |
| `ngram_speculation_through_loader_matches_plain` | `SpeculationTest` prompt-lookup on real CPU: drafts proposed, greedy answer equals plain |
| `draft_speculation_through_loader_self_draft_matches_plain` | `DraftSpecTest` (a) on the tiny model: self draft gives plain greedy and proposes drafts |
| `draft_speculation_misleading_draft_matches_plain` | `DraftSpecTest` (b) `Misleading` backend hiding the argmax every third position: output equals plain greedy with rejection (`drafted > accepted`) |
| `mixed_scheduler_speculation_shared_verification` | `MixedSchedulerTest.speculationCheck`: 3 mixed slots, prompt-lookup drafts verified in shared mixed passes (`verifyRuns` grows), answers equal alone |
| `mixed_scheduler_real_cpu_answers_pause_resume` | `MixedSchedulerTest.run` + `pauseCheck` on real CPU mixed slots: mixed stats, cached-prompt re-asks, pause/resume answer equals alone (tiny model completes too quickly to require shared rider rows; assertion only logs counters) |
| `mtp_speculation_on_tiny_qwen35_mtp_through_engine` | `GgufQwenNextTest` MTP: real `CpuModel` with MTP head drafts through `Engine::enable_speculation(Mtp)`, greedy output equals plain (tiny fixture tokenizer built for the Engine) |

**`tests/speculation.rs` (8 tests, E5):**

| Test | Java source / what it checks |
|---|---|
| `ngram_index_matches_brute_force_like_java` | `NgramIndexCheck.run`: Java `Random(5)` (48-bit LCG ported), 20 trials × 2 phases (prefix truncate and regrow) × 1500 tokens × n = 2..8 against brute force: 0 mismatches |
| `cost_model_fits_the_pass_cost_and_picks_the_fastest_length_like_java` | `CostModelCheck.run`: synthetic fit `a = 39.2 ms, d = 8 ms`, `b` 0.55·a / 0.1·a, α 0.6 / 0.9 / 0.98, brute-force best `k` over 1..16; lookup-gate cases (CPU-like 6 + 0.5·(n−1), Metal-like 1 + 0.4·(n−1)); failing drafts pause; `forgetAcceptance`; new model returns −1 |
| `sampler_verify_follows_the_target_distribution` | `SpeculationTest.samplerVerify`: 3 drafts × 200,000 seeded draws, max deviation < 0.006 from `p` and acceptance probability `p(draft)`; top-k cut keeps the result in the set; greedy returns the argmax |
| `speculation_engine_matches_plain_tokens` | `SpeculationTest.engine`: the fake position-chained backend (logits depend on the token array), both `forwardAll` implementations; 4 prompts greedy equal plain, accepted drafts save `forwardCalls` one-for-one, follow-up request reuses the cache and equals a fresh run; max_tokens 1/2/3/7/20; repetition/frequency penalties equal; sampled 3-token distribution over 20,000 runs (total variation < 1.35× noise + 0.01); recurrent backend refused; misleading draft model greedy equal plain |
| `draft_speculation_misleading_and_self_draft_equal_plain` | `DraftSpecTest` parts on the fake backend: a draft hiding its best token at `p % 3 == 1` gives the plain greedy tokens with `drafted > accepted`; a correct self-draft gives the plain tokens with `drafted > 0`; `adaptiveDraft=false` path |
| `draft_model_pipeline_and_plain_paths_propose_the_same_tokens` | `DraftModel` pipelined and plain paths with the mock `GreedyPipe`: identical proposals, pipe used only in the pipelined one |
| `speculation_under_a_constraint_gives_the_plain_constrained_tokens` | `ToolCallTest`-style engine part: a constraint allowing only one token cuts drafts and verifies constrained rows; output equals plain constrained output, drafts > 0 |
| `mtp_mode_needs_a_head_and_a_rollback_capability` | `GgufQwenNextTest` support check: a backend without an MTP head refuses the MTP mode |

**Existing tests** (E1/E2/E4 and sampling/constraints) continue to pass unchanged; `engine_mock`'s `OracleSpec` now takes
`&mut SlotBackend` in the `Speculation` trait signature. `tests/mock/mod.rs` gained `forward_batch` / `forward_mixed` and
the two switches `forward_batch_ok` / `forward_mixed_ok`.

Commands before hand-off:

```
cargo build --workspace
cargo test -p jllm-engine
cargo clippy -p jllm-engine --all-targets
```

---

## 19.7 Not done and uncertain

* **Real-backend coverage** is now run through the loader/engine/console on the committed tiny `llama.gguf` and
  `tiny-qwen35-mtp.gguf` fixtures: `BatchDecodeTest` (real CPU + int8 rows), `MixedPassChecks` (mock segment scripts
  plus `c6b` mixed pass on the real tiny Qwen3 model), `PagedEngineTest` (real flat/paged equality, sharing, spill,
  batched slots, saved caches, speculation), `SpeculationTest`/`DraftSpecTest` (n-gram, self draft and misleading
  draft), `MixedSchedulerTest` (mixed speculation shared verification and pause/resume) and `ServerSlotsTest` over HTTP
  (`jllm-server/tests/real_api.rs`, `console.rs`). The Qwen3-0.6B weights the Java programs use are missing from
  `fixtures/cache`; only the tiny fixtures run here, so real-model prefills are milliseconds and a few timing-sensitive
  shared-rider assertions are log-only rather than forced. No 24 h soak or real-Metal mixed run was done.
* **MTP through `ModelLoader`** is not run on `tiny-qwen35-mtp.gguf`: that fixture's 96-token vocabulary has no
  byte-level tokenizer for `ModelLoader::prepare` (the same limitation noted in chapter 35), so the Engine-level MTP
  check builds its small tokenizer directly; real Qwen3.5 MTP weights are absent. The `ModelLoader::load` MTP refusal
  and positive path on a tokenizer-bearing model remain to be checked when a real checkpoint is available.
* **`Member::greedy_pipe`** now delegates to the inner pipe while the member is alone (`members.len() == 1`) through
  owned pipe state, matching Java; the Metal pipe is wired this way. A model that only implements the older borrowed
  `Model::greedy_pipe` (CPU dense, test mocks) still returns `None` from a member and runs the plain decode loop.
* **`request_pause`'s `suspendable_hint`** is refreshed at join and whenever the try-lock succeeds; if a member is in
  the middle of a pass while `set_shareable(false)` (a picture) or pool sharing changes, `request_pause` could answer
  from the previous hint. Java reads the concurrent sequence directly.
* **`BatchGroup.cpuPool`** is not ported (the Rust CPU model owns its pool); the loader wraps engines in a
  `BatchGroup` member (`ModelLoader::batched`) and the server passes the admission config to `SlotPool`.
* Timing-dependent behaviour (`WINDOW_NANOS` waiting, priority polling, the 50 ms pause cancellation slice) uses real
  time as Java does; tests use a 20 ms window or the tiny model and check counters/tokens, not exact timing.
