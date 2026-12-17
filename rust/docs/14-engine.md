# 14 The engine: generation loop, slots, scheduler policy, saved conversations

Module `jllm_engine::engine` (crate `crates/jllm-engine`, `src/engine/`): the port of the Java package `engine/` for the
work packages **E1** (`Engine`, `TokenLogprob`, `Priority`), **E2** (`SlotPool`, `Admission`, `PassPlanner`) and **E4**
(`CacheFile`, `MediaPrompt`). The Java side is explained in [docs/10](../../docs/10-engine-and-server.md) (§10.1 the loop,
§10.2 the prefix cache, §10.3 stop strings, §10.4 cancellation and the lock, §10.9c slots, §10.14 priority),
[docs/17](../../docs/17-agent-speedups.md) (§17.2 slots that share a prefix, §17.3 saved conversations) and
[docs/25](../../docs/25-scheduler.md) (the queue and the pass planner). This chapter does not repeat that; it says what is the
same, what is different in Rust and why, and how it is checked. Batched passes (`BatchGroup`, E3) and speculation (E5) plug in
through two small traits described in [14.7](#147-the-two-seams-e3-and-e5).

Contents: [14.1 In plain words](#141-in-plain-words) · [14.2 Map of the files](#142-map-of-the-files) ·
[14.3 One request, step by step](#143-one-request-step-by-step) · [14.4 Locks, cancellation, errors](#144-locks-cancellation-errors) ·
[14.5 Slots and the queue, worked example](#145-slots-and-the-queue-worked-example) ·
[14.6 Saved conversations, byte by byte](#146-saved-conversations-byte-by-byte) · [14.7 The two seams](#147-the-two-seams-e3-and-e5) ·
[14.8 API for the server (SV2) and the CPU backend (C6)](#148-api-for-the-server-sv2-and-the-cpu-backend-c6) ·
[14.9 How it is checked](#149-how-it-is-checked) · [14.10 Differences from Java](#1410-differences-from-java) ·
[14.11 Java bugs found](#1411-java-bugs-found) · [14.12 Not done](#1412-not-done)

---

## 14.1 In plain words

🧸 The model is a very fast reader that can only look at one conversation at a time per *slot* (its notebook). The **engine**
is the person at the desk of one slot: they read the question in small bites (*prefill*), then write the answer one word at a
time (*decode*), handing each word to the client as soon as it is safe. "Safe" matters in two places: a word that might be the
start of a *stop string* is held back until we know, and half of a Chinese character (a byte-level token can end in the
middle of one) is held back until its other bytes arrive. If the client hangs up, the engine notices before every word and
stops. If the same conversation comes back with one more question, the engine does not re-read the old part: it checks how much
of the notebook still matches (*prefix reuse*) and only reads the new bites.

A **slot pool** is several desks over one library (the shared weights). A new question goes to the desk whose notebook already
holds the most of it, or to the desk that matters least (empty, else least recently used); when a long shared start (an
agent's 10k-token instructions) sits on another desk, it is copied over instead of re-read. With the **mixed scheduler**
everybody queues in one line instead (`Admission`): interactive before background, a long wait counts as a promotion, one
user may hold only so many desks, and a background answer can be put on pause for an interactive one. The **pass planner**
decides what one trip through the model carries: every conversation's next word plus one bite of somebody's long question.
A **saved conversation** is the notebook copied to a file with a label saying which library it belongs to.

## 14.2 Map of the files

| Java (`engine/`) | Rust (`src/engine/`) | Notes |
|---|---|---|
| `Engine` (generate, choices, stop strings, logprobs, jump-forward, cancel, lock, saves) | `engine.rs` | `Engine`, `EngineBuilder`, `Decoding`, `Completion`, `Stats`, `ChoiceSink`, `PendingSave` |
| `Engine.OverloadedException`, `Admission.Abandoned`, `IllegalArgumentException` | `error.rs` | `EngineError::{Overloaded, Abandoned, InvalidArgument, Base, Io}` |
| `TokenLogprob` | `logprob.rs` | the same arithmetic (f32 differences, f64 `exp` / `ln`) |
| `Priority` (+ its `ThreadLocal`) | `priority.rs` | `Priority`, `enter()` scope guard, `current()` |
| `SlotPool` | `slot_pool.rs` | `SlotPool`, `Lease` (= `Slot` + `close()`) |
| `Admission` | `admission.rs` | `Admission<S>`, `Ops<S>`; `enqueue` / `poll` / `abandon` are the halves of `acquire` |
| `PassPlanner` | `planner.rs` | pure functions, generic over the caller's handle |
| `CacheFile` | `cache_file.rs` | byte-compatible; Java modified-UTF-8 `writeUTF` / `readUTF` by hand |
| `MediaPrompt` | `media.rs` | types only |
| `System.nanoTime()` in the scheduler | `clock.rs` | `Clock`, `SystemClock`, `ManualClock` |
| `BatchGroup.Member.requestPause / awaitPaused / resume` | `pause.rs` | the trait E3 implements |
| `Speculator` calls inside `Engine` | `speculation.rs` | the trait E5 implements |

## 14.3 One request, step by step

📐 `Engine::generate_choices(prompt, params, decoding, n, sink, cancelled)` (Java `generate(int[], …, n, …)`; the single
choice `generate` and the text `generate_str` call it). Everything below runs under the engine lock, per choice:

```
prepare_prompt      BOS in front when the tokenizer wants one; an empty prompt becomes one EOS
cancelled?          -> Completion{cancelled}, nothing ran
reuse               longest common prefix of `cached` and the prompt, at most len-1 (the last token is always recomputed)
                    a recurrent model (supports_prefix_reuse = false): only an exact extension of what was fed, else 0
                    prompt logprobs: 0 (every position's logits are needed)
paged cache         match_prefix / adopt: blocks any slot published are taken over, not copied
await_save(reuse)   a background save still reading rows >= reuse finishes first
cached_len = 0      invalid until the request ends (a failing sink or forward leaves it 0)
prefill             chunks of max_batch; between chunks: checkpoint (a scheduler may pause) and the cancel check
decode loop         sample -> stop? -> emit text (hold back) -> feed one token (or jump-forward run, or a speculation step)
end                 flush held-back text + incomplete UTF-8; cached = prompt + fed tokens; publish to the prefix tree
```

Worked example, the mock model of the tests (`block 16`, `max_batch 8`). Prompt of 21 tokens: the model sees three calls,

```
forward(pos 0,  n 8, no logits)    forward(pos 8, n 8, no logits)    forward(pos 16, n 5, logits)
```

(checked in `prefill_runs_in_chunks_of_max_batch_and_only_the_last_wants_logits`). Prefix reuse, with a 12-token prompt and a
10-token answer: the engine fed the prompt and the first 9 answer tokens (the last token is never fed), so `cached_length() =
12 + 9 = 21`. The next turn is the prompt, 5 answer tokens and one new token (18 tokens): the common prefix is 12 + 5 = 17, which is also
the limit `len - 1`, so `cached_tokens = 17` and the model sees a single `forward(pos 17, n 1)` (test
`greedy_matches_the_oracle_and_the_next_turn_reuses_the_prefix`).

**Stop strings across partial UTF-8.** A token is bytes; `StreamDecoder` returns text only for complete characters. The
engine keeps `pending`: new text is appended; if a stop string occurs in it everything before the earliest occurrence is
emitted and the request ends (`finish_reason = stop`); otherwise it emits all but the last `max_stop - 1` UTF-16 units (a
stop string of length *L* needs *L − 1* units of look-behind). Example, the model writes `ab日本語cd` as 13 byte tokens and the
stop string is `本語` (2 units, so 1 unit is held back):

```
token(s)       decoder gives   pending after   emitted now
a              a               a                (nothing: 1 unit held)
b              b               ab               a
E6 97 A5       "" "" 日        b日              b
E6 9C AC       "" "" 本        日本             日
E8 AA 9E       "" "" 語        本語 -> stop     (nothing before the stop string)       text = "ab日"
```

Characters are never split when holding text back (Java counted UTF-16 units and could cut a surrogate pair, 14.11).

**n > 1.** One lock hold, the prompt is prefilled once; choice *i* of a seeded request samples with `seed + i`, an unseeded one
with a fresh seed; prompt logprobs are computed for choice 0 and copied to the others (`Decoding::prompt_logprobs` is off for
choices ≥ 1, so they reuse the cache).

**Logprobs.** `TokenLogprob::of(raw_logits, vocab, token, top)`: `lse = max + ln Σ exp(z − max)`, `logprob = z_t − lse`, the
top-k by an insertion into a short sorted list. `raw` is a copy of the logits taken *before* the sampler changes them.

**Constraints and jump-forward** (docs/17 §17.7). With a `TokenConstraint` and `jump_forward` on, after every sampled token
`constraint.jump(tokenizer, room)` may name tokens that must come next; they are emitted without sampling and fed with the
sampled token in one pass. `room = min(batch − 1, max_tokens − out, ctx − pos − 2)`, clamped at 0 (Java passed a negative
number near the context end).

**Pipelined greedy decoding** is used when the sampler is plain greedy, no logprobs, no constraint, no speculation, and the
model returns a `GreedyPipe`. The pipe borrows the slot mutably, so the decode loop for it is its own function (`decode_pipe`)
that does only what Java does with a pipe: sample the first token, then `pipe.next()`; `submit(Some(tok), pos)` only when
nothing is in flight, then `submit(None, pos + 1)`.

## 14.4 Locks, cancellation, errors

* **Fair lock with a queue timeout.** `FairMutex<Core>`; `queue_timeout_ms > 0` uses `try_lock_for` and returns
  `EngineError::Overloaded("engine busy: no capacity after waiting N ms")`, which the server turns into the 503. `parking_lot`'s
  fair mutex hands the lock to the longest waiter on release (`ReentrantLock(true)`). The guard (`Held`) records the release
  time (`last_active`, Java's overridden `unlock()`), which `release_kv` compares with the clock.
* **What is readable without the lock**: `cached_length`, `cached_tokens`, `cached_prefix` (a snapshot, `View`; the tree match
  of a paged cache is added when the lock can be taken without waiting) and `busy()`.
* **Cancellation** is a `&dyn Fn() -> bool` polled when generation starts, between prefill chunks and before every token.
  The server passes `&|| flag.is_set()` for its `CancelFlag` (an `Arc<AtomicBool>` inside); `mock::NEVER` for none. A prefill
  stopped half-way stays cached (and published), so an agent's retry continues from there.
* **Sinks** (`ChoiceSink`) return `io::Result<()>`: a failed write ends the request with `EngineError::Io` and leaves
  `cached_length() == 0`, like a Java exception from the sink.
* **Priority.** Java's `ThreadLocal` (read deep inside `BatchGroup`) became `priority::enter(p)`, a guard that restores the
  previous value; `generate_choices` enters `Decoding::priority` for its whole duration. Code that is handed the priority
  (`SlotPool::pick`, `Admission::acquire`) takes it as a parameter.
* **Background saves** (`begin_save`, docs/17 §17.3): the lock is held only to copy the token ids. A paged cache hands out a
  `StateSnapshot` (retained blocks; later writers copy before writing, nothing is pinned); a flat one a `StateReader` and the
  pin `saving_up_to = n` (requests whose reuse is ≥ n run, others wait on a `Condvar` in `await_save`); otherwise the rows are
  written under the lock. One save at a time per engine; `PendingSave::write(self)` consumes the save, and dropping it unwritten
  releases the pin (Java leaked it).

## 14.5 Slots and the queue, worked example

📐 The numbers of docs/25 §25.2.2, as run by `cache_aware_routing_and_the_worked_example_of_docs_25`. Two slots busy, prefix tree
holds a 3 000-token system prompt, `age-promote 10 s`:

```
 request   class  cached h   waited   effective class   score s = h + 2000·w
 R1        1      3 000      4 s      1                 3 000 + 8 000 = 11 000
 R2        0          0      0.2 s    0                     0 +   400 =    400
 R3        1      3 000      0.5 s    1                 3 000 + 1 000 =  4 000
```

The first freed slot goes to R2 (class 0), the second to R1, the third to R3. With R1 waiting 12 s it becomes class 0 and goes
first. In the code: `enqueue` adds the request and runs `dispatch`; `poll(ticket)` collects the slot; `acquire` is
`enqueue` + a loop of `Condvar::wait_for(50 ms)` / `gone()` / `redispatch()`. Time comes from the injected `Clock`, so the test
above advances a `ManualClock` by 3 500, 300 and 200 ms and needs no sleeping.

`SlotPool::pick` with the slots scheduler (`choose`, under one mutex): (1) an idle slot whose whole cache the prompt continues;
(2) else the idle slot that matters least — empty, else least recently used — after copying the longest matching prefix from
the best idle donor into it if that saves ≥ `MIN_COPY = 256` tokens and the donor loses ≥ 256 (if the donor is the least
recently used itself, the prompt just runs on the donor); (3) all busy: the slot with the longest prefix. With a paged cache
nothing is copied (the pool's tree shares blocks). Test: slot 2 holds a 601-token conversation, slots 0 and 1 hold 20-token
ones, a prompt shares 300 tokens with slot 2: it runs on slot 0 with 300 copied positions, slot 2 keeps its 601.

`Lease` is Java's `Slot.close()` as `Drop`: stamps `last_used`, decrements `users`, and in the mixed scheduler resumes a
pending pause, calls `release_cache` (the conversation stays in the prefix tree, the slot stops pinning blocks) and releases the
slot to the queue. The idle sweeper is a thread that waits on a `Condvar` (period `clamp(idle/4, 100 ms, 10 s)`) and exits on a
flag; `stop()` joins it. The pool's `Reclaimer` (called by the KV pool when every block is held, with the pool's lock held)
holds `Weak` references to the pool and calls `Engine::reclaim(&mut PoolGuard)` of each idle slot, which clears the slot's
table through the guard (`try_lock` only, as Java).

## 14.6 Saved conversations, byte by byte

📐 `CacheFile` is byte-compatible with Java. Fingerprint `"fp"`, format `"x"`, tokens `[7, 8]`:

```
4a 4c 4c 4d 4b 56 30 31        "JLLMKV01"
00 02 66 70                    writeUTF("fp")   u16 length, then modified UTF-8
00 01 78                       writeUTF("x")
00 00 00 02                    n = 2   (big-endian int)
00 00 00 07  00 00 00 08       the token ids (big-endian ints)
...                            Model::save_state's bytes
```

`writeUTF` is Java's *modified* UTF-8: NUL is `C0 80`, and a supplementary character is its two surrogates as two 3-byte
sequences (CESU-8), so `"😀"` is `ED A0 BD ED B8 80`, not `F0 9F 98 80`. The checked fixtures contain fingerprints with `é`,
`日本語`, an emoji, an embedded NUL, the empty string and negative / very large token ids. A file is written to a temporary file
next to the target and renamed over it. The header is capped at 2²⁴ tokens when read.

Loading (`load_cache_prefix(file, fingerprint, limit)`): the header is checked against the fingerprint and the model's
`state_format`; the first `min(stored, max(limit, 1))` positions are loaded with `Model::load_state_prefix` (which skips the
rest); a model that returns `Unsupported` for a partial load gets the whole file if it fits the context.

## 14.7 The two seams (E3 and E5)

* `PauseControl` (`pause.rs`): `request_pause() -> bool`, `await_paused(ms) -> bool`, `resume()`. E3 implements it for the slots
  of a mixed batch group and installs it with `Engine::set_pause_control`; `SlotPool`'s `Ops` calls it when `Admission` pauses
  a background slot (waiting up to `PAUSE_WAIT_MS = 3000` for the generation to reach its next checkpoint) and from `Lease::drop`.
  `Model::checkpoint` is the other half (called between prefill chunks and between decode steps).
* `Speculation` (`speculation.rs`): `begin`, `drafted`, `accepted`, `on_token`, `plain_step`, `step(backend, tok, pos, ctx,
  remaining, sampler, constraint) -> bool`, `ready`, `pre_accepted`, `new_pos`, `close`. The decode loop calls them exactly where
  `Engine.java` calls the `Speculator`. The test `the_speculation_hook_gives_the_plain_tokens` runs a speculator that drafts
  from the oracle (every second draft corrupted) and verifies with `forward_all`: same tokens as plain decoding, `drafted >
  accepted > 0`, and the cache it leaves is valid for the next request. **Restriction:** the pipe and a speculator are never
  combined (the pipe borrows the slot; see `speculation.rs`).

## 14.8 API for the server (SV2) and the CPU backend (C6)

**What C6 implements** (nothing new; this is what the engine calls):

* `Model` (`jllm-model::backend`): `context_length`, `max_batch`, `new_slot`, `forward` (logits `None` for non-final prefill
  chunks), `forward_all` (logprobs, speculation), `supports_prefix_reuse` (false for recurrent state), `checkpoint`,
  `state_format` / `save_state` / `load_state` / `load_state_prefix`, `can_save_while_serving` + `SlotState::state_reader`,
  `snapshot_state` (paged), `copy_state_from`, `greedy_pipe` (Metal), `supports_embeds` + `forward_embeds`,
  `supports_bidirectional_span` + `forward_embeds_bidirectional`, `set_rope_positions`.
* `SlotState::kv_sequence_mut()` returning a sequence whose `as_paged_mut()` is `Some(&mut PagedSequence)` for a paged cache
  (the engine calls `set_shareable`, `match_prefix`, `adopt`, `publish`, `blocks`, `clear` on it). A sequence that is not a
  `PagedSequence` is treated as "has a cache, shares nothing".
* A model must call `PagedSequence::begin_write(pos, n)` before writing positions `[pos, pos + n)` (K1's contract).
* `forward` must read `Priority::current()` if it wants the request's class (E3 does).

**What SV2 calls** (`jllm_engine::engine`):

```rust
// one engine per slot: Backend::new(model.clone())? for each slot, then
let engine = Engine::builder(backend, tokenizer /*Arc<Tokenizer>*/, arch.core(), &eos_ids)
    .queue_timeout_ms(server_queue_timeout_ms)   // slots scheduler: the engine lock's timeout
    .build()?;                                   // template defaults to ChatTemplate::for_model_type_with(core.model_type, tokenizer)
let pool = SlotPool::new(engines /*Vec<Arc<Engine>>*/, mixed /*Option<admission::Config>*/, restorer, "model-id")?;
pool.enable_paged_housekeeping(idle_seconds);    // paged caches only

// per request
let prompt = engine.render_chat(&messages, enable_thinking, prompt_cache /*Option<&PromptCache>*/)?;   // Vec<i32>
let prompt = engine.prepare_prompt(&prompt)?;                                    // measure THIS against the context limit
let lease = pool.pick(&prompt, user /*Option<&str>*/, Priority::parse(prio)?, &|| cancel.is_set(), queue_timeout_ms)?;
let results = lease.engine().generate_choices(&prompt, &params, &decoding, n, Some(&mut sink), &|| cancel.is_set())?;
// errors: EngineError::Overloaded -> 503 "overloaded"; Abandoned -> drop the connection quietly; InvalidArgument -> 400;
//         Io -> client gone; Base -> 500
// sinks: impl ChoiceSink { text(i, &str) -> io::Result<()>, token(i, &TokenLogprob), prefilled(i, Option<&[Option<TokenLogprob>]>), done(i, &Completion) }
// plain text sink: Engine::generate(prompt, &params, &mut |t| ..., &cancel)
// pictures: Engine::generate_media(&MediaPrompt, ...) (V3 fills MediaPrompt); /health: pool.size(), pool.busy()
// saved conversations: engine.begin_save(path, fp)? -> PendingSave (send to a thread, .write()), engine.load_cache_prefix(path, fp, limit)?,
//                      cache_file::read_header(path) to index a store, engine.cached_tokens(), engine.can_persist_cache()
// stats for usage: Completion::stats {prompt_tokens, cached_tokens, generated_tokens, ...} -> usage.prompt_tokens_details.cached_tokens
```

`Completion::finish_reason.as_str()` gives the OpenAI strings `"stop"`, `"length"` (and `"cancelled"`, which is not sent).
`Decoding { logit_bias, logprobs, top_logprobs, prompt_logprobs, constraint: Option<ConstraintFactory>, priority }`;
`Decoding::none()`. `engine.set_jump_forward(false)` for comparisons.

## 14.9 How it is checked

`cargo test -p jllm-engine` (the tests of this chapter are `engine_mock`, `scheduler_policy`, `slot_pool`, `engine_java`):

| Test file | What |
|---|---|
| `tests/mock/mod.rs` | the deterministic mock `Model`: a "KV row" is a rolling hash of the tokens up to its position, logits are a hash of the row (or scripted), the cache is flat or a real `PagedSequence` over `jllm_kv::testing::RowStorage`; records every call |
| `engine_mock.rs` (23 tests) | greedy == an engine-free oracle; prefix reuse and chunking; `n` choices and seeds; stop strings across partial UTF-8; logprobs and prompt logprobs against recomputed logits; cancellation (queued, mid-prefill + retry, mid-decode); a failing sink; the 503 after the queue timeout; jump-forward (fewer passes, same tokens); rows lost at a checkpoint recomputed; **`EnginePipeTest`**: pipelined greedy == plain, follow-up request on the pipelined cache; recurrent models; paged adoption between slots; idle release; save / load / partial load / wrong fingerprint / wrong layout / over the context; background-save pin (extension runs, divergence waits, file holds the state at `begin_save`); paged snapshot; prefix copy between slots; pictures as embeddings (two pictures = two prefixes); **`PromptCacheTest`** engine part (`render_chat` through the cache == full render); priority scope; prompt preparation; the speculation hook |
| `scheduler_policy.rs` | **`SchedulerPolicyTest`**: the planner (docs/25 worked example, budgets, aging, background cap, never a stall), cache-aware routing, class and aging, session limits, preemption and resume, the client that leaves; the docs/25 §25.2.2 example on a `ManualClock`; the threaded cases on the real clock |
| `slot_pool.rs` | **`ServerSlotsTest`**'s pool-level assertions without HTTP: slot choice, prefix copy, the restorer, the mixed queue with its 503 text, client gone, preemption through `PauseControl`, sweeper and reclaimer on a paged pool |
| `engine_java.rs` + `fixtures/engine/` | differential against Java 21 (below) |

**Differential fixtures** (`rust/fixtures/engine/`, 560 KB; the harness is a copy of the Java classes compiled with Java 21 in a
scratch directory):

* `planner.txt`: 400 random pending lists (budget, min chunk, aging, background cap, ranks, arrival) and Java's picks: identical.
* `admission.txt`: 80 scripted arrival traces (1–4 slots, random `max-running`, preemption, session limit, aging), ~3 600 steps
  each followed by the state Java reports (who got which slot, pause / resume calls, counters, queued / paused / running):
  identical. Java's `Admission` was run with `System.nanoTime()` replaced by a settable clock and `enqueue` / `poll` added, which
  is exactly the split the Rust API has; see 14.11 for the one fix both copies carry.
* `logprobs.txt`: 60 random logit rows (scales 0.01 to 60, ties): identical to the bit (0 ulp).
* `cache_*.kv`, `cache_files.txt`: five files written by Java's `CacheFile.write` (non-ASCII, emoji, NUL, empty strings, negative
  and large ids): the Rust reader sees the same header and the Rust writer produces the same bytes; `MediaPrompt.virtualId` of
  four strings.

## 14.10 Differences from Java

| Java | Rust | Why |
|---|---|---|
| `Backend` per slot | `Backend` = `Arc<dyn Model>` + `Box<dyn SlotState>` (docs/30 §30.4); the engine reaches the model's other methods through `backend.model()` | the Model / SlotState split |
| `int` token ids | `i32` toward the sampler, tokenizer and KV tree, `u32` toward the model | existing crates |
| `BooleanSupplier cancelled` | `&dyn Fn() -> bool` | compatible with the server's `CancelFlag` through a closure |
| `TextSink` / `ChoiceSink` may throw | return `io::Result<()>` | no exceptions |
| `Engine(…)` constructor overloads | `Engine::builder(…).queue_timeout_ms().template().clock().build()` | |
| `setPromptCache` | the cache is an argument of `render_chat` | `PromptCache<'t>` borrows its tokenizer; an engine holding an `Arc<Tokenizer>` cannot own one without `unsafe` (forbidden outside kernel modules) |
| `Speculator` field | `set_speculation(Option<Box<dyn Speculation>>)` | E5 |
| `Engine.vision` / `setVision` | not here | V2/V3 add it (the `MediaPrompt` input path is done) |
| `Engine.backend()` | `with_backend(|b| …)` under the lock; `model()` for the shared half | the backend is under the lock |
| `adoptPrefix` locks by `identityHashCode` order | by address | same idea |
| `PendingSave.write()` "call exactly once" | `write(self)`; `Drop` releases the pin | the leak is a type error |
| `Admission.acquire(…, BooleanSupplier)` with `wait(50)` / `notifyAll` | `enqueue` / `poll` / `abandon` plus `acquire` on `Condvar::wait_for(50 ms)` | deterministic tests |
| `SlotPool(List<Engine>, Config, Restorer, name)` with a `BatchGroup.Member` check | `SlotPool::new(Vec<Arc<Engine>>, Option<Config>, …)`: `Some` = the mixed queue | the caller (loader / E3) decides whether the group is mixed |
| `Slot.close()` | `Lease` dropped | RAII |
| sweeper interrupted | flag + `Condvar` + join | docs/30 §30.6 |
| `Reclaimer` calls `releaseIdle(0)` (publishes, then clears) | `Engine::reclaim(&mut PoolGuard)` clears through the guard | the pool lock is held and not reentrant; the full blocks were published when the request ended |
| `Math.exp` / `Math.log` | `f64::exp` / `ln` | 0 ulp difference on the 60 checked rows |

## 14.11 Java bugs found

1. **`Admission.dispatch` can loop forever.** `pauseBackground` chooses a victim by its *raw* class (`e.rank > 0`), but a paused
   slot is resumed by its *effective* class. A background slot that has waited longer than `age-promote` is effective class 0:
   an interactive request pauses it, the same dispatch finds `pausedEff <= bestEff` (0 ≤ 0) and resumes it, the room is gone
   again, so it pauses it again, ... (holding the monitor, and calling `ops.pause`, which can block for seconds). Found by the
   scripted traces. **Both the Rust port and the Java copy used for the fixtures do not preempt a slot whose effective class is
   0**; this only changes cases that looped. Worth fixing in `../src` too.
2. **Stop-string hold-back counts UTF-16 units and may cut a surrogate pair**: `pending.substring(0, safe)` can emit a lone high
   surrogate (an emoji straddling the cut) which a client sees as a replacement character. Rust holds back whole characters
   (up to one character more than Java).
3. `con.jump(tokenizer, room)` can be called with a negative `room` near the end of the context (`ctx - pos - 2`); Rust clamps at 0.
4. A `PendingSave` that is never written keeps the save gate and the pin forever.

## 14.12 Not done

* **Pipe + speculation** together (14.7): the pipelined greedy loop is plain and speculation uses its own verification
  path; `Speculator.supported(...)` checks are implemented (E5).
* **Real-backend checks.** E3/E5/C5 are now exercised through `Engine` on the committed tiny `llama.gguf` and
  `tiny-qwen35-mtp.gguf` fixtures: `tests/real_backend.rs` (11 tests: paged flat equality for f32/f16/q8, shared-prefix
  slots/fork/rewind/retry, eviction spill + speculation, batched slots, saved cache round trip, n-gram, self/misleading
  draft, MTP, mixed scheduler pause/resume), `tests/batch_group.rs` (8 tests), `tests/speculation.rs` (8 tests), and the
  server checks in `jllm-server` (`tests/console.rs`, `tests/real_api.rs`). The Qwen3-0.6B checkpoints used by the Java
  programs are absent from `fixtures/cache`, so those runs use the 0.3 MB tiny fixtures and say so; no 24-hour soak or
  real-model throughput comparison was run here.
* **Metal / GPU**: `MetalBackend` (X3) and its streamed KV are separate (chapter 23); `engine.priority-order` device
  ordering is checked on the real CPU `BatchGroup` and on the mock, not on Metal here.
* **`Engine.vision` / `setVision`** exist; their projector/loader plumbing (V2/V3) lives in `jllm-media` / `ModelLoader`
  and is covered in chapter 20 / the media chapters.
* `SlotPool.mixedConfig(Settings)` reads the four admission fields; the loader/server callers construct
  `admission::Config` (`age_promote = engine.age-promote-ms * 1_000_000`) — there is no separate helper on `SlotPool`.
* Wall-clock timing fields (`prefill_ms`, `decode_ms`) come from the engine's `Clock`.
