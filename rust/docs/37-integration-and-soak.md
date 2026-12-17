# 37 Integration, concurrency stress and soak (E9)

Work package **E9** of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages): the acceptance tests that
put the E1–E6 pieces together — several slots under concurrent chat and completion traffic, the slots and mixed
schedulers, queue timeout and cancellation, priority and preemption, paged KV sharing under load, speculative
verification in mixed passes, and a bounded-time soak. Code: `crates/jllm-engine/tests/{integration_e9,soak}.rs`,
`crates/jllm-server/tests/{integration_e9,soak}.rs`, `crates/jllm-server/tests/e9/mod.rs`, the deterministic
position-chained mock in `crates/jllm-engine/tests/mock/mod.rs`, and `scripts/rust-soak.sh`. The pieces under test are
described in [14](14-engine.md), [18](18-api-server.md), [19](19-batch-speculation.md), [09](09-kv-pool.md) and
[11](11-http-server.md).

| | | where |
|---|---|---|
| [37.1](#371-in-plain-words) | what these tests are for | |
| [37.2](#372-map-of-the-files-and-java-tests) | Java tests to Rust test cases | |
| [37.3](#373-the-deterministic-models) | paged fake model, mock model, fixtures | `tests/mock/mod.rs`, `tests/e9/mod.rs` |
| [37.4](#374-the-workloads) | concurrency, cancellation, overload, priority, KV, speculation | `tests/integration_e9.rs` |
| [37.5](#375-the-soak) | bounded CI and long runs, results | `tests/soak.rs`, `scripts/rust-soak.sh` |
| [37.6](#376-bugs-found-and-fixed) | stale pause race, example build repairs | `admission.rs`, `slot_pool.rs`, examples |
| [37.7](#377-how-it-is-checked) | commands, counts, timings | |
| [37.8](#378-not-done-and-uncertain) | what is left | |

---

## 37.1 In plain words

🧸 **A busy restaurant, not a single table.** The earlier test suites each test one cook, one waiter or one recipe.
These tests open the whole restaurant at lunch time: four tables (slots), several customers arriving at the door at the
same moment, the maître d' (the scheduler) deciding who sits where, one customer walking out while waiting or while
eating, another customer telling the kitchen to drop a dish halfway through, and the pantry (the KV block pool)
lending the same pre-chopped ingredients (shared prompt blocks) to cooks who must not accidentally spoil each other's
portions. At the end of service, nobody may leave a pot on the stove (no pinned KV blocks, no running or queued
requests, no paused table) and every customer who stayed must receive exactly the dish they would have received alone.

For the HTTP server the same lunch happens over real sockets: keep-alive, chunked SSE streams, slow clients, clients
that slam the door mid-stream or mid-answer, overload returning `503`, and a client that disappears while queued. The
soak is a short repeating lunch service (two seconds by default) with a guarded, much longer ignored variant so the
same invariants are exercised for hours when wanted.

---

## 37.2 Map of the files and Java tests

| Java test / area | Rust test | What is checked |
|---|---|---|
| `ServerSlotsTest` | `jllm-server/tests/integration_e9.rs` `server_slots_and_mixed_concurrent_requests_and_prefix_sharing` | 8 concurrent chat/completion/stream requests over 4 slots in slots and mixed mode, shared system prompt prefix, `/health`, slot release, KV stats |
| `ServerTest` overload/cancellation parts | `.../integration_e9.rs` `queue_timeout_503_priority_and_queued_disconnect`, `server_disconnect_cancels_generation_and_frees_slots` | 503 overloaded with a queue timeout, `X-Jllm-Priority` priority order, queued client close dropping the waiter, streaming/non-streaming disconnect cancelling generation over HTTP, cached token accounting |
| `MixedSchedulerTest` | `jllm-engine/tests/integration_e9.rs` `mixed_queue_timeout_returns_overloaded_and_client_gone_is_abandoned`, `mixed_priority_order_and_real_preemption`, `speculation_verifies_drafts_in_shared_mixed_passes` | overloaded and `Abandoned` paths of `SlotPool::pick`, priority ordering, real pause/resume preemption of a mixed member, draft verification in shared mixed passes |
| `SchedulerPolicyTest` | existing `tests/scheduler_policy.rs`, `tests/engine_java.rs` plus E9 soak/preemption race | aging, session cap, preemption, Java-exact admission traces; E9 adds the concurrent stale-pause race |
| `PagedEngineTest` / `KvPoolTest` | `.../integration_e9.rs` `paged_kv_pool_shares_prefixes_and_forks_under_concurrency`, existing `tests/slot_pool.rs` | shared system prompt blocks adopted concurrently, copy-on-write fork inside a block, every answer equal to its alone oracle, pool within its block budget, no pinned blocks left |
| `EngineTest` cancellation/priority | `.../integration_e9.rs` `cancellation_mid_prefill_mid_decode_and_failing_sink` | mid-prefill cancellation keeps the fed prefix for the retry, sink cancellation stops mid-decode, pre-cancelled request leaves the cache untouched, a failing sink invalidates the cache and the engine recovers, thread-local priority |
| `SpeculationTest` / `DraftSpecTest` / `MixedSchedulerTest.speculationCheck` | `.../integration_e9.rs` `speculation_verifies_drafts_in_shared_mixed_passes`, existing `tests/speculation.rs` | prompt-lookup drafts verified in mixed passes shared with other slots, accepted/drafted counters, draft-model path on the mock |
| long-running / stress | `jllm-engine/tests/soak.rs`, `jllm-server/tests/soak.rs`, `scripts/rust-soak.sh` | bounded mixed engine soak and bounded HTTP mixed soak, fixed prompt set, invariant checks |

Java test sources read in full for the port: `ServerSlotsTest`, `MixedSchedulerTest`, `SchedulerPolicyTest`,
`PagedEngineTest`, and the cancellation/overload protocol tests (`ServerTest` and `ApiServer` paths for
`OverloadedException`, `Admission.Abandoned`, `ClientGone`).

---

## 37.3 The deterministic models

📐 **Engine mock (`tests/mock/mod.rs`)**. `MockModel` is the position-chained hash model already used by E1–E5. Its row
at position `p` is a function of every token up to `p` (`next_row`), so a wrong block, a bad adopt/copy, or a missed
truncate shows up as a different token. It has two E9 additions:

* `delay_ms`: sleeps on every `forward` / `forward_all` / batched pass so a generation stays in flight while concurrent
  requests arrive (without sleeps the mock is too fast to overlap reliably);
* `record`: when false, calls and priorities are not logged, keeping a long soak's memory bounded.

📐 **Server fake model (`tests/e9/mod.rs`)**. `E9Model` is a paged model on the real `jllm_kv::testing::RowStorage`
(a real `BlockStore`, one `u64` row per position) and real `KvPool`. Its logits pick one of a few safe single-token
vocabulary entries (so every generated token is deterministic and does not end the conversation early) from the row
hash; EOS ids are strongly negative. It implements `Model::forward`, `forward_all`, `forward_batch` and `forward_mixed`,
counting each and sleeping when `delay_ms > 0`. The server fixture uses the committed tiny tokenizer
`rust/fixtures/server/tokenizer.json` (BPE with byte level and `<|im_end|>` as EOS); if the fixture is absent the tests
print `SKIPPED: ...` and return instead of failing. The fixture builds a real `BatchGroup`, `Engine`s, `SlotPool`,
`ApiServer` and `HttpServer` on an ephemeral port, so the HTTP tests exercise the production request parser, handler,
cancellation probe and response writer.

---

## 37.4 The workloads

| Test (engine) | Workload and invariants |
|---|---|
| `slots_scheduler_serves_concurrent_chat_and_completion_workloads` | 12 concurrent requests over 4 paged mock slots sharing a 96-token system prompt plus unique tails; all answers equal their alone oracles, all four slots used, cached tokens >= 80, batched decode steps counted, all leases released, all KV block pins returned, prefix tree keeps cached blocks, pool stops cleanly, group loses all members |
| `mixed_queue_timeout_returns_overloaded_and_client_gone_is_abandoned` | 2 mixed slots busy; a third request times out into `Overloaded` with the Java message (`all 2 slots of mixed-e9 stayed busy for 120 ms (server.queue-timeout-ms)`); a queued client disappearing becomes `Abandoned` quickly and is removed from the queue; busy requests complete unaffected |
| `mixed_priority_order_and_real_preemption` | with one running place, an interactive waiter overtakes an older background waiter; with preemption on, an interactive request pauses a running background mixed member, finishes, and the resumed background member returns its full answer; stats show preemptions and resumes and queue drains |
| `cancellation_mid_prefill_mid_decode_and_failing_sink` | cancellation held in the first prefill chunk keeps the fed prefix (`0 < kept < prompt.len()`) and the retry continues from it; sink sets cancel at token 5 and gets exactly 5 tokens; cancel-before-start leaves cache untouched; a failing sink returns `EngineError::Io`, leaves the cache invalid, and the engine serves again |
| `paged_kv_pool_shares_prefixes_and_forks_under_concurrency` | 160-token shared system prompt plus 8 concurrent tails and 4 forks after 133 tokens; every answer equals its alone oracle, minimum cached tokens >= 128, `copies_on_write > 0` for a fork inside a block, pool stays within its block budget, no spilled reloads, no pinned blocks after leases drop, all blocks cached |
| `preemption_racing_a_finishing_request_never_leaves_a_stale_pause` | regression for 37.6: 120 rounds of a background request finishing while an interactive one arrives under `max_running=1`; every round completes under a bounded channel timeout and leaves no paused/queued slot |
| `speculation_verifies_drafts_in_shared_mixed_passes` | 4 mixed slots with prompt-lookup speculation on a repeated-token prompt: answers equal alone runs, drafted/accepted tokens counted, shared verification runs in mixed stats increase; a draft model over the mock also proposes and gets accepted tokens |

| Test (server) | Workload and invariants |
|---|---|
| `server_slots_and_mixed_concurrent_requests_and_prefix_sharing` | 8 concurrent HTTP requests each against slots and mixed mode: 3 chat, 1 streaming chat, 3 completions, 1 long-prompt completion; all responses 200, answers equal the sequential baseline, requests overlap in time, batched/mixed counters increase, `/health` shows slots and idle state, second user with the same long system prompt has `usage.cached_tokens > prompt/2` matching `prompt_tokens_details.cached_tokens`, KV blocks released at the end |
| `queue_timeout_503_priority_and_queued_disconnect` | 2 busy slots, 3rd request gets 503 with error code `overloaded` after the configured timeout in both modes; mixed `max_running=1`: `X-Jllm-Priority: background` waits behind an interactive request; queued raw-socket client closing is dropped and the background counts one abandoned waiter |
| `server_disconnect_cancels_generation_and_frees_slots` | two long 500-token requests (one non-streaming, one streaming after headers) disconnect mid-generation while a 80-token survivor continues; survivor gets the exact sequential answer and token count; server keeps serving; cancelled generations stop well below max tokens (forward count settles); KV pinned blocks return to 0 |

The HTTP tests build requests with `Connection: close` and a minimal blocking HTTP/1.1 client on `std::net::TcpStream`
(no external test HTTP dependency); chunked SSE bodies are decoded by `read_response`, and `events()` parses the
`data:` JSON events.

---

## 37.5 The soak

📐 **Engine soak** (`jllm-engine/tests/soak.rs`): 4 mixed slots (`max_running=3`, reserve 16, aging 2 s), 4-slot
`SlotPool` with preemption, prompt-lookup speculation enabled, paged mock model with 1 ms pass delay, bounded fixed
prompt set (12 short shared-system prompts plus one 5-chunk long prompt), oracle answers for every prompt. Six workers
repeat scenarios: normal chat/completion, long prompt (max 4), cancellation timer after 2 ms (interactive or
background), failing sink, queued client that goes away, and a background request with shorter max tokens. At the end:
no scenario errors, at least one cancellation and one sink error, no leaked leases/queue/paused/running slots, no pinned
KV blocks, resident <= max blocks, mixed passes and speculative verification counters > 0, and all members leave the
group. Default duration is 2 seconds, always bounded; `JLLM_SOAK_SECONDS` (fractions allowed) overrides it.

📐 **Server soak** (`jllm-server/tests/soak.rs`): mixed 4-slot HTTP server with the committed tiny tokenizer and paged
`E9Model`, `max_running=3`, preemption, prompt-lookup speculation, fixed set of 8 request bodies (chat, completion,
long prompt, shared-system-prompt chat). Four workers send normal bodies and check text and `completion_tokens` against
the sequential baseline, plus streaming disconnects and non-streaming disconnects during 500-token generations. At the
end: no scenario errors, at least one stream cancel and one raw disconnect exercised, `/health` idle with queue 0, no
pinned KV blocks, resident <= max blocks, mixed passes counted, and a final request still succeeds. Same
`JLLM_SOAK_SECONDS` control; default 2 seconds.

`scripts/rust-soak.sh [seconds]` sets `JLLM_SOAK_SECONDS` (default 30 if neither argument nor env) and runs the ignored
`*_24_hours` variants of both soak tests. Without `JLLM_SOAK_SECONDS` those ignored variants default to 24 hours.

Measured on this machine (debug test profile, Apple Silicon macOS, 2026-12-17; mock timings vary with machine load):

| Run | Duration | Result snapshot |
|---|---|---|
| engine default `cargo test -p jllm-engine --test soak` | 2.12 s wall | requests 107, ok 66, cancelled 14, sink errors 13, abandoned 3, overloaded 0; drafted 18 accepted 0; mixed `[33, 60, 0, 5]`, batches `[259, 461]`, admission `[104, 44, 40, 3]`, kv used 0 cached 22 spills 0 cows 50, resident 22/128 |
| server default `cargo test -p jllm-server --test soak` | 2.08 s wall | requests 882, ok 709, cancelled streams 86, disconnected 87, overloaded 0; forwards 1318, mixed passes 1067; group mixed `[697, 1609, 1, 797]`, batches `[1318, 2143]`, admission `[890, 0, 0, 0]`, kv used 0 cached 61 resident 61/256 |
| `JLLM_SOAK_SECONDS=5` engine | 5.11 s wall | requests 279, ok 171, cancelled 35, sink errors 36, abandoned 6, overloaded 0; drafted 28, accepted 0; mixed `[81, 148, 0, 9]`, admission `[273, 109, 95, 6]`, kv used 0 cached 22 |
| `JLLM_SOAK_SECONDS=5` server | 5.03 s wall | requests 1698, ok 1359, cancelled streams 170, disconnected 169; forwards 2480, mixed passes 2055; group mixed `[1322, 2987, 1, 1526]`, admission `[1705, 0, 0, 1]`, kv used 0 cached 61/256 |
| `scripts/rust-soak.sh 1` (both ignored variants) | ~1.1 s + ~1.2 s | engine requests 53, mixed `[25, 40, 0, 1]`, kv used 0; server requests 420, mixed passes 512, kv used 0 |

The server soak's "ok" requests are those that finished with the exact baseline answer; cancelled/disconnected workers
intentionally close sockets and are counted separately. The engine soak's "accepted 0" reflects prompt-lookup drafts
rarely matching on its short shared prompts; acceptance > 0 is covered by the deterministic `integration_e9`
speculation test (85 drafted / 66 accepted / 73 mixed verify runs on a repeated prompt).

---

## 37.6 Bugs found and fixed

📐 **Stale pause deadlock after preemption (real engine bug).** Found by the engine soak hanging under repeated
preemption. `SlotPool::Lease::drop` cleared a pause request (`pc.resume()`) and then called `Admission::release`; the
admission queue lock could be held by a concurrent `pauseBackground()` that saw the old request still marked
`Running`, requested a pause on its slot while the engine had already finished (`busy() == false`), and marked the slot
`Paused`. The old release then set the slot `Idle`, the next request was granted that slot, and the late
`pause_requested` flag was still set: the new request parked at its first `member_checkpoint` while Admission believed
it was `Running` and would never resume it. Fix (shared `jllm-engine` code, minimal):

* `Admission::Ops` gained a default no-op `clear_pause(&self, slot: &S)`;
* `Admission::release` calls `self.ops.clear_pause(&slot)` under the queue lock right after setting the slot `Idle`,
  before `dispatch()` can grant the slot to another request;
* `PoolOps::clear_pause` calls the engine's `pause_control().resume()`.

`run_connection` in `jllm-server/src/server.rs` also now drops a connection quietly when the handler returns
`HandlerError::Io` and the request's cancellation flag is set even before a response started: a client that closes while
queued produces `Abandoned` -> `Io` in the API layer, and that is a normal disconnect, not a server error to log and
answer with 500.

Java's `Admission.release` does not have this hook and `SlotPool.Slot.close` clears the pause before `release`, so the
same race exists in the Java shape (not modified here; tests compare traces with the default no-op, preserving Java
admission traces). Regression test: `preemption_racing_a_finishing_request_never_leaves_a_stale_pause`.

Other repairs required for the E9 build to pass on this worktree's older base: `examples/tier_disk_study.rs` and
`examples/paged_kv_bench.rs` still used pre-`SlotBackend` APIs (`slot_mut()`, `kv_sequence()`, `Backend::forward`);
they now use `SlotBackend::paged` and `with_backend(|b| b.paged_pool())`. `tests/mock/mod.rs` gained `delay_ms` and
`record`; `jllm-server/Cargo.toml` gained `jllm-kv` as a dev-dependency for `RowStorage`. No production behavior was
otherwise changed.

---

## 37.7 How it is checked

Commands run in `rust/` with Rust 1.97 (`PATH="$HOME/.cargo/bin:$PATH"`):

| Command | Result |
|---|---|
| `cargo build --workspace --all-targets` | success; pre-existing `jllm_metal.m` C warning and an unrelated `console_tools.rs` unused import remain |
| `cargo test --workspace` | 1009 passed, 0 failed, 6 ignored across 121 suites (E9 soak variants, large-fixture/golden ties); 1009 includes the real CPU `real_backend` (11), `batch_group` (8), `speculation` (8), `paged_kv` (7), `real_api` (1) and `console` (9) tests |
| `cargo test -p jllm-engine` | 117 passed, 0 failed, 1 ignored (`soak_24_hours`); integration_e9 7; `real_backend` 11; `loader` 10; `batch_group` 8; `speculation` 8 |
| `cargo test -p jllm-server` | 132 passed, 0 failed, 1 ignored (`server_soak_24_hours`); integration_e9 3; `console` 9; `real_api` 1 |
| `cargo clippy -p jllm-engine -p jllm-cpu -p jllm-server` | clean |
| `cargo clippy -p jllm-engine -p jllm-cpu -p jllm-server --all-targets` | clean for the changed tests/code; pre-existing `gguf_profile.rs` and `console_tools.rs` warnings remain |
| `JLLM_SOAK_SECONDS=5 cargo test -p jllm-engine --test soak soak_mixed_workload -- --nocapture` | passed 5.11 s |
| `JLLM_SOAK_SECONDS=5 cargo test -p jllm-server --test soak server_soak_is_bounded -- --nocapture` | passed 5.03 s |
| `./scripts/rust-soak.sh 1` | both ignored soak variants passed in ~1 s each; 1s snapshot in 37.5 |

The engine integration test suite was run repeatedly (3× back-to-back) to check for flakes: 7 tests pass each time in
about 1.2–1.6 s; server integration_e9 3 tests pass in 3.3–4.2 s. Existing suites (`batch_group`, `engine_mock`,
`slot_pool`, `scheduler_policy`, `speculation`, server `api`/`connection`/`differential`/`media`) remain green.

---

## 37.8 Not done and uncertain

* No actual 24-hour soak was run here; the ignored variant defaults to 24 h and accepts `JLLM_SOAK_SECONDS`. Default
  CI soaks are 2 s and cover the same invariants, but long-run drift (allocator, repeated HTTP connection churn over
  hours) is only covered by the optional long run.
* The protocol/cancellation/soak HTTP tests still use the deterministic fake model and committed fixture tokenizer
  (`E9Model`), not a large real checkpoint. Real CPU paged/mixed/sparse/tiered multi-slot integration is now covered on
  the committed tiny `llama.gguf`: `jllm-server/tests/real_api.rs` (`ApiServer::on_slots`, 3 mixed paged slots, shared
  prefix cache hit and concurrent completions) and `console.rs::weighted_kv_cache_real_model_list_page_memory_unload`
  (console load/unload, `/api/memory`, completions). No Qwen3-0.6B weights are present here, so real-weight scale,
  Qwen MTP through the loader, Metal multi-slot and long-run drift remain unchecked.
* Speculative n-gram, self-draft and misleading-draft and MTP paths run on the real CPU backend on the tiny fixtures
  (`jllm-engine/tests/real_backend.rs`); the Qwen3-0.6B draft checkpoints and `tiny-qwen35-mtp` loader tokenizer are
  absent, and mixed-pass verification on the real backend is covered with prompt-lookup speculation
  (`mixed_scheduler_speculation_shared_verification`).
* The Java code was not edited; the stale-pause race fixed in Rust may deserve a matching Java fix (it appears latent in
  `Admission.release` / `SlotPool.Slot.close`).
* The existing examples repaired for the build (`tier_disk_study`, `paged_kv_bench`) were compiled, not run on a real
  checkpoint.
