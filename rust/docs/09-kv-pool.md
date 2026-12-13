# 9. The KV block pool, the prefix tree and the spill tiers

Two work packages of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages), both in `crates/jllm-kv`:

| Package | Java classes | Rust |
|---|---|---|
| K1 | `kv/KvPool`, `KvSequence`, `KvStorage`, `KvPools`, `KvSummary`, `KvReports`, `KvPoolExhausted`, `KvSpill` | `pool.rs`, `arena.rs`, `sequence.rs`, `storage.rs`, `store.rs`, `pools.rs`, `summary.rs`, `reports.rs`, `error.rs`, `spill.rs`, `testing.rs` |
| K2 | `KvBlockCodec`, `FileSpill`, `TieredSpill`, `CodecSpill`, `KvTierConfig`, `KvTier` | `codec.rs`, `file_spill.rs`, `tiered.rs`, `codec_spill.rs`, `tier_config.rs`, `tier.rs` |

The Java side is [docs/24](../../docs/24-paged-kv-cache.md) (blocks, the tree, copy on write, the 2³¹ audit) and
[docs/26](../../docs/26-tiered-kv-and-memory-planner.md) (tiers, block files, the codec). Rules: [AGENTS.md](../AGENTS.md).
K0 (`KvDtype`, `KvQ4`, `KvSparse`) is chapter [4](04-model-architecture.md#42-k0-the-kv-dtypes).

| | | where |
|---|---|---|
| [9.1](#91-in-plain-words) | the idea | |
| [9.2](#92-how-it-works) | blocks, tree, eviction, a worked example, the spill files | `pool.rs`, `file_spill.rs` |
| [9.3](#93-the-unsafe-block-store) | the one `unsafe` piece and its protocol | `store.rs` |
| [9.4](#94-java-to-rust-map) | class by class | |
| [9.5](#95-what-is-different-from-java-and-why) | differences | |
| [9.6](#96-the-kvsequence-trait-for-c4-c5-x3) | what the backend packages adapt | `sequence.rs` |
| [9.7](#97-how-it-is-checked) | tests, oracles, loom | `tests/` |
| [9.8](#98-not-done-and-uncertain) | what is left | |

---

## 9.1 In plain words

🧸 Imagine the memory for the keys and values of a conversation as a shelf of small boxes, each holding the notes for 16
words. A conversation is a list: "my first 16 words are in box 7, the next 16 in box 3, ...". When two conversations start
with the same long system prompt, they can both point at the same boxes instead of copying them. Boxes are *counted*: a box
somebody points at is never emptied. A box nobody points at but that holds a known prompt stays on the shelf as a *cached*
box, and is emptied (oldest first, the ends of a prompt before its middle) only when a new box is needed. Before a box is
emptied it can be copied to disk, under a name made from *everything that was said before it*, so the next run can find it
again just by reading the same prompt. If somebody wants to *write* into a box that others can see, they first copy it.

## 9.2 How it works

📐 **Block** = `B` consecutive positions of every layer (`B = 16` typical). A `PagedSequence` is the table
`table[i] = physical block of positions [i*B, (i+1)*B)`. `refs[b]` counts the tables holding block `b`.

**The prefix tree** has one node per *full* block: the node reached by tokens `t[0..(i+1)B)` owns the block computed from
exactly those tokens. Nodes live in an arena (`Vec<Slot>`), ids are `(index, generation)`. Children are looked up by the first
token of their block; a block is found by comparing its `B` tokens.

**Block states**: used (`refs>0`), cached (`refs==0`, owned by a node), free (a LIFO stack of ids), never handed out
(`high_water` counts the ids ever issued; `hot_cap` limits it). `alloc` takes, in order: the free stack, a new id below the
cap, the least recently used evictable block, then asks the *reclaimer*, then fails with `KvPoolExhausted`.

**Eviction order** is a `BTreeSet` keyed `(tick, deeper first, serial)`; only cached blocks whose node has no resident
child are in it, so leaves go before inner nodes. Evicting writes the block to the `KvSpill` (if any) under the node's path
hash and unlinks the node; if the parent has become a childless cached block it joins the set.

**Path hash** (`path_hash`, wrapping 64-bit): `h = parent; for t in tokens { h = (h ^ (t as i64 as u64 + 0x9E3779B97F4A7C15)) *
0xFF51AFD7ED558CCD; h ^= h >> 32 } return h * 0xC4CEB9FE1A85EC53 ^ (h >> 29)`, root `0x2545F4914F6CDD1D`. Worked example from
the Java fixture: `tokens(seed 7, 16)` as the first block hashes to `8f76dc7b8e2ab08`, so its block file is
`<root>/433eed48acee49fa/8f76dc7b8e2ab08.kvb` (the directory is the first 8 bytes of SHA-256("fixture-fp") in hex).

**Worked example** (B = 4, pool of 20, from `fixtures/kv/pool_scenario.txt`): sequence 0 writes 40 tokens → blocks 0..9,
published; sequence 1 matches a prompt that forks at token 10: `match=10` (two full blocks and a half block), `adopt 9` retains
blocks 0,1 and *copies* the first rows of block 2 into a new block (`cow=1`), then writes its own tail. Later `evictall` writes
the cached blocks to disk (`sp=` counts them); `match 0 A 40` again returns `match=40 spilled=40` and `adopt` reads them back
(`rel=`). The complete expected output, line by line from Java, is `fixtures/kv/pool_trace.txt`.

**Block file** (`FileSpill`, little endian): `i32 0x4B564231 | i64 fingerprint | i64 path hash | i32 n | n × i32 token | i32
payload bytes | payload`. For the fixture block: 4 + 8 + 8 + 4 + 64 + 4 = 92 header bytes + 4608 payload (q4 of f16:
2 layers × 16 positions × 2 × 72 B) = 4700 bytes, exactly the Java file.

**Payload formats** (`KvBlockCodec`): native, q8 (int8 + f32 scale per head, Hadamard-rotated) or q4 (nibbles + f16 scale per
32), see docs/26 §26.2.4. **Tiers** (`TieredSpill`): an LRU of payloads in RAM; overflow is written by one I/O thread to the
lower store (`CodecSpill` → `FileSpill`); `prefetch` reads a file block into RAM ahead of the adoption. `FileSpill` keeps
the total under its budget by deleting least recently used files.

## 9.3 The unsafe block store

In Java the rows of a block are written by kernels and the GPU *outside* the pool's monitor. That is safe because of a runtime
protocol: **a referenced block is never evicted or reused, and it is either private (one reference, not in the tree: only that
sequence writes it) or published-immutable (whoever wants to write copies it first)**. Rust cannot express this in types, so
`BlockStore` (`store.rs`, the only `unsafe` in the crate besides `testing.rs`'s calls into it) is an anonymous memory map
(page aligned, zero-filled lazily, 64-byte aligned blocks, `usize` offsets so a 5 GB store works) or a file mapping, addressed
by block id through `unsafe fn read / write / ptr / copy_bytes` whose `# Safety` section is that protocol. In debug builds (all
`cargo test`) a per-block reader/writer flag makes a violation panic ("written while somebody else reads"). The pool itself
only calls the storage on blocks it just allocated (refs = 1) or retained, under its lock. A `KvStorage` implementation (the CPU
`CpuKvStorage` of C4, Metal's of X6) owns one `BlockStore` (or device buffers) and keeps the `unsafe` there.

## 9.4 Java to Rust map

| Java | Rust |
|---|---|
| `KvPool` (monitor) | `KvPool { Mutex<State> }`; every public method locks once, `State` methods are the "synchronized" bodies |
| `KvPool.Node` + `HashMap<Integer, ArrayList<Node>>` | `arena::Node`, `Arena`, `NodeId { idx, generation }` |
| `TreeSet<Node>` comparator | `BTreeSet<EvictKey { tick, Reverse(depth), serial, id }>` |
| `KvPool.Reclaimer` | `Reclaimer = Arc<dyn Fn(&mut PoolGuard) -> bool>`; the guard can `clear(&mut PagedSequence)` without re-locking |
| `KvSequence` (class) | `PagedSequence` (struct) behind the `KvSequence` trait |
| `KvSequence.TableSink` | `TableSink = Box<dyn FnMut(usize, u32) + Send>`, called under the pool lock |
| `KvSequence.Suspended` | `Suspended` (`#[must_use]`; `resume` or `discard`) |
| `KvStorage` (`ByteBuffer`) | `KvStorage` trait, byte slices, `&self` methods |
| `KvPools` (static `WeakHashMap`) | `KvPools` value owned by the model weights object |
| `KvSpill`, `instanceof TieredSpill` | `KvSpill` with provided `flush`, `close`, `tier_stats` |
| `FileSpill` | `FileSpill` (same bytes, same names), explicit tie-break in `trim` |
| `TieredSpill` (`LinkedHashMap` access order, executor) | `Lru` (map + `BTreeMap` of use counters), one `jllm-kv-tier` thread and a channel, `Condvar` for `drain` |
| `KvBlockCodec`, `CodecSpill`, `KvTier`, `KvTierConfig` | `KvBlockCodec`, `CodecSpill`, `tier::attach`, `KvTierConfig::new` (validating) |
| `KvSummary`, `KvReports` | `summary.rs` (outward-rounded halves, `bound`, `rank`, `top`), `reports::pool` (same JSON key order) |

## 9.5 What is different from Java and why

* **Ownership of pools.** Java's `KvPools` is a global `WeakHashMap` keyed by the weights object. Rust has no weak-keyed map
  (docs/30 §30.6); the pool belongs to the object it was keyed on: the model weights object owns a `KvPools`, `get(key, create)`
  makes or finds the pool (`create` may return `None`, remembered), `release()` closes. A pool also closes on drop (flushing the
  warm tier), idempotently.
* **No reentrant locking.** Java's monitor is reentrant (`beginWrite` → `alloc`; the reclaimer calls `clear`). Here the locked
  `State` is passed down, and the reclaimer gets a `PoolGuard`. Do not drop a `PagedSequence` (its `Drop` locks the pool)
  inside a reclaimer or table sink.
* **Errors.** `KvPoolExhausted` and the `IllegalArgumentException`s are `Result`s (`KvError::{Exhausted, Invalid}`) with Java's
  messages (the hot-cap message names `backend.kv-hot-mb`). After an `Exhausted` in `begin_write` the blocks allocated so far
  stay in the table, as in Java.
* **`FileSpill.trim` ties.** Java sorts by "last use" and leaves equal stamps in `ConcurrentHashMap` order; Rust breaks ties
  on the path hash, so the same history deletes the same files (docs/30 §30.6). Reads are plain `pread`s (Java maps payloads
  ≥ 64 KiB; same bytes).
* **Positions are `usize`, block ids `u32`**; the 2³¹ audit of docs/24 §24.2.9 disappears for the pool and the store.
* **`close()` of a sequence is `Drop`**, so a leaked sequence cannot leak blocks. A `Suspended` that is neither resumed nor
  discarded keeps its tail block referenced, as in Java; `#[must_use]` warns.
* The `FileSpill` fingerprint hash needs SHA-256: the `sha2` crate. `memmap2` backs the store; `loom` (only under
  `--cfg loom`) replaces the pool's mutex.

## 9.6 The `KvSequence` trait for C4, C5, X3

K0's four required methods are unchanged, so the model crate and its mocks still compile. K1 added two *provided* methods:
`as_paged()` / `as_paged_mut()` returning `Option<&PagedSequence>` (default `None`). The engine reaches `adopt`, `publish`,
`truncate`, `suspend`, ... through the `&mut dyn KvSequence` a slot returns by calling `as_paged_mut()`. **C4/C5/X3 do:** return a
`PagedSequence` (or an adapter that overrides `as_paged*`) from `SlotState::kv_sequence(_mut)`; implement `KvStorage` over a
`BlockStore` (CPU) or the Metal buffers (the `grow`/`copy`/`save`/`load` contract is the Java one, `save` writes exactly
`spill_bytes()` bytes in the canonical layout); build the pool with `KvPool::new(storage, max_blocks, format)`; write rows
only after `begin_write` and only into blocks it made private; mirror the table with `set_sink`.

## 9.7 How it is checked

`cargo test -p jllm-kv` (unit 21, `java_golden` 1, `java_trace` 6, `pool` 8, `tier` 6) and the loom tests (2).

| Test | What | Oracle |
|---|---|---|
| `tests/pool.rs` | `KvPoolTest`: sharing, copy on write, eviction/reclaimer, spill + restart + other fingerprint + the adopt-into-a-full-pool case, six threads; plus suspend/resume, a 4-thread stress test with eviction and spill, and a **million positions** (62 500 blocks, adopt, copy on write at the end) | Java assertions |
| `tests/tier.rs` | `KvTierTest` and the pool/spill part of `TierChecks`: tiers, prefetch, codec error and sizes, small hot cap, hard cap message, persist/reload, `attach` | Java assertions |
| `tests/java_trace.rs::pool_trace` | scripted scenario (`pool_scenario.txt`, 375 trace lines): block ids, tables, refcounts, counters, path hashes (incl. negative and extreme tokens) after every operation | Java 21 `KvPool.java` compiled in the scratchpad |
| `…::codec_*` | `KvBlockCodec` encode and decode bytes, f32/f16 × q8/q4 | Java 21 |
| `…::java_block_file` | a `.kvb` file written by Java's `FileSpill` is read; ours writes the same bytes; directory name and path hash equal | Java 21 |
| `tests/loom_pool.rs` | `RUSTFLAGS="--cfg loom" cargo test -p jllm-kv --test loom_pool --release`: a reader adopting a cached block vs a writer that needs all memory (loom `UnsafeCell` per block flags any race; a deliberately racy variant fails), and two retainers + books | loom 0.7 |
| `store.rs` unit tests | zero fill, alignment, file-backed persistence, the debug flag panic, a 5 GB map | |

Fixtures: `fixtures/kv/` (184 KB): `pool_scenario.txt`, `pool_trace.txt`, `codec_*.enc|dec`, `spill/…/*.kvb`. To regenerate, compile
copies of `kv/*.java`, `model/KvDtype.java`, `model/KvQ4.java` with Java 21 (the mapped-read branch of `FileSpill` cut out) and
run a harness that interprets the scenario (kept out of the repo, as AGENTS.md requires).

## 9.8 Not done and uncertain

* `TierChecks` / `PagedKvChecks` parts that need a backend (flat-vs-paged logits, `streamed`, `mappedSlabs`) and `TierEngineTest`
  belong to C5 / X6 / E-packages; they will use `RowStorage`-style storages over `BlockStore`.
* `CpuKvStorage` (file-backed slabs with transposed keys) is C4; `BlockStore::file_backed` is its building block.
* Memory-mapped payload reads of `FileSpill` are plain reads.
* Loom explores a 2-thread, 2–3-block model; the stress test and Java trace cover the rest. Prefetch/demote races in
  `TieredSpill` are exercised by tests with real threads, not by loom.
* `Cargo.lock` gained `sha2`, `memmap2` (already present), `tempfile`, `loom` entries.
