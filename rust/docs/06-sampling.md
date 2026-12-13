# 06 Sampling and constrained decoding

Module `jllm_engine::sampling` (crate `crates/jllm-engine`, `src/sampling/`): the port of the Java package `sampling/`
(work packages S1 to S4 of [docs/30 §30.9.4](../../docs/30-rust-rewrite.md)). The Java side is explained in
[docs/09](../../docs/09-sampling.md) (the math of temperature, top-k, top-p, min-p and the penalties) and in
[docs/17 §17.7](../../docs/17-agent-speedups.md#177-constrained-tool-calls-and-jump-forward) (constrained tool calls,
jump-forward). This chapter does not repeat that; it says what is the same, what is different in Rust, and how it is
checked against Java.

Contents: [6.1 In plain words](#61-in-plain-words) · [6.2 Map of the files](#62-map-of-the-files) ·
[6.3 The random numbers and the sampler, worked example](#63-the-random-numbers-and-the-sampler-worked-example) ·
[6.4 Constraints: bytes, masks, the trie](#64-constraints-bytes-masks-the-trie) ·
[6.5 JSON schemas](#65-json-schemas) · [6.6 Tool calls and families](#66-tool-calls-and-families) ·
[6.7 How it is checked](#67-how-it-is-checked) · [6.8 Differences from Java](#68-differences-from-java) ·
[6.9 Not done](#69-not-done)

---

## 6.1 In plain words

🧸 The model ends every step with one score per word piece. **Sampling** turns the scores into one choice, like
drawing a ticket from a hat where likely pieces have many tickets. With the same *seed* the same ticket comes out of
the hat every time, so a request with `"seed": 42` gives the same text twice. The Rust port draws exactly the ticket
the Java engine draws, because it reproduces Java's random number generator (`java.util.SplittableRandom`) and the
order and the rounding of every float operation of the sampler.

**Constrained decoding** is a second hat rule: "only pieces that keep the answer valid JSON". The engine watches the
bytes written so far with a small state machine (it knows it is inside a string, after a key, in the middle of a
number) and asks it, for each candidate piece, "may these bytes come next?". For the rare case where the model's top
choices are all forbidden, the whole vocabulary is walked once along a *trie* (a tree of byte prefixes), so the
shared start of thousands of pieces is tested once, and the answer is remembered ("the mask") for the next time the
machine is in the same state.

## 6.2 Map of the files

| Java (`sampling/`) | Rust (`src/sampling/`) | Notes |
|---|---|---|
| `java.util.SplittableRandom` | `rng.rs` | SplitMix64, `nextLong`, `nextInt`, `nextInt(bound)`, `nextDouble`, `split`; bit-exact |
| `SamplingParams` | `params.rs` | record with the same checks and message texts |
| `Sampler` | `sampler.rs` | `sample`, `verify` (speculative decoding), the masked / relaxed variants, penalties, bias |
| `TokenConstraint` | `constraint.rs` | trait, the same eight methods |
| `TokenTrie` | `trie.rs` | first-child / next-sibling arrays; the walk is a loop, not a recursion |
| (`JsonConstraint.tokenTable`, the `WeakHashMap`s) | `table.rs` | `TokenTable`: the bytes of every token, and the trie it owns |
| `ByteConstraint` | `byte_constraint.rs` | `ByteConstraint<S>` over a byte automaton `S`; masks, lists, jump-forward, `MaskCache` |
| `JsonConstraint.Schema` | `schema.rs` | arena of nodes, compiler for the schema subset |
| `JsonConstraint` (automaton) | `json_constraint.rs` | `JsonState` (the pushdown automaton), `JsonConstraint = ByteConstraint<JsonState>` |
| `ToolCallConstraint` | `tool_call.rs` | `ToolState`, `Spec`, `ToolCallConstraint = ByteConstraint<ToolState>`, `ToolCallSyntax` |

The Java class hierarchy (an abstract `ByteConstraint` with two subclasses) is one generic struct and two type aliases.
`allows` and `allowed_tokens` take `&mut self` because they fill the lazily built mask; the Java methods mutated
private fields the same way.

## 6.3 The random numbers and the sampler, worked example

📐 **`SplittableRandom`** is a counter that grows by an odd constant (`gamma`, `0x9e3779b97f4a7c15` for the seeded
constructor) followed by a 64-bit mixing function:

```
seed += gamma
z = (seed ^ seed >>> 30) * 0xbf58476d1ce4e5b9
z = (z ^ z >>> 27)       * 0x94d049bb133111eb
nextLong   = z ^ z >>> 31
nextDouble = (nextLong >>> 11) * 2^-53          in [0, 1), 53 random bits
```

For `new SplittableRandom(42)` the first `nextLong()` is `-4767286540954276203` and the first `nextDouble()` is
`0.7415648787718233`. All multiplications are `wrapping_mul` in Rust (a plain `*` would panic in a debug build).

**A whole draw**, with the numbers of the unit test `doc_worked_example`: logits `[3, 2, 1, 0]`, temperature 0.6,
top-p 0.95, seed 42, vocabulary of 4.

```
inv_t   = 1 / 0.6                                   (f32)
weights = exp((logit - max) * inv_t)   (f64 exp, rounded to f32)
        = [1.0, 0.18887562, 0.03567399, 0.006737947]      sum 1.2312876
top-p   : cumulative weight / sum = 0.8122, 0.9656      ->  >= 0.95 at the second token: keep 2
total   = 1.0 + 0.18887562 = 1.1888756
r       = nextDouble() * total = 0.7415649 * 1.1888756 = 0.8816
walk    : acc = 1.0 after token 0, and r < 1.0           ->  token 0
```

Token 1 would have been drawn for any `nextDouble()` of 0.841 or more. The float details that keep the result equal to
Java's: the subtraction and the multiplication by `inv_t` are `f32`, the sum and the cumulative probabilities `f64`,
`exp` is computed in `f64` and rounded to `f32`, the comparison `cum >= top_p` widens the `f32` top-p to `f64`, and the
top-p test divides by the sum over the **whole vocabulary** when there was no top-k (the "nucleus" case of the Java
code). The sort of the nucleus candidates is a *stable* sort by `Float.compare` (so `-0.0 < 0.0` and NaN sorts last),
as `Arrays.sort` on boxed indices is.

**`verify`** (speculative decoding, docs/17) is the same distribution plus the accept test for the drafted token:
draw `nextDouble() * total` against the draft's weight; on rejection the draft's weight is removed and one more draw
is made. The order of the `next_double` calls is part of the contract and is copied.

**Constrained sampling** (`sample_constrained`, `sample_masked`, `verify_constrained`): greedy tests the argmax first;
otherwise the 256 most likely tokens are tested most likely first; only if none is allowed the constraint's own
allowed list (or the whole vocabulary) is searched. When the constraint is *relaxed* (free text between tool calls),
the sampler draws as if unconstrained and falls back to the masked distribution only when the drawn token is not
allowed. Java passed `IntPredicate` and a nullable constraint; Rust takes `&mut dyn FnMut(i32) -> bool` or
`&mut dyn TokenConstraint` (no `null`: unconstrained is plain `sample`).

## 6.4 Constraints: bytes, masks, the trie

📐 A [`ByteAutomaton`] is a state that can be copied and fed one byte (`feed -> bool`), plus `can_end`, `done`,
`allows_special`, `wide` (inside a string: most of the vocabulary is allowed), `relaxed` and `key` (a byte string that
identifies the set of allowed tokens). `ByteConstraint<S>` turns it into a [`TokenConstraint`]:

* `allows(token)`: feed the token's bytes into a copy of the state. After 300 checks in one state the whole allowed
  set is computed with the trie and later checks are one bit test.
* `allowed_tokens(compute)`: the allowed set as a sorted list when it has at most 2048 tokens and finding it visits
  at most 6000 trie nodes; memoized per state key in a `MaskCache` (256 states, least recently used out). A state
  met for the first time only leaves a "seen" mark unless `compute` is set, so one-off states do not pay.
* `jump(tok, max)`: the forced text (`forced_bytes`: while exactly one of the 256 byte values is allowed) is encoded
  with the tokenizer without special-token matching, the tokens that spell it are kept, and the last one is held back
  unless no vocabulary token extends it.

The **trie** is built from the table sorted by bytes (stable, so equal byte strings keep id order). For Qwen3 it has
333 625 nodes for 151 936 ids. `allowed` walks it with a stack of automaton states: a child gets a *copy* of the
state, the last child of a node takes the parent's state itself, and a byte the automaton refuses skips the whole
subtree. A mask in a structural JSON position visits a few hundred nodes (737 on average in the bench below; the Java
bench says about 780); a free-text state visits all 333 624.

**Where the caches live.** Java kept the token table and the trie in `WeakHashMap`s keyed by the tokenizer (docs/30
§30.6: there is no equivalent). Here `TokenTable::for_tokenizer(&Tokenizer)` returns an `Arc<TokenTable>` that owns the
bytes and the trie (built on first use, `OnceLock`); whoever owns the loaded tokenizer keeps that `Arc` beside it and
hands it to every constraint. The mask cache is an `Arc<Mutex<..>>` handle owned by the schema or tool set
(`MaskCache`, `Spec`), shared by the constraints made from it. A token with no bytes (special, or empty) is absent
from the table; that is Java's `null`.

## 6.5 JSON schemas

📐 `Schema::compile(&Value)` / `compile_with(&Value, lenient)` accept the same subset as Java: `type` (one or a list),
`properties`, `required`, `additionalProperties` (bool or schema), `items`, `enum`, `const`, `anyOf` / `oneOf` whose
alternatives start with different JSON types, local `$ref`, `minItems` / `maxItems`, `minLength` / `maxLength`,
`nullable`; annotations are ignored; anything else is an error naming the keyword (strict) or ignored (lenient, for
tool parameters). The error texts are Java's (`JSON schema keyword 'pattern' (at #) is not supported; supported: ...`).

A Java `Schema` object pointed to others, with a placeholder per `$ref` so a recursive schema is a cycle. In Rust a
schema is an **arena**: `Vec<Node>` with indices, the root, and a process-unique id. The placeholder of a `$ref` is a
node with `target = Some(i)`; `resolve` follows targets. Node 0 of every arena is "any value" (Java's static `ANY`).
Recursion stays at compile time (depth = the schema's nesting, which the JSON parser limits to 256, and a `$ref` cycle
is cut by the placeholder). The two walks used while checking text, `kinds` and `for_kind` over `anyOf` alternatives,
carry a depth guard of 256 (Java overflowed its stack on an alternative that contains itself).

**The automaton** is a `Vec<Frame>` stack driven by a loop (`feed` repeats while a handler answers `AGAIN`, the "this
byte belongs to my container" case). Frame kinds: value, object, array, string, number, literal (an enum or `true`,
`false`, `null` being matched). The depth limit is memory, as in Java; `MAX_WS = 64` blanks and one newline in a row
are allowed between tokens. A key string frame does not need Java's `owner` pointer: it always sits directly above its
object. In **canonical** mode (tool-call arguments) the only whitespace is one space after `:` and `,`.

Worked example, schema `{"type":"object","properties":{"n":{"type":"integer"}},"required":["n"]}`:

```
{          F_VALUE sees '{'  -> F_OBJECT, phase OPEN
"          OPEN + '"'        -> push a key string frame
n          key bytes buffered: "n"
"          closing quote     -> key done, object phase COLON, seen = ["n"]
:          COLON             -> push a value frame for the schema of "n" (integer)
1 2        number frame: START -> INT -> INT
}          '}' is not a digit: the number is complete (AGAIN), pops; the object closes: "n" is in seen
           depth 0: done, nothing may follow
```

`{}` fails at the `}` (required `n` missing), `{"n": 1.5` fails at the `.` (the number frame is `integer`).

## 6.6 Tool calls and families

📐 `ToolCallConstraint` is a second automaton over the Hermes / Qwen envelope (docs/17 §17.7): free text, and after
`<tool_call>` exactly `\n{"name": "NAME", "arguments": ARGS}\n</tool_call>`, with the names as a prefix tree over the
offered tools and ARGS a canonical JSON automaton of that tool's (leniently compiled) parameters. `Spec::compile`
takes the OpenAI `tools` array; `required(bool)`, `thinking(bool)`, `only(name)` and `answer(schema)` give the modes
(`tool_choice` auto / required / named, a `<think>` block before a forced call, `response_format` next to `tools`).
`ToolCallConstraint::new(&spec, table, prompt_in_think)` makes the per-sequence constraint.

**Per family.** The Java engine has one syntax: families whose own tool format differs (Llama 3's bare JSON,
Mistral's `[TOOL_CALLS]`) are served through the same Hermes prompt (docs/17 §17.7.2). So the Rust port has one
syntax too. `ToolCallSyntax::for_format(&Format)` is the place where the chat template's family
(`ChatTemplate::for_model_type(..)`, `Format::name()`) selects the syntax; today it returns `Hermes` for every
family. What does differ per family is the **vocabulary**: the same envelope allows different token sets in a Qwen3
(151 936 ids), Llama 3 (128 256), Gemma (256 000) or Mistral (32 768) vocabulary and jump-forward cuts the forced
text differently; the tests check masks and jumps on 17 family tokenizers.

## 6.7 How it is checked

Differential fixtures in `rust/fixtures/sampling/` (all under 330 KB) come from the Java classes `Sampler`,
`SamplingParams`, `JsonConstraint`, `ByteConstraint`, `TokenTrie`, `ToolCallConstraint` and the tokenizer, copied
into the scratchpad and compiled with Java 21 (they compile unchanged), plus a generator class in the same package
(for the private fields of the sampler). The generator is not committed (AGENTS.md); regenerate by compiling the
classes of `src/main/java/.../{json,tokenizer,sampling}` with `javac` 21, adding a driver that writes the files below,
and running it with `Qwen3-0.6B`'s tokenizer metadata dumped by `scratchpad/dump_spec.py`.

| Fixture | Test | What it holds |
|---|---|---|
| `rng.json` | `sampling_java::splittable_random_matches_java` | 14 seeds: 8 `nextLong`, 6 `nextInt`, `nextInt(bound)` for 10 bounds (powers of two, non-powers, near `Integer.MAX_VALUE`), 6 `nextDouble`, a `split()` child and the parent after it; a hash of 100 000 consecutive `nextDouble`s |
| `exp.json` | `exp_matches_java_after_rounding_to_f32` | `Math.exp` of 16 000 arguments the sampler produces |
| `sampler.json` | `sampler_and_verify_match_java` | 200 cases (vocabulary 50 / 300 / 1000; temperature, top-k incl. k >= vocabulary, top-p, min-p, repetition / presence / frequency penalties, logit bias, ties, prompt ids out of range, seeds), 12 steps each alternating `sample`, `verify` with the argmax as draft, `verify` with a random draft: the token and a hash of the whole distribution (candidate ids, `f32` weight bits, `f64` total bits) at every step |
| `sampler_constrained.json` | `constrained_sampling_matches_java` | 100 runs of up to 70 steps over a synthetic 700-token vocabulary: `sample` and `verify` under JSON and tool-call constraints (relaxed free-text states, forced calls, answers, thinking), greedy and sampled |
| `json_constraint.json` | `json_schema_accepts_and_rejects_like_java`, `schema_compile_errors_match_java` | 34 schemas (the bench schema, tool parameters, recursion by `$ref`, enums with shared prefixes, escaped names, closed objects, length and count limits, lenient quirks), 2 047 byte strings (valid examples and mutants): the length of the accepted prefix, `can_end`, `done`; forced bytes at three cut points; 19 compile errors, strict and lenient, with Java's message |
| `json_masks.json` | `json_masks_over_qwen3_match_java` | 88 prefixes: the allowed-token set over the Qwen3 vocabulary (count, hash, ids when few), the number of trie nodes, `allowed_tokens(true)` (length, hash, or none) |
| `toolcall.json` | `tool_call_automaton_matches_java` | 7 modes x 2 (prompt in think or not) x 86 texts: accepted prefix, `can_end`, `done`, calls made, relaxed, forced bytes |
| `toolcall_masks.json` | `tool_call_masks_and_jumps_over_qwen3_match_java` | masks, forced bytes and jump-forward token ids at 32 (mode, prefix) pairs; jump-forward of canonical JSON at 6 prefixes |
| `toolcall_families.json` | `tool_call_masks_over_every_family_match_java` | 17 tokenizers: vocabulary size, hash of all token bytes, trie size, masks and jump ids after 4 prefixes, a JSON mask |

Everything passes with identical tokens, hashes and counts. Findings and details:

* **The sampler matches bit for bit**, including the `f64` total and the `f32` weight bits of 2 400 distributions. The
  one platform dependency is `Math.exp`: HotSpot's intrinsic and the C library's `exp` differ in the last bit of the
  `f64` for 39 of 16 000 arguments (never by more than one ulp), and for none after the rounding to `f32` that
  every use applies, so no weight, no sum of weights and no token differs. The test asserts that.
* The brute-force masks (feed every token's bytes to the automaton) equal the trie walk in every case, and `allows()`
  through the lazily built mask equals the per-token check.
* The tests that port Java test programs: `tests/toolcall_port.rs` is `ToolCallTest` (lenient schemas, the 16
  automaton cases and the mode checks, mask equality after six prefixes, jump-forward tokens, and the scripted fake
  model: constrained greedy writes the script despite masked distractions, an unconstrained run does not, jump-forward
  writes the same text in fewer passes, `tool_choice: required` forces the call and the call parses);
  `tests/constraint_bench.rs` is the `--quick` mode of `ConstraintBench` (every sampled token allowed, greedy picks the
  most likely allowed token by brute force, the reference text completes the constraint, 74 masks of 737 nodes on
  average); `tests/fast_masks_off.rs` is "masks off: identical tokens" (a separate binary: the switch is global).
* Skips: the tests that need `Qwen3-0.6B-Q8_0.gguf` or a tokenizer from `fixtures/cache/tokenizers/` print
  `SKIPPED: ...` when the file is absent; the rest (`rng`, `exp`, `sampler`, the JSON automaton, the unit tests) run on
  a fresh clone.

## 6.8 Differences from Java

| Java | Rust | Why |
|---|---|---|
| `WeakHashMap` token table and trie | `TokenTable` owns both; the caller keeps one `Arc` per tokenizer | docs/30 §30.6 |
| `ByteConstraint` abstract class, `State` interface | `ByteConstraint<S: ByteAutomaton>`, type aliases | monomorphic, no virtual call per byte |
| `IllegalArgumentException` from `accept` | `Result<(), jllm_base::Error>` | no exceptions for control flow |
| `int[]` from `allowedTokens` | `Option<Arc<[i32]>>` shared with the cache | no copy |
| `Frame.owner` pointers re-pointed on `copy` | a key string frame is implicit above its object | no back-references |
| `Schema` object graph | arena of nodes with indices | cycles without `Rc` |
| object keys as `String` (`new String(bytes, UTF_8)`) | keys as bytes | equal for well-formed keys; Java would also conflate two different malformed byte strings |
| a `$ref` chain without content (`{"$ref":"#"}`) throws `IllegalStateException` at the first byte | a compile error `a $ref cycle without content` | found earlier, same message |
| unbounded recursion in `kinds` / `for_kind` over self-containing `anyOf` | depth guard 256 | no stack overflow |
| `jllm.constraint.masks` system property | `set_fast_masks(bool)` (the engine applies `engine.constraint-masks`) | no JVM properties |
| `masksComputed` / `nodesVisited` statics | `mask_stats()` atomics | same |
| unseeded `new SplittableRandom()` | seeded from the process's entropy | nothing can depend on it |
| mask-cache keys: `List<Object>` with schema identity | byte-string keys with the schema arena's unique id | injective, no hashing of objects |
| `Math.exp` | `f64::exp` | see 6.7: equal after rounding to `f32` |
| recursive `TokenTrie.walk` | explicit stack | long tokens cannot overflow the stack |

## 6.9 Not done

* The parts of `ToolCallTest` that run the **Engine** (speculation under the constraint with prompt lookup and a draft
  model, adopting prefixes, the real Qwen3-0.6B run on the CPU backend) are not ported here: they need the engine,
  speculator and CPU backend packages. `Sampler::verify*` and `TokenConstraint::copy` (what speculation uses) are
  ported and checked by `sampler_constrained.json`.
* The timing mode of `ConstraintBench` (microseconds per token) is not ported.
* `ToolCallSyntax` has one member; a second syntax (Llama 3's bare JSON, Mistral's `[TOOL_CALLS]`) is a new feature,
  not a port.
* Only the Hermes `ToolCallFormat.parse` side of `web/tools` is Java's `jllm-web` and belongs to the server package.
