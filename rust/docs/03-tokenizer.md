# 03 Tokenizer crate: BPE, Unigram, GGUF vocabularies, chat templates

Crate `crates/jllm-tokenizer`: the port of the Java package `tokenizer/` (work packages T1, T2, T3 of
[docs/30 §30.9.4](../../docs/30-rust-rewrite.md)). The Java side is explained in [docs/04](../../docs/04-tokenizer.md)
(BPE, added tokens, families), [docs/16 §16.7 and §16.12](../../docs/16-gguf.md) (the tokenizer in a GGUF file, the
`tokenizer.ggml.pre` table) and docs/17 §17.5 (prompt cache); this chapter says what is different in Rust and how it is
checked.

Contents: [3.1 In plain words](#31-in-plain-words) · [3.2 Map of the files](#32-map-of-the-files) ·
[3.3 Encoding, worked example](#33-encoding-worked-example) · [3.4 Java regex on fancy-regex](#34-java-regex-on-fancy-regex) ·
[3.5 UTF-8 and UTF-16](#35-utf-8-and-utf-16) · [3.6 Chat templates](#36-chat-templates) ·
[3.7 GGUF tokenizers](#37-gguf-tokenizers) · [3.8 Prompt cache](#38-prompt-cache) ·
[3.9 How it is checked](#39-how-it-is-checked) · [3.10 Differences from Java](#310-differences-from-java) ·
[3.11 Not done](#311-not-done)

---

## 3.1 In plain words

🧸 A model reads numbers, not letters. The tokenizer cuts a text into pieces the model knows (`" capital"`, `"é"`, a
single emoji byte) and looks each piece up in a table; the other way round it glues the pieces back into text. The
*chat template* wraps a conversation in the markers the model was trained with (`<|im_start|>user ... <|im_end|>`). The
Rust crate does exactly what the Java classes do, down to which of two equally good merges wins, and the tests prove it
by running the same 1 100 awkward strings (Chinese, Arabic, emoji families, combining accents, runs of tabs, odd-case
contractions, special tokens in the middle of text) through both.

## 3.2 Map of the files

| Java | Rust (`src/`) | Notes |
|---|---|---|
| `Tokenizer` (+ `SequenceEncoder`) | `tokenizer.rs` | tokenizer.json BPE (byte-level and SentencePiece style), Unigram, WordPiece, `LlamaSpm`; piece cache; `SequenceEncoder` for text built from control strings and untrusted content |
| `AddedTokenTrie`, `LongLongMap` | `added_trie.rs`, `long_map.rs` | trie over `char`s with a bit set of first characters; open-addressed `u64 -> i64` map for the merge table |
| `Normalizers` | `normalizers.rs` | NFC/NFD/NFKC/NFKD (`unicode-normalization`), Lowercase, StripAccents, Nmt, Precompiled (`unicode-segmentation` for `\X`), Bert, Prepend, Strip, Replace |
| `PreTokenizers` | `pretokenizers.rs` | Split (5 behaviors, invert), ByteLevel, Metaspace, Digits, Whitespace(Split), Bert, Punctuation |
| `Unigram`, `SpmGreedy` | `unigram.rs`, `spm_greedy.rs` | Viterbi with HF tie-breaking; llama.cpp's greedy pair merging |
| `StreamDecoder` | `stream_decoder.rs` | holds back incomplete UTF-8 |
| `ChatTemplate` | `chat_template.rs` | the 20 hand-written formats |
| `GgufPre`, `GgufTokenizer` | `gguf_pre.rs`, `gguf_tokenizer.rs` | 81 `tokenizer.ggml.pre` names; metadata -> tokenizer.json -> `Tokenizer` |
| `PromptCache` | `prompt_cache.rs` | |
| `java.util.regex` (`UNICODE_CHARACTER_CLASS`) | `jregex.rs` | translation to `fancy-regex` |
| `new String(bytes, UTF_8)` | `javatext.rs` | the JDK's replacement-character counting |

Ids are `i32` as in Java: `-1` means "none" and `IMAGE_MARK = -2` is the pseudo id a picture (U+FFFC) becomes.
Errors are `jllm_base::Error::InvalidArgument` with the Java message text, except
`gguf_tokenizer::GgufTokenizerError::UnsupportedPreTokenizer`, which callers must tell apart (the loader then fetches the
original `tokenizer.json`).

## 3.3 Encoding, worked example

📐 `Tokenizer::encode` (Java `encode(text, true)`) runs: scan for added tokens (leftmost-longest) -> for each stretch of
ordinary text: normalizer -> pre-tokenizer chain -> per piece the model (merge loop, cached) -> ids.

Qwen3 (`"qwen2"` pre-tokenizer = the Qwen regex), text `"Hello, world!  x"`:

```
pre-tokenizer pieces   Hello | , |  world | ! |  |  x          (the two spaces: `\s+(?!\S)` takes one, the next joins " x")
byte-level alphabet    Hello | , | Ġworld | ! | Ġ | Ġx
merge loop per piece   "Ġworld" = Ġ w o r l d -> lowest-rank pair first, leftmost on ties -> one id
```

The merge loop is the Java one: a doubly linked list of symbols and a min-heap of `(rank << 32 | position)`; an entry
whose pair has changed since it was pushed is detected on pop by re-reading the pair and comparing ranks. For the
golden prompt of `fixtures/golden/qwen3-0.6b-q8_0-greedy.json` the ids `[785, 6722, 315, 9625, 374]` decode to
`"The capital of France is"` and encode back to the same ids.

`SequenceEncoder` (Java `newSequence`) is what chat templates use: control strings may contain special tokens, message
text may not; ordinary text between two special tokens is one run, so pre-tokenization never sees an artificial
boundary; `lstrip`/`rstrip` added tokens (Phi) swallow white space across pieces. It also reports *boundaries* for the
prompt cache (3.8): in Java through a callback, in Rust through `boundary_count()` / `last_boundary()` read after each
append (a callback that writes to variables of its caller does not borrow-check, and the polling form is simpler).

## 3.4 Java regex on fancy-regex

🧸 Java and Rust spell almost the same regular expressions; the few places they differ would silently cut text in a
different place, so they are translated or refused.

📐 `jregex::JavaRegex::new(pattern)` is `Pattern.compile(pattern, UNICODE_CHARACTER_CLASS)`. `fancy-regex` gives
look-ahead (`\s+(?!\S)`), atomic backtracking semantics for the alternation (leftmost alternative that matches wins, as
in Java) and Unicode classes. In both engines `\s` is Unicode `White_Space`, `\w` is Alphabetic + Mark + Nd + Pc +
Join_Control, `\d` is Nd. What is translated:

| Java | translation | why |
|---|---|---|
| `(?i:'s\|'t)` and an inline `(?i)` | each ASCII letter becomes `[sS]`; in classes `a-z` also gets `A-Z` | Java case-insensitivity is **ASCII only** without `UNICODE_CASE`; the `regex` crate folds Unicode, so `'ſ` (long s) would match `'s` and `K` (Kelvin) would match `k` |
| `\uXXXX` | `\x{XXXX}` | |
| `\Q...\E` | metacharacters escaped (and **not** `<` `>`: `\<` is a word boundary in the `regex` crate) | `Pattern.quote` |
| `\h \R \X \G \Z \e \c \0`, possessive quantifiers, `(?x)`-style flags | error naming the pattern | no known pattern uses them; failing beats cutting differently |

`&&` intersections in classes (`[\p{L}&&[^a-z]]`, which `GgufPre.javaRegex` writes for llama.cpp's look-ahead trick) and `\z`
work as they are. All 81 names of the pre-tokenizer table compile, including `\s{512}(?!\S)` (JAIS2) and DeepSeek's
huge letter class (the compiled-size limits are raised for that).

A hand-coded splitter would be faster; `fancy-regex` is fast enough for chat prompts (the 3 672 split checks of
`pre_splits` take 0.1 s) and keeps the patterns data, not code.

## 3.5 UTF-8 and UTF-16

Java strings are UTF-16, Rust's UTF-8. All offsets (pieces, scan positions, boundaries) are byte offsets and every
cut falls on a character boundary; piece lengths that Java counts in `char`s only matter for the piece cache limit
(64 chars, 64 bytes: the byte test implies the char test) and for WordPiece's `max_input_chars_per_word`, which Java
counts in code points and so does Rust. Orders that depend on position (Unigram relaxations, SPM bigram ties) are the
same because byte and UTF-16 offsets are both monotone.

`javatext::decode_utf8` is **not** `String::from_utf8_lossy`. `new String(bytes, UTF_8)` counts replacement characters
differently in one family of inputs: an encoded surrogate `ED A0 80` is one U+FFFD in the JDK (it reads three bytes as a
character, sees a surrogate) and three in Rust (Unicode "maximal subpart"). A differential test over 3 000 byte strings
built from valid and malformed fragments found 474 differences with `from_utf8_lossy`; the port of
`String.decodeUTF8_UTF16` has none. It matters for `decode` of arbitrary ids and for the `flush` of a stream that ends
inside a character.

Unicode data: Java 21 has Unicode 15.0, the Rust crates are newer. Characters assigned in 15.1 - 17 (and a few property
changes) can differ; the corpus avoids them, and docs/16 §16.12 lists the same caveat for llama.cpp's older tables.

## 3.6 Chat templates

`ChatTemplate::for_model_type(model_type)` / `for_model_type_with(model_type, Some(&tokenizer))` return a `Format` (a
`Copy`-sized value: the family enum plus an optional fixed date). `Format::render` gives the text,
`render_tokens` the ids (content encoded with special and protected tokens off), `stop_ids` the end-of-turn ids.
`ChatTemplate::llama3("26 Jul 2024")` and `::harmony("2025-08-05")` pin the date; without it the local date is read at
render time (`chrono::Local`), formatted as Python's `%d %b %Y` in the C locale (English month names written out, not
locale-dependent) and ISO for gpt-oss.

The 20 formats: `qwen3`, `qwen35`, `qwen3vl`, `qwen2`, `smolvlm`, `llama3`, `harmony` (gpt-oss), `llama4`, `granite`,
`deepseek` (R1 distill), `deepseek_v2`, `mistral`, `gemma`, `gemma4`, `phi3`, `phi4`, `phi4_14b`, `glm_edge`, `glm4`,
`mamba`. Each is a `match` arm that appends control pieces (`ctl`) and untrusted text pieces (`txt`) to an `Out`; a
U+FFFC inside a message becomes a control piece of its own, so the content around it stays text and the encoder emits
`IMAGE_MARK`. Python helpers are ported as written: `py_trim` is `str.strip()` as the Java code spells it (`\t..\r`,
`U+001C..U+0020`, U+0085, and the `Zs/Zl/Zp` characters; U+180E is not white space), `strip_nl` is `strip('\n')`.

`gen` is a reserved word in edition 2024, so the flag is `add_generation_prompt`.

## 3.7 GGUF tokenizers

`GgufTokenizerSpec` holds the `tokenizer.ggml.*` keys. `GgufMetadata` is the thin adapter trait (typed getters); it is
implemented for `jllm_formats::GgufFile` in this crate, so `gguf_tokenizer::from_gguf(&file)` is Java's
`GgufModel.tokenizer(file)`. `build(&spec)` writes the same tokenizer.json `Value` Java writes (so there is one encoder
for every model) and loads it:

* `gpt2`: byte-level BPE; token types decide special / user-defined / plain; `pre` picks the regex list (`gguf_pre`);
* `llama`: SentencePiece, `SpmGreedy`, a `Prepend ▁` + `Replace " " -> ▁` normalizer, Fuse/Strip decoder;
* `t5`: Unigram + Precompiled charsmap.

llama.cpp's control tokens by name (`CONTROL_BY_NAME`, 61 entries), the gpt-oss user-defined names and the Phi-3 `rstrip`
rule are copied. `UnsupportedPreTokenizer` is returned for an unknown `pre` (message lists the known ones) and for the
`gemma4`-style SPM BPE models.

## 3.8 Prompt cache

`PromptCache` keeps the ids of recent prompts under a 128-bit hash of each piece prefix and re-encodes only from the
last boundary of the longest known prefix. Differences: the LRU order of Java's access-ordered `LinkedHashMap` is a
logical clock per entry, eviction scans for the oldest (entries number in the hundreds); the keys still hash UTF-16
units, so a key equals Java's for the same text; boundary offsets are byte offsets. The cache borrows its tokenizer
(`PromptCache<'t>`); `render_tokens_cached` ignores a cache built for another tokenizer (pointer comparison, Java `!=`).

## 3.9 How it is checked

`cargo test -p jllm-tokenizer`: 97 tests (31 unit, 66 integration). Fixtures are in `fixtures/tokenizer/` (3.2 MB, each
file < 300 KB); downloads go to the git-ignored `fixtures/cache/`.

| Test file | Compared with | What |
|---|---|---|
| `gguf_qwen3.rs` | Java 21 `GgufTokenizer`+`Tokenizer` (`qwen3_gguf_*.json`) on `Qwen3-0.6B-Q8_0.gguf` | 1 100 strings (`corpus.json`) encoded with special tokens on and off, `decode`, 300 `StreamDecoder` piece lists, 400 random id sequences (partial UTF-8, specials, out-of-range ids), metadata; the golden prompt ids decode to the golden text |
| `chat_formats.rs` | Java 21 `ChatTemplate` (`chat_0/1.json`) | all 20 formats x 20 conversations x (gen, think) = 1 600 renders including error messages, 626 token id lists with the Qwen3 vocabulary, stop ids, protected tokens |
| `pre_splits.rs` | Java 21 `java.util.regex` | for every distinct `tokenizer.ggml.pre` regex list, the cut of 190 strings (piece lengths), the Java rewrite of each raw pattern, the flags of all 81 names |
| `utf8_decode.rs` | Java 21 `new String(bytes, UTF_8)` | 3 000 malformed byte strings |
| `families.rs` | Python `tokenizers` + Jinja (`hf/*.json`, copies of `src/test/resources/tokenizers`) | port of `TokenizerFamiliesTest`: 22 tokenizers (17 chat families, Unigram t5/albert/xlmr, WordPiece bert/mbert), ~190 cases each for encode, decode, stream, `special=false`, id sequences, chat renders (string and ids), stop ids, BOS, injection safety |
| `java_diff.rs` | Java 21 (`java/*.json`) | 400 corpus strings per tokenizer for the same 22, plus the GGUF `llama` path (Mistral pieces, scores `-id`, with and without `add_space_prefix`) and the GGUF `t5` path with the real charsmap |
| `tiny_models.rs` | hand-computed (ported from `TokenizerFamiliesTest`) | byte fallback, fused unknowns, Strip/Replace on Unicode white space, Metaspace decoder, Unigram ties, WordPiece, dropout ignored, every unsupported construct fails loudly, GGUF spec errors |
| `prompt_cache.rs` | a full render | port of `PromptCacheTest`: cached == full for 10 templates, edits, tiny budgets, side by side |

The tokenizer files of `families.rs` / `java_diff.rs` come from the Hugging Face repositories of docs/04 §4.11 into
`fixtures/cache/tokenizers/<name>/` (ungated mirrors `unsloth/Llama-3.2-1B-Instruct`, `unsloth/gemma-3-1b-it` for the gated
ones; gpt-oss, Llama 4 Scout and Granite 4 from their repositories); a missing directory skips that test with a message.
All 22 passed here.

**Regenerating the Java fixtures** (never in the repo; the Java sources are compiled unchanged on Java 21, no FFM
needed because the tokenizer classes only need `Json`):

```
S=src/main/java/org/robomiri/jllm; W=<scratchpad>
mkdir -p $W/jsrc/org/robomiri/jllm/{tokenizer,json} && cp $S/tokenizer/*.java $W/jsrc/org/robomiri/jllm/tokenizer/ && cp $S/json/Json.java $W/jsrc/org/robomiri/jllm/json/
python3 rust/xtask/py/... dump the tokenizer.* keys of the GGUF to JSON; run a Gen class in package org.robomiri.jllm.tokenizer
(so it can reach the package-private GgufPre and PreTokenizers) that builds the Spec and writes ids, decode, stream pieces, chat renders
```

The generator (`Gen.java`, `make_corpus.py`) is not committed; the corpus is (`corpus.json`, 1 100 strings, 289 hand-written).

## 3.10 Differences from Java

* `decode_utf8` as in 3.5; Unicode tables newer than JDK 21's.
* The `Split` behavior of a pre-tokenizer is validated when the tokenizer is built (Java fails at the first encode).
* A byte-level vocabulary token that contains a supplementary character outside the byte alphabet decodes to its UTF-8;
  Java's per-`char` loop would turn each surrogate half into `?`. No known vocabulary has such a token.
* `Message` has no null content or role (null content is `""`; a null role cannot be written, so Java's
  `invalid role: null` has no Rust twin).
* `StreamDecoder::push(id)` panics without a tokenizer (Java `IllegalStateException`); `SequenceEncoder::boundary_count`
  replaces the boundary callback; the piece cache is an `RwLock<HashMap>`.
* Error `Display` text is Java's; error *types* are `jllm_base::Error` (and `GgufTokenizerError`).

## 3.11 Not done

* Unigram/WordPiece/Metaspace paths are exercised only by the downloaded real tokenizers and tiny models; there is no
  llama.cpp build here, so `scripts/gguf-tokenizer-check.sh` (llama.cpp ids on 14 871 strings per pre name) and the
  `ggml-vocab-*.gguf` comparisons of `GgufTokenizerTest` are not ported; only Qwen3's GGUF could be compared (with Java and
  the HF tokenizer.json through the committed fixtures).
* The Java `GgufTokenizerLlamaCpp` synthetic-vocabulary generator and its `synthetic-llama-cpp.txt.gz` recording are not ported.
* Other tokenizer.json constructs listed as unsupported in `Tokenizer.java` stay unsupported (WordLevel, BPE affixes,
  `single_word`, `normalized`, other decoders / post-processors).
* Hand-coded splitters for the GPT-2 / Qwen / Llama 3 regexes (a speed option, 3.4) were not needed.
