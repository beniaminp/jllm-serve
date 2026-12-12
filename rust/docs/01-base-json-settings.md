# 01 Base crate: JSON, settings, errors

This chapter covers `crates/jllm-base`, the bottom of the workspace: the port of `json/Json.java` (work package F1,
JSON half) and of `config/Settings.java` with the bundled `jllm.properties` (B1), plus the error type every other
crate builds on. Plan: [docs/30 §30.9.2](../../docs/30-rust-rewrite.md#3092-crates) and
[§30.9.4](../../docs/30-rust-rewrite.md#3094-work-packages); Java side: [docs/28](../../docs/28-best-settings.md)
for what the settings mean.

Contents: [1.1 In plain words](#11-in-plain-words) · [1.2 JSON](#12-json) ·
[1.3 Java number formatting](#13-java-number-formatting) · [1.4 `.properties` files](#14-properties-files) ·
[1.5 Settings](#15-settings) · [1.6 Errors](#16-errors) · [1.7 What differs from Java](#17-what-differs-from-java) ·
[1.8 How it is checked](#18-how-it-is-checked) · [1.9 Not done](#19-not-done)

---

## 1.1 In plain words

🧸 Two small things that everything else leans on.

* **JSON.** The server speaks JSON, model files carry JSON, and the tests compare JSON. The Java engine has its own
  tiny JSON reader and writer; the Rust port has the same one, so a recorded response from the Java server and one
  from the Rust server are the same bytes: the same key order, `100.0` and not `100`, `1.0E-5` and not `0.00001`.
* **Settings.** One file of defaults (`jllm.properties`, 158 keys) that a second file and the command line can
  override: `--ctx 2048`, `--server.port=9000`, `--think`. Every value remembers where it came from, and
  `jllm config` prints the table.

The Rust base crate keeps the settings *raw* (text under a key); the meaning of the keys (sampling parameters,
quantization types, KV cache formats) is read by the crates that own those types.

## 1.2 JSON

📐 `jllm_base::json` mirrors `Json.java` function by function.

| Java | Rust |
|---|---|
| `Json.parse(String)` | `json::parse(&str) -> Result<Value>` |
| `Json.parseObject` | `json::parse_object` (`IndexMap<String, Value>`) |
| `Json.write(Object)` / `write(Object, StringBuilder)` | `json::write(&Value)` / `json::write_to` |
| `Json.map/list/str/num/dbl/bool(o, key, def)` | `Value::map/list/str/num/dbl/bool(key, def)` |
| `Json.obj(k, v, ...)` | `Value::obj([(k, v), ...])`; `Value::array(iter)` for `int[]`, `float[]`, ... |
| `Object` | `enum Value { Null, Bool, Long(i64), Double(f64), Float(f32), Str, Array, Object(IndexMap) }` |

* Objects are `IndexMap`: insertion order, and a repeated key keeps its first position but takes the last value, as
  `LinkedHashMap.put` does (`{"b":1,"a":2,"b":3}` writes back as `{"b":3,"a":2}`).
* Integral numbers are `Long`; a number that does not fit (`9223372036854775808`) or has `.`/exponent is `Double`.
  `1e999` is `Infinity`, which the writer prints as `null`.
* `MAX_DEPTH = 256`: 256 nested arrays parse, 257 fail with `JSON nesting deeper than 256 at offset 256`.
* The grammar is Java's, quirks included: raw control characters inside strings are accepted, `\u` takes four
  characters that `Character.digit(c, 16)` accepts (so fullwidth digits work and `\u+123` does not), `-0` is the long
  `0`, a leading zero is an error. Error text is `JSON <what> at offset <n>` with `n` in UTF-16 units.
* `Float` exists only for writing: Java code puts `Float` objects and `float[]` in maps and they print through
  `Float.toString`. The parser never produces it.
* Writer escapes: `\" \\ \n \r \t \b \f`, other controls and U+2028 / U+2029 as `\u00xx` in **lower case**; `\u007f`
  and all other non-ASCII are written raw.

Worked example, from the tests:

```
{"s":"a\"b","d":1e-5,"h":100.0,"big":1e7,"nan":NaN-as-null}
  -> {"s":"a\"b","d":1.0E-5,"h":100.0,"big":1.0E7,"nan":null}
```

## 1.3 Java number formatting

📐 `jllm_base::javafmt::double_to_string` / `float_to_string` reproduce `Double.toString` / `Float.toString` of
JDK 19+: among the decimals that read back as the same number take the **shortest** (but at least two digits long),
and of those the one **closest** to the exact value; ties go to the even digit. Layout: plain `ddd.ddd` for
10⁻³ ≤ |x| < 10⁷ with at least one digit after the point (`100.0`, `0.001`), otherwise `d.dddE±n` (`1.0E-5`,
`1.2345678E7`).

Rust's `{:e}` is shortest-round-trip too, but differs from Java in two places, both found by the differential test:

| value | Rust shortest | Java |
|---|---|---|
| `f64::from_bits(1)` (`Double.MIN_VALUE`) | `5e-324` | `4.9E-324`: with a one-digit shortest, Java picks the closest *two*-digit decimal |
| `-932038812355846.25` (an exact tie) | `...463e14` (rounds up) | `-9.320388123558462E14` (rounds to even) |

So the port takes the *length* from Rust's shortest form and the *digits* from Rust's exact `{:.Ne}` rendering
(correctly rounded, half to even), falling back to the shortest if that does not read back as the same number.
`Float.MIN_NORMAL` prints `1.1754944E-38` on Java 21 (older JDKs printed `1.17549435E-38`).

The same module has `parse_float` / `parse_double` (Java's `Float.parseFloat` syntax: trims, accepts `1.5f`,
`NaN`, `Infinity`, rejects Rust-only spellings such as `inf`), `trim` (`String.trim` removes everything ≤ U+0020),
and `digit16` (`Character.digit` for the BMP, with the table of decimal-digit scripts generated from JDK 21).

## 1.4 `.properties` files

📐 `jllm_base::properties` is a line-for-line port of `java.util.Properties.load(Reader)`: its `LineReader` state
machine and `load0` key/value splitting.

```
# comment                      ignored (a trailing backslash does NOT continue it)
chat.system = line one \       key ends at the first unescaped space, '=' or ':'
      continued \u00e9\tTab    the next line continues the value; its leading blanks are dropped
  -> chat.system = "line one continued é<TAB>Tab"
```

Details that matter: an odd number of trailing backslashes continues the line, an even number is an escaped
backslash; a blank line right after a continuation ends the entry; one `=` or `:` after the key's separator is
skipped, a second one belongs to the value; trailing blanks of a value are kept (`Settings.put` trims later);
`\t \r \n \f \uXXXX`, any other `\c` is `c`; `\u12` is `Malformed \uxxxx encoding.`. A later duplicate key wins.

## 1.5 Settings

📐 `jllm_base::Settings` (`settings.rs`). Two `BTreeMap<String, String>`: values and sources.

**Layers**, lowest to highest: the bundled defaults (`include_str!` of `crates/jllm-base/resources/jllm.properties`,
a copy of `src/main/resources/jllm.properties`; a unit test fails when the two differ), the external file
(`--config <path>`, else `$JLLM_CONFIG`, else `./jllm.properties` if it exists), the command line. Source strings
are `default`, the file path as given, `command line` (and `override` for `Settings::with`).

**Command line** (`parse_args`, same rules as Java):

* a first argument that does not start with `--` is the command word and is skipped; any later stray word is an
  error `unexpected argument 'x' (...)`;
* `--key value`, `--key=value` (the only way to pass a value that starts with `--`), a flag followed by another flag
  or by nothing is `true`;
* the 44 `ALIASES` (`--ctx` is `backend.ctx`, `--think` is `chat.thinking`, `--model` is `model.repo`, ...) are
  resolved when the pair is stored, and, in the form without `=`, already before the next argument is examined (that
  is what decides whether `--think` is a boolean key);
* a **bare boolean flag** is a key whose bundled default is `true`/`false` (plus `raw`): it takes the next argument
  only if that is a boolean literal (`true false yes no on off 1 0`), so `--think flase` is reported as an unexpected
  argument instead of being swallowed;
* unknown keys are `unknown option --x (see jllm.properties for valid keys)`; the CLI-only flags (`prompt raw
  config image audio out voice language translate words format speed`) are accepted from the command line but
  rejected in a file (`prompt is a command line flag (--prompt), not a setting: remove it from <file>`);
* values are trimmed (`String.trim`) when stored.

Example, `jllm config --ctx 99` prints, one line per key, sorted:

```
  backend.ctx                    = 99                                       (command line)
  model.repo                     = Qwen/Qwen3-0.6B                          (default)
```

(`"  %-30s = %-40s (%s)"`, built by `Settings::describe`.)

**Generic getters**: `get`, `has`, `opt`, `get_int`, `get_long`, `get_float`, `get_double`, `get_bool` (true/false,
yes/no, on/off, 1/0, anything else is an error), `get_enum(key, &[(name, value)])` (new: case-insensitive by name),
`keys`, `source`, `describe`, `with`. Java's `Settings` has no size parser ("16g"); none was added.

**Validation**: `Settings::validate()` ports every check of Java's `validate()` that needs nothing from a higher
crate: ranges (`server.port` 0..65535, `server.slots` 1..64, `backend.kv-block` a power of two ≥ 16, `image.*`,
`video.*`, `vision.*`, ...), the `auto|true|false` and `cpu|metal|auto` enums, the `.gguf` file name, and the
boolean keys. The messages are Java's: `<key> <what>, got '<value>'`.

**What the other crates add** (extension traits on `Settings`; the table is also in the module documentation):

| Java member | crate | keys |
|---|---|---|
| `speculation()` with its range checks | `jllm-engine` | `engine.speculative`, `engine.draft-tokens`, `engine.ngram-*`, `engine.draft-model` |
| `sampling()` -> `SamplingParams` | `jllm-engine` | `sampling.*` |
| `QType.parse` / `parseHead` | `jllm-formats` | `model.quant`, `model.head-quant` |
| `KvDtype.parse`, `KvBlockCodec.Format.parse`, `KvTierConfig.Stream.parse` | `jllm-kv` | `backend.kv-dtype`, `backend.kv-disk-format`, `backend.kv-stream` |
| `MoeSplit.parseLayers` | `jllm-metal` | `backend.metal.cpu-moe` |
| `AudioSettings.of` | `jllm-media` | `audio.*` |

Each should also offer a `validate_<area>(&Settings)` that the CLI runs after `validate()`.

## 1.6 Errors

📐 `jllm_base::Error` (`thiserror`, `#[non_exhaustive]`): `InvalidArgument` (Java's `IllegalArgumentException`:
bad flag, bad value; the display text is the Java message), `Json` (parse errors), `Io`, `Format` (damaged file),
`Unsupported`, `Other` (boxed foreign error). `exit_code()` is 2 for argument-style errors, as `Main` exits, else 1.
`Result<T>` is the alias.

## 1.7 What differs from Java

* **UTF-16 vs UTF-8.** A Rust `String` cannot hold a lone surrogate: `"\ud800"` (JSON) and `\ud800` (properties)
  become U+FFFD; a valid pair becomes one character. Non-BMP characters in JSON error offsets are counted as two
  units. The message `unexpected character '<c>'` shows the whole character where Java shows half a pair.
* **Order of `describe`**: both sort keys, Rust by UTF-8 bytes, Java by UTF-16 units (they agree below U+E000
  and on all keys that exist).
* **Which bad key is reported first** in an external file is unspecified in Java (hash order); the port sorts.
* `Integer.parseInt` / `Long.parseLong` also accept non-ASCII digits; the port accepts ASCII only.
  Hexadecimal floats (`0x1p3`) are not accepted by `parse_float`.
* `validate()` runs the generic checks only (§1.5), so with two mistakes in a file the message may name a different
  one than Java's.
* A missing config file is `Error::Io` with the bare path as the message (Java: `NoSuchFileException`).

## 1.8 How it is checked

* `fixtures/json/double_tostring.tsv`: 13,000+ doubles and 8,000+ floats with Java 21's `toString` (random bit
  patterns, subnormals, decimal-looking values, every power of ten, boundaries 1e-3 and 1e7, ties).
* `fixtures/json/cases.tsv`: 2,100 inputs (hand-written edge cases, random valid documents, truncations and
  mutations of them), each with Java's `write(parse(x))` or its exact error message.
* `fixtures/json/bmp_digit16.tsv`: `Character.digit(c, 16)` for the whole BMP.
* `fixtures/settings/`: what the Java `Settings.describe()` printed for the scenarios of `scenarios.tsv` (flags,
  aliases, external file from `--config` and from `$JLLM_CONFIG`, errors), using external files in
  `crates/jllm-base/tests/data/`. The Java side was run with `validate()` / `speculation()` / `sampling()` cut out.
* Unit tests: Double/Float tables, `.properties` rules (continuations, comments, escapes, separators), settings
  layering, bare booleans, the validation messages, the byte-equality of the bundled `jllm.properties` with the Java
  resource.

`cargo test -p jllm-base`: 35 tests (31 unit, 3 JSON golden, 1 settings golden).

## 1.9 Not done

* The typed settings views and the typed half of `validate()` (§1.5): they need types from crates that do not
  exist yet.
* `jllm config` itself (the CLI crate calls `Settings::load(args)?.validate()?` and prints `describe()`).
* Non-ASCII decimal digits in `Integer.parseInt`; hex floats.
