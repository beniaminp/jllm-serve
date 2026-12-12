# 0. Oracles and fixtures: what the Rust port is compared against

The plan for proving the port ([docs/30 §30.8](../../docs/30-rust-rewrite.md)) names the Java engine first. A JDK 26
is not always at hand, so this chapter is the second line: a small Python reference that anyone can run, real
weights to feed it, and the numbers it produced, committed as golden files. Rules for the files:
[AGENTS.md](../AGENTS.md).

| | | where |
|---|---|---|
| [0.1](#01-in-plain-words) | the idea | |
| [0.2](#02-the-pieces) | scripts, models, golden files, commands | `xtask/`, `fixtures/` |
| [0.3](#03-how-the-reference-computes) | the forward pass, line by line, with a worked shape example | `xtask/py/ref_qwen3.py` |
| [0.4](#04-how-to-use-it-in-a-test) | the tolerances that make sense per category | |
| [0.5](#05-measured) | time per token, sizes | |
| [0.6](#06-limits) | what it cannot prove | |

---

## 0.1 In plain words

🧸 You have translated a cookbook into another language. To check it, you do not read both books side by side;
you cook a few dishes from the old book, photograph them, and keep the photos. After each change you cook from the
new book and compare with the photos. This chapter holds the photos (golden files), a slow but simple cook who
follows the recipe literally (a numpy program with no tricks), and the shopping list for real ingredients (the
model download script).

## 0.2 The pieces

📐 **Scripts** (`rust/xtask/py/`, Python 3, packages `gguf` and `numpy`):

| File | What it does |
|---|---|
| `gguf_dump.py` | metadata and tensor table of a GGUF as JSON (arrays shortened unless `--full`) |
| `dequant.py` | dequantizes named tensors, or `--per-type K` tensors of each type, first `--rows N` rows, to little-endian f32 files and an `index.json`. Uses `gguf.quants.dequantize`, the Python twin of ggml's `dequantize_row_*` |
| `ref_qwen3.py` | numpy forward pass of a dense Qwen3 GGUF; prints greedy ids and top-k first logits as JSON |
| `vocab_lookup.py` | token string to id by plain vocabulary lookup (no tokenizer is needed for the fixtures) |
| `make_golden.py` | regenerates all of `fixtures/golden/` |

**Models** (`fixtures/cache/models/`, git-ignored, `cargo run -p xtask -- fetch-models`):

| File | Source | Bytes | Types inside |
|---|---|---|---|
| Qwen3-0.6B-Q8_0.gguf | Qwen/Qwen3-0.6B-GGUF | 639 446 688 | Q8_0 + F32 norms |
| Qwen3-0.6B-Q4_0.gguf | unsloth/Qwen3-0.6B-GGUF | 382 156 480 | Q4_0, Q4_1, Q6_K, F32 |
| Qwen3-0.6B-Q4_K_M.gguf | unsloth/Qwen3-0.6B-GGUF | 396 705 472 | Q4_K, Q6_K, F32 |
| Qwen3-0.6B-Q6_K.gguf | unsloth/Qwen3-0.6B-GGUF | 495 107 776 | Q6_K, F32 |

The Qwen repository only holds the Q8_0 file. Qwen3-0.6B has 28 layers, embedding 1024, 16 query heads and 8 KV
heads of size 128 (so the query projection is 1024 to 2048), RoPE theta 1 000 000, and **no `output.weight`**:
the output matrix is `token_embd.weight` again. Q5_K, Q3_K, Q2_K and the IQ types are not in these files; no
golden exists for them (`gguf` cannot quantize them either, so no tiny fixture).

**Golden files** (`fixtures/golden/`, all below 1 MB): see [its README](../fixtures/golden/README.md) for the
list and the exact commands. The tiny models are 2-layer random Qwen3 files written with `gguf.GGUFWriter`,
8 to 530 KB each, one per type `gguf.quants` can quantize with a block size that divides the dimensions
(F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1), plus an F32 file without `output.weight`.

## 0.3 How the reference computes

📐 Everything is float32; the weights are dequantized once at load. For a prompt of T new tokens (the same code
does prefill with T > 1 and decode with T = 1; the KV cache is a growing array):

```
x      = token_embd[ids]                                   [T, 1024]
per layer:
  h    = rms(x) * attn_norm                                rms(v) = v / sqrt(mean(v^2) + eps)
  q    = (h @ Wq^T) as [T, 16, 128]; k, v = ... as [T, 8, 128]
  q, k = rms over each head's 128 values * q_norm / k_norm       (QK-norm, before RoPE)
  q, k = RoPE neox: element i pairs with i + 64, angle = pos * theta^(-2i/128)
  scores[h] = q[h] . k[h // 2] / sqrt(128), causal mask, softmax, weighted sum of v[h // 2]   (GQA)
  x   += concat(heads) @ Wo^T                              [T, 2048] -> [T, 1024]
  h    = rms(x) * ffn_norm
  x   += (silu(h @ Wgate^T) * (h @ Wup^T)) @ Wdown^T
logits = (rms(x[-1]) * output_norm) @ W_out^T              W_out = token_embd when output.weight is absent
```

Worked shape check for the capital prompt (5 tokens): `Wq` is stored as ggml `ne = [1024, 2048]`, which numpy
sees as 2048 rows of 1024; `h` is `[5, 1024]`, `h @ Wq^T` is `[5, 2048]`, reshaped to 5 tokens x 16 heads x 128.
The first logits give ` Paris` (id 12095) 17.40 against 14.20 for the runner-up ` the`, and the 16 greedy ids
continue `ĠParis . ĠThe Ġcapital Ġof ĠFrance Ġis Ġalso Ġthe Ġcapital Ġof Ġthe Ġcountry Ġof ĠFrance .`.

Differences from llama.cpp or the Java engine that can move a logit in the last digits: sums are done by numpy
(BLAS, pairwise or blocked), the cos/sin of RoPE are computed in float64 then rounded, and activations are never
quantized (llama.cpp quantizes activations to Q8_0 or Q8_K before a quantized dot product). That is why logits are
compared with a tolerance and not bit for bit.

## 0.4 How to use it in a test

- Dequantized rows (`dequant/`): the Rust dequantizer must match **bit-exactly** (the arithmetic is one f16 to f32
  conversion and one multiply per value; K-quants add a few more f32 operations in a fixed order).
- Greedy ids of the tiny models: exact for F32, F16, BF16, Q8_0 and the 5-bit types when Rust dequantizes to f32
  and computes in f32 with tolerance-level differences; a flipped id means a real bug or a near tie. Check the gap
  between the top two logits in the golden (`first_top`) before blaming a kernel. A Rust path that quantizes
  activations (as the Java engine does) will not reproduce these ids exactly; compare logits with a tolerance
  and require top-1 agreement and top-5 overlap.
- The `f32-tied` tiny model's greedy ids repeat one token (with a tied random output matrix the input token wins);
  its `first_top` logits are the useful part of that golden.
- Tests that need `fixtures/cache/models/*` skip when the file is absent, as AGENTS.md says.

## 0.5 Measured

On this 4-core x86-64 machine (numpy 2.5, BLAS threads on): loading and dequantizing Qwen3-0.6B-Q8_0 takes 7 s;
prefill of 5 tokens 0.13 s; **decode about 0.07 s per token** (14 tokens/s, in f32 with weights held as 2.4 GB of
float32). `cargo run -p xtask -- golden` takes about 40 s in total. Golden data on disk: 2.6 MB in 42 files.

## 0.6 Limits

- The oracle shares its dequantizer with the file format's reference implementation, not with the Java code. If
  the Java engine and `gguf` ever disagree, ggml (llama.cpp) is the tie-breaker (AGENTS.md order).
- No tokenizer or chat template oracle here; prompts are token ids looked up in the vocabulary. Tokenizer ids
  come from the Java engine or HF `tokenizers` later (docs/30 §30.8, point 3).
- Only dense Qwen3; MoE, Qwen3-Next and the other families need their own references.
- Not done: K-quant and IQ tiny fixtures (the `gguf` package cannot quantize them), Q5_K/Q3_K/Q2_K real-file rows,
  llama.cpp build in `fixtures/cache/llama.cpp`, Java-generated fixtures (no JDK 26 was used).
