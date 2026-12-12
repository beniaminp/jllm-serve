# Golden data

Small committed fixtures (each file < 1 MB) produced by the Python oracle in `../../xtask/py/`
(the `gguf` package and numpy). Explained in [docs/00](../../docs/00-oracles-and-fixtures.md).

| Path | What |
|---|---|
| `dequant/Qwen3-0.6B-<Q>/*.f32`, `index.json` | first 4 rows (little-endian f32) of 3 tensors per quant type of the real files: Q8_0 (Q8_0), Q4_0 (Q4_0, Q4_1, Q6_K), Q4_K_M (Q4_K, Q6_K), Q6_K (Q6_K). `index.json` gives type, ggml shape, rows, row length |
| `qwen3-0.6b-q8_0-greedy.json` | 3 token-id prompts (looked up in the GGUF vocabulary, strings recorded), first-position top-10 logits, 16 greedy continuation ids |
| `tiny/tiny-qwen3-<t>.gguf` + `.golden.json` | 2-layer random Qwen3 (embd 64, 4 heads, 2 KV heads, head_dim 32, ffn 128, vocab 256) in f32, f16, bf16, q8_0, q4_0, q4_1, q5_0, q5_1 (separate `output.weight`) and `f32-tied` (no `output.weight`); 3 prompts, top-10 first logits, 16 greedy ids |

Prompts of the real model (token strings, GPT-2 byte-level: `Ġ` is a leading space): `capital` = The Ġcapital Ġof
ĠFrance Ġis (ids 785 6722 315 9625 374, continues `ĠParis`), `hello` = Hello , Ġworld (9707 11 1879),
`fox` = The Ġquick Ġbrown Ġfox Ġjumps Ġover Ġthe Ġlazy (continues `Ġdog`).

## Regenerate

Needs `pip install gguf numpy` (gguf 0.19 / numpy 2.x were used).

```sh
cd rust
cargo run -p xtask -- fetch-models            # = bash xtask/scripts/fetch-models.sh  (about 1.9 GB into fixtures/cache/models/)
cargo run -p xtask -- golden                  # = python3 -I xtask/py/make_golden.py   (about 40 s)
cargo run -p xtask -- golden --only tiny      # only the synthetic models (under a second); also: real, dequant
```

Single pieces by hand:

```sh
python3 xtask/py/gguf_dump.py fixtures/cache/models/Qwen3-0.6B-Q8_0.gguf > dump.json
python3 xtask/py/dequant.py FILE OUTDIR --tensor token_embd.weight --rows 4      # or --per-type 3
python3 xtask/py/ref_qwen3.py FILE --prompt 785,6722,315,9625,374 --n 16 --top 10
```

The tiny models are deterministic (fixed seeds); regenerating them must give identical bytes for the same
`gguf` version. A different `gguf` version may change the quantizer's rounding: review the diff before committing.
