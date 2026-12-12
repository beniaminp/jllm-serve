#!/usr/bin/env python3
"""Golden dequantization rows for every ggml block type, from the `gguf` Python package (the Python twin of ggml's
dequantize_row_*), into fixtures/golden/dequant-extra/. Complements dequant/ (rows of real files: Q8_0, Q4_0, Q4_1, Q4_K, Q6_K).

usage: make_dequant_extra.py OUTDIR

For every type there is a `<type>-random` entry: 4 rows x 512 weights built from RANDOM BLOCK BYTES whose f16 scale fields are
overwritten with valid finite halves (so every code path of the dequantizer sees every bit pattern, which a real model
does not), and for the types `gguf` can quantize (Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, MXFP4, BF16) a `<type>-quantized` entry made from
gaussian weights. `gguf` cannot quantize the K-quants and IQ types, but it dequantizes them.
Also `quantizer-gguf/`: gaussian input rows and the bytes `gguf` quantizes them to (Q4_0, Q8_0), the oracle of the engine's
quantizers (same scheme; the engine keeps the scale as f32 where the file has an f16).
Files: <name>.bin (raw block bytes, rows back to back), <name>.f32 (little-endian f32), index.json, index.tsv.
"""
import json, os, sys
import numpy as np
import gguf
from gguf import GGMLQuantizationType as T
from gguf.quants import dequantize

ROWS, COLS = 4, 512

# type -> (block bytes, block size, offsets of f16 scale fields)
GEOM = {
    "Q4_0": (18, 32, [0]), "Q4_1": (20, 32, [0, 2]), "Q5_0": (22, 32, [0]), "Q5_1": (24, 32, [0, 2]),
    "Q8_0": (34, 32, [0]), "Q2_K": (84, 256, [80, 82]), "Q3_K": (110, 256, [108]), "Q4_K": (144, 256, [0, 2]),
    "Q5_K": (176, 256, [0, 2]), "Q6_K": (210, 256, [208]), "IQ4_NL": (18, 32, [0]), "IQ4_XS": (136, 256, [0]),
    "MXFP4": (17, 32, []),
}
QUANTIZABLE = ["Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "MXFP4", "BF16"]


def f16_bytes(rng, n):
    v = (rng.standard_normal(n) * 0.05).astype(np.float16)
    return v.view(np.uint8).reshape(n, 2)


def random_blocks(rng, name):
    bb, bs, f16s = GEOM[name]
    nblk = ROWS * COLS // bs
    raw = rng.integers(0, 256, size=(nblk, bb), dtype=np.uint8)
    for off in f16s:
        raw[:, off:off + 2] = f16_bytes(rng, nblk)
    if name == "MXFP4":
        raw[:, 0] = rng.integers(110, 141, size=nblk, dtype=np.uint8)
    return raw.reshape(ROWS, -1)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(20260101)
    index = {}

    def emit(name, tname, raw, vals):
        raw.tofile(os.path.join(out, name + ".bin"))
        vals.astype("<f4").tofile(os.path.join(out, name + ".f32"))
        index[name] = {"type": tname, "rows": ROWS, "cols": COLS, "bin": name + ".bin", "f32": name + ".f32"}

    for name in GEOM:
        raw = random_blocks(rng, name)
        vals = dequantize(raw, getattr(T, name)).astype(np.float32).reshape(ROWS, COLS)
        assert np.isfinite(vals).all(), name
        emit(name.lower() + "-random", name, raw, vals)
    # F16, BF16, F32 rows
    h = (rng.standard_normal((ROWS, COLS)) * 3).astype(np.float16)
    emit("f16-random", "F16", h.view(np.uint8).reshape(ROWS, -1), h.astype(np.float32))
    b = ((rng.standard_normal((ROWS, COLS)) * 3).astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)
    emit("bf16-random", "BF16", b.view(np.uint8).reshape(ROWS, -1),
         (b.astype(np.uint32) << 16).view(np.float32))
    f = (rng.standard_normal((ROWS, COLS))).astype(np.float32)
    emit("f32-random", "F32", f.view(np.uint8).reshape(ROWS, -1), f)
    # quantized from gaussian weights
    for name in QUANTIZABLE:
        x = (rng.standard_normal((ROWS, COLS)) * 0.05).astype(np.float32)
        raw = gguf.quantize(x, getattr(T, name))
        vals = dequantize(raw, getattr(T, name)).astype(np.float32).reshape(ROWS, COLS)
        if name == "BF16":
            raw = np.ascontiguousarray(raw)
        emit(name.lower() + "-quantized", name, raw.reshape(ROWS, -1), vals)

    with open(os.path.join(out, "index.json"), "w") as fh:
        json.dump(index, fh, indent=1)
        fh.write("\n")
    with open(os.path.join(out, "index.tsv"), "w") as fh:
        for k, v in index.items():
            fh.write(f"{k}\t{v['type']}\t{v['rows']}\t{v['cols']}\n")

    # oracle of the engine's Q4_0 / Q8_0 quantizers
    qdir = os.path.join(out, "..", "quantizer-gguf")
    os.makedirs(qdir, exist_ok=True)
    qi = {}
    for name in ["Q4_0", "Q8_0"]:
        x = (rng.standard_normal((8, 128)) * 0.05).astype(np.float32)
        x[:, 5] *= 8  # an outlier per row
        raw = gguf.quantize(x, getattr(T, name))
        x.astype("<f4").tofile(os.path.join(qdir, name.lower() + ".in.f32"))
        np.ascontiguousarray(raw).tofile(os.path.join(qdir, name.lower() + ".bin"))
        qi[name.lower()] = {"type": name, "rows": 8, "cols": 128, "in": name.lower() + ".in.f32", "bin": name.lower() + ".bin"}
    with open(os.path.join(qdir, "index.json"), "w") as fh:
        json.dump(qi, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    main()
