#!/usr/bin/env python3
"""Dequantize tensors (or their first rows) of a GGUF to little-endian f32 files.

usage: dequant.py FILE OUTDIR [--tensor NAME ...] [--rows N] [--per-type K]
  --tensor NAME   dequantize this tensor (repeatable)
  --per-type K    instead pick the first K tensors of every quant type found in the file
  --rows N        keep only the first N rows (row = ne0 contiguous elements); default all
Writes OUTDIR/<tensor name>.f32 and OUTDIR/index.json ({name: {type, ne, rows, row_len, file}}).
"""
import argparse, json, os
import numpy as np
from gguf import GGUFReader, GGMLQuantizationType as Q
from gguf.quants import dequantize


def dequant_rows(t, rows):
    ne0 = int(t.shape[0])
    total_rows = int(t.n_elements) // ne0
    n = total_rows if rows is None else min(rows, total_rows)
    if t.tensor_type in (Q.F32, Q.F16, Q.BF16):
        flat = np.asarray(t.data)
        if t.tensor_type == Q.BF16:  # raw bf16 bits (uint8 or uint16 depending on the reader)
            u = np.ascontiguousarray(flat).reshape(total_rows, -1).view(np.uint16)[:n]
            return (u.astype(np.uint32) << 16).view(np.float32).reshape(n, ne0), ne0, n
        return flat.reshape(total_rows, ne0)[:n].astype(np.float32), ne0, n
    # quantized: a row is whole blocks, so slice raw bytes of the first n rows
    raw = np.asarray(t.data).reshape(total_rows, -1)[:n]
    return dequantize(raw, t.tensor_type).astype(np.float32).reshape(n, ne0), ne0, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file"); ap.add_argument("outdir")
    ap.add_argument("--tensor", action="append", default=[])
    ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--per-type", type=int, default=0)
    a = ap.parse_args()
    r = GGUFReader(a.file, "r")
    by_name = {t.name: t for t in r.tensors}
    names = list(a.tensor)
    if a.per_type:
        seen = {}
        for t in r.tensors:
            if t.tensor_type in (Q.F32,) and False:
                continue
            c = seen.setdefault(t.tensor_type.name, [])
            # prefer 2-D weight matrices
            if len(c) < a.per_type and len(t.shape) >= 2:
                c.append(t.name)
        for v in seen.values():
            names += v
    os.makedirs(a.outdir, exist_ok=True)
    index = {}
    for nm in names:
        t = by_name[nm]
        arr, ne0, n = dequant_rows(t, a.rows)
        fn = nm + ".f32"
        arr.astype("<f4").tofile(os.path.join(a.outdir, fn))
        index[nm] = {"type": t.tensor_type.name, "ne": [int(x) for x in t.shape],
                     "rows": int(n), "row_len": ne0, "file": fn}
    with open(os.path.join(a.outdir, "index.json"), "w") as f:
        json.dump(index, f, indent=1)
    print(f"wrote {len(index)} tensors to {a.outdir}")


if __name__ == "__main__":
    main()
