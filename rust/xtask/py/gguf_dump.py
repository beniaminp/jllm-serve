#!/usr/bin/env python3
"""Print a GGUF file's metadata and tensor table as JSON (oracle: the `gguf` package).

usage: gguf_dump.py FILE [--no-big-arrays]
Large arrays (tokenizer vocab etc.) are shortened to their first 8 items plus a length unless --full is given.
"""
import argparse, json, sys
import numpy as np
from gguf import GGUFReader, GGUFValueType


def field_value(f, full):
    t = f.types[0]
    if t == GGUFValueType.ARRAY:
        et = f.types[-1]
        n = len(f.data)
        def one(i):
            return decode(f.parts[f.data[i]], et)
        items = [one(i) for i in range(n if full else min(n, 8))]
        return {"array_len": n, "elem_type": et.name, "items": items}
    return decode(f.parts[f.data[0]], t)


def decode(part, t):
    if t == GGUFValueType.STRING:
        return bytes(part).decode("utf-8", "replace")
    v = part[0] if len(part) == 1 else part
    if isinstance(v, np.generic):
        v = v.item()
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--full", action="store_true", help="do not shorten arrays")
    a = ap.parse_args()
    r = GGUFReader(a.file, "r")
    out = {"file": a.file, "metadata": {}, "tensors": []}
    for k, f in r.fields.items():
        out["metadata"][k] = field_value(f, a.full)
    for t in r.tensors:
        out["tensors"].append({
            "name": t.name,
            "type": t.tensor_type.name,
            "shape": [int(x) for x in t.shape],  # ggml order: ne0 (fastest) first
            "n_elements": int(t.n_elements),
            "n_bytes": int(t.n_bytes),
            "data_offset": int(t.data_offset),
        })
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()
