#!/usr/bin/env python3
"""Tiny safetensors fixtures written by hand (struct + json + numpy, no `safetensors` package) into
fixtures/golden/safetensors/ for crates/jllm-formats.

usage: make_safetensors.py OUTDIR
  tiny.safetensors            every readable dtype, a scalar, an empty tensor, __metadata__
  sharded/                    model.safetensors.index.json + two shards (a weight_map), and a stray non-shard file name in
                              bad-index/ (the index names a path outside the directory, which must be refused)
  expected.json               the values every float-convertible tensor must give, as the Python decoders compute them
The file format: u64 little-endian header size N, N bytes of JSON {name: {dtype, shape, data_offsets: [begin, end]}}, then data.
"""
import json, os, struct, sys
import numpy as np


def e4m3(b):
    s, e, m = (b >> 7) & 1, (b >> 3) & 15, b & 7
    if e == 15 and m == 7:
        return float("nan")
    v = m / 8 * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
    return -v if s else v


def e5m2(b):
    s, e, m = (b >> 7) & 1, (b >> 2) & 31, b & 3
    if e == 31:
        v = float("inf") if m == 0 else float("nan")
    else:
        v = m / 4 * 2.0 ** -14 if e == 0 else (1 + m / 4) * 2.0 ** (e - 15)
    return -v if s else v


def write(path, tensors, metadata=None):
    """tensors: list of (name, dtype string, shape, raw bytes)."""
    header, off = {}, 0
    if metadata is not None:
        header["__metadata__"] = metadata
    for name, dt, shape, raw in tensors:
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)  # the reference writer pads the header with spaces to a multiple of 8
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for _, _, _, raw in tensors:
            f.write(raw)


def main():
    out = sys.argv[1]
    os.makedirs(os.path.join(out, "sharded"), exist_ok=True)
    f32 = np.array([[1.5, -2.25, 3.0], [0.1, 1e-3, -1e10]], dtype="<f4")
    f16 = np.array([0.5, -1.0, 0.099975586, 65504.0], dtype="<f2")
    bf16_src = np.array([[1.0, -2.5], [0.099609375, 3.0e38]], dtype="<f4")
    bf16 = (bf16_src.view("<u4") >> 16).astype("<u2")
    f64 = np.array([1.0 / 3.0, -2.0e300], dtype="<f8")
    i32 = np.array([1, -2, 3], dtype="<i4")
    codes4 = np.array([0x00, 0x01, 0x08, 0x38, 0x7E, 0xC4, 0x80, 0x78, 0x40, 0xB8, 0x06, 0x87, 0x30, 0x77, 0xFE, 0x10], dtype=np.uint8)
    codes5 = np.array([0x00, 0x01, 0x3C, 0x7B, 0x7C, 0xFC, 0x80, 0x04], dtype=np.uint8)
    scalar = np.array(0.5, dtype="<f4")
    empty = np.zeros((0, 4), dtype="<f4")
    tensors = [
        ("w_f32", "F32", f32.shape, f32.tobytes()),
        ("w_f16", "F16", f16.shape, f16.tobytes()),
        ("w_bf16", "BF16", bf16.shape, bf16.tobytes()),
        ("w_f64", "F64", f64.shape, f64.tobytes()),
        ("w_i32", "I32", i32.shape, i32.tobytes()),
        ("w_e4m3", "F8_E4M3", codes4.shape, codes4.tobytes()),
        ("w_e5m2", "F8_E5M2", codes5.shape, codes5.tobytes()),
        ("scalar", "F32", (), scalar.tobytes()),
        ("empty", "F32", empty.shape, b""),
    ]
    write(os.path.join(out, "tiny.safetensors"), tensors, {"format": "pt", "note": "tiny fixture"})
    bf16_vals = (bf16.astype("<u4") << 16).view("<f4")
    expected = {
        "w_f32": f32.flatten().tolist(),
        "w_f16": f16.astype("<f4").tolist(),
        "w_bf16": bf16_vals.flatten().tolist(),
        "w_f64": f64.astype("<f4").tolist(),
        "w_e4m3": [e4m3(int(b)) for b in codes4],
        "w_e5m2": [e5m2(int(b)) for b in codes5],
        "scalar": [0.5],
        "empty": [],
    }
    for k, v in expected.items():  # JSON has no inf / nan: mark them
        expected[k] = [("inf" if x == float("inf") else "-inf" if x == float("-inf") else "nan" if x != x else x) for x in v]
    expected["_shapes"] = {n: list(s) for n, _, s, _ in tensors}
    with open(os.path.join(out, "expected.json"), "w") as f:
        json.dump(expected, f, indent=1)
        f.write("\n")

    # a sharded checkpoint
    a = np.arange(6, dtype="<f4").reshape(2, 3)
    b = (np.arange(4, dtype="<f4") * 0.5 - 1).astype("<f2")
    c = np.array([7.0, 8.0], dtype="<f4")
    write(os.path.join(out, "sharded", "model-00001-of-00002.safetensors"),
          [("layers.0.a", "F32", a.shape, a.tobytes()), ("layers.0.b", "F16", b.shape, b.tobytes())])
    write(os.path.join(out, "sharded", "model-00002-of-00002.safetensors"), [("layers.1.c", "F32", c.shape, c.tobytes())])
    index = {"metadata": {"total_size": a.nbytes + b.nbytes + c.nbytes},
             "weight_map": {"layers.0.a": "model-00001-of-00002.safetensors", "layers.0.b": "model-00001-of-00002.safetensors",
                            "layers.1.c": "model-00002-of-00002.safetensors"}}
    with open(os.path.join(out, "sharded", "model.safetensors.index.json"), "w") as f:
        json.dump(index, f, indent=1)
        f.write("\n")
    os.makedirs(os.path.join(out, "bad-index"), exist_ok=True)
    with open(os.path.join(out, "bad-index", "model.safetensors.index.json"), "w") as f:
        json.dump({"weight_map": {"x": "../tiny.safetensors"}}, f)
        f.write("\n")


if __name__ == "__main__":
    main()
