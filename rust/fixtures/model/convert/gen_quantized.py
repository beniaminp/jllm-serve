#!/usr/bin/env python3
"""Writes synthetic quantized and low-precision checkpoints for the converter tests (docs/13-converter.md §13.8):

  bf16-llama, f16-qwen3moe    a make-tiny-model.py checkpoint re-written with its float tensors as BF16 / F16
  fp8-llama                   FP8 E4M3 weights + weight_scale_inv (default 128x128 blocks, one per-tensor scale), the
                              scales in a second shard of a sharded checkpoint
  fp8-qwen3moe                per-expert FP8 weights with 64x64 blocks (quantization_config.weight_block_size)
  mlx4-llama                  MLX affine 4-bit, groups of 64, f16 scales / biases, embedding and head quantized too,
                              layer 1's v_proj 8-bit (the bit width follows from the shapes)
  mlx8-qwen3moe               MLX affine 8-bit, groups of 32, bf16 scales / biases, per-expert tensors
  mlxfp4-llama, mlxfp8-llama  MLX microscaling (E8M0 scale per 32, no biases)

usage: gen_quantized.py <out-dir>   (needs numpy and a generated llama / qwen3moe in <out-dir>)
"""
import json
import os
import shutil
import struct
import subprocess
import sys

import numpy as np

out = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
mk = os.path.join(here, "..", "..", "..", "..", "scripts", "make-tiny-model.py")


def read_st(path):
    raw = open(path, "rb").read()
    (n,) = struct.unpack("<Q", raw[:8])
    hdr = json.loads(raw[8:8 + n])
    base = 8 + n
    t = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        t[k] = (v["dtype"], v["shape"], raw[base + a:base + b])
    return t


def write_st(path, tensors):
    hdr, blobs, off = {}, [], 0
    for k, (dt, shape, raw) in tensors.items():
        hdr[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hj = json.dumps(hdr, separators=(",", ":")).encode()
    hj += b" " * (-len(hj) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)


def to_bf16(a):
    u = np.asarray(a, dtype=np.float32).view(np.uint32)
    r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16  # round to nearest even
    return r.astype(np.uint16).tobytes()


def f32(raw):
    return np.frombuffer(raw, dtype="<f4")


def base(name, fam):
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    src = os.path.join(out, fam)
    cfg = json.load(open(os.path.join(src, "config.json")))
    return d, cfg, read_st(os.path.join(src, "model.safetensors"))


def save(d, cfg, tensors, shards=None):
    if shards is None:
        write_st(os.path.join(d, "model.safetensors"), tensors)
    else:
        wm = {}
        for fn, names in shards.items():
            write_st(os.path.join(d, fn), {k: tensors[k] for k in names})
            for k in names:
                wm[k] = fn
        json.dump({"metadata": {}, "weight_map": wm}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=2)


def is_linear(k, shape):
    # 2-D weights of linear layers (not norms, not the embedding): the ones the converter quantizes
    return k.endswith(".weight") and len(shape) == 2 and "embed" not in k and "mlp.gate.weight" not in k


# --- bf16 / f16 -------------------------------------------------------------------------------------------------
for name, fam, dt in (("bf16-llama", "llama", "BF16"), ("f16-qwen3moe", "qwen3moe", "F16")):
    d, cfg, t = base(name, fam)
    new = {}
    for k, (_, shape, raw) in t.items():
        a = f32(raw)
        new[k] = (dt, shape, to_bf16(a) if dt == "BF16" else a.astype("<f2").tobytes())
    cfg["torch_dtype"] = "bfloat16" if dt == "BF16" else "float16"
    save(d, cfg, new)

# --- FP8 --------------------------------------------------------------------------------------------------------
rng = np.random.default_rng(42)


def fp8_codes(shape):
    c = rng.integers(0, 256, size=shape, dtype=np.uint8)
    c[(c & 0x7F) == 0x7F] = 0x38  # no NaN
    return c


def fp8_checkpoint(name, fam, block, shard):
    d, cfg, t = base(name, fam)
    new = {}
    scale_names = []
    for k, (dt, shape, raw) in t.items():
        if is_linear(k, shape):
            new[k] = ("F8_E4M3", shape, fp8_codes(shape).tobytes())
            if block:
                bh, bw = block
            else:
                bh = bw = 128
            if name == "fp8-llama" and k == "model.layers.1.mlp.down_proj.weight":
                gs = [1]  # a per-tensor scale
            else:
                gs = [-(-shape[0] // bh), -(-shape[1] // bw)]
            n = int(np.prod(gs))
            sc = (0.01 + 0.05 * rng.random(n)).astype("<f4")
            new[k + "_scale_inv"] = ("F32", gs, sc.tobytes())
            scale_names.append(k + "_scale_inv")
        else:
            new[k] = (dt, shape, raw)
    cfg["quantization_config"] = {"quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic"}
    if block:
        cfg["quantization_config"]["weight_block_size"] = list(block)
    shards = None
    if shard:
        shards = {"model-00001-of-00002.safetensors": [k for k in new if k not in scale_names],
                  "model-00002-of-00002.safetensors": scale_names}
    save(d, cfg, new, shards)


fp8_checkpoint("fp8-llama", "llama", None, True)
fp8_checkpoint("fp8-qwen3moe", "qwen3moe", (64, 64), False)

# --- MLX --------------------------------------------------------------------------------------------------------


def pack(codes, bits):
    per = 32 // bits
    rows, cols = codes.shape
    c = codes.astype(np.uint64).reshape(rows, cols // per, per)
    w = np.zeros((rows, cols // per), dtype=np.uint64)
    for i in range(per):
        w |= c[:, :, i] << np.uint64(i * bits)
    return w.astype("<u4")


def half(a, dt):
    return to_bf16(a) if dt == "BF16" else np.asarray(a, dtype="<f2").tobytes()


def mlx_checkpoint(name, fam, bits, group, sdt, mode="affine", quant_embed=True, special=None):
    d, cfg, t = base(name, fam)
    new = {}
    for k, (dt, shape, raw) in t.items():
        quant = is_linear(k, shape) or (quant_embed and ("embed_tokens" in k or k == "lm_head.weight"))
        if quant and shape[1] % group == 0 and not k.endswith("mlp.gate.weight"):
            b = bits
            g = group
            if special and k in special:
                b, g = special[k]
            rows, cols = shape
            codes = rng.integers(0, 1 << b, size=(rows, cols), dtype=np.uint64)
            if mode == "mxfp8":
                codes[(codes & 0x7F) == 0x7F] = 0x38  # no NaN
            base_k = k[:-len(".weight")]
            new[k] = ("U32", [rows, cols * b // 32], pack(codes, b).tobytes())
            if mode == "affine":
                sc = 0.02 + 0.03 * rng.random((rows, cols // g))
                bi = -0.2 + 0.1 * rng.random((rows, cols // g))
                new[base_k + ".scales"] = (sdt, [rows, cols // g], half(sc, sdt))
                new[base_k + ".biases"] = (sdt, [rows, cols // g], half(bi, sdt))
            else:
                ex = rng.integers(118, 126, size=(rows, cols // 32), dtype=np.uint8)
                new[base_k + ".scales"] = ("U8", [rows, cols // 32], ex.tobytes())
        else:
            new[k] = (dt, shape, raw)
    q = {"group_size": group, "bits": bits}
    if mode != "affine":
        q["mode"] = mode
    cfg["quantization"] = q
    save(d, cfg, new)


mlx_checkpoint("mlx4-llama", "llama", 4, 64, "F16", special={"model.layers.1.self_attn.v_proj.weight": (8, 64)})
mlx_checkpoint("mlx8-qwen3moe", "qwen3moe", 8, 32, "BF16", quant_embed=False)
mlx_checkpoint("mlxfp4-llama", "llama", 4, 32, None, mode="mxfp4")
mlx_checkpoint("mlxfp8-llama", "llama", 8, 32, None, mode="mxfp8")
print("wrote quantized checkpoints into", out)
