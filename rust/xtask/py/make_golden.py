#!/usr/bin/env python3
"""Regenerates everything under rust/fixtures/golden/ (see that folder's README.md).

usage: make_golden.py [--models DIR] [--out DIR] [--only real|tiny|dequant]
The real-weights parts need the files of `cargo run -p xtask -- fetch-models`; they are skipped if absent.
"""
import argparse, json, os, subprocess, sys
import numpy as np
import gguf
from gguf import GGMLQuantizationType as Q
from gguf.quants import quantize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ref_qwen3 import Model          # noqa: E402
from vocab_lookup import vocab, ids  # noqa: E402

# Prompts as GPT-2 byte-level token strings ('Ġ' = leading space), looked up in the GGUF's own vocabulary.
PROMPTS = {
    "capital": ["The", "Ġcapital", "Ġof", "ĠFrance", "Ġis"],
    "hello": ["Hello", ",", "Ġworld"],
    "fox": ["The", "Ġquick", "Ġbrown", "Ġfox", "Ġjumps", "Ġover", "Ġthe", "Ġlazy"],
}
N_GEN = 16
TOP = 10


def golden_for(model, prompt_ids):
    model.reset()
    logits = model.forward(prompt_ids)
    first = logits.copy()
    top = np.argsort(-first, kind="stable")[:TOP]
    gen = []
    for _ in range(N_GEN):
        nxt = int(np.argmax(logits))
        gen.append(nxt)
        logits = model.forward([nxt])
    return {"prompt_ids": prompt_ids, "generated_ids": gen,
            "first_top": [{"id": int(i), "logit": float(first[i])} for i in top]}


def dump(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    assert os.path.getsize(path) < 1_000_000, path


def real(models, out):
    p = os.path.join(models, "Qwen3-0.6B-Q8_0.gguf")
    if not os.path.exists(p):
        print("skip real:", p, "missing"); return
    toks = vocab(p)
    m = Model(p)
    res = {"model": "Qwen3-0.6B-Q8_0.gguf", "reference": "ref_qwen3.py (numpy f32, gguf-dequantized weights)",
           "n_generated": N_GEN, "prompts": {}}
    for name, words in PROMPTS.items():
        pid = ids(toks, words)
        g = golden_for(m, pid)
        g["token_strings"] = words
        g["generated_strings"] = [toks[i] for i in g["generated_ids"]]
        for t in g["first_top"]:
            t["string"] = toks[t["id"]]
        res["prompts"][name] = g
        print(name, "->", "".join(g["generated_strings"]))
    dump(os.path.join(out, "qwen3-0.6b-q8_0-greedy.json"), res)


def dequant(models, out):
    for q in ["Q8_0", "Q4_0", "Q4_K_M", "Q6_K"]:
        p = os.path.join(models, f"Qwen3-0.6B-{q}.gguf")
        if not os.path.exists(p):
            print("skip dequant:", p, "missing"); continue
        subprocess.check_call([sys.executable, "-I", os.path.join(HERE, "dequant.py"), p,
                               os.path.join(out, "dequant", f"Qwen3-0.6B-{q}"), "--per-type", "3", "--rows", "4"])


# ---- tiny synthetic Qwen3 ----
TINY = dict(n_layer=2, n_embd=64, n_head=4, n_kv=2, hd=32, n_ff=128, vocab=256, theta=10000.0, eps=1e-6)
TINY_TYPES = {"f32": None, "f16": Q.F16, "bf16": Q.BF16, "q8_0": Q.Q8_0, "q4_0": Q.Q4_0, "q4_1": Q.Q4_1,
              "q5_0": Q.Q5_0, "q5_1": Q.Q5_1}
# gguf.quants can also quantize TQ1_0, TQ2_0 and MXFP4; they need ne0 % 256 == 0 (TQ) or are not used by the
# Java engine, so no tiny fixture is made for them.


def write_tiny(path, qt, untied, seed=1234):
    c = TINY
    rng = np.random.default_rng(seed)
    w = gguf.GGUFWriter(path, "qwen3")
    w.add_name("tiny-qwen3")
    w.add_block_count(c["n_layer"]); w.add_context_length(256)
    w.add_embedding_length(c["n_embd"]); w.add_feed_forward_length(c["n_ff"])
    w.add_head_count(c["n_head"]); w.add_head_count_kv(c["n_kv"])
    w.add_key_length(c["hd"]); w.add_value_length(c["hd"])
    w.add_layer_norm_rms_eps(c["eps"]); w.add_rope_freq_base(c["theta"])
    w.add_file_type(0 if qt is None else int(qt))
    # a vocabulary of single "<xNN>" tokens: enough for loaders that insist on tokenizer metadata
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("qwen2")
    w.add_token_list([f"<x{i:02x}>" for i in range(c["vocab"])])
    w.add_token_types([1] * c["vocab"]); w.add_token_merges([])
    w.add_bos_token_id(0); w.add_eos_token_id(1)

    def mat(name, rows, cols, scale=0.08):
        a = (rng.standard_normal((rows, cols)) * scale).astype(np.float32)
        if qt is None:
            w.add_tensor(name, a)
        elif qt == Q.F16:
            w.add_tensor(name, a.astype(np.float16))
        else:
            w.add_tensor(name, quantize(a, qt), raw_dtype=qt)

    def norm(name, n):
        w.add_tensor(name, (1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32))

    d, h, kv, hd, ff = c["n_embd"], c["n_head"], c["n_kv"], c["hd"], c["n_ff"]
    mat("token_embd.weight", c["vocab"], d, 0.15 if not untied else 0.5)
    norm("output_norm.weight", d)
    if untied:
        mat("output.weight", c["vocab"], d, 0.5)
    for i in range(c["n_layer"]):
        b = f"blk.{i}."
        norm(b + "attn_norm.weight", d)
        mat(b + "attn_q.weight", h * hd, d); mat(b + "attn_k.weight", kv * hd, d); mat(b + "attn_v.weight", kv * hd, d)
        norm(b + "attn_q_norm.weight", hd); norm(b + "attn_k_norm.weight", hd)
        mat(b + "attn_output.weight", d, h * hd)
        norm(b + "ffn_norm.weight", d)
        mat(b + "ffn_gate.weight", ff, d); mat(b + "ffn_up.weight", ff, d); mat(b + "ffn_down.weight", d, ff)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    assert os.path.getsize(path) < 1_000_000, (path, os.path.getsize(path))


def tiny(out):
    d = os.path.join(out, "tiny")
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(99)
    prompts = {"p1": [int(x) for x in rng.integers(2, 256, 5)],
               "p2": [int(x) for x in rng.integers(2, 256, 9)],
               "p3": [int(x) for x in rng.integers(2, 256, 1)]}
    # every type has a separate output.weight (tied outputs often just repeat one token with random weights);
    # "f32-tied" has none and exercises the token_embd fallback, as the real Qwen3-0.6B does
    variants = [(n, q, True) for n, q in TINY_TYPES.items()] + [("f32-tied", None, False)]
    for name, qt, untied in variants:
        path = os.path.join(d, f"tiny-qwen3-{name}.gguf")
        write_tiny(path, qt, untied)
        m = Model(path)
        res = {"model": os.path.basename(path), "config": TINY, "tied_output": not untied, "n_generated": N_GEN,
               "prompts": {k: golden_for(m, v) for k, v in prompts.items()}}
        dump(os.path.join(d, f"tiny-qwen3-{name}.golden.json"), res)
        print("tiny", name, os.path.getsize(path), res["prompts"]["p1"]["generated_ids"][:6])


def main():
    ap = argparse.ArgumentParser()
    root = os.path.abspath(os.path.join(HERE, "..", "..", "fixtures"))
    ap.add_argument("--models", default=os.path.join(root, "cache", "models"))
    ap.add_argument("--out", default=os.path.join(root, "golden"))
    ap.add_argument("--only", choices=["real", "tiny", "dequant"])
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.only in (None, "dequant"): dequant(a.models, a.out)
    if a.only in (None, "real"): real(a.models, a.out)
    if a.only in (None, "tiny"): tiny(a.out)


if __name__ == "__main__":
    main()
