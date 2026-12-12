#!/usr/bin/env python3
"""Plain numpy reference forward pass for a dense Qwen3 GGUF (the numeric oracle for the Rust port).

Everything is float32. Weights are dequantized with the `gguf` package when loaded (so the quantized
kernels of the Rust port are NOT compared bit for bit by this script; the dequantization goldens do that).

Per layer: x += Wo . attn(RoPE(QKnorm(Wq . rms(x))), RoPE(QKnorm(Wk . rms(x))), Wv . rms(x));
           x += Wd . (silu(Wg . rms(x)) * (Wu . rms(x)));   then final rms, logits = x . W_out^T
(QK-norm is an RMSNorm over each head's head_dim, before RoPE; RoPE is NeoX style: element i pairs
with element i + head_dim/2, frequency theta^(-2i/head_dim); GQA: query head h uses kv head h // (n_head/n_kv);
output weight is tied to token_embd when the file has no output.weight.)

usage: ref_qwen3.py FILE --prompt 1,2,3 [--prompt ...] [--n 16] [--top 10] [--json OUT]
Prints JSON {model, prompts:[{prompt_ids, generated_ids, first_logits_top, ...}], seconds_per_token}.
"""
import argparse, json, sys, time
import numpy as np
from gguf import GGUFReader, GGMLQuantizationType as Q
from gguf.quants import dequantize


def load_matrix(t):
    ne0 = int(t.shape[0])
    rows = int(t.n_elements) // ne0
    d = np.asarray(t.data)
    if t.tensor_type == Q.F32:
        return d.reshape(rows, ne0).astype(np.float32)
    if t.tensor_type == Q.F16:
        return d.reshape(rows, ne0).astype(np.float32)
    if t.tensor_type == Q.BF16:
        u = np.ascontiguousarray(d).reshape(rows, -1).view(np.uint16)  # raw bf16 bits, whatever dtype the reader gave
        return (u.astype(np.uint32) << 16).view(np.float32).reshape(rows, ne0)
    return dequantize(d.reshape(rows, -1), t.tensor_type).astype(np.float32).reshape(rows, ne0)


class Model:
    def __init__(self, path):
        r = GGUFReader(path, "r")
        f = r.fields

        def meta(k):
            fl = f[k]
            v = fl.parts[fl.data[0]]
            return bytes(v).decode() if fl.types[0].name == "STRING" else v[0].item()

        arch = meta("general.architecture")
        assert arch == "qwen3", f"only dense qwen3 is supported, got {arch}"
        self.n_layer = meta("qwen3.block_count")
        self.n_embd = meta("qwen3.embedding_length")
        self.n_head = meta("qwen3.attention.head_count")
        self.n_kv = meta("qwen3.attention.head_count_kv")
        self.hd = meta("qwen3.attention.key_length") if "qwen3.attention.key_length" in f else self.n_embd // self.n_head
        self.theta = float(meta("qwen3.rope.freq_base"))
        self.eps = float(meta("qwen3.attention.layer_norm_rms_epsilon"))
        tens = {t.name: t for t in r.tensors}
        self.embd = load_matrix(tens["token_embd.weight"])  # [vocab, n_embd]
        self.out = load_matrix(tens["output.weight"]) if "output.weight" in tens else self.embd
        self.out_norm = load_matrix(tens["output_norm.weight"])[0]
        self.layers = []
        for i in range(self.n_layer):
            g = lambda n: load_matrix(tens[f"blk.{i}.{n}.weight"])
            self.layers.append({
                "attn_norm": g("attn_norm")[0], "q": g("attn_q"), "k": g("attn_k"), "v": g("attn_v"),
                "q_norm": g("attn_q_norm")[0], "k_norm": g("attn_k_norm")[0], "o": g("attn_output"),
                "ffn_norm": g("ffn_norm")[0], "gate": g("ffn_gate"), "up": g("ffn_up"), "down": g("ffn_down"),
            })
        half = self.hd // 2
        self.inv_freq = (self.theta ** (-2.0 * np.arange(half, dtype=np.float64) / self.hd)).astype(np.float64)
        self.reset()

    def reset(self):
        self.kc = [np.zeros((0, self.n_kv, self.hd), np.float32) for _ in range(self.n_layer)]
        self.vc = [np.zeros((0, self.n_kv, self.hd), np.float32) for _ in range(self.n_layer)]
        self.pos = 0

    def rms(self, x, w):
        ms = np.mean(x.astype(np.float32) ** 2, axis=-1, keepdims=True)
        return x / np.sqrt(ms + self.eps) * w

    def rope(self, x, pos):  # x [T, heads, hd], NeoX
        ang = pos[:, None].astype(np.float64) * self.inv_freq[None, :]
        c = np.cos(ang).astype(np.float32)[:, None, :]
        s = np.sin(ang).astype(np.float32)[:, None, :]
        h = self.hd // 2
        a, b = x[..., :h], x[..., h:]
        return np.concatenate([a * c - b * s, a * s + b * c], axis=-1)

    def forward(self, ids):
        """Feed new token ids (appending to the KV cache); returns logits [vocab] of the last one."""
        T = len(ids)
        pos = np.arange(self.pos, self.pos + T)
        x = self.embd[np.asarray(ids)].copy()
        grp = self.n_head // self.n_kv
        scale = np.float32(1.0 / np.sqrt(self.hd))
        for i, L in enumerate(self.layers):
            h = self.rms(x, L["attn_norm"])
            q = (h @ L["q"].T).reshape(T, self.n_head, self.hd)
            k = (h @ L["k"].T).reshape(T, self.n_kv, self.hd)
            v = (h @ L["v"].T).reshape(T, self.n_kv, self.hd)
            q = self.rope(self.rms(q, L["q_norm"]), pos)
            k = self.rope(self.rms(k, L["k_norm"]), pos)
            self.kc[i] = np.concatenate([self.kc[i], k]); self.vc[i] = np.concatenate([self.vc[i], v])
            K, V = self.kc[i], self.vc[i]  # [S, n_kv, hd]
            S = K.shape[0]
            Kh = np.repeat(K, grp, axis=1); Vh = np.repeat(V, grp, axis=1)  # [S, n_head, hd]
            sc = np.einsum("thd,shd->hts", q, Kh) * scale
            mask = np.arange(S)[None, :] > pos[:, None]  # [T, S] future positions
            sc = np.where(mask[None], -np.inf, sc)
            sc = sc - sc.max(-1, keepdims=True)
            p = np.exp(sc); p /= p.sum(-1, keepdims=True)
            att = np.einsum("hts,shd->thd", p.astype(np.float32), Vh).reshape(T, self.n_head * self.hd)
            x = x + att @ L["o"].T
            h = self.rms(x, L["ffn_norm"])
            g = h @ L["gate"].T
            with np.errstate(over="ignore"):  # exp(-g) = inf for very negative g gives silu = -0, as wanted
                g = g / (1.0 + np.exp(-g))  # silu
            x = x + (g * (h @ L["up"].T)) @ L["down"].T
        self.pos += T
        xl = self.rms(x[-1:], self.out_norm)
        return (xl @ self.out.T)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--prompt", action="append", required=True, help="comma separated token ids")
    ap.add_argument("--n", type=int, default=16, help="tokens to generate greedily")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--json", help="write result here instead of stdout")
    a = ap.parse_args()
    t0 = time.time()
    m = Model(a.file)
    load_s = time.time() - t0
    res = {"model": a.file.split("/")[-1], "load_seconds": round(load_s, 2), "prompts": []}
    dec_t = dec_n = 0
    for p in a.prompt:
        ids = [int(s) for s in p.split(",")]
        m.reset()
        t = time.time()
        logits = m.forward(ids)
        pre_s = time.time() - t
        top = np.argsort(-logits, kind="stable")[: a.top]
        entry = {"prompt_ids": ids, "prefill_seconds": round(pre_s, 3),
                 "first_top": [{"id": int(i), "logit": float(logits[i])} for i in top]}
        gen = []
        for _ in range(a.n):
            nxt = int(np.argmax(logits))
            gen.append(nxt)
            t = time.time()
            logits = m.forward([nxt])
            dec_t += time.time() - t; dec_n += 1
        entry["generated_ids"] = gen
        res["prompts"].append(entry)
    res["decode_seconds_per_token"] = round(dec_t / max(dec_n, 1), 4)
    out = json.dumps(res, indent=1)
    if a.json:
        open(a.json, "w").write(out + "\n")
    else:
        print(out)


if __name__ == "__main__":
    main()
