#!/usr/bin/env python3
"""A tiny random Whisper checkpoint and its numpy reference (docs/15-whisper.md, work package A2).

usage: make_tiny_whisper.py OUTDIR

Writes into OUTDIR (default fixtures/media/whisper-tiny):
  config.json            a Hugging Face Whisper config: d_model 64, 2 encoder and 2 decoder layers, 4 heads,
                         FFN 128, 80 mel bins, vocabulary 100, 50 encoder positions (100 mel frames), 32 decoder positions
  model.safetensors      every tensor float32, with the "model." prefix of the released checkpoints; the
                         encoder positions are the sinusoids of the paper, stored (as the released checkpoints do)
  mel.f32                the input: 80 x 100 little-endian float32, row-major [mel bin][frame]
  tokens.json            the decoder prefix (token ids)
  numpy-encoder.f32      golden: the encoder output [50][64] of the numpy reference (float64 arithmetic)
  numpy-logits.f32       golden: the logits [len(tokens)][100] after every prefix token (no KV cache: full causal pass)
  manifest.json          shapes, seed and what each file is

The reference follows the Hugging Face WhisperModel line by line: conv1 (kernel 3, pad 1) then GELU, conv2 (kernel 3,
stride 2, pad 1) then GELU, + positions, pre-norm blocks with k_proj without bias, exact GELU, final LN; the decoder adds
token and position embeddings, causal self-attention, cross-attention over the encoder output, and the logits are the
final LN times the (tied) token embedding. Java and Rust keep float32 and a KV cache, so they agree with this to ~1e-6.

The Java side (fixtures java-encoder.f32, java-logits.f32) is not made by this script: it is produced by a harness that
compiles copies of WhisperCpu and friends with Java 21 (docs/15-whisper.md §15.8).
"""
import json
import math
import os
import struct
import sys

import numpy as np

CONFIG = {
    "architectures": ["WhisperForConditionalGeneration"],
    "d_model": 64,
    "encoder_layers": 2,
    "decoder_layers": 2,
    "encoder_attention_heads": 4,
    "decoder_attention_heads": 4,
    "encoder_ffn_dim": 128,
    "decoder_ffn_dim": 128,
    "num_mel_bins": 80,
    "vocab_size": 100,
    "max_source_positions": 50,
    "max_target_positions": 32,
    "scale_embedding": False,
    "model_type": "whisper",
    "tie_word_embeddings": True,
    "activation_function": "gelu",
}
SEED = 20260613
TOKENS = [50, 12, 7, 33, 88, 4]
EPS = 1e-5


def sinusoids(length, channels):
    """Whisper's positions: sin then cos of pos * exp(-ln(10000) i / (channels/2 - 1)), as Java's WhisperWeights."""
    half = channels // 2
    inc = math.log(10000) / (half - 1)
    pos = np.arange(length, dtype=np.float64)[:, None]
    ang = pos * np.exp(-inc * np.arange(half, dtype=np.float64))[None, :]
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=1).astype(np.float32)


def build_weights(rng):
    d, ffn, vocab = CONFIG["d_model"], CONFIG["encoder_ffn_dim"], CONFIG["vocab_size"]
    nm, src, tgt = CONFIG["num_mel_bins"], CONFIG["max_source_positions"], CONFIG["max_target_positions"]

    def w(*shape, scale=0.08):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def gamma():
        return (1.0 + 0.1 * rng.standard_normal(d)).astype(np.float32)

    def beta():
        return (0.05 * rng.standard_normal(d)).astype(np.float32)

    t = {}
    t["encoder.conv1.weight"] = w(d, nm, 3)
    t["encoder.conv1.bias"] = w(d, scale=0.02)
    t["encoder.conv2.weight"] = w(d, d, 3)
    t["encoder.conv2.bias"] = w(d, scale=0.02)
    t["encoder.embed_positions.weight"] = sinusoids(src, d)

    def block(prefix, cross):
        def attn(base, k_bias):
            t[base + ".q_proj.weight"] = w(d, d)
            t[base + ".q_proj.bias"] = w(d, scale=0.02)
            t[base + ".k_proj.weight"] = w(d, d)
            if k_bias:
                t[base + ".k_proj.bias"] = w(d, scale=0.02)
            t[base + ".v_proj.weight"] = w(d, d)
            t[base + ".v_proj.bias"] = w(d, scale=0.02)
            t[base + ".out_proj.weight"] = w(d, d)
            t[base + ".out_proj.bias"] = w(d, scale=0.02)

        attn(prefix + ".self_attn", False)
        t[prefix + ".self_attn_layer_norm.weight"] = gamma()
        t[prefix + ".self_attn_layer_norm.bias"] = beta()
        if cross:
            attn(prefix + ".encoder_attn", False)
            t[prefix + ".encoder_attn_layer_norm.weight"] = gamma()
            t[prefix + ".encoder_attn_layer_norm.bias"] = beta()
        t[prefix + ".fc1.weight"] = w(ffn, d)
        t[prefix + ".fc1.bias"] = w(ffn, scale=0.02)
        t[prefix + ".fc2.weight"] = w(d, ffn)
        t[prefix + ".fc2.bias"] = w(d, scale=0.02)
        t[prefix + ".final_layer_norm.weight"] = gamma()
        t[prefix + ".final_layer_norm.bias"] = beta()

    for i in range(CONFIG["encoder_layers"]):
        block(f"encoder.layers.{i}", cross=False)
    t["encoder.layer_norm.weight"] = gamma()
    t["encoder.layer_norm.bias"] = beta()
    t["decoder.embed_tokens.weight"] = w(vocab, d, scale=0.3)
    t["decoder.embed_positions.weight"] = w(tgt, d, scale=0.1)
    for i in range(CONFIG["decoder_layers"]):
        block(f"decoder.layers.{i}", cross=True)
    t["decoder.layer_norm.weight"] = gamma()
    t["decoder.layer_norm.bias"] = beta()
    return {"model." + k: v for k, v in sorted(t.items())}


def write_safetensors(path, tensors):
    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for raw in blobs:
            f.write(raw)


# ---------------------------------------------------------------- numpy reference (float64)

def layer_norm(x, g, b):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + EPS) * g + b


_erf = np.vectorize(math.erf, otypes=[np.float64])


def gelu(x):
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def attention(q, k, v, heads, causal):
    n, d = q.shape
    m = k.shape[0]
    hd = d // heads
    qh = q.reshape(n, heads, hd).transpose(1, 0, 2)
    kh = k.reshape(m, heads, hd).transpose(1, 0, 2)
    vh = v.reshape(m, heads, hd).transpose(1, 0, 2)
    s = qh @ kh.transpose(0, 2, 1) / math.sqrt(hd)
    if causal:
        mask = np.arange(m)[None, :] > np.arange(n)[:, None]
        s = np.where(mask[None], -np.inf, s)
    s = s - s.max(axis=-1, keepdims=True)
    p = np.exp(s)
    p = p / p.sum(axis=-1, keepdims=True)
    return (p @ vh).transpose(1, 0, 2).reshape(n, d)


def linear(x, t, name, bias=True):
    """x @ W^T (+ b) for the tensors `name.weight` / `name.bias` (names carry the "model." prefix)."""
    y = x @ t[name + ".weight"].astype(np.float64).T
    if bias:
        y = y + t[name + ".bias"].astype(np.float64)
    return y


def encoder_forward(t, mel):
    d = CONFIG["d_model"]
    heads = CONFIG["encoder_attention_heads"]
    frames = mel.shape[1]
    # conv1: window t, taps k read mel[:, t + k - 1]; the patch vector is ordered (channel, tap) like the weight.
    mp = np.pad(mel, ((0, 0), (1, 1)))
    x1 = np.stack([mp[:, i:i + 3].reshape(-1) for i in range(frames)])
    w1 = t["model.encoder.conv1.weight"].astype(np.float64).reshape(d, -1)
    h1 = gelu(x1 @ w1.T + t["model.encoder.conv1.bias"].astype(np.float64))
    # conv2: stride 2, output t reads h1[2t + k - 1]
    hp = np.pad(h1, ((1, 1), (0, 0)))
    t2 = frames // 2
    x2 = np.stack([hp[2 * i:2 * i + 3].T.reshape(-1) for i in range(t2)])
    w2 = t["model.encoder.conv2.weight"].astype(np.float64).reshape(d, -1)
    x = gelu(x2 @ w2.T + t["model.encoder.conv2.bias"].astype(np.float64))
    x = x + t["model.encoder.embed_positions.weight"][:t2].astype(np.float64)
    for i in range(CONFIG["encoder_layers"]):
        p = f"model.encoder.layers.{i}"
        n1 = layer_norm(x, t[p + ".self_attn_layer_norm.weight"], t[p + ".self_attn_layer_norm.bias"])
        q = linear(n1, t, p + ".self_attn.q_proj")
        k = linear(n1, t, p + ".self_attn.k_proj", bias=False)
        v = linear(n1, t, p + ".self_attn.v_proj")
        x = x + linear(attention(q, k, v, heads, causal=False), t, p + ".self_attn.out_proj")
        n2 = layer_norm(x, t[p + ".final_layer_norm.weight"], t[p + ".final_layer_norm.bias"])
        x = x + linear(gelu(linear(n2, t, p + ".fc1")), t, p + ".fc2")
    return layer_norm(x, t["model.encoder.layer_norm.weight"], t["model.encoder.layer_norm.bias"])


def decoder_logits(t, enc, tokens):
    heads = CONFIG["decoder_attention_heads"]
    emb = t["model.decoder.embed_tokens.weight"].astype(np.float64)
    x = emb[tokens] + t["model.decoder.embed_positions.weight"][:len(tokens)].astype(np.float64)
    for i in range(CONFIG["decoder_layers"]):
        p = f"model.decoder.layers.{i}"
        n1 = layer_norm(x, t[p + ".self_attn_layer_norm.weight"], t[p + ".self_attn_layer_norm.bias"])
        q = linear(n1, t, p + ".self_attn.q_proj")
        k = linear(n1, t, p + ".self_attn.k_proj", bias=False)
        v = linear(n1, t, p + ".self_attn.v_proj")
        x = x + linear(attention(q, k, v, heads, causal=True), t, p + ".self_attn.out_proj")
        n2 = layer_norm(x, t[p + ".encoder_attn_layer_norm.weight"], t[p + ".encoder_attn_layer_norm.bias"])
        q = linear(n2, t, p + ".encoder_attn.q_proj")
        k = linear(enc, t, p + ".encoder_attn.k_proj", bias=False)
        v = linear(enc, t, p + ".encoder_attn.v_proj")
        x = x + linear(attention(q, k, v, heads, causal=False), t, p + ".encoder_attn.out_proj")
        n3 = layer_norm(x, t[p + ".final_layer_norm.weight"], t[p + ".final_layer_norm.bias"])
        x = x + linear(gelu(linear(n3, t, p + ".fc1")), t, p + ".fc2")
    x = layer_norm(x, t["model.decoder.layer_norm.weight"], t["model.decoder.layer_norm.bias"])
    return x @ emb.T


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(__file__), "..", "..", "fixtures", "media", "whisper-tiny")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(SEED)
    tensors = build_weights(rng)
    mel = (rng.uniform(-1.0, 1.0, size=(CONFIG["num_mel_bins"], 2 * CONFIG["max_source_positions"]))).astype(np.float32)

    write_safetensors(os.path.join(out, "model.safetensors"), tensors)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(CONFIG, f, indent=2)
        f.write("\n")
    mel.astype("<f4").tofile(os.path.join(out, "mel.f32"))
    with open(os.path.join(out, "tokens.json"), "w") as f:
        json.dump({"tokens": TOKENS}, f)

    # the reference reads the same float32 values the Rust and Java code read back from the files
    t64 = {k: v for k, v in tensors.items()}
    mel_in = np.fromfile(os.path.join(out, "mel.f32"), dtype="<f4").reshape(mel.shape).astype(np.float64)
    enc = encoder_forward(t64, mel_in)
    logits = decoder_logits(t64, enc, TOKENS)
    enc.astype("<f4").tofile(os.path.join(out, "numpy-encoder.f32"))
    logits.astype("<f4").tofile(os.path.join(out, "numpy-logits.f32"))
    manifest = {
        "seed": SEED,
        "generator": "rust/xtask/py/make_tiny_whisper.py",
        "mel": {"file": "mel.f32", "shape": [CONFIG["num_mel_bins"], mel.shape[1]], "dtype": "float32 little-endian"},
        "tokens": TOKENS,
        "numpy_encoder": {"file": "numpy-encoder.f32", "shape": list(enc.shape), "dtype": "float32 little-endian"},
        "numpy_logits": {"file": "numpy-logits.f32", "shape": list(logits.shape), "dtype": "float32 little-endian",
                         "rows": "logits after prefix token i, full causal pass"},
        "java_encoder": {"file": "java-encoder.f32", "note": "written by the Java 21 harness of docs/15-whisper.md §15.8"},
        "java_logits": {"file": "java-logits.f32", "note": "one row per prefix token, decoded token by token with the KV cache"},
    }
    with open(os.path.join(out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"wrote {out}: encoder {enc.shape}, logits {logits.shape}, "
          f"model.safetensors {os.path.getsize(os.path.join(out, 'model.safetensors'))} bytes")


if __name__ == "__main__":
    main()
