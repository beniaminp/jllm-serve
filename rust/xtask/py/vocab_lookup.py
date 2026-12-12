"""Helper: map byte-level-BPE token strings (GPT-2 style: 'Ġ' = leading space) to ids by plain vocab lookup."""
from gguf import GGUFReader


def vocab(path):
    r = GGUFReader(path, "r")
    f = r.fields["tokenizer.ggml.tokens"]
    return [bytes(f.parts[i]).decode("utf-8") for i in f.data]


def ids(toks, words):
    index = {t: i for i, t in enumerate(toks)}
    return [index[w] for w in words]
