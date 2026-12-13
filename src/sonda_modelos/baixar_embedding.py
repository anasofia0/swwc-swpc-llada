"""Baixa do Hugging Face só o tokenizador e a matriz de embedding de entrada de um modelo, com requisições HTTP Range
(sem baixar o shard inteiro), e grava uma pasta que a sonda do monitor lê: tokenizer.json + model.safetensors com um
único tensor. Para tokenizadores sem tokenizer.json (Qwen2/Dream), monta um a partir de vocab.json.

Uso: python baixar_embedding.py REPO PASTA_SAIDA
"""
import json
import struct
import sys
import urllib.request
from pathlib import Path

SUFFIXES = ("wte.weight", "embed_tokens.weight", "word_embeddings.weight", "tok_embeddings.weight")


def url(repo, f):
    return f"https://huggingface.co/{repo}/resolve/main/{f}"


def get(u, rng=None):
    req = urllib.request.Request(u, headers={"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {})
    with urllib.request.urlopen(req) as r:
        return r.read()


def main(repo, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        (out / "tokenizer.json").write_bytes(get(url(repo, "tokenizer.json")))
    except urllib.error.HTTPError:
        vocab = json.loads(get(url(repo, "vocab.json")))
        (out / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE", "vocab": vocab}}, ensure_ascii=False))
    wm = json.loads(get(url(repo, "model.safetensors.index.json")))["weight_map"]
    key = next(k for k in wm if k.endswith(SUFFIXES))
    shard = url(repo, wm[key])
    hlen = struct.unpack("<Q", get(shard, (0, 7)))[0]
    meta = json.loads(get(shard, (8, 8 + hlen - 1)))[key]
    a, b = meta["data_offsets"]
    print(repo, key, meta["dtype"], meta["shape"], f"{(b - a) / 2**30:.2f} GiB", flush=True)
    tgt = out / "model.safetensors"
    hdr = json.dumps({key: {"dtype": meta["dtype"], "shape": meta["shape"], "data_offsets": [0, b - a]}}).encode()
    hdr += b" " * (-len(hdr) % 8)
    with open(tgt, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)) + hdr)
        step = 256 * 2**20
        for s in range(8 + hlen + a, 8 + hlen + b, step):
            f.write(get(shard, (s, min(s + step, 8 + hlen + b) - 1)))
    assert tgt.stat().st_size == 8 + len(hdr) + (b - a)
    print("ok", tgt)


if __name__ == "__main__":
    main(*sys.argv[1:3])
