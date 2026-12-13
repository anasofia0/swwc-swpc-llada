"""Baixa do Hugging Face só o que a análise do tokenizador usa: tokenizer.json, a matriz de entrada (wte), a matriz de
saída (ff_out) e ln_f do LLaDA-8B-Instruct, com requisições HTTP Range (cerca de 2 GB, sem baixar os shards inteiros).
Os pesos ficam em bf16 cru (uint16) em analises/tokenizador/cache/.
Uso: python analises/tokenizador/baixar.py
"""
import json, struct, urllib.request
from pathlib import Path
import numpy as np

REPO = "GSAI-ML/LLaDA-8B-Instruct"
C = Path(__file__).resolve().parent / "cache"
C.mkdir(exist_ok=True)


def get(f, r=None):
    q = urllib.request.Request(f"https://huggingface.co/{REPO}/resolve/main/{f}",
                               headers={"Range": f"bytes={r[0]}-{r[1]}"} if r else {})
    return urllib.request.urlopen(q).read()


def tensor(shard, nome):
    n = struct.unpack("<Q", get(shard, (0, 7)))[0]
    h = json.loads(get(shard, (8, 8 + n - 1)))
    a, b = h[nome]["data_offsets"]
    assert h[nome]["dtype"] == "BF16"
    return np.frombuffer(get(shard, (8 + n + a, 8 + n + b - 1)), dtype=np.uint16).reshape(h[nome]["shape"])


(C / "tokenizer.json").write_bytes(get("tokenizer.json"))
idx = json.loads(get("model.safetensors.index.json"))["weight_map"]
for nome, arq in [("wte", "wte_bf16u16.npy"), ("ff_out", "ff_out_bf16u16.npy"), ("ln_f", "ln_f_bf16u16.npy")]:
    k = f"model.transformer.{nome}.weight"
    np.save(C / arq, tensor(idx[k], k))
print("ok:", sorted(p.name for p in C.iterdir()))
