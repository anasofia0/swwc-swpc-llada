"""Linear probe: does LLaDA's input embedding of a character carry its SWPC-BNF structure?

Trained on the composite characters outside heldout.txt, evaluated on the 312 held-out characters.
If a linear map from the embedding predicts the components of held-out characters above chance, the
information exists in the pretrained model and a semantic term in the loss has something to transfer.

Targets (from the SWPC-BNF expression, leaves = components):
  op      top operator with direction (LR/, TB, ...)
  c0, c1  first and second child of the root, when that child is a single component
  leaves  multi-label set of all leaves (scored by recall at k = true number of leaves)

Controls: majority class, kNN (cosine) vote, and the same probe on random vectors (must fail on held-out).
Reads the embedding straight from the safetensors shard (bf16 -> fp32 with numpy, no torch needed).

Usage:
  python sonda_embedding.py --dataset swpc_dataset_17112026.parquet --heldout heldout.parquet \
      --tokenizer tokenizer.json --shard model-00001-of-00006.safetensors --out resultados/
"""

import argparse
import json
import re
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifierCV, RidgeCV
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

LABEL_RE = re.compile(r"\s*([A-Za-z]+[/‡]?)\s*<")
EMB_KEY = "model.transformer.wte.weight"


def parse(s):
    """'LR/<氵,TB/<尸,匕>>' -> ('LR/', [leaf or subtree, ...]); a leaf is a plain string."""
    pos = 0

    def node():
        nonlocal pos
        m = LABEL_RE.match(s, pos)
        if not m:
            j = pos
            while j < len(s) and s[j] not in ",<>":
                j += 1
            leaf = s[pos:j].strip()
            if not leaf:
                raise ValueError(s)
            pos = j
            return leaf
        pos = m.end()
        kids = [node()]
        while pos < len(s) and s[pos] == ",":
            pos += 1
            kids.append(node())
        if pos >= len(s) or s[pos] != ">":
            raise ValueError(s)
        pos += 1
        return (m.group(1), kids)

    out = node()
    if pos != len(s.rstrip()):
        raise ValueError(s)
    return out


def leaves(n):
    return [n] if isinstance(n, str) else [x for k in n[1] for x in leaves(k)]


def byte_level_table():
    """GPT-2 byte-to-unicode map used by byte-level BPE vocabularies."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def single_token_ids(tokenizer_json, chars):
    """Characters that are one token: byte-level BPE vocabularies (GPT-2 style) and, as a fallback, vocabularies that
    store the character itself or with the SentencePiece word mark."""
    vocab = json.load(open(tokenizer_json, encoding="utf-8"))["model"]["vocab"]
    if isinstance(vocab, list):
        vocab = {piece[0]: i for i, piece in enumerate(vocab)}
    table = byte_level_table()
    out = {}
    for c in chars:
        for key in ("".join(table[b] for b in c.encode("utf-8")), c, "\u2581" + c):
            if key in vocab:
                out[c] = vocab[key]
                break
    return out


EMB_SUFFIXES = ("wte.weight", "embed_tokens.weight", "word_embeddings.weight", "tok_embeddings.weight")


def find_embedding(path, key=None):
    """(safetensors file, tensor name) of the input embedding. PATH is a safetensors file or a model folder (with or
    without model.safetensors.index.json); KEY is detected from the usual names when not given."""
    path = Path(path)
    if path.is_dir():
        index = path / "model.safetensors.index.json"
        if index.exists():
            names = json.load(open(index))["weight_map"]
        else:
            f = path / "model.safetensors"
            names = {k: f.name for k in header(f)}
        key = key or next(k for k in names if k.endswith(EMB_SUFFIXES))
        return path / names[key], key
    return path, key or next(k for k in header(path) if k.endswith(EMB_SUFFIXES))


def header(f):
    with open(f, "rb") as h:
        return json.loads(h.read(struct.unpack("<Q", h.read(8))[0]))


def load_rows(shard, rows, key=None):
    """Selected rows of the input embedding matrix (BF16, F16 or F32), read directly from the safetensors file without
    loading the model. SHARD is the file or the model folder."""
    shard, key = find_embedding(shard, key or None)
    with open(shard, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(hlen))[key]
    n, d = meta["shape"]
    start = 8 + hlen + meta["data_offsets"][0]
    rows = np.asarray(rows)
    if meta["dtype"] == "BF16":
        mm = np.memmap(shard, dtype=np.uint16, mode="r", offset=start, shape=(n, d))
        return (np.asarray(mm[rows], dtype=np.uint32) << 16).view(np.float32)
    dtype = {"F16": np.float16, "F32": np.float32}[meta["dtype"]]
    return np.asarray(np.memmap(shard, dtype=dtype, mode="r", offset=start, shape=(n, d))[rows], dtype=np.float32)


def recall_at_k(scores, Y):
    """Per character: share of its true leaves among the top-k scored leaves, k = number of true leaves."""
    out = []
    for s, y in zip(scores, Y):
        k = int(y.sum())
        if k:
            top = np.argsort(-s)[:k]
            out.append(y[top].sum() / k)
    return float(np.mean(out))


def knn_vote(Xtr, Xte, labels, k=10):
    A = Xtr / np.linalg.norm(Xtr, axis=1, keepdims=True)
    B = Xte / np.linalg.norm(Xte, axis=1, keepdims=True)
    idx = np.argsort(-(B @ A.T), axis=1)[:, :k]
    return [Counter(labels[j] for j in row).most_common(1)[0][0] for row in idx]


def run_probe(name, Xtr, Xte, tr, te, rng):
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    alphas = np.logspace(0, 5, 11)
    res = {}
    for tgt in ("op", "c0", "c1"):
        mtr = np.array([t[tgt] is not None for t in tr])
        mte = np.array([t[tgt] is not None for t in te])
        ytr = np.array([t[tgt] for t in tr], dtype=object)[mtr]
        yte = np.array([t[tgt] for t in te], dtype=object)[mte]
        clf = RidgeClassifierCV(alphas=alphas).fit(Xtr_s[mtr], ytr)
        pred = clf.predict(Xte_s[mte])
        maj = Counter(ytr).most_common(1)[0][0]
        knn = knn_vote(Xtr[mtr], Xte[mte], list(ytr))
        res[tgt] = {"n_test": int(mte.sum()), "classes_train": len(set(ytr)),
                    "ceiling_label_seen": float(np.mean([y in set(ytr) for y in yte])),
                    "probe": float(np.mean(pred == yte)), "majority": float(np.mean(yte == maj)),
                    "knn10": float(np.mean(np.array(knn, dtype=object) == yte)), "alpha": float(clf.alpha_)}
    mlb = MultiLabelBinarizer().fit([t["leaves"] for t in tr])
    Ytr = mlb.transform([t["leaves"] for t in tr])
    Yte = mlb.transform([[x for x in t["leaves"] if x in set(mlb.classes_)] for t in te])
    reg = RidgeCV(alphas=alphas).fit(Xtr_s, Ytr)
    freq = np.tile(Ytr.mean(0), (len(te), 1))
    res["leaves"] = {"n_test": len(te), "classes_train": len(mlb.classes_),
                     "ceiling_label_seen": float(np.mean([np.mean([x in set(mlb.classes_) for x in t["leaves"]]) for t in te])),
                     "probe": recall_at_k(reg.predict(Xte_s), Yte), "majority": recall_at_k(freq, Yte),
                     "alpha": float(reg.alpha_)}
    return {name: res}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, help="parquet with columns char, expr")
    p.add_argument("--heldout", required=True, help="parquet with column char")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--shard", required=True, help="safetensors file with the embedding, or the model folder")
    p.add_argument("--emb-key", default="", help="name of the embedding tensor (detected when empty)")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    held = set(pd.read_parquet(a.heldout)["char"])
    items, bad = [], 0
    for ch, expr in pd.read_parquet(a.dataset)[["char", "expr"]].itertuples(index=False):
        if "<" not in expr:
            continue
        try:
            op, kids = parse(expr.strip())
        except ValueError:
            bad += 1
            continue
        one = lambda i: kids[i] if i < len(kids) and isinstance(kids[i], str) else None
        items.append({"char": ch.strip(), "op": op, "c0": one(0), "c1": one(1),
                      "leaves": sorted(set(leaves((op, kids))))})
    ids = single_token_ids(a.tokenizer, [t["char"] for t in items])
    kept = [t for t in items if t["char"] in ids]
    tr = [t for t in kept if t["char"] not in held]
    te = [t for t in kept if t["char"] in held]
    X = load_rows(a.shard, [ids[t["char"]] for t in kept], a.emb_key)
    is_te = np.array([t["char"] in held for t in kept])
    Xtr, Xte = X[~is_te], X[is_te]
    rng = np.random.default_rng(a.seed)

    report = {"composite_chars": len(items), "unparsed": bad, "single_token": len(kept),
              "train": len(tr), "test_heldout": len(te), "heldout_total": len(held),
              "heldout_multitoken_excluded": len(held) - len(te)}
    report.update(run_probe("embedding", Xtr, Xte, tr, te, rng))
    R = rng.standard_normal(X.shape).astype(np.float32)
    report.update(run_probe("random_control", R[~is_te], R[is_te], tr, te, rng))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sonda_embedding.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
