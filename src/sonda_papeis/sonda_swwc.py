"""Linear probe for SWWC-BNF (words): does LLaDA's input embedding carry the semantic relation between the morphemes?

In SWWC the leaves are the characters of the word, so what has to be inferred is the operator (CO-SYN, MH, VO, SUF ...),
a relation of meaning. The probe predicts the operator of words it never saw, by 5-fold cross-validation stratified
by operator, from two representations:
  palavra   the embedding of the word token (only words that are a single token)
  partes    the embeddings of its two characters side by side (two-character words whose characters are single tokens),
            to see whether the relation can be read from the parts
Targets: the fine operator (classes with at least 10 words, the rest pooled as OUTROS) and the coarse family (CO, MH,
SUF, VO, RC, DC, PRE ...). Controls: majority class, kNN vote and the same probe on random vectors.

Usage: python sonda_swwc.py --planilha FN_SWWC...parquet --tokenizer tokenizer.json --shard model-00001-of-00006.safetensors --out DIR
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from sonda_embedding import knn_vote, load_rows, single_token_ids


def cv_probe(X, y, seed, folds=5):
    y = np.asarray(y, dtype=object)
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    acc, f1, maj, knn = [], [], [], []
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = RidgeClassifierCV(alphas=np.logspace(0, 5, 11)).fit(sc.transform(X[tr]), y[tr])
        pred = clf.predict(sc.transform(X[te]))
        acc.append(np.mean(pred == y[te]))
        f1.append(f1_score(y[te], pred, average="macro"))
        m = Counter(y[tr]).most_common(1)[0][0]
        maj.append(np.mean(y[te] == m))
        knn.append(np.mean(np.array(knn_vote(X[tr], X[te], list(y[tr])), dtype=object) == y[te]))
    r = lambda v: round(float(np.mean(v)), 3)
    return {"acuracia": r(acc), "f1_macro": r(f1), "majoritaria": r(maj), "knn10": r(knn)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--planilha", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--shard", required=True, help="safetensors file with the embedding, or the model folder")
    p.add_argument("--emb-key", default="", help="name of the embedding tensor (detected when empty)")
    p.add_argument("--out", required=True)
    p.add_argument("--min-classe", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    d = pd.read_parquet(a.planilha)
    d = d[d["词语"].notna() & d["算符类型"].notna()]
    d = d[(d["词语"].str.len() >= 2) & (d["算符类型"] != "Char")].drop_duplicates("词语")
    counts = d["算符类型"].value_counts()
    d["fino"] = d["算符类型"].where(d["算符类型"].map(counts) >= a.min_classe, "OUTROS")
    d["familia"] = d["算符类型"].str.split("-").str[0]
    fam_counts = d["familia"].value_counts()
    d["familia"] = d["familia"].where(d["familia"].map(fam_counts) >= a.min_classe, "OUTROS")

    words = list(d["词语"])
    chars = sorted({c for w in words for c in w})
    ids = single_token_ids(a.tokenizer, words + chars)
    keys = sorted(ids)
    E = dict(zip(keys, load_rows(a.shard, [ids[k] for k in keys], a.emb_key)))
    rng = np.random.default_rng(a.seed)
    report = {"palavras_2mais_com_operador": len(d), "classes_fino": int(d["fino"].nunique()),
              "classes_familia": int(d["familia"].nunique()),
              "distribuicao_familia": d["familia"].value_counts().to_dict()}

    sets = {"palavra": d[d["词语"].isin(ids)],
            "partes": d[(d["词语"].str.len() == 2) & d["词语"].map(lambda w: all(c in ids for c in w))]}
    for name, sub in sets.items():
        if len(sub) < 50:
            # e.g. character-level vocabularies have no multi-character word tokens
            report[name] = {"n": len(sub)}
            continue
        if name == "palavra":
            X = np.stack([E[w] for w in sub["词语"]])
        else:
            X = np.stack([np.concatenate([E[w[0]], E[w[1]]]) for w in sub["词语"]])
        R = rng.standard_normal(X.shape).astype(np.float32)
        report[name] = {"n": len(sub)}
        for tgt in ("fino", "familia"):
            report[name][tgt] = cv_probe(X, sub[tgt], a.seed)
            report[name][tgt + "_aleatorio"] = cv_probe(R, sub[tgt], a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sonda_swwc.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
