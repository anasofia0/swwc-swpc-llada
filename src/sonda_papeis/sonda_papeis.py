"""Sonda de embedding SWPC por papel: componente semântico x fonético, pelo marcador da gramática.

Extensão de sonda_embedding.py (do monitor, importada sem alterações). Mesmo método: classificador linear (Ridge) na
embedding de entrada do caractere, treinado nos caracteres compostos fora dos reservados e avaliado nos reservados
que são um token. Controles: classe majoritária, voto kNN e a mesma sonda em vetores aleatórios.

Alvos
  op, c0, c1      como no monitor (operador do topo; 1º e 2º filho da raiz quando é um componente simples)
  sem, fon        os mesmos filhos agrupados pelo papel que o marcador indica, em raízes de dois filhos:
                  '/' = semântico primeiro, '‡' = semântico segundo (as folhas seguem a ordem espacial)
  sem_n, fon_n    idem, mas um filho composto também conta, nomeado pelo caractere cuja expressão ele é
                  (TB/<龶,月> -> 青); sem caractere correspondente, a própria expressão
  leaves          recall@k do conjunto de folhas

Também
  som             relação de pronúncia (pypinyin, sem tom) entre o caractere e cada filho, por posição e por papel,
                  em todos os caracteres compostos (independe do modelo)
  grupos          acerto nos reservados separado por tipo provável: 形声 (o fonético compartilha sílaba ou final com
                  o caractere), parcial (só a inicial) e outros (会意, 指事, 象形 ou som mudado, como 江/工)
  pares_minimos   os conjuntos do professor; os caracteres saem do treino e são avaliados um a um

Uso: python sonda_papeis.py --dataset swpc_dataset.parquet --heldout heldout.parquet --tokenizer DIR/tokenizer.json
         --shard DIR --sonda-dir PASTA_COM_sonda_embedding.py --out DIR
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifierCV, RidgeCV
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

PARES_MINIMOS = {
    "mesmo_fonetico_青": "清晴请蜻",
    "mesmo_semantico_氵": "江河洗流",
    "fonetico_com_sentido_莫": "摸模幕",
    "fonetico_com_sentido_加": "枷痂贺",
}
# Conjuntos tirados da planilha (pares_e_marcadores.py): mesmo fonético com semânticos diferentes, e mesmo semântico de
# frequência média (fora de 氵/扌, que a classe majoritária já acerta). Entram se o arquivo estiver ao lado do script.
_extra = Path(__file__).resolve().parent / "pares_minimos_v2.json"
if _extra.exists():
    PARES_MINIMOS.update(json.loads(_extra.read_text()))
ALVOS = ("op", "c0", "c1", "sem", "fon", "sem_n", "fon_n")
INICIAIS = sorted("b p m f d t n l g k h j q x zh ch sh r z c s y w".split(), key=len, reverse=True)


def canon(n):
    return n if isinstance(n, str) else f"{n[0]}<{','.join(canon(k) for k in n[1])}>"


def leituras(ch):
    from pypinyin import Style, pinyin
    if len(ch) != 1:
        return set()
    return {r for r in pinyin(ch, style=Style.NORMAL, heteronym=True)[0] if r.isascii() and r.isalpha()}


def partir(s):
    for i in INICIAIS:
        if s.startswith(i):
            return i, s[len(i):]
    return "", s


def relacao(a, b):
    """'silaba', 'final', 'inicial' ou 'nenhuma' entre duas leituras de pinyin; None se faltar leitura."""
    ra, rb = leituras(a), leituras(b)
    if not ra or not rb:
        return None
    if ra & rb:
        return "silaba"
    pa, pb = [partir(x) for x in ra], [partir(x) for x in rb]
    if {f for _, f in pa} & {f for _, f in pb}:
        return "final"
    if {i for i, _ in pa if i} & {i for i, _ in pb if i}:
        return "inicial"
    return "nenhuma"


def itens(dataset, parse, leaves):
    d = pd.read_parquet(dataset)[["char", "expr"]].astype(str)
    d["char"], d["expr"] = d["char"].str.strip(), d["expr"].str.replace(" ", "", regex=False)
    nome = {e: c for c, e in d.itertuples(index=False) if len(c) == 1}
    out, ruins = [], 0
    for ch, expr in d.itertuples(index=False):
        if "<" not in expr:
            continue
        try:
            op, kids = parse(expr)
        except ValueError:
            ruins += 1
            continue
        simples = lambda i: kids[i] if i < len(kids) and isinstance(kids[i], str) else None
        t = {"char": ch, "op": op, "c0": simples(0), "c1": simples(1), "leaves": sorted(set(leaves((op, kids)))),
             "sem": None, "fon": None, "sem_n": None, "fon_n": None, "tipo": "indefinido"}
        if len(kids) == 2 and op[-1] in "/‡":
            i_sem = 0 if op[-1] == "/" else 1
            s, f = kids[i_sem], kids[1 - i_sem]
            t["sem"], t["fon"] = (s if isinstance(s, str) else None), (f if isinstance(f, str) else None)
            t["sem_n"] = s if isinstance(s, str) else nome.get(canon(s), canon(s))
            t["fon_n"] = f if isinstance(f, str) else nome.get(canon(f), canon(f))
            t["rel_fon"] = relacao(ch, t["fon_n"])
            t["rel_sem"] = relacao(ch, t["sem_n"])
            t["tipo"] = {"silaba": "形声", "final": "形声", "inicial": "parcial", "nenhuma": "outros"}.get(t["rel_fon"], "indefinido")
        if len(kids) == 2:
            n0 = kids[0] if isinstance(kids[0], str) else nome.get(canon(kids[0]), canon(kids[0]))
            n1 = kids[1] if isinstance(kids[1], str) else nome.get(canon(kids[1]), canon(kids[1]))
            t["rel_c0"], t["rel_c1"] = relacao(ch, n0), relacao(ch, n1)
        out.append(t)
    return out, ruins


def estatistica_som(its):
    """Com que frequência cada filho compartilha a pronúncia do caractere, por posição e por papel."""
    r = {}
    for k in ("rel_c0", "rel_c1", "rel_sem", "rel_fon"):
        v = [t[k] for t in its if t.get(k) is not None]
        c = Counter(v)
        r[k] = {"n": len(v), "silaba": round(100 * c["silaba"] / len(v), 1),
                "silaba_ou_final": round(100 * (c["silaba"] + c["final"]) / len(v), 1),
                "alguma": round(100 * (len(v) - c["nenhuma"]) / len(v), 1)}
    r["tipos"] = dict(Counter(t["tipo"] for t in its))
    r["marcador"] = dict(Counter(t["op"][-1] if t["op"][-1] in "/‡" else "sem" for t in its))
    return r


def ajustar(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    clf = RidgeClassifierCV(alphas=np.logspace(0, 5, 11)).fit(sc.transform(Xtr), ytr)
    return clf.predict(sc.transform(Xte)), float(clf.alpha_)


def sonda(Xtr, Xte, tr, te, knn_vote, recall_at_k):
    res, preds = {}, {}
    for tgt in ALVOS:
        mtr = np.array([t[tgt] is not None for t in tr])
        mte = np.array([t[tgt] is not None for t in te])
        if mtr.sum() < 20 or mte.sum() == 0 or len({t[tgt] for t in tr if t[tgt] is not None}) < 2:
            res[tgt] = {"n_test": int(mte.sum())}
            continue
        ytr = np.array([t[tgt] for t in tr], dtype=object)[mtr]
        yte = np.array([t[tgt] for t in te], dtype=object)[mte]
        pred, alpha = ajustar(Xtr[mtr], ytr, Xte[mte])
        maj = Counter(ytr).most_common(1)[0][0]
        knn = np.array(knn_vote(Xtr[mtr], Xte[mte], list(ytr)), dtype=object)
        ok = pred == yte
        res[tgt] = {"n_test": int(mte.sum()), "classes_train": len(set(ytr)),
                    "ceiling_label_seen": float(np.mean([y in set(ytr) for y in yte])),
                    "probe": float(np.mean(ok)), "majority": float(np.mean(yte == maj)),
                    "knn10": float(np.mean(knn == yte)), "alpha": alpha}
        tipos = np.array([t["tipo"] for t in te], dtype=object)[mte]
        res[tgt]["por_tipo"] = {g: {"n": int((tipos == g).sum()), "probe": float(np.mean(ok[tipos == g]))}
                               for g in sorted(set(tipos)) if (tipos == g).sum()}
        idx = np.flatnonzero(mte)
        preds[tgt] = {int(i): (str(p), bool(o)) for i, p, o in zip(idx, pred, ok)}
    mlb = MultiLabelBinarizer().fit([t["leaves"] for t in tr])
    Ytr = mlb.transform([t["leaves"] for t in tr])
    Yte = mlb.transform([[x for x in t["leaves"] if x in set(mlb.classes_)] for t in te])
    sc = StandardScaler().fit(Xtr)
    reg = RidgeCV(alphas=np.logspace(0, 5, 11)).fit(sc.transform(Xtr), Ytr)
    res["leaves"] = {"n_test": len(te), "probe": recall_at_k(reg.predict(sc.transform(Xte)), Yte),
                     "majority": recall_at_k(np.tile(Ytr.mean(0), (len(te), 1)), Yte)}
    return res, preds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--heldout", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--shard", required=True)
    p.add_argument("--sonda-dir", required=True, help="pasta com o sonda_embedding.py do monitor")
    p.add_argument("--out", required=True)
    p.add_argument("--avaliar", help="parquet (coluna char): avaliar só estes reservados; os demais reservados continuam fora do treino")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    sys.path.insert(0, str(Path(a.sonda_dir).resolve()))
    from sonda_embedding import knn_vote, leaves, load_rows, parse, recall_at_k, single_token_ids

    held = set(pd.read_parquet(a.heldout)["char"])
    its, ruins = itens(a.dataset, parse, leaves)
    ids = single_token_ids(a.tokenizer, [t["char"] for t in its])
    kept = [t for t in its if t["char"] in ids]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"compostos": len(its), "nao_lidos": ruins, "um_token": len(kept),
           "treino": sum(t["char"] not in held for t in kept), "reservados_1tok": sum(t["char"] in held for t in kept),
           "reservados_total": len(held), "som": estatistica_som(its)}
    tr = [t for t in kept if t["char"] not in held]
    avaliar = set(pd.read_parquet(a.avaliar)["char"]) if a.avaliar else held
    kept = [t for t in kept if t["char"] not in held or t["char"] in avaliar]
    te = [t for t in kept if t["char"] in held]
    rep["reservados_avaliados"] = len(te)
    if len(te) < 10 or len(tr) < 50:
        rep["erro"] = "poucos caracteres de um token para a sonda"
        (out / "sonda_papeis.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
        print(json.dumps(rep, ensure_ascii=False))
        return
    X = load_rows(a.shard, [ids[t["char"]] for t in kept])
    is_te = np.array([t["char"] in held for t in kept])
    rep["embedding"], preds = sonda(X[~is_te], X[is_te], tr, te, knn_vote, recall_at_k)
    R = np.random.default_rng(a.seed).standard_normal(X.shape).astype(np.float32)
    rep["aleatorio"], _ = sonda(R[~is_te], R[is_te], tr, te, knn_vote, recall_at_k)

    linhas = []
    for i, t in enumerate(te):
        l = {"char": t["char"], "tipo": t["tipo"]}
        for tgt in ALVOS:
            l[f"{tgt}_ouro"] = t[tgt]
            if tgt in preds and i in preds[tgt]:
                l[f"{tgt}_pred"], l[f"{tgt}_ok"] = preds[tgt][i]
        linhas.append(l)
    pd.DataFrame(linhas).to_csv(out / "predicoes_reservados.csv", index=False)

    # pares mínimos: tirar os caracteres do treino e avaliar um a um
    alvo_pm = {c for s in PARES_MINIMOS.values() for c in s}
    pos = {t["char"]: i for i, t in enumerate(kept)}
    tr_pm = [t for t in kept if t["char"] not in held and t["char"] not in alvo_pm]
    m_tr = np.array([t["char"] not in held and t["char"] not in alvo_pm for t in kept])
    presentes = [c for c in sorted(alvo_pm) if c in pos]
    pred_pm = {}
    for tgt in ("sem_n", "fon_n", "sem", "fon"):  # um ajuste por alvo, sem os caracteres dos pares
        mtr = np.array([x[tgt] is not None for x in tr_pm])
        ytr = np.array([x[tgt] for x in tr_pm], dtype=object)[mtr]
        if presentes:
            pred, _ = ajustar(X[m_tr][mtr], ytr, X[[pos[c] for c in presentes]])
            pred_pm[tgt] = dict(zip(presentes, map(str, pred)))
    pm = {}
    for grupo, chars in PARES_MINIMOS.items():
        pm[grupo] = []
        for c in chars:
            t = next((x for x in its if x["char"] == c), None)
            if t is None:
                pm[grupo].append({"char": c, "status": "fora da planilha"})
                continue
            if c not in pos:
                pm[grupo].append({"char": c, "status": "mais de um token"})
                continue
            r = {"char": c, "status": "ok", "tipo": t["tipo"], "reservado": c in held}
            for tgt in ("sem_n", "fon_n", "sem", "fon"):
                if t[tgt] is not None:
                    r[f"{tgt}_ouro"], r[f"{tgt}_pred"] = t[tgt], pred_pm[tgt][c]
                    r[f"{tgt}_ok"] = pred_pm[tgt][c] == t[tgt]
            pm[grupo].append(r)
    rep["pares_minimos"] = pm
    (out / "sonda_papeis.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in rep.items() if k != "pares_minimos"}, ensure_ascii=False)[:3000])


if __name__ == "__main__":
    main()
