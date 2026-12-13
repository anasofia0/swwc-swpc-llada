"""Acerto por nível de uma resposta SWPC-BNF: expressão exata, operador do topo (com o marcador), 1º e 2º componente
(posição, como o monitor), componente semântico e fonético (papel pelo marcador: '/' = semântico primeiro, '‡' =
semântico segundo), sempre ao lado da classe majoritária do treino.

Usado pelo treino no Kaggle (treino_kaggle.py) e para reavaliar respostas já geradas (as dos braços do monitor).
"""
import re
from collections import Counter

import pandas as pd

LABEL = re.compile(r"\s*([A-Za-z][A-Za-z-]*[/‡]?)\s*<")
NIVEIS = ("exato", "op", "c0", "c1", "sem", "fon")


def norm(s):
    return re.sub(r"\s+", "", s).replace("＜", "<").replace("＞", ">").replace("，", ",")


def espacar(expr):
    """LR/<王,TB/<龶,月>> -> LR/ < 王 , TB/ < 龶 , 月 > >: cada componente vira o mesmo token em qualquer posição."""
    return " ".join(re.sub(r"([<>,\[\]])", r" \1 ", norm(expr)).split())


def parse(s):
    """'LR/<氵,TB/<尸,匕>>' -> ('LR/', [folha ou subárvore, ...]); folha = str."""
    pos = 0

    def node():
        nonlocal pos
        m = LABEL.match(s, pos)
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
    if pos != len(s):
        raise ValueError(s)
    return out


def raiz(expr):
    """{op, c0, c1, sem, fon} da raiz; componentes só quando são folhas (None se o filho é composto)."""
    e = norm(expr)
    m = re.fullmatch(r"LEX\[(.*)\]", e)  # SWWC: palavra lexicalizada; o nível do topo é o da expressão interna
    try:
        op, kids = parse(m.group(1) if m else e)
    except (ValueError, IndexError, TypeError):
        return None
    folha = lambda i: kids[i] if i < len(kids) and isinstance(kids[i], str) else None
    r = {"op": op, "c0": folha(0), "c1": folha(1), "sem": None, "fon": None}
    if len(kids) == 2 and op[-1] in "/‡":
        i = 0 if op[-1] == "/" else 1
        r["sem"], r["fon"] = folha(i), folha(1 - i)
    return r


def ouro(expr):
    """Colunas de ouro de um caractere a partir da sua expressão."""
    r = raiz(expr) or {}
    return {"gold": norm(expr), **{f"gold_{k}": r.get(k) for k in ("op", "c0", "c1", "sem", "fon")}}


def expressao_da_resposta(texto):
    """A expressão da primeira linha com '=' e '<' da resposta (aceita espaços e sinais de largura total)."""
    linha = next((l for l in texto.splitlines() if "=" in l and ("<" in l or "＜" in l)), "")
    return norm(linha.split("=", 1)[1]) if linha else ""


def pontuar(row, texto):
    """Acerto por nível de uma resposta. O semântico e o fonético previstos seguem o marcador da própria resposta."""
    expr = expressao_da_resposta(texto)
    r = raiz(expr) if expr else None
    out = {"pred_expr": expr, "exato": expr == row["gold"], "op": bool(r) and r["op"] == row["gold_op"]}
    for k in ("c0", "c1", "sem", "fon"):
        g = row.get(f"gold_{k}")
        out[k] = None if g is None or (isinstance(g, float) and pd.isna(g)) else bool(r) and r[k] == g
    return out


def majoritaria(treino_exprs):
    """Classe mais frequente de cada nível nos caracteres de treino."""
    rs = [x for x in map(raiz, treino_exprs) if x]
    return {k: Counter(x[k] for x in rs if x[k] is not None).most_common(1)[0][0] for k in ("op", "c0", "c1", "sem", "fon")}


def resumo(df, maj=None):
    """Por split: % de acerto em cada nível, com n e, se maj for dado, o acerto da classe majoritária ao lado."""
    out = {}
    for split, d in df.groupby("split"):
        s = {"n": len(d)}
        for k in NIVEIS:
            v = d[k].dropna().astype(bool)
            if len(v):
                s[k] = round(100 * v.mean(), 1)
                if maj and k in maj:
                    g = d.loc[d[k].notna(), f"gold_{k}"]
                    s[f"{k}_maj"] = round(100 * (g == maj[k]).mean(), 1)
        if "tipo" in d:
            for t in ("形声", "outros"):
                dt = d[d.tipo == t]
                for k in ("sem", "fon"):
                    v = dt[k].dropna().astype(bool)
                    if len(v):
                        s[f"{k}_{t}"] = round(100 * v.mean(), 1)
        out[split] = s
    return out
