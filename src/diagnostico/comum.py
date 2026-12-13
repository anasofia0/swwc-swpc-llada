"""Funções comuns aos testes de diagnóstico (por que o LLaDA não aprende a estrutura do SWPC)."""
import math
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from niveis import norm, ouro, raiz

REPO_LLADA = "GSAI-ML/LLaDA-8B-Instruct"


def carregar_dados(dados):
    """treino (2.900 caracteres com ouro por nível), reservados (312) e teto (300 do treino), como no treino_kaggle."""
    dados = Path(dados)
    tr = pd.read_parquet(dados / "treino_A.parquet")
    tr["expr"] = tr.answer.str.split(" = ", n=1).str[1]
    g = pd.DataFrame([ouro(e) for e in tr.expr])
    tr = pd.concat([tr[["char", "prompt"]].reset_index(drop=True), g], axis=1)
    av = pd.read_parquet(dados / "avaliacao.parquet")
    av = av.astype(object).where(av.notna(), None)
    res = av[av.split == "reservado"].reset_index(drop=True)
    teto = av[av.split == "treino"].reset_index(drop=True)
    return tr, res, teto


def tokenizador(repo=REPO_LLADA):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(repo, trust_remote_code=True)


def um_token(tok, ch):
    return len(tok.encode(ch, add_special_tokens=False)) == 1


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, 100 * (c - m) / d), min(100.0, 100 * (c + m) / d))


def pct(k, n):
    if n == 0:
        return "—"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.1f}% [{lo:.1f}, {hi:.1f}])"


def vazio(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


# ---------------------------------------------------------------- IDS (CJKVI)
IDC = "⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻"


def ler_ids(caminho):
    """{caractere: [IDS, ...]} com todas as variantes da linha, sem as marcas de região [GTJKV]."""
    out = {}
    for linha in open(caminho, encoding="utf-8"):
        if linha.startswith("#"):
            continue
        p = linha.rstrip("\n").split("\t")
        if len(p) < 3:
            continue
        out[p[1]] = [re.sub(r"\[[^\]]*\]", "", v).strip() for v in p[2:] if v.strip()]
    return out


def ids_topo(v):
    """'⿱口木' -> ('⿱', ['口', '木']); filhos podem ser sub-IDS ('⿱木林' -> ['木', '林']). None se não decompõe."""
    if not v or v[0] not in IDC:
        return None, []
    aridade = lambda c: 3 if c in "⿲⿳" else 2

    def fim(i):
        if i >= len(v):
            raise IndexError
        if v[i] in IDC:
            j = i + 1
            for _ in range(aridade(v[i])):
                j = fim(j)
            return j
        return i + 1

    kids, i = [], 1
    try:
        for _ in range(aridade(v[0])):
            j = fim(i)
            kids.append(v[i:j])
            i = j
    except IndexError:
        return None, []
    return v[0], kids


def mapa_idc(tr, ids):
    """IDC -> operador SWPC (sem o marcador) mais frequente nos caracteres de TREINO; nunca olha os reservados."""
    c = Counter()
    for ch, op in zip(tr.char, tr.gold_op):
        for v in ids.get(ch, [])[:1]:
            o, _ = ids_topo(v)
            if o and op:
                c[(o, op.rstrip("/‡"))] += 1
    m = {}
    for (o, op), _ in c.most_common():
        m.setdefault(o, op)
    return m, c


def filhos_ouro(expr):
    """Filhos da raiz do ouro como texto normalizado (folha ou subexpressão)."""
    from niveis import parse
    e = norm(expr)
    try:
        op, kids = parse(e)
    except Exception:
        return None, []

    def txt(k):
        return k if isinstance(k, str) else f"{k[0]}<{','.join(txt(x) for x in k[1])}>"
    return op, [txt(k) for k in kids]
