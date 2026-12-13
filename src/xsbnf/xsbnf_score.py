"""Corretor do protocolo XS-BNF v0.1 (seções 3 a 7).

Subcomandos:
  score     corrige um arquivo de previsões -> predictions.jsonl (uma linha por item, com S, C, J, F, D) e scores.json
  compare   McNemar exato entre dois modelos nos mesmos itens (saídas do score)
  report    tabela principal em Markdown (linhas de base de acaso + um ou mais scores.json; média ± desvio das sementes)

Previsões de entrada (jsonl), uma linha por item e formulação:
  {"item_id": "SWPC-T2-A01", "phrasing": "EN-A", "raw_output": "...", "model": "...", "mode": "no_think", "seed": 0,
   "n_tokens": 41, "hit_limit": false}
  ("n_tokens" e "hit_limit" são opcionais; sem eles, o limite de tokens não entra no D.)

Notas por item (seção 4): S estrutura, C caractere/palavra nomeado (ou '?'), J julgamento, F formato, D degeneração.
Um item com dois campos só está certo se os dois estiverem certos (coluna 'correct'); S e J continuam separados.
Para o SWWC, C indica a palavra nomeada (itens de decodificação, modelo e contexto).

uso:
  python xsbnf_score.py score --testset testsets/swpc_*.jsonl --preds preds.jsonl --out resultados/B0_no_think \
         [--code-table testsets/swpc_code_table.tsv] [--equivalences equivalences.yaml] [--leakage leakage.json] \
         [--model B0 --mode no_think --seed 0 --temperature 0] [--token-limit 512]
  python xsbnf_score.py compare resultados/B0_no_think/predictions.jsonl resultados/SFT-1_no_think/predictions.jsonl
  python xsbnf_score.py report --testset testsets/*.jsonl --scores resultados/*/scores.json > tabela.md
"""
import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
from collections import Counter, defaultdict

import xsbnf_expr as X

SET_ORDER = ["T1", "T2", "T3", "T4", "T5"]


# ------------------------------------------------------------------ estatística (seção 6)

def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - m), min(1.0, c + m)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap(values, reps=10000, seed=0):
    if not values:
        return None
    rnd = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rnd.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return {"mean": sum(values) / n, "lo": means[int(0.025 * reps)], "hi": means[int(0.975 * reps) - 1],
            "n": n, "reps": reps}


def prop(k, n):
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "pct": round(100 * k / n, 1) if n else None,
            "lo": round(100 * lo, 1) if n else None, "hi": round(100 * hi, 1) if n else None}


def fmt(p):
    if not p or not p["n"]:
        return "—"
    return f"{p['k']}/{p['n']} ({p['pct']:.0f}% [{p['lo']:.0f}, {p['hi']:.0f}])"


# ------------------------------------------------------------------ equivalências (seção 4; arquivo do professor)

class Equivalences:
    """equivalences.yaml (ou .json):
        expand: {folha: expressão}   # ex.: 喿: "TB/<TB/<口,LR/<口,口>>,木>"  -> aceita a forma com macro
        pairs:  [[expr_a, expr_b]]   # pares declarados iguais, ex.: ["MH‡<白,雪>", "MH-SIM/<雪,白>"]
    Sem arquivo (ou vazio): nada é equivalente além da normalização."""

    def __init__(self, path=None, leaf_map=None):
        data = {}
        if path and os.path.exists(path):
            text = open(path, encoding="utf-8").read()
            try:
                import yaml
                data = yaml.safe_load(text) or {}
            except ImportError:
                data = json.loads(text) if text.strip().startswith("{") else {}
        self.leaf_map = leaf_map or {}
        self.expand = {}
        for leaf, expr in (data.get("expand") or {}).items():
            self.expand[str(leaf)] = X.parse(X.normalize_expr(expr))
        self.rep = {}
        for a, b in data.get("pairs") or []:
            ca, cb = self._canon(a), self._canon(b)
            if ca and cb:
                ra, rb = self.find(ca), self.find(cb)
                if ra != rb:
                    self.rep[max(ra, rb)] = min(ra, rb)
        self.source = path if data else None

    def _canon(self, text):
        return X.canon_str(text, self.leaf_map, self.expand)

    def find(self, c):
        while c in self.rep:
            c = self.rep[c]
        return c

    def key(self, text):
        """Forma comparável de uma expressão, ou None se ela não for legível."""
        c = self._canon(text)
        return None if c is None else self.find(c)


# ------------------------------------------------------------------ correção de um item (seções 3 e 4)

def degenerate(text):
    lines = [l.strip() for l in str(text).splitlines() if l.strip()]
    if len(lines) >= 6 and 1 - len(set(lines)) / len(lines) >= 0.3:
        return True
    return bool(re.search(r"(.{4,}?)\1{3,}", str(text), flags=re.S))


def well_formed(text, gold_expr):
    """F (seção 4): legível pela gramática e, quando o gabarito é uma expressão composta, também uma expressão com
    operador (uma palavra solta como 'TB', 'HC' ou 'formula' não é uma resposta no formato pedido)."""
    try:
        node = X.parse(X.normalize_expr(text))
    except X.ParseError:
        return False
    try:
        gold_composite = X.parse(X.normalize_expr(gold_expr))[0] != "leaf"
    except X.ParseError:
        gold_composite = False
    return node[0] != "leaf" or not gold_composite


def _tree(node):
    if node[0] == "leaf":
        return (node[1], ())
    if node[0] == "lex":
        return ("LEX", () if node[1] is None else (_tree(node[1]),))
    return (node[1] + node[2], tuple(_tree(c) for c in node[3]))


def _size(forest):
    return sum(1 + _size(t[1]) for t in forest)


def tree_edit_distance(a_text, b_text):
    """Distância de edição entre árvores ordenadas (inserir, apagar e trocar um nó custam 1), normalizada pelo
    tamanho da maior árvore: 0 = iguais, 1 = nada em comum. None se a resposta não for legível.
    Métrica secundária (seção 4): só para análise de erros, nunca na tabela principal."""
    from functools import lru_cache
    try:
        a = _tree(X.parse(X.normalize_expr(a_text)))
        b = _tree(X.parse(X.normalize_expr(b_text)))
    except X.ParseError:
        return None

    @lru_cache(maxsize=None)
    def fd(F, G):
        if not F and not G:
            return 0
        if not F:
            return _size(G)
        if not G:
            return _size(F)
        v, w = F[-1], G[-1]
        return min(fd(F[:-1] + v[1], G) + 1, fd(F, G[:-1] + w[1]) + 1,
                   fd(v[1], w[1]) + fd(F[:-1], G[:-1]) + (v[0] != w[0]))
    return fd((a,), (b,)) / max(_size((a,)), _size((b,)))


def gold_text(it):
    g = it["gold"]
    t = it["task"]
    if t == "validity":
        return f"判断: {g['label']}; 修正: {g['fix']}"
    if t == "same_op":
        return f"{g['words'][0]} = {g['exprs'][0]}; {g['words'][1]} = {g['exprs'][1]}; 判断: {g['label']}"
    if t == "decode":
        return f"词语: {g['word']}"
    return f"{g['name']} = {g['expr']}"


def score_item(it, raw, eq, hit_limit=False):
    """-> dict com extracted, S, C, J, F, D, correct (None = não se aplica)."""
    g, t = it["gold"], it["task"]
    r = {"extracted": None, "S": None, "C": None, "J": None, "F": 0, "D": 0, "correct": 0, "ted": None}
    same = lambda a, b: a is not None and a == eq.key(b)

    if t in ("parse", "parse_word", "generate", "template", "context"):
        found = X.find_named_expressions(raw)
        if found:
            name, expr = found[0]
            r["extracted"] = f"{name} = {expr}"
            k = eq.key(expr)
            r["F"] = int(k is not None and well_formed(expr, g["expr"]))
            r["S"] = int(same(k, g["expr"]))
            r["ted"] = tree_edit_distance(expr, g["expr"])
            if it.get("template") and k is not None and "X" in X.leaves(X.parse(X.normalize_expr(expr))):
                r["D"] = 1  # devolveu o modelo do prompt sem substituir o X
            if t in ("generate", "template", "context"):
                r["C"] = int(X.normalize_name(name) == X.normalize_name(g["name"]))
        else:
            r["S"] = 0
            if t in ("generate", "template", "context"):
                r["C"] = 0
        r["correct"] = int(bool(r["S"]) and (r["C"] is None or bool(r["C"])))
        if it.get("example") and found:
            ex_name, ex_expr = it["example"]
            name, expr = found[0]
            if X.normalize_name(name) == X.normalize_name(ex_name) or (eq.key(expr) and eq.key(expr) == eq.key(ex_expr)):
                r["D"] = 1  # copiou o exemplo do prompt
    elif t == "validity":
        label = X.find_label(raw, "判断", ["VALID", "INVALID"])
        fix = X.find_field(raw, "修正")
        r["extracted"] = f"判断: {label}; 修正: {fix}" if label else None
        r["J"] = int(label == g["label"])
        if g["label"] == "VALID":
            fix_ok = fix is None or X.normalize_expr(fix) in ("-", "", "无", "none", "None")
            r["F"] = int(label is not None)
        else:
            k = eq.key(fix) if fix else None
            r["S"] = int(same(k, g["fix"]))
            fix_ok = bool(r["S"])
            r["F"] = int(label is not None and k is not None and well_formed(fix, g["fix"]))
            r["ted"] = tree_edit_distance(fix, g["fix"]) if fix else None
        r["correct"] = int(bool(r["J"]) and fix_ok)
    elif t == "same_op":
        found = X.find_named_expressions(raw)
        by_name = {X.normalize_name(n): e for n, e in found}
        exprs = [by_name.get(w) for w in g["words"]]
        if None in exprs and len(found) >= 2:  # sem os nomes certos: os dois primeiros, na ordem
            exprs = [found[0][1], found[1][1]]
        label = X.find_label(raw, "判断", ["YES", "NO"])
        keys = [eq.key(e) if e else None for e in exprs]
        r["extracted"] = "; ".join(f"{w} = {e}" for w, e in zip(g["words"], exprs) if e) + (f"; 判断: {label}" if label else "")
        r["S"] = int(all(same(k, ge) for k, ge in zip(keys, g["exprs"])))
        r["J"] = int(label == g["label"])
        r["F"] = int(all(k is not None and well_formed(e, ge) for k, e, ge in zip(keys, exprs, g["exprs"]))
                     and label is not None)
        r["correct"] = int(bool(r["S"]) and bool(r["J"]))
    elif t == "decode":
        word = X.find_field(raw, "词语")
        r["extracted"] = f"词语: {word}" if word else None
        r["C"] = int(word is not None and X.normalize_name(word) == X.normalize_name(g["word"]))
        r["F"] = int(word is not None)
        r["correct"] = r["C"]
    else:
        raise ValueError(f"tarefa desconhecida: {t}")

    if degenerate(raw) or hit_limit:
        r["D"] = 1
    return r


# ------------------------------------------------------------------ leitura

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def file_sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load_items(paths):
    items, versions, shas = [], set(), {}
    for p in paths:
        for it in read_jsonl(p):
            items.append(it)
            versions.add(it.get("version"))
        shas[os.path.basename(p)] = file_sha(p)
    keys = [(it["item_id"], it["phrasing"]) for it in items]
    assert len(keys) == len(set(keys)), "itens repetidos nos conjuntos de teste"
    return items, sorted(v for v in versions if v), shas


def load_code_table(path):
    if not path:
        return {}
    out = {}
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 2:
            out[p[0]] = p[1]
    return out


# ------------------------------------------------------------------ resumo (seções 6 e 7)

def summarize(rows, leak=None):
    """rows: itens corrigidos. leak: {(item_id, phrasing) ou item_id: 'exact'|'prompt'|'family'}."""
    leak = leak or {}

    def leak_of(r):
        return leak.get(f"{r['item_id']}|{r['phrasing']}") or leak.get(r["item_id"])

    def block(rs):
        out = {}
        for f in ("S", "C", "J", "F", "D", "correct"):
            vals = [r[f] for r in rs if r[f] is not None]
            out[f] = prop(sum(vals), len(vals))
        return out

    groups = defaultdict(list)
    for r in rows:
        groups[("set", r["dataset"], r["set"])].append(r)
        groups[("set", "ALL", r["set"])].append(r)
        groups[("phrasing", r["dataset"], r["phrasing"])].append(r)
        groups[("group", r["dataset"], r["group"])].append(r)
        groups[("task", r["dataset"], r["task"])].append(r)
    by = defaultdict(dict)
    for (kind, ds, val), rs in sorted(groups.items()):
        by[kind][f"{ds}|{val}"] = block(rs)

    # tabela principal: T2 e T3 só com os itens sem vazamento (seção 2); os demais aparecem à parte
    kept = [r for r in rows if not (r["set"] in ("T2", "T3") and leak_of(r) == "exact")]
    head = {}
    for ds in ("SWPC", "SWWC"):
        head[f"T2 {ds}"] = block([r for r in kept if r["dataset"] == ds and r["set"] == "T2"])["S"]
    for st in ("T3", "T4", "T5"):
        head[st] = block([r for r in kept if r["set"] == st])["S"]
    held = [r for r in kept if r["set"] in ("T2", "T3", "T4", "T5")]
    head["C"] = block(held)["C"]
    head["J"] = block(held)["J"]
    head["D"] = block(rows)["D"]
    leaked = [r for r in rows if leak_of(r)]
    secondary = {}
    for st in ("T2", "T3", "T4", "T5"):
        for ds in ("SWPC", "SWWC"):
            rs = [r for r in kept if r["set"] == st and r["dataset"] == ds and r.get("ted") is not None]
            if rs:
                secondary[f"{st} {ds}"] = {"mean_tree_edit_distance": round(sum(r["ted"] for r in rs) / len(rs), 3),
                                          "n": len(rs)}
    return {"headline": head, "by": by,
            "secondary_tree_edit_distance": secondary,
            "total_correct_bootstrap": bootstrap([r["correct"] for r in held]),
            "leakage": {"exact_dropped_from_T2_T3": sum(1 for r in rows if r["set"] in ("T2", "T3") and leak_of(r) == "exact"),
                        "flagged": dict(Counter(leak_of(r) for r in leaked)),
                        "in_training_rows": block([r for r in leaked if leak_of(r) == "exact"])}}


# ------------------------------------------------------------------ subcomandos

def cmd_score(a):
    items, versions, shas = load_items(a.testset)
    eq = Equivalences(a.equivalences, load_code_table(a.code_table))
    leak = json.load(open(a.leakage, encoding="utf-8"))["items"] if a.leakage else {}
    preds = {}
    for p in read_jsonl(a.preds):
        preds[(p["item_id"], p.get("phrasing", "EN-A"))] = p
    meta_src = next(iter(preds.values()), {})
    meta = {"model": a.model or meta_src.get("model"), "mode": a.mode or meta_src.get("mode"),
            "seed": a.seed if a.seed is not None else meta_src.get("seed"),
            "temperature": a.temperature if a.temperature is not None else meta_src.get("temperature")}
    rows, missing = [], 0
    for it in items:
        p = preds.get((it["item_id"], it["phrasing"]))
        raw = p.get("raw_output", "") if p else ""
        n_tok = p.get("n_tokens") if p else None
        hit = bool(p and (p.get("hit_limit") or (n_tok is not None and a.token_limit and n_tok >= a.token_limit)))
        r = score_item(it, raw, eq, hit_limit=hit)
        if p is None:
            missing += 1
        lk = leak.get(f"{it['item_id']}|{it['phrasing']}") or leak.get(it["item_id"])
        rows.append({"item_id": it["item_id"], "set": it["set"], "phrasing": it["phrasing"], "dataset": it["dataset"],
                     "group": it["group"], "task": it["task"], "base_id": it["base_id"], **meta,
                     "raw_output": raw, "extracted": r["extracted"], "gold": gold_text(it),
                     "S": r["S"], "C": r["C"], "J": r["J"], "F": r["F"], "D": r["D"], "correct": r["correct"],
                     "ted": None if r["ted"] is None else round(r["ted"], 3),
                     "n_tokens": n_tok, "missing": int(p is None), "leak": lk})
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "predictions.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    scores = {**meta, "testset_version": versions, "testset_sha256": shas,
              "scorer_sha256": file_sha(__file__), "equivalences": eq.source, "token_limit": a.token_limit,
              "n_items": len(rows), "missing_predictions": missing, **summarize(rows, leak)}
    json.dump(scores, open(os.path.join(a.out, "scores.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"{meta['model']} {meta['mode']} T={meta['temperature']} seed {meta['seed']}: {len(rows)} itens ({missing} sem previsão)")
    for k, v in scores["headline"].items():
        print(f"  {k:8s} {fmt(v)}")
    return scores


def cmd_compare(a):
    A = {(r["item_id"], r["phrasing"]): r for r in read_jsonl(a.a)}
    B = {(r["item_id"], r["phrasing"]): r for r in read_jsonl(a.b)}
    common = sorted(k for k in set(A) & set(B)
                    if a.with_leaked or not (A[k]["set"] in ("T2", "T3") and A[k].get("leak") == "exact"))
    name_a, name_b = A[common[0]]["model"], B[common[0]]["model"]
    for field, title in (("correct", "item inteiro certo (todos os campos)"), ("S", "S (estrutura)"),
                         ("C", "C (caractere ou palavra nomeada)"), ("J", "J (julgamento)")):
        sets = defaultdict(list)
        for k in common:
            if A[k].get(field) is None or B[k].get(field) is None:
                continue
            sets[A[k]["dataset"] + " " + A[k]["set"]].append(k)
            if A[k]["set"] != "T1":
                sets["Total T2–T5"].append(k)
        if not sets:
            continue
        print(f"\n**McNemar exato sobre {title}**\n")
        print(f"| Conjunto | n | só {name_a} acerta | só {name_b} acerta | p |\n| --- | --- | --- | --- | --- |")
        for name in sorted(sets, key=lambda s: (s.startswith("Total"), s)):
            ks = sets[name]
            b = sum(1 for k in ks if A[k][field] and not B[k][field])
            c = sum(1 for k in ks if not A[k][field] and B[k][field])
            note = " (n < 10: sem conclusão)" if len(ks) < 10 else ""
            print(f"| {name} | {len(ks)} | {b} | {c} | {mcnemar_exact(b, c):.3g}{note} |")


def chance_baselines(items, leak=None):
    """Linhas de base de acaso (seção 5), calculadas a partir do gabarito, nos mesmos itens da tabela principal."""
    leak = leak or {}
    lk = lambda it: leak.get(f"{it['item_id']}|{it['phrasing']}") or leak.get(it["item_id"])
    held = [it for it in items if it["set"] in ("T2", "T3", "T4", "T5")
            and not (it["set"] in ("T2", "T3") and lk(it) == "exact")]
    j_items = [it for it in held if it["task"] in ("validity", "same_op")]
    c_items = [it for it in held if it["task"] in ("generate", "template", "context", "decode")]
    labels = Counter(it["gold"]["label"] for it in j_items)
    names = Counter(X.normalize_name(it["gold"].get("name", it["gold"].get("word", ""))) for it in c_items)
    swpc_c = [it for it in c_items if it["dataset"] == "SWPC"]
    rows = {
        "Random judgment": {"J": prop(round(len(j_items) / 2), len(j_items))},
        "Majority answer": {"J": prop(labels.most_common(1)[0][1] if labels else 0, len(j_items)),
                            "C": prop(names.most_common(1)[0][1] if names else 0, len(c_items))},
        "Always \"?\"": {"C": prop(sum(1 for it in swpc_c if it["gold"]["name"] == "?"), len(swpc_c))},
    }
    eq = Equivalences()
    tpl = [it for it in held if it.get("example")]
    copy = [score_item(it, f"{it['example'][0]} = {it['example'][1]}", eq) for it in tpl]
    rows["Copy example"] = {"S": prop(sum(r["S"] for r in copy), len(copy))}
    return rows


def cmd_report(a):
    items, versions, shas = load_items(a.testset)
    cols = ["T2 SWPC", "T2 SWWC", "T3", "T4", "T5", "C", "J", "D"]
    out = [f"Conjuntos de teste: {', '.join(versions)}; " + "; ".join(f"{k} sha256 {v[:12]}" for k, v in shas.items()),
           "", "Células: S como k/n (Wilson 95%); C e J nos itens T2–T5; D = % de respostas degeneradas em todos os itens.",
           "", "| Modelo | Modo | Treino | " + " | ".join(cols) + " |", "|" + " --- |" * (len(cols) + 3)]
    leak = json.load(open(a.leakage, encoding="utf-8"))["items"] if a.leakage else {}
    base = chance_baselines(items, leak)
    best = {}
    for name, vals in base.items():
        for k, v in vals.items():
            col = {"S": "T2 SWWC"}.get(k, k) if k == "S" else k
            if col not in best or (v["pct"] or 0) > (best[col][1]["pct"] or 0):
                best[col] = (name, v)
    out.append("| Melhor linha de acaso | — | — | " + " | ".join(
        (f"{fmt(best[c][1])} ({best[c][0]})" if c in best else "—") for c in cols) + " |")
    scores = [json.load(open(p, encoding="utf-8")) for p in a.scores]
    for s in scores:
        h = s["headline"]
        cells = [fmt(h.get(c)) if c != "D" else (f"{h['D']['pct']:.1f}" if h.get("D") and h["D"]["n"] else "—")
                 for c in cols]
        out.append(f"| {s.get('model')} (seed {s.get('seed')}, T={s.get('temperature')}) | {s.get('mode')} | "
                   f"{a.train_size.get(s.get('model'), '—') if isinstance(a.train_size, dict) else '—'} | " + " | ".join(cells) + " |")
    # rodada de variância: média ± desvio das sementes com temperatura > 0
    groups = defaultdict(list)
    for s in scores:
        if (s.get("temperature") or 0) > 0:
            groups[(s.get("model"), s.get("mode"), s.get("temperature"))].append(s)
    if groups:
        out += ["", "Rodada de variância (média ± desvio de S em %, entre sementes):", "",
                "| Modelo | Modo | T | Sementes | " + " | ".join(cols[:5]) + " |", "|" + " --- |" * 9]
        for (m, mode, t), ss in groups.items():
            cells = []
            for c in cols[:5]:
                v = [s["headline"][c]["pct"] for s in ss if s["headline"].get(c) and s["headline"][c]["n"]]
                cells.append(f"{statistics.mean(v):.1f} ± {statistics.stdev(v):.1f}" if len(v) > 1 else
                             (f"{v[0]:.1f}" if v else "—"))
            out.append(f"| {m} | {mode} | {t} | {len(ss)} | " + " | ".join(cells) + " |")
    sec = [(s, s.get("secondary_tree_edit_distance") or {}) for s in scores]
    keys = sorted({k for _, d in sec for k in d})
    if keys:
        out += ["", "Métrica secundária, só para análise de erros (seção 4): distância de edição de árvore média até o "
                "gabarito, normalizada (0 = igual, 1 = nada em comum), nas respostas legíveis.", "",
                "| Modelo | " + " | ".join(keys) + " |", "|" + " --- |" * (len(keys) + 1)]
        for s, d in sec:
            out.append(f"| {s.get('model')} (seed {s.get('seed')}, T={s.get('temperature')}) | " +
                       " | ".join(f"{d[k]['mean_tree_edit_distance']:.2f} (n={d[k]['n']})" if k in d else "—" for k in keys) + " |")
    print("\n".join(out))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--testset", nargs="+", required=True)
    s.add_argument("--preds", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--code-table")
    s.add_argument("--equivalences")
    s.add_argument("--leakage", help="json do leakage_check.py (itens com vazamento saem do T2/T3 da tabela principal)")
    s.add_argument("--model")
    s.add_argument("--mode")
    s.add_argument("--seed", type=int)
    s.add_argument("--temperature", type=float)
    s.add_argument("--token-limit", type=int, default=512)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--with-leaked", action="store_true", help="incluir os itens do T2/T3 que estão nos dados de treino")
    r = sub.add_parser("report")
    r.add_argument("--testset", nargs="+", required=True)
    r.add_argument("--leakage", help="o mesmo json usado no score (as linhas de acaso usam os mesmos itens)")
    r.add_argument("--train-size", type=json.loads, default={}, help='ex.: \'{"SFT-1": "2.874 caracteres"}\'')
    r.add_argument("--scores", nargs="+", required=True)
    a = ap.parse_args(argv)
    {"score": cmd_score, "compare": cmd_compare, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
