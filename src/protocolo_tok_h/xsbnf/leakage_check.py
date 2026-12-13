"""Verificação de vazamento do protocolo XS-BNF v0.1 (seção 2), para um conjunto de dados de treino.

  1. exato: o caractere ou a palavra do item aparece nos dados de treino -> sai do T2/T3 na tabela principal
     (no T4/T5 só é marcado);
  2. sobreposição de prompt: o prompt do teste compartilha 13 tokens seguidos com um prompt de treino -> marcado
     (token = um ideograma, uma palavra latina ou um sinal);
  3. família (SWPC): o item é uma repetição de um único componente (森, 犇...) e o treino tem outra repetição do mesmo
     componente com a mesma forma -> "family-seen", relatado à parte.

Dados de treino (quantos quiser, somados):
  --swpc-base  planilha SWPC (Sheet1; usa Char e BNF_Expr_Componentes, ou BNF_Expr) ou TSV caractere<TAB>expressão
  --swwc-base  planilha SWWC 3000 (primeira aba; usa as colunas 词语 e SWWC-BNF)
  --train-jsonl  dados de SFT (linhas com split == "train": itens e prompts)

Saídas: <out>.json (lido pelo xsbnf_score.py --leakage) e <out>.md (o leakage_report.md da entrega).

uso: python leakage_check.py --testset testsets/*.jsonl --swpc-base swpc.xlsx --swwc-base swwc.xlsx \
         [--train-jsonl sft0_swpc_17112026_chars.jsonl] --name "SFT-1 (SWPC)" --out leakage_sft1
"""
import argparse
import json
import re
from collections import Counter, defaultdict

import xsbnf_expr as X

N_GRAM = 13


def tokens(text):
    return re.findall(r"[㐀-鿿\U00020000-\U0003ffff]|[A-Za-z0-9]+|[^\sA-Za-z0-9㐀-鿿]", text)


def ngrams(toks, n=N_GRAM):
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def read_swpc(path):
    """{caractere: expressão}"""
    out = {}
    if path.endswith((".tsv", ".txt")):
        for line in open(path, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                out[p[0]] = p[1]
        return out
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True)["Sheet1"]
    rows = ws.iter_rows(values_only=True)
    head = [str(h) for h in next(rows)]
    ci = head.index("Char")
    ei = head.index("BNF_Expr_Componentes") if "BNF_Expr_Componentes" in head else head.index("BNF_Expr")
    for r in rows:
        if r[ci]:
            out[str(r[ci]).strip()] = str(r[ei] or "")
    return out


def read_swwc(path):
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    rows = ws.iter_rows(values_only=True)
    head = [str(h) for h in next(rows)]
    wi = head.index("词语")
    ei = next(i for i, h in enumerate(head) if h.startswith("SWWC-BNF"))
    return {str(r[wi]).strip(): str(r[ei] or "") for r in rows if r[wi]}


def targets(it):
    g = it["gold"]
    if it["task"] == "same_op":
        return list(g["words"])
    out = [it.get("target")]
    if g.get("name") not in (None, "?"):
        out.append(g["name"])
    if g.get("word"):
        out.append(g["word"])
    return [t for t in dict.fromkeys(out) if t]


def repetition(expr):
    """(forma, componente) se a expressão repete um único componente; senão None."""
    try:
        node = X.parse(X.normalize_expr(expr))
    except X.ParseError:
        return None
    lv = X.leaves(node)
    return (X.shape(node), lv[0]) if len(lv) >= 2 and len(set(lv)) == 1 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testset", nargs="+", required=True)
    ap.add_argument("--swpc-base")
    ap.add_argument("--swwc-base")
    ap.add_argument("--train-jsonl", nargs="*", default=[])
    ap.add_argument("--name", required=True, help="o modelo ou os dados de treino a que este relatório se refere")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    items = [json.loads(l) for p in a.testset for l in open(p, encoding="utf-8") if l.strip()]
    train_items, train_exprs, train_prompts, sources = set(), {}, [], []
    if a.swpc_base:
        d = read_swpc(a.swpc_base)
        train_items |= set(d)
        train_exprs.update(d)
        sources.append(f"SWPC: {len(d)} caracteres ({a.swpc_base.split('/')[-1]})")
    if a.swwc_base:
        d = read_swwc(a.swwc_base)
        train_items |= set(d)
        sources.append(f"SWWC: {len(d)} palavras ({a.swwc_base.split('/')[-1]})")
    for p in a.train_jsonl:
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        rows = [r for r in rows if r.get("split", "train") == "train"]
        train_items |= {r["item"] for r in rows if r.get("item")}
        train_prompts += [r["prompt"] for r in rows if r.get("prompt")]
        sources.append(f"SFT: {len({r.get('item') for r in rows})} itens, {len(rows)} exemplos ({p.split('/')[-1]})")
    train_grams = set()
    for pr in train_prompts:
        train_grams |= ngrams(tokens(pr))
    families = defaultdict(set)
    for ch, e in train_exprs.items():
        rep = repetition(e)
        if rep:
            families[rep].add(ch)

    flags, detail = {}, []
    for it in items:
        tg = targets(it)
        hits = [t for t in tg if t in train_items]
        cat, why = None, ""
        if hits:
            cat, why = "exact", "nos dados de treino: " + ", ".join(hits)
        elif it["dataset"] == "SWPC" and "expr" in it["gold"]:
            rep = repetition(it["gold"]["expr"])
            others = families.get(rep, set()) - set(tg) if rep else set()
            if others:
                cat, why = "family", f"mesma repetição de {rep[1]} no treino: {''.join(sorted(others))}"
        if cat:
            flags[it["item_id"]] = cat
        if not cat and train_grams and ngrams(tokens(it["prompt"])) & train_grams:
            cat, why = "prompt", f"{N_GRAM} tokens em comum com um prompt de treino"
            flags[f"{it['item_id']}|{it['phrasing']}"] = cat
        if cat:
            detail.append((it["dataset"], it["set"], it["base_id"], it["phrasing"], "/".join(tg), cat, why))

    counts = defaultdict(Counter)
    for it in items:
        cat = flags.get(f"{it['item_id']}|{it['phrasing']}") or flags.get(it["item_id"])
        key = f"{it['dataset']} {it['set']}"
        if cat == "exact" and it["set"] in ("T2", "T3"):
            counts[key]["retirados (exato)"] += 1
        elif cat:
            counts[key][f"marcados ({cat})"] += 1
        else:
            counts[key]["mantidos"] += 1
    json.dump({"name": a.name, "sources": sources, "items": flags,
               "counts": {k: dict(v) for k, v in counts.items()}},
              open(a.out + ".json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    cols = ["retirados (exato)", "marcados (exact)", "marcados (family)", "marcados (prompt)", "mantidos"]
    md = [f"# Relatório de vazamento — {a.name}", "", "Dados de treino comparados:", ""]
    md += [f"- {s}" for s in sources] + ["", "Itens contados por formulação. Os retirados saem do T2/T3 da tabela "
                                         "principal e aparecem numa linha à parte; os marcados ficam e são relatados.",
                                         "", "| Conjunto | " + " | ".join(cols) + " |", "|" + " --- |" * (len(cols) + 1)]
    for key in sorted(counts):
        md.append(f"| {key} | " + " | ".join(str(counts[key].get(c, 0)) for c in cols) + " |")
    md += ["", "## Itens", "", "| Conjunto | Item | Formulação | Alvo | Tipo | Motivo |", "| --- | --- | --- | --- | --- | --- |"]
    seen = set()
    for ds, st, bid, ph, tg, cat, why in detail:
        key = (ds, bid, cat) if cat != "prompt" else (ds, bid, ph)
        if key in seen:
            continue
        seen.add(key)
        md.append(f"| {ds} {st} | {bid} | {ph if cat == 'prompt' else 'todas'} | {tg} | {cat} | {why} |")
    open(a.out + ".md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md[:12 + len(counts)]))


if __name__ == "__main__":
    main()
