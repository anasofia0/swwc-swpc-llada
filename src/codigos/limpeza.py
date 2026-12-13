"""Limpa a planilha VF011 e monta o dicionário código -> componente.

Saídas (em --out):
- tabela.parquet: char, nivel (L1/L2), expr (canônica), codigos (folhas em ordem), componentes (da planilha, quando batem
  com as folhas), op, c0, c1, confianca, problemas
- dicionario.parquet: codigo, componente, n (ocorrências), fonte (primitivo / folha), alternativas
- limpeza.md: o que foi corrigido, descartado ou ficou ambíguo

Uso: python limpeza.py --planilha vf011.xlsx --out saida/
"""
import argparse
import collections
import re
from pathlib import Path

import pandas as pd

import expr as E

CORRECOES_OP = {"TBM/": "TMB/"}  # 1 linha; TBM não existe na gramática


def txt(x):
    return "" if pd.isna(x) else str(x)


def limpar_expr(s):
    s = re.sub(r"\s+", "", txt(s))
    for a, b in CORRECOES_OP.items():
        s = s.replace(a + "<", b + "<")
    return s


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--planilha", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_excel(a.planilha, sheet_name=0)
    log = collections.defaultdict(list)
    linhas, pares = [], collections.defaultdict(collections.Counter)
    vistos = {}
    for _, r in d.iterrows():
        ch = txt(r.Char).strip()
        if not ch:
            log["linha sem caractere"].append(f"linha {r.SourceRow}")
            continue
        bruto = txt(r.BNF_Expr)
        s = limpar_expr(bruto)
        if s != re.sub(r"\s+", "", bruto):
            log["operador corrigido (TBM/ -> TMB/)"].append(f"{ch}: {bruto}")
        try:
            arv = E.ler(s)
        except E.ErroExpr as ex:
            log["expressão ilegível (descartada)"].append(f"{ch}: {bruto} ({ex})")
            continue
        fs = E.folhas(arv)
        comps = [c.strip() for c in txt(r.ComponentChars).split("+")]
        problemas = []
        if len(comps) != len(fs) or any(not c for c in comps):
            problemas.append("componentes != folhas")
            log["componentes não batem com os códigos (expressão mantida, par fora do dicionário)"].append(
                f"{ch}: {E.canon(arv)} | {txt(r.ComponentChars)}")
            comps_ok = None
        else:
            comps_ok = comps
            for c, k in zip(fs, comps):
                pares[c][k] += 1
        nivel = "L1" if txt(r.Level).startswith("L1") else "L2"
        if nivel == "L1":
            if not isinstance(arv, str):
                log["primitivo com expressão composta"].append(f"{ch}: {bruto}")
            else:
                pares[arv][ch] += 1000  # o próprio primitivo é a melhor fonte do nome do código
        if ch in vistos:
            if vistos[ch] != E.canon(arv):
                log["caractere repetido com expressões diferentes (fica a 1ª)"].append(f"{ch}: {vistos[ch]} | {E.canon(arv)}")
            continue
        vistos[ch] = E.canon(arv)
        op, c0, c1 = E.raiz(arv)
        linhas.append({"char": ch, "nivel": nivel, "expr": E.canon(arv), "codigos": fs, "componentes": comps_ok,
                       "op": op if nivel == "L2" else None, "c0": c0, "c1": c1, "confianca": txt(r.Confidence),
                       "problemas": ";".join(problemas)})
    tab = pd.DataFrame(linhas)
    usados = collections.Counter(c for fs in tab.codigos for c in fs)
    dic = []
    for c in sorted(set(usados) | set(pares)):
        cont = pares.get(c, collections.Counter())
        if cont:
            comp, n = cont.most_common(1)[0]
            alt = {k: v for k, v in cont.items() if k != comp}
            fonte = "primitivo" if n >= 1000 else "folha"
        else:
            comp, alt, fonte = None, {}, "sem nome"
        if alt and fonte == "folha":
            log["código com mais de um componente (fica o mais frequente)"].append(f"{c}: {comp} ({cont[comp]}) vs {alt}")
        if comp is None:
            log["código sem componente conhecido"].append(c)
        dic.append({"codigo": c, "componente": comp, "n": usados.get(c, 0), "fonte": fonte,
                    "alternativas": ", ".join(f"{k}:{v % 1000}" for k, v in alt.items())})
    dic = pd.DataFrame(dic)
    tab.to_parquet(out / "tabela.parquet", index=False)
    dic.to_parquet(out / "dicionario.parquet", index=False)
    md = ["# Limpeza da planilha VF011", "",
          f"- linhas lidas: {len(d)}; caracteres na tabela: {len(tab)} (L1 {int((tab.nivel == 'L1').sum())}, "
          f"L2 {int((tab.nivel == 'L2').sum())})",
          f"- códigos: {len(dic)} ({int((dic.fonte == 'primitivo').sum())} com primitivo próprio, "
          f"{int((dic.fonte == 'folha').sum())} nomeados pelas folhas, {int((dic.fonte == 'sem nome').sum())} sem nome)",
          "- sufixos: ↑ = forma tradicional (Lg↑ = 車), ↓ = forma de cima (Tp↓ = ⺮), _n = macro (Cc_4 = 叕); "
          "cada um é um código próprio.", ""]
    for k, v in log.items():
        md += [f"## {k} ({len(v)})", ""] + [f"- {x}" for x in v] + [""]
    (out / "limpeza.md").write_text("\n".join(md))
    print("\n".join(md[:6]))
    for k, v in log.items():
        print(f"  {k}: {len(v)}")
    return tab, dic


if __name__ == "__main__":
    main()
