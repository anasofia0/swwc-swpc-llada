"""Teste 2: o modelo só acerta quando a família do caractere aparece no treino?

Para cada caractere reservado, conta quantos caracteres do treino têm o mesmo 1º componente (radical, na posição) e o
mesmo 2º componente, e cruza com o acerto do modelo ajustado (respostas da avaliação interna) e da sonda na embedding.
Também compara a frequência no treino dos componentes previstos com a dos componentes certos, nos erros.
Só CPU.

Uso: python t2_familia.py --dados dados/ --respostas respostas_llada_A_esp_s0.parquet
                          [--sonda predicoes_reservados.csv] --out resultados/t2
"""
import argparse
import json
import warnings
from collections import Counter
from pathlib import Path

import pandas as pd

from comum import carregar_dados, pct, vazio
from niveis import raiz

warnings.filterwarnings("ignore", category=FutureWarning)

FAIXAS = [(0, 0, "0"), (1, 2, "1–2"), (3, 9, "3–9"), (10, 10 ** 9, "10+")]


def faixa(n):
    return next(r for a, b, r in FAIXAS if a <= n <= b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dados", required=True)
    p.add_argument("--respostas", required=True)
    p.add_argument("--sonda", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, res, teto = carregar_dados(a.dados)
    c0_tr = Counter(x for x in tr.gold_c0 if not vazio(x))
    c1_tr = Counter(x for x in tr.gold_c1 if not vazio(x))
    folhas_tr = Counter()
    for e in tr.gold:
        folhas_tr.update(set(__import__("re").findall(r"[^\s<>,/‡A-Z\[\]]", e)))

    resp = pd.read_parquet(a.respostas)
    linhas = []
    for nome, df in (("reservado", resp[resp.split == "reservado"]), ("teto", resp[resp.split == "treino"])):
        for r in df.itertuples():
            proprio = nome == "teto"  # no teto, o próprio caractere está no treino: não conta como família
            n0 = c0_tr.get(r.gold_c0, 0) - (proprio and not vazio(r.gold_c0)) if not vazio(r.gold_c0) else None
            n1 = c1_tr.get(r.gold_c1, 0) - (proprio and not vazio(r.gold_c1)) if not vazio(r.gold_c1) else None
            pr = raiz(r.pred_expr) if r.pred_expr else None
            linhas.append({"conjunto": nome, "char": r.char, "tipo": r.tipo, "gold": r.gold, "resposta": r.pred_expr,
                           "gold_c0": r.gold_c0, "gold_c1": r.gold_c1, "n_c0_treino": n0, "n_c1_treino": n1,
                           "c1_folha_no_treino": None if vazio(r.gold_c1) else folhas_tr.get(r.gold_c1, 0) > 0,
                           "pred_c0": pr and pr["c0"], "pred_c1": pr and pr["c1"],
                           "freq_pred_c1": c1_tr.get(pr["c1"], 0) if pr and pr["c1"] else None,
                           "freq_gold_c1": c1_tr.get(r.gold_c1, 0) if not vazio(r.gold_c1) else None,
                           "exato": bool(r.exato), "c0": r.c0, "c1": r.c1})
    d = pd.DataFrame(linhas)
    d.to_csv(out / "t2_por_caractere.csv", index=False)

    md = ["# Teste 2: acerto conforme a família do caractere aparece no treino\n",
          "Contagem = quantos caracteres do treino têm o mesmo componente na mesma posição da raiz (no teto, sem contar o "
          "próprio caractere). Células: acertos/itens (% [IC Wilson 95%]).\n"]
    resumo = {}
    for alvo, col in (("1º componente (c0)", "c0"), ("2º componente (c1)", "c1")):
        md.append(f"## {alvo}\n")
        md.append("| Caracteres do treino com o mesmo componente | Reservado: modelo ajustado | Teto: modelo ajustado |")
        md.append("|---|---|---|")
        for _, _, rot in FAIXAS:
            cel = []
            for conj in ("reservado", "teto"):
                x = d[(d.conjunto == conj) & d[f"n_{col}_treino"].notna()]
                x = x[x[f"n_{col}_treino"].astype(int).map(faixa) == rot]
                k = int(x[col].fillna(False).astype(bool).sum())
                cel.append(pct(k, len(x)))
                resumo[f"{conj}_{col}_{rot}"] = [k, len(x)]
            md.append(f"| {rot} | {cel[0]} | {cel[1]} |")
        md.append("")

    # exato no reservado conforme os dois componentes têm família
    x = d[(d.conjunto == "reservado") & d.n_c0_treino.notna() & d.n_c1_treino.notna()]
    md.append("## Expressão exata no reservado (raízes com dois componentes simples)\n")
    md.append("| Família no treino | Exato |")
    md.append("|---|---|")
    for rot, m in (("2º componente sem família (0)", x.n_c1_treino == 0),
                   ("2º componente com 1–2", x.n_c1_treino.between(1, 2)),
                   ("2º componente com 3+", x.n_c1_treino >= 3)):
        md.append(f"| {rot} | {pct(int(x[m].exato.sum()), int(m.sum()))} |")
    md.append("")

    # nos erros do c1, o modelo prevê componentes mais frequentes que o certo?
    e = d[(d.conjunto == "reservado") & (d.c1 == False) & d.freq_pred_c1.notna()]
    if len(e):
        mais = int((e.freq_pred_c1 > e.freq_gold_c1).sum())
        md.append("## Nos erros do 2º componente (reservado)\n")
        md.append(f"- Respostas com um 2º componente legível e errado: {len(e)}.")
        md.append(f"- O componente previsto é mais frequente no treino que o certo em {pct(mais, len(e))}.")
        md.append(f"- Mediana da frequência no treino: previsto {e.freq_pred_c1.median():.0f}, certo {e.freq_gold_c1.median():.0f}.")
        sem_fam = d[(d.conjunto == "reservado") & (d.c1_folha_no_treino == False)]
        md.append(f"- Reservados cujo 2º componente nunca aparece como folha no treino: {len(sem_fam)}; acertos: "
                  f"{int(sem_fam.c1.fillna(False).astype(bool).sum())} (o modelo só pode escrever componentes que viu).\n")
        resumo["erros_c1_pred_mais_freq"] = [mais, len(e)]

    if a.sonda and Path(a.sonda).exists():
        s = pd.read_csv(a.sonda)
        s = s.merge(d[d.conjunto == "reservado"][["char", "n_c0_treino", "n_c1_treino"]], on="char")
        md.append("## A mesma análise para a sonda na embedding (sem ajuste fino)\n")
        md.append("| Caracteres do treino com o mesmo componente | Sonda: c0 | Sonda: c1 |")
        md.append("|---|---|---|")
        for _, _, rot in FAIXAS:
            cel = []
            for col in ("c0", "c1"):
                y = s[s[f"n_{col}_treino"].notna()]
                y = y[y[f"n_{col}_treino"].astype(int).map(faixa) == rot]
                y = y[y[f"{col}_ok"].notna()]
                cel.append(pct(int(y[f"{col}_ok"].astype(bool).sum()), len(y)))
            md.append(f"| {rot} | {cel[0]} | {cel[1]} |")
        md.append("\nUma sonda linear só prevê classes vistas no treino: com família 0 o acerto é 0 por construção.\n")

    md.append("## Como ler\n")
    md.append("- Se o acerto sobe com o tamanho da família e é ~0 sem família, o ajuste fino ensina associações dentro de "
              "séries vistas (analogia), não a decompor um glifo novo.")
    md.append("- Se o acerto for parecido em todas as faixas, a família não explica o resultado.\n")
    (out / "t2_familia.md").write_text("\n".join(md), encoding="utf-8")
    (out / "t2_resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
