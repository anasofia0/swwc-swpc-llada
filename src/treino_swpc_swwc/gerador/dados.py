"""Monta os dados do treino no Kaggle (braço A do monitor, com e sem espaços) e o conjunto de avaliação.

Treino: todo caractere composto fora dos 312 reservados, com a mesma pergunta do monitor; resposta "X = EXPR".
  A      EXPR como na planilha: LR/<王,月>
  A_esp  EXPR com espaço entre os símbolos: LR/ < 王 , 月 >
Avaliação: os 312 reservados e os mesmos 300 caracteres de treino do monitor, com o ouro por nível (niveis.ouro) e o
tipo provável (形声 / parcial / outros, pela pronúncia; ver sonda_papeis.py).

Uso: python dados.py --dataset swpc_dataset.parquet --heldout heldout.parquet --amostra-treino medir_pinyin_respostas.parquet
         --sonda-dir PASTA_COM_sonda_papeis.py_E_sonda_embedding.py --out dados/
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from niveis import espacar, norm, ouro

PROMPT = "请给出汉字「{c}」的SWPC-BNF结构表达式。"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--heldout", required=True)
    p.add_argument("--amostra-treino", required=True)
    p.add_argument("--sonda-dir", nargs="+", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    for d in a.sonda_dir:
        sys.path.insert(0, str(Path(d).resolve()))
    from sonda_embedding import leaves, parse
    from sonda_papeis import itens

    ds = pd.read_parquet(a.dataset)[["char", "expr"]].astype(str)
    ds["char"], ds["expr"] = ds.char.str.strip(), ds.expr.map(norm)
    ds = ds[ds.expr.str.contains("<")].drop_duplicates("char")
    held = set(pd.read_parquet(a.heldout)["char"])
    tipo = {t["char"]: t["tipo"] for t in itens(a.dataset, parse, leaves)[0]}

    tr = ds[~ds.char.isin(held)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for braco, f in (("A", lambda e: e), ("A_esp", espacar)):
        pd.DataFrame({"char": tr.char, "prompt": [PROMPT.format(c=c) for c in tr.char],
                      "answer": [f"{c} = {f(e)}" for c, e in zip(tr.char, tr.expr)]}).to_parquet(out / f"treino_{braco}.parquet", index=False)

    amostra = pd.read_parquet(a.amostra_treino)
    amostra = list(amostra.loc[amostra.split == "treino", "char"])
    expr = dict(zip(ds.char, ds.expr))
    ev = [(c, "reservado") for c in sorted(held)] + [(c, "treino") for c in amostra]
    ev = pd.DataFrame([{"char": c, "split": s, "prompt": PROMPT.format(c=c), "tipo": tipo.get(c, "indefinido"), **ouro(expr[c])}
                       for c, s in ev])
    ev.to_parquet(out / "avaliacao.parquet", index=False)
    print("treino:", len(tr), "| avaliação:", ev.split.value_counts().to_dict())
    print("exemplo A:    ", pd.read_parquet(out / "treino_A.parquet").answer.iloc[0])
    print("exemplo A_esp:", pd.read_parquet(out / "treino_A_esp.parquet").answer.iloc[0])


if __name__ == "__main__":
    main()
