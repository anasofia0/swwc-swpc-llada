"""Dados do braço SWWC (palavras), com a mesma receita do braço A do SWPC.

Treino: as palavras da planilha SWWC 3000 v2.2 com expressão de estrutura (fora as 850 de um caractere, `<Char>`), com a
pergunta "请给出词语「X」的SWWC-BNF结构表达式。" e a resposta "X = EXPR". Saem do treino:
  - toda palavra que aparece em algum item do conjunto SWWC do protocolo XS-BNF (alvos, pares, decodificação, molde, contexto),
    para o protocolo continuar sem vazamento;
  - 300 palavras sorteadas (semente 0), que formam o "reservado" da avaliação por nível.
Avaliação (avaliacao_W.parquet): os 300 reservados e 300 palavras do treino, com o ouro por nível (exato, operador do topo,
1º e 2º componente). Semântico/fonético não se aplicam a palavras (ficam vazios).

  W      EXPR como na planilha: VO/<跳,舞>
  W_esp  com espaço entre os símbolos: VO/ < 跳 , 舞 >

Uso: python dados_swwc.py --swwc swwc.parquet --testset swwc_XS-BNF-test-v0.1-draft-d2.jsonl --out dados/
"""
import argparse
import ast
import json
import re
from pathlib import Path

import pandas as pd

from niveis import espacar, norm, ouro

PROMPT = "请给出词语「{w}」的SWWC-BNF结构表达式。"
HAN = re.compile(r"[㐀-鿿\U00020000-\U0002ffff]{2,}")


def palavras_do_teste(path):
    """Toda sequência de 2+ ideogramas nos gabaritos e alvos dos itens (não nos prompts de sistema)."""
    out = set()
    for l in open(path, encoding="utf-8"):
        it = json.loads(l)
        g = it.get("gold")
        if isinstance(g, str):
            try:
                g = ast.literal_eval(g)
            except (ValueError, SyntaxError):
                pass
        for campo in (it.get("target"), json.dumps(g, ensure_ascii=False)):
            if campo:
                out |= set(HAN.findall(str(campo)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--swwc", required=True)
    p.add_argument("--testset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--reservados", type=int, default=300)
    a = p.parse_args()

    d = pd.read_parquet(a.swwc)
    d = pd.DataFrame({"w": d["词语"].astype(str).str.strip(), "expr": [norm(str(x)) for x in d["SWWC-BNF(v2.2)"]]})
    d = d[d.expr.str.contains("<") & (d.expr != "<Char>") & (d.w.str.len() >= 2)].drop_duplicates("w")
    teste = palavras_do_teste(a.testset)
    fora = d[d.w.isin(teste)]
    d = d[~d.w.isin(teste)]
    res = d.sample(a.reservados, random_state=0)
    tr = d.drop(res.index)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for braco, f in (("W", lambda e: e), ("W_esp", espacar)):
        pd.DataFrame({"char": tr.w, "prompt": [PROMPT.format(w=w) for w in tr.w],
                      "answer": [f"{w} = {f(e)}" for w, e in zip(tr.w, tr.expr)]}).to_parquet(out / f"treino_{braco}.parquet", index=False)
    amostra = tr.sample(min(300, len(tr)), random_state=1)
    ev = []
    for split, df in (("reservado", res), ("treino", amostra)):
        for w, e in zip(df.w, df.expr):
            g = ouro(e)
            g["gold_sem"] = g["gold_fon"] = None  # papel semântico/fonético é do SWPC
            ev.append({"char": w, "split": split, "prompt": PROMPT.format(w=w), "tipo": "palavra", **g})
    pd.DataFrame(ev).to_parquet(out / "avaliacao_W.parquet", index=False)
    (out / "swwc_fora_do_treino.txt").write_text(
        "Palavras da planilha tiradas do treino por aparecerem no conjunto SWWC do protocolo:\n"
        + " ".join(sorted(fora.w)) + "\n", encoding="utf-8")
    print(f"treino: {len(tr)} | reservados: {len(res)} | tiradas por estarem no protocolo: {len(fora)} ({' '.join(sorted(fora.w))})")
    print("exemplo W:    ", pd.read_parquet(out / "treino_W.parquet").answer.iloc[0])
    print("exemplo W_esp:", pd.read_parquet(out / "treino_W_esp.parquet").answer.iloc[0])


if __name__ == "__main__":
    main()
