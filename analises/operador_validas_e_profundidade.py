"""Respostas aos itens 1 a 3 do monitor (12/12): operador só entre as respostas válidas, tabela 2×2 de profundidade prevista
contra a do gabarito, e intervalo da razão de chances do 4a. Reservados, tarefa de expressão.
Uso: python analises/operador_validas_e_profundidade.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from statsmodels.stats.contingency_tables import Table2x2

S = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(S / "src/codigos"))
import expr as E  # noqa
from treino_codigos import depois_do_igual  # noqa

RC = S / "resultados/codigos_4ep"
P = pd.read_parquet(RC / "respostas_llada_cod_tok_h_s0.parquet").drop_duplicates("char").set_index("char").prof  # profundidade (VF011)


def ler(t):
    """('lida', 1 ou 2 níveis) | ('nao_lida', None)"""
    try:
        a = E.ler(depois_do_igual(t))
        if isinstance(a, str):
            return "nao_lida", None
        return "lida", 2 if any(not isinstance(x, str) for x in a[1]) else 1
    except Exception:
        return "nao_lida", None


def tabela(g, nome):
    g = g.copy()
    g[["st", "pd"]] = g.resposta.apply(lambda t: pd.Series(ler(t)))
    g["gp"] = g.char.map(P).clip(upper=2)
    print(f"\n### {nome}: profundidade prevista × gabarito")
    print(pd.crosstab(g.gp.map({1: "gabarito 1 nível", 2: "gabarito 2+"}),
                      g.pd.map({1: "previu 1", 2: "previu 2+"}).fillna("não lida")).to_string())
    return g


print("# Operador só entre as válidas (resposta não lida: tudo errado; lida mas inválida: pontuada normalmente)")
for nome, b in [("LLaDA+SWPC-cód", "tok"), ("LLaDA+SWPC-cód-h", "tok_h"), ("LLaDA+SWPC-cód-txt", "txt")]:
    d = pd.read_parquet(RC / f"respostas_llada_cod_{b}_s0.parquet")
    g = tabela(d[(d.split == "reservado") & (d.tarefa == "expr")], nome)
    v = g[g.valida]; li = g[(g.st == "lida") & ~g.valida]; nl = g[g.st != "lida"]
    print(f"válidas {len(v)}: op {100*v.op.mean():.1f}% (majoritária LR/ nas válidas {100*(v.gold_op_=='LR/').mean():.1f}%), "
          f"1º {100*v.c0.mean():.1f}%, 2º {100*v.c1.mean():.1f}% | lidas inválidas {len(li)}: op {100*li.op.mean() if len(li) else 0:.1f}% "
          f"| não lidas {len(nl)} | op em todas {100*g.op.mean():.1f}%")
o = pd.read_parquet(S / "resultados/treino_swpc_10ep/respostas_llada_A_esp_s0.parquet")
g = tabela(o[o.split == "reservado"], "LLaDA+SWPC (chinês, 10 ép.)")
print(f"lidas {int((g.st=='lida').sum())}: op {100*g[g.st=='lida'].op.mean():.1f}%")

print("\n# 4a: razão de chances (2º componente, 1 token × 2+ tokens), IC 95%")
for rot, (a, b, c, d) in [("cód, teto (150 caracteres)", (26, 46, 8, 16)),
                          ("chinês, mesmos 150 do teto", (54, 18, 8, 18)),
                          ("chinês, teto (300)", (119, 31, 12, 31)),
                          ("chinês, reservados", (22, 150, 1, 39))]:
    t = Table2x2(np.array([[a, b], [c, d]])); lo, hi = t.oddsratio_confint()
    print(f"{rot}: 1 token {a}/{a+b}, 2+ {c}/{c+d}; OR {t.oddsratio:.2f} [{lo:.2f}, {hi:.2f}]")
