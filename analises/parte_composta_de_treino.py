import sys; from pathlib import Path as _P; sys.path.insert(0, str(_P(__file__).resolve().parents[1] / "src/codigos"))
import pandas as pd, numpy as np
from scipy.stats import binomtest, fisher_exact
import expr as E, corpus as C
from pathlib import Path
S = str(Path(__file__).resolve().parents[1])
import sys as _s; _s.path.insert(0, f"{S}/src/codigos")
tab=pd.read_parquet(f"{S}/src/codigos/dados_cod/tabela.parquet"); ev=pd.read_parquet(f"{S}/src/codigos/dados_cod/avaliacao_cod.parquet")
res=set(ev[ev.split=="reservado"].char)
nomes=C.nomes_sub(tab,res)
nomes_canon={E.canon(E.ler(x)):c for x,c in nomes.items()}
def grupo(x):
    a=E.ler(x)
    if C.profundidade(a)<=1: return "1 nível"
    filhos=[f for f in a[1] if not isinstance(f,str)]
    return "2+, parte composta = caractere de treino" if all(E.canon(f) in nomes_canon for f in filhos) else "2+, parte composta sem caractere"
g=dict(zip(tab.char,[grupo(x) for x in tab.expr]))
print(pd.Series([g[c] for c in res if c in g]).value_counts())
rows=[]
for br in ["tok","tok_h"]:
    d=pd.read_parquet(f"{S}/resultados/codigos_4ep/respostas_llada_cod_{br}_s0.parquet")
    d=d[d.split=="reservado"]
    for t in ["expr","passo","hier"]:
        x=d[d.tarefa==t].copy()
        if not len(x): continue
        x["g"]=x.char.map(g)
        for k,gg in x.groupby("g"):
            rows.append({"braço":br,"tarefa":t,"grupo":k,"n":len(gg),**{m:f"{100*gg[m].astype(float).mean():.1f}" for m in ["exato","op","c0","c1","aninha"] if m in gg}})
print(pd.DataFrame(rows).to_string(index=False))
# McNemar exato: ref (10 ép.) vs tok (4 ép.), reservados, exato
o=pd.read_parquet(f"{S}/resultados/treino_swpc_10ep/respostas_llada_A_esp_s0.parquet"); o=o[o.split=="reservado"][["char","exato"]]
for br in ["tok","tok_h"]:
    d=pd.read_parquet(f"{S}/resultados/codigos_4ep/respostas_llada_cod_{br}_s0.parquet"); d=d[(d.split=="reservado")&(d.tarefa=="expr")][["char","exato"]]
    m=o.merge(d,on="char",suffixes=("_ref","_cod")); a=m.exato_ref.astype(bool); b=m.exato_cod.astype(bool)
    so_ref=int((a&~b).sum()); so_cod=int((~a&b).sum())
    print(f"McNemar ref vs {br}: n={len(m)} ref {a.sum()} / {br} {b.sum()} | ambos {int((a&b).sum())}, só ref {so_ref}, só {br} {so_cod} | p exato = {binomtest(so_ref, so_ref+so_cod).pvalue:.3f}")
# 0/121 vs 94/179 (ref teto por profundidade)
o=pd.read_parquet(f"{S}/resultados/treino_swpc_10ep/respostas_llada_A_esp_s0.parquet")
d=pd.read_parquet(f"{S}/resultados/codigos_4ep/respostas_llada_cod_tok_h_s0.parquet"); d=d[(d.split=="reservado")&(d.tarefa=="hier")].copy()
d["g"]=d.char.map(g)
e=ev[(ev.split=="reservado")&(ev.tarefa=="hier")].set_index("char").gold_hier1_tok
d["ouro1"]=d.char.map(e)
d["linha1"]=d.resposta.str.split("\n").str[0]
def nome_ok(r):
    a=E.ler(tab.set_index("char").expr[r.char]); ns=[nomes_canon.get(E.canon(f)) for f in a[1] if not isinstance(f,str)]
    ns=[n for n in ns if n]; return all(n in r.linha1 for n in ns) if ns else np.nan
d["nome_ok"]=d.apply(nome_ok,axis=1)
print(d.groupby("g").agg(n=("char","size"),nivel1_ok=("nivel1_ok","mean"),nome_da_parte_na_linha1=("nome_ok","mean")).round(3))
print(d[d.g.str.contains("treino")][["char","ouro1","linha1"]].head(12).to_string())
