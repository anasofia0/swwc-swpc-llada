import pandas as pd, numpy as np, json
from scipy.stats import fisher_exact
from transformers import AutoTokenizer
from pathlib import Path
S = str(Path(__file__).resolve().parents[1])
import sys as _s; _s.path.insert(0, f"{S}/src/codigos")
tk=AutoTokenizer.from_pretrained("GSAI-ML/LLaDA-8B-Instruct", trust_remote_code=True); print("vocab", len(tk))
nt=lambda c: len(tk.encode(c, add_special_tokens=False)) if isinstance(c,str) and len(c)==1 else np.nan
def mh(tabs):
    num=sum(a*d/(a+b+c+d) for a,b,c,d in tabs if a+b+c+d); den=sum(b*c/(a+b+c+d) for a,b,c,d in tabs if a+b+c+d)
    return num/den if den else np.inf
def analisa(nome, x, comp, ok, freq):
    x=x.copy(); x["nt"]=x[comp].map(nt); x=x.dropna(subset=["nt",ok]); x["multi"]=x.nt>=2; x["ok"]=x[ok].astype(bool)
    x["f"]=x[comp].map(freq)
    g=x.groupby("multi").agg(n=("ok","size"),acerto=("ok","mean"),freq_mediana=("f","median"))
    t=[[int((~x.multi&x.ok).sum()),int((~x.multi&~x.ok).sum())],[int((x.multi&x.ok).sum()),int((x.multi&~x.ok).sum())]]
    est=pd.qcut(x.f.rank(method="first"),3,labels=False)
    tabs=[]; por=[]
    for k,gg in x.groupby(est):
        tabs.append(((~gg.multi&gg.ok).sum(),(~gg.multi&~gg.ok).sum(),(gg.multi&gg.ok).sum(),(gg.multi&~gg.ok).sum()))
        a=gg[~gg.multi].ok; b=gg[gg.multi].ok
        por.append(f"tercil {k+1} (freq {int(gg.f.min())}–{int(gg.f.max())}): 1 ficha {a.sum()}/{len(a)}, 2+ fichas {b.sum()}/{len(b)}")
    print(f"\n### {nome}  n={len(x)}"); print(g.round(3).to_string())
    print(f"OR (1 ficha vs 2+) {fisher_exact(t)[0]:.2f} p={fisher_exact(t)[1]:.2g} | OR MH por tercil de frequência {mh(tabs):.2f}")
    for l in por: print("  ", l)
# ref: chinês, teto e reservado, 2º componente
tr=pd.read_parquet(f"{S}/src/treino_swpc_swwc/dados/treino_A.parquet").drop_duplicates("char"); txt=" ".join(tr.answer)
fr=lambda c: txt.count(c)
o=pd.read_parquet(f"{S}/resultados/treino_swpc_10ep/respostas_llada_A_esp_s0.parquet")
for sp in ["treino","reservado"]:
    analisa(f"ref (chinês, 10 ép.) {sp} — 2º comp.", o[o.split==sp], "gold_c1", "c1", fr)
    analisa(f"ref (chinês, 10 ép.) {sp} — 1º comp.", o[o.split==sp], "gold_c0", "c0", fr)
# tok: códigos (1 token cada); nº de fichas da parte em chinês original
ev=pd.read_parquet(f"{S}/src/codigos/dados_cod/avaliacao_cod.parquet")
ct=pd.read_parquet(f"{S}/src/codigos/dados_cod/corpus_tok.parquet"); txtc=" ".join(ct[ct.tarefa.isin(["expr","passo"])].answer)
for braco in ["tok","tok_h"]:
    d=pd.read_parquet(f"{S}/resultados/codigos_4ep/respostas_llada_cod_{braco}_s0.parquet")
    for sp in ["treino","reservado"]:
        x=d[(d.split==sp)&(d.tarefa=="expr")].merge(ev[ev.tarefa=="expr"][["char","split","gold_c1_zh","gold_c0_zh"]],on=["char","split"])
        frc=dict(zip(x.gold_c1_zh, [txtc.count(f"[{k}]") if isinstance(k,str) else 0 for k in x.gold_c1_]))
        frc0=dict(zip(x.gold_c0_zh, [txtc.count(f"[{k}]") if isinstance(k,str) else 0 for k in x.gold_c0_]))
        analisa(f"{braco} {sp} — 2º comp. (fichas da parte em chinês)", x, "gold_c1_zh", "c1", lambda c: frc.get(c,0))
        analisa(f"{braco} {sp} — 1º comp.", x, "gold_c0_zh", "c0", lambda c: frc0.get(c,0))
