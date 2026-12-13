import pandas as pd, numpy as np
from scipy.stats import fisher_exact
from pathlib import Path
S = str(Path(__file__).resolve().parents[1])
import sys as _s; _s.path.insert(0, f"{S}/src/codigos")
p=pd.read_csv(f"{S}/resultados/sonda_papeis_llada/llada-8b-instruct/predicoes_reservados.csv")
tr=pd.read_parquet(f"{S}/src/treino_swpc_swwc/dados/treino_A.parquet").drop_duplicates("char")
txt=" ".join(tr.answer)
freq=lambda c: txt.count(c) if isinstance(c,str) and c else np.nan
o=pd.read_parquet(f"{S}/resultados/treino_swpc_10ep/respostas_llada_A_esp_s0.parquet"); o=o[o.split=="reservado"]
R={"ref":o}
for n in ["tok","tok_h"]:
    d=pd.read_parquet(f"{S}/resultados/codigos_4ep/respostas_llada_cod_{n}_s0.parquet"); R[n]=d[(d.split=="reservado")&(d.tarefa=="expr")]
def mh(tabs):
    num=sum(a*d/(a+b+c+d) for a,b,c,d in tabs if a+b+c+d); den=sum(b*c/(a+b+c+d) for a,b,c,d in tabs if a+b+c+d)
    return num/den if den else np.inf
linhas=[]
for m,ft in R.items():
    for sd,aj,ouro in [("op_ok","op","op_ouro"),("c0_ok","c0","c0_ouro"),("c1_ok","c1","c1_ouro"),("sem_ok","sem","sem_ouro"),("fon_ok","fon","fon_ouro")]:
        if aj not in ft: continue
        x=p.merge(ft[["char",aj]].rename(columns={aj:"aj"}),on="char").dropna(subset=["aj",sd])
        s=x[sd].astype(bool).values; a=x.aj.astype(bool).values
        t=[[int((s&a).sum()),int((s&~a).sum())],[int((~s&a).sum()),int((~s&~a).sum())]]
        OR,pv=fisher_exact(t)
        # estratos: op -> o próprio operador ouro; componentes -> tercis de frequência no treino antigo
        if aj=="op": est=x[ouro].where(x[ouro].isin(["LR/","TB/"]),"outro")
        else: est=pd.qcut(x[ouro].map(freq).rank(method="first"),3,labels=["rara","média","frequente"])
        tabs=[]
        for _,g in x.groupby(est,observed=True):
            ss=g[sd].astype(bool).values; aa=g.aj.astype(bool).values
            tabs.append(((ss&aa).sum(),(ss&~aa).sum(),(~ss&aa).sum(),(~ss&~aa).sum()))
        linhas.append({"modelo":m,"nível":aj,"n":len(x),"sonda certa→ajuste certo":f"{t[0][0]}/{sum(t[0])} ({100*t[0][0]/max(1,sum(t[0])):.1f}%)",
            "sonda errada→ajuste certo":f"{t[1][0]}/{sum(t[1])} ({100*t[1][0]/max(1,sum(t[1])):.1f}%)","OR":round(OR,2),"p Fisher":round(pv,4),"OR MH estratificado":round(mh(tabs),2)})
df=pd.DataFrame(linhas); print(df.to_string(index=False)); df.to_csv(f"{S}/analises/saida/monitor_2x2.csv",index=False)
