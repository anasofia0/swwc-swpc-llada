import sys, json, re; sys.path.insert(0,".")  # ver abaixo: src/codigos
import pandas as pd, expr as E
from pathlib import Path
S = str(Path(__file__).resolve().parents[1])
import sys as _s; _s.path.insert(0, f"{S}/src/codigos")
tab=pd.read_parquet("dados_cod/tabela.parquet"); dic=pd.read_parquet("dados_cod/dicionario.parquet")
ev=pd.read_parquet("dados_cod/avaliacao_cod.parquet"); res=set(ev[ev.split=="reservado"].char)
corpus=pd.read_parquet("dados_cod/corpus_tok_h.parquet")
noc=set(corpus.char.dropna()); txt_corpus=" ".join(corpus.prompt)+" ".join(corpus.answer)
T=tab.set_index("char")
comp2cod=dic.groupby("componente").codigo.apply(list).to_dict()
L=[json.loads(l) for l in open(f"{S}/src/protocolo_tok_h/testsets/swpc_XS-BNF-test-v0.1-draft-d2.jsonl")]
base={}
for x in L: base.setdefault(x["base_id"],x)
def zh(a, comps):
    return E.txt(E.trocar(a, comps)).replace(" ","") if comps is not None else None
rows=[]
for b,x in base.items():
    c=x["target"]; g=x["gold"]
    gexpr=g.get("expr") or g.get("fix")
    folhas=re.findall(r"[^\x00-\x7f‡]", gexpr.replace("‡","")) if gexpr and gexpr!="-" else []
    sem_cod=[f for f in folhas if f not in comp2cod]
    vf=None; st=""
    if c in T.index:
        r=T.loc[c]; a=E.ler(r.expr)
        comps=list(r.componentes) if r.componentes is not None else [dic.set_index("codigo").componente.get(k) for k in E.folhas(a)]
        vf=zh(a,comps)
        st="reservado" if c in res else ("treino (no corpus)" if c in noc else "na tabela, fora do corpus")
    else:
        st="fora da VF011"
    rows.append({"item":b,"set":x["set"],"tarefa":x["task"],"alvo":c,"gold":gexpr,"VF011":vf or "",
                 "igual":(vf==gexpr.replace(" ","")) if vf and gexpr not in (None,"-") else "",
                 "situação":st,"no_texto_do_corpus":c in txt_corpus if c!="?" else "","folhas_sem_código":"".join(sem_cod)})
df=pd.DataFrame(rows); pd.set_option("display.width",250); print(df.to_string(index=False))
df.to_csv(f"{S}/analises/saida/revisao_swpc.csv",index=False)
