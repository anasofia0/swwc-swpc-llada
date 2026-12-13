"""Investigação breve: caractere -> token -> embedding no LLaDA-8B-Instruct, e o caminho contrário (embedding -> ff_out -> token).
Só CPU. Antes: python analises/tokenizador/baixar.py (tokenizer.json, wte, ff_out e ln_f em analises/tokenizador/cache).
"""
import json, sys, random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd
from tokenizers import Tokenizer
from pypinyin import lazy_pinyin

S = Path(__file__).resolve().parents[2]  # raiz do repositório
C = Path(__file__).resolve().parent / "cache"  # criado por baixar.py
sys.path.insert(0, str(S / "src/sonda_papeis"))
from sonda_embedding import parse  # noqa

OUT = S / "resultados/tokenizador"; OUT.mkdir(parents=True, exist_ok=True)
R = {}
tok = Tokenizer.from_file(str(C / "tokenizer.json"))
enc = lambda s: tok.encode(s, add_special_tokens=False).ids


def bf16(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


wte = bf16(np.load(C / "wte_bf16u16.npy"))
head = bf16(np.load(C / "ff_out_bf16u16.npy"))
lnf = bf16(np.load(C / "ln_f_bf16u16.npy"))
print("wte", wte.shape, "head", head.shape)

# ---------- dados ----------
ds = pd.read_parquet(S / "src/sonda_papeis/swpc_dataset.parquet")
held = set(pd.read_parquet(S / "dados/reservados_312.parquet").char)
its = []
for ch, ex in zip(ds.char, ds.expr):
    try:
        t = parse(ex)
    except Exception:
        continue
    if isinstance(t, str):
        continue
    op, kids = t
    d = {"char": ch, "res": ch in held, "op": op, "kids": kids,
         "c0": kids[0] if isinstance(kids[0], str) else None,
         "c1": kids[1] if len(kids) > 1 and isinstance(kids[1], str) else None, "sem": None, "fon": None}
    if len(kids) == 2 and op[-1] in "/‡":
        i = 0 if op[-1] == "/" else 1
        d["sem"] = kids[i] if isinstance(kids[i], str) else None
        d["fon"] = kids[1 - i] if isinstance(kids[1 - i], str) else None
    its.append(d)
df = pd.DataFrame(its)


def folhas(n):
    return [n] if isinstance(n, str) else [x for k in n[1] for x in folhas(k)]


df["folhas"] = [folhas((o, k)) for o, k in zip(df.op, df.kids)]
leaf_set = sorted({x for L in df.folhas for x in L if len(x) == 1})
print("itens", len(df), "reservados", df.res.sum(), "folhas distintas (1 char)", len(leaf_set))

# ---------- A. ida: caractere -> token ----------
def ntok(c):
    return len(enc(c))


A = {}
for nome, chars in [("compostos_treino", df[~df.res].char), ("compostos_reservados", df[df.res].char), ("folhas", pd.Series(leaf_set)),
                    ("sem", df["sem"].dropna().drop_duplicates()), ("fon", df.fon.dropna().drop_duplicates())]:
    n = chars.map(ntok)
    A[nome] = {"n": int(len(n)), "1_token": int((n == 1).sum()), "pct_1": round(100 * (n == 1).mean(), 1),
               "dist_pecas": {int(k): int(v) for k, v in n.value_counts().sort_index().items()}}
R["A1_cobertura"] = A

# A2: o mesmo caractere vira o mesmo token no contexto do prompt e da resposta?
P = "请给出汉字「{c}」的SWPC-BNF结构表达式。"
def pecas(s):
    e = tok.encode(s, add_special_tokens=False)
    return [(tok.id_to_token(i), i, o) for i, o in zip(e.ids, e.offsets)]

alone = {c: enc(c) for c in set(df.char) | set(leaf_set)}
def igual_no_contexto(texto, c, start):
    """Os tokens que cobrem [start, start+len(c)) são exatamente os do caractere isolado?"""
    e = tok.encode(texto, add_special_tokens=False)
    cob = [i for i, (a, b) in zip(e.ids, e.offsets) if a < start + len(c) and b > start]
    lim = [(a, b) for (a, b) in e.offsets if a < start + len(c) and b > start]
    limpo = lim and lim[0][0] == start and lim[-1][1] == start + len(c)
    return cob == alone[c], limpo, cob

r_prompt = Counter(); ex_prompt = []
for c in df.char:
    txt = P.format(c=c); st = txt.index("「") + 1
    same, limpo, cob = igual_no_contexto(txt, c, st)
    r_prompt[("mesmo_id" if same else ("fronteira_ok_id_diferente" if limpo else "fundido_com_vizinho"))] += 1
    if not same and len(ex_prompt) < 8:
        ex_prompt.append({"char": c, "isolado": [tok.id_to_token(i) for i in alone[c]], "no_prompt": [tok.id_to_token(i) for i in cob]})
# resposta no formato do treino antigo: "X = LR/ < a , b >" (folhas precedidas de espaço)
r_resp = Counter(); ex_resp = []; leaf_ctx_ids = defaultdict(set)
for c, L in zip(df.char, df.folhas):
    for x in set(L):
        if len(x) != 1:
            continue
        txt = f"{c} = LR/ < {x} , 口 >"; st = txt.index("< ") + 2
        same, limpo, cob = igual_no_contexto(txt, x, st)
        # com o espaço incluído no token?
        e = tok.encode(txt, add_special_tokens=False)
        leaf_ctx_ids[x].add(tuple(cob))
        k = "mesmo_id" if same else ("espaco_colado" if not limpo else "id_diferente")
        r_resp[k] += 1
        if not same and len(ex_resp) < 8:
            ex_resp.append({"folha": x, "isolado": [tok.id_to_token(i) for i in alone[x]], "na_resposta": [tok.id_to_token(i) for i in cob]})
# formato compacto VF011/protocolo: "LR/<a,b>"
r_comp = Counter()
for L in df.folhas:
    for x in set(L):
        if len(x) != 1:
            continue
        txt = f"LR/<{x},口>"; st = 4
        same, limpo, _ = igual_no_contexto(txt, x, st)
        r_comp["mesmo_id" if same else ("fundido" if not limpo else "id_diferente")] += 1
R["A2_contexto"] = {"prompt": dict(r_prompt), "exemplos_prompt": ex_prompt,
                    "resposta_com_espacos": dict(r_resp), "exemplos_resposta": ex_resp,
                    "resposta_compacta": dict(r_comp)}
# a mesma expressão nos dois formatos: quantos tokens
R["A2_tamanho"] = {
    "com_espacos_mediana": float(np.median([len(enc(f"{c} = " + ex.replace("<", " < ").replace(",", " , ").replace(">", " > "))) for c, ex in zip(ds.char, ds.expr)])),
    "compacto_mediana": float(np.median([len(enc(ex)) for ex in ds.expr])),
}

# A3: id do token como indicador de frequência (BPE: ids menores = fusões mais cedo = mais frequentes)
def tid(c):
    e = enc(c); return e[0] if len(e) == 1 else np.nan
df["id"] = df.char.map(tid)
R["A3_id_mediano"] = {"compostos_treino": float(np.nanmedian(df[~df.res].id)), "compostos_reservados": float(np.nanmedian(df[df.res].id)),
                      "folhas": float(np.nanmedian([tid(x) for x in leaf_set]))}

# A4: peças dos caracteres de várias fichas: compartilhadas por caracteres sem relação de forma?
multi = [c for c in set(df.char) | set(leaf_set) if ntok(c) > 1]
pref = Counter(tuple(enc(c)[:-1]) for c in multi)
ex4 = []
for c in sorted(multi)[:6]:
    p = tuple(enc(c)[:-1])
    viz = [d for d in multi if tuple(enc(d)[:-1]) == p and d != c][:6]
    ex4.append({"char": c, "U+": f"{ord(c):04X}", "pecas": [tok.id_to_token(i) for i in enc(c)], "mesmo_prefixo": "".join(viz)})
R["A4_multificha"] = {"n": len(multi), "prefixos_distintos": len(pref), "exemplos": ex4,
                      "leitura": "as peças são bytes UTF-8: o prefixo é o bloco Unicode (ordem do código), não a forma"}

# ---------- B. token -> embedding ----------
one = df[df.id.notna()].copy(); one["id"] = one.id.astype(int)
leaf_ids = {x: enc(x)[0] for x in leaf_set if ntok(x) == 1}
han_ids = sorted(set(one.id) | set(leaf_ids.values()))
E = wte[han_ids]; En = E / np.linalg.norm(E, axis=1, keepdims=True)
pos = {t: i for i, t in enumerate(han_ids)}
rng = np.random.default_rng(0)

def cos(a, b):
    return float(En[pos[a]] @ En[pos[b]])

# B1: cosseno composto–componente vs composto–aleatório (AUC)
def auc(p, n):
    p, n = np.array(p), np.array(n)
    return float((p[:, None] > n[None, :]).mean() + 0.5 * (p[:, None] == n[None, :]).mean())

B1 = {}
for papel in ["c0", "c1", "sem", "fon"]:
    pp, nn = [], []
    for _, r in one.iterrows():
        x = r[papel]
        if x in leaf_ids:
            pp.append(cos(r.id, leaf_ids[x]))
            nn.append(cos(r.id, han_ids[rng.integers(len(han_ids))]))
    B1[papel] = {"n": len(pp), "cos_componente": round(float(np.mean(pp)), 3), "cos_aleatorio": round(float(np.mean(nn)), 3), "AUC": round(auc(pp, nn), 3)}
# mesma pronúncia (sílaba sem tom), sem componente em comum
py = {c: lazy_pinyin(c)[0] for c in one.char}
por_py = defaultdict(list)
for c in one.char:
    por_py[py[c]].append(c)
idc = dict(zip(one.char, one.id)); folhas_c = dict(zip(one.char, one.folhas))
pp, nn = [], []
for c in one.char:
    cands = [d for d in por_py[py[c]] if d != c and not (set(folhas_c[c]) & set(folhas_c[d]))]
    if cands:
        d = cands[rng.integers(len(cands))]; pp.append(cos(idc[c], idc[d]))
        nn.append(cos(idc[c], idc[one.char.iloc[rng.integers(len(one))]]))
B1["mesma_silaba_sem_componente"] = {"n": len(pp), "cos_par": round(float(np.mean(pp)), 3), "cos_aleatorio": round(float(np.mean(nn)), 3), "AUC": round(auc(pp, nn), 3)}
R["B1_cosseno"] = B1

# B2: 10 vizinhos mais próximos de cada composto (entre compostos de uma ficha): o que eles têm em comum?
C = wte[one.id.values]; Cn = C / np.linalg.norm(C, axis=1, keepdims=True)
sim = Cn @ Cn.T; np.fill_diagonal(sim, -9)
nb = np.argsort(-sim, axis=1)[:, :10]
chars = one.char.values; sem_v = one["sem"].values; fon_v = one.fon.values; fl = [set(x) for x in one.folhas]
pyv = np.array([py[c] for c in chars])
def taxa(nbm):
    out = Counter(); tot = 0
    for i in range(len(chars)):
        for j in nbm[i]:
            tot += 1
            out["algum_componente"] += bool(fl[i] & fl[j])
            out["mesmo_sem"] += sem_v[i] is not None and sem_v[i] == sem_v[j]
            out["mesmo_fon"] += fon_v[i] is not None and fon_v[i] == fon_v[j]
            out["mesma_silaba"] += pyv[i] == pyv[j]
    return {k: round(100 * v / tot, 1) for k, v in out.items()}
rnd = np.array([rng.choice(len(chars), 10, replace=False) for _ in range(len(chars))])
R["B2_vizinhos10"] = {"embedding": taxa(nb), "aleatorio": taxa(rnd),
                      "exemplos": {c: "".join(chars[nb[list(chars).index(c)]]) for c in ["河", "妈", "清", "想", "松", "唱"] if c in set(chars)}}

# B3: norma da embedding x frequência (id)
nrm = np.linalg.norm(wte[one.id.values], axis=1)
R["B3_norma"] = {"spearman_norma_id": round(float(pd.Series(nrm).corr(pd.Series(one.id.values), method="spearman")), 3),
                 "norma_mediana_treino": round(float(np.median(nrm[~one.res.values])), 3), "norma_mediana_reservados": round(float(np.median(nrm[one.res.values])), 3)}

# ---------- C. volta: embedding -> ff_out -> token ----------
def rms(x):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-5) * lnf

H = head  # (V, d)
# C1: a matriz de saída devolve o próprio caractere a partir da sua embedding de entrada? (rank do próprio token)
sub = one.sample(min(800, len(one)), random_state=0)
X = rms(wte[sub.id.values])
logits = X @ H.T  # (n, V)
self_rank = np.array([(logits[i] > logits[i, t]).sum() for i, t in enumerate(sub.id.values)])
# rank dos componentes a partir da embedding do composto
comp_rank = defaultdict(list)
for i, (_, r) in enumerate(sub.iterrows()):
    for papel in ["c0", "c1", "sem", "fon"]:
        x = r[papel]
        if x in leaf_ids:
            comp_rank[papel].append(int((logits[i] > logits[i, leaf_ids[x]]).sum()))
# top-5 de exemplo
ex_c1 = {}
for c in ["河", "妈", "清", "想", "松"]:
    if c in set(sub.char):
        i = list(sub.char).index(c)
    else:
        X1 = rms(wte[[idc[c]]]); l1 = (X1 @ H.T)[0]; ex_c1[c] = [tok.id_to_token(int(j)) for j in np.argsort(-l1)[:5]]; continue
    ex_c1[c] = [tok.id_to_token(int(j)) for j in np.argsort(-logits[i])[:5]]
R["C1_saida_da_entrada"] = {"n": len(sub), "rank_proprio_mediano": int(np.median(self_rank)), "top1_proprio_pct": round(100 * (self_rank == 0).mean(), 1),
                            "top100_proprio_pct": round(100 * (self_rank < 100).mean(), 1),
                            "rank_componente_mediano": {k: int(np.median(v)) for k, v in comp_rank.items()},
                            "componente_no_top100_pct": {k: round(100 * (np.array(v) < 100).mean(), 1) for k, v in comp_rank.items()},
                            "vocabulario": H.shape[0]}
# C2: as geometrias de entrada e saída concordam? (sobreposição dos 10 vizinhos entre compostos)
Hc = H[one.id.values]; Hn = Hc / np.linalg.norm(Hc, axis=1, keepdims=True)
simh = Hn @ Hn.T; np.fill_diagonal(simh, -9); nbh = np.argsort(-simh, axis=1)[:, :10]
ov = np.mean([len(set(nb[i]) & set(nbh[i])) / 10 for i in range(len(chars))])
R["C2_entrada_x_saida"] = {"sobreposicao_vizinhos10_pct": round(100 * float(ov), 1), "saida": taxa(nbh)}
# C3: norma das linhas de saída x frequência; viés para componentes frequentes
hn_all = np.linalg.norm(H, axis=1)
R["C3_norma_saida"] = {"spearman_norma_saida_id_han": round(float(pd.Series(hn_all[han_ids]).corr(pd.Series(han_ids), method="spearman")), 3)}
# C4: composição: a soma das embeddings dos dois componentes aponta para o composto?
ranks = []; ranks_r = []
cand_ids = one.id.values; Cnn = Cn
for _, r in one.iterrows():
    if r.c0 in leaf_ids and r.c1 in leaf_ids and len(r.kids) == 2:
        v = En[pos[leaf_ids[r.c0]]] + En[pos[leaf_ids[r.c1]]]; v /= np.linalg.norm(v)
        s = Cnn @ v; me = s[list(cand_ids).index(r.id)]
        ranks.append(int((s > me).sum()))
        # controle: dois componentes aleatórios
ranks = np.array(ranks)
R["C4_composicao"] = {"n": len(ranks), "candidatos": len(cand_ids), "rank_mediano": int(np.median(ranks)), "top1_pct": round(100 * (ranks == 0).mean(), 1),
                      "top10_pct": round(100 * (ranks < 10).mean(), 1), "acaso_rank_mediano": len(cand_ids) // 2}

# ---------- D. ligação com o modelo ajustado (LLaDA+SWPC, 312 reservados) ----------
o = pd.read_parquet(S / "resultados/treino_swpc_10ep/respostas_llada_A_esp_s0.parquet")
res = o[o.split == "reservado"].copy()
res["c_ntok"] = res.char.map(ntok)
res["c1_ntok"] = res.gold_c1.map(lambda x: ntok(x) if isinstance(x, str) else np.nan)
D = {}
for col, nome in [("c_ntok", "caractere"), ("c1_ntok", "2o_componente")]:
    g = res[res.c1.notna()].groupby(res[col].clip(upper=2))
    D[nome] = {("1 token" if k == 1 else "2+ tokens"): {"n": int(len(v)), "c1_ok_pct": round(100 * v.c1.astype(bool).mean(), 1)} for k, v in g}
# c1 por frequência do token do 2º componente (tercis do id)
r2 = res[res.c1.notna() & (res.c1_ntok == 1)].copy(); r2["c1_id"] = r2.gold_c1.map(lambda x: enc(x)[0])
r2["terc"] = pd.qcut(r2.c1_id, 3, labels=["frequente", "medio", "raro"])
D["2o_componente_por_id"] = {str(k): {"n": int(len(v)), "c1_ok_pct": round(100 * v.c1.astype(bool).mean(), 1)} for k, v in r2.groupby("terc", observed=True)}
# erros: o componente previsto tem token mais frequente (id menor) que o certo?
def pred_c1(pe):
    try:
        t = parse(pe); k = t[1]
        return k[1] if len(k) > 1 and isinstance(k[1], str) else None
    except Exception:
        return None
er = res[(res.c1 == False)].copy(); er["p1"] = er.pred_expr.map(lambda s: pred_c1(s) if isinstance(s, str) else None)  # noqa
er = er[er.p1.map(lambda x: isinstance(x, str) and ntok(x) == 1) & er.gold_c1.map(lambda x: isinstance(x, str) and ntok(x) == 1)]
D["erros_c1_previsto_mais_frequente_pct"] = round(100 * float((er.p1.map(lambda x: enc(x)[0]) < er.gold_c1.map(lambda x: enc(x)[0])).mean()), 1)
D["erros_c1_n"] = int(len(er))
er["cos_prev_certo"] = [cos(leaf_ids[p], leaf_ids[g]) if p in leaf_ids and g in leaf_ids else np.nan for p, g in zip(er.p1, er.gold_c1)]
D["erros_c1_cos_previsto_certo"] = round(float(er.cos_prev_certo.mean()), 3)
R["D_modelo_ajustado"] = D

json.dump(R, open(OUT / "resultado.json", "w"), ensure_ascii=False, indent=1, default=str)
print(json.dumps(R, ensure_ascii=False, indent=1, default=str))
