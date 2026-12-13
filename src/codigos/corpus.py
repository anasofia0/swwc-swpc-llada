"""Corpus de várias tarefas com códigos de componente (VF011), para os dois braços: tok (códigos como tokens novos) e txt
(códigos como texto espaçado). Os dois braços têm exatamente os mesmos exemplos; só muda a notação dos códigos.

Divisão: os mesmos 312 caracteres reservados da rodada anterior nunca aparecem em tarefa de caractere; os 300 de "teto"
são caracteres de treino avaliados (mede o que foi memorizado). Todo o resto (L1 e L2) é treino.

Tarefas (cada uma com 2 ou 3 formulações; uma formulação da expressão fica de fora do treino para testar formato):
  expr   汉字 -> expressão                      江 = LR/ < If , Aa >
  passo  汉字 -> partes, códigos, expressão      部件：氵+工 / 编码：If Aa / 江 = LR/ < If , Aa >
  comp   汉字 -> partes em chinês               氵+工
  seq    汉字 -> sequência de códigos           If Aa
  rev    expressão -> 汉字                      江
  op     汉字 -> operador da raiz               LR/
  ver    expressão certa ou errada?             对 / 错
  dic_cp código -> parte                        氵
  dic_pc parte -> código                        If
  replay instruções gerais em chinês (alpaca-zh, CC BY 4.0), para não esquecer o resto

Por época: cada caractere L2 de treino entra uma vez numa tarefa de expressão (expr 60% / passo 40%) e uma vez numa
tarefa auxiliar sorteada (comp, seq, rev, op, ver); cada L1 entra em expr com prob. 0,5; o dicionário inteiro entra nos
dois sentidos; o replay soma 10% do total. Épocas diferentes sorteiam tarefas e formulações diferentes.

Uso: python corpus.py --tabela saida/tabela.parquet --dicionario saida/dicionario.parquet \
        --avaliacao ../treino/dados/avaliacao.parquet --replay alpaca_zh.parquet --out dados_cod/ --epocas 4
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd

import expr as E

P_EXPR = ["请给出汉字「{c}」的SWPC-BNF结构表达式。",
          "用SWPC-BNF写出汉字「{c}」的结构。",
          "汉字「{c}」的SWPC-BNF表达式是什么？"]
P_EXPR_FORA = "「{c}」这个字的SWPC-BNF结构式怎么写？"  # só na avaliação
P_PASSO = ["请先列出汉字「{c}」的部件和部件编码，再给出它的SWPC-BNF结构表达式。",
           "分步分析汉字「{c}」：先写部件，再写编码，最后写SWPC-BNF表达式。"]
P_PASSO_ZH = ["请先列出汉字「{c}」的部件，再给出它的SWPC-BNF结构表达式。",
              "分步分析汉字「{c}」：先写部件，再写SWPC-BNF表达式。"]
P_HIER = ["请逐层分解汉字「{c}」：先写第一层部件，再展开其中的复合部件，最后写出完整的SWPC-BNF表达式。",
          "分层分析汉字「{c}」：先写第一层部件，再写复合部件的展开，最后写完整的SWPC-BNF表达式。"]
P_COMP = ["汉字「{c}」由哪些部件组成？", "列出汉字「{c}」的部件。"]
P_SEQ = ["写出汉字「{c}」的部件编码序列。", "汉字「{c}」的部件编码依次是什么？"]
P_REV = ["哪个汉字的SWPC-BNF表达式是「{e}」？", "SWPC-BNF表达式「{e}」对应哪个汉字？"]
P_OP = ["汉字「{c}」最外层的结构运算符是什么？只回答运算符。", "汉字「{c}」的顶层结构是哪种？只写运算符。"]
P_VER = ["「{c} = {e}」是汉字「{c}」正确的SWPC-BNF表达式吗？回答“对”或“错”。",
         "判断对错：汉字「{c}」的SWPC-BNF表达式是「{e}」。只回答“对”或“错”。"]
P_DIC_CP = ["SWPC编码「{k}」对应哪个部件？", "编码「{k}」代表什么部件？"]
P_DIC_PC = ["部件「{p}」的SWPC编码是什么？", "写出部件「{p}」的编码。"]

TAMANHO = {"passo": 96, "hier": 128, "expr": 64, "replay": 64}  # tela da resposta (fichas); as tarefas curtas usam 32


def resp_passo(c, arv, comps, braco):
    if braco == "zh":
        return f"部件：{'+'.join(comps)}\n{c} = {E.notacao(arv, braco)}"
    return (f"部件：{'+'.join(comps)}\n编码：{' '.join(E.codigo(k, braco) for k in E.folhas(arv))}\n"
            f"{c} = {E.notacao(arv, braco)}")


def nomes_sub(tab, reservados):
    """Subárvore (canônica, em códigos) -> caractere de TREINO que tem exatamente essa expressão (o 1º da planilha).
    Caracteres reservados nunca dão nome: a linha de expansão revelaria a expressão deles."""
    out = {}
    for c, x, nivel in zip(tab.char, tab.expr, tab.nivel):
        if nivel == "L2" and c not in reservados and x not in out:
            out[x] = c
    return out


def folha_txt(cod, zh_folha, braco):
    return zh_folha if braco == "zh" else E.codigo(cod, braco)


def resp_hier(c, a, z, braco, nome_sub):
    """Decomposição de cima para baixo. a: árvore em códigos; z: a mesma árvore na notação do braço (zh: folhas em
    chinês). Linha 1: as partes do 1º nível, com cada parte composta nomeada pelo caractere de treino que ela forma
    (sem caractere próprio, a subárvore vai escrita); depois uma linha 'X = ...' por parte nomeada; por fim a expressão.

        第一层：亻+昌
        昌 = TB/ < 日 , 日 >
        倡 = LR/ < 亻 , TB/ < 日 , 日 > >
    """
    if isinstance(a, str):
        return f"第一层：{folha_txt(a, z, braco)}\n{c} = {E.notacao(z, braco)}"
    partes, linhas = [], []
    for an, zn in zip(a[1], z[1]):
        if isinstance(an, str):
            partes.append(folha_txt(an, zn, braco))
            continue
        n = nome_sub.get(E.canon(an))
        if n and n != c:
            partes.append(n)
            linhas.append(f"{n} = {E.notacao(zn, braco)}")
        else:
            partes.append(E.notacao(zn, braco))
    return "\n".join([f"第一层：{'+'.join(partes)}", *linhas, f"{c} = {E.notacao(z, braco)}"])


def profundidade(a):
    return 0 if isinstance(a, str) else 1 + max(profundidade(x) for x in a[1])


def estragar(arv, codigos, ops, rng):  # codigos: o conjunto de folhas possíveis (códigos ou partes)
    """Expressão errada parecida com a certa: troca um código ou o operador da raiz."""
    if isinstance(arv, str):
        return rng.choice([k for k in codigos if k != arv])
    if rng.random() < 0.5:
        alt = [o for o in ops if o != arv[0]]
        return (rng.choice(alt), arv[1])
    fs = E.folhas(arv)
    alvo = rng.randrange(len(fs))
    novo = rng.choice([k for k in codigos if k != fs[alvo]])
    cont = [-1]

    def troca(a):
        if isinstance(a, str):
            cont[0] += 1
            return novo if cont[0] == alvo else a
        return (a[0], [troca(x) for x in a[1]])
    return troca(arv)


def exemplos_char(r, arv, tarefa, braco, rng, codigos, ops, ctx=None):
    c = r["char"]
    if tarefa == "hier":
        return rng.choice(P_HIER).format(c=c), resp_hier(c, ctx["cod"], arv, braco, ctx["nomes"])
    if tarefa == "expr":
        return rng.choice(P_EXPR).format(c=c), f"{c} = {E.notacao(arv, braco)}"
    if tarefa == "passo":
        return rng.choice(P_PASSO_ZH if braco == "zh" else P_PASSO).format(c=c), resp_passo(c, arv, r["comps"], braco)
    if tarefa == "comp":
        return rng.choice(P_COMP).format(c=c), "+".join(r["comps"])
    if tarefa == "seq" and braco == "zh":  # sem códigos: vira a tarefa das partes
        return rng.choice(P_COMP).format(c=c), "+".join(r["comps"])
    if tarefa == "seq":
        return rng.choice(P_SEQ).format(c=c), " ".join(E.codigo(k, braco) for k in E.folhas(arv))
    if tarefa == "rev":
        return rng.choice(P_REV).format(e=E.notacao(arv, braco)), c
    if tarefa == "op":
        return rng.choice(P_OP).format(c=c), arv[0]
    if tarefa == "ver":
        certo = rng.random() < 0.5
        e = arv if certo else estragar(arv, codigos, ops, rng)
        return rng.choice(P_VER).format(c=c, e=E.notacao(e, braco)), "对" if certo else "错"
    raise ValueError(tarefa)


def montar(tab, dic, reservados, replay, braco, epocas, seed, frac_replay=0.10, hier=False):
    """hier=True: variante com a decomposição de cima para baixo (tarefa 'hier'). Por caractere composto e época, a
    tarefa de expressão sai como hier 50% / passo 20% / expr 30%, e os caracteres de 2+ níveis ganham mais um
    exemplo hier por época."""
    codigos = sorted(dic.codigo)
    ops = sorted({o for o in tab.op.dropna()})
    nome = dict(zip(dic.codigo, dic.componente))
    # parte -> código só quando a parte tem um código só
    por_parte = dic.groupby("componente").codigo.apply(list)
    unicos = {p: ks[0] for p, ks in por_parte.items() if len(ks) == 1}
    treino = tab[~tab.char.isin(reservados)].reset_index(drop=True)
    arvs = [E.ler(x) for x in treino.expr]
    arvs_cod = list(arvs)
    nomes = nomes_sub(tab, reservados)
    # nomes das folhas em chinês: os da própria linha da planilha; sem eles, os do dicionário
    treino["comps"] = [list(r) if r is not None else [nome[k] for k in E.folhas(a)]
                       for r, a in zip(treino.componentes, arvs)]
    if braco == "zh":
        arvs = [E.trocar(a, n) for a, n in zip(arvs, treino.comps)]
        codigos = sorted({x for n in treino.comps for x in n})
    linhas = []
    for ep in range(epocas):
        rng = random.Random(seed * 1000 + ep)  # mesma semente nos dois braços: mesmos sorteios
        for r, arv, acod in zip(treino.to_dict("records"), arvs, arvs_cod):
            ctx = {"cod": acod, "nomes": nomes}
            tem_comp = r["componentes"] is not None and len(r["componentes"]) > 0
            if r["nivel"] == "L1":
                if rng.random() < 0.5:
                    q, ans = exemplos_char(r, arv, "expr", braco, rng, codigos, ops)
                    linhas.append((ep, "expr", r["char"], q, ans))
                continue
            if hier:
                u = rng.random()
                t1 = "hier" if u < 0.5 else ("passo" if (u < 0.7 and tem_comp) else "expr")
            else:
                t1 = "passo" if (rng.random() < 0.4 and tem_comp) else "expr"
            aux = ["seq", "rev", "op", "ver"] + (["comp"] if tem_comp else [])
            t2 = rng.choice(aux)
            tarefas = [t1, t2]
            if hier and profundidade(acod) >= 2 and t1 != "hier":
                tarefas.append("hier")
            elif hier and profundidade(acod) >= 2:
                tarefas.append("expr")
            for t in tarefas:
                q, ans = exemplos_char(r, arv, t, braco, rng, codigos, ops, ctx)
                linhas.append((ep, t, r["char"], q, ans))
        if braco == "zh":  # sem dicionário de códigos
            codigos_dic = []
        else:
            codigos_dic = codigos
        for k in codigos_dic:
            if nome.get(k):
                linhas.append((ep, "dic_cp", "", rng.choice(P_DIC_CP).format(k=E.codigo(k, braco)), nome[k]))
        for p, k in (unicos.items() if braco != "zh" else []):
            linhas.append((ep, "dic_pc", "", rng.choice(P_DIC_PC).format(p=p), E.codigo(k, braco)))
        n_rep = int(frac_replay * len([x for x in linhas if x[0] == ep]))
        if replay is not None and n_rep:
            amostra = replay.sample(n_rep, random_state=seed * 1000 + ep)
            for q, ans in zip(amostra.pergunta, amostra.resposta):
                linhas.append((ep, "replay", "", q, ans))
    df = pd.DataFrame(linhas, columns=["epoca", "tarefa", "char", "prompt", "answer"])
    df["resposta_fixa"] = df.tarefa.map(TAMANHO).fillna(32).astype(int)
    return df


def preparar_replay(caminho, n=6000, seed=0):
    d = pd.read_parquet(caminho)
    d = d[(d.input.fillna("") == "") & d.output.str.len().between(8, 70) & d.instruction.str.len().between(4, 80)]
    d = d.sample(min(n, len(d)), random_state=seed)
    return pd.DataFrame({"pergunta": d.instruction.str.strip(), "resposta": d.output.str.strip()}).reset_index(drop=True)


def gold_zh(x, nome):
    a = E.ler(x["expr"])
    comps = list(x["componentes"]) if x["componentes"] is not None else [nome[k] for k in E.folhas(a)]
    z = E.trocar(a, comps)
    op, c0, c1 = E.raiz(z)
    return {"gold_zh": E.canon(z), "gold_c0_zh": c0, "gold_c1_zh": c1}


def avaliacao(tab, ev_antiga, dic, replay_fora, seed=0, reservados=()):
    """Itens de avaliação, iguais nos dois braços (a notação só entra no gabarito e na pontuação)."""
    rng = random.Random(seed)
    t = tab.set_index("char")
    ev = ev_antiga[["char", "split", "tipo"]].copy()
    ev = ev[ev.char.isin(t.index)]
    res = ev[ev.split == "reservado"]
    teto = ev[ev.split == "treino"].sample(150, random_state=seed)
    linhas = []

    nome = dict(zip(dic.codigo, dic.componente))
    nomes = nomes_sub(tab, set(reservados))

    def add(r, tarefa, prompt, gen):
        x = t.loc[r["char"]]
        a = E.ler(x["expr"])
        comps = list(x["componentes"]) if x["componentes"] is not None else [nome[k] for k in E.folhas(a)]
        z = E.trocar(a, comps)
        hier1 = {f"gold_hier1_{b}": resp_hier(r["char"], a, z if b == "zh" else a, b, nomes).split("\n")[0]
                 for b in ("tok", "txt", "zh")}
        linhas.append({"char": r["char"], "split": r["split"], "tipo": r["tipo"], "tarefa": tarefa, "prompt": prompt,
                       "prompt_zh": P_PASSO_ZH[0].format(c=r["char"]) if tarefa == "passo" else prompt,
                       "gen": gen, "gold": x["expr"], "gold_op": x["op"], "gold_c0": x["c0"], "gold_c1": x["c1"],
                       "gold_comp": "+".join(x["componentes"]) if x["componentes"] is not None else None,
                       "prof": profundidade(a), **hier1, **gold_zh(x, nome)})
    for r in res.to_dict("records"):
        add(r, "expr", P_EXPR[0].format(c=r["char"]), 64)
        add(r, "expr_fora", P_EXPR_FORA.format(c=r["char"]), 64)
        add(r, "passo", P_PASSO[0].format(c=r["char"]), 96)
        add(r, "hier", P_HIER[0].format(c=r["char"]), TAMANHO["hier"])  # só nas variantes _h
    for r in res.sample(100, random_state=seed).to_dict("records"):
        add(r, "op", P_OP[0].format(c=r["char"]), 32)
    for r in teto.to_dict("records"):
        add(r, "expr", P_EXPR[0].format(c=r["char"]), 64)
        add(r, "passo", P_PASSO[0].format(c=r["char"]), 96)
        add(r, "hier", P_HIER[0].format(c=r["char"]), TAMANHO["hier"])
    # dicionário: 120 códigos sorteados (o braço tok escreve o código como token novo na pergunta)
    for k in rng.sample(sorted(dic.codigo), 120):
        linhas.append({"char": "", "split": "dicionario", "tipo": "", "tarefa": "dic_cp", "prompt": P_DIC_CP[0],
                       "codigo": k, "gen": 32, "gold": dic.set_index("codigo").componente[k]})
    # instruções gerais fora do treino: só leitura (o ajuste estragou as respostas gerais?)
    for q, ans in zip(replay_fora.pergunta[:20], replay_fora.resposta[:20]):
        linhas.append({"char": "", "split": "geral", "tipo": "", "tarefa": "geral", "prompt": q, "gen": 64, "gold": ans})
    return pd.DataFrame(linhas)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--tabela", required=True)
    p.add_argument("--dicionario", required=True)
    p.add_argument("--avaliacao", required=True, help="avaliacao.parquet da rodada anterior (312 reservados + 300 de teto)")
    p.add_argument("--replay", default=None, help="alpaca_zh.parquet (opcional)")
    p.add_argument("--out", required=True)
    p.add_argument("--epocas", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bracos", default="tok,zh,txt,tok_h,zh_h", help="quais corpora gerar (os outros ficam como estão)")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tab = pd.read_parquet(a.tabela)
    dic = pd.read_parquet(a.dicionario)
    ev_antiga = pd.read_parquet(a.avaliacao)
    reservados = set(ev_antiga[ev_antiga.split == "reservado"].char)
    replay = preparar_replay(a.replay, seed=a.seed) if a.replay else None
    rep_treino, rep_fora = (replay.iloc[20:], replay.iloc[:20]) if replay is not None else (None, pd.DataFrame(
        {"pergunta": [], "resposta": []}))
    resumo = {}
    for braco in a.bracos.split(","):
        nb = braco.split("_")[0]
        df = montar(tab, dic, reservados, rep_treino, nb, a.epocas, a.seed, hier=braco.endswith("_h"))
        df.to_parquet(out / f"corpus_{braco}.parquet", index=False)
        resumo[braco] = {"exemplos": len(df), "por_epoca": int(df.groupby("epoca").size().mean()),
                         "por_tarefa_epoca0": df[df.epoca == 0].tarefa.value_counts().to_dict()}
    ev = avaliacao(tab, ev_antiga, dic, rep_fora, a.seed, reservados)
    ev.to_parquet(out / "avaliacao_cod.parquet", index=False)
    dic.to_parquet(out / "dicionario.parquet", index=False)
    tab.to_parquet(out / "tabela.parquet", index=False)
    # códigos novos (ordem fixa = ids fixos) e a parte de cada um, para inicializar os embeddings
    (out / "codigos.json").write_text(json.dumps(
        [{"codigo": k, "token": f"[{k}]", "componente": c} for k, c in zip(dic.codigo, dic.componente)],
        ensure_ascii=False, indent=1))
    resumo["avaliacao"] = ev.groupby(["split", "tarefa"]).size().to_dict()
    resumo["avaliacao"] = {f"{s}/{t}": int(n) for (s, t), n in resumo["avaliacao"].items()}
    (out / "corpus_resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=1))
    print(json.dumps(resumo, ensure_ascii=False, indent=1))
    for braco in a.bracos.split(","):
        df = pd.read_parquet(out / f"corpus_{braco}.parquet")
        print(f"--- exemplos ({braco}):")
        for t, g in df[df.epoca == 0].groupby("tarefa"):
            r = g.iloc[0]
            print(f"  [{t}] {r.prompt}  =>  {r.answer!r}")


if __name__ == "__main__":
    main()
