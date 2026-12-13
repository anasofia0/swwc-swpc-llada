"""Testes 3 e 4: o modelo ajustado SABE a resposta e não consegue GERAR, ou não sabe?

Com o LLaDA + adaptador do SWPC (llada_A_esp_s0), nos 312 reservados e nos 300 caracteres de treino do teto:
  3a. Ranking com prefixo certo: a pergunta e a resposta certa até logo antes do alvo ficam visíveis, o resto da resposta
      fica mascarado; posição da ficha certa entre as 126 mil do vocabulário (top-1, top-5, top-20) para o operador do
      topo, o 1º e o 2º componente. Para folhas de várias fichas, também se a folha inteira sai certa ficha a ficha.
  3b. Oráculo bidirecional: só as fichas do alvo ficam mascaradas (a resposta certa inteira em volta, inclusive depois
      dele); o alvo sai certo? É o máximo que o contexto dá.
  4a. Um passo: a resposta inteira mascarada, uma única passada, a ficha mais provável em cada posição.
  4b. Esquerda para a direita: uma ficha por passada, sempre a próxima posição (como um modelo autorregressivo).
  4c. Geração padrão do projeto (2 blocos de 32, 64 passos, remascaramento por baixa confiança): lida das respostas já
      geradas (--respostas) ou gerada de novo com --gerar-padrao.
Comparar 3 (sabe) com 4 (gera) separa falta de conhecimento de problema de decodificação.
Precisa de GPU (Kaggle 2×T4: ~30–40 min; com --gerar-padrao, ~1 h a mais).

Uso: python t34_sabe_gera.py --dados dados/ --adaptador <pasta com adapter_config.json>
                             --respostas respostas_llada_A_esp_s0.parquet --out resultados/t34 [--limite 16]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import treino_kaggle as T
from comum import carregar_dados, pct, vazio
from niveis import espacar, pontuar

GEN = 64


def alvos_da_resposta(tok, resposta):
    """Fichas (índices na resposta tokenizada) do operador do topo e do 1º e 2º filho da raiz.
    Retorna {alvo: (lista de índices de fichas, é_folha)}."""
    enc = tok(resposta, add_special_tokens=False, return_offsets_mapping=True)
    offs = enc["offset_mapping"]
    i = resposta.index("=") + 1
    while resposta[i] == " ":
        i += 1
    lt = resposta.index("<", i)
    op_span = (i, len(resposta[i:lt].rstrip()) + i)
    # filhos da raiz: profundidade 1 entre o primeiro '<' e o '>' final
    d, ini, kids = 0, None, []
    for k in range(lt, len(resposta)):
        c = resposta[k]
        if c == "<":
            d += 1
            if d == 1:
                ini = k + 1
                continue
        elif c == ">":
            d -= 1
            if d == 0:
                kids.append((ini, k))
                break
        elif c == "," and d == 1:
            kids.append((ini, k))
            ini = k + 1
    def limpa(a, b):
        while a < b and resposta[a] == " ":
            a += 1
        while b > a and resposta[b - 1] == " ":
            b -= 1
        return a, b
    out = {}
    for nome, sp in (("op", op_span), ("c0", kids[0] if kids else None), ("c1", kids[1] if len(kids) > 1 else None)):
        if sp is None:
            continue
        a, b = limpa(*sp)
        fic = [j for j, (x, y) in enumerate(offs) if x < b and y > a and resposta[max(x, a):min(y, b)].strip()]
        folha = nome == "op" or not any(ch in resposta[a:b] for ch in "<>,")
        if fic:
            out[nome] = (fic if folha else fic[:1], folha)
    return enc["input_ids"], out


def preparar(tok, df):
    itens = []
    for r in df.itertuples():
        resposta = f"{r.char} = {espacar(r.gold)}"
        body, alvos = alvos_da_resposta(tok, resposta)
        body = body + [tok.eos_token_id]
        if len(body) > GEN:
            continue
        body += [tok.eos_token_id] * (GEN - len(body))
        itens.append({"row": r._asdict(), "prompt": T.chat_ids(tok, r.prompt), "body": body, "alvos": alvos})
    return itens


def lotes(itens, b):
    grupos = {}
    for i, it in enumerate(itens):
        grupos.setdefault(len(it["prompt"]), []).append(i)
    for g in grupos.values():
        for k in range(0, len(g), b):
            yield g[k:k + b]


@torch.no_grad()
def logits(model, x):
    with T.autocast():
        return T.logits_de(model, x, False).float()


def rodar(model, tok, itens, mask, batch, prazo):
    eos = tok.eos_token_id
    res = [{} for _ in itens]
    t0 = time.time()
    feitos = 0
    for idx in lotes(itens, batch):
        if time.time() > prazo:
            print("prazo: parando", flush=True)
            break
        P = len(itens[idx[0]]["prompt"])
        base = torch.tensor([itens[i]["prompt"] + itens[i]["body"] for i in idx], device=T.DEV)
        # 3a: ranking com o prefixo certo; folha de várias fichas: ficha a ficha
        for alvo in ("op", "c0", "c1"):
            com = [j for j, i in enumerate(idx) if alvo in itens[i]["alvos"]]
            if not com:
                continue
            nmax = max(len(itens[idx[j]]["alvos"][alvo][0]) for j in com)
            inteiro = {j: True for j in com}
            for passo in range(nmax):
                x = base.clone()
                pos = {}
                for j in com:
                    fic = itens[idx[j]]["alvos"][alvo][0]
                    if passo < len(fic):
                        pos[j] = P + fic[passo]
                        x[j, pos[j]:] = mask
                if not pos:
                    break
                lg = logits(model, x)
                for j, p in pos.items():
                    l = lg[j, p]
                    ouro = base[j, p]
                    rank = int((l > l[ouro]).sum()) + 1
                    if passo == 0:
                        res[idx[j]][f"rank_{alvo}"] = rank
                        res[idx[j]][f"prob_{alvo}"] = float(torch.softmax(l, -1)[ouro])
                    inteiro[j] = inteiro[j] and rank == 1
            for j in com:
                res[idx[j]][f"prefixo_inteiro_{alvo}"] = inteiro[j]
        # 3b: oráculo bidirecional (só as fichas do alvo mascaradas)
        for alvo in ("op", "c0", "c1"):
            com = [j for j, i in enumerate(idx) if alvo in itens[i]["alvos"]]
            if not com:
                continue
            x = base.clone()
            for j in com:
                for f in itens[idx[j]]["alvos"][alvo][0]:
                    x[j, P + f] = mask
            am = logits(model, x).argmax(-1)
            for j in com:
                fic = [P + f for f in itens[idx[j]]["alvos"][alvo][0]]
                res[idx[j]][f"oraculo_{alvo}"] = bool((am[j, fic] == base[j, fic]).all())
        # 4a: um passo
        x = base.clone()
        x[:, P:] = mask
        am = logits(model, x).argmax(-1)[:, P:]
        for j, i in enumerate(idx):
            res[i]["um_passo"] = am[j].tolist()
        # 4b: esquerda para a direita, parando quando todas as linhas escreveram EOS
        x = base.clone()
        x[:, P:] = mask
        acabou = torch.zeros(len(idx), dtype=torch.bool, device=x.device)
        for k in range(GEN):
            nxt = logits(model, x)[:, P + k].argmax(-1).to(x.device)
            x[:, P + k] = torch.where(acabou, torch.full_like(nxt, eos), nxt)
            acabou |= nxt == eos
            if bool(acabou.all()):
                x[:, P + k + 1:] = eos
                break
        for j, i in enumerate(idx):
            res[i]["esq_dir"] = x[j, P:].tolist()
        feitos += len(idx)
        print(f"  {feitos}/{len(itens)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return res


def decodificar(tok, ids):
    eos = tok.eos_token_id
    if eos in ids:
        ids = ids[:ids.index(eos)]
    return tok.decode(ids, skip_special_tokens=True).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dados", required=True)
    p.add_argument("--adaptador", required=True)
    p.add_argument("--respostas", default=None, help="respostas da geração padrão já feita (treino_resultados)")
    p.add_argument("--gerar-padrao", action="store_true", help="gerar de novo com a receita padrão (~1 h a mais)")
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--limite", type=int, default=0, help="só os primeiros N itens de cada conjunto (teste rápido)")
    p.add_argument("--repo", default=None, help="outro repositório/pasta de modelo (teste de fumaça)")
    p.add_argument("--prazo", type=float, default=float("inf"))
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    _, res, teto = carregar_dados(a.dados)
    df = pd.concat([res, teto], ignore_index=True)
    if a.limite:
        df = df.groupby("split").head(a.limite).reset_index(drop=True)
    cfg = dict(T.MODELOS["llada"])
    if a.repo:
        cfg["repo"] = a.repo
    model, tok, mask = T.carregar(cfg, "auto")
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adaptador).merge_and_unload().eval()
    itens = preparar(tok, df)
    print(f"{len(itens)} itens; exemplo de alvos: {itens[0]['row']['char']} {itens[0]['alvos']}", flush=True)
    r = rodar(model, tok, itens, mask, a.batch, a.prazo)
    linhas = []
    for it, x in zip(itens, r):
        if "um_passo" not in x:
            continue
        row = it["row"]
        lin = {"char": row["char"], "split": row["split"], "gold": row["gold"]}
        for k in ("op", "c0", "c1"):
            for pre in ("rank_", "prob_", "prefixo_inteiro_", "oraculo_"):
                lin[pre + k] = x.get(pre + k)
            lin[f"folha_{k}"] = it["alvos"][k][1] if k in it["alvos"] else None
            lin[f"fichas_{k}"] = len(it["alvos"][k][0]) if k in it["alvos"] else None
        for modo in ("um_passo", "esq_dir"):
            texto = decodificar(tok, x[modo])
            lin[f"{modo}_resposta"] = texto
            lin.update({f"{modo}_{k}": v for k, v in pontuar(row, texto).items()})
        linhas.append(lin)
    d = pd.DataFrame(linhas)
    if a.gerar_padrao:
        ev = df.astype(object).where(df.notna(), None)
        g = T.avaliar(model, tok, ev, mask, False, a.batch, a.prazo)
        d = d.merge(g[["char", "split", "resposta", "exato", "op", "c0", "c1"]].rename(
            columns=lambda c: c if c in ("char", "split") else f"padrao_{c}"), on=["char", "split"], how="left")
    elif a.respostas and Path(a.respostas).exists():
        g = pd.read_parquet(a.respostas)
        d = d.merge(g[["char", "split", "resposta", "exato", "op", "c0", "c1"]].rename(
            columns=lambda c: c if c in ("char", "split") else f"padrao_{c}"), on=["char", "split"], how="left")
    d.to_parquet(out / "t34_por_item.parquet", index=False)
    d.to_csv(out / "t34_por_item.csv", index=False)
    resumo(d, out)


def resumo(d, out):
    md = ["# Testes 3 e 4: o modelo ajustado sabe a resposta e não consegue gerar?\n",
          "LLaDA-8B + adaptador SWPC (llada_A_esp_s0). Reservado = 312 caracteres fora do treino; teto = 300 do treino. "
          "Células: acertos/itens (% [IC Wilson 95%]).\n",
          "## 3a. Posição da ficha certa com o prefixo certo visível\n",
          "| Conjunto | Alvo | Top-1 | Top-5 | Top-20 | Folha inteira (ficha a ficha) | Mediana da posição |",
          "|---|---|---|---|---|---|---|"]
    resumo_j = {}
    for sp, nome in (("reservado", "reservado"), ("treino", "teto")):
        x = d[d.split == sp]
        for alvo in ("op", "c0", "c1"):
            y = x[x[f"rank_{alvo}"].notna()]
            if alvo != "op":
                y = y[y[f"folha_{alvo}"] == True]
            n = len(y)
            if not n:
                continue
            r = y[f"rank_{alvo}"].astype(int)
            k1, k5, k20 = int((r == 1).sum()), int((r <= 5).sum()), int((r <= 20).sum())
            ki = int(y[f"prefixo_inteiro_{alvo}"].astype(bool).sum())
            md.append(f"| {nome} | {alvo} | {pct(k1, n)} | {pct(k5, n)} | {pct(k20, n)} | {pct(ki, n)} | {int(r.median())} |")
            resumo_j[f"{nome}_{alvo}"] = {"n": n, "top1": k1, "top5": k5, "top20": k20, "inteiro": ki}
    md += ["", "## 3b. Oráculo bidirecional (só o alvo mascarado, a resposta certa em volta)\n",
           "| Conjunto | Operador | 1º componente | 2º componente |", "|---|---|---|---|"]
    for sp, nome in (("reservado", "reservado"), ("treino", "teto")):
        x = d[d.split == sp]
        cel = []
        for alvo in ("op", "c0", "c1"):
            y = x[x[f"oraculo_{alvo}"].notna()]
            if alvo != "op":
                y = y[y[f"folha_{alvo}"] == True]
            cel.append(pct(int(y[f"oraculo_{alvo}"].astype(bool).sum()), len(y)))
        md.append(f"| {nome} | " + " | ".join(cel) + " |")
    md += ["", "## 4. Geração livre: três modos de decodificar\n",
           "| Conjunto | Modo | Exato | Operador | 1º componente | 2º componente |", "|---|---|---|---|---|---|"]
    for sp, nome in (("reservado", "reservado"), ("treino", "teto")):
        x = d[d.split == sp]
        for modo, rot in (("padrao", "padrão do projeto (2 blocos de 32, 64 passos)"), ("um_passo", "um passo"),
                          ("esq_dir", "esquerda para a direita")):
            if f"{modo}_exato" not in x:
                continue
            cel = []
            for k in ("exato", "op", "c0", "c1"):
                y = x[x[f"{modo}_{k}"].notna()]
                cel.append(pct(int(y[f"{modo}_{k}"].astype(bool).sum()), len(y)))
            md.append(f"| {nome} | {rot} | " + " | ".join(cel) + " |")
    md += ["", "## Como ler\n",
           "- Top-5/top-20 muito acima do top-1 no 2º componente: o modelo 'sabe' parcialmente, e reordenar candidatos "
           "(por exemplo, pela pronúncia) pode recuperar parte. Top-20 baixo: o conhecimento não está lá.",
           "- Oráculo alto e geração baixa: o contexto certo basta, o problema é a ordem/decodificação.",
           "- Esquerda para a direita melhor que o padrão: a decodificação paralela da difusão atrapalha; igual: não é ela.",
           "- No teto, a diferença entre 3 e 4 mostra o quanto da memorização se perde na geração.\n"]
    (out / "t34_sabe_gera.md").write_text("\n".join(md), encoding="utf-8")
    (out / "t34_resumo.json").write_text(json.dumps(resumo_j, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
