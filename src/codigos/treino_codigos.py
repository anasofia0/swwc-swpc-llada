"""LLaDA-8B-Instruct + LoRA no corpus de várias tarefas com códigos de componente (VF011), em dois braços:

- tok: cada código vira um token novo ([Kf]). A linha do embedding de entrada e a da cabeça de saída de cada token novo
  começam como a média das linhas das fichas do componente (Kf começa como 口) e são treinadas junto com o LoRA.
  As linhas antigas do embedding e da cabeça ficam congeladas.
- txt: os códigos ficam como texto espaçado (Kf vira as fichas ' K' 'f'); nada muda no vocabulário.
- zh: a mesma árvore com os componentes em chinês no lugar dos códigos (江 = LR/ < 氵 , 工 >); sem tarefas de
  dicionário nem de sequência de códigos (esta vira a tarefa das partes). É a comparação "código × chinês".

O resto é a receita da rodada anterior (treino_kaggle.py): perda de SFT do LLaDA, LoRA r32/α64 nos blocos, lr 2e-4,
lote 8 × 2, fp16 nas T4 com o modelo dividido entre as GPUs, retomada por prazo. Diferenças: o corpus traz uma época por
vez (cada época sorteia tarefas e formulações), e a tela da resposta depende da tarefa (32, 64 ou 96 fichas).

Avaliação (avaliacao_cod.parquet): expressão (formulação do treino e formulação nunca vista), passo a passo, só o
operador, dicionário código -> parte, e 20 instruções gerais só para leitura.

Uso: python treino_codigos.py --braco tok --dados dados_cod/ --out resultados/ --runs runs/
"""
import argparse
import gc
import json
import math
import os
import random
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import expr as E
from treino_kaggle import (DEV, MODELOS, SemTempo, add_lora, autocast, carregar, chat_ids, dtype_auto, gerar,
                           lotes_por_tamanho, sft_loss)


# ---------------------------------------------------------------- tokens novos (braço tok)

class CodigosNovos(nn.Module):
    """Linhas novas do embedding (E) e da cabeça de saída (W) para os tokens dos códigos."""

    def __init__(self, E0, W0):
        super().__init__()
        self.E = nn.Parameter(E0.float())
        self.W = nn.Parameter(W0.float())


def _ids_componente(tok, comp, n0):
    ids = [i for i in tok.encode(comp or "", add_special_tokens=False) if i < n0]
    return ids


def partes_do_modelo(model):
    base = model
    while hasattr(base, "model") and not hasattr(base, "transformer"):
        base = base.model
    tr = base.transformer
    return tr.wte, tr.ff_out


def instalar_codigos(model, tok, codigos, estado=None):
    """Acrescenta os tokens ao tokenizador e liga as linhas novas ao modelo. Devolve o módulo com os parâmetros."""
    from tokenizers import AddedToken
    n0 = len(tok)
    tok.add_tokens([AddedToken(c["token"], lstrip=True, rstrip=False, normalized=False) for c in codigos])
    novos = [tok.convert_tokens_to_ids(c["token"]) for c in codigos]
    assert novos == list(range(n0, n0 + len(codigos))), "os tokens novos não ficaram em ids contíguos"
    wte, head = partes_do_modelo(model)
    with torch.no_grad():
        if estado is not None:
            E0, W0 = estado["E"], estado["W"]
        else:
            E0 = torch.zeros(len(codigos), wte.weight.shape[1])
            W0 = torch.zeros(len(codigos), head.weight.shape[1])
            vazios = 0
            for k, c in enumerate(codigos):
                ids = _ids_componente(tok, c["componente"], n0)
                if not ids:  # sem nome: média das fichas do próprio código em texto
                    ids = _ids_componente(tok, c["codigo"], n0)
                    vazios += 1
                E0[k] = wte.weight[ids].float().mean(0).cpu()
                W0[k] = head.weight[ids].float().mean(0).cpu()
            print(f"  {len(codigos)} tokens novos inicializados pela parte ({vazios} pelo texto do código)", flush=True)
    mod = CodigosNovos(E0, W0)
    mod.E.data = mod.E.data.to(wte.weight.device)
    mod.W.data = mod.W.data.to(head.weight.device)
    orig_wte, orig_head = wte.forward, head.forward

    def wte_forward(ids, *args, **kw):
        novo = ids >= n0
        base = orig_wte(torch.where(novo, torch.zeros_like(ids), ids), *args, **kw)
        if not bool(novo.any()):
            return base
        idx = (ids - n0).clamp(min=0).to(mod.E.device)
        extra = mod.E[idx].to(base.device, base.dtype)
        return torch.where(novo.to(base.device)[..., None], extra, base)

    def head_forward(x, *args, **kw):
        out = orig_head(x, *args, **kw)[..., :n0]
        extra = F.linear(x.to(mod.W.device), mod.W.to(x.dtype)).to(out.device, out.dtype)
        return torch.cat([out, extra], dim=-1)

    wte.forward = wte_forward
    head.forward = head_forward
    return mod


# ---------------------------------------------------------------- pontuação

def depois_do_igual(texto):
    linhas = [l for l in texto.splitlines() if "=" in l]
    return (linhas[-1] if linhas else texto).split("=", 1)[-1]


def pontuar(row, texto, braco="tok"):
    t = row["tarefa"]
    if braco == "zh" and row.get("gold_zh") is not None:
        row = dict(row, gold=row["gold_zh"], gold_c0=row["gold_c0_zh"], gold_c1=row["gold_c1_zh"])
    r = {"valida": False, "exato": False, "op": False, "c0": False, "c1": False}
    if t in ("expr", "expr_fora", "passo", "hier"):
        r["aninha"] = False
        try:
            arv = E.ler(depois_do_igual(texto))
            # válida = tem operador na raiz (todos os itens avaliados são compostos) e, nos braços de código, todas as
            # folhas são códigos (um caractere solto ou uma folha em chinês não contam)
            folhas_ok = braco == "zh" or all(E.COD_RE.fullmatch(f) for f in E.folhas(arv))
            r["valida"] = not isinstance(arv, str) and folhas_ok
            r["aninha"] = r["valida"] and any(not isinstance(x, str) for x in arv[1])  # escreveu 2+ níveis
            op, c0, c1 = E.raiz(arv)
            r["exato"] = E.canon(arv) == row["gold"]
            r["op"] = op == row["gold_op"]
            r["c0"] = c0 is not None and c0 == row["gold_c0"]
            r["c1"] = c1 is not None and c1 == row["gold_c1"]
        except E.ErroExpr:
            pass
        if t == "hier":
            # 1ª linha "第一层：..." igual à do gabarito (partes do 1º nível, com as compostas nomeadas)
            l1 = texto.strip().split("\n")[0].replace(" ", "")
            ouro = (row.get(f"gold_hier1_{braco}") or "").replace(" ", "")
            r["nivel1_ok"] = bool(ouro) and l1 == ouro
        if t == "passo":
            m = re.search(r"部件[：:]\s*(\S+)", texto)
            r["partes_ok"] = bool(m) and row.get("gold_comp") is not None and m.group(1) == row["gold_comp"]
            # o formato do treino: começa por "部件：" e tem a linha "编码："
            linha2 = r"\n[^\n]*=" if braco == "zh" else r"\n\s*编码[：:]"
            r["formato_passo"] = texto.lstrip().startswith(("部件：", "部件:")) and bool(re.search(linha2, texto))
    elif t == "op":
        resp = texto.strip()
        r["op"] = resp == row["gold_op"]
        r["so_operador"] = bool(re.fullmatch(r"[A-Z]{2,4}[/‡]?", resp))  # respondeu só o operador, sem expressão
        r["exato"] = r["op"]
    elif t == "dic_cp":
        r["exato"] = texto.strip() == row["gold"]
    return r


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(max(0, c - h) * 100, 1), round(min(1, c + h) * 100, 1))


METRICAS = {"expr": ("exato", "valida", "op", "c0", "c1", "aninha"),
            "expr_fora": ("exato", "valida", "op", "c0", "c1", "aninha"),
            "passo": ("exato", "valida", "op", "c0", "c1", "aninha", "partes_ok", "formato_passo"),
            "hier": ("exato", "valida", "op", "c0", "c1", "aninha", "nivel1_ok"),
            "op": ("op", "so_operador"), "dic_cp": ("exato",)}


def majoritarias(dados, braco):
    """Classe majoritária do treino (sem os reservados) para operador, 1º e 2º componente da raiz, na notação do braço."""
    from collections import Counter
    tab = pd.read_parquet(Path(dados) / "tabela.parquet")
    ev = pd.read_parquet(Path(dados) / "avaliacao_cod.parquet")
    tab = tab[(tab.nivel == "L2") & ~tab.char.isin(set(ev[ev.split == "reservado"].char))]
    dic = pd.read_parquet(Path(dados) / "dicionario.parquet")
    nome = dict(zip(dic.codigo, dic.componente))
    cont = {"op": Counter(), "c0": Counter(), "c1": Counter()}
    for x, comps in zip(tab.expr, tab.componentes):
        a = E.ler(x)
        if braco == "zh":
            a = E.trocar(a, list(comps) if comps is not None else [nome[k] for k in E.folhas(a)])
        op, c0, c1 = E.raiz(a)
        for k, v in (("op", op), ("c0", c0), ("c1", c1)):
            if v is not None:
                cont[k][v] += 1
    return {k: c.most_common(1)[0][0] for k, c in cont.items()}


def resumir(df, maj=None):
    out = {}
    for (split, tarefa), g in df.groupby(["split", "tarefa"]):
        if tarefa == "geral":
            continue
        d = {"n": len(g)}
        if maj and tarefa in ("expr", "expr_fora", "passo", "hier", "op") and "gold_op_" in g:
            for k in ("op", "c0", "c1"):
                if tarefa == "op" and k != "op":
                    continue
                acertos = int((g[f"gold_{k}_"] == maj[k]).sum())
                d[f"maj_{k}"] = {"k": acertos, "pct": round(100 * acertos / len(g), 1), "ic95": wilson(acertos, len(g)),
                                 "classe": maj[k]}
        for m in METRICAS.get(tarefa, ()):
            if m in g and g[m].notna().any():
                k = int(sum(bool(v) for v in g[m] if v is not None and v == v))
                d[m] = {"k": k, "pct": round(100 * k / len(g), 1), "ic95": wilson(k, len(g))}
        out[f"{split}/{tarefa}"] = d
        # quebra por profundidade do gabarito: 1 nível × 2+ níveis
        if tarefa in ("expr", "passo", "hier") and "prof" in g:
            for rot, sub in (("1 nível", g[g.prof == 1]), ("2+ níveis", g[g.prof >= 2])):
                if len(sub):
                    dd = {"n": len(sub)}
                    for m in ("exato", "c1", "aninha", "nivel1_ok"):
                        if m in sub and sub[m].notna().any():
                            k = int(sum(bool(v) for v in sub[m] if v is not None and v == v))
                            dd[m] = {"k": k, "pct": round(100 * k / len(sub), 1), "ic95": wilson(k, len(sub))}
                    out[f"{split}/{tarefa}/{rot}"] = dd
    return out


# ---------------------------------------------------------------- treino

def treinar(model, tok, corpus, a, mask_id, extra_params, log, ckpt, prazo, fim_epoca=None):
    dev = torch.device(DEV)
    epocas = sorted(corpus.epoca.unique())[:a.epocas]
    enc = {}
    for ep in epocas:
        g = corpus[corpus.epoca == ep]
        lst = []
        for q, ans, fixa in zip(g.prompt, g.answer, g.resposta_fixa):
            p = chat_ids(tok, q)
            body = tok.encode(ans, add_special_tokens=False) + [tok.eos_token_id]
            body += [tok.eos_token_id] * max(0, int(fixa) - len(body))
            lst.append((p + body, len(p)))
        enc[ep] = lst
    lora = [p for p in model.parameters() if p.requires_grad]
    grupos = [{"params": lora, "lr": a.lr}]
    if extra_params:
        grupos.append({"params": extra_params, "lr": a.lr_codigos})
    params = lora + list(extra_params)
    opt = torch.optim.AdamW(grupos, weight_decay=0.0, betas=(0.9, 0.95))
    lr_base = [g["lr"] for g in opt.param_groups]
    fp16 = dtype_auto() == torch.float16
    scaler = torch.amp.GradScaler("cuda" if DEV != "cpu" else "cpu", enabled=fp16)
    passos_ep = {ep: math.ceil(math.ceil(len(enc[ep]) / a.batch) / a.accum) for ep in epocas}
    total = sum(passos_ep.values())
    warm = max(1, int(0.03 * total))
    sched = lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    nomes = {id(p): n for n, p in model.named_parameters()}
    salvaveis = {nomes.get(id(p), f"extra{i}"): p for i, p in enumerate(params)}
    inicio, min_antes = 0, 0.0
    if (ckpt / "estado.pt").exists():
        st = torch.load(ckpt / "estado.pt", map_location="cpu", weights_only=False)
        with torch.no_grad():
            for n, p in salvaveis.items():
                p.copy_(st["params"][n].to(p.device))
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        inicio, min_antes = st["step"], st["min"]
        print(f"  retomando do passo {inicio} ({min_antes:.0f} min já feitos)", flush=True)

    def salvar(step, minutos):
        ckpt.mkdir(parents=True, exist_ok=True)
        tmp = ckpt / "estado.pt.tmp"
        torch.save({"params": {n: p.detach().cpu() for n, p in salvaveis.items()}, "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "step": step, "min": minutos}, tmp)
        os.replace(tmp, ckpt / "estado.pt")

    model.train()
    step, run, t0 = 0, [], time.time()
    minutos = lambda: min_antes + (time.time() - t0) / 60
    print(f"  {sum(len(v) for v in enc.values())} exemplos em {len(epocas)} épocas, {total} passos, "
          f"{'fp16' if fp16 else dtype_auto()}", flush=True)
    for ep in epocas:
        perdas_ep = []
        bl = lotes_por_tamanho(enc[ep], a.batch, random.Random(a.seed * 1000 + int(ep)))
        for k in range(0, len(bl), a.accum):
            if step < inicio:
                step += 1
                continue
            for g, lr0 in zip(opt.param_groups, lr_base):
                g["lr"] = lr0 * sched(step)
            grupo = bl[k:k + a.accum]
            for b in grupo:
                rows = [enc[ep][i] for i in b]
                L = max(len(r[0]) for r in rows)
                ids = torch.full((len(rows), L), tok.eos_token_id, dtype=torch.long)
                for i, r in enumerate(rows):
                    ids[i, :len(r[0])] = torch.tensor(r[0])
                plen = torch.tensor([r[1] for r in rows])
                with autocast():
                    loss = sft_loss(model, ids.to(dev), plen.to(dev), mask_id, False) / len(grupo)
                scaler.scale(loss).backward()
                run.append(loss.item() * len(grupo))
                perdas_ep.append(run[-1])
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step == inicio + 10:
                seg = (time.time() - t0) / 10
                print(f"  {seg:.1f} s por passo: previsão de {(total - step) * seg / 3600:.1f} h até o fim do treino", flush=True)
            if step % 25 == 0 or step == total:
                rec = {"step": step, "epoca": int(ep) + 1, "loss": float(np.mean(run)), "min": round(minutos(), 1)}
                run = []
                print("  " + json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if not math.isfinite(rec["loss"]):
                    raise SystemExit("perda não finita: veja o log")
            if step < total and (step % a.salvar_cada == 0 or time.time() > prazo):
                salvar(step, minutos())
                if time.time() > prazo:
                    raise SemTempo(f"prazo da sessão: estado salvo no passo {step}/{total}")
        # fim da época: o estado salvo é exatamente o desta época; a avaliação parcial pode ser retomada
        if fim_epoca is not None and step >= inicio and not fim_epoca(int(ep) + 1, step, avaliar_agora=False):
            salvar(step, minutos())
            model.eval()
            opt.zero_grad(set_to_none=True)
            gc.collect()
            if DEV != "cpu":
                torch.cuda.empty_cache()
            fim_epoca(int(ep) + 1, step, avaliar_agora=True, perda=float(np.mean(perdas_ep)) if perdas_ep else None)
            model.train()
    return {"steps": total, "train_minutes": round(minutos(), 1)}


# ---------------------------------------------------------------- avaliação

def avaliar(model, tok, ev, braco, mask_id, batch, prazo, parcial):
    model.eval()
    feitos = pd.read_parquet(parcial) if parcial.exists() else pd.DataFrame()
    ja = set(feitos.get("idx", []))
    rows = feitos.to_dict("records") if len(feitos) else []
    grupos = {}
    for i, r in ev.iterrows():
        if i in ja:
            continue
        q = r["prompt"]
        if braco == "zh" and r["tarefa"] == "dic_cp":
            continue  # o braço zh não tem códigos
        if braco == "zh" and r.get("prompt_zh"):
            q = r["prompt_zh"]
        if r["tarefa"] == "dic_cp":
            q = q.format(k=E.codigo(r["codigo"], braco))
        ids = chat_ids(tok, q)
        grupos.setdefault((len(ids), int(r["gen"])), []).append((i, ids))
    t0, n = time.time(), 0
    for (_, gen), g in sorted(grupos.items()):
        for k in range(0, len(g), batch):
            if time.time() > prazo:
                pd.DataFrame(rows).to_parquet(parcial, index=False)
                raise SemTempo("prazo da sessão durante a avaliação: o que já foi gerado está salvo")
            chunk = g[k:k + batch]
            out = gerar(model, torch.tensor([ids for _, ids in chunk], device=DEV), mask_id, False,
                        gen_length=gen, block=32, steps=gen)
            for (i, _), o in zip(chunk, out):
                texto = tok.decode(o, skip_special_tokens=True).strip()
                row = ev.loc[i].to_dict()
                gold = row.get("gold_zh") if braco == "zh" and row.get("gold_zh") else row.get("gold")
                zh = braco == "zh" and row.get("gold_zh")
                niveis = {"gold_op_": row.get("gold_op"), "gold_c0_": row.get("gold_c0_zh" if zh else "gold_c0"),
                          "gold_c1_": row.get("gold_c1_zh" if zh else "gold_c1")}
                rows.append({"idx": i, **{c: row.get(c) for c in ("char", "split", "tipo", "tarefa", "codigo", "prof")},
                             "gold": gold, **niveis, "resposta": texto, **pontuar(row, texto, braco)})
            n += len(chunk)
        print(f"  avaliação: {n + len(ja)}/{len(ev)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        pd.DataFrame(rows).to_parquet(parcial, index=False)
    return pd.DataFrame(rows)


def subconjunto_epoca(ev, n, n_dic, tarefas):
    """Itens fixos para a avaliação ao fim de cada época: n caracteres do teto e n reservados (metade 1 nível, metade
    2+ níveis), nas tarefas pedidas, e n_dic códigos do dicionário."""
    partes = []
    for split in ("treino", "reservado"):
        base = ev[(ev.split == split) & (ev.tarefa == "expr")].drop_duplicates("char")
        um = base[base.prof == 1].char.tolist()[: n // 2]
        dois = base[base.prof >= 2].char.tolist()[: n - n // 2]
        escolhidos = set(um + dois)
        partes.append(ev[(ev.split == split) & ev.tarefa.isin(tarefas) & ev.char.isin(escolhidos)])
    partes.append(ev[ev.tarefa == "dic_cp"].head(n_dic))
    return pd.concat(partes)


def plano_epocas(model, tok, ev_ep, nb, mask_id, a, out, runs, nome, codigos, cod, maj, log):
    """Devolve a função chamada pelo treino ao fim de cada época: salva o adaptador da época (opcional), avalia o
    subconjunto fixo e grava uma linha em progresso_<nome>.jsonl."""
    pasta = out / f"epocas_{nome}"
    pasta.mkdir(parents=True, exist_ok=True)
    prog = out / f"progresso_{nome}.jsonl"

    def feitas():
        if not prog.exists():
            return set()
        return {json.loads(l)["epoca"] for l in prog.read_text().splitlines() if l.strip()}

    def fim_epoca(ep, step, avaliar_agora, perda=None):
        if not avaliar_agora:
            return ep in feitas()
        if a.salvar_epocas:
            dest = runs / f"{nome}_epocas" / f"ep{ep:02d}"
            if not (dest / "adapter_config.json").exists():
                dest.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(dest)
                if cod is not None:
                    torch.save({"E": cod.E.detach().cpu(), "W": cod.W.detach().cpu(), "codigos": codigos}, dest / "codigos.pt")
        t0 = time.time()
        df = avaliar(model, tok, ev_ep, nb, mask_id, a.eval_batch, a.prazo, pasta / f"parcial_ep{ep:02d}.parquet")
        df.to_parquet(pasta / f"respostas_ep{ep:02d}.parquet", index=False)
        (pasta / f"parcial_ep{ep:02d}.parquet").unlink(missing_ok=True)
        met = resumir(df, maj)
        perdas = [perda] if perda is not None else []
        if not perdas and (out / f"log_{nome}.jsonl").exists():
            for l in (out / f"log_{nome}.jsonl").read_text().splitlines():
                try:
                    r = json.loads(l)
                except ValueError:
                    continue
                if r.get("epoca") == ep:
                    perdas.append(r["loss"])
        rec = {"epoca": ep, "step": step, "loss": round(float(np.mean(perdas)), 4) if perdas else None,
               "eval_min": round((time.time() - t0) / 60, 1),
               "metricas": {k: {m: x["pct"] for m, x in v.items() if isinstance(x, dict) and not m.startswith("maj_")}
                            | {"n": v["n"]} for k, v in met.items()}}
        with open(prog, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        m = rec["metricas"]
        resumo = []
        for k in ("treino/expr", "treino/hier", "reservado/expr", "reservado/hier", "dicionario/dic_cp"):
            if k in m:
                resumo.append(f"{k} exato {m[k].get('exato')}% op {m[k].get('op', '-')}% c1 {m[k].get('c1', '-')}%")
        for k in ("treino/expr/2+ níveis", "reservado/expr/2+ níveis"):
            if k in m:
                resumo.append(f"{k} exato {m[k].get('exato')}%")
        print(f"  === época {ep} (perda média {rec['loss']}, avaliação {rec['eval_min']} min):\n    " + "\n    ".join(resumo),
              flush=True)
        return True

    return fim_epoca


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--braco", choices=("tok", "txt", "zh", "tok_h", "zh_h"), required=True,
                   help="tok/zh/txt; _h = variante com a decomposição de cima para baixo")
    p.add_argument("--dados", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--runs", required=True)
    p.add_argument("--repo", default=MODELOS["llada"]["repo"])
    p.add_argument("--epocas", type=int, default=4)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lr-codigos", type=float, default=2e-4, help="lr das linhas novas do embedding e da cabeça (tok)")
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--precisao", choices=("auto", "4bit"), default="auto")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true", help="48 exemplos, 1 época, 3 itens por tarefa na avaliação")
    p.add_argument("--prazo", type=float, default=float("inf"))
    p.add_argument("--salvar-cada", type=int, default=100)
    p.add_argument("--avaliar-epocas", type=int, default=32,
                   help="avaliação ao fim de cada época: n caracteres do teto e n reservados (0 desliga)")
    p.add_argument("--tarefas-epocas", default="expr,hier", help="tarefas da avaliação por época")
    p.add_argument("--dic-epocas", type=int, default=20, help="códigos do dicionário na avaliação por época")
    p.add_argument("--tag", default="", help="sufixo do nome da rodada (ex.: ep10), para não misturar com rodadas anteriores")
    p.add_argument("--salvar-epocas", action="store_true", help="guarda o adaptador de cada época em runs/<nome>_epocas/")
    a = p.parse_args(argv)
    cfg = dict(MODELOS["llada"], repo=a.repo)
    nome = f"llada_cod_{a.braco}_s{a.seed}" + (f"_{a.tag}" if a.tag else "") + ("_dry" if a.dry_run else "")
    out, runs = Path(a.out), Path(a.runs)
    out.mkdir(parents=True, exist_ok=True)
    resumo_path = out / "resumo_cod.json"
    todos = json.loads(resumo_path.read_text()) if resumo_path.exists() else {}
    if nome in todos:
        print(f"--- {nome} já avaliado")
        return todos[nome]
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dados = Path(a.dados)
    corpus = pd.read_parquet(dados / f"corpus_{a.braco}.parquet")
    ev = pd.read_parquet(dados / "avaliacao_cod.parquet")
    ev = ev.astype(object).where(ev.notna(), None)
    codigos = json.loads((dados / "codigos.json").read_text())
    nb = a.braco.split("_")[0]  # notação: tok, txt ou zh
    if nb == "zh":
        ev = ev[ev.tarefa != "dic_cp"]
    if not a.braco.endswith("_h"):
        ev = ev[ev.tarefa != "hier"]
    ev_ep = subconjunto_epoca(ev, a.avaliar_epocas, a.dic_epocas, a.tarefas_epocas.split(",")) if a.avaliar_epocas else None
    if a.dry_run:
        corpus = corpus[corpus.epoca.isin([0, 1])].groupby(["epoca", "tarefa"]).head(3)
        ev = ev.groupby(["split", "tarefa"]).head(3)
        ev_ep = ev_ep.groupby(["split", "tarefa"]).head(2) if ev_ep is not None else None
        a.epocas = 2
    print(f"=== {nome}: {len(corpus)} exemplos de treino, {len(ev)} itens de avaliação", flush=True)
    model, tok, mask_id = carregar(cfg, a.precisao)
    adapter = runs / nome
    info = {}
    if (adapter / "adapter_config.json").exists():
        from peft import PeftModel
        if nb == "tok":
            instalar_codigos(model, tok, codigos, torch.load(adapter / "codigos.pt", map_location="cpu"))
        model = PeftModel.from_pretrained(model, adapter)
        info["adaptador_reaproveitado"] = True
        print(f"--- adaptador já treinado em {adapter}: só avaliação", flush=True)
    else:
        cod = instalar_codigos(model, tok, codigos) if nb == "tok" else None
        model, n = add_lora(model, cfg, a.lora_r, a.lora_alpha)
        info["camadas_lora"] = n
        extra = list(cod.parameters()) if cod is not None else []
        ckpt = runs / f"{nome}_retomada"
        with open(out / f"log_{nome}.jsonl", "a") as log:
            fim = None
            if ev_ep is not None and len(ev_ep):
                print(f"--- avaliação por época: {len(ev_ep)} itens ({a.tarefas_epocas}; dicionário {a.dic_epocas})", flush=True)
                fim = plano_epocas(model, tok, ev_ep, nb, mask_id, a, out, runs, nome, codigos, cod,
                                   majoritarias(dados, nb), log)
            try:
                info.update(treinar(model, tok, corpus, a, mask_id, extra, log, ckpt, a.prazo, fim))
            except SemTempo as ex:
                print("---", ex, flush=True)
                sys.exit(3)
        adapter.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(adapter)
        if cod is not None:
            torch.save({"E": cod.E.detach().cpu(), "W": cod.W.detach().cpu(), "codigos": codigos}, adapter / "codigos.pt")
        shutil.rmtree(ckpt, ignore_errors=True)
    gc.collect()
    if DEV != "cpu":
        torch.cuda.empty_cache()
    t0 = time.time()
    try:
        df = avaliar(model, tok, ev, nb, mask_id, a.eval_batch, a.prazo, out / f"parcial_{nome}.parquet")
    except SemTempo as ex:
        print("---", ex, flush=True)
        sys.exit(3)
    df.to_parquet(out / f"respostas_{nome}.parquet", index=False)
    (out / f"parcial_{nome}.parquet").unlink(missing_ok=True)
    maj = majoritarias(dados, nb)
    todos[nome] = {"metricas": resumir(df, maj), "majoritaria": maj, **info, "eval_minutes": round((time.time() - t0) / 60, 1),
                   "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] or ["cpu"],
                   "config": {k: v for k, v in vars(a).items() if k not in ("dados", "out", "runs")}}
    resumo_path.write_text(json.dumps(todos, ensure_ascii=False, indent=2, default=float))
    for k, v in todos[nome]["metricas"].items():
        print(f"  {k}: " + ", ".join(f"{m} {x['pct']}%" for m, x in v.items() if isinstance(x, dict)), flush=True)
    return todos[nome]


if __name__ == "__main__":
    main()
