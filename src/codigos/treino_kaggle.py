"""Ajuste fino LoRA no SWPC (receita do braço A do monitor) para LLaDA-8B-Instruct e Dream-v0-Instruct-7B, no Kaggle (2×T4).

Receita (a mesma do monitor, treino_bracos.py): só a tarefa "caractere -> expressão", todos os caracteres compostos fora
dos 312 reservados, 10 épocas, LoRA r=32 / alpha=64 nos blocos, lr 2e-4, lote 8 × 2, perda de SFT do LLaDA (a pergunta
nunca é mascarada; as fichas da resposta e o preenchimento de EOS são mascarados com probabilidade t e previstos; a perda
é normalizada pelo tamanho da resposta), e a resposta preenchida com EOS até 64 fichas, a tela da geração: é o que ensina
o modelo a parar.

Mudanças em relação ao monitor:
- precisão: fp16 nas T4 (sem bf16), com o modelo dividido entre as duas GPUs e GradScaler; bf16 numa A100/L4;
- Dream: mesma perda, com a previsão deslocada de uma posição (o Dream prevê a ficha i na posição i-1, herança do Qwen);
- avaliação por nível com o papel (semântico × fonético pelo marcador) e a classe majoritária ao lado (niveis.py).

Avaliação: geração gulosa (temperatura 0), 64 fichas em 2 blocos de 32, 64 passos, remasking por baixa confiança, nos 312
reservados e em 300 caracteres de treino.

Uso: python treino_kaggle.py --modelo llada --braco A_esp --dados dados/ --out resultados/ --runs runs/
"""
import argparse
import gc
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from niveis import majoritaria, pontuar, resumo

MODELOS = {
    "llada": {"repo": "GSAI-ML/LLaDA-8B-Instruct", "mask": 126336, "desloca": False,
              "lora": ("q_proj", "k_proj", "v_proj", "attn_out", "ff_proj", "up_proj", "ff_out"), "bloco": ".blocks."},
    "dream": {"repo": "Dream-org/Dream-v0-Instruct-7B", "mask": None, "desloca": True,
              "lora": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"), "bloco": ".layers."},
}


DEV = "cuda:0" if torch.cuda.is_available() else "cpu"  # CPU só para o teste de fumaça com modelos minúsculos


def dtype_auto():
    if DEV == "cpu":
        return torch.bfloat16
    # bf16 só com suporte nativo (Ampere ou mais nova). Na T4 o PyTorch diz que há bf16 porque conta a emulação, que deixa
    # o treino ~8x mais lento (Kaggle, versão 3: 35 s por passo).
    return torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16


def autocast():
    return torch.autocast("cuda" if DEV != "cpu" else "cpu", dtype=dtype_auto())


def carregar(cfg, precisao):
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg["repo"], trust_remote_code=True)
    dt = dtype_auto()
    kw = dict(trust_remote_code=True, torch_dtype=dt, low_cpu_mem_usage=True)
    if precisao == "4bit":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=dt, bnb_4bit_use_double_quant=True)
        kw["device_map"] = {"": 0}
    elif torch.cuda.device_count() > 1:
        # dividido entre as GPUs; sobra memória em cada uma para ativações e para a geração
        n = torch.cuda.device_count()
        gib = int(torch.cuda.get_device_properties(0).total_memory / 2**30)
        kw["device_map"] = "auto"
        # T4: 14 GiB por GPU; 10 + 10 cabem o LLaDA (8B, ~15 GiB em fp16) e o Dream, com ~4 GiB livres em cada para ativações.
        # Com 8 + 8 (versão anterior) o LLaDA não cabia e parte ia para o disco.
        kw["max_memory"] = {i: f"{gib - 4}GiB" for i in range(n)}
    else:
        kw["device_map"] = {"": 0 if DEV != "cpu" else "cpu"}
    model = AutoModel.from_pretrained(cfg["repo"], **kw)
    fora = sorted({str(v) for v in getattr(model, "hf_device_map", {}).values() if not isinstance(v, int)} - {"cpu"} if DEV == "cpu"
                  else {str(v) for v in getattr(model, "hf_device_map", {}).values() if not isinstance(v, int)})
    if fora:
        raise SystemExit(f"o modelo não coube nas GPUs (partes em {fora}); use --precisao 4bit")
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False  # Dream: sem cache de chaves (difusão vê a sequência inteira a cada passo)
    mask = cfg["mask"] if cfg["mask"] is not None else tok.mask_token_id
    eos = tok.eos_token_id
    print(f"  {cfg['repo']} | {dt} | {precisao} | mapa: {sorted({str(v) for v in getattr(model, 'hf_device_map', {'': 0}).values()})}"
          f" | máscara {mask} | eos {eos}", flush=True)
    return model, tok, mask


def add_lora(model, cfg, r, alpha):
    from peft import LoraConfig, get_peft_model
    alvos = [n for n, m in model.named_modules() if cfg["bloco"] in n and n.split(".")[-1] in cfg["lora"]
             and (isinstance(m, nn.Linear) or m.__class__.__name__ == "Linear4bit")]
    try:
        model.model.set_activation_checkpointing("whole_layer")  # LLaDA (código do OLMo)
    except Exception:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    emb = max((m for m in model.modules() if isinstance(m, nn.Embedding)), key=lambda m: m.num_embeddings)
    model = get_peft_model(model, LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, bias="none", target_modules=alvos))
    emb.register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # pesos do LoRA em fp32; o resto roda em fp16/bf16 sob autocast
    return model, len(alvos)


def chat_ids(tok, prompt):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    return tok(text)["input_ids"]


def logits_de(model, ids, desloca):
    out = model(input_ids=ids).logits
    if desloca:  # Dream: a posição i-1 prevê a ficha i
        out = torch.cat([out[:, :1], out[:, :-1]], dim=1)
    return out


def sft_loss(model, ids, plen, mask_id, desloca, eps=1e-3):
    b, l = ids.shape
    t = torch.rand(b, device=ids.device)
    p_mask = ((1 - eps) * t + eps)[:, None].expand(b, l)
    prompt = torch.arange(l, device=ids.device)[None, :] < plen[:, None]
    masked = (torch.rand((b, l), device=ids.device) < p_mask) & ~prompt
    noisy = torch.where(masked, torch.full_like(ids, mask_id), ids)
    logits = logits_de(model, noisy, desloca).to(ids.device)
    answer_len = (~prompt).sum(1, keepdim=True).expand(b, l)
    ce = F.cross_entropy(logits[masked].float(), ids[masked], reduction="none") / p_mask[masked]
    return (ce / answer_len[masked]).sum() / b


def lotes_por_tamanho(encoded, size, rng):
    order = sorted(range(len(encoded)), key=lambda i: (len(encoded[i][0]), rng.random()))
    out = [order[i:i + size] for i in range(0, len(order), size)]
    rng.shuffle(out)
    return out


class SemTempo(Exception):
    """O prazo da sessão chegou: o estado foi salvo e a execução continua na próxima sessão."""


def treinar(model, tok, data, a, mask_id, desloca, log, ckpt, prazo):
    dev = torch.device(DEV)  # entrada na primeira GPU; com o modelo dividido, o accelerate leva as ativações adiante
    encoded = []
    for q, ans in zip(data.prompt, data.answer):
        p = chat_ids(tok, q)
        body = tok.encode(ans, add_special_tokens=False) + [tok.eos_token_id]
        body += [tok.eos_token_id] * max(0, a.resposta_fixa - len(body))
        encoded.append((p + body, len(p)))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    fp16 = dtype_auto() == torch.float16
    scaler = torch.amp.GradScaler("cuda" if DEV != "cpu" else "cpu", enabled=fp16)
    steps_ep = math.ceil(math.ceil(len(encoded) / a.batch) / a.accum)
    total = steps_ep * a.epochs
    warm = max(1, int(0.03 * total))
    sched = lambda s: (s + 1) / warm if s < warm else 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    treino_params = {n: p for n, p in model.named_parameters() if p.requires_grad}
    inicio, min_antes = 0, 0.0
    if (ckpt / "estado.pt").exists():
        st = torch.load(ckpt / "estado.pt", map_location="cpu", weights_only=False)
        with torch.no_grad():
            for n, p in treino_params.items():
                p.copy_(st["lora"][n].to(p.device))
        opt.load_state_dict(st["opt"])
        scaler.load_state_dict(st["scaler"])
        inicio, min_antes = st["step"], st["min"]
        print(f"  retomando do passo {inicio} ({min_antes:.0f} min já feitos)", flush=True)

    def salvar(step, minutos):
        ckpt.mkdir(parents=True, exist_ok=True)
        tmp = ckpt / "estado.pt.tmp"
        torch.save({"lora": {n: p.detach().cpu() for n, p in treino_params.items()}, "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(), "step": step, "min": minutos}, tmp)
        os.replace(tmp, ckpt / "estado.pt")

    model.train()
    step, run, t0 = 0, [], time.time()
    minutos = lambda: min_antes + (time.time() - t0) / 60
    print(f"  {len(encoded)} exemplos, {total} passos ({steps_ep} por época), {'fp16' if fp16 else dtype_auto()}", flush=True)
    for ep in range(a.epochs):
        bl = lotes_por_tamanho(encoded, a.batch, random.Random(a.seed * 1000 + ep))  # mesma ordem ao retomar
        for k in range(0, len(bl), a.accum):
            if step < inicio:
                step += 1
                continue
            for g in opt.param_groups:
                g["lr"] = a.lr * sched(step)
            grupo = bl[k:k + a.accum]
            for b in grupo:
                rows = [encoded[i] for i in b]
                L = max(len(r[0]) for r in rows)
                ids = torch.full((len(rows), L), tok.eos_token_id, dtype=torch.long)
                for i, r in enumerate(rows):
                    ids[i, :len(r[0])] = torch.tensor(r[0])
                plen = torch.tensor([r[1] for r in rows])
                with autocast():
                    loss = sft_loss(model, ids.to(dev), plen.to(dev), mask_id, desloca) / len(grupo)
                scaler.scale(loss).backward()
                run.append(loss.item() * len(grupo))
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
                rec = {"step": step, "epoch": ep + 1, "loss": float(np.mean(run)), "min": round(minutos(), 1),
                       "escala": scaler.get_scale() if fp16 else None}
                run = []
                print("  " + json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if not math.isfinite(rec["loss"]):
                    raise SystemExit("perda não finita: veja o log (no fp16, tente --precisao 4bit ou uma GPU com bf16)")
            if step < total and (step % a.salvar_cada == 0 or time.time() > prazo):
                salvar(step, minutos())
                if time.time() > prazo:
                    raise SemTempo(f"prazo da sessão: estado salvo no passo {step}/{total}")
    return {"steps": total, "train_minutes": round(minutos(), 1)}


@torch.no_grad()
def gerar(model, prompts, mask_id, desloca, gen_length=64, block=32, steps=64):
    x = torch.full((prompts.shape[0], prompts.shape[1] + gen_length), mask_id, dtype=torch.long, device=prompts.device)
    x[:, :prompts.shape[1]] = prompts
    n_blocks, per_block = gen_length // block, steps // (gen_length // block)
    for bk in range(n_blocks):
        lo, hi = prompts.shape[1] + bk * block, prompts.shape[1] + (bk + 1) * block
        for s in range(per_block):
            mask = x == mask_id
            mask[:, hi:] = False
            with autocast():
                logits = logits_de(model, x, desloca).to(x.device)
            x0 = logits.argmax(-1)
            conf = torch.gather(F.softmax(logits.float(), -1), -1, x0[..., None])[..., 0]
            conf = torch.where(mask, conf, torch.tensor(-np.inf, device=x.device))
            left = int(mask[:, lo:hi].sum(1).max())
            if left == 0:
                break
            k = max(1, math.ceil(left / (per_block - s)))
            pick = conf.topk(k, dim=-1).indices
            fill = torch.zeros_like(mask).scatter_(1, pick, True) & mask
            x = torch.where(fill, x0, x)
    return x[:, prompts.shape[1]:]


def avaliar(model, tok, ev, mask_id, desloca, batch, prazo=float("inf")):
    model.eval()
    rows = []
    grupos = {}
    for i, q in enumerate(ev.prompt):
        ids = chat_ids(tok, q)
        grupos.setdefault(len(ids), []).append((i, ids))  # mesmo tamanho de pergunta: sem preenchimento no lote
    feitos, t0 = 0, time.time()
    for g in grupos.values():
        for k in range(0, len(g), batch):
            if time.time() > prazo:
                raise SemTempo("prazo da sessão durante a avaliação: o adaptador está salvo, a avaliação recomeça na próxima")
            chunk = g[k:k + batch]
            out = gerar(model, torch.tensor([ids for _, ids in chunk], device=DEV), mask_id, desloca)
            for (i, _), o in zip(chunk, out):
                texto = tok.decode(o, skip_special_tokens=True).strip()
                row = ev.iloc[i].to_dict()
                rows.append({"char": row["char"], "split": row["split"], "tipo": row["tipo"],
                             **{k_: row[k_] for k_ in row if k_.startswith("gold")}, "resposta": texto, **pontuar(row, texto)})
            feitos += len(chunk)
        print(f"  avaliação: {feitos}/{len(ev)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--modelo", choices=list(MODELOS), required=True)
    p.add_argument("--braco", default="A_esp", help="SWPC: A (expressões como na planilha) ou A_esp (com espaços); SWWC: W ou W_esp")
    p.add_argument("--dados", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--runs", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--resposta-fixa", type=int, default=64)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--eval-batch", type=int, default=8)
    p.add_argument("--precisao", choices=("auto", "4bit"), default="auto", help="auto = bf16 (A100/L4) ou fp16 (T4)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--so-base", action="store_true", help="só avalia o modelo sem treino")
    p.add_argument("--dry-run", action="store_true", help="16 exemplos, 1 época, 16 itens de avaliação")
    p.add_argument("--prazo", type=float, default=float("inf"), help="hora (time.time()) em que salvar e sair com código 3")
    p.add_argument("--salvar-cada", type=int, default=100, help="passos entre os pontos de retomada")
    a = p.parse_args(argv)
    cfg = MODELOS[a.modelo]
    nome = f"{a.modelo}_{'base' if a.so_base else a.braco}_s{a.seed}" + ("_dry" if a.dry_run else "")
    out, runs = Path(a.out), Path(a.runs)
    out.mkdir(parents=True, exist_ok=True)
    resumo_path = out / "resumo.json"
    todos = json.loads(resumo_path.read_text()) if resumo_path.exists() else {}
    if nome in todos:
        print(f"--- {nome} já avaliado:", json.dumps(todos[nome].get("reservado"), ensure_ascii=False))
        return todos[nome]
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    data = pd.read_parquet(Path(a.dados) / f"treino_{a.braco}.parquet")
    ev = pd.read_parquet(Path(a.dados) / ("avaliacao_W.parquet" if a.braco.startswith("W") else "avaliacao.parquet"))
    ev = ev.astype(object).where(ev.notna(), None)
    maj = majoritaria([x.split("=", 1)[1] for x in data.answer])
    if a.dry_run:
        data, ev, a.epochs = data.sample(16, random_state=0), ev.groupby("split").head(8), 1
    print(f"=== {nome}: {len(data)} exemplos de treino, {len(ev)} de avaliação; ex.: {data.answer.iloc[0]}", flush=True)
    model, tok, mask_id = carregar(cfg, a.precisao)
    info = {}
    if not a.so_base:
        adapter = runs / nome
        if (adapter / "adapter_config.json").exists():
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter)
            info["adaptador_reaproveitado"] = True
            print(f"--- adaptador já treinado em {adapter}: só avaliação", flush=True)
        else:
            model, n = add_lora(model, cfg, a.lora_r, a.lora_alpha)
            info["camadas_lora"] = n
            ckpt = runs / f"{nome}_retomada"
            with open(out / f"log_{nome}.jsonl", "a") as log:
                try:
                    info.update(treinar(model, tok, data, a, mask_id, cfg["desloca"], log, ckpt, a.prazo))
                except SemTempo as ex:
                    print("---", ex, flush=True)
                    sys.exit(3)
            if not a.dry_run:
                model.save_pretrained(adapter)
            shutil.rmtree(ckpt, ignore_errors=True)
    gc.collect()
    if DEV != "cpu":
        torch.cuda.empty_cache()
    t0 = time.time()
    try:
        df = avaliar(model, tok, ev, mask_id, cfg["desloca"], a.eval_batch, a.prazo)
    except SemTempo as ex:
        print("---", ex, flush=True)
        sys.exit(3)
    df.to_parquet(out / f"respostas_{nome}.parquet", index=False)
    todos[nome] = {**resumo(df, maj), **info, "eval_minutes": round((time.time() - t0) / 60, 1),
                   "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] or ["cpu"],
                   "dtype": str(dtype_auto()), "config": {k: v for k, v in vars(a).items() if k not in ("dados", "out", "runs")}}
    resumo_path.write_text(json.dumps(todos, ensure_ascii=False, indent=2, default=float))
    print(json.dumps({nome: todos[nome]["reservado"] if "reservado" in todos[nome] else todos[nome]}, ensure_ascii=False, default=float), flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return todos[nome]


if __name__ == "__main__":
    main()
