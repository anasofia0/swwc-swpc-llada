"""Protocolo XS-BNF v0.1 (seção 3) com os modelos do treino_kaggle.py: LLaDA ou Dream, base (B0) ou com adaptador LoRA.

Geração como no protocolo e no notebook anterior: prompt de sistema do item, tela de 512 tokens em blocos de 32, um token
por passo, remascaramento por baixa confiança, parando depois do bloco em que a resposta termina. Temperatura 0 = gulosa;
> 0 = ruído de Gumbel como na referência do LLaDA. Grava, para cada rodada (temperatura, semente), a pasta
<out>/<nome>_no_think_T<temp>_seed<n>/ com raw.jsonl (retomável), config.yaml e, depois do xsbnf_score.py, predictions.jsonl
e scores.json.

Uso: python protocolo_kaggle.py --modelo llada --nome llada_A_esp_s0 --adaptador runs/llada_A_esp_s0 \
         --testset swpc_....jsonl swwc_....jsonl --scripts PASTA_xsbnf --leakage leak.json --out PASTA --rodadas 0.0:0
"""
import argparse
import contextlib
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import treino_kaggle as T

# braço tok (VF011): os códigos são tokens novos [Kf]; o corretor lê o código sem colchetes e o traduz pela tabela VF011
CODIGO_ENTRE_COLCHETES = re.compile(r"\[([A-Z][a-z](?:↑|↓|_\d+)?|yy)\]")


def sem_colchetes(texto):
    return CODIGO_ENTRE_COLCHETES.sub(r"\1", texto)


def ids_de(tok, system, prompt):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    return tok(tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False))["input_ids"]


def paradas(tok):
    s = {tok.eos_token_id}
    for t in ("<|eot_id|>", "<|im_end|>", "<|endoftext|>"):
        if t in tok.get_vocab():
            s.add(tok.convert_tokens_to_ids(t))
    return s


def n_transfer(n_mask, steps):
    base, resto = divmod(n_mask, steps)
    return [base + (1 if i < resto else 0) for i in range(steps)]


@torch.no_grad()
def gerar(model, tok, ids, mask_id, desloca, stops, tela=512, bloco=32, temp=0.0, seed=0):
    torch.manual_seed(seed)
    p = len(ids)
    x = torch.full((1, p + tela), mask_id, dtype=torch.long, device=T.DEV)
    x[0, :p] = torch.tensor(ids, device=T.DEV)
    stop_t = torch.tensor(sorted(stops), device=T.DEV)
    for b in range(tela // bloco):
        lo, hi = p + b * bloco, p + (b + 1) * bloco
        for k in n_transfer(bloco, bloco):
            with T.autocast():
                logits = T.logits_de(model, x, desloca)
            blk = logits[:, lo:hi].to(x.device)
            if temp == 0:
                g = blk
            else:
                noise = torch.rand(logits.shape, dtype=torch.float64, device=logits.device)[:, lo:hi].to(x.device)
                g = blk.to(torch.float64).exp() / ((-torch.log(noise)) ** temp)
            xb = g.argmax(-1)
            conf = torch.gather(F.softmax(blk.to(torch.float64), -1), -1, xb[..., None])[..., 0]
            conf = torch.where(x[:, lo:hi] == mask_id, conf, torch.tensor(-np.inf, device=x.device, dtype=conf.dtype))
            if k:
                pick = conf[0].topk(k).indices
                x[0, lo + pick] = xb[0, pick]
        if torch.isin(x[0, lo:hi], stop_t).any():
            break
    out = x[0, p:].tolist()
    cut = next((i for i, t in enumerate(out) if t in stops), None)
    out = out[:cut] if cut is not None else [t for t in out if t != mask_id]
    return tok.decode(out, skip_special_tokens=True), {"n_tokens": len(out), "hit_limit": cut is None}


def run_cli(module, argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        module.main(argv)
    return buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", choices=list(T.MODELOS), required=True)
    ap.add_argument("--nome", required=True, help="nome da linha na tabela, ex.: B0-llada, llada_A_esp_s0")
    ap.add_argument("--adaptador", help="pasta do adaptador LoRA (runs/<execução>); sem ele = modelo base")
    ap.add_argument("--codigos", help="codigos.json do braço tok: instala os tokens novos (linhas de codigos.pt do adaptador) "
                                      "e grava a resposta com os códigos sem colchetes (a original fica em raw_output_original)")
    ap.add_argument("--testset", nargs="+", required=True)
    ap.add_argument("--scripts", required=True, help="pasta com xsbnf_score.py, xsbnf_expr.py e equivalences.yaml")
    ap.add_argument("--code-table", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--leakage", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rodadas", nargs="+", default=["0.0:0"], help="temperatura:semente; a principal é 0.0:0")
    ap.add_argument("--tela", type=int, default=512)
    ap.add_argument("--bloco", type=int, default=32)
    ap.add_argument("--prazo", type=float, default=float("inf"))
    ap.add_argument("--limite-itens", type=int, help="só os primeiros N itens (teste rápido)")
    a = ap.parse_args(argv)
    sys.path.insert(0, a.scripts)
    import xsbnf_score as XSS

    items = [json.loads(l) for f in a.testset for l in open(f, encoding="utf-8") if l.strip()]
    if a.limite_itens:
        items = items[:a.limite_itens]
    rodadas = [(float(r.split(":")[0]), int(r.split(":")[1])) for r in a.rodadas]
    pastas = {r: Path(a.out) / f"{a.nome}_no_think_T{r[0]}_seed{r[1]}" for r in rodadas}
    faltam = {}
    for r, d in pastas.items():
        d.mkdir(parents=True, exist_ok=True)
        raw = d / "raw.jsonl"
        feitos = {(x["item_id"], x["phrasing"]) for x in map(json.loads, open(raw, encoding="utf-8"))} if raw.exists() else set()
        faltam[r] = [it for it in items if (it["item_id"], it["phrasing"]) not in feitos]

    cfg = T.MODELOS[a.modelo]
    hardware = "—"
    if any(faltam.values()):
        model, tok, mask_id = T.carregar(cfg, "auto")
        if a.adaptador:
            from peft import PeftModel
            if a.codigos:
                import treino_codigos as TC
                TC.instalar_codigos(model, tok, json.load(open(a.codigos, encoding="utf-8")),
                                    torch.load(Path(a.adaptador) / "codigos.pt", map_location="cpu"))
                model = PeftModel.from_pretrained(model, a.adaptador)  # sem merge: a cabeça e o embedding estão remendados
            else:
                model = PeftModel.from_pretrained(model, a.adaptador).merge_and_unload()
        model.eval()
        stops = paradas(tok)
        hardware = f"{torch.cuda.device_count()}x {torch.cuda.get_device_name(0)}, {T.dtype_auto()}" if T.DEV != "cpu" else "cpu"
        for r, its in faltam.items():
            if not its:
                continue
            print(f"--- {a.nome} T={r[0]} semente {r[1]}: {len(its)} itens", flush=True)
            t0 = time.time()
            with open(pastas[r] / "raw.jsonl", "a", encoding="utf-8") as f:
                for n, it in enumerate(its, 1):
                    if time.time() > a.prazo:
                        print("--- prazo da sessão: respostas salvas; a próxima sessão continua daqui", flush=True)
                        sys.exit(3)
                    txt, info = gerar(model, tok, ids_de(tok, it["system"], it["prompt"]), mask_id, cfg["desloca"], stops,
                                      a.tela, a.bloco, r[0], r[1])
                    extra = {"raw_output_original": txt} if a.codigos else {}
                    f.write(json.dumps({"item_id": it["item_id"], "phrasing": it["phrasing"], "set": it["set"],
                                        "model": a.nome, "mode": "no_think", "seed": r[1], "temperature": r[0],
                                        "raw_output": sem_colchetes(txt) if a.codigos else txt, **extra, **info},
                                       ensure_ascii=False) + "\n")
                    f.flush()
                    if n in (5, 20) or n % 50 == 0 or n == len(its):
                        s = (time.time() - t0) / n
                        print(f"    {n}/{len(its)} ({s:.1f} s/item, faltam ~{s * (len(its) - n) / 60:.0f} min)", flush=True)
        del model
        T.gc.collect()
        if T.DEV != "cpu":
            torch.cuda.empty_cache()

    manifest = json.load(open(a.manifest, encoding="utf-8"))
    for (temp, seed), d in pastas.items():
        cfgp = d / "config.yaml"
        if not cfgp.exists() or hardware != "—":
            cfgp.write_text(
                f"model: {a.nome}\nbase_model: {cfg['repo']}\ncheckpoint: {a.adaptador or 'original (sem treino)'}\n"
                f"mode: no_think\nseed: {seed}\ntemperature: {temp}\n"
                f"decoding: {{sampler: low-confidence remasking, canvas_tokens: {a.tela}, block_length: {a.bloco}, "
                f"steps_per_block: {a.bloco}, stop: after the block containing EOS}}\n"
                f"hardware: \"{hardware}\"\ntestset_version: {manifest['version']}\n"
                "testset_sha256:\n" + "".join(f"  {k}: {v}\n" for k, v in manifest["files"].items()), encoding="utf-8")
        print(run_cli(XSS, ["score", "--testset", *a.testset, "--preds", str(d / "raw.jsonl"), "--out", str(d),
                            "--leakage", a.leakage, "--equivalences", str(Path(a.scripts) / "equivalences.yaml"),
                            "--code-table", a.code_table, "--model", a.nome, "--mode", "no_think",
                            "--seed", str(seed), "--temperature", str(temp), "--token-limit", str(a.tela)]), flush=True)


if __name__ == "__main__":
    main()
