"""Gera entrega/protocolo_kaggle.ipynb e entrega/diffusion_dados_protocolo_xsbnf.zip."""
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
S = HERE.parent
ENT = S / "entrega"
XS = S / "xsbnf"

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

INTRO = """# Protocolo XS-BNF v0.1 no Kaggle (2×T4): SWPC e SWWC separados

Avalia no protocolo do professor Li os modelos do grupo Diffusion, com **SWPC e SWWC separados**, como pediu o professor:

- **SWPC (caracteres):** B0 (modelo sem treino) e os adaptadores treinados só em caracteres (`*_A_esp_s0`), no conjunto SWPC;
- **SWWC (palavras):** B0 e os adaptadores treinados só em palavras (`*_W_esp_s0`), no conjunto SWWC.

Cada conjunto tem sua pasta, seu relatório de vazamento (base e dados de treino daquele conjunto), sua tabela principal e seu
McNemar (B0 do mesmo modelo × adaptador). Modelos: LLaDA-8B-Instruct e Dream-v0-Instruct-7B.

**Conjuntos:** XS-BNF-test-v0.1-draft-d2 (SWPC 136 itens, SWWC 168) e o corretor `xsbnf_score.py`. Os itens que aparecem no
treino saem do T2/T3 da tabela principal, inclusive para o B0. As 9 palavras do SWWC que estão no protocolo ficaram fora do treino
SWWC, mas continuam na planilha base, então saem do T2/T3 do mesmo jeito.

**Geração (seção 3):** prompt de sistema do item, tela de 512 tokens em blocos de 32, um token por passo, parando no bloco em
que a resposta termina. Rodada principal gulosa (T=0, semente 0). A rodada de variância (T=0,7, sementes 0 a 2) custa 3× mais:
fica desligada por padrão (`VARIANCIA`), por causa da cota de GPU.

## Como rodar
1. *Add Input*: `diffusion_dados_protocolo_xsbnf.zip` (Dataset) e os **adaptadores treinados**: a saída do notebook de treino
   (*Your Work*, pasta `treino/runs/`) ou um Dataset com as pastas `llada_A_esp_s0/`, `dream_A_esp_s0/`, `llada_W_esp_s0/`
   (cada uma com `adapter_config.json` e `adapter_model.safetensors`). O notebook procura em todos os Inputs.
2. *Settings*: GPU **T4 ×2**, Internet ligada. *Save & Run All*.
3. O log mostra s/item depois de 5 itens. As respostas são gravadas item a item: se o prazo (`HORAS`) chegar, crie uma
   versão nova com a saída desta como Input e o notebook continua de onde parou.
4. Saída: `/kaggle/working/xsbnf/<versão>/SWPC/` e `.../SWWC/` (uma pasta por modelo e rodada, com `config.yaml`, `raw.jsonl`,
   `predictions.jsonl`, `scores.json` e `leakage_report.md`, como pede a seção 7), `tabela_principal.md` em cada uma e
   `protocolo_resultados.zip`.
"""

CFG = r'''# ---------------- configuração
# (conjunto, modelo, nome na tabela, execução do treino com o adaptador ou None para o base), na ordem de execução.
# SWPC e SWWC separados: cada adaptador só no conjunto em que foi treinado. Os sem adaptador disponível são pulados.
MODELOS_PROTOCOLO = [
    ("SWPC", "llada", "B0-llada", None),
    ("SWPC", "llada", "llada_A_esp_s0", "llada_A_esp_s0"),
    ("SWPC", "dream", "B0-dream", None),
    ("SWPC", "dream", "dream_A_esp_s0", "dream_A_esp_s0"),
    ("SWWC", "llada", "B0-llada", None),
    ("SWWC", "llada", "llada_W_esp_s0", "llada_W_esp_s0"),
    ("SWWC", "dream", "B0-dream", None),
    ("SWWC", "dream", "dream_W_esp_s0", "dream_W_esp_s0"),
]
PRINCIPAL = ["0.0:0"]
VARIANCIA = []           # ["0.7:0", "0.7:1", "0.7:2"] para a rodada de variância (3x o tempo)
HORAS = 11.3
DATASET_DIR = None

import os, sys, glob, json, shutil, subprocess, time, zipfile, io, contextlib
from pathlib import Path
import pandas as pd
INICIO = time.time(); PRAZO = INICIO + HORAS * 3600
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.46,<5", "peft>=0.13,<0.18", "accelerate",
                "openpyxl", "pyyaml", "pypinyin"], check=True)

def _achar():
    for root in ("/kaggle/input", "/content", os.getcwd()):
        for f in glob.glob(f"{root}/**/protocolo_kaggle.py", recursive=True):
            return Path(f).parent
        for z in glob.glob(f"{root}/**/protocolo_kaggle*.zip", recursive=True) + glob.glob(f"{root}/**/diffusion_dados_protocolo_xsbnf*.zip", recursive=True):
            dest = Path("/tmp/protocolo_kaggle"); zipfile.ZipFile(z).extractall(dest)
            return next(dest.rglob("protocolo_kaggle.py")).parent
    raise FileNotFoundError("não achei protocolo_kaggle.py: suba diffusion_dados_protocolo_xsbnf.zip como Input ou ponha o caminho em DATASET_DIR")

D = Path(DATASET_DIR) if DATASET_DIR else _achar()
WORK = Path("/kaggle/working") if os.path.isdir("/kaggle/working") else Path.cwd()
TS = D / "testsets"
MANIFEST = json.loads((TS / "MANIFEST.json").read_text())
VERSAO = MANIFEST["version"]
OUT = WORK / "xsbnf" / VERSAO; OUT.mkdir(parents=True, exist_ok=True)
CONJUNTOS = list(dict.fromkeys(c for c, *_ in MODELOS_PROTOCOLO))
TESTE = {c: str(TS / f"{c.lower()}_{VERSAO}.jsonl") for c in CONJUNTOS}

# retomar: respostas de uma versão anterior deste notebook
for f in glob.glob(f"/kaggle/input/**/xsbnf/{VERSAO}", recursive=True):
    if Path(f).resolve() != OUT.resolve():
        print("retomando de", f); shutil.copytree(f, OUT, dirs_exist_ok=True)

def adaptador(execucao):
    if execucao is None:
        return None
    # em qualquer lugar dos Inputs: saída de um notebook de treino (treino/runs/<execução>/) ou Dataset com os adaptadores
    achados = sorted(glob.glob(f"{WORK}/treino/runs/{execucao}/adapter_config.json") +
                     glob.glob(f"/kaggle/input/**/{execucao}/adapter_config.json", recursive=True))
    if len(achados) > 1:
        print(f"  {execucao}: {len(achados)} cópias; usando {achados[0]}")
    return str(Path(achados[0]).parent) if achados else "faltando"

PLANO = [(c, m, n, adaptador(e)) for c, m, n, e in MODELOS_PROTOCOLO]

# reaproveitar o B0 do LLaDA no SWPC da rodada de 03/12 (conjunto d1, mesma geração: T4 fp16, tela 512, blocos de 32).
# Só os itens com prompt de sistema e prompt idênticos entram; na d2 só o T4 mudou, e ele é gerado de novo.
ANT = D / "anteriores"
if ANT.exists() and any(c == "SWPC" and n == "B0-llada" for c, m, n, a in PLANO):
    antigo = {}
    for f in ANT.glob("swpc_*.jsonl"):
        antigo.update({(x["item_id"], x["phrasing"]): (x["system"], x["prompt"]) for x in map(json.loads, open(f, encoding="utf-8"))})
    atual = {(x["item_id"], x["phrasing"]): (x["system"], x["prompt"]) for x in map(json.loads, open(TESTE["SWPC"], encoding="utf-8"))}
    for raw in sorted(ANT.glob("B0_no_think_T*_seed*/raw.jsonl")):
        rodada = raw.parent.name.replace("B0_", "B0-llada_")
        destino = OUT / "SWPC" / rodada / "raw.jsonl"
        if destino.exists():
            continue
        destino.parent.mkdir(parents=True, exist_ok=True)
        ok = [dict(r, model="B0-llada", reused_from="XS-BNF-test-v0.1-draft-d1")
              for r in map(json.loads, open(raw, encoding="utf-8"))
              if antigo.get((r["item_id"], r["phrasing"])) == atual.get((r["item_id"], r["phrasing"])) is not None]
        destino.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ok), encoding="utf-8")
        print(f"SWPC {rodada}: {len(ok)} respostas reaproveitadas da d1; faltam {len(atual) - len(ok)}")
for c, m, n, a in PLANO:
    print(f"{c} {n:18s} {m:6s} {'base (sem treino)' if a is None else a}")
import torch
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "| versão dos testes:", VERSAO)
'''

LEAK = r'''# ---------------- vazamento, um relatório por conjunto: a base e os dados de treino daquele conjunto
sys.path.insert(0, str(D / "xsbnf")); sys.path.insert(0, str(D))
import leakage_check
FONTE = {"SWPC": ("--swpc-base", "swpc.xlsx", "treino_A*.parquet", "caracteres, braços A/A_esp"),
         "SWWC": ("--swwc-base", "swwc.xlsx", "treino_W*.parquet", "palavras, braços W/W_esp")}
LEAK = {}
for c in CONJUNTOS:
    flag, base, padrao, desc = FONTE[c]
    tj = WORK / f"treino_{c}.jsonl"
    with open(tj, "w", encoding="utf-8") as f:
        for p in sorted((D / "dados").glob(padrao)):
            for item, q in zip(*pd.read_parquet(p)[["char", "prompt"]].T.values):
                f.write(json.dumps({"item": item, "prompt": q, "split": "train"}, ensure_ascii=False) + "\n")
    (OUT / c).mkdir(exist_ok=True)
    LEAK[c] = OUT / c / "leakage_grupo_diffusion"
    sys.argv = ["leakage_check.py", "--testset", TESTE[c], flag, str(D / "bases" / base), "--train-jsonl", str(tj),
                "--name", f"Grupo Diffusion, {c}: base {c} + dados de treino ({desc})", "--out", str(LEAK[c])]
    leakage_check.main()
    print(c, json.load(open(f"{LEAK[c]}.json"))["counts"])
'''

LOOP = r'''# ---------------- geração e correção, um modelo por vez (processo separado: a GPU é liberada no fim)
def rodar(c, modelo, nome, ad):
    cmd = [sys.executable, str(D / "protocolo_kaggle.py"), "--modelo", modelo, "--nome", nome, "--testset", TESTE[c],
           "--scripts", str(D / "xsbnf"), "--code-table", str(TS / "swpc_code_table.tsv"), "--manifest", str(TS / "MANIFEST.json"),
           "--leakage", f"{LEAK[c]}.json", "--out", str(OUT / c), "--rodadas", *PRINCIPAL, *VARIANCIA, "--prazo", str(PRAZO)]
    if ad:
        cmd += ["--adaptador", ad]
    print(">>>", c, nome, flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(D))
    for l in p.stdout:
        print(l, end="", flush=True)
    rc = p.wait()
    for d in (OUT / c).glob(f"{nome}_no_think_*"):
        shutil.copy(f"{LEAK[c]}.md", d / "leakage_report.md")
    return rc

parou = False
for c, m, n, a in PLANO:
    if a == "faltando":
        print(f"--- {c} {n}: adaptador não encontrado (adicione a saída do treino como Input); pulando"); continue
    if PRAZO - time.time() < 1200:
        parou = True; break
    if rodar(c, m, n, a) == 3:
        parou = True; break
if parou:
    print(">>> prazo da sessão: crie uma versão nova com a saída desta como Input para continuar")
'''

TAB = r'''# ---------------- tabela principal e McNemar por conjunto (B0 do mesmo modelo × cada adaptador, rodada principal)
import xsbnf_score as XSS
from IPython.display import Markdown, display
def cli(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        XSS.main(argv)
    return buf.getvalue()

for c in CONJUNTOS:
    pasta = OUT / c
    scores = sorted(str(p) for p in pasta.glob("*_no_think_T*_seed*/scores.json"))
    if not scores:
        continue
    TREINO = {}
    for c2, m, nome, a in PLANO:
        if c2 == c and a and a != "faltando":
            arq = D / "dados" / f"treino_{nome.split('_', 1)[1].rsplit('_s', 1)[0]}.parquet"
            if arq.exists():
                TREINO[nome] = f"{len(pd.read_parquet(arq))} {'palavras (SWWC)' if c == 'SWWC' else 'caracteres (SWPC)'}"
    rel = cli(["report", "--testset", TESTE[c], "--leakage", f"{LEAK[c]}.json", "--train-size", json.dumps(TREINO, ensure_ascii=False),
               "--scores", *scores])
    (pasta / "tabela_principal.md").write_text(rel, encoding="utf-8")
    display(Markdown(f"## {c}\n\n" + rel))
    principal = {p.parent.name.split("_no_think")[0]: p.parent for p in pasta.glob("*_no_think_T0.0_seed0/scores.json")}
    for nome, d in principal.items():
        base = "B0-" + nome.split("_")[0]
        if not nome.startswith("B0") and base in principal:
            txt = cli(["compare", str(principal[base] / "predictions.jsonl"), str(d / "predictions.jsonl")])
            (pasta / f"mcnemar_{base}_vs_{nome}.md").write_text(txt, encoding="utf-8")
            display(Markdown(f"**{c}: {base} × {nome}**\n\n" + txt))

z = WORK / "protocolo_resultados.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for p in (WORK / "xsbnf").rglob("*"):
        if p.is_file():
            f.write(p, p.relative_to(WORK))
print(z, round(z.stat().st_size / 1e6, 1), "MB")
'''

nb = {"cells": [md(INTRO), code(CFG), code(LEAK), code(LOOP), code(TAB)],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
ENT.mkdir(exist_ok=True)
(ENT / "protocolo_kaggle.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
with zipfile.ZipFile(ENT / "diffusion_dados_protocolo_xsbnf.zip", "w", zipfile.ZIP_DEFLATED) as f:
    for n in ("protocolo_kaggle.py", "treino_kaggle.py", "niveis.py"):
        f.write(HERE / n, n)
    for n in ("xsbnf_score.py", "xsbnf_expr.py", "leakage_check.py", "equivalences.yaml"):
        f.write(XS / n, f"xsbnf/{n}")
    man = json.loads((XS / "testsets/MANIFEST.json").read_text())
    for n in list(man["files"]) + ["MANIFEST.json"]:
        f.write(XS / "testsets" / n, f"testsets/{n}")
    f.write(S / "data/swpc_corr.xlsx", "bases/swpc.xlsx")
    ANT = S / "res_xsbnf_old/results/xsbnf"
    f.write(ANT / "testsets/swpc_XS-BNF-test-v0.1-draft-d1.jsonl", "anteriores/swpc_XS-BNF-test-v0.1-draft-d1.jsonl")
    for d in sorted(ANT.glob("B0_no_think_T*_seed*")):
        for n in ("raw.jsonl", "config.yaml"):
            f.write(d / n, f"anteriores/{d.name}/{n}")
    f.write(S / "data/swwc.xlsx", "bases/swwc.xlsx")
    for p in sorted((HERE / "dados").glob("treino_*.parquet")):
        f.write(p, f"dados/{p.name}")
print("ok:", ENT / "protocolo_kaggle.ipynb", ENT / "diffusion_dados_protocolo_xsbnf.zip")
