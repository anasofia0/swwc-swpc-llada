"""Gera entrega/treino_kaggle.ipynb e entrega/diffusion_dados_treino_swpc_swwc.zip (scripts + dados)."""
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
ENT = HERE.parent / "entrega"

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

INTRO = """# Treino SWPC-BNF no Kaggle (2×T4): braço A do monitor, com notação espaçada

Mesma receita do braço A do monitor (monitor), com o que o professor Li pediu no ponto 6 e o que mudamos:

- **Tarefa.** Só a análise: `请给出汉字「X」的SWPC-BNF结构表达式。` → `X = EXPR`. Treino com todo caractere composto fora dos 312
  reservados (2.900 exemplos).
- **Receita.** 10 épocas, LoRA r=32 / α=64, lr 2e-4, lote 8 × acúmulo 2, perda SFT do LLaDA, resposta preenchida com EOS até 64
  tokens. Geração gulosa (sem temperatura): 64 tokens, 2 blocos de 32, 64 passos, remascaramento por baixa confiança.
- **Notação (ponto 6).** Braço `A_esp` escreve a expressão com espaço entre os símbolos: `LR/ < 王 , TB/ < 龶 , 月 > >`. Assim cada
  componente vira o mesmo token em qualquer posição, sem se fundir com `<` ou `,`. O braço `A` usa a expressão como na planilha.
  A nota ignora os espaços, então os dois braços são comparáveis.
- **Avaliação por nível.** Os 312 reservados e os mesmos 300 caracteres de treino do monitor. Para cada um: expressão exata,
  operador do topo, 1º e 2º componente (posição) e componente **semântico** e **fonético** (papel pelo marcador `/` ou `‡`), cada
  nível ao lado da classe majoritária do treino. Semântico e fonético saem também separados entre 形声 e os demais.
- **Modelos.** LLaDA-8B-Instruct e Dream-v0-Instruct-7B, com o mesmo script.
- **SWPC e SWWC separados.** Cada braço treina um adaptador só seu: `A`/`A_esp` só com caracteres (SWPC), `W`/`W_esp` só com
  palavras (SWWC, 1.841 palavras; as 9 que estão no protocolo ficam de fora). Nenhum adaptador vê os dois conjuntos.

## Como rodar
1. Suba `diffusion_dados_treino_swpc_swwc.zip` como Dataset (*Add Input*).
2. *Settings*: acelerador **GPU T4 ×2**, **Internet ligada**.
3. Para não depender da aba aberta, use **Save Version → Save & Run All (Commit)**. O limite do Kaggle é 12 h por sessão.
   Depois de 10 passos o log mostra a previsão de horas até o fim do treino (1.820 passos por execução).
4. Resultados em `/kaggle/working/treino/` e em `treino_resultados.zip` (aba *Output*): `resumo.json`, as respostas de cada
   execução (`respostas_*.parquet`), o log da perda e os adaptadores LoRA (`runs/`).

**Prazo e retomada.** O notebook para sozinho antes das 12 h (`HORAS`): salva o estado do treino (LoRA, otimizador, passo) e
encerra limpo, com as tabelas e o zip. O estado também é salvo a cada 100 passos. Para continuar, crie uma versão nova com a
saída da anterior como Input (*Add Input → Your Work*, o próprio notebook): o treino volta do passo salvo, o adaptador pronto só é
avaliado e as execuções já avaliadas são puladas.

**fp16.** A T4 não tem bf16, então o treino usa fp16 com escala de gradiente. Se a perda virar NaN/inf, a execução para com uma
mensagem e as outras seguem. O teste rápido no começo (1 época em 16 exemplos) serve para pegar isso cedo.
"""

CFG = r'''# ---------------- configuração
EXECUCOES = [            # (modelo, braço, semente); a ordem é a de execução
    ("llada", "A_esp", 0),
    ("dream", "A_esp", 0),
    # ("llada", "A", 0),   # mesmo braço do monitor, mas na T4: separa o efeito dos espaços do efeito do hardware
    # ("dream", "W_esp", 0), # SWWC (palavras): modelo separado do SWPC, como pediu o professor
]
TESTE_RAPIDO = True      # antes de cada modelo, 1 época em 16 exemplos para checar perda finita em fp16 (~5 min)
EXTRA = []               # argumentos extras para treino_kaggle.py, ex.: ["--eval-batch", "4"] se faltar memória
DATASET_DIR = None       # pasta com treino_kaggle.py; None = procurar
HORAS = 11.3             # salvar e parar depois disto (o Kaggle corta em 12 h; sobra tempo para salvar e empacotar)

import os, sys, glob, json, shutil, subprocess, time, zipfile
INICIO = time.time(); PRAZO = INICIO + HORAS * 3600
from pathlib import Path
import pandas as pd

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.46,<5", "peft>=0.13,<0.18",
                "accelerate", "bitsandbytes", "pypinyin"], check=True)

def _achar():
    for root in ("/kaggle/input", "/content", os.getcwd()):
        for f in glob.glob(f"{root}/**/treino_kaggle.py", recursive=True):
            if Path(f).parent.joinpath("dados").is_dir():
                return Path(f).parent
        for z in glob.glob(f"{root}/**/treino_kaggle*.zip", recursive=True) + glob.glob(f"{root}/**/diffusion_dados_treino_swpc_swwc*.zip", recursive=True):
            dest = Path("/tmp/treino_kaggle"); zipfile.ZipFile(z).extractall(dest)
            return next(dest.rglob("treino_kaggle.py")).parent
    raise FileNotFoundError("não achei treino_kaggle.py: suba diffusion_dados_treino_swpc_swwc.zip como Input ou ponha o caminho em DATASET_DIR")

DADOS = Path(DATASET_DIR) if DATASET_DIR else _achar()
WORK = Path("/kaggle/working") if os.path.isdir("/kaggle/working") else Path.cwd()
OUT = WORK / "treino"; RUNS = OUT / "runs"; RUNS.mkdir(parents=True, exist_ok=True)

# retomar: saída de uma versão anterior adicionada como Input
for f in glob.glob("/kaggle/input/**/treino/resumo.json", recursive=True):
    ant = Path(f).parent
    if ant.resolve() != OUT.resolve():
        print("retomando de", ant)
        shutil.copytree(ant, OUT, dirs_exist_ok=True)

import torch
print("dados:", DADOS, "| saída:", OUT)
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
      "| bf16:", torch.cuda.is_available() and torch.cuda.is_bf16_supported())
'''

LOOP = r'''# ---------------- execuções (cada uma em um processo separado: a memória da GPU é liberada no fim)
def rodar(modelo, braco, seed, *extra):
    cmd = [sys.executable, str(DADOS / "treino_kaggle.py"), "--modelo", modelo, "--braco", braco, "--seed", str(seed),
           "--dados", str(DADOS / "dados"), "--out", str(OUT), "--runs", str(RUNS), "--prazo", str(PRAZO), *EXTRA, *extra]
    print(">>>", " ".join(cmd[2:]), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(DADOS))
    for l in p.stdout:
        print(l, end="", flush=True)
    return p.wait()   # 0 = ok, 3 = prazo da sessão (estado salvo)

falhas, testados, parou = [], set(), False
for modelo, braco, seed in EXECUCOES:
    if PRAZO - time.time() < 1800:
        print("menos de 30 min até o prazo: o resto fica para a próxima versão"); parou = True; break
    if TESTE_RAPIDO and modelo not in testados:
        testados.add(modelo)
        rc = rodar(modelo, braco, seed, "--dry-run")
        if rc == 3:
            parou = True; break
        if rc != 0:
            print(f"!!! teste rápido falhou para {modelo}; pulando as execuções dele"); falhas.append((modelo, "teste")); continue
    elif (modelo, "teste") in falhas:
        continue
    rc = rodar(modelo, braco, seed)
    if rc == 3:
        parou = True; break
    if rc != 0:
        falhas.append((modelo, braco, seed))
print("falhas:", falhas or "nenhuma")
if parou:
    print(">>> sessão encerrada pelo prazo. Para continuar: versão nova com a saída desta como Input.")
'''

TAB = r'''# ---------------- tabela: cada nível ao lado da classe majoritária; o braço A do monitor (3 sementes, A100, bf16) como referência
resumo = json.loads((OUT / "resumo.json").read_text()) if (OUT / "resumo.json").exists() else {}
NIV = ["exato", "op", "c0", "c1", "sem", "fon"]
linhas = []
for nome, r in resumo.items():
    if nome.endswith("_dry"):
        continue
    for split in ("reservado", "treino"):
        if split in r:
            s = r[split]
            linhas.append({"execucao": nome, "split": split, "n": s["n"],
                           **{k: f"{s[k]} ({s.get(k + '_maj', '-')})" for k in NIV if k in s},
                           **{k: s[k] for k in ("sem_形声", "sem_outros", "fon_形声", "fon_outros") if k in s},
                           "min_treino": r.get("train_minutes"), "min_aval": r.get("eval_minutes")})
MONITOR = [  # reservados, reavaliados por nós com o mesmo niveis.py
    {"execucao": "monitor A s1 (A100)", "split": "reservado", "exato": "5.1", "c1": "12.3", "sem": "51.4", "fon": "10.5"},
    {"execucao": "monitor A s2 (A100)", "split": "reservado", "exato": "4.5", "c1": "9.9", "sem": "49.3", "fon": "14.2"},
    {"execucao": "monitor A s3 (A100)", "split": "reservado", "exato": "5.1", "c1": "13.7", "sem": "49.0", "fon": "15.3"},
]
tab = pd.DataFrame(linhas + MONITOR)
tab.to_csv(OUT / "tabela_niveis.csv", index=False)
print("célula = acerto % (classe majoritária %)")
tab
'''

ZIP = r'''# ---------------- empacotar (sem os adaptadores, que ficam em treino/runs/ no Output)
z = WORK / "treino_resultados.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for p in OUT.rglob("*"):
        if p.is_file() and "runs" not in p.relative_to(OUT).parts:
            f.write(p, p.relative_to(WORK))
print(z, round(z.stat().st_size / 1e6, 1), "MB")
'''

nb = {"cells": [md(INTRO), code(CFG), code(LOOP), code(TAB), code(ZIP)],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"},
                   "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
      "nbformat": 4, "nbformat_minor": 5}
ENT.mkdir(exist_ok=True)
(ENT / "treino_kaggle.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
with zipfile.ZipFile(ENT / "diffusion_dados_treino_swpc_swwc.zip", "w", zipfile.ZIP_DEFLATED) as f:
    for n in ("treino_kaggle.py", "niveis.py"):
        f.write(HERE / n, n)
    for p in sorted((HERE / "dados").glob("*.parquet")):
        f.write(p, f"dados/{p.name}")
print("ok:", ENT / "treino_kaggle.ipynb", ENT / "diffusion_dados_treino_swpc_swwc.zip")
