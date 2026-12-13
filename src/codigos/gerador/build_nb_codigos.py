"""Gera entrega/codigos_kaggle.ipynb e entrega/diffusion_dados_codigos.zip."""
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
S = HERE.parent
ENT = S / "entrega"
PASTA = "codigos_kaggle"

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

INTRO = """# SWPC na planilha VF011: componentes em código × componentes em chinês

Dois modelos LLaDA-8B-Instruct (LoRA), treinados com as mesmas tarefas, os mesmos caracteres e a mesma avaliação.
Só muda como as partes do caractere aparecem na expressão:

| Braço | Expressão | Observação |
|---|---|---|
| **tok** (código) | `江 = LR/ < [If] , [Aa] >` | cada código é um **token novo**; a linha dele no embedding e na cabeça de saída começa igual à da parte (`[Kf]` começa como 口) e é treinada; tem também as tarefas de dicionário (código ↔ parte) e de sequência de códigos |
| **zh** (chinês) | `江 = LR/ < 氵 , 工 >` | a mesma árvore da VF011 com a parte em chinês no lugar do código |
| txt (opcional) | `江 = LR/ < If , Aa >` | código como texto comum, sem tokens novos; não roda por padrão |
| **tok_h / zh_h** | igual ao tok / zh | o mesmo corpus **mais a decomposição de cima para baixo** (abaixo) |

**Decomposição de cima para baixo** (variantes `_h`): o modelo escreve primeiro as partes do 1º nível, com cada parte
composta nomeada pelo caractere de treino que ela forma; depois a expressão dessa parte; por fim a expressão inteira:

```
第一层：王+林
林 = LR/ < 木 , 木 >
琳 = LR/ < 王 , LR/ < 木 , 木 > >
```
Por caractere e época, a tarefa de expressão sai como decomposição 50% / passo a passo 20% / expressão direta 30%, e os
caracteres de 2+ níveis ganham mais um exemplo. Reservados nunca dão nome a uma parte (a linha revelaria a expressão).

**Corpus** (≈8,2 mil exemplos por época no tok, ≈6,7 mil no zh, 4 épocas, tarefas e formulações sorteadas a cada época): expressão,
passo a passo (partes → códigos → expressão), partes em chinês, sequência de códigos, expressão → caractere, só o
operador, certo/errado, dicionário nos dois sentidos (código ↔ parte, só no tok) e 10% de instruções gerais em chinês (alpaca-zh,
CC BY 4.0) para não esquecer o resto. Os 312 caracteres reservados da rodada anterior nunca aparecem no treino.

**Avaliação**: nos 312 reservados, a expressão com a formulação do treino, com uma formulação **nunca vista** e no
passo a passo, mais "só o operador" (o modelo responde só o operador ou despeja uma expressão?); 150 caracteres de treino
(teto); 120 códigos do dicionário (só tok); 20 instruções gerais só para leitura.

## Rodada atual: tok_h com 10 épocas e avaliação a cada época
O treino é o mesmo do tok_h anterior (o corpus de 10 épocas repete as 4 primeiras épocas daquela rodada e sorteia mais 6),
mas o cosseno do lr agora se estende por 10 épocas. A rodada se chama `llada_cod_tok_h_s0_ep10` e não mistura com a anterior.

**Ao fim de cada época** o treino para e:
1. salva o estado (se a sessão cair durante a avaliação da época, ela é refeita sem treinar de novo);
2. guarda o adaptador da época em `codigos/runs/llada_cod_tok_h_s0_ep10_epocas/epNN/` (`SALVAR_EPOCAS`, ~350 MB cada);
3. avalia um subconjunto fixo: 32 caracteres do teto e 32 reservados (16 de 1 nível e 16 de 2+), tarefas expressão e
   decomposição, e 20 códigos do dicionário (~13 min na L4);
4. imprime o resumo da época e grava uma linha em `codigos/resultados/progresso_llada_cod_tok_h_s0_ep10.jsonl` e as
   respostas em `codigos/resultados/epocas_llada_cod_tok_h_s0_ep10/respostas_epNN.parquet`.

A última célula (**Progresso por época**) monta a tabela e o gráfico a partir desse arquivo; pode ser rodada a qualquer
momento depois de interromper a célula de treino, ou num outro notebook só com a montagem do Drive.
Depois da 10ª época vem a avaliação completa de sempre (1 938 itens). Tempo previsto na L4: ~4 h de treino + ~2 h de
avaliações por época + ~2,7 h da avaliação final.

## Como rodar no Colab (L4)
1. Ponha `diffusion_dados_codigos.zip` no Google Drive, na pasta `MyDrive/swpc_codigos/` (crie a pasta).
2. *Runtime → Change runtime type*: **L4 GPU**.
3. Rode a primeira célula: ela pede permissão para montar o Drive. Tudo o que o treino grava (estados de retomada,
   adaptadores, respostas) fica em `MyDrive/swpc_codigos/codigos/`.
4. Teste primeiro com `TESTE_RAPIDO = True` (~10 min); depois `False` e *Run all*.
5. Tempo previsto na L4: ~5–7 h para os dois braços. **Se a sessão cair**, abra o notebook de novo e rode tudo outra
   vez: ele continua do último ponto salvo (a cada 100 passos no treino; a cada grupo na avaliação).
6. Saída: `MyDrive/swpc_codigos/codigos_resultados.zip` (sem os adaptadores; eles ficam em `codigos/runs/`).

## Como rodar no Kaggle (T4 ×2)
*Add Input* com o zip, GPU T4 ×2, Internet ligada, *Save & Run All*. Para retomar, anexe a saída da versão anterior.
"""

CFG = r'''# ---------------- configuração
BRACOS = ["tok_h"]  # tok/zh: código (tokens novos) / chinês | _h: com a decomposição de cima para baixo | "txt" opcional
EPOCAS = 10
TAG = "ep10"                # sufixo do nome da rodada ("" = nome antigo)
AVALIAR_EPOCAS = 32         # caracteres do teto e reservados avaliados ao fim de cada época (0 desliga)
SALVAR_EPOCAS = True        # guarda o adaptador de cada época (~350 MB cada, no Drive)
TESTE_RAPIDO = False        # True: 50 exemplos, 1 época, 3 itens por tarefa (confere o caminho)
HORAS = 23                  # prazo para salvar e sair; no Kaggle use 11.3
DRIVE_DIR = "/content/drive/MyDrive/swpc_codigos"   # Colab: pasta no Drive com o zip; os resultados ficam nela
DATASET_DIR = None

import os, sys, glob, json, shutil, subprocess, time, zipfile
from pathlib import Path
INICIO = time.time(); PRAZO = INICIO + HORAS * 3600
os.environ["USE_TF"] = "0"; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # o transformers não carrega o TensorFlow (só PyTorch)
COLAB = "google.colab" in sys.modules or os.path.isdir("/content")
KAGGLE = os.path.isdir("/kaggle/working")
if COLAB and not KAGGLE:
    from google.colab import drive
    drive.mount("/content/drive")
    Path(DRIVE_DIR).mkdir(parents=True, exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.46,<5", "peft>=0.13,<0.18", "accelerate"],
               check=True)

def _achar():
    raizes = ["/kaggle/input"] if KAGGLE else [DRIVE_DIR, "/content"]
    for root in raizes + [os.getcwd()]:
        for f in glob.glob(f"{root}/**/treino_codigos.py", recursive=True):
            return Path(f).parent
        for z in glob.glob(f"{root}/**/diffusion_dados_codigos*.zip", recursive=True):
            dest = Path("/tmp/codigos_pkg"); shutil.rmtree(dest, ignore_errors=True); zipfile.ZipFile(z).extractall(dest)
            return next(dest.rglob("treino_codigos.py")).parent
    raise FileNotFoundError("não achei diffusion_dados_codigos.zip: no Colab, ponha o zip em " + DRIVE_DIR +
                            "; no Kaggle, anexe como Input; ou ponha o caminho em DATASET_DIR")

D = Path(DATASET_DIR) if DATASET_DIR else _achar()
WORK = Path("/kaggle/working") if KAGGLE else (Path(DRIVE_DIR) if COLAB else Path.cwd())
OUT = WORK / "codigos"; RUNS = OUT / "runs"; RES = OUT / "resultados"
RUNS.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)

# retomada: se a saída de uma versão anterior estiver anexada, traz adaptadores, estados e resultados
for anterior in glob.glob("/kaggle/input/**/codigos/runs", recursive=True):
    for item in Path(anterior).iterdir():
        if not (RUNS / item.name).exists():
            shutil.copytree(item, RUNS / item.name); print("trazido da versão anterior:", item.name)
    for f in Path(anterior).parent.joinpath("resultados").glob("*"):
        if f.is_file() and not (RES / f.name).exists():
            shutil.copy(f, RES / f.name)

import torch
GPU = torch.cuda.device_count()
print("pacote:", D)
print("GPUs:", GPU, [torch.cuda.get_device_name(i) for i in range(GPU)])
assert GPU, "sem GPU: no Colab, Runtime > Change runtime type > L4; no Kaggle, Accelerator > GPU T4 x2"
if any((RUNS / n).exists() for n in os.listdir(RUNS)):
    print("já no disco (retomada):", sorted(os.listdir(RUNS)))
'''

RUN = r'''# ---------------- treino e avaliação dos braços (a saída de cada um fica em resultados/log_<braço>.txt)
estado = {}
for braco in BRACOS:
    args = [sys.executable, str(D / "treino_codigos.py"), "--braco", braco, "--dados", str(D / "dados_cod"),
            "--out", str(RES), "--runs", str(RUNS), "--epocas", str(EPOCAS), "--prazo", str(PRAZO),
            "--avaliar-epocas", str(AVALIAR_EPOCAS), "--tag", TAG]
    if SALVAR_EPOCAS:
        args.append("--salvar-epocas")
    if TESTE_RAPIDO:
        args.append("--dry-run")
    print(f"\n========== braço {braco}", flush=True)
    t0 = time.time()
    with open(RES / f"log_{braco}{'_dry' if TESTE_RAPIDO else ''}.txt", "a") as log:
        p = subprocess.Popen(args, cwd=str(D), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for linha in p.stdout:
            log.write(linha); print(linha, end="", flush=True)
        p.wait()
    estado[braco] = p.returncode
    print(f"---------- {braco}: código {p.returncode}, {(time.time() - t0) / 60:.1f} min", flush=True)
    if p.returncode == 3:
        print("PRAZO DA SESSÃO: estado salvo. Salve esta versão e rode de novo com a saída dela anexada como Input.")
        break
    if p.returncode != 0:
        print("ERRO: veja o log acima")
print("\ncódigos de saída:", estado)
'''

RESUMO = r'''# ---------------- resumo e pacote
import pandas as pd
from IPython.display import Markdown, display
f = RES / "resumo_cod.json"
todos = json.loads(f.read_text()) if f.exists() else {}
nomes = [n for n in todos if n.endswith("_dry") == TESTE_RAPIDO]
linhas = ["# Resultados VF011: código (tok) × chinês (zh)", "",
          "Referência da rodada anterior (componentes em chinês, uma tarefa só, gabarito antigo): reservados exato 3,8%, "
          "operador 63,8%, 1º componente 49,5%, 2º 10,8%; teto exato 31,3%.", ""]
if nomes:
    chaves = sorted({k for n in nomes for k in todos[n]["metricas"]})
    linhas += ["| conjunto/tarefa | métrica | " + " | ".join(nomes) + " |", "|---|---|" + "---|" * len(nomes)]
    for k in chaves:
        mets = sorted({m for n in nomes for m in todos[n]["metricas"].get(k, {}) if m != "n"},
                      key=lambda m: ["exato", "valida", "op", "maj_op", "c0", "maj_c0", "c1", "maj_c1", "aninha", "nivel1_ok",
                                     "partes_ok", "formato_passo", "so_operador"].index(m))
        for m in mets:
            cel = []
            for n in nomes:
                x = todos[n]["metricas"].get(k, {}).get(m)
                cel.append(f"{x['pct']}% [{x['ic95'][0]}–{x['ic95'][1]}] ({x['k']}/{todos[n]['metricas'][k]['n']})" if x else "")
            linhas.append(f"| {k} | {m} | " + " | ".join(cel) + " |")
    linhas += ["", "Métricas: exato = expressão inteira; op/c0/c1 = operador e filhos da raiz; maj_* = acerto de quem sempre responde a "
               "classe majoritária do treino (mostrada abaixo); partes_ok = linha 部件 certa; "
               "formato_passo = seguiu o formato passo a passo; so_operador = respondeu só o operador; aninha = escreveu uma "
               "expressão de 2+ níveis; nivel1_ok = 1ª linha da decomposição (第一层) certa. Linhas '/1 nível' e "
               "'/2+ níveis' separam os caracteres pela profundidade do gabarito.", ""]
    for n in nomes:
        if todos[n].get("majoritaria"):
            linhas.append(f"- classe majoritária ({n}): " + ", ".join(f"{k} `{v}`" for k, v in todos[n]["majoritaria"].items()))
    linhas.append("")
    for n in nomes:
        r = RES / f"respostas_{n}.parquet"
        if not r.exists():
            continue
        df = pd.read_parquet(r)
        linhas += [f"## Exemplos: {n}", ""]
        for t in ["expr", "expr_fora", "passo", "hier", "op", "dic_cp", "geral"]:
            g = df[(df.tarefa == t)].head(4)
            for _, x in g.iterrows():
                resp = str(x.resposta).replace("\n", " ⏎ ")[:160]
                linhas.append(f"- [{x.split}/{t}] {x.char or x.get('codigo') or ''} | ouro `{str(x.gold)[:60]}` | resposta `{resp}`")
        linhas.append("")
texto = "\n".join(linhas)
(RES / "codigos_resumo.md").write_text(texto)
display(Markdown(texto))
shutil.make_archive(str(WORK / "codigos_resultados"), "zip", RES)
print("ok:", WORK / "codigos_resultados.zip")
'''


PROGRESSO = r'''# ---------------- progresso por época (tabela e gráfico a partir de resultados/progresso_*.jsonl)
import json, pandas as pd
from pathlib import Path
from IPython.display import Markdown, display
try:
    RES
except NameError:  # notebook novo: só monte o Drive e aponte para a pasta
    from google.colab import drive; drive.mount("/content/drive")
    RES = Path("/content/drive/MyDrive/swpc_codigos/codigos/resultados")
COLS = [("treino/expr", "exato"), ("treino/expr/1 nível", "exato"), ("treino/expr/2+ níveis", "exato"), ("treino/expr", "op"),
        ("treino/expr", "c1"), ("treino/hier", "exato"), ("treino/hier", "nivel1_ok"),
        ("reservado/expr", "exato"), ("reservado/expr", "op"), ("reservado/expr", "c0"), ("reservado/expr", "c1"),
        ("reservado/expr", "aninha"), ("reservado/hier", "exato"), ("dicionario/dic_cp", "exato")]
for f in sorted(RES.glob("progresso_*.jsonl")):
    recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    if not recs:
        continue
    tab = pd.DataFrame([{"época": r["epoca"], "perda": r["loss"],
                         **{f"{k} {m}": r["metricas"].get(k, {}).get(m) for k, m in COLS}} for r in recs]).set_index("época")
    tab = tab.loc[:, tab.notna().any()]
    n = {k: recs[-1]["metricas"].get(k, {}).get("n") for k, _ in COLS}
    display(Markdown(f"### {f.stem.replace('progresso_', '')}  \n% de acerto; n por célula: " +
                     ", ".join(f"{k} {v}" for k, v in n.items() if v)))
    display(tab)
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 4))
        for c in [c for c in tab.columns if c.endswith(" exato")]:
            ax[0].plot(tab.index, tab[c], marker="o", label=c.replace(" exato", ""))
        ax[0].set_title("exato por época (%)"); ax[0].set_xlabel("época"); ax[0].legend(fontsize=7)
        ax[1].plot(tab.index, tab["perda"], marker="o"); ax[1].set_title("perda média de treino"); ax[1].set_xlabel("época")
        plt.tight_layout(); plt.show()
    except Exception as ex:
        print("sem gráfico:", ex)
'''


def main():
    ENT.mkdir(exist_ok=True)
    nb = {"cells": [md(INTRO), code(CFG), code(RUN), code(RESUMO), md("## Progresso por época"), code(PROGRESSO)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    (ENT / "codigos_kaggle.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    arquivos = {f: HERE / f for f in ("expr.py", "treino_codigos.py", "treino_kaggle.py", "niveis.py", "limpeza.py",
                                       "corpus.py")}
    for f in sorted((HERE / "dados_cod").iterdir()):
        arquivos[f"dados_cod/{f.name}"] = f
    arquivos["dados_cod/limpeza.md"] = HERE / "saida" / "limpeza.md"
    leia = ("SWPC com códigos de componente (planilha VF011), grupo Diffusion. Use com codigos_kaggle.ipynb.\n"
            "dados_cod/: tabela limpa, dicionário código -> parte, corpus dos braços tok e txt, avaliação, codigos.json.\n"
            "limpeza.md: o que foi corrigido na planilha.\n"
            "Replay: amostra de shibing624/alpaca-zh (Hugging Face), licença CC BY 4.0.\n")
    z = ENT / "diffusion_dados_codigos.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for dest, src in arquivos.items():
            zf.write(src, f"{PASTA}/{dest}")
        zf.writestr(f"{PASTA}/LEIA-ME.txt", leia)
    print(z, z.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
