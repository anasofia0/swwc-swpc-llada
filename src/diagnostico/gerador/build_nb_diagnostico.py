"""Gera entrega/diagnostico_kaggle.ipynb e entrega/diffusion_dados_diagnostico.zip."""
import json
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
S = HERE.parent
ENT = S / "entrega"
PASTA = "diagnostico_kaggle"

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

INTRO = """# Diagnóstico: por que o LLaDA não aprende a estrutura do SWPC?

Seis testes, agrupados em quatro linhas. Todos usam o LLaDA-8B-Instruct e o adaptador SWPC já treinado (`llada_A_esp_s0`),
nos 312 caracteres reservados e nos 300 de treino do teto.

| Linha | Pergunta | Precisa de GPU? | Tempo |
|---|---|---|---|
| **1. Glifo × token** | A forma do caractere está na imagem e se perde no token? A mesma sonda da embedding, agora nos pixels do caractere desenhado e numa rede de visão (resnet18) que nunca viu chinês. | não | ~5 min |
| **2. Família vista** | O modelo só acerta quando caracteres da mesma série (mesmo radical, mesmo componente fonético) estão no treino? | não | < 1 min |
| **3+4. Sabe × gera** | Com o prefixo certo, a ficha certa está no top-1/5/20? Com a resposta certa em volta (oráculo), o modelo completa? Gerando em um passo ou da esquerda para a direita, o acerto muda? | **sim** | ~30–40 min |
| **5+6. Notação e gabarito** | As folhas que viram várias fichas (氵, 扌, 亻...) erram mais? Quanto da planilha concorda com a IDS pública, e quantos "erros" do modelo batem com a IDS? | não | < 1 min |

## Como rodar
1. *Add Input*: `diffusion_dados_diagnostico.zip` (Dataset) e o **adaptador do SWPC**: a saída do notebook de treino do SWPC
   (*Your Work*, pasta `treino/runs/llada_A_esp_s0/`) ou um Dataset com a pasta `llada_A_esp_s0/` (com `adapter_config.json`).
   O notebook procura em todos os Inputs. Sem o adaptador, a linha 3+4 é pulada e as outras rodam.
2. *Settings*: GPU **T4 ×2** (só a linha 3+4 usa) e **Internet ligada** (baixa o tokenizador e o modelo do LLaDA e os pesos
   da resnet18). Para rodar só as linhas de CPU, deixe `TESTES = ["t1", "t2", "t56"]` e o acelerador em *None*.
3. *Save & Run All*. Para conferir o caminho antes, `TESTE_RAPIDO = True` roda a linha 3+4 em 8 itens de cada conjunto.
4. Saída: `/kaggle/working/diagnostico/` com uma pasta por linha (tabelas em `.md`, dados por item em `.csv`), o resumo
   `diagnostico_resumo.md` e `diagnostico_resultados.zip`.

A geração padrão do projeto (2 blocos de 32) não é refeita: vem das respostas já avaliadas no treino (`referencias/`).
Para gerá-la de novo (~1 h a mais), `GERAR_PADRAO = True`.
"""

CFG = r'''# ---------------- configuração
TESTES = ["t2", "t56", "t1", "t34"]   # t1 glifo × token | t2 família | t34 sabe × gera (GPU) | t56 notação e gabarito
TESTE_RAPIDO = False                  # True: a linha 3+4 em 8 itens de cada conjunto
GERAR_PADRAO = False                  # True: refaz a geração padrão (2 blocos de 32) em vez de ler as respostas do treino
ADAPTADOR = "llada_A_esp_s0"
ADAPTADOR_DIR = None                  # caminho da pasta com adapter_config.json, se a busca automática não achar
HORAS = 11.3
DATASET_DIR = None

import os, sys, glob, json, shutil, subprocess, time, zipfile
from pathlib import Path
INICIO = time.time(); PRAZO = INICIO + HORAS * 3600
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.46,<5", "peft>=0.13,<0.18", "accelerate"],
               check=True)

def _achar():
    for root in ("/kaggle/input", "/content", os.getcwd()):
        for f in glob.glob(f"{root}/**/t34_sabe_gera.py", recursive=True):
            return Path(f).parent
        for z in glob.glob(f"{root}/**/diffusion_dados_diagnostico*.zip", recursive=True):
            dest = Path("/tmp/diagnostico"); zipfile.ZipFile(z).extractall(dest)
            return next(dest.rglob("t34_sabe_gera.py")).parent
    raise FileNotFoundError("não achei t34_sabe_gera.py: suba diffusion_dados_diagnostico.zip como Input ou ponha o caminho em DATASET_DIR")

D = Path(DATASET_DIR) if DATASET_DIR else _achar()
WORK = Path("/kaggle/working") if os.path.isdir("/kaggle/working") else Path.cwd()
OUT = WORK / "diagnostico"; OUT.mkdir(parents=True, exist_ok=True)
REF = D / "referencias"

achados = sorted(glob.glob(f"{WORK}/treino/runs/{ADAPTADOR}/adapter_config.json") +
                 glob.glob(f"/kaggle/input/**/{ADAPTADOR}/adapter_config.json", recursive=True))
ADP = ADAPTADOR_DIR or (str(Path(achados[0]).parent) if achados else None)
if not ADP:
    outros = glob.glob("/kaggle/input/**/adapter_config.json", recursive=True)
    print("Inputs anexados:", sorted(glob.glob("/kaggle/input/*/*")) or "nenhum")
    print("adapter_config.json encontrados em qualquer pasta:", outros or "nenhum")
    print(f"Para a linha 3+4: anexe a saída do notebook de treino do SWPC (que tem treino/runs/{ADAPTADOR}/) "
          "ou ponha o caminho certo em ADAPTADOR_DIR.")
import torch
GPU = torch.cuda.device_count()
print("dados:", D)
print("adaptador:", ADP or "NÃO ENCONTRADO (a linha 3+4 será pulada)")
print("GPUs:", GPU, [torch.cuda.get_device_name(i) for i in range(GPU)])
'''

RUN = r'''# ---------------- rodar os testes (a saída de cada script aparece aqui e fica em <pasta>/log.txt)
def rodar(nome, args):
    pasta = OUT / nome; pasta.mkdir(exist_ok=True)
    print(f"\n========== {nome}", flush=True)
    t0 = time.time()
    with open(pasta / "log.txt", "w") as log:
        p = subprocess.Popen([sys.executable, str(D / args[0]), *map(str, args[1:]), "--out", str(pasta)],
                             cwd=str(D), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for linha in p.stdout:
            log.write(linha)
            if not linha.startswith(("|", "#")) or nome == "t34":
                print(linha, end="", flush=True)
        p.wait()
    print(f"---------- {nome}: código {p.returncode}, {(time.time() - t0) / 60:.1f} min", flush=True)
    return p.returncode

RESP = REF / "respostas_llada_A_esp_s0.parquet"
estado = {}
if "t2" in TESTES:
    estado["t2"] = rodar("t2", ["t2_familia.py", "--dados", D / "dados", "--respostas", RESP,
                                "--sonda", REF / "predicoes_reservados_sonda.csv"])
if "t56" in TESTES:
    estado["t56"] = rodar("t56", ["t56_notacao_gabarito.py", "--dados", D / "dados", "--respostas", RESP,
                                  "--ids", D / "ids" / "ids.txt", "--suspeitos", REF / "marcadores_suspeitos.csv"])
if "t1" in TESTES:
    estado["t1"] = rodar("t1", ["t1_glifo.py", "--dados", D / "dados", "--fonte", D / "fonte" / "NotoSansSC-Regular.otf",
                                "--referencia", REF / "sonda_papeis_llada.json"])
if "t34" in TESTES:
    if not GPU:
        print("\nt34 pulado: sem GPU (Settings > Accelerator > GPU T4 x2)")
    elif not ADP:
        print(f"\nt34 pulado: adaptador {ADAPTADOR} não encontrado nos Inputs")
    else:
        args = ["t34_sabe_gera.py", "--dados", D / "dados", "--adaptador", ADP, "--respostas", RESP, "--prazo", PRAZO]
        if TESTE_RAPIDO:
            args += ["--limite", 8]
        if GERAR_PADRAO:
            args += ["--gerar-padrao"]
        estado["t34"] = rodar("t34", args)
print("\ncódigos de saída:", estado)
'''

RESUMO = r'''# ---------------- resumo e pacote
from IPython.display import Markdown, display
partes = [("t1", "t1_glifo.md"), ("t2", "t2_familia.md"), ("t34", "t34_sabe_gera.md"),
          ("t56", "t5_notacao.md"), ("t56", "t6_gabarito_ids.md")]
texto = []
for pasta, arq in partes:
    f = OUT / pasta / arq
    if f.exists():
        texto.append(f.read_text())
(OUT / "diagnostico_resumo.md").write_text("\n\n---\n\n".join(texto))
display(Markdown("\n\n---\n\n".join(texto) or "nenhum resultado"))
shutil.make_archive(str(WORK / "diagnostico_resultados"), "zip", OUT)
print("ok:", WORK / "diagnostico_resultados.zip")
'''


def main():
    ENT.mkdir(exist_ok=True)
    nb = {"cells": [md(INTRO), code(CFG), code(RUN), code(RESUMO)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    (ENT / "diagnostico_kaggle.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))

    arquivos = {
        **{f: HERE / f for f in ("comum.py", "niveis.py", "treino_kaggle.py", "t1_glifo.py", "t2_familia.py",
                                 "t34_sabe_gera.py", "t56_notacao_gabarito.py")},
        "dados/treino_A.parquet": S / "treino/dados/treino_A.parquet",
        "dados/avaliacao.parquet": S / "treino/dados/avaliacao.parquet",
        "referencias/respostas_llada_A_esp_s0.parquet": S / "res_treino1/treino/respostas_llada_A_esp_s0.parquet",
        "referencias/sonda_papeis_llada.json": S / "res_sonda_kaggle3/llada-8b-instruct/sonda_papeis.json",
        "referencias/predicoes_reservados_sonda.csv": S / "res_sonda_kaggle3/llada-8b-instruct/predicoes_reservados.csv",
        "referencias/marcadores_suspeitos.csv": S / "entrega/marcadores_suspeitos.csv",
        "ids/ids.txt": S / "ids_raw/ids.txt",
        "ids/README-cjkvi-ids.md": S / "fonte_raw/LICENSE-ids.txt",
        "fonte/NotoSansSC-Regular.otf": S / "fonte_raw/NotoSansSC-Regular.otf",
        "fonte/LICENSE-OFL.txt": S / "fonte_raw/LICENSE-noto.txt",
    }
    leia = ("Diagnóstico do LLaDA no SWPC (grupo Diffusion). Use com diagnostico_kaggle.ipynb.\n"
            "ids/ids.txt: CJKVI IDS (https://github.com/cjkvi/cjkvi-ids), baseado no CHISE IDS; licença no README.\n"
            "fonte/: Noto Sans SC (SIL Open Font License 1.1).\n")
    z = ENT / "diffusion_dados_diagnostico.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for dest, src in arquivos.items():
            zf.write(src, f"{PASTA}/{dest}")
        zf.writestr(f"{PASTA}/LEIA-ME.txt", leia)
    print(z, z.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
