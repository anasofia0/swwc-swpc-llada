"""Gera sonda_modelos_kaggle.ipynb e o zip de dados para o Kaggle."""
import json
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
MON = HERE.parent / "monitor_zip/x/swpc_scripts"

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

INTRO = """# Sonda de embedding SWPC: comparação de modelos

Mede quanto da estrutura SWPC-BNF de um caractere já está no **embedding de entrada** de cada modelo, com a sonda do monitor
(`sonda_embedding.py`, sem alterações). Um classificador linear é treinado nos caracteres de treino e avaliado nos 312 reservados, e
prevê o operador do topo, o 1º componente (c0) e o 2º componente (c1). É um **piso**: o ajuste fino costuma ficar acima.

**Não precisa de GPU.** O notebook baixa do Hugging Face só o tokenizador e a matriz de embedding (0,6 a 1 GB por modelo), não o modelo inteiro.

## Como rodar
1. Suba `sonda_kaggle.zip` como Dataset (Add Input). O Kaggle descompacta sozinho.
2. Em *Settings*, ligue **Internet** (precisa de verificação por telefone). Acelerador: **None** (CPU basta).
3. *Run All*. Cada modelo leva poucos minutos. Os resultados ficam em `/kaggle/working/sonda_resultados/` e no zip
   `sonda_resultados.zip` (aba *Output*).

Para acrescentar um modelo, ponha `"nome": "org/repositorio"` em `MODELOS`. Funciona com modelos do Hugging Face em safetensors
(com `model.safetensors.index.json` ou `model.safetensors`). Modelos fechados (Gemma, Llama) pedem token: veja `HF_TOKEN`.
"""

CFG = r'''# ---------------- configuração
MODELOS = {
    "llada-8b-instruct": "GSAI-ML/LLaDA-8B-Instruct",
    "dream-7b-instruct": "Dream-org/Dream-v0-Instruct-7B",
    "llada-moe-7b-a1b": "inclusionAI/LLaDA-MoE-7B-A1B-Instruct",
    "llada2.0-mini": "inclusionAI/LLaDA2.0-mini-preview",
}
HF_TOKEN = None          # só para modelos fechados; no Kaggle use Add-ons > Secrets com o nome HF_TOKEN
APAGAR_EMBEDDINGS = True # apaga cada embedding depois da sonda (economiza disco)
DATASET_DIR = None       # pasta com sonda_embedding.py e os parquets; None = procurar

import os, sys, glob, json, struct, shutil, subprocess, urllib.request, zipfile
from pathlib import Path
import pandas as pd

def _achar():
    for root in ("/kaggle/input", "/content", os.getcwd()):
        for f in glob.glob(f"{root}/**/sonda_embedding.py", recursive=True):
            return Path(f).parent
        for z in glob.glob(f"{root}/**/sonda_kaggle*.zip", recursive=True):
            dest = Path("/tmp/sonda_kaggle"); zipfile.ZipFile(z).extractall(dest)
            return next(dest.rglob("sonda_embedding.py")).parent
    raise FileNotFoundError("não achei sonda_embedding.py: suba sonda_kaggle.zip como Input ou ponha o caminho em DATASET_DIR")

DADOS = Path(DATASET_DIR) if DATASET_DIR else _achar()
WORK = Path("/kaggle/working") if os.path.isdir("/kaggle/working") else Path.cwd()
OUT = WORK / "sonda_resultados"; EMB = WORK / "embeddings"
OUT.mkdir(parents=True, exist_ok=True); EMB.mkdir(parents=True, exist_ok=True)
if HF_TOKEN is None:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        pass
try:
    import sklearn  # noqa
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "scikit-learn"], check=True)
print("dados:", DADOS); print("saída:", OUT)
'''

BAIXAR = r'''# ---------------- baixar só o tokenizador e o embedding (requisições HTTP Range)
SUFIXOS = ("wte.weight", "embed_tokens.weight", "word_embeddings.weight", "tok_embeddings.weight")

def _get(url, rng=None):
    h = {"User-Agent": "sonda-swpc"}
    if rng: h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    if HF_TOKEN: h["Authorization"] = f"Bearer {HF_TOKEN}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120) as r:
        return r.read()

def baixar_embedding(repo, pasta):
    pasta = Path(pasta); pasta.mkdir(parents=True, exist_ok=True)
    alvo = pasta / "model.safetensors"
    if alvo.exists() and (pasta / "tokenizer.json").exists():
        print("  já baixado:", pasta); return
    u = lambda f: f"https://huggingface.co/{repo}/resolve/main/{f}"
    try:
        (pasta / "tokenizer.json").write_bytes(_get(u("tokenizer.json")))
    except urllib.error.HTTPError:   # tokenizadores Qwen2 (Dream) só têm vocab.json
        vocab = json.loads(_get(u("vocab.json")))
        (pasta / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE", "vocab": vocab}}, ensure_ascii=False))
    try:
        wm = json.loads(_get(u("model.safetensors.index.json")))["weight_map"]
        chave = next(k for k in wm if k.endswith(SUFIXOS)); shard = u(wm[chave])
    except urllib.error.HTTPError:
        shard = u("model.safetensors"); chave = None
    hlen = struct.unpack("<Q", _get(shard, (0, 7)))[0]
    hdr = json.loads(_get(shard, (8, 8 + hlen - 1)))
    chave = chave or next(k for k in hdr if k.endswith(SUFIXOS))
    meta = hdr[chave]; a, b = meta["data_offsets"]
    print(f"  {chave} {meta['dtype']} {meta['shape']} {(b - a) / 2**30:.2f} GiB")
    novo = json.dumps({chave: {"dtype": meta["dtype"], "shape": meta["shape"], "data_offsets": [0, b - a]}}).encode()
    novo += b" " * (-len(novo) % 8)
    tmp = alvo.with_suffix(".part")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(novo)) + novo)
        passo = 256 * 2**20
        for s in range(8 + hlen + a, 8 + hlen + b, passo):
            f.write(_get(shard, (s, min(s + passo, 8 + hlen + b) - 1)))
    assert tmp.stat().st_size == 8 + len(novo) + (b - a), "download incompleto"
    tmp.rename(alvo)
'''

RODAR = r'''# ---------------- rodar a sonda em cada modelo
def sonda(nome, heldout, saida):
    pasta = EMB / nome
    r = subprocess.run([sys.executable, str(DADOS / "sonda_embedding.py"), "--dataset", str(DADOS / "swpc_dataset.parquet"),
                        "--heldout", str(heldout), "--tokenizer", str(pasta / "tokenizer.json"), "--shard", str(pasta),
                        "--out", str(saida)], capture_output=True, text=True)
    (saida / "sonda.log").write_text(r.stdout + r.stderr)
    if r.returncode:
        print(r.stderr[-1500:]); return None
    return json.loads((saida / "sonda_embedding.json").read_text())

def linha(nome, e):
    E, R = e["embedding"], e["random_control"]; p = lambda t, k, d=E: round(100 * d[t][k], 1)
    return {"modelo": nome, "reservados_1tok": e["test_heldout"], "treino": e["train"],
            "c1": p("c1", "probe"), "c1_maj": p("c1", "majority"), "c1_knn": p("c1", "knn10"),
            "c0": p("c0", "probe"), "c0_maj": p("c0", "majority"), "c0_knn": p("c0", "knn10"),
            "op": p("op", "probe"), "op_maj": p("op", "majority"), "folhas": p("leaves", "probe"),
            "aleat_c0": p("c0", "probe", R), "aleat_c1": p("c1", "probe", R)}

linhas = []
for nome, repo in MODELOS.items():
    print(f"== {nome} ({repo})")
    try:
        baixar_embedding(repo, EMB / nome)
    except Exception as ex:
        print("  ERRO no download:", ex); linhas.append({"modelo": nome, "erro": f"download: {ex}"}); continue
    (OUT / nome).mkdir(exist_ok=True)
    e = sonda(nome, DADOS / "heldout.parquet", OUT / nome)
    linhas.append(linha(nome, e) if e else {"modelo": nome, "erro": "sonda (ver sonda.log)"})
    print("  ", linhas[-1])

tab = pd.DataFrame(linhas)
if "c1" in tab: tab = tab.sort_values(["c1", "c0"], ascending=False, na_position="last")
tab.to_csv(OUT / "comparacao_difusao.csv", index=False)
tab
'''

JUSTA = md("""## Comparação justa: só os reservados que são 1 token em todos os modelos

Cada tokenizador põe em 1 token um conjunto um pouco diferente de caracteres (o Dream cobre 308 dos 312, os outros 298), então a
tabela acima testa conjuntos ligeiramente diferentes. Aqui a sonda roda de novo, restrita aos reservados comuns a todos.""")

JUSTA_CODE = r'''sys.path.insert(0, str(DADOS))
from sonda_embedding import single_token_ids
held = pd.read_parquet(DADOS / "heldout.parquet")
ok = [n for n in MODELOS if (EMB / n / "tokenizer.json").exists()]
comum = set(held["char"])
for n in ok:
    comum &= set(single_token_ids(EMB / n / "tokenizer.json", list(held["char"])))
print(len(comum), "reservados comuns a", ok)
pd.DataFrame({"char": sorted(comum)}).to_parquet(OUT / "heldout_comum.parquet", index=False)
linhas_c = []
for n in ok:
    (OUT / n / "comum").mkdir(parents=True, exist_ok=True)
    e = sonda(n, OUT / "heldout_comum.parquet", OUT / n / "comum")
    if e: linhas_c.append(linha(n, e))
tab_c = pd.DataFrame(linhas_c).sort_values(["c1", "c0"], ascending=False)
tab_c.to_csv(OUT / "comparacao_difusao_comum.csv", index=False)
tab_c
'''

TUDO = md("""## Todos os modelos: os do monitor mais os de difusão

Junta a tabela do monitor (`comparacao_modelos.csv`, rodada por ele com a mesma sonda) com a desta execução. As colunas `swwc_*`
vêm só da tabela dele (a sonda SWWC não roda aqui).""")

TUDO_CODE = r'''mon = pd.read_csv(DADOS / "comparacao_modelos.csv"); mon["fonte"] = "monitor"
nos = tab.drop(columns=[c for c in tab if c not in ("modelo", "reservados_1tok", "c1", "c0", "op", "op_maj", "erro")]).copy()
nos["fonte"] = "este notebook"; nos["gera_texto"] = True
swwc = [c for c in mon if c.startswith("swwc")]
nos = nos.merge(mon[["modelo"] + swwc], on="modelo", how="left")  # SWWC do monitor, quando ele rodou o mesmo modelo
geral = pd.concat([mon[~mon["modelo"].isin(nos["modelo"])], nos], ignore_index=True)
geral = geral.sort_values(["c1", "c0"], ascending=False, na_position="last")
geral.to_csv(OUT / "comparacao_todos.csv", index=False)
pd.set_option("display.max_rows", 100)
geral
'''

FIM = r'''# ---------------- empacotar os resultados (aba Output > sonda_resultados.zip)
if APAGAR_EMBEDDINGS:
    shutil.rmtree(EMB, ignore_errors=True)
shutil.make_archive(str(WORK / "sonda_resultados"), "zip", OUT)
print("ok:", WORK / "sonda_resultados.zip")
'''

LEITURA = md("""## Como ler

- **c1** (2º componente) é o gargalo: é o que o LLaDA erra nos caracteres novos. Compare com `c1_maj` (chutar sempre o mais comum) e
  `aleat_c1` (a mesma sonda em vetores aleatórios, que deve ficar perto do `c1_maj`).
- **c0** (1º componente, em geral o radical) mostra o mesmo, com números maiores.
- **op** fica perto de `op_maj` em todos os modelos: o operador do topo não está no embedding.
- `knn` é um controle alternativo (voto dos 10 vizinhos mais próximos por cosseno).
- Os números são um **piso**: no LLaDA-8B, o ajuste fino levou o c1 de ~4% para ~12%.""")

nb = {"cells": [md(INTRO), code(CFG), code(BAIXAR), code(RODAR), JUSTA, code(JUSTA_CODE), TUDO, code(TUDO_CODE), code(FIM), LEITURA],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
ent = HERE / "entrega"; ent.mkdir(exist_ok=True)
json.dump(nb, open(ent / "sonda_modelos_kaggle.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

with zipfile.ZipFile(ent / "sonda_kaggle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.write(MON / "sonda_embedding.py", "sonda_kaggle/sonda_embedding.py")
    z.write(MON / "resultados/modelos/comparacao_modelos.csv", "sonda_kaggle/comparacao_modelos.csv")
    z.write(HERE / "swpc_dataset.parquet", "sonda_kaggle/swpc_dataset.parquet")
    z.write(HERE / "heldout.parquet", "sonda_kaggle/heldout.parquet")
    z.writestr("sonda_kaggle/LEIA-ME.txt",
               "sonda_embedding.py e comparacao_modelos.csv: do monitor, sem alterações.\n"
               "swpc_dataset.parquet: colunas char, expr (BNF_Expr_Componentes da planilha SWPC corrigida).\n"
               "heldout.parquet: os 312 caracteres reservados (mesma lista dos treinos do monitor).\n")
print("ok", ent)
