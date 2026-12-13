"""Gera sonda_papeis_kaggle.ipynb e sonda_papeis_kaggle.zip."""
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
SONDA = HERE.parent
MON = SONDA.parent / "monitor_zip/x/swpc_scripts"

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

INTRO = """# Sonda SWPC por papel (semântico × fonético) em todos os modelos

Versão 2 da sonda de embedding, com as mudanças pedidas pelo professor Li:

- **Papel pelo marcador.** Além do 1º e do 2º componente por posição (c0, c1, como o monitor), os componentes são agrupados pelo
  papel que a gramática marca: `/` = semântico primeiro, `‡` = semântico segundo. Alvos `sem` e `fon` (só componentes simples, mesma
  população de c0/c1) e `sem_n` e `fon_n` (um filho composto também conta, nomeado pelo caractere: `TB/<龶,月>` → 青).
- **形声 separados dos demais.** Cada caractere recebe um tipo provável pela pronúncia (pypinyin): **形声** quando o componente
  fonético compartilha a sílaba ou a final com o caractere, **parcial** quando só a inicial, **outros** quando nenhuma (会意, 指事,
  象形, ou som que mudou, como 江/工). O acerto nos reservados sai separado por tipo.
- **Som por posição e por papel.** Quanto o 2º componente e o componente fonético compartilham a pronúncia do caractere (não depende
  do modelo).
- **Pares mínimos.** Os conjuntos do professor (清晴请蜻; 江河洗流; 摸模幕; 枷痂贺) saem do treino e são previstos um a um.
- **SWWC.** A sonda de palavras do monitor (`sonda_swwc.py`, sem alterações) roda em todos os modelos.

São **28 modelos**: os 24 da tabela do monitor (mesmos nomes) e os 4 de difusão (LLaDA-8B, Dream 7B, LLaDA-MoE 7B-A1B e
LLaDA2.0-mini). Do Hugging Face vêm só o tokenizador e a matriz de embedding de cada modelo, não o modelo inteiro.

## Como rodar
1. Suba `sonda_papeis_kaggle.zip` como Dataset (*Add Input*). O Kaggle descompacta sozinho.
2. Em *Settings*: **Internet ligada** (precisa de verificação por telefone) e acelerador **None** (não usa GPU).
3. *Run All*. Leva cerca de 1 a 2 horas: uns 2 minutos por modelo, mais o download (até 2,8 GB no Gemma 4 31B).
4. Os resultados ficam em `/kaggle/working/sonda_papeis/` e em `sonda_papeis.zip` (aba *Output*). Se a sessão cair, rode de novo:
   os modelos já concluídos são pulados e os que deram erro são tentados de novo.

**Licenças.** Llama 3 e EmbeddingGemma pedem aceite de licença no Hugging Face. Sem token, o notebook usa cópias abertas dos
mesmos pesos (unsloth). Para usar os repositórios oficiais, aceite a licença no site e salve o seu token em *Add-ons > Secrets*
com o nome `HF_TOKEN`.
"""

CFG = r'''# ---------------- configuração
SELECAO = None        # None = todos os modelos de modelos.py; ou uma lista de nomes, ex.: ["llada-8b-instruct", "dream-7b-instruct"]
COMUM_MIN = 280       # comparação justa: modelos com pelo menos isto de reservados em 1 token entram no conjunto comum
HF_TOKEN = None       # opcional; no Kaggle, Add-ons > Secrets com o nome HF_TOKEN
DATASET_DIR = None    # pasta com sonda_papeis.py; None = procurar

import os, sys, glob, json, shutil, subprocess, time, urllib.error, zipfile
from pathlib import Path
import pandas as pd

def _achar():
    for root in ("/kaggle/input", "/content", os.getcwd()):
        for f in glob.glob(f"{root}/**/sonda_papeis.py", recursive=True):
            return Path(f).parent
        for z in glob.glob(f"{root}/**/sonda_papeis_kaggle*.zip", recursive=True):
            dest = Path("/tmp/sonda_papeis_kaggle"); zipfile.ZipFile(z).extractall(dest)
            return next(dest.rglob("sonda_papeis.py")).parent
    raise FileNotFoundError("não achei sonda_papeis.py: suba sonda_papeis_kaggle.zip como Input ou ponha o caminho em DATASET_DIR")

DADOS = Path(DATASET_DIR) if DATASET_DIR else _achar()
WORK = Path("/kaggle/working") if os.path.isdir("/kaggle/working") else Path.cwd()
OUT = WORK / "sonda_papeis"; OUT.mkdir(parents=True, exist_ok=True)
EMB = Path("/tmp/sonda_embeddings"); EMB.mkdir(parents=True, exist_ok=True)   # fora de /kaggle/working: não ocupa o Output
if HF_TOKEN is None:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        pass
for mod, pkg in (("pypinyin", "pypinyin"), ("sklearn", "scikit-learn")):
    try:
        __import__(mod)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
sys.path.insert(0, str(DADOS))
from modelos import MODELOS
from baixar import baixar, tokenizador
from sonda_embedding import single_token_ids
NOMES = [n for n in MODELOS if SELECAO is None or n in SELECAO]
print("dados:", DADOS, "| saída:", OUT, "| modelos:", len(NOMES), "| token HF:", "sim" if HF_TOKEN else "não")
'''

TOK = r'''# ---------------- passo 1: só os tokenizadores (rápido), para montar o conjunto comum de reservados
def repo_de(nome, acao):
    """Roda acao(repo, tok, chave) no repositório oficial; se ele pedir licença (401/403), na cópia aberta."""
    repo, tok, alt, chave = MODELOS[nome]
    try:
        return repo, acao(repo, tok, chave)
    except urllib.error.HTTPError as ex:
        if ex.code in (401, 403) and alt:
            print(f"  {repo} pede licença; usando {alt}")
            return alt, acao(alt, tok, chave)
        raise

held = list(pd.read_parquet(DADOS / "heldout.parquet")["char"])
cobertura = {}
for nome in NOMES:
    pasta = EMB / nome; pasta.mkdir(exist_ok=True)
    try:
        if not (pasta / "tokenizer.json").exists():
            repo_de(nome, lambda r, t, c: tokenizador(r, pasta, t, HF_TOKEN))
        cobertura[nome] = set(single_token_ids(pasta / "tokenizer.json", held))
    except Exception as ex:
        print(f"{nome}: ERRO no tokenizador: {ex}")
cob = pd.Series({n: len(s) for n, s in cobertura.items()}, name="reservados_1tok").sort_values(ascending=False)
NO_COMUM = [n for n, k in cob.items() if k >= COMUM_MIN]
comum = set.intersection(*(cobertura[n] for n in NO_COMUM)) if NO_COMUM else set()
pd.DataFrame({"char": sorted(comum)}).to_parquet(OUT / "heldout_comum.parquet", index=False)
print(f"{len(comum)} reservados em 1 token em todos os {len(NO_COMUM)} modelos com >= {COMUM_MIN}")
cob.to_frame()
'''

LOOP = r'''# ---------------- passo 2: embedding + sondas, um modelo por vez (o embedding é apagado depois)
def rodar(script, args, log):
    r = subprocess.run([sys.executable, str(DADOS / script), *map(str, args)], capture_output=True, text=True)
    Path(log).write_text(r.stdout + r.stderr)
    return r.returncode == 0

for i, nome in enumerate(NOMES, 1):
    o = OUT / nome; o.mkdir(exist_ok=True)
    if (o / "feito.json").exists() and "erro" not in json.loads((o / "feito.json").read_text()):
        print(f"[{i}/{len(NOMES)}] {nome}: já feito"); continue
    t0 = time.time(); pasta = EMB / nome
    print(f"[{i}/{len(NOMES)}] {nome}", flush=True)
    estado = {"modelo": nome}
    try:
        repo, info = repo_de(nome, lambda r, t, c: baixar(r, pasta, t, HF_TOKEN, c))
        estado.update(repo=repo, **{k: info[k] for k in ("chave", "dtype", "shape")})
        print(f"  {repo} {info['chave']} {info['dtype']} {info['shape']}", flush=True)
    except Exception as ex:
        estado["erro"] = f"download: {ex}"; print("  ERRO", estado["erro"])
        (o / "feito.json").write_text(json.dumps(estado)); continue
    base = ["--dataset", DADOS / "swpc_dataset.parquet", "--heldout", DADOS / "heldout.parquet",
            "--tokenizer", pasta / "tokenizer.json", "--shard", pasta, "--sonda-dir", DADOS]
    estado["papeis"] = rodar("sonda_papeis.py", base + ["--out", o], o / "papeis.log")
    if nome in NO_COMUM:
        estado["papeis_comum"] = rodar("sonda_papeis.py", base + ["--out", o / "comum", "--avaliar", OUT / "heldout_comum.parquet"],
                                       o / "papeis_comum.log")
    estado["swwc"] = rodar("sonda_swwc.py", ["--planilha", DADOS / "swwc.parquet", "--tokenizer", pasta / "tokenizer.json",
                                             "--shard", pasta, "--out", o], o / "swwc.log")
    shutil.rmtree(pasta, ignore_errors=True)
    estado["segundos"] = round(time.time() - t0)
    (o / "feito.json").write_text(json.dumps(estado, ensure_ascii=False))
    print("  ", {k: v for k, v in estado.items() if k in ("papeis", "papeis_comum", "swwc", "segundos")}, flush=True)
'''

TAB = r'''# ---------------- passo 3: tabelas
ALVOS = ["op", "c0", "c1", "sem", "fon", "sem_n", "fon_n"]

def linha(nome, arq):
    e = json.loads(arq.read_text())
    r = {"modelo": nome, "reservados_1tok": e.get("reservados_avaliados", e.get("reservados_1tok"))}
    if "embedding" not in e:
        r["erro"] = e.get("erro", "sem resultado"); return r
    E, A = e["embedding"], e["aleatorio"]
    for t in ALVOS + ["leaves"]:
        if "probe" in E[t]:
            r[t] = round(100 * E[t]["probe"], 1); r[t + "_maj"] = round(100 * E[t]["majority"], 1)
            r[t + "_aleat"] = round(100 * A[t]["probe"], 1)
    for t in ("sem", "fon"):
        for g in ("形声", "outros"):
            if g in E[t].get("por_tipo", {}):
                r[f"{t}_{g}"] = round(100 * E[t]["por_tipo"][g]["probe"], 1)
    pm = [x for l in e.get("pares_minimos", {}).values() for x in l if x.get("status") == "ok"]
    r["pm_sem_n"] = f"{sum(x.get('sem_n_ok', False) for x in pm)}/{len(pm)}"
    r["pm_fon_n"] = f"{sum(x.get('fon_n_ok', False) for x in pm)}/{len(pm)}"
    return r

def swwc(nome):
    f = OUT / nome / "sonda_swwc.json"
    if not f.exists(): return {}
    x = json.loads(f.read_text()).get("partes", {})
    return {"swwc_fam": round(100 * x["familia"]["acuracia"], 1), "swwc_maj": round(100 * x["familia"]["majoritaria"], 1),
            "swwc_n": x.get("n")} if "familia" in x else {}

linhas, linhas_c, pares = [], [], []
for nome in NOMES:
    f = OUT / nome / "sonda_papeis.json"
    if not f.exists():
        fe = OUT / nome / "feito.json"
        linhas.append({"modelo": nome, "erro": json.loads(fe.read_text()).get("erro", "não rodou") if fe.exists() else "não rodou"})
        continue
    linhas.append({**linha(nome, f), **swwc(nome)})
    fc = OUT / nome / "comum" / "sonda_papeis.json"
    if fc.exists(): linhas_c.append(linha(nome, fc))
    for g, l in json.loads(f.read_text()).get("pares_minimos", {}).items():
        for x in l:
            pares.append({"modelo": nome, "conjunto": g, **x})

ordem = lambda d: d.sort_values(["fon", "sem"], ascending=False, na_position="last") if "fon" in d else d
tab = ordem(pd.DataFrame(linhas)); tab_c = ordem(pd.DataFrame(linhas_c)); pm = pd.DataFrame(pares)
mon = pd.read_csv(DADOS / "comparacao_modelos.csv")[["modelo", "c1", "c0"]].rename(columns={"c1": "c1_monitor", "c0": "c0_monitor"})
tab = tab.merge(mon, on="modelo", how="left")
tab.to_csv(OUT / "comparacao_papeis.csv", index=False)
tab_c.to_csv(OUT / "comparacao_papeis_comum.csv", index=False)
pm.to_csv(OUT / "pares_minimos.csv", index=False)
qualquer = next((OUT / n / "sonda_papeis.json" for n in NOMES if (OUT / n / "sonda_papeis.json").exists()), None)
if qualquer:
    som = json.loads(qualquer.read_text())["som"]
    (OUT / "som_por_papel.json").write_text(json.dumps(som, ensure_ascii=False, indent=2))
pd.set_option("display.max_rows", 200, "display.max_columns", 60, "display.width", 250)
print("Principais colunas (todos os reservados de 1 token de cada modelo):")
tab[["modelo", "reservados_1tok", "op", "op_maj", "c0", "sem", "c1", "fon", "fon_maj", "sem_n", "fon_n",
     "sem_形声", "fon_形声", "sem_outros", "fon_outros", "pm_sem_n", "pm_fon_n", "swwc_fam", "swwc_maj", "c1_monitor", "c0_monitor"]
    if "fon" in tab else ["modelo"]]
'''

COMUM = r'''print(f"Comparação justa: só os {len(comum)} reservados que são 1 token em todos os modelos com >= {COMUM_MIN}")
tab_c[["modelo", "reservados_1tok", "op", "op_maj", "c0", "sem", "c1", "fon", "sem_n", "fon_n", "sem_形声", "fon_形声"]] if len(tab_c) else tab_c
'''

SOM = r'''# som: quanto cada filho compartilha a pronúncia do caractere (independe do modelo)
s = json.loads((OUT / "som_por_papel.json").read_text())
nomes = {"rel_c0": "1º filho (posição)", "rel_c1": "2º filho (posição)", "rel_sem": "semântico (marcador)", "rel_fon": "fonético (marcador)"}
display(pd.DataFrame({nomes[k]: v for k, v in s.items() if k in nomes}).T.rename(columns={"silaba": "% mesma sílaba",
        "silaba_ou_final": "% sílaba ou final", "alguma": "% sílaba, final ou inicial"}))
print("tipos:", s["tipos"], "| marcador:", s["marcador"])
'''

PM = r'''# pares mínimos: previsão de cada caractere (sem_n/fon_n = componente semântico/fonético, compostos nomeados)
cols = [c for c in ["modelo", "conjunto", "char", "status", "tipo", "sem_n_ouro", "sem_n_pred", "sem_n_ok", "fon_n_ouro", "fon_n_pred", "fon_n_ok"] if c in pm]
pm[pm["modelo"].isin(tab["modelo"].head(6))][cols] if len(pm) else pm
'''

FIM = r'''# ---------------- empacotar (aba Output > sonda_papeis.zip)
shutil.make_archive(str(WORK / "sonda_papeis"), "zip", OUT)
print("ok:", WORK / "sonda_papeis.zip")
'''

LER = md("""## Como ler

- **`comparacao_papeis.csv`**, uma linha por modelo. Em cada alvo: `X` (sonda), `X_maj` (classe majoritária) e `X_aleat` (vetores
  aleatórios, que devem ficar perto de `X_maj`).
  - `c0`/`c1`: por posição, como o monitor. `c1_monitor`/`c0_monitor` repetem os números dele para conferir (diferem só onde a
    planilha corrigida ou os pesos originais, no lugar do GGUF, mudam algo).
  - `sem`/`fon`: os mesmos componentes simples, agrupados pelo marcador. Como 2.940 das 3.212 raízes usam `/`, a posição e o
    papel coincidem em cerca de 91% dos casos: a diferença entre `c1` e `fon` vem das 272 raízes com `‡`.
  - `sem_n`/`fon_n`: incluem filhos compostos, nomeados pelo caractere (青 em 清).
  - `sem_形声`, `fon_形声`, `sem_outros`, `fon_outros`: acerto separado por tipo provável.
  - `pm_sem_n`, `pm_fon_n`: acertos nos pares mínimos.
  - `swwc_fam`, `swwc_maj`: sonda SWWC do monitor (família do operador, a partir dos dois caracteres).
- **`comparacao_papeis_comum.csv`**: o mesmo, só nos reservados comuns a todos os modelos com boa cobertura.
- **`pares_minimos.csv`**: previsão por caractere e por modelo.
- **`som_por_papel.json`**: relação de pronúncia por posição e por papel, e a contagem de tipos.
- Pasta de cada modelo: `sonda_papeis.json` (completo, com o acerto por tipo), `predicoes_reservados.csv` (previsão por caractere),
  `sonda_swwc.json` e os logs.

Os números são um **piso**: no LLaDA-8B, o ajuste fino levou o c1 de ~4% para ~12%. O tipo 形声 vem da pronúncia moderna, então
é conservador (江 jiāng × 工 gōng cai em "outros").""")

nb = {"cells": [md(INTRO), code(CFG), code(TOK), code(LOOP), code(TAB), code(COMUM), code(SOM), code(PM), code(FIM), LER],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
ent = HERE / "entrega"; ent.mkdir(exist_ok=True)
json.dump(nb, open(ent / "sonda_papeis_kaggle.ipynb", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

with zipfile.ZipFile(ent / "sonda_papeis_kaggle.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in ("sonda_papeis.py", "baixar.py", "modelos.py", "pares_minimos_v2.json"):
        z.write(HERE / f, f"sonda_papeis_kaggle/{f}")
    z.write(MON / "sonda_embedding.py", "sonda_papeis_kaggle/sonda_embedding.py")
    z.write(MON / "sonda_swwc.py", "sonda_papeis_kaggle/sonda_swwc.py")
    z.write(MON / "resultados/modelos/comparacao_modelos.csv", "sonda_papeis_kaggle/comparacao_modelos.csv")
    for f in ("swpc_dataset.parquet", "heldout.parquet", "swwc.parquet"):
        z.write(SONDA / f, f"sonda_papeis_kaggle/{f}")
    z.writestr("sonda_papeis_kaggle/LEIA-ME.txt",
               "sonda_embedding.py, sonda_swwc.py e comparacao_modelos.csv: do monitor, sem alterações.\n"
               "sonda_papeis.py: sonda por papel (semântico x fonético), pares mínimos e tipo 形声; importa sonda_embedding.py.\n"
               "baixar.py: baixa só o tokenizador e o embedding de entrada do Hugging Face. modelos.py: lista de modelos.\n"
               "swpc_dataset.parquet: char, expr (BNF_Expr_Componentes de SWPC-BNF_Manual_revised_17112026_..._corrigida.xlsx).\n"
               "heldout.parquet: os 312 reservados. swwc.parquet: FN_SWWC-BNF_3000 v2.2 VC 18112026.xlsx, primeira aba.\n")
print("ok", ent)
