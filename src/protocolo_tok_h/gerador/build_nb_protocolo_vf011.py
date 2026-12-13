"""Gera entrega/protocolo_tok_h.ipynb e entrega/diffusion_dados_protocolo_vf011.zip."""
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
PKG = HERE / "novo"
ENT = HERE.parent / "entrega"
PASTA = "protocolo_vf011"

md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}

INTRO = """# Protocolo XS-BNF v0.1 (SWPC) com o adaptador tok_h (VF011, várias tarefas)

Mesmo conjunto (XS-BNF-test-v0.1-draft-d2), mesma geração (tela 512, blocos de 32, temperatura 0) e mesmo corretor da
rodada de 07/12, em que o professor viu o colapso de formato do adaptador de uma tarefa só (`llada_A_esp_s0`: T4 1/28,
contra 10/28 do B0). Aqui entra o adaptador do corpus de várias tarefas com a decomposição (`llada_cod_tok_h_s0`, 4 épocas).

- **Só o tok_h é gerado** (136 respostas). As respostas de B0 e de `llada_A_esp_s0` de 07/12 vêm no pacote e são
  recorrigidas junto: o vazamento recalculado com o treino do tok_h tira do T2/T3 exatamente os mesmos itens.
- **O tok_h escreve as folhas em código** (`[Rl]`): a resposta original fica em `raw_output_original`, e o corretor lê o
  código sem colchetes e o traduz pela tabela da VF011.
- **Duas correções**: a oficial e uma de sensibilidade em que as macros da VF011 (喿, 叕) valem pela forma expandida.

Detalhes da revisão do conjunto: `REVISAO.md` no pacote.

## Como rodar no Colab (L4)
1. Ponha `diffusion_dados_protocolo_vf011.zip` em `MyDrive/swpc_codigos/`. O adaptador já está no Drive, em
   `MyDrive/swpc_codigos/codigos/runs/llada_cod_tok_h_s0/` (a rodada tok_h de 4 épocas). O notebook confere se
   `adapter_config.json` e `codigos.pt` estão lá.
2. *Runtime → Change runtime type → L4 GPU*; *Run all*. Deve levar menos de 1 h.
3. Se a sessão cair, rode tudo de novo: as respostas são gravadas item a item no Drive.
4. Saída: `MyDrive/swpc_codigos/protocolo_tok_h_resultados.zip`.

No Kaggle: anexe o zip e a pasta do adaptador como Inputs, GPU T4 ×2, *Save & Run All*.
"""

CFG = r'''# ---------------- configuração
NOME = "llada_cod_tok_h_s0"      # pasta do adaptador (runs/<NOME>) e nome da linha na tabela
PRINCIPAL = ["0.0:0"]
VARIANCIA = []                   # ["0.7:0", "0.7:1", "0.7:2"]: 3x o tempo
LIMITE_ITENS = None              # ex.: 8 para um teste rápido
HORAS = 23
DRIVE_DIR = "/content/drive/MyDrive/swpc_codigos"
DATASET_DIR = None

import os, sys, glob, json, shutil, subprocess, time, zipfile, io, contextlib
from pathlib import Path
INICIO = time.time(); PRAZO = INICIO + HORAS * 3600
os.environ["USE_TF"] = "0"; os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"   # o transformers não carrega o TensorFlow (só PyTorch)
KAGGLE = os.path.isdir("/kaggle/working")
COLAB = not KAGGLE and ("google.colab" in sys.modules or os.path.isdir("/content"))
if COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.46,<5", "peft>=0.13,<0.18", "accelerate",
                "openpyxl", "pyyaml"], check=True)
RAIZES = ["/kaggle/input"] if KAGGLE else [DRIVE_DIR, "/content"]

def _achar():
    for root in RAIZES + [os.getcwd()]:
        for f in glob.glob(f"{root}/**/{'protocolo_vf011'}/protocolo_kaggle.py", recursive=True):
            return Path(f).parent
        for z in glob.glob(f"{root}/**/diffusion_dados_protocolo_vf011*.zip", recursive=True):
            dest = Path("/tmp/protocolo_vf011"); shutil.rmtree(dest, ignore_errors=True); zipfile.ZipFile(z).extractall(dest)
            return next(dest.rglob("protocolo_kaggle.py")).parent
    raise FileNotFoundError("não achei diffusion_dados_protocolo_vf011.zip (Colab: em " + DRIVE_DIR + "; Kaggle: Input)")

def _adaptador():
    achados = []
    for root in RAIZES:
        achados += glob.glob(f"{root}/**/{NOME}/adapter_config.json", recursive=True)
    achados = [a for a in achados if "_epocas" not in a and "_retomada" not in a]
    for a in sorted(achados):
        d = Path(a).parent
        if (d / "codigos.pt").exists():
            return d
    raise FileNotFoundError(f"não achei o adaptador {NOME}/ com adapter_config.json e codigos.pt "
                            f"(Colab: {DRIVE_DIR}/codigos/runs/{NOME}/; Kaggle: anexe a pasta como Input)")

D = Path(DATASET_DIR) if DATASET_DIR else _achar()
AD = _adaptador()
WORK = Path("/kaggle/working") if KAGGLE else (Path(DRIVE_DIR) if COLAB else Path.cwd())
TS = D / "testsets"; V = D / "vf011"
MANIFEST = json.loads((TS / "MANIFEST.json").read_text()); VERSAO = MANIFEST["version"]
TESTE = str(TS / f"swpc_{VERSAO}.jsonl")
OUT = WORK / "protocolo_tok_h" / VERSAO / "SWPC"; OUT.mkdir(parents=True, exist_ok=True)
for f in glob.glob(f"/kaggle/input/**/protocolo_tok_h/{VERSAO}/SWPC", recursive=True):  # retomada no Kaggle
    if Path(f).resolve() != OUT.resolve():
        shutil.copytree(f, OUT, dirs_exist_ok=True); print("retomando de", f)
import torch
print("pacote:", D); print("adaptador:", AD, sorted(p.name for p in AD.iterdir()))
print("GPUs:", [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], "| testes:", VERSAO)
assert torch.cuda.device_count(), "sem GPU: Runtime > Change runtime type > L4"
'''

LEAK = r'''# ---------------- vazamento: bases SWPC (17/11 e VF011) + treino A/A_esp + corpus tok_h (um relatório para as três linhas)
sys.path.insert(0, str(D / "xsbnf")); sys.path.insert(0, str(D))
import leakage_check
LEAKF = OUT / "leakage_grupo_diffusion"
sys.argv = ["leakage_check.py", "--testset", TESTE, "--swpc-base", str(V / "base_uniao.tsv"),
            "--train-jsonl", str(V / "treino_SWPC_A.jsonl"), str(V / "treino_tok_h.jsonl"),
            "--name", "Grupo Diffusion, SWPC: bases SWPC (17/11 e VF011) + treino A/A_esp + corpus tok_h", "--out", str(LEAKF)]
with contextlib.redirect_stdout(io.StringIO()):
    leakage_check.main()
print(json.load(open(f"{LEAKF}.json"))["counts"])
'''

RUN = r'''# ---------------- geração do tok_h (as respostas de B0 e A_esp de 07/12 vêm do pacote)
for d in (D / "anteriores_d2" / "SWPC").iterdir():
    dest = OUT / d.name
    if not (dest / "raw.jsonl").exists():
        shutil.copytree(d, dest, dirs_exist_ok=True); print("de 07/12:", d.name)
cmd = [sys.executable, str(D / "protocolo_kaggle.py"), "--modelo", "llada", "--nome", NOME, "--adaptador", str(AD),
       "--codigos", str(V / "codigos.json"), "--testset", TESTE, "--scripts", str(D / "xsbnf"),
       "--code-table", str(V / "code_table_vf011.tsv"), "--manifest", str(TS / "MANIFEST.json"),
       "--leakage", f"{LEAKF}.json", "--out", str(OUT), "--rodadas", *PRINCIPAL, *VARIANCIA, "--prazo", str(PRAZO)]
if LIMITE_ITENS:
    cmd += ["--limite-itens", str(LIMITE_ITENS)]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(D))
for l in p.stdout:
    print(l, end="", flush=True)
rc = p.wait()
print("código de saída:", rc, "(3 = prazo: rode de novo para continuar)" if rc == 3 else "")
'''

TABELA = r'''# ---------------- correção oficial e de sensibilidade, tabela principal, McNemar e exemplos
import xsbnf_score as XSS
from IPython.display import Markdown, display
def cli(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        XSS.main(argv)
    return buf.getvalue()

LINHAS = ["B0-llada", "llada_A_esp_s0", NOME]
TREINO = json.dumps({"llada_A_esp_s0": "2900 caracteres (SWPC 17/11, uma tarefa)",
                     NOME: "3559 caracteres (VF011, várias tarefas, 4 épocas)"}, ensure_ascii=False)
relatorio = []
for rot, eqf in (("oficial", D / "xsbnf" / "equivalences.yaml"), ("sensibilidade (macros 喿 e 叕 da VF011 expandidas)", V / "equivalences_vf011.yaml")):
    pasta = OUT if rot == "oficial" else OUT.parent / "SWPC_sensibilidade"
    scores = []
    for n in LINHAS:
        for raw in sorted(OUT.glob(f"{n}_no_think_T*_seed*/raw.jsonl")):
            dest = pasta / raw.parent.name; dest.mkdir(parents=True, exist_ok=True)
            t, s = raw.parent.name.rsplit("_T", 1)[1].split("_seed")
            cli(["score", "--testset", TESTE, "--preds", str(raw), "--out", str(dest), "--leakage", f"{LEAKF}.json",
                 "--equivalences", str(eqf), "--code-table", str(V / "code_table_vf011.tsv"), "--model", n,
                 "--mode", "no_think", "--seed", s, "--temperature", t, "--token-limit", "512"])
            shutil.copy(f"{LEAKF}.md", dest / "leakage_report.md")
            scores.append(str(dest / "scores.json"))
    rel = cli(["report", "--testset", TESTE, "--leakage", f"{LEAKF}.json", "--train-size", TREINO, "--scores", *scores])
    (pasta / "tabela_principal.md").write_text(rel, encoding="utf-8")
    relatorio += [f"## Correção {rot}", "", rel, ""]
    princ = {n: pasta / f"{n}_no_think_T0.0_seed0" / "predictions.jsonl" for n in LINHAS}
    for a, b in (("B0-llada", NOME), ("llada_A_esp_s0", NOME)):
        if princ[a].exists() and princ[b].exists():
            txt = cli(["compare", str(princ[a]), str(princ[b])])
            (pasta / f"mcnemar_{a}_vs_{b}.md").write_text(txt, encoding="utf-8")
            relatorio += [f"**McNemar {a} × {b} ({rot})**", "", txt, ""]

# respostas do tok_h lado a lado com o gabarito e com o A_esp (rodada principal)
itens = {(x["item_id"], x["phrasing"]): x for x in map(json.loads, open(TESTE, encoding="utf-8"))}
def respostas(n):
    f = OUT / f"{n}_no_think_T0.0_seed0" / "raw.jsonl"
    return {(r["item_id"], r["phrasing"]): r for r in map(json.loads, open(f, encoding="utf-8"))} if f.exists() else {}
def notas(n):
    f = OUT / f"{n}_no_think_T0.0_seed0" / "predictions.jsonl"
    return {(r["item_id"], r["phrasing"]): r for r in map(json.loads, open(f, encoding="utf-8"))} if f.exists() else {}
R_t, R_a, N_t = respostas(NOME), respostas("llada_A_esp_s0"), notas(NOME)
vaz = json.load(open(f"{LEAKF}.json"))["items"]
relatorio += ["## Respostas (EN-A e ZH de cada item)", "", "| item | formulação | gabarito | tok_h (original) | certo | A_esp (07/12) |",
              "|---|---|---|---|---|---|"]
for (iid, ph), it in itens.items():
    if ph not in ("EN-A", "ZH") or (iid, ph) not in R_t:
        continue
    flag = " (vazado)" if vaz.get(iid) == "exact" and it["set"] in ("T2", "T3") else ""
    g = XSS.gold_text(it)
    t = R_t[(iid, ph)].get("raw_output_original", R_t[(iid, ph)]["raw_output"]).replace("\n", " ⏎ ")[:120]
    a = R_a.get((iid, ph), {}).get("raw_output", "").replace("\n", " ⏎ ")[:80]
    relatorio.append(f"| {iid}{flag} | {ph} | `{g}` | `{t}` | {N_t.get((iid, ph), {}).get('correct', '')} | `{a}` |")
texto = "\n".join(relatorio)
(OUT.parent / "resumo_protocolo_tok_h.md").write_text(texto, encoding="utf-8")
display(Markdown(texto))
z = WORK / "protocolo_tok_h_resultados.zip"
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for p_ in (WORK / "protocolo_tok_h").rglob("*"):
        if p_.is_file():
            f.write(p_, p_.relative_to(WORK))
print(z, round(z.stat().st_size / 1e6, 2), "MB")
'''


def main():
    ENT.mkdir(exist_ok=True)
    nb = {"cells": [md(INTRO), code(CFG), code(LEAK), code(RUN), code(TABELA)],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}, "accelerator": "GPU"},
          "nbformat": 4, "nbformat_minor": 5}
    (ENT / "protocolo_tok_h.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1))
    z = ENT / "diffusion_dados_protocolo_vf011.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(PKG.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                zf.write(f, f"{PASTA}/{f.relative_to(PKG)}")
    print(z, z.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
