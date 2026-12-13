"""Dois produtos da planilha SWPC (sem modelo):

1. marcadores_suspeitos.csv: raízes de dois filhos em que o marcador parece invertido, como em 贺 = TB/<加,贝>. Critério:
   o filho que o marcador chama de semântico compartilha a sílaba (ou a final) com o caractere, e o que ele chama de
   fonético não compartilha nada. Lista para conferência humana, não correção automática.
2. pares_minimos_v2.json: conjuntos de pares mínimos tirados da própria planilha, com componentes que são folhas (sem
   subárvores) e caracteres 形声 pela pronúncia:
   - mesmo fonético, semânticos diferentes (4 caracteres por conjunto);
   - mesmo semântico, fonéticos diferentes, com semânticos de frequência média (nem 氵 nem 扌, que a classe majoritária
     já acerta).

Uso: python pares_e_marcadores.py --dataset swpc_dataset.parquet --sonda-dir PASTA_DO_MONITOR --out PASTA
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--sonda-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--conjuntos", type=int, default=6, help="conjuntos de cada tipo")
    a = p.parse_args()
    sys.path.insert(0, str(Path(a.sonda_dir).resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from sonda_embedding import leaves, parse
    from sonda_papeis import itens

    its, _ = itens(a.dataset, parse, leaves)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    sus = [{"char": t["char"], "op": t["op"], "semantico_pelo_marcador": t["sem_n"], "fonetico_pelo_marcador": t["fon_n"],
            "som_do_semantico": t["rel_sem"], "som_do_fonetico": t["rel_fon"]}
           for t in its if t.get("rel_sem") in ("silaba", "final") and t.get("rel_fon") == "nenhuma"]
    pd.DataFrame(sus).to_csv(out / "marcadores_suspeitos.csv", index=False)

    xs = [t for t in its if t["tipo"] == "形声" and t["sem"] and t["fon"]]  # folhas nos dois papéis
    freq_sem = Counter(t["sem"] for t in xs)
    rng = random.Random(0)
    por_fon = defaultdict(list)
    for t in xs:
        por_fon[t["fon"]].append(t)
    tipo1 = []
    for fon, ts in sorted(por_fon.items(), key=lambda kv: -len(kv[1])):
        sems = {}
        for t in ts:
            sems.setdefault(t["sem"], t["char"])
        if len(sems) >= 4:
            tipo1.append((f"mesmo_fonetico_{fon}", "".join(list(sems.values())[:4])))
        if len(tipo1) == a.conjuntos:
            break
    ordem = [s for s, _ in freq_sem.most_common()]
    medios = [s for s in ordem[4:] if freq_sem[s] >= 8]  # fora dos 4 mais frequentes (氵, 扌, 木, 口...)
    tipo2 = []
    for sem in medios:
        fons = {}
        for t in xs:
            if t["sem"] == sem:
                fons.setdefault(t["fon"], t["char"])
        if len(fons) >= 4:
            tipo2.append((f"mesmo_semantico_{sem}", "".join(rng.sample(list(fons.values()), 4))))
        if len(tipo2) == a.conjuntos:
            break
    pares = dict(tipo1 + tipo2)
    (out / "pares_minimos_v2.json").write_text(json.dumps(pares, ensure_ascii=False, indent=1))
    print(f"{len(sus)} marcadores suspeitos; ex.:", [s["char"] for s in sus[:25]])
    print("semânticos mais frequentes:", freq_sem.most_common(6))
    print(json.dumps(pares, ensure_ascii=False))


if __name__ == "__main__":
    main()
