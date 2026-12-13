"""Testes 5 e 6: a notação atrapalha a tokenização? Parte do "erro" está no gabarito?

Teste 5 (tokenização da notação), com o tokenizador do LLaDA:
  - quantas fichas cada folha e cada operador ocupam, na notação da planilha (LR/<王,月>) e na notação com espaços
    (LR/ < 王 , 月 >, a do ajuste fino);
  - quantas folhas se fundem com o vizinho numa ficha só (',月') na notação da planilha;
  - acerto do modelo ajustado no 1º e no 2º componente conforme a folha certa ocupa 1 ou mais fichas (teste exato de Fisher).
Teste 6 (gabarito × IDS pública CJKVI):
  - concordância da planilha com a IDS no nível da raiz (operador, 1º e 2º filho), nos reservados;
  - erros do modelo que batem com a IDS e não com a planilha (candidatos a "erro do gabarito" ou análise alternativa);
  - acerto do modelo nos reservados da lista de marcadores suspeitos.
O operador da IDS é traduzido para o do SWPC pelo par mais frequente nos caracteres de TREINO (⿰→LR, ⿱→TB...).
Só CPU (baixa o tokenizador do LLaDA, alguns MB).

Uso: python t56_notacao_gabarito.py --dados dados/ --respostas respostas_llada_A_esp_s0.parquet --ids ids.txt
                                   [--suspeitos marcadores_suspeitos.csv] --out resultados/t56
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

from comum import carregar_dados, filhos_ouro, ids_topo, ler_ids, mapa_idc, pct, tokenizador, vazio
from niveis import espacar, norm, raiz

OPR = re.compile(r"[A-Za-z][A-Za-z-]*[/‡]?")


def pecas(resposta):
    """Posições (ini, fim, texto, tipo) das folhas e operadores depois de ' = '."""
    i0 = resposta.index("=") + 1
    out, i, s = [], i0, resposta
    while i < len(s):
        if s[i] in " <>,[]":
            i += 1
            continue
        m = OPR.match(s, i)
        if m and m.end() < len(s) and re.match(r"\s*<", s[m.end():]):
            out.append((m.start(), m.end(), m.group(), "op"))
            i = m.end()
            continue
        j = i
        while j < len(s) and s[j] not in " <>,[]":
            j += 1
        out.append((i, j, s[i:j], "folha"))
        i = j
    return out


def fichas(tok, resposta):
    enc = tok(resposta, add_special_tokens=False, return_offsets_mapping=True)
    return enc["offset_mapping"]


def medir(tok, resposta):
    """Para cada peça: nº de fichas que a tocam e se alguma ficha inclui um caractere visível de fora (fusão)."""
    offs = fichas(tok, resposta)
    r = []
    for a, b, txt, tipo in pecas(resposta):
        toca = [(x, y) for x, y in offs if x < b and y > a]
        fora = any(resposta[k] not in " " for x, y in toca for k in range(x, y) if k < a or k >= b)
        r.append({"texto": txt, "tipo": tipo, "fichas": len(toca), "fundida": fora})
    return r


def fisher(k1, n1, k2, n2):
    try:
        from scipy.stats import fisher_exact
        return fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]
    except Exception:
        return float("nan")


def teste5(tok, tr, res, resp, out):
    md = ["# Teste 5: a notação e a tokenização do LLaDA\n"]
    linhas = []
    for nome, df in (("treino", tr), ("reservado", res)):
        for ch, g in zip(df.char, df.gold):
            for fmt, txt in (("planilha", f"{ch} = {norm(g)}"), ("espacos", f"{ch} = {espacar(g)}")):
                for p in medir(tok, txt):
                    linhas.append({"conjunto": nome, "char": ch, "formato": fmt, **p})
    d = pd.DataFrame(linhas)
    d.to_csv(out / "t5_pecas.csv", index=False)
    md.append("## Fichas por peça, em todas as expressões (treino + reservados)\n")
    md.append("| Formato | Peça | Ocorrências | 1 ficha | 2+ fichas | Fundida com o vizinho |")
    md.append("|---|---|---|---|---|---|")
    for fmt in ("planilha", "espacos"):
        for tipo in ("folha", "op"):
            x = d[(d.formato == fmt) & (d.tipo == tipo)]
            md.append(f"| {fmt} | {tipo} | {len(x)} | {pct(int((x.fichas == 1).sum()), len(x))} | "
                      f"{pct(int((x.fichas > 1).sum()), len(x))} | {pct(int(x.fundida.sum()), len(x))} |")
    md.append("")
    ops = d[(d.formato == "espacos") & (d.tipo == "op")].groupby("texto").fichas.agg(["count", "mean"]).sort_values("count", ascending=False)
    md.append("## Fichas por operador (notação com espaços)\n")
    md.append("| Operador | Ocorrências | Fichas |")
    md.append("|---|---|---|")
    for op, r in ops.head(15).iterrows():
        md.append(f"| `{op}` | {int(r['count'])} | {r['mean']:.0f} |")
    md.append("")
    multi = d[(d.formato == "espacos") & (d.tipo == "folha") & (d.fichas > 1)].texto.value_counts()
    md.append(f"Folhas de 2+ fichas mais comuns: {' '.join(f'{k}({v})' for k, v in multi.head(20).items())}\n")

    # acerto por nº de fichas da folha certa
    cache = {}

    def n_fichas(leaf):  # na notação com espaços a folha ocupa as mesmas fichas em qualquer posição
        if leaf not in cache:
            cache[leaf] = next(p["fichas"] for p in medir(tok, f"X = LR/ < {leaf} , 口 >") if p["tipo"] == "folha")
        return cache[leaf]

    md.append("## Acerto do modelo ajustado conforme a folha certa ocupa 1 ou mais fichas\n")
    md.append("| Conjunto | Componente | Folha de 1 ficha | Folha de 2+ fichas | Fisher p |")
    md.append("|---|---|---|---|---|")
    resumo = {}
    for conj, sp in (("reservado", "reservado"), ("teto", "treino")):
        x = resp[resp.split == sp]
        for col in ("c0", "c1"):
            y = x[x[f"gold_{col}"].notna() & x[col].notna()]
            um = y[y[f"gold_{col}"].map(n_fichas) == 1]
            mais = y[y[f"gold_{col}"].map(n_fichas) > 1]
            k1, k2 = int(um[col].astype(bool).sum()), int(mais[col].astype(bool).sum())
            pv = fisher(k1, len(um), k2, len(mais))
            md.append(f"| {conj} | {col} | {pct(k1, len(um))} | {pct(k2, len(mais))} | {pv:.3g} |")
            resumo[f"{conj}_{col}"] = {"1": [k1, len(um)], "2+": [k2, len(mais)], "p": pv}
    md.append("\nComo ler: se as folhas de 2+ fichas (formas de radical como 氵, 亻, 扌 viram bytes) erram muito mais, a "
              "tokenização da notação pesa; se não houver diferença, ela não explica o resultado. A notação com espaços já "
              "elimina a fusão ',月' (compare as linhas 'planilha' e 'espacos' na primeira tabela).\n")
    (out / "t5_notacao.md").write_text("\n".join(md), encoding="utf-8")
    return md, resumo


def teste6(tr, res, resp, ids, suspeitos, out):
    mapa, conf = mapa_idc(tr, ids)
    md = ["# Teste 6: o gabarito da planilha contra a IDS pública (CJKVI)\n",
          f"Tradução IDC → operador SWPC, aprendida nos caracteres de treino: {json.dumps(mapa, ensure_ascii=False)}\n"]
    rp = resp[resp.split == "reservado"].set_index("char")
    linhas = []
    for r in res.itertuples():
        gop, gk = filhos_ouro(r.gold)
        variantes = ids.get(r.char, [])
        melhor = None
        for v in variantes:
            o, k = ids_topo(v)
            if o is None:
                continue
            cand = {"ids": v, "ids_op": mapa.get(o), "ids_k0": k[0] if k else None, "ids_k1": k[1] if len(k) > 1 else None,
                    "ids_n": len(k)}
            pont = (cand["ids_op"] == (gop or "").rstrip("/‡")) + (cand["ids_k0"] == (gk[0] if gk else None)) + \
                   (cand["ids_k1"] == (gk[1] if len(gk) > 1 else None))
            if melhor is None or pont > melhor[0]:
                melhor = (pont, cand)
        c = melhor[1] if melhor else {"ids": None, "ids_op": None, "ids_k0": None, "ids_k1": None, "ids_n": 0}
        m = rp.loc[r.char] if r.char in rp.index else None
        pr = raiz(m.pred_expr) if m is not None and m.pred_expr else None
        _, pk = filhos_ouro(m.pred_expr) if m is not None and m.pred_expr else (None, [])
        linhas.append({"char": r.char, "gold": r.gold, "resposta": m.pred_expr if m is not None else None, **c,
                       "gold_op": (gop or "").rstrip("/‡"), "gold_k0": gk[0] if gk else None,
                       "gold_k1": gk[1] if len(gk) > 1 else None, "gold_n": len(gk),
                       "pred_op": pr["op"].rstrip("/‡") if pr else None, "pred_k0": pk[0] if pk else None,
                       "pred_k1": pk[1] if len(pk) > 1 else None, "exato": bool(m.exato) if m is not None else None,
                       "suspeito": r.char in suspeitos})
    d = pd.DataFrame(linhas)
    d.to_csv(out / "t6_ids_por_caractere.csv", index=False)
    n = len(d)
    com_ids = d[d.ids.notna()]
    md.append(f"Reservados: {n}; com IDS decomponível: {len(com_ids)}.\n")
    md.append("## Concordância da planilha com a IDS, na raiz\n")
    md.append("| Nível | Planilha = IDS |")
    md.append("|---|---|")
    md.append(f"| Operador (sem o marcador / ‡) | {pct(int((com_ids.ids_op == com_ids.gold_op).sum()), len(com_ids))} |")
    md.append(f"| 1º filho | {pct(int((com_ids.ids_k0 == com_ids.gold_k0).sum()), len(com_ids))} |")
    md.append(f"| 2º filho | {pct(int((com_ids.ids_k1 == com_ids.gold_k1).sum()), len(com_ids))} |")
    tudo = (com_ids.ids_op == com_ids.gold_op) & (com_ids.ids_k0 == com_ids.gold_k0) & (com_ids.ids_k1 == com_ids.gold_k1) & \
           (com_ids.ids_n == com_ids.gold_n)
    md.append(f"| Raiz inteira | {pct(int(tudo.sum()), len(com_ids))} |\n")
    # por que discordam: profundidade (planilha decompõe um filho que a IDS deixa inteiro) ou componente diferente
    dif = com_ids[(com_ids.ids_k1 != com_ids.gold_k1) & com_ids.gold_k1.notna()]
    fundo = dif.gold_k1.str.contains("<", na=False) & ~dif.ids_k1.fillna("").str.contains("[⿰-⿻]")
    md.append(f"Nos {len(dif)} reservados em que o 2º filho difere: em {int(fundo.sum())} a planilha decompõe o filho "
              f"(subexpressão) e a IDS o deixa inteiro; nos outros {len(dif) - int(fundo.sum())} o componente é outro.\n")

    md.append("## Erros do modelo ajustado que batem com a IDS e não com a planilha\n")
    md.append("| Nível | Modelo errado pela planilha | Desses, igual à IDS |")
    md.append("|---|---|---|")
    resumo = {}
    for rot, pc, gc, ic in (("Operador", "pred_op", "gold_op", "ids_op"), ("1º filho", "pred_k0", "gold_k0", "ids_k0"),
                            ("2º filho", "pred_k1", "gold_k1", "ids_k1")):
        x = com_ids[com_ids[pc].notna() & (com_ids[pc] != com_ids[gc])]
        k = int((x[pc] == x[ic]).sum())
        md.append(f"| {rot} | {len(x)} | {pct(k, len(x))} |")
        resumo[rot] = [k, len(x)]
    alt = com_ids[(com_ids.exato == False) & (com_ids.pred_op == com_ids.ids_op) & (com_ids.pred_k0 == com_ids.ids_k0)
                  & (com_ids.pred_k1 == com_ids.ids_k1) & com_ids.pred_k1.notna()]
    md.append(f"\nRespostas erradas pela planilha que reproduzem a raiz da IDS inteira: {len(alt)}"
              + (f" ({', '.join(f'{r.char}: {r.resposta} × planilha {r.gold}' for r in alt.head(15).itertuples())})" if len(alt) else "")
              + ". A lista completa está em t6_ids_por_caractere.csv.\n")
    s = d[d.suspeito]
    md.append("## Reservados com marcador suspeito\n")
    md.append(f"Reservados na lista de marcadores suspeitos: {len(s)}; exatos do modelo neles: {pct(int(s.exato.fillna(False).sum()), len(s))}; "
              f"nos demais: {pct(int(d[~d.suspeito].exato.fillna(False).sum()), int((~d.suspeito).sum()))}.\n")
    md.append("## Como ler\n")
    md.append("- A concordância planilha × IDS é um teto prático: um modelo que aprendesse a IDS perfeitamente ainda "
              "erraria a planilha nesses pontos.")
    md.append("- Erros do modelo iguais à IDS não são, necessariamente, erros de estrutura: são candidatos a revisão "
              "manual (gabarito discutível ou análise alternativa).\n")
    (out / "t6_gabarito_ids.md").write_text("\n".join(md), encoding="utf-8")
    return md, resumo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dados", required=True)
    p.add_argument("--respostas", required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--suspeitos", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, res, _ = carregar_dados(a.dados)
    resp = pd.read_parquet(a.respostas)
    resp = resp.astype(object).where(resp.notna(), None)
    tok = tokenizador()
    md5, r5 = teste5(tok, tr, res, resp, out)
    sus = set(pd.read_csv(a.suspeitos).char) if a.suspeitos and Path(a.suspeitos).exists() else set()
    md6, r6 = teste6(tr, res, resp, ler_ids(a.ids), sus, out)
    (out / "t56_resumo.json").write_text(json.dumps({"t5": r5, "t6": r6}, ensure_ascii=False, indent=1, default=float))
    print("\n".join(md5 + [""] + md6))


if __name__ == "__main__":
    main()
