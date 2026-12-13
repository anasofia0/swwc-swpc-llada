"""Teste 1: a forma está no glifo e se perde no token?

A mesma sonda linear da embedding (classificador ridge com regularização escolhida por validação cruzada só no treino,
mais kNN com k = 10), agora sobre a IMAGEM do caractere desenhado com uma fonte:
  - pixels: o glifo em 32×32 tons de cinza;
  - resnet18: as 512 características de uma rede de visão pré-treinada no ImageNet (sem nada de chinês no treino dela).
Treino: caracteres compostos do treino que são uma única ficha no LLaDA (os mesmos da sonda na embedding).
Teste: os reservados que são uma única ficha (298), e também os 312.
Alvos: operador do topo, 1º e 2º componente da raiz (quando são folhas), como na sonda.
Os valores da sonda na embedding do LLaDA vêm de --referencia (sonda_papeis.json da rodada da sonda), para comparar lado a lado.
Só CPU (a resnet18 roda em CPU em poucos minutos; usa GPU se houver).

Uso: python t1_glifo.py --dados dados/ --fonte NotoSansSC-Regular.otf --referencia sonda_papeis.json --out resultados/t1
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from comum import carregar_dados, pct, tokenizador, um_token, vazio

ALVOS = ("op", "c0", "c1")


def desenhar(chars, fonte, lado, tam):
    from PIL import Image, ImageDraw, ImageFont
    f = ImageFont.truetype(str(fonte), tam)
    out = np.zeros((len(chars), lado, lado), dtype=np.float32)
    for i, c in enumerate(chars):
        im = Image.new("L", (lado, lado), 0)
        ImageDraw.Draw(im).text((lado / 2, lado / 2), c, fill=255, font=f, anchor="mm")
        out[i] = np.asarray(im, dtype=np.float32) / 255.0
    return out


def feat_pixels(chars, fonte):
    from PIL import Image
    g = desenhar(chars, fonte, 64, 56)
    peq = np.stack([np.asarray(Image.fromarray((x * 255).astype(np.uint8)).resize((32, 32), Image.LANCZOS),
                               dtype=np.float32) / 255.0 for x in g])
    return peq.reshape(len(chars), -1)


def feat_resnet(chars, fonte):
    import torch
    import torchvision
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    m = torchvision.models.resnet18(weights=w)
    m.fc = torch.nn.Identity()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = m.eval().to(dev)
    g = desenhar(chars, fonte, 224, 200)
    x = torch.tensor(1.0 - g)[:, None].repeat(1, 3, 1, 1)  # tinta preta em fundo branco, como uma foto de texto
    mean = torch.tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[None, :, None, None]
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 128):
            out.append(m(((x[i:i + 128] - mean) / std).to(dev)).cpu().numpy())
    return np.concatenate(out)


def sondar(Xtr, ytr, Xte, yte):
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.preprocessing import StandardScaler
    ok_tr = np.array([not vazio(v) for v in ytr])
    ok_te = np.array([not vazio(v) for v in yte])
    Xtr, ytr, Xte, yte = Xtr[ok_tr], np.array(ytr, dtype=object)[ok_tr], Xte[ok_te], np.array(yte, dtype=object)[ok_te]
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    clf = RidgeClassifierCV(alphas=np.logspace(-1, 5, 7)).fit(A, ytr)
    pred = clf.predict(B)
    # kNN (cosseno), k = 10, voto da maioria
    An = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
    Bn = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)
    viz = np.argsort(-(Bn @ An.T), axis=1)[:, :10]
    knn = np.array([Counter(ytr[v]).most_common(1)[0][0] for v in viz], dtype=object)
    maj = Counter(ytr).most_common(1)[0][0]
    vistos = set(ytr)
    return {"n": int(len(yte)), "sonda": int((pred == yte).sum()), "knn10": int((knn == yte).sum()),
            "majoritaria": int((yte == maj).sum()), "classe_vista": int(sum(y in vistos for y in yte)),
            "alpha": float(clf.alpha_), "pred": pred.tolist(), "chars_ok": ok_te}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dados", required=True)
    p.add_argument("--fonte", required=True)
    p.add_argument("--referencia", default=None, help="sonda_papeis.json do LLaDA (sonda na embedding)")
    p.add_argument("--sem-resnet", action="store_true")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr, res, _ = carregar_dados(a.dados)
    tok = tokenizador()
    tr = tr[[um_token(tok, c) for c in tr.char]].reset_index(drop=True)
    res["um_token"] = [um_token(tok, c) for c in res.char]
    print(f"treino (compostos de uma ficha): {len(tr)}; reservados: {len(res)}, de uma ficha: {int(res.um_token.sum())}", flush=True)
    todos = list(tr.char) + list(res.char)
    feats = {"pixels": feat_pixels(todos, a.fonte)}
    if not a.sem_resnet:
        try:
            feats["resnet18"] = feat_resnet(todos, a.fonte)
        except Exception as ex:
            print("resnet18 indisponível:", ex)
    nt = len(tr)
    resultados, preds = {}, []
    for nome, X in feats.items():
        for sub, m in (("1ficha", res.um_token.values), ("todos", np.ones(len(res), bool))):
            Xte = X[nt:][m]
            for alvo in ALVOS:
                r = sondar(X[:nt], list(tr[f"gold_{alvo}"]), Xte, list(res[m][f"gold_{alvo}"]))
                if sub == "1ficha":
                    ch = res[m].char.values[r["chars_ok"]]
                    preds += [{"feature": nome, "alvo": alvo, "char": c, "previsto": pv, "ouro": g}
                              for c, pv, g in zip(ch, r["pred"], res[m][f"gold_{alvo}"].values[r["chars_ok"]])]
                resultados[f"{nome}|{sub}|{alvo}"] = {k: v for k, v in r.items() if k not in ("pred", "chars_ok")}
                print(nome, sub, alvo, resultados[f"{nome}|{sub}|{alvo}"], flush=True)
    pd.DataFrame(preds).to_csv(out / "t1_previsoes.csv", index=False)
    (out / "t1_resumo.json").write_text(json.dumps(resultados, indent=1))

    ref = {}
    if a.referencia and Path(a.referencia).exists():
        e = json.loads(Path(a.referencia).read_text()).get("embedding", {})
        ref = {k: e[k] for k in ALVOS if k in e}
    md = ["# Teste 1: a forma está no glifo e se perde no token?\n",
          f"Sonda linear treinada em {nt} caracteres compostos do treino (uma ficha no LLaDA) e avaliada nos reservados de "
          "uma ficha. Células: acertos/itens (% [IC Wilson 95%]).\n",
          "| Representação | Operador do topo | 1º componente | 2º componente |", "|---|---|---|---|"]
    if ref:
        md.append("| Embedding do LLaDA (sonda, rodada de 10/12) | " + " | ".join(
            f"{100 * ref[t]['probe']:.1f}% (n={ref[t]['n_test']})" for t in ALVOS) + " |")
    for nome in feats:
        md.append(f"| Glifo: {nome} (sonda) | " + " | ".join(
            pct(resultados[f'{nome}|1ficha|{t}']['sonda'], resultados[f'{nome}|1ficha|{t}']['n']) for t in ALVOS) + " |")
        md.append(f"| Glifo: {nome} (kNN 10) | " + " | ".join(
            pct(resultados[f'{nome}|1ficha|{t}']['knn10'], resultados[f'{nome}|1ficha|{t}']['n']) for t in ALVOS) + " |")
    k0 = next(iter(feats))
    md.append("| Classe majoritária | " + " | ".join(
        pct(resultados[f'{k0}|1ficha|{t}']['majoritaria'], resultados[f'{k0}|1ficha|{t}']['n']) for t in ALVOS) + " |")
    md.append("| Teto (classe aparece no treino) | " + " | ".join(
        pct(resultados[f'{k0}|1ficha|{t}']['classe_vista'], resultados[f'{k0}|1ficha|{t}']['n']) for t in ALVOS) + " |")
    md.append("\nNos 312 reservados (inclui os que o LLaDA quebra em várias fichas):\n")
    md.append("| Representação | Operador do topo | 1º componente | 2º componente |")
    md.append("|---|---|---|---|")
    for nome in feats:
        md.append(f"| Glifo: {nome} (sonda) | " + " | ".join(
            pct(resultados[f'{nome}|todos|{t}']['sonda'], resultados[f'{nome}|todos|{t}']['n']) for t in ALVOS) + " |")
    md.append("\n## Como ler\n")
    md.append("- Se a sonda no glifo lê os componentes muito acima da sonda na embedding, a informação de forma existe na "
              "imagem e não chega ao modelo: o gargalo é a entrada (um caractere = um identificador opaco).")
    md.append("- A sonda é linear e só prevê componentes vistos no treino (linha 'Teto'); valores baixos no glifo também "
              "dizem que a tarefa é difícil mesmo vendo a forma.")
    md.append("- A resnet18 nunca viu chinês; se ela já supera a embedding do LLaDA, a comparação é ainda mais forte.\n")
    (out / "t1_glifo.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
