"""Baixa do Hugging Face só o tokenizador e a matriz de embedding de entrada de um modelo e grava uma pasta que as sondas
leem: tokenizer.json + model.safetensors com um único tensor, chamado embed_tokens.weight.

O embedding vem por requisições HTTP Range direto do arquivo safetensors (sem baixar o shard inteiro). Repositórios
só com pytorch_model.bin baixam o .bin inteiro (são modelos pequenos) e extraem o tensor com torch.
Tokenizador: tokenizer.json (ou o caminho indicado); senão vocab.json (BPE), vocab.txt (WordPiece) ou a conversão do
AutoTokenizer do transformers (SentencePiece).

Uso: python baixar.py REPO PASTA [--tok caminho/tokenizer.json] [--token HF_TOKEN]
"""
import argparse
import json
import os
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path

SUFIXOS = ("embed_tokens.weight", "word_embeddings.weight", "wte.weight", "tok_embeddings.weight", "shared.weight",
           "token_embd.weight")
EVITAR = ("vision", "audio", "per_layer", "mtp", "position", "token_type", "encoder.embed_tokens", "decoder.embed_tokens")
CHAVE_SAIDA = "embed_tokens.weight"


def _get(url, rng=None, token=None, tentativas=4):
    h = {"User-Agent": "sonda-swpc"}
    if rng:
        h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    if token:
        h["Authorization"] = f"Bearer {token}"
    for i in range(tentativas):  # conexões que caem no meio (IncompleteRead) são repetidas
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=180) as r:
                return r.read()
        except urllib.error.HTTPError:
            raise
        except Exception:
            if i == tentativas - 1:
                raise
            time.sleep(5 * (i + 1))


def escolher_chave(nomes):
    cands = [k for k in nomes if k.endswith(SUFIXOS) and not any(e in k for e in EVITAR)]
    if not cands:
        cands = [k for k in nomes if k.endswith(SUFIXOS)]
    if not cands:
        raise KeyError("embedding não encontrado entre: " + ", ".join(list(nomes)[:20]))
    return min(cands, key=lambda k: (SUFIXOS.index(next(s for s in SUFIXOS if k.endswith(s))), len(k)))


def _barrado(ex):
    return isinstance(ex, urllib.error.HTTPError) and ex.code in (401, 403)


def tokenizador(repo, pasta, tok, token):
    u = lambda f: f"https://huggingface.co/{repo}/resolve/main/{f}"
    dst = pasta / "tokenizer.json"
    try:
        dst.write_bytes(_get(u(tok or "tokenizer.json"), token=token))
        return tok or "tokenizer.json"
    except urllib.error.HTTPError as ex:
        if _barrado(ex):  # repositório com licença: quem chama tenta a cópia aberta
            raise
    try:
        vocab = json.loads(_get(u("vocab.json"), token=token))
        dst.write_text(json.dumps({"model": {"type": "BPE", "vocab": vocab}}, ensure_ascii=False))
        return "vocab.json"
    except urllib.error.HTTPError:
        pass
    try:
        linhas = _get(u("vocab.txt"), token=token).decode("utf-8").split("\n")
        vocab = {w: i for i, w in enumerate(linhas) if w}
        dst.write_text(json.dumps({"model": {"type": "WordPiece", "vocab": vocab}}, ensure_ascii=False))
        return "vocab.txt"
    except urllib.error.HTTPError:
        pass
    import sentencepiece as spm  # SentencePiece sem tokenizer.json (ex.: DeBERTa-v3): ids do próprio modelo spm
    for f in ("spm.model", "tokenizer.model", "sentencepiece.bpe.model"):
        try:
            sp = spm.SentencePieceProcessor(model_proto=_get(u(f), token=token))
        except urllib.error.HTTPError:
            continue
        vocab = [[sp.id_to_piece(i), sp.get_score(i)] for i in range(sp.get_piece_size())]
        dst.write_text(json.dumps({"model": {"type": "Unigram", "vocab": vocab}}, ensure_ascii=False))
        return f
    raise FileNotFoundError(f"nenhum tokenizador reconhecido em {repo}")


def _escrever(alvo, dtype, shape, partes):
    hdr = json.dumps({CHAVE_SAIDA: {"dtype": dtype, "shape": shape,
                                    "data_offsets": [0, int(shape[0]) * int(shape[1]) * {"BF16": 2, "F16": 2, "F32": 4}[dtype]]}}).encode()
    hdr += b" " * (-len(hdr) % 8)
    tmp = alvo.with_suffix(".part")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hdr)) + hdr)
        for p in partes:
            f.write(p)
    tmp.rename(alvo)


def embedding(repo, pasta, token, chave_fixa=None):
    u = lambda f: f"https://huggingface.co/{repo}/resolve/main/{f}"
    alvo = pasta / "model.safetensors"
    shard = None
    try:
        wm = json.loads(_get(u("model.safetensors.index.json"), token=token))["weight_map"]
        chave = chave_fixa or escolher_chave(wm)
        shard = u(wm[chave])
    except urllib.error.HTTPError as ex:
        if _barrado(ex):
            raise
        try:
            _get(u("model.safetensors"), (0, 7), token)
            shard, chave = u("model.safetensors"), chave_fixa
        except urllib.error.HTTPError:
            pass
    if shard is None:  # só pytorch_model.bin
        import torch
        bin_ = pasta / "pytorch_model.bin"
        bin_.write_bytes(_get(u("pytorch_model.bin"), token=token))
        sd = torch.load(bin_, map_location="cpu", weights_only=True)
        chave = escolher_chave(sd)
        t = sd[chave].to(torch.float32).contiguous()
        _escrever(alvo, "F32", list(t.shape), [t.numpy().tobytes()])
        bin_.unlink()
        return chave, "F32", list(t.shape), "pytorch_model.bin"
    hlen = struct.unpack("<Q", _get(shard, (0, 7), token))[0]
    hdr = json.loads(_get(shard, (8, 8 + hlen - 1), token))
    chave = chave or escolher_chave([k for k in hdr if k != "__metadata__"])
    meta = hdr[chave]
    a, b = meta["data_offsets"]
    if meta["dtype"] not in ("BF16", "F16", "F32"):
        raise ValueError(f"dtype {meta['dtype']} não suportado")
    inicio, passo = 8 + hlen, 256 * 2**20
    partes = (_get(shard, (s, min(s + passo, inicio + b) - 1), token) for s in range(inicio + a, inicio + b, passo))
    _escrever(alvo, meta["dtype"], meta["shape"], partes)
    esperado = (b - a)
    assert alvo.stat().st_size - 8 - struct.unpack("<Q", open(alvo, "rb").read(8))[0] == esperado, "download incompleto"
    return chave, meta["dtype"], meta["shape"], shard.rsplit("/", 1)[-1]


def baixar(repo, pasta, tok=None, token=None, chave=None):
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    info = pasta / "origem.json"
    if info.exists() and (pasta / "model.safetensors").exists():
        return json.loads(info.read_text())
    fonte_tok = tokenizador(repo, pasta, tok, token)
    chave, dtype, shape, arquivo = embedding(repo, pasta, token, chave)
    d = {"repo": repo, "tokenizador": fonte_tok, "chave": chave, "dtype": dtype, "shape": shape, "arquivo": arquivo}
    info.write_text(json.dumps(d))
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("repo")
    p.add_argument("pasta")
    p.add_argument("--tok")
    p.add_argument("--chave")
    p.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    a = p.parse_args()
    print(baixar(a.repo, a.pasta, a.tok, a.token, a.chave))
