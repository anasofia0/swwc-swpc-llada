"""Expressões SWPC-BNF com códigos de componente (planilha VF011): leitura, forma canônica e as duas notações de treino.

Gramática: expr := OP '<' expr (',' expr)* '>' | CÓDIGO
- OP: 2 a 4 letras maiúsculas com marcador opcional ('/' ou '‡'), p. ex. LR/, TB‡, DL, TMB/.
- CÓDIGO: maiúscula + minúscula, com sufixo opcional: '↑' (forma tradicional, Lg↑ = 車), '↓' (forma de cima, Tp↓ = ⺮)
  ou '_n' (macro, Cc_4 = 叕).

Notações:
- canônica (a da planilha, sem espaços): LR/<If,Aa>
- txt (braço "texto espaçado"): LR/ < If , Aa >      cada código é texto comum, quebrado pelo tokenizador
- tok (braço "tokens novos"):   LR/ < [If] , [Aa] >  cada código é um token novo, [If]
- zh (braço "componentes em chinês"): LR/ < 氵 , 工 >  a mesma árvore com a parte em chinês no lugar do código
"""
import re

OP_RE = re.compile(r"[A-Z]{2,4}[/‡]?")
COD_RE = re.compile(r"[A-Z][a-z](?:↑|↓|_\d+)?|yy")
ZH_RE = re.compile(r"[^<>,\sA-Za-z/‡\[\]]+")  # folha em chinês (uma ou mais letras)


class ErroExpr(ValueError):
    pass


def ler(s):
    """Texto -> árvore: ('LR/', [filhos]) ou 'Kf'. Aceita as três notações e espaços soltos."""
    s = re.sub(r"\s+", "", str(s)).replace("[", "").replace("]", "")
    pos = 0

    def no():
        nonlocal pos
        m = OP_RE.match(s, pos)
        if m and s[m.end():m.end() + 1] == "<":
            op = m.group(0)
            pos = m.end() + 1
            filhos = [no()]
            while pos < len(s) and s[pos] == ",":
                pos += 1
                filhos.append(no())
            if pos >= len(s) or s[pos] != ">":
                raise ErroExpr(f"falta '>' em {s!r} (posição {pos})")
            pos += 1
            return (op, filhos)
        m = COD_RE.match(s, pos) or ZH_RE.match(s, pos)
        if not m:
            raise ErroExpr(f"código inválido em {s!r} (posição {pos})")
        pos = m.end()
        return m.group(0)

    arv = no()
    if pos != len(s):
        raise ErroExpr(f"sobra texto em {s!r}: {s[pos:]!r}")
    return arv


def folhas(a):
    return [a] if isinstance(a, str) else [f for x in a[1] for f in folhas(x)]


def canon(a):
    return a if isinstance(a, str) else f"{a[0]}<{','.join(canon(x) for x in a[1])}>"


def txt(a):
    return a if isinstance(a, str) else f"{a[0]} < {' , '.join(txt(x) for x in a[1])} >"


def tok(a):
    return f"[{a}]" if isinstance(a, str) else f"{a[0]} < {' , '.join(tok(x) for x in a[1])} >"


def notacao(a, braco):
    return {"txt": txt, "tok": tok, "zh": txt}[braco](a)


def trocar(a, nomes):
    """Mesma árvore com as folhas trocadas, na ordem, por nomes (as partes em chinês)."""
    it = iter(nomes)

    def t(x):
        return next(it) if isinstance(x, str) else (x[0], [t(y) for y in x[1]])
    out = t(a)
    assert next(it, None) is None, "sobram nomes"
    return out


def codigo(c, braco):
    """Um código sozinho na notação do braço (respostas do dicionário e da sequência de códigos)."""
    return f"[{c}]" if braco == "tok" else c


def raiz(a):
    """(op, c0, c1) da raiz em forma canônica; primitivo: (código, None, None)."""
    if isinstance(a, str):
        return a, None, None
    f = [canon(x) for x in a[1]]
    return a[0], f[0], f[1] if len(f) > 1 else None
