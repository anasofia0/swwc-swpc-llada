"""Expressões SWPC-BNF e SWWC-BNF: normalização (seção 4 do protocolo XS-BNF v0.1), leitura, forma canônica e extração
das respostas.

Gramática aceita (F = a resposta é legível por ela):
    expr := 'LEX' '[' expr ']' | 'LEX' | OP SEP? '<' expr (',' expr)* '>' | LEAF
    OP   := letras maiúsculas e dígitos, com partes ligadas por '-'  (LR, TMB, CO-SYN, RED2, MH-LOC...)
    SEP  := '/' | '‡'      (sem separador também é legível, mas a forma canônica guarda a ausência: DT<..> != DT/<..>)
    LEAF := qualquer sequência sem '<', '>', ',', '[', ']'  (componente, morfema, código SWPC, '?')
"""
import re
import unicodedata

# ------------------------------------------------------------------ normalização

_FULL = {c: c - 0xFEE0 for c in range(0xFF01, 0xFF5F)}  # ASCII de largura total -> meia largura
_BRACKETS = str.maketrans({"(": "<", ")": ">", "〈": "<", "〉": ">", "《": "<", "》": ">", "【": "[", "】": "]",
                           "、": ","})


def normalize_expr(s):
    """NFC; largura total -> meia largura; sem espaços; ( ) -> < >."""
    s = unicodedata.normalize("NFC", str(s)).translate(_FULL)
    s = re.sub(r"\s+", "", s.replace("　", " "))
    return s.translate(_BRACKETS)


def normalize_name(s):
    """Nome de caractere ou palavra: NFC, sem espaços, aspas, colchetes de citação nem marcação."""
    s = unicodedata.normalize("NFC", str(s)).translate(_FULL)
    s = re.sub(r"[\s\"'`*「」『』“”‘’《》<>]+", "", s)
    return "?" if s in ("?", "？") else s


# ------------------------------------------------------------------ leitura

class ParseError(Exception):
    pass


_OP = re.compile(r"[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*")


def parse(s):
    """Lê uma expressão já normalizada. Nó: ('op', nome, sep, [filhos]) | ('lex', filho|None) | ('leaf', texto)."""
    node, i = _parse(s, 0)
    if i != len(s):
        raise ParseError(f"sobra depois da expressão: {s[i:]!r}")
    return node


def _parse(s, i):
    if s.startswith("LEX[", i):
        child, j = _parse(s, i + 4)
        if j >= len(s) or s[j] != "]":
            raise ParseError("falta ']' em LEX[...]")
        return ("lex", child), j + 1
    m = _OP.match(s, i)
    if m:
        j = m.end()
        sep = ""
        if j < len(s) and s[j] in "/‡":
            sep, j = s[j], j + 1
        if j < len(s) and s[j] == "<":
            children, j = [], j + 1
            while True:
                child, j = _parse(s, j)
                children.append(child)
                if j >= len(s):
                    raise ParseError("falta '>'")
                if s[j] == ",":
                    j += 1
                    continue
                if s[j] == ">":
                    return ("op", m.group(0), sep, children), j + 1
                raise ParseError(f"caractere inesperado {s[j]!r}")
        if m.group(0) == "LEX" and not sep:
            return ("lex", None), m.end()
        if sep:
            raise ParseError(f"operador sem argumentos: {s[i:j]}")
    j = i
    while j < len(s) and s[j] not in "<>,[]":
        j += 1
    if j == i:
        raise ParseError(f"folha vazia na posição {i}")
    return ("leaf", s[i:j]), j


def canon(node, leaf_map=None, expand=None, depth=0):
    """Forma canônica em texto. leaf_map: código SWPC -> componente (tabela oficial de códigos);
    expand: folha -> expressão (equivalences.yaml), aplicada até o fim."""
    kind = node[0]
    if kind == "leaf":
        leaf = node[1]
        if leaf_map:
            leaf = leaf_map.get(leaf, leaf)
        if expand and leaf in expand and depth < 20:
            return canon(expand[leaf], leaf_map, expand, depth + 1)
        return leaf
    if kind == "lex":
        return "LEX" if node[1] is None else f"LEX[{canon(node[1], leaf_map, expand, depth)}]"
    _, op, sep, children = node
    return f"{op}{sep}<" + ",".join(canon(c, leaf_map, expand, depth) for c in children) + ">"


def leaves(node):
    if node[0] == "leaf":
        return [node[1]]
    if node[0] == "lex":
        return [] if node[1] is None else leaves(node[1])
    return [x for c in node[3] for x in leaves(c)]


def shape(node):
    """A árvore sem as folhas (para a verificação de famílias)."""
    if node[0] == "leaf":
        return "X"
    if node[0] == "lex":
        return "LEX" if node[1] is None else f"LEX[{shape(node[1])}]"
    _, op, sep, children = node
    return f"{op}{sep}<" + ",".join(shape(c) for c in children) + ">"


def canon_str(text, leaf_map=None, expand=None):
    """Texto -> forma canônica, ou None se não for legível."""
    try:
        return canon(parse(normalize_expr(text)), leaf_map, expand)
    except ParseError:
        return None


# ------------------------------------------------------------------ extração das respostas

def after_think(text):
    """Só o texto depois de </think> (seção 3 do protocolo)."""
    text = str(text or "")
    return text.rsplit("</think>", 1)[1] if "</think>" in text else text


def _clean_line(line):
    line = line.strip()
    line = re.sub(r"^[-*>#\s]+", "", line)          # marcadores de lista ou de título
    line = line.replace("**", "").replace("`", "")
    return line.strip().rstrip("。．.;；")


def segments(text):
    """Linhas da resposta, divididas também em ';' (respostas com dois campos na mesma linha)."""
    out = []
    for line in after_think(text).splitlines():
        for part in re.split(r"[;；]", line):
            part = _clean_line(part)
            if part:
                out.append(part)
    return out


_EQ = re.compile(r"^(?P<name>[^=＝]{1,20}?)\s*[=＝]\s*(?P<expr>.+)$")


def find_named_expressions(text):
    """Todos os segmentos 'X = expressão', na ordem: [(nome, expressão)]."""
    out = []
    for seg in segments(text):
        m = _EQ.match(seg)
        if m and m.group("expr").strip():
            out.append((normalize_name(re.sub(r"^.*[:：]", "", m.group("name"))), m.group("expr").strip()))
    return out


def find_label(text, key, values):
    """'判断: VALID' -> 'VALID' (primeiro que aparecer)."""
    m = re.search(rf"{key}\s*[:：]\s*({'|'.join(values)})\b", after_think(text), flags=re.I)
    return m.group(1).upper() if m else None


def find_field(text, key):
    """'修正: TB/<木,日>' -> 'TB/<木,日>'."""
    m = re.search(rf"{key}\s*[:：]\s*([^\n;；]+)", after_think(text))
    return _clean_line(m.group(1)) if m else None
