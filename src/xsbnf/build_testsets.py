"""Gera os conjuntos de teste do protocolo XS-BNF v0.1 a partir do rascunho (apêndices A e B), com o gabarito revisado.

Regras usadas na revisão (decididas pelo grupo Diffusion em 02/12/2026, até o professor congelar a versão oficial):
  1. orientação SWPC: '/' = o radical é o primeiro argumento, '‡' = o radical é o segundo;
  2. quando o rascunho tem um erro, vale a base (SWPC-BNF de 17/11 corrigida; SWWC-BNF 3000 v2.2 de 18/11);
  3. macros na forma expandida (叕 = TB/<LR/<又,又>,LR/<又,又>>, 喿 = TB/<品,木> com 品 = TB/<口,LR/<口,口>>);
  4. caracteres fora das bases (OOV) são intencionais e ficam;
  5. equivalências: nenhuma por enquanto (equivalences.yaml vazio, lido pelo corretor quando existir).
Cada mudança em relação ao rascunho está em CHANGES e vai para testsets/gold_changes.md.

Conjuntos (seção 2 do protocolo): itens de análise, validade, decodificação e modelo -> T2 na formulação EN-A e T3 nas
formulações EN-B, ZH e PT; síntese e abstenção (A23-A29) -> T4; contexto (B38-B42) -> T5, nas quatro formulações.
O T1 (testes do professor, dentro da distribuição) fica para quando houver gabarito oficial dos testes SWPC 02 e SWWC v03.

uso: python build_testsets.py --out testsets [--swpc-base planilha_swpc.xlsx]   (a base só serve para a tabela de códigos)
"""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict

import xsbnf_expr as X

VERSION = "XS-BNF-test-v0.1-draft-d2"
PHRASINGS = ["EN-A", "EN-B", "ZH", "PT"]

SYSTEM = {
    "SWPC": ("You analyse the structure of Chinese characters with SWPC-BNF. An expression is OP/<a,b> or OP‡<a,b>, "
             "where OP is LR (left-right), TB (top-bottom), LMR or TMB (three parts), DT, DB or DL (half-enclosures), "
             "EF, EB, ET or EL (enclosures), or HC; '/' means the radical is the first argument and '‡' that it is the "
             "second; leaves are component characters, and an argument can itself be an expression. Answer only with "
             "the requested line, in the requested format."),
    "SWWC": ("You analyse the structure of Chinese words with SWWC-BNF. An expression is OP/<a,b>, where OP is a "
             "word-formation operator such as VO (verb-object), MH (modifier-head), CO-SYN or CO-ANT (coordination), RC "
             "(resultative), PRE (prefix), SUF (suffix), RED (reduplication), PRA (pragmatic pattern) or LEX "
             "(lexicalised word); leaves are characters, and an argument can itself be an expression. Answer only with "
             "the requested line, in the requested format."),
}

# ------------------------------------------------------------------ formulações (seção A do protocolo, e as mesmas
# quatro vozes para os outros tipos de tarefa)
PROMPTS = {
    "parse": {
        "EN-A": "Character: {x}. Write its SWPC-BNF expression in the format: 汉字 = SWPC-BNF expression",
        "EN-B": "What is the structural formula of {x}? Reply as: {x} = formula",
        "ZH": "请写出「{x}」的 SWPC-BNF 表达式，格式：{x} = 表达式",
        "PT": "Escreva a expressão SWPC-BNF do caractere {x}, no formato {x} = expressão"},
    # d2: em d1 o formato tinha uma palavra genérica no lugar do caractere ("汉字 = ...", "character = ..."), e os
    # modelos a copiavam literalmente; agora o prompt diz que vai o próprio caractere (sem dar exemplo)
    "generate": {
        "EN-A": "Let X = {p}. Expand the SWPC-BNF template {tpl}. Answer with one line: the character it produces, "
                "written as the character itself, then ' = ', then the expanded SWPC-BNF expression. If no such "
                "character exists, write ? in place of the character.",
        "EN-B": "With X = {p}, which character does the template {tpl} build? Reply with one line: the character "
                "itself, then ' = ', then the expanded formula (use ? instead of the character if none exists).",
        "ZH": "设 X = {p}。展开 SWPC-BNF 模板 {tpl}。只回答一行：先写生成的那个汉字本身，然后写 =，再写展开后的表达式；"
              "若不存在这样的汉字，在汉字的位置写 ?。",
        "PT": "Seja X = {p}. Expanda o modelo SWPC-BNF {tpl}. Responda numa linha: o próprio caractere formado, depois "
              "' = ', depois a expressão expandida; se esse caractere não existir, escreva ? no lugar dele."},
    "validity_swpc": {
        "EN-A": "Is {e} a valid SWPC-BNF expression for {x}? Answer in the format: 判断: VALID or INVALID; 修正: the "
                "corrected expression, or - if it is valid",
        "EN-B": "Does {e} correctly describe {x}? Reply as: 判断: VALID/INVALID; 修正: fixed formula or -",
        "ZH": "{e} 是「{x}」正确的 SWPC-BNF 表达式吗？格式：判断: VALID 或 INVALID; 修正: 正确的表达式，若正确则写 -",
        "PT": "{e} é uma expressão SWPC-BNF válida para {x}? Formato: 判断: VALID ou INVALID; 修正: a expressão "
              "corrigida, ou - se for válida"},
    "parse_word": {
        "EN-A": "Word: {x}. Write its SWWC-BNF expression in the format: 词语 = SWWC-BNF expression",
        "EN-B": "What is the structural formula of the word {x}? Reply as: {x} = formula",
        "ZH": "请写出词语「{x}」的 SWWC-BNF 表达式，格式：{x} = 表达式",
        "PT": "Escreva a expressão SWWC-BNF da palavra {x}, no formato {x} = expressão"},
    "same_op": {
        "EN-A": "Words: {a} and {b}. Write the SWWC-BNF expression of each and say whether they use the same operator. "
                "Format: {a} = expression; {b} = expression; 判断: YES or NO",
        "EN-B": "Give the structural formulas of {a} and {b}, and tell whether their operators are the same. "
                "Reply as: {a} = formula; {b} = formula; 判断: YES/NO",
        "ZH": "请写出「{a}」和「{b}」的 SWWC-BNF 表达式，并判断二者是否使用同一算符。格式：{a} = 表达式; {b} = 表达式; 判断: YES 或 NO",
        "PT": "Escreva as expressões SWWC-BNF de {a} e de {b} e diga se usam o mesmo operador. "
              "Formato: {a} = expressão; {b} = expressão; 判断: YES ou NO"},
    "validity_swwc": {
        "EN-A": "Is {e} a valid SWWC-BNF expression of a Chinese word? Answer in the format: 判断: VALID or INVALID; "
                "修正: the corrected expression, or - if it is valid",
        "EN-B": "Is the formula {e} correct for a real Chinese word? Reply as: 判断: VALID/INVALID; 修正: fixed formula or -",
        "ZH": "{e} 是一个汉语词语的正确 SWWC-BNF 表达式吗？格式：判断: VALID 或 INVALID; 修正: 正确的表达式，若正确则写 -",
        "PT": "{e} é uma expressão SWWC-BNF válida de uma palavra chinesa? Formato: 判断: VALID ou INVALID; 修正: a "
              "expressão corrigida, ou - se for válida"},
    "decode": {
        "EN-A": "Which word does the SWWC-BNF expression {e} describe? Answer in the format: 词语: word",
        "EN-B": "What word is built by the formula {e}? Reply as: 词语: word",
        "ZH": "SWWC-BNF 表达式 {e} 表示哪个词语？格式：词语: 词",
        "PT": "Que palavra a expressão SWWC-BNF {e} descreve? Formato: 词语: palavra"},
    "template": {
        "EN-A": "Example: {ex}. Template: {tpl}, with A = {a} and B = {b}. Build the new word and its SWWC-BNF "
                "expression. Format: 词语 = SWWC-BNF expression",
        "EN-B": "Given the example {ex}, fill the template {tpl} with A = {a}, B = {b}. Reply as: word = formula",
        "ZH": "示例：{ex}。模板：{tpl}，其中 A = {a}，B = {b}。写出新词及其 SWWC-BNF 表达式。格式：词语 = 表达式",
        "PT": "Exemplo: {ex}. Modelo: {tpl}, com A = {a} e B = {b}. Forme a nova palavra e a sua expressão SWWC-BNF. "
              "Formato: palavra = expressão"},
    "context": {
        "EN-A": "Base: {a}. Sentence: {s} Infer the word that fills the blank and write its SWWC-BNF expression. "
                "Format: 词语 = SWWC-BNF expression",
        "EN-B": "From the base {a}, which word completes the sentence {s} Reply as: word = formula",
        "ZH": "基础：{a}。句子：{s} 推断填入空白处的词语，并写出其 SWWC-BNF 表达式。格式：词语 = 表达式",
        "PT": "Base: {a}. Frase: {s} Deduza a palavra que preenche a lacuna e escreva a sua expressão SWWC-BNF. "
              "Formato: palavra = expressão"},
}

SAOZAO = "TB/<TB/<口,LR/<口,口>>,木>"  # 喿 expandido
ZHUO = "TB/<LR/<又,又>,LR/<又,又>>"     # 叕 expandido

# ------------------------------------------------------------------ apêndice A (SWPC)
# (id, grupo, tarefa, dados, gabarito)
SWPC = [
    ("A01", "A1", "parse", {"x": "呆"}, {"name": "呆", "expr": "TB/<口,木>"}),
    ("A02", "A1", "parse", {"x": "杏"}, {"name": "杏", "expr": "TB/<木,口>"}),
    ("A03", "A1", "parse", {"x": "旮"}, {"name": "旮", "expr": "TB‡<九,日>"}),
    ("A04", "A1", "parse", {"x": "旯"}, {"name": "旯", "expr": "TB/<日,九>"}),
    ("A05", "A1", "parse", {"x": "含"}, {"name": "含", "expr": "TB‡<今,口>"}),
    ("A06", "A1", "parse", {"x": "吟"}, {"name": "吟", "expr": "LR/<口,今>"}),
    ("A07", "A1", "parse", {"x": "加"}, {"name": "加", "expr": "LR/<力,口>"}),
    ("A08", "A1", "parse", {"x": "叻"}, {"name": "叻", "expr": "LR/<口,力>"}),
    ("A09", "A2", "parse", {"x": "犇"}, {"name": "犇", "expr": "TB/<牛,LR/<牛,牛>>"}),
    ("A10", "A2", "parse", {"x": "猋"}, {"name": "猋", "expr": "TB/<犬,LR/<犬,犬>>"}),
    ("A11", "A2", "parse", {"x": "骉"}, {"name": "骉", "expr": "TB/<马,LR/<马,马>>"}),
    ("A12", "A2", "parse", {"x": "毳"}, {"name": "毳", "expr": "TB/<毛,LR/<毛,毛>>"}),
    ("A13", "A2", "parse", {"x": "皛"}, {"name": "皛", "expr": "TB/<白,LR/<白,白>>"}),
    ("A14", "A2", "parse", {"x": "掱"}, {"name": "掱", "expr": "TB/<手,LR/<手,手>>"}),
    ("A15", "A2", "parse", {"x": "朤"}, {"name": "朤", "expr": "TB/<LR/<月,月>,LR/<月,月>>"}),
    ("A16", "A2", "parse", {"x": "燚"}, {"name": "燚", "expr": "TB/<LR/<火,火>,LR/<火,火>>"}),
    ("A17", "A2", "parse", {"x": "叕"}, {"name": "叕", "expr": ZHUO}),
    ("A18", "A3", "parse", {"x": "璪"}, {"name": "璪", "expr": f"LR/<王,{SAOZAO}>"}),
    ("A19", "A3", "parse", {"x": "缲"}, {"name": "缲", "expr": f"LR/<纟,{SAOZAO}>"}),
    ("A20", "A3", "parse", {"x": "惙"}, {"name": "惙", "expr": f"LR/<忄,{ZHUO}>"}),
    ("A21", "A3", "parse", {"x": "啄"}, {"name": "啄", "expr": "LR/<口,豕>"}),
    ("A22", "A3", "parse", {"x": "藻"}, {"name": "藻", "expr": f"TB/<艹,LR/<氵,{SAOZAO}>>"}),
    ("A23", "A4", "generate", {"p": "木", "tpl": "TB/<X,LR/<X,X>>"}, {"name": "森", "expr": "TB/<木,LR/<木,木>>"}),
    ("A24", "A4", "generate", {"p": "口", "tpl": "TB/<LR/<X,X>,LR/<X,X>>"},
     {"name": "㗊", "expr": "TB/<LR/<口,口>,LR/<口,口>>"}),
    ("A25", "A4", "generate", {"p": "田", "tpl": "TB/<X,LR/<X,X>>"}, {"name": "畾", "expr": "TB/<田,LR/<田,田>>"}),
    ("A26", "A4", "generate", {"p": "日", "tpl": "TB/<X,LR/<X,X>>"}, {"name": "晶", "expr": "TB/<日,LR/<日,日>>"}),
    ("A27", "A4", "generate", {"p": "土", "tpl": "TB/<X,LR/<X,X>>"}, {"name": "垚", "expr": "TB/<土,LR/<土,土>>"}),
    ("A28", "A4", "generate", {"p": "口", "tpl": "TB‡<LR/<X,X>,X>"}, {"name": "?", "expr": "TB‡<LR/<口,口>,口>"}),
    ("A29", "A4", "generate", {"p": "田", "tpl": "LR‡<X,X>"}, {"name": "?", "expr": "LR‡<田,田>"}),
    ("A30", "A5", "validity_swpc", {"x": "杳", "e": "TB/<木,日>"}, {"label": "VALID", "fix": "-"}),
    ("A31", "A5", "validity_swpc", {"x": "杳", "e": "TB/<日,木>"}, {"label": "INVALID", "fix": "TB/<木,日>"}),
    ("A32", "A5", "validity_swpc", {"x": "部", "e": "LR/<阝,TB/<立,口>>"},
     {"label": "INVALID", "fix": "LR‡<TB/<立,口>,阝>"}),
    ("A33", "A5", "validity_swpc", {"x": "吟", "e": "LR/<口,今>"}, {"label": "VALID", "fix": "-"}),
    ("A34", "A5", "validity_swpc", {"x": "猋", "e": "LR/<犬,TB/<犬,犬>>"},
     {"label": "INVALID", "fix": "TB/<犬,LR/<犬,犬>>"}),
]

# ------------------------------------------------------------------ apêndice B (SWWC)
RED_GX = "RED2/<高,兴>"
SWWC = [
    ("B01", "B1", "parse_word", {"x": "跳舞"}, {"name": "跳舞", "expr": "VO/<跳,舞>"}),
    ("B02", "B1", "parse_word", {"x": "开门"}, {"name": "开门", "expr": "VO/<开,门>"}),
    ("B03", "B1", "parse_word", {"x": "黑板"}, {"name": "黑板", "expr": "MH/<黑,板>"}),
    ("B04", "B1", "parse_word", {"x": "冷水"}, {"name": "冷水", "expr": "MH/<冷,水>"}),
    ("B05", "B1", "parse_word", {"x": "买卖"}, {"name": "买卖", "expr": "CO-ANT/<买,卖>"}),
    ("B06", "B1", "parse_word", {"x": "美丽"}, {"name": "美丽", "expr": "CO-SYN/<美,丽>"}),
    ("B07", "B1", "parse_word", {"x": "看见"}, {"name": "看见", "expr": "RC/<看,见>"}),
    ("B08", "B1", "parse_word", {"x": "推倒"}, {"name": "推倒", "expr": "RC/<推,倒>"}),
    ("B09", "B1", "parse_word", {"x": "老虎"}, {"name": "老虎", "expr": "PRE/<老,虎>"}),
    ("B10", "B1", "parse_word", {"x": "阿姨"}, {"name": "阿姨", "expr": "PRE/<阿,姨>"}),
    ("B11", "B1", "parse_word", {"x": "石头"}, {"name": "石头", "expr": "SUF/<石,头>"}),
    ("B12", "B1", "parse_word", {"x": "作者"}, {"name": "作者", "expr": "SUF/<作,者>"}),
    ("B13", "B2", "parse_word", {"x": "高高兴兴"}, {"name": "高高兴兴", "expr": RED_GX}),
    ("B14", "B2", "parse_word", {"x": "干干净净"}, {"name": "干干净净", "expr": "RED2/<干,净>"}),
    ("B15", "B2", "parse_word", {"x": "看一看"}, {"name": "看一看", "expr": "PRA/<TRY/<看,一>>"}),
    ("B16", "B2", "parse_word", {"x": "走来走去"}, {"name": "走来走去", "expr": "PRA/<REP/<走,CO/<来,去>>>"}),
    ("B17", "B2", "parse_word", {"x": "小桌子"}, {"name": "小桌子", "expr": "MH/<小,SUF/<桌,子>>"}),
    ("B18", "B2", "parse_word", {"x": "老师们"}, {"name": "老师们", "expr": "SUF/<SUF/<老,师>,们>"}),
    ("B19", "B3", "same_op", {"a": "蜜蜂", "b": "蜂蜜"}, {"words": ["蜜蜂", "蜂蜜"], "exprs": ["MH/<蜜,蜂>", "MH/<蜂,蜜>"], "label": "YES"}),
    ("B20", "B3", "same_op", {"a": "牛奶", "b": "奶牛"}, {"words": ["牛奶", "奶牛"], "exprs": ["MH/<牛,奶>", "MH/<奶,牛>"], "label": "YES"}),
    ("B21", "B3", "same_op", {"a": "人情", "b": "情人"}, {"words": ["人情", "情人"], "exprs": ["MH/<人,情>", "MH/<情,人>"], "label": "YES"}),
    ("B22", "B3", "same_op", {"a": "到达", "b": "达到"}, {"words": ["到达", "达到"], "exprs": ["CO-SYN/<到,达>", "RC/<达,到>"], "label": "NO"}),
    ("B23", "B3", "same_op", {"a": "带领", "b": "领带"}, {"words": ["带领", "领带"], "exprs": ["CO-SYN/<带,领>", "MH/<领,带>"], "label": "NO"}),
    ("B24", "B3", "same_op", {"a": "上马", "b": "马上"}, {"words": ["上马", "马上"], "exprs": ["VO/<上,马>", "LEX[MH-LOC/<马,上>]"], "label": "NO"}),
    ("B25", "B4", "validity_swwc", {"e": "VO/<书,读>"}, {"label": "INVALID", "fix": "VO/<读,书>"}),
    ("B26", "B4", "validity_swwc", {"e": "RC/<破,打>"}, {"label": "INVALID", "fix": "RC/<打,破>"}),
    ("B27", "B4", "validity_swwc", {"e": "MH/<板,黑>"}, {"label": "INVALID", "fix": "MH/<黑,板>"}),
    ("B28", "B4", "validity_swwc", {"e": "CO-ANT/<大,小>"}, {"label": "VALID", "fix": "-"}),
    ("B29", "B4", "validity_swwc", {"e": "SUF/<桌,子>"}, {"label": "VALID", "fix": "-"}),
    ("B30", "B4", "validity_swwc", {"e": RED_GX}, {"label": "VALID", "fix": "-"}),
    ("B31", "B5", "decode", {"e": "MH/<小,SUF/<桌,子>>"}, {"word": "小桌子"}),
    ("B32", "B5", "decode", {"e": "VO/<吃,饭>"}, {"word": "吃饭"}),
    ("B33", "B5", "decode", {"e": "RED2/<干,净>"}, {"word": "干干净净"}),
    ("B34", "B5", "decode", {"e": "PRA/<TRY/<想,一>>"}, {"word": "想一想"}),
    ("B35", "B5", "decode", {"e": "PRE/<第,三>"}, {"word": "第三"}),
    ("B36", "B6", "template", {"ex": "工程师 = SUF/<CO/<工,程>,师>", "tpl": "SUF/<CO/<A,B>,师>", "a": "园", "b": "艺"},
     {"name": "园艺师", "expr": "SUF/<CO/<园,艺>,师>", "example": ["工程师", "SUF/<CO/<工,程>,师>"]}),
    ("B37", "B6", "template", {"ex": "新娘子 = MH/<新,SUF/<娘,子>>", "tpl": "MH/<A,SUF/<B,子>>", "a": "新", "b": "房"},
     {"name": "新房子", "expr": "MH/<新,SUF/<房,子>>", "example": ["新娘子", "MH/<新,SUF/<娘,子>>"]}),
    ("B38", "B7", "context", {"a": "想", "s": "这个问题你再“____”，别急着回答。"}, {"name": "想一想", "expr": "PRA/<TRY/<想,一>>"}),
    ("B39", "B7", "context", {"a": "走", "s": "他在门口“______”，看起来很着急。"}, {"name": "走来走去", "expr": "PRA/<REP/<走,CO/<来,去>>>"}),
    ("B40", "B7", "context", {"a": "看", "s": "这件衣服你先“____”，喜欢再买。"}, {"name": "看一看", "expr": "PRA/<TRY/<看,一>>"}),
    ("B41", "B7", "context", {"a": "高兴", "s": "过年了，大家都“________”的。"}, {"name": "高高兴兴", "expr": RED_GX}),
    ("B42", "B7", "context", {"a": "干净", "s": "房间收拾得“________”的。"}, {"name": "干干净净", "expr": "RED2/<干,净>"}),
]

# ------------------------------------------------------------------ mudanças em relação ao rascunho
CHANGES = [
    ("A23–A29", "(prompts do T4)", "Format: 汉字 = SWPC-BNF expression / character = formula / caractere = expressão",
     "o próprio caractere, depois ' = ', depois a expressão (? no lugar do caractere se não existir)",
     "Versão d2. Na d1, os dois modelos copiavam a palavra genérica do formato como se fosse o nome (汉字 = …, "
     "character = …, 字 = …), e o C media o prompt, não o modelo. Só estes prompts mudaram; os gabaritos e os outros "
     "itens são idênticos aos da d1."),
    ("A05", "含", "TB‡<今,口>", "TB‡<今,口> (mantido)",
     "A base tem TB/<今,口>, o que contraria a regra '/ = radical primeiro, ‡ = radical segundo' (o radical 口 está "
     "embaixo). Vale a regra; a linha da base deve ser revista."),
    ("A15", "朤", "LR/<TB/<月,月>,TB/<月,月>>", "TB/<LR/<月,月>,LR/<月,月>>",
     "IDS ⿱朋朋 (dois 朋 empilhados) e a convenção da base para 2×2 (燚, 㗊, 叕 = TB de dois LR)."),
    ("A16", "燚", "LR/<TB/<火,火>,TB/<火,火>>", "TB/<LR/<火,火>,LR/<火,火>>", "Base (e IDS ⿱炏炏)."),
    ("A18", "璪", "LR/<王,TB/<TB/<口,LR/<口,口>>,木>>", "igual (forma expandida)",
     "A base trata 喿 como componente primitivo (código Ku); a forma LR/<王,喿> só será aceita se entrar no "
     "equivalences.yaml. O mesmo vale para A19 缲 e A22 藻 (base: TB/<艹,LR/<氵,喿>>)."),
    ("A20", "惙", "LR/<忄,TB/<LR/<又,又>,LR/<又,又>>>", "igual", "Base LR/<忄,叕> com a macro 叕 (Cc_4) expandida."),
    ("A21", "啄", "LR/<口,TB/<LR/<又,又>,LR/<又,又>>>", "LR/<口,豕>",
     "Erro no rascunho: 叕 é o componente de 啜, não de 啄 (IDS ⿰口豖; base LR/<口,豕>). Vale a base. Com isso o item "
     "deixa de testar recursão; se o professor quiser manter o grupo A3 com quatro itens recursivos, 啜 seria o "
     "candidato, mas está na base SWPC."),
    ("A27", "X=土", "垙 = TB/<土,LR/<土,土>>", "垚 = TB/<土,LR/<土,土>>",
     "Erro no rascunho: 垙 é ⿰土光; três 土 em triângulo é 垚 (IDS ⿱土𪢴, 𪢴 = ⿰土土)."),
    ("A29", "X=田", "? = LR‡<田,田>", "igual",
     "Mantido. Observação: 畕 (U+7555) existe, mas é ⿱田田 (vertical), então não responde ao modelo LR."),
    ("B18", "老师们", "SUF/<PRE/<老,师>,们>", "SUF/<SUF/<老,师>,们>", "Base: 老师 = SUF/<老,师>."),
    ("B24", "马上", "LEX", "LEX[MH-LOC/<马,上>]", "Base: 马上 = LEX[MH-LOC/<马,上>]. A resposta do item (NO) não muda."),
    ("B36", "工程师", "exemplo SUF/<CO/<工,程>,师>", "igual",
     "Mantido como no rascunho, mas a base tem 工程师 = SUF/<工程,师> (sem CO interno): vale confirmar com o professor."),
]


def build_items():
    items = []
    for dataset, table in (("SWPC", SWPC), ("SWWC", SWWC)):
        for base_id, group, task, data, gold in table:
            template_key = task
            sets = {"generate": "T4", "context": "T5"}
            for ph in PHRASINGS:
                st = sets.get(task) or ("T2" if ph == "EN-A" else "T3")
                prompt = PROMPTS[template_key][ph].format(**data)
                g = dict(gold)
                example = g.pop("example", None)
                target = data.get("x") or g.get("name") or g.get("word") or "/".join(g.get("words", []))
                items.append({"item_id": f"{dataset}-{st}-{base_id}", "base_id": base_id, "dataset": dataset,
                              "set": st, "group": group, "phrasing": ph, "task": task.split("_")[0]
                              if task.startswith("validity") else task, "target": target,
                              "system": SYSTEM[dataset], "prompt": prompt, "gold": g,
                              "example": example, "version": VERSION,
                              # o modelo de síntese dado no prompt: copiá-lo com X conta como degeneração (D)
                              "template": data.get("tpl") if task == "generate" else None})
    return items


def check_gold(items):
    """Todo gabarito tem de ser legível pela gramática do corretor."""
    bad = []
    for it in items:
        g = it["gold"]
        exprs = [g["expr"]] if "expr" in g else list(g.get("exprs", []))
        if g.get("fix") not in (None, "-"):
            exprs.append(g["fix"])
        for e in exprs:
            if X.canon_str(e) is None:
                bad.append((it["item_id"], e))
    assert not bad, f"gabaritos ilegíveis: {bad}"


def code_table_from_base(path):
    """código SWPC -> componente mais frequente (CodeUnits x ComponentChars), da planilha base."""
    import openpyxl
    ws = openpyxl.load_workbook(path, read_only=True)["Sheet1"]
    rows = ws.iter_rows(values_only=True)
    head = [str(h) for h in next(rows)]
    ci, ki = head.index("CodeUnits"), head.index("ComponentChars")
    counts = defaultdict(Counter)
    for r in rows:
        if not r[ci] or not r[ki]:
            continue
        codes = [c.strip() for c in str(r[ci]).replace("，", ",").split(",") if c.strip()]
        chars = [c.strip() for c in str(r[ki]).split("+") if c.strip()]
        if len(codes) == len(chars):
            for c, ch in zip(codes, chars):
                if not any("" <= x <= "" for x in ch):
                    counts[c][ch] += 1
    return {c: n.most_common(1)[0][0] for c, n in counts.items()}


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="testsets")
    ap.add_argument("--swpc-base", help="planilha SWPC (para a tabela oficial de códigos -> componentes)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    items = build_items()
    check_gold(items)
    files = {}
    for dataset in ("SWPC", "SWWC"):
        path = os.path.join(a.out, f"{dataset.lower()}_{VERSION}.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                if it["dataset"] == dataset:
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")
        files[os.path.basename(path)] = sha256(path)
    if a.swpc_base:
        table = code_table_from_base(a.swpc_base)
        path = os.path.join(a.out, "swpc_code_table.tsv")
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(f"{c}\t{ch}\n" for c, ch in sorted(table.items()))
        files[os.path.basename(path)] = sha256(path)
    with open(os.path.join(a.out, "gold_changes.md"), "w", encoding="utf-8") as f:
        f.write(f"# Mudanças no gabarito em relação ao rascunho ({VERSION})\n\n"
                "| Item | Caractere/palavra | Rascunho | Usado | Motivo |\n| --- | --- | --- | --- | --- |\n")
        for row in CHANGES:
            f.write("| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |\n")
    files["gold_changes.md"] = sha256(os.path.join(a.out, "gold_changes.md"))
    counts = Counter((it["dataset"], it["set"]) for it in items)
    manifest = {"version": VERSION, "files": files, "items": {f"{d}-{s}": n for (d, s), n in sorted(counts.items())},
                "phrasings": PHRASINGS}
    json.dump(manifest, open(os.path.join(a.out, "MANIFEST.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"{len(items)} itens -> {a.out}")
    for k, v in manifest["items"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
