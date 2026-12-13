# Análises pedidas pelo monitor (12/12)

Scripts: monitor_2x2.py, monitor_tok.py, monitor_sub.py (scratchpad). Um modelo (LLaDA-8B-Instruct), uma semente.

## Item 3: sonda × ajuste, por item (298 reservados que também estão na sonda)
ref = ajuste antigo (chinês, uma tarefa, 10 épocas). OR MH: estratos pela frequência do componente no treino (tercis); para o operador, pelo operador ouro.

| modelo | nível | n | sonda certa → ajuste certo | sonda errada → ajuste certo | OR | p (Fisher) | OR MH |
|---|---|---|---|---|---|---|---|
| ref | op | 298 | 161/195 (82.6%) | 27/103 (26.2%) | 13.3 | <0.001 | (degenerado) |
| ref | 1º comp. | 279 | 68/82 (82.9%) | 67/197 (34.0%) | 9.4 | <0.001 | 8.9 |
| ref | 2º comp. | 203 | 2/8 (25.0%) | 21/195 (10.8%) | 2.8 | 0.23 | 3.1 |
| ref | semântico | 278 | 67/82 (81.7%) | 68/196 (34.7%) | 8.4 | <0.001 | 7.5 |
| ref | fonético | 181 | 4/9 (44.4%) | 18/172 (10.5%) | 6.8 | 0.014 | 5.5 |
| tok | op | 298 | 106/195 (54.4%) | 5/103 (4.9%) | 23.3 | <0.001 | 9.1 |
| tok | 1º comp. | 279 | 49/82 (59.8%) | 41/197 (20.8%) | 5.7 | <0.001 | 2.2 |
| tok_h | op | 298 | 166/195 (85.1%) | 21/103 (20.4%) | 22.4 | <0.001 | 3.5 |
| tok_h | 1º comp. | 279 | 64/82 (78.0%) | 68/197 (34.5%) | 6.8 | <0.001 | 4.5 |

Só nos itens com operador ≠ LR/ (ref): sonda certa 6/6, sonda errada 27/102 (p = 0.001), mas com só 6 itens em que a sonda acerta.

## Item 4a: McNemar exato, reservados, acerto exato
- ref vs tok: 12 contra 9 de 312; ambos 7, só ref 5, só tok 2 → p = 0.45.
- ref vs tok_h: 12 contra 5; ambos 0, só ref 12, só tok_h 5 → p = 0.14.

## Item 4c: tokenização × frequência (acerto do 2º componente)
| conjunto | 1 token | 2+ tokens | OR | OR MH (tercis de frequência) |
|---|---|---|---|---|
| ref, teto | 119/150 (79.3%), freq. mediana 10 | 12/43 (27.9%), freq. mediana 20 | 9.9 (p<1e-9) | 10.3 |
| ref, reservados | 22/172 (12.8%) | 1/40 (2.5%) | 5.7 (p=0.09) | 6.2 |
| tok, teto (código = 1 token) | 26/72 (36.1%) | 8/24 (33.3%) | 1.1 (p=1) | 1.1 |
| tok_h, teto | 15/72 (20.8%) | 6/24 (25.0%) | 0.8 | 0.8 |

No 1º componente não há diferença em nenhum braço (OR MH entre 0.9 e 1.4).

## Item 5b: reservados de 2+ níveis cuja parte composta é um caractere de treino
Reservados: 193 de 1 nível; 63 de 2+ com a parte composta igual a um caractere de treino; 56 de 2+ sem.

| braço / tarefa | grupo | n | exato | op | 1º comp. | 2º comp. |
|---|---|---|---|---|---|---|
| tok_h expr | parte = caractere de treino | 63 | 3.2 | 68.3 | 54.0 | 3.2 |
| tok_h expr | parte sem caractere | 56 | 3.6 | 60.7 | 48.2 | 7.1 |
| tok_h hier | parte = caractere de treino | 63 | 0.0 | 57.1 | 42.9 | 3.2 |
| tok_h hier | parte sem caractere | 56 | 0.0 | 50.0 | 46.4 | 3.6 |
| tok expr | parte = caractere de treino | 63 | 0.0 | 44.4 | 38.1 | 0.0 |
| tok expr | parte sem caractere | 56 | 0.0 | 33.9 | 30.4 | 1.8 |

Na decomposição (tok_h), o nome do caractere de treino aparece na 1ª linha em 2 dos 63 (3.2%). Por exemplo, 倡: ouro `第一层：[Wd]+昌`, resposta `第一层：[Rs]+章`.
