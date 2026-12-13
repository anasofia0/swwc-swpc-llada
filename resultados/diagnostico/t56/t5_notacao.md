# Teste 5: a notação e a tokenização do LLaDA

## Fichas por peça, em todas as expressões (treino + reservados)

| Formato | Peça | Ocorrências | 1 ficha | 2+ fichas | Fundida com o vizinho |
|---|---|---|---|---|---|
| planilha | folha | 7983 | 5377/7983 (67.4% [66.3, 68.4]) | 2606/7983 (32.6% [31.6, 33.7]) | 921/7983 (11.5% [10.9, 12.3]) |
| planilha | op | 4544 | 0/4544 (0.0% [0.0, 0.1]) | 4544/4544 (100.0% [99.9, 100.0]) | 4230/4544 (93.1% [92.3, 93.8]) |
| espacos | folha | 7983 | 5377/7983 (67.4% [66.3, 68.4]) | 2606/7983 (32.6% [31.6, 33.7]) | 0/7983 (0.0% [0.0, 0.0]) |
| espacos | op | 4544 | 0/4544 (0.0% [0.0, 0.1]) | 4544/4544 (100.0% [99.9, 100.0]) | 0/4544 (0.0% [0.0, 0.1]) |

## Fichas por operador (notação com espaços)

| Operador | Ocorrências | Fichas |
|---|---|---|
| `LR/` | 2357 | 2 |
| `TB/` | 1169 | 2 |
| `TMB/` | 171 | 3 |
| `LR‡` | 167 | 3 |
| `DT/` | 164 | 2 |
| `TB‡` | 163 | 3 |
| `DL/` | 116 | 2 |
| `DB/` | 74 | 2 |
| `ET/` | 53 | 2 |
| `LMR/` | 47 | 3 |
| `EF/` | 36 | 2 |
| `EL/` | 15 | 2 |
| `EB/` | 5 | 2 |
| `TMB‡` | 5 | 4 |
| `HC/` | 2 | 2 |

Folhas de 2+ fichas mais comuns: 氵(213) 扌(203) 艹(177) 亻(159) 攵(84) 宀(83) 辶(80) 纟(77) 阝(73) 讠(71) 钅(66) 隹(58) 冖(56) 刂(55) 勹(52) ⺮(48) 疒(37) 爫(37) 𧾷(33) 乂(32)

## Acerto do modelo ajustado conforme a folha certa ocupa 1 ou mais fichas

| Conjunto | Componente | Folha de 1 ficha | Folha de 2+ fichas | Fisher p |
|---|---|---|---|---|
| reservado | c0 | 70/150 (46.7% [38.9, 54.6]) | 75/143 (52.4% [44.3, 60.5]) | 0.351 |
| reservado | c1 | 22/172 (12.8% [8.6, 18.6]) | 1/40 (2.5% [0.4, 12.9]) | 0.0863 |
| teto | c0 | 113/144 (78.5% [71.1, 84.4]) | 117/142 (82.4% [75.3, 87.8]) | 0.457 |
| teto | c1 | 119/150 (79.3% [72.2, 85.0]) | 12/45 (26.7% [16.0, 41.0]) | 1.63e-10 |

Como ler: se as folhas de 2+ fichas (formas de radical como 氵, 亻, 扌 viram bytes) erram muito mais, a tokenização da notação pesa; se não houver diferença, ela não explica o resultado. A notação com espaços já elimina a fusão ',月' (compare as linhas 'planilha' e 'espacos' na primeira tabela).
