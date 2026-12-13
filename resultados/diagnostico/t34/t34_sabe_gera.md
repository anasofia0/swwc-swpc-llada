# Testes 3 e 4: o modelo ajustado sabe a resposta e não consegue gerar?

LLaDA-8B + adaptador SWPC (llada_A_esp_s0). Reservado = 312 caracteres fora do treino; teto = 300 do treino. Células: acertos/itens (% [IC Wilson 95%]).

## 3a. Posição da ficha certa com o prefixo certo visível

| Conjunto | Alvo | Top-1 | Top-5 | Top-20 | Folha inteira (ficha a ficha) | Mediana da posição |
|---|---|---|---|---|---|---|
| reservado | op | 191/312 (61.2% [55.7, 66.5]) | 305/312 (97.8% [95.4, 98.9]) | 311/312 (99.7% [98.2, 99.9]) | 174/312 (55.8% [50.2, 61.2]) | 1 |
| reservado | c0 | 159/293 (54.3% [48.5, 59.9]) | 218/293 (74.4% [69.1, 79.1]) | 250/293 (85.3% [80.8, 88.9]) | 157/293 (53.6% [47.9, 59.2]) | 1 |
| reservado | c1 | 41/212 (19.3% [14.6, 25.2]) | 76/212 (35.8% [29.7, 42.5]) | 133/212 (62.7% [56.1, 69.0]) | 41/212 (19.3% [14.6, 25.2]) | 12 |
| teto | op | 246/300 (82.0% [77.3, 85.9]) | 298/300 (99.3% [97.6, 99.8]) | 300/300 (100.0% [98.7, 100.0]) | 232/300 (77.3% [72.3, 81.7]) | 1 |
| teto | c0 | 239/286 (83.6% [78.8, 87.4]) | 282/286 (98.6% [96.5, 99.5]) | 286/286 (100.0% [98.7, 100.0]) | 237/286 (82.9% [78.1, 86.8]) | 1 |
| teto | c1 | 158/195 (81.0% [74.9, 85.9]) | 186/195 (95.4% [91.5, 97.6]) | 190/195 (97.4% [94.1, 98.9]) | 156/195 (80.0% [73.8, 85.0]) | 1 |

## 3b. Oráculo bidirecional (só o alvo mascarado, a resposta certa em volta)

| Conjunto | Operador | 1º componente | 2º componente |
|---|---|---|---|
| reservado | 270/312 (86.5% [82.3, 89.9]) | 180/293 (61.4% [55.7, 66.8]) | 57/212 (26.9% [21.4, 33.2]) |
| teto | 293/300 (97.7% [95.3, 98.9]) | 263/286 (92.0% [88.2, 94.6]) | 169/195 (86.7% [81.2, 90.7]) |

## 4. Geração livre: três modos de decodificar

| Conjunto | Modo | Exato | Operador | 1º componente | 2º componente |
|---|---|---|---|---|---|
| reservado | padrão do projeto (2 blocos de 32, 64 passos) | 12/312 (3.8% [2.2, 6.6]) | 199/312 (63.8% [58.3, 68.9]) | 145/293 (49.5% [43.8, 55.2]) | 23/212 (10.8% [7.3, 15.8]) |
| reservado | um passo | 0/312 (0.0% [0.0, 1.2]) | 12/312 (3.8% [2.2, 6.6]) | 10/293 (3.4% [1.9, 6.2]) | 1/212 (0.5% [0.1, 2.6]) |
| reservado | esquerda para a direita | 9/312 (2.9% [1.5, 5.4]) | 166/312 (53.2% [47.7, 58.7]) | 139/293 (47.4% [41.8, 53.2]) | 19/212 (9.0% [5.8, 13.6]) |
| teto | padrão do projeto (2 blocos de 32, 64 passos) | 94/300 (31.3% [26.3, 36.8]) | 249/300 (83.0% [78.3, 86.8]) | 230/286 (80.4% [75.4, 84.6]) | 131/195 (67.2% [60.3, 73.4]) |
| teto | um passo | 12/300 (4.0% [2.3, 6.9]) | 24/300 (8.0% [5.4, 11.6]) | 24/286 (8.4% [5.7, 12.2]) | 14/195 (7.2% [4.3, 11.7]) |
| teto | esquerda para a direita | 86/300 (28.7% [23.8, 34.0]) | 228/300 (76.0% [70.9, 80.5]) | 223/286 (78.0% [72.8, 82.4]) | 120/195 (61.5% [54.5, 68.1]) |

## Como ler

- Top-5/top-20 muito acima do top-1 no 2º componente: o modelo 'sabe' parcialmente, e reordenar candidatos (por exemplo, pela pronúncia) pode recuperar parte. Top-20 baixo: o conhecimento não está lá.
- Oráculo alto e geração baixa: o contexto certo basta, o problema é a ordem/decodificação.
- Esquerda para a direita melhor que o padrão: a decodificação paralela da difusão atrapalha; igual: não é ela.
- No teto, a diferença entre 3 e 4 mostra o quanto da memorização se perde na geração.
