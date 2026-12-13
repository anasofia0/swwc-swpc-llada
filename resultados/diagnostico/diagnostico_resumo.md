# Teste 1: a forma está no glifo e se perde no token?

Sonda linear treinada em 2732 caracteres compostos do treino (uma ficha no LLaDA) e avaliada nos reservados de uma ficha. Células: acertos/itens (% [IC Wilson 95%]).

| Representação | Operador do topo | 1º componente | 2º componente |
|---|---|---|---|
| Embedding do LLaDA (sonda, rodada de 10/12) | 65.4% (n=298) | 29.4% (n=279) | 3.9% (n=203) |
| Glifo: pixels (sonda) | 254/298 (85.2% [80.8, 88.8]) | 221/279 (79.2% [74.1, 83.6]) | 88/203 (43.3% [36.7, 50.2]) |
| Glifo: pixels (kNN 10) | 258/298 (86.6% [82.2, 90.0]) | 220/279 (78.9% [73.7, 83.2]) | 95/203 (46.8% [40.1, 53.7]) |
| Glifo: resnet18 (sonda) | 242/298 (81.2% [76.4, 85.2]) | 212/279 (76.0% [70.6, 80.6]) | 92/203 (45.3% [38.6, 52.2]) |
| Glifo: resnet18 (kNN 10) | 238/298 (79.9% [74.9, 84.0]) | 172/279 (61.6% [55.8, 67.2]) | 72/203 (35.5% [29.2, 42.3]) |
| Classe majoritária | 190/298 (63.8% [58.2, 69.0]) | 18/279 (6.5% [4.1, 10.0]) | 2/203 (1.0% [0.3, 3.5]) |
| Teto (classe aparece no treino) | 298/298 (100.0% [98.7, 100.0]) | 263/279 (94.3% [90.9, 96.4]) | 189/203 (93.1% [88.8, 95.8]) |

Nos 312 reservados (inclui os que o LLaDA quebra em várias fichas):

| Representação | Operador do topo | 1º componente | 2º componente |
|---|---|---|---|
| Glifo: pixels (sonda) | 267/312 (85.6% [81.2, 89.0]) | 231/293 (78.8% [73.8, 83.1]) | 93/212 (43.9% [37.4, 50.6]) |
| Glifo: resnet18 (sonda) | 254/312 (81.4% [76.7, 85.3]) | 223/293 (76.1% [70.9, 80.6]) | 96/212 (45.3% [38.7, 52.0]) |

## Como ler

- Se a sonda no glifo lê os componentes muito acima da sonda na embedding, a informação de forma existe na imagem e não chega ao modelo: o gargalo é a entrada (um caractere = um identificador opaco).
- A sonda é linear e só prevê componentes vistos no treino (linha 'Teto'); valores baixos no glifo também dizem que a tarefa é difícil mesmo vendo a forma.
- A resnet18 nunca viu chinês; se ela já supera a embedding do LLaDA, a comparação é ainda mais forte.


---

# Teste 2: acerto conforme a família do caractere aparece no treino

Contagem = quantos caracteres do treino têm o mesmo componente na mesma posição da raiz (no teto, sem contar o próprio caractere). Células: acertos/itens (% [IC Wilson 95%]).

## 1º componente (c0)

| Caracteres do treino com o mesmo componente | Reservado: modelo ajustado | Teto: modelo ajustado |
|---|---|---|
| 0 | 0/16 (0.0% [0.0, 19.4]) | 5/10 (50.0% [23.7, 76.3]) |
| 1–2 | 0/19 (0.0% [0.0, 16.8]) | 2/9 (22.2% [6.3, 54.7]) |
| 3–9 | 4/24 (16.7% [6.7, 35.9]) | 15/34 (44.1% [28.9, 60.5]) |
| 10+ | 141/234 (60.3% [53.9, 66.3]) | 208/233 (89.3% [84.6, 92.6]) |

## 2º componente (c1)

| Caracteres do treino com o mesmo componente | Reservado: modelo ajustado | Teto: modelo ajustado |
|---|---|---|
| 0 | 0/15 (0.0% [0.0, 20.4]) | 8/13 (61.5% [35.5, 82.3]) |
| 1–2 | 2/33 (6.1% [1.7, 19.6]) | 24/34 (70.6% [53.8, 83.2]) |
| 3–9 | 17/115 (14.8% [9.4, 22.4]) | 76/103 (73.8% [64.5, 81.3]) |
| 10+ | 4/49 (8.2% [3.2, 19.2]) | 23/45 (51.1% [37.0, 65.0]) |

## Expressão exata no reservado (raízes com dois componentes simples)

| Família no treino | Exato |
|---|---|
| 2º componente sem família (0) | 0/14 (0.0% [0.0, 21.5]) |
| 2º componente com 1–2 | 1/32 (3.1% [0.6, 15.7]) |
| 2º componente com 3+ | 11/148 (7.4% [4.2, 12.8]) |

## Nos erros do 2º componente (reservado)

- Respostas com um 2º componente legível e errado: 188.
- O componente previsto é mais frequente no treino que o certo em 102/188 (54.3% [47.1, 61.2]).
- Mediana da frequência no treino: previsto 6, certo 4.
- Reservados cujo 2º componente nunca aparece como folha no treino: 9; acertos: 0 (o modelo só pode escrever componentes que viu).

## A mesma análise para a sonda na embedding (sem ajuste fino)

| Caracteres do treino com o mesmo componente | Sonda: c0 | Sonda: c1 |
|---|---|---|
| 0 | 0/16 (0.0% [0.0, 19.4]) | 0/14 (0.0% [0.0, 21.5]) |
| 1–2 | 0/17 (0.0% [0.0, 18.4]) | 0/32 (0.0% [0.0, 10.7]) |
| 3–9 | 0/24 (0.0% [0.0, 13.8]) | 1/109 (0.9% [0.2, 5.0]) |
| 10+ | 82/222 (36.9% [30.9, 43.5]) | 7/48 (14.6% [7.2, 27.2]) |

Uma sonda linear só prevê classes vistas no treino: com família 0 o acerto é 0 por construção.

## Como ler

- Se o acerto sobe com o tamanho da família e é ~0 sem família, o ajuste fino ensina associações dentro de séries vistas (analogia), não a decompor um glifo novo.
- Se o acerto for parecido em todas as faixas, a família não explica o resultado.


---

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


---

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


---

# Teste 6: o gabarito da planilha contra a IDS pública (CJKVI)

Tradução IDC → operador SWPC, aprendida nos caracteres de treino: {"⿰": "LR", "⿱": "TB", "⿸": "DT", "⿺": "DL", "⿵": "ET", "⿹": "DB", "⿲": "LMR", "⿴": "EF", "⿳": "TMB", "⿷": "EL", "⿻": "TB", "⿶": "HC"}

Reservados: 312; com IDS decomponível: 312.

## Concordância da planilha com a IDS, na raiz

| Nível | Planilha = IDS |
|---|---|
| Operador (sem o marcador / ‡) | 296/312 (94.9% [91.8, 96.8]) |
| 1º filho | 268/312 (85.9% [81.6, 89.3]) |
| 2º filho | 184/312 (59.0% [53.4, 64.3]) |
| Raiz inteira | 158/312 (50.6% [45.1, 56.1]) |

Nos 128 reservados em que o 2º filho difere: em 97 a planilha decompõe o filho (subexpressão) e a IDS o deixa inteiro; nos outros 31 o componente é outro.

## Erros do modelo ajustado que batem com a IDS e não com a planilha

| Nível | Modelo errado pela planilha | Desses, igual à IDS |
|---|---|---|
| Operador | 100 | 7/100 (7.0% [3.4, 13.7]) |
| 1º filho | 166 | 0/166 (0.0% [0.0, 2.3]) |
| 2º filho | 288 | 2/288 (0.7% [0.2, 2.5]) |

Respostas erradas pela planilha que reproduzem a raiz da IDS inteira: 1 (啦: LR/<口,拉> × planilha LR/<口,LR/<扌,立>>). A lista completa está em t6_ids_por_caractere.csv.

## Reservados com marcador suspeito

Reservados na lista de marcadores suspeitos: 10; exatos do modelo neles: 0/10 (0.0% [0.0, 27.8]); nos demais: 12/302 (4.0% [2.3, 6.8]).

## Como ler

- A concordância planilha × IDS é um teto prático: um modelo que aprendesse a IDS perfeitamente ainda erraria a planilha nesses pontos.
- Erros do modelo iguais à IDS não são, necessariamente, erros de estrutura: são candidatos a revisão manual (gabarito discutível ou análise alternativa).
