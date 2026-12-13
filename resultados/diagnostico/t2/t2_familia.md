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
