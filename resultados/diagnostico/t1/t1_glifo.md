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
