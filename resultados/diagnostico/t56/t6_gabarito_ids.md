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
