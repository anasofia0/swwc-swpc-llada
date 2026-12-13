# Relatório de vazamento — Grupo Diffusion, SWWC: base SWWC + dados de treino (palavras, braços W/W_esp)

Dados de treino comparados:

- SWWC: 3001 palavras (swwc.xlsx)
- SFT: 1841 itens, 3682 exemplos (treino_SWWC.jsonl)

Itens contados por formulação. Os retirados saem do T2/T3 da tabela principal e aparecem numa linha à parte; os marcados ficam e são relatados.

| Conjunto | retirados (exato) | marcados (exact) | marcados (family) | marcados (prompt) | mantidos |
| --- | --- | --- | --- | --- | --- |
| SWWC T2 | 8 | 0 | 0 | 0 | 29 |
| SWWC T3 | 24 | 0 | 0 | 0 | 87 |
| SWWC T5 | 0 | 0 | 0 | 0 | 20 |

## Itens

| Conjunto | Item | Formulação | Alvo | Tipo | Motivo |
| --- | --- | --- | --- | --- | --- |
| SWWC T2 | B06 | todas | 美丽 | exact | nos dados de treino: 美丽 |
| SWWC T2 | B07 | todas | 看见 | exact | nos dados de treino: 看见 |
| SWWC T2 | B11 | todas | 石头 | exact | nos dados de treino: 石头 |
| SWWC T2 | B12 | todas | 作者 | exact | nos dados de treino: 作者 |
| SWWC T2 | B22 | todas | 到达/达到 | exact | nos dados de treino: 到达, 达到 |
| SWWC T2 | B24 | todas | 上马/马上 | exact | nos dados de treino: 马上 |
| SWWC T2 | B32 | todas | 吃饭 | exact | nos dados de treino: 吃饭 |
| SWWC T2 | B35 | todas | 第三 | exact | nos dados de treino: 第三 |
