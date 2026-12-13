Conjuntos de teste: XS-BNF-test-v0.1-draft-d2; swwc_XS-BNF-test-v0.1-draft-d2.jsonl sha256 e918db424132

Células: S como k/n (Wilson 95%); C e J nos itens T2–T5; D = % de respostas degeneradas em todos os itens.

| Modelo | Modo | Treino | T2 SWPC | T2 SWWC | T3 | T4 | T5 | C | J | D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Melhor linha de acaso | — | — | — | 0/8 (0% [0, 32]) (Copy example) | — | — | — | 8/40 (20% [10, 35]) (Majority answer) | 20/40 (50% [35, 65]) (Random judgment) | — |
| B0-llada (seed 0, T=0.0) | no_think | — | — | 2/23 (9% [2, 27]) | 6/69 (9% [4, 18]) | — | 0/20 (0% [0, 16]) | 8/40 (20% [10, 35]) | 14/40 (35% [22, 50]) | 0.0 |
| llada_W_esp_s0 (seed 0, T=0.0) | no_think | 1841 palavras (SWWC) | — | 5/23 (22% [10, 42]) | 17/69 (25% [16, 36]) | — | 0/20 (0% [0, 16]) | 5/40 (12% [6, 26]) | 13/40 (32% [20, 48]) | 0.0 |

Métrica secundária, só para análise de erros (seção 4): distância de edição de árvore média até o gabarito, normalizada (0 = igual, 1 = nada em comum), nas respostas legíveis.

| Modelo | T2 SWWC | T3 SWWC | T5 SWWC |
| --- | --- | --- | --- |
| B0-llada (seed 0, T=0.0) | 0.66 (n=15) | 0.84 (n=42) | 1.00 (n=20) |
| llada_W_esp_s0 (seed 0, T=0.0) | 0.36 (n=17) | 0.35 (n=50) | 0.66 (n=20) |
