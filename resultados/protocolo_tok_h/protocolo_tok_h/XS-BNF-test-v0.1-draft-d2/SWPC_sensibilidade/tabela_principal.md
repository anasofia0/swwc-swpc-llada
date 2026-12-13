Conjuntos de teste: XS-BNF-test-v0.1-draft-d2; swpc_XS-BNF-test-v0.1-draft-d2.jsonl sha256 d1fe06c1057c

Células: S como k/n (Wilson 95%); C e J nos itens T2–T5; D = % de respostas degeneradas em todos os itens.

| Modelo | Modo | Treino | T2 SWPC | T2 SWWC | T3 | T4 | T5 | C | J | D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Melhor linha de acaso | — | — | — | — (Copy example) | — | — | — | 8/28 (29% [15, 47]) (Majority answer) | 4/4 (100% [51, 100]) (Majority answer) | — |
| B0-llada (seed 0, T=0.0) | no_think | — | 0/13 (0% [0, 23]) | — | 0/39 (0% [0, 9]) | 10/28 (36% [21, 54]) | — | 5/28 (18% [8, 36]) | 2/4 (50% [15, 85]) | 13.2 |
| llada_A_esp_s0 (seed 0, T=0.0) | no_think | 2900 caracteres (SWPC 17/11, uma tarefa) | 0/13 (0% [0, 23]) | — | 0/39 (0% [0, 9]) | 1/28 (4% [1, 18]) | — | 4/28 (14% [6, 32]) | 3/4 (75% [30, 95]) | 0.0 |
| llada_cod_tok_h_s0 (seed 0, T=0.0) | no_think | 3559 caracteres (VF011, várias tarefas, 4 épocas) | 0/13 (0% [0, 23]) | — | 0/39 (0% [0, 9]) | 3/28 (11% [4, 27]) | — | 6/28 (21% [10, 40]) | 2/4 (50% [15, 85]) | 1.5 |

Métrica secundária, só para análise de erros (seção 4): distância de edição de árvore média até o gabarito, normalizada (0 = igual, 1 = nada em comum), nas respostas legíveis.

| Modelo | T2 SWPC | T3 SWPC | T4 SWPC |
| --- | --- | --- | --- |
| B0-llada (seed 0, T=0.0) | 1.00 (n=12) | 1.00 (n=26) | 0.39 (n=28) |
| llada_A_esp_s0 (seed 0, T=0.0) | 0.79 (n=12) | 0.77 (n=36) | 0.45 (n=28) |
| llada_cod_tok_h_s0 (seed 0, T=0.0) | 0.81 (n=12) | 0.83 (n=36) | 0.92 (n=26) |
