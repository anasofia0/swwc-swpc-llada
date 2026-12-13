# Protocolo XS-BNF (SWPC, d2) com o tok_h: leitura dos resultados

Rodada: A100 80 GB, bf16, temperatura 0, semente 0. B0 e llada_A_esp_s0 foram gerados em 07/12 (2×T4, fp16) e
recorrigidos com o mesmo corretor e o mesmo vazamento.

## Tabela oficial
| Modelo | T2 (13) | T3 (39) | T4 (28) | C (28) | J (4) | D |
|---|---|---|---|---|---|---|
| B0 | 0 | 0 | 10 (36%) | 5 | 2 | 13,2% |
| A_esp (uma tarefa) | 0 | 0 | 1 (4%) | 4 | 3 | 0% |
| tok_h (várias tarefas) | 0 | 0 | 3 (11%) | 6 | 2 | 1,5% |

McNemar no item inteiro: B0 × tok_h 2 contra 2 (p = 1); A_esp × tok_h 0 contra 2 (p = 0,5).

## Diagnóstico (não oficial)
| Modelo | T2/T3 bem formadas | T4 bem formadas | T4: estrutura certa ignorando a barra | T4: devolveu o molde com X | caracteres de treino (56 itens vazados), exato |
|---|---|---|---|---|---|
| B0 | 0/52 | 28/28 | 10/28 | 18/28 | 0/56 |
| A_esp | 48/52 | 28/28 | 1/28 | 0/28 | 6/56 |
| tok_h | 48/52 | 23/28 | **19/28** | 2/28 | 1/56 |

1. **O colapso no T4 foi resolvido na estrutura, mas não na notação.**
   - O A_esp achatava todo molde para dois componentes (森 → `TB/<木,田>`).
   - O tok_h expande o molde e troca o X em 26 de 28 respostas: em 19 a árvore está certa.
   - Mas ele escreve o operador sem a barra (`TB < [Ss] , LR < [Ss] , [Ss] > >`). Pela regra do protocolo, `TB<…>` ≠ `TB/<…>`.
   - No treino, `TB <` sem barra nunca aparece (`TB/ <` aparece 22.760 vezes). O erro só surge quando o prompt traz o
     molde (`TB/<X,…>`, sem espaços), ou seja, quando o modelo copia a forma do prompt.
   - O B0 acerta a estrutura em 10 respostas, todas com o X trocado de verdade (森 ×4, 㗊 ×3, A29 ×3); nas outras 18 ele
     devolve o molde com o X, e essas contam como erradas (S = 0, D = 1). O item inteiro (estrutura + nome) ele acerta em 2.
2. **T2/T3 (13 caracteres fora de todo treino): zero nos três.**
   - Os 13 são, na maioria, repetições de 2+ níveis (犇 猋 骉 毳 皛 掱 朤 璪 缲). É o mesmo zero dos nossos reservados de 2+ níveis.
   - O tok_h responde no formato pedido (48/52 bem formadas, como o A_esp), mas com a peça errada. Ele usa a macro
     叕 (Cc_4) como se fosse "três iguais": 犇 → `TB/ <[Qt] , [Cc_4]>`.
3. **Pouca memorização:** nos caracteres de treino que aparecem no protocolo (呆 杏 含 吟 加 燚 叕 啄 藻…), o tok_h acerta
   1 de 56. Bate com o teto baixo de 4 épocas (13–18% nos 150 de treino).
4. **Nomes (C) e julgamento (J):**
   - O tok_h não nomeia 森 nem 晶, que estão no treino.
   - Na validação, quase sempre responde VALID e escreve uma correção mesmo quando diz VALID.
5. **Caracteres quebrados (�):** às vezes o tok_h gera só parte dos bytes de um caractere (旮 → `TB/ <[Jj] ,� >`).
   Acontece onde a peça esperada é um caractere de várias fichas sem código próprio usado no treino.

## Como escrever no artigo
- **Resultado oficial:** com o corpus de várias tarefas, o protocolo não melhora nos itens novos (0/52 em T2/T3, como o B0
  e o A_esp). No T4, a diferença para o B0 não é significativa.
- **Diagnóstico de formato:** o achatamento do A_esp some. O tok_h segue o formato pedido e expande os moldes, mas perde a
  barra do operador quando copia o molde do prompt. Isso deve ir como análise de erros, separada da nota oficial.
- **Limitação:** o tok_h tem só 4 épocas e memoriza pouco; uma semente, um modelo.
