# Relatório – 12/12/2026

## 1. Modelos comparados

Todos são LLaDA-8B-Instruct ajustado com LoRA. Os três primeiros usam a planilha VF011 e corpus de várias tarefas; o último é o modelo antigo.

| Nome | Run | Componentes | Corpus | **Épocas** |
|---|---|---|---|---|
| **LLaDA+SWPC-cód-h** | llada_cod_tok_h_s0 | códigos como tokens novos | várias tarefas + decomposição de cima para baixo | **4** |
| LLaDA+SWPC-cód | llada_cod_tok_s0 | códigos como tokens novos | várias tarefas | **4** |
| LLaDA+SWPC-cód-txt | llada_cod_txt_s0 | códigos como texto comum | várias tarefas | **4** |
| LLaDA+SWPC | llada_A_esp_s0 | componentes em chinês | uma tarefa (planilha de 17/11) | **10** |

- Avaliação gulosa, com temperatura 0.
- Resultados com uma semente só.
- A diferença de épocas (4 contra 10) pesa em todas as comparações com o LLaDA+SWPC.

## Mostra do teto (150 caracteres de treino)

- Mede quanto cada modelo memorizou do próprio treino.
- Os reservados ficam limitados por esse teto.
- Tabela completa na seção 3.

| Expressão | LLaDA+SWPC (10 ép.) | LLaDA+SWPC-cód (4 ép.) | LLaDA+SWPC-cód-h (4 ép.) | LLaDA+SWPC-cód-txt (4 ép.) | Classe majoritária |
|---|---|---|---|---|---|
| Exato | **26,7%** | 18,0% | 12,7% | 0% | — |
| Operador | **82,0%** | 46,7% | 66,7% | 58,0% | 58,7% |
| 1º componente | **75,5%** | 42,7% | 61,3% | 36,7% | 6,0% |
| 2º componente | **63,3%** | 23,3% | 22,7% | 1,3% | 0% |
| Exato, 1 nível (89) | **44,9%** | 30,3% | 10,1% | 0% | — |
| Exato, 2+ níveis (61) | 0% | 0% | **16,4%** | 0% | — |

- Os modelos de 4 épocas memorizam bem menos que o de 10.
- Só o cód-h acerta caracteres de 2+ níveis, mas perde nos de 1 nível.
- O cód-txt não memoriza nada.

## 2. Reservados (312 caracteres nunca vistos no treino)

Fonte dos modelos de código: `resumo_cod.json` de res_cod4 (cód e cód-txt) e res_cod5 (os três; os valores de cód e cód-txt
são idênticos nas duas rodadas). O recorte por profundidade de cód e cód-txt foi calculado a partir das respostas item a item,
porque essas duas rodadas são anteriores à coluna de profundidade.

**Classe majoritária** (treino da VF011, sem os reservados): operador **LR/** = 63,5% (198/312); 1º componente **Rs** = 5,8% (18/312);
2º componente **Ny** = 0,6% (2/312).

### 2.1 Expressão (formulação do treino)

| Medida | LLaDA+SWPC (10 ép.) | LLaDA+SWPC-cód (4 ép.) | LLaDA+SWPC-cód-h (4 ép.) | LLaDA+SWPC-cód-txt (4 ép.) | Classe majoritária |
|---|---|---|---|---|---|
| Exato | 3,8% (12) | 2,9% (9) | 1,6% (5) | 0% (0) | — |
| Resposta válida | 99,7%¹ | 26,9% | 65,7% | 87,5% | — |
| Operador | 63,8% | 37,5% | 63,1% | 59,9% | 63,5% |
| 1º componente | 49,5% | 31,1% | 45,8% | 40,1% | 5,8% |
| 2º componente | 10,8% | 3,5% | 3,2% | 1,6% | 0,6% |
| Respostas com 2+ níveis | 0% | 0% | 53,5% | 0% | — |

- **Resposta válida:** a raiz tem operador e, nos modelos de código, todas as folhas são códigos. ¹ O LLaDA+SWPC (folhas em caracteres) só é checado quanto ao operador na raiz; a medida não foi gravada no treino e foi calculada depois (311/312; a única inválida, 趟 = LR/ < 𧾷 , 走, não fecha o colchete). No teto: 300/300.
- **Operador:** nenhum modelo passa da classe majoritária. O LLaDA+SWPC empata com ela (63,8% contra 63,5%) e o LLaDA+SWPC-cód fica bem abaixo (37,5%).
- **LLaDA+SWPC-cód-txt aprendeu o formato, não o conteúdo:** 87,5% das respostas são válidas, mas o 2º componente fica em 1,6%.

### 2.2 Recorte por profundidade (expressão; 193 caracteres de 1 nível, 119 de 2+)

| Medida | LLaDA+SWPC (10 ép.) | LLaDA+SWPC-cód (4 ép.) | LLaDA+SWPC-cód-h (4 ép.) | LLaDA+SWPC-cód-txt (4 ép.) |
|---|---|---|---|---|
| Exato, 1 nível | 6,2% (12/193) | 4,7% (9/193) | 0,5% (1/193) | 0% |
| Exato, 2+ níveis | 0% (0/119) | 0% (0/119) | 3,4% (4/119) | 0% |
| 2º componente, 1 nível | 11,4% | 5,2% | 2,1% | 2,6% |
| 2º componente, 2+ níveis | 5,3% | 0,8% | 5,0% | 0% |

- A profundidade vem da VF011. Para o LLaDA+SWPC, que foi treinado com a planilha de 17/11, a profundidade é aproximada (as duas planilhas têm a mesma estrutura em ~93% dos caracteres).
- **O LLaDA+SWPC-cód-h é o único que acerta reservados de 2+ níveis** (4 de 119, todos da forma LR/<a,TB/<b,c>>). Em troca, aninha também 50% dos caracteres de 1 nível e quase zera o exato neles.

### 2.3 Formulação nunca vista (expr_fora)

| Medida | LLaDA+SWPC-cód | LLaDA+SWPC-cód-h | LLaDA+SWPC-cód-txt | Classe majoritária |
|---|---|---|---|---|
| Exato | 3,5% (11) | 1,3% (4) | 0% | — |
| Resposta válida | 23,7% | 65,4% | 86,5% | — |
| Operador | 35,6% | 62,2% | 59,9% | 63,5% |
| 1º componente | 27,6% | 44,6% | 37,8% | 5,8% |
| 2º componente | 4,2% | 2,9% | 1,6% | 0,6% |
| Respostas com 2+ níveis | 0% | 44,2% | 0% | — |
| Exato, 1 nível / 2+ | 5,7% (11/193) / 0% | 1,0% (2/193) / 1,7% (2/119) | 0% / 0% | — |

Nos três modelos, a formulação nunca vista rende o mesmo que a de treino; a diferença fica dentro de ±2 pontos em todas as medidas.

### 2.4 Passo a passo, decomposição e tarefas curtas

| Medida | LLaDA+SWPC-cód | LLaDA+SWPC-cód-h | LLaDA+SWPC-cód-txt |
|---|---|---|---|
| Passo a passo: exato / op / 1º / 2º | 1,9 / 62,5 / 46,2 / 7,4% | 4,5 / 61,2 / 46,8 / 9,6% | 0 / 63,5 / 42,6 / 1,0% |
| Passo a passo: exato 1 nível / 2+ | 3,1% / 0% | 7,3% / 0% | 0% / 0% |
| Passo a passo: seguiu o formato | 100% | 100% | 100% |
| Decomposição: exato / 1ª linha certa | — | 3,5% / 2,6% | — |
| Só o operador: acerto / respondeu só o operador | 70% / 100% | 58% / 100% | 67% / 100% |
| Dicionário código → componente | 98,3% | 97,5% | 0,8% |

Classe majoritária em "só o operador" (100 itens): 64%.

### 2.5 McNemar exato nos reservados

| Comparação | Medida | Resultado | p |
|---|---|---|---|
| LLaDA+SWPC × LLaDA+SWPC-cód | exato | 12 contra 9 (7 nos dois, 5 só no primeiro, 2 só no segundo) | 0,45 → sem diferença detectável |
| LLaDA+SWPC × LLaDA+SWPC-cód-h | exato | 12 contra 5 | 0,14 |
| LLaDA+SWPC-cód × LLaDA+SWPC-cód-h | passo a passo, exato | 6 → 14 | 0,057 |
| LLaDA+SWPC-cód × LLaDA+SWPC-cód-h | 1º componente | 97 → 143 | <0,001 |
| LLaDA+SWPC-cód × LLaDA+SWPC-cód-h | exato | 9 → 5 | 0,42 |

Redação sugerida: o código não trouxe ganho visível nesta configuração. A comparação muda também as épocas e as tarefas.

## 3. Teto (150 caracteres de treino)

| Modelo (**épocas**) | Tarefa | Exato | Op | 1º | 2º | Exato 1 nível | Exato 2+ |
|---|---|---|---|---|---|---|---|
| LLaDA+SWPC (**10**) | expressão | 26,7 | 82,0 | 75,5 | 63,3 | 44,9 | 0,0 |
| LLaDA+SWPC-cód (**4**) | expressão | 18,0 | 46,7 | 42,7 | 23,3 | 30,3 | 0,0 |
| LLaDA+SWPC-cód (**4**) | passo a passo | 16,0 | 63,3 | 59,3 | 27,3 | 27,0 | 0,0 |
| LLaDA+SWPC-cód-txt (**4**) | expressão | 0,0 | 58,0 | 36,7 | 1,3 | 0,0 | 0,0 |
| LLaDA+SWPC-cód-h (**4**) | expressão | 12,7 | 66,7 | 61,3 | 22,7 | 10,1 | **16,4** |
| LLaDA+SWPC-cód-h (**4**) | passo a passo | 18,0 | 67,3 | 61,3 | 30,7 | 30,3 | 0,0 |
| LLaDA+SWPC-cód-h (**4**) | decomposição | 16,7 | 58,0 | 55,3 | 29,3 | 24,7 | 4,9 |

- **Classe majoritária no teto:** operador 58,7%, 1º componente 6,0%, 2º componente 0%.
- **Composição do teto:** 89 caracteres de 1 nível e 61 de 2+.
- **Referência:** na avaliação feita ao fim do próprio treino, o LLaDA+SWPC acertou 31,3% (94/300) em 300 caracteres de treino. Os 150 do teto são parte desses 300 e dão 26,7% (40/150); os outros 150 dão 36,0% (54/150). O gabarito do LLaDA+SWPC é o da planilha de 17/11.

**Leitura:**
- **Os modelos de 4 épocas memorizam pouco**, então os resultados nos reservados ficam limitados por esse teto.
- **O LLaDA+SWPC-cód-h é o único que acerta caracteres de 2+ níveis** (10 de 61). Em troca, aninha demais: o exato em 1 nível cai de 30% para 10%.
- **O LLaDA+SWPC-cód-txt aprendeu só o formato:** 89% das respostas são válidas, mas o 2º componente fica em ≈1%.

## 4. Itens pedidos pelo monitor

**4a. Tokenização × frequência (acerto do 2º componente):**

| Conjunto | 1 token | 2+ tokens | Razão de chances | Controlada por frequência |
|---|---|---|---|---|
| LLaDA+SWPC, teto | 79,3% | 27,9% | 9,9 (p < 10⁻⁹) | 10,3 |
| LLaDA+SWPC, reservados | 12,8% | 2,5% | 5,7 (p = 0,09) | 6,2 |
| LLaDA+SWPC-cód, teto | 36,1% | 33,3% | 1,1 | 1,1 |

- Os componentes de 2+ tokens são **mais** frequentes (mediana 20 contra 10), então a frequência não explica a diferença.
- No modelo em que cada código é um token só, a diferença some.
- Pelo critério do monitor, a causa é a tokenização. Ressalva: só 24 itens têm 2+ tokens, e o modelo de código treinou 4 épocas.

**4b. Previsão do molde plano (registrada depois dos dados):**
- respostas com 2+ níveis: de 0% para 53,5%;
- exato em 2+ níveis no teto: de 0% para 16,4%.

**4c. Reservados de 2+ níveis cuja parte composta é um caractere de treino** (63 dos 119; LLaDA+SWPC-cód-h, tarefa de expressão):

| Grupo | n | Exato | Op | 1º comp. | 2º comp. |
|---|---|---|---|---|---|
| Parte = caractere de treino | 63 | 3,2 | 68,3 | 54,0 | 3,2 |
| Parte sem caractere | 56 | 3,6 | 60,7 | 48,2 | 7,1 |

- O ganho previsto não aparece.
- O modelo escreve o nome da parte conhecida em só 2 dos 63. Exemplo: em 倡 ele escreve 章 no lugar de 昌.

**4d. Comprimento:** não há corte. A decomposição mais longa tem 73 tokens, e o espaço reservado é de 128 tokens para a decomposição e 96 para o passo a passo.

## 5. Sonda × modelo, item a item (reservados que também estão na sonda)

**LLaDA+SWPC (chinês, 1 tarefa, 10 épocas)**

| Nível | n | Sonda certa → modelo certo | Sonda errada → modelo certo | Razão de chances | p | Controlada |
|---|---|---|---|---|---|---|
| Operador | 298 | 161/195 (82,6%) | 27/103 (26,2%) | 13,3 | <0,001 | — |
| 1º componente | 279 | 68/82 (82,9%) | 67/197 (34,0%) | 9,4 | <0,001 | 8,9 |
| 2º componente | 203 | 2/8 (25,0%) | 21/195 (10,8%) | 2,8 | 0,23 | 3,1 |
| Semântico | 278 | 67/82 (81,7%) | 68/196 (34,7%) | 8,4 | <0,001 | 7,5 |
| Fonético | 181 | 4/9 (44,4%) | 18/172 (10,5%) | 6,8 | 0,014 | 5,5 |

**LLaDA+SWPC-cód-h (códigos, várias tarefas + decomposição, 4 épocas)**

| Nível | n | Sonda certa → modelo certo | Sonda errada → modelo certo | Razão de chances | p | Controlada |
|---|---|---|---|---|---|---|
| Operador | 298 | 166/195 (85,1%) | 21/103 (20,4%) | 22,4 | <0,001 | 3,5 |
| Operador, só op ≠ LR/ | 108 | 4/6 (66,7%) | 21/102 (20,6%) | 7,7 | 0,025 | — |
| 1º componente | 279 | 64/82 (78,0%) | 68/197 (34,5%) | 6,8 | <0,001 | 4,5 |
| 2º componente | 203 | 0/8 | 5/195 (2,6%) | — | 1,0 | — |

- "Controlada" é a razão de chances estratificada pela frequência do componente no treino. No operador, a estratificação é pelo operador do gabarito.
- **A hipótese do monitor se sustenta no 1º componente e no semântico:** onde a sonda acerta, o modelo acerta muito mais, mesmo depois de controlar pela frequência.
- **O operador está inflado pela classe majoritária** (LR/).
- **2º componente e fonético:** a sonda acerta poucos itens (8 e 9), então não dá para concluir nada.
- Vale escrever como associação, não como causa: um modelo, uma semente. O teste de verdade continua sendo um segundo modelo, como o Gemma.

## 6. Protocolo XS-BNF v0.1 (SWPC, conjunto d2)

**Como foi feito:**
- **Conjunto revisado sem alterar nenhum item.** Os gabaritos conferem com a base IDS pública (cjkvi-ids).
- **Vazamento recalculado** com a VF011 e o corpus do LLaDA+SWPC-cód-h. Os itens retirados são os mesmos de 07/12: ficam 13 no T2 e 39 no T3.
- **Respostas reaproveitadas:** as de B0 e do LLaDA+SWPC de 07/12 (2×T4, fp16) foram corrigidas de novo, com resultado idêntico ao de 07/12.
- **Rodada nova:** o LLaDA+SWPC-cód-h rodou numa A100, em bf16.
- **Códigos:** foram traduzidos para componentes pela tabela da VF011 depois da geração. É um desvio do protocolo e precisa ser declarado.

**Tabela oficial (S = estrutura certa):**

| Modelo (**épocas**) | T2 (13) | T3 (39) | T4 (28) | C (28) | J (4) | D |
|---|---|---|---|---|---|---|
| B0 (sem treino) | 0 | 0 | 10 (36%) | 5 | 2 | 13,2% |
| LLaDA+SWPC (**10**) | 0 | 0 | 1 (4%) | 4 | 3 | 0% |
| LLaDA+SWPC-cód-h (**4**) | 0 | 0 | 3 (11%) | 6 | 2 | 1,5% |

McNemar no item inteiro: B0 × LLaDA+SWPC-cód-h 2 contra 2 (p = 1); LLaDA+SWPC × LLaDA+SWPC-cód-h 0 contra 2 (p = 0,5).

**Diagnóstico (não oficial):**

| Modelo | T2/T3 bem formadas | T4: estrutura certa ignorando a barra | Caracteres de treino no protocolo (56), exato |
|---|---|---|---|
| B0 | 0/52 | 10/28 | 0/56 |
| LLaDA+SWPC | 48/52 | 1/28 | 6/56 |
| LLaDA+SWPC-cód-h | 48/52 | **19/28** | 1/56 |

- **O achatamento do LLaDA+SWPC no T4 sumiu.** O LLaDA+SWPC-cód-h expande o molde e troca o X em 26 das 28 respostas. Mas escreve o operador sem a barra (`TB <…>`), forma que nunca aparece no treino, e o protocolo conta isso como erro.
- **B0 no T4:**
  - as 10 estruturas certas são substituições de verdade (森 ×4, 㗊 ×3, A29 ×3);
  - nas outras 18 ele devolve o molde com o X, e elas contam como erradas;
  - o item inteiro, estrutura e nome, só fica certo em 2.
- **T2/T3:** zero nos três modelos. Os itens são quase todos repetições de 2+ níveis (犇, 骉, 朤…), o mesmo zero dos nossos reservados de 2+ níveis.
- **Para o artigo:** a nota oficial não melhora. A recuperação da estrutura no T4 entra só como análise de erros.

## 7. Pendências

- O LLaDA+SWPC-cód-h com **10 épocas** e avaliação a cada época está pronto, mas não rodou: a prioridade foi o protocolo XS-BNF.
- Ficam para depois do prazo:
  - a curva de memorização época a época;
  - os braços em chinês com códigos;
  - um segundo modelo (Gemma);
  - mais sementes.
