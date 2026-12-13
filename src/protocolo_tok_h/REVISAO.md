# Revisão do conjunto de teste do protocolo para o adaptador tok_h (VF011)

Conjunto: `swpc_XS-BNF-test-v0.1-draft-d2.jsonl` (34 itens-base × 4 formulações = 136; T2 = EN-A, T3 = EN-B/ZH/PT, T4 = modelos).
O conjunto não foi alterado: gabaritos, prompts e corretor são os mesmos da rodada de 07/12. Mudou só o que é preciso
para corrigir um modelo que escreve as folhas em código.

## 1. Gabaritos conferidos contra a base IDS pública (cjkvi-ids)
Todos os 32 gabaritos com caractere concordam com a decomposição IDS do caractere (orientação e partes):
- 朤 ⿱朋朋 e 燚 ⿱炏炏: TB de dois LR;
- 骉 ⿱马⿰马马; 畾 ⿱田⿰田田; 垚 ⿱土𪢴;
- 啄 ⿰口豖/豕;
- 部 ⿰咅阝.

A28 (⿱吅口) e A29 (⿰田田) não existem na base IDS, então o gabarito "?" se mantém. Para 畕 a IDS dá ⿱田田, como
diz o gold_changes.md.

## 2. Vazamento recalculado com o treino do tok_h
- **Bases:** planilha de 17/11 + VF011.
- **Treino:** A/A_esp + corpus tok_h com 10 épocas (93.249 exemplos, 3.559 caracteres).

O resultado é idêntico ao de 07/12:
- **T2:** saem 14 itens, ficam 13.
- **T3:** saem 42 itens, ficam 39.
- **T4:** 12 itens são marcados (no T4, marcar não tira o item da tabela).

Os 13 itens-base que ficam no T2/T3 estão fora da VF011 e fora de todo treino: 旮 旯 叻 犇 猋 骉 毳 皛 掱 朤 璪 缲 (parse) e a validação de 猋 (A34).
Nenhum item do protocolo está entre os 312 reservados da nossa avaliação. Como os itens são os mesmos, as linhas B0 e
llada_A_esp_s0 de 07/12 continuam pareáveis com o tok_h: são recorrigidas sem gerar de novo, e a recorreção reproduz
item a item a correção de 07/12.

## 3. Folhas em código
O tok_h escreve as folhas como tokens novos (`TB/ < [Rl] , LR/ < [Rl] , [Rl] > >`). Por isso a correção muda em dois pontos:
- **A resposta crua fica guardada** em `raw_output_original`.
- **O corretor lê a versão sem colchetes** (`Rl`) e traduz cada código pela tabela da VF011 (`code_table_vf011.tsv`,
  668 códigos). A tabela antiga do pacote não serve: tem 666 códigos, e 4 deles mudaram de parte na VF011 (Tp, Tz, Ox, Ju);
  os sufixos ↑ ↓ _4 também faltam nela.

Verificação: escrevendo os 136 gabaritos em código como o tok_h escreveria, os 136 dão certo; com a tabela VF011, as
respostas de B0 e A_esp mantêm exatamente as notas de 07/12.

O prompt de sistema diz que as folhas são caracteres de componente. O tok_h nunca viu essa instrução e responde em código.
A tradução código → componente é feita por tabela, depois da geração. É um desvio do protocolo e precisa ser declarado.

## 4. Convenções da VF011 que divergem do gabarito (dois resultados: oficial e sensibilidade)
| Item | Gabarito | VF011 | No T2/T3? |
|---|---|---|---|
| A05 含 | TB‡<今,口> (regra do radical) | TB/<今,口> | não (vazado) |
| A20 惙 | LR/<忄,叕 expandido> | LR/<忄,叕> (macro Cc_4) | não (vazado) |
| A22 藻 | TB/<艹,LR/<氵,喿 expandido>> | TB/<艹,LR/<氵,喿>> (喿 = código Ku) | não (vazado) |
| A18 璪, A19 缲 | 喿 expandido | 喿 como folha (Ku), se o modelo seguir a VF011 | **sim** |

O corretor oficial (`equivalences.yaml` vazio) conta `LR/<王,喿>` como erro em 璪 e 缲. O notebook corrige duas vezes:
- com o arquivo oficial;
- com `equivalences_vf011.yaml`, que expande 喿 e 叕 (análise de sensibilidade, não decisão do professor).

## 5. O que não muda
- **Geração:** tela de 512 tokens, blocos de 32, temperatura 0, semente 0.
- **SWWC fica de fora:** o tok_h é um modelo de caracteres, e o protocolo pede cada adaptador só no conjunto em que foi treinado.
