# Protocolo XS-BNF v0.1 — conjuntos de teste, corretor e verificação de vazamento

Versão dos testes: `XS-BNF-test-v0.1-draft-d2` (o rascunho dos apêndices A e B, com o gabarito revisado).
A d2 difere da d1 só nos prompts do T4 (A23–A29): na d1 o formato tinha uma palavra genérica no lugar do caractere ("汉字 = …", "character = …"), e os modelos a copiavam como se fosse o nome.
Hashes em `testsets/MANIFEST.json`; cada mudança em relação ao rascunho, com o motivo, em `testsets/gold_changes.md`.

## Arquivos

| Arquivo | O que é |
| --- | --- |
| `testsets/swpc_….jsonl`, `testsets/swwc_….jsonl` | Os itens: prompt de sistema, prompt, formulação (EN-A, EN-B, ZH, PT), conjunto (T2 a T5) e gabarito |
| `testsets/swpc_code_table.tsv` | Tabela código SWPC → componente (para respostas com códigos nas folhas) |
| `testsets/vazamento_bases.md` | Vazamento contra as duas bases (o do grupo, com os dados do SFT, sai no notebook do Kaggle) |
| `xsbnf_score.py` | O corretor: `score`, `compare` (McNemar) e `report` (tabela principal) |
| `xsbnf_expr.py` | Normalização, gramática e extração das respostas (usado pelo corretor) |
| `build_testsets.py` | Gera os conjuntos de teste a partir do rascunho revisado |
| `leakage_check.py` | Verificação de vazamento (seção 2): exato, sobreposição de 13 tokens no prompt, família |
| `equivalences.yaml` | Vazio: espaço para as equivalências que o professor decidir (macro × expandida, pares) |

Requisitos: Python 3 e `openpyxl` (para ler as planilhas); `pyyaml` para ler o `equivalences.yaml`.

## Decisões usadas no gabarito

1. Orientação SWPC: `/` = radical no primeiro argumento, `‡` = radical no segundo.
2. Quando o rascunho tem um erro, vale a base (SWPC de 17/11 corrigida; SWWC 3000 v2.2 de 18/11).
3. Macros na forma expandida (叕, 喿).
4. Caracteres fora das bases (OOV) ficam: são intencionais.
5. Nenhuma equivalência além da normalização, até existir o `equivalences.yaml` do professor.

Itens: T2 = formulação EN-A dos itens de análise, validade, decodificação e modelo; T3 = os mesmos itens nas
formulações EN-B, ZH e PT; T4 = síntese e abstenção (A23–A29); T5 = contexto (B38–B42), nas quatro formulações.
O T1 (testes do professor, dentro da distribuição) fica de fora até haver gabarito oficial dos testes SWPC 02 e SWWC v03.

## Formato das respostas pedido nos prompts

| Tarefa | Linha esperada |
| --- | --- |
| Análise, síntese, modelo, contexto | `X = expressão` (`? = expressão` quando o caractere não existe) |
| Validade | `判断: VALID` ou `判断: INVALID; 修正: expressão corrigida` (`修正: -` quando é válida) |
| Mesmo operador (SWWC) | `A = expressão; B = expressão; 判断: YES` ou `NO` |
| Decodificação (SWWC) | `词语: palavra` |

O corretor usa só o texto depois de `</think>`, pega a primeira linha no formato e normaliza (NFC, largura total → meia
largura, sem espaços, `( )` → `< >`). Nada é corrigido à mão.

- **F** exige uma expressão com operador quando o gabarito é composto (uma palavra solta como `TB` ou `formula` não conta).
- **D** marca laços, o limite de tokens, a cópia do exemplo do prompt (B36, B37) e a devolução do modelo de síntese sem substituir o X (T4).
- `compare` faz o McNemar exato sobre o item inteiro e também sobre S, C e J separados.
- Métrica secundária (seção 4, fora da tabela principal): distância de edição de árvore normalizada até o gabarito.

## Uso

```
python xsbnf_score.py score --testset testsets/swpc_*.jsonl --preds previsoes.jsonl --out resultados/B0 \
    --leakage vazamento.json --equivalences equivalences.yaml --code-table testsets/swpc_code_table.tsv \
    --model B0 --mode no_think --seed 0 --temperature 0
python xsbnf_score.py compare resultados/B0/predictions.jsonl resultados/SFT-1/predictions.jsonl
python xsbnf_score.py report --testset testsets/swpc_*.jsonl --leakage vazamento.json --scores resultados/*/scores.json
```

Previsões de entrada (uma linha por item e formulação):
`{"item_id": "SWPC-T2-A01", "phrasing": "EN-A", "raw_output": "...", "model": "B0", "mode": "no_think", "seed": 0, "n_tokens": 12, "hit_limit": false}`

Saídas por modelo e modo (seção 7): `predictions.jsonl` (com S, C, J, F, D e `correct` por item) e `scores.json`
(tabela principal com Wilson 95%, recortes por conjunto, formulação, grupo e tarefa, bootstrap do total e o vazamento).
Os itens do T2/T3 que aparecem nos dados de treino saem da tabela principal e são contados à parte.
