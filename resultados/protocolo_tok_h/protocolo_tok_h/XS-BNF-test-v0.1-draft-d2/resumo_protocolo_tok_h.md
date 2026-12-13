## Correção oficial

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


**McNemar B0-llada × llada_cod_tok_h_s0 (oficial)**


**McNemar exato sobre item inteiro certo (todos os campos)**

| Conjunto | n | só B0-llada acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T2 | 13 | 0 | 0 | 1 |
| SWPC T3 | 39 | 0 | 0 | 1 |
| SWPC T4 | 28 | 2 | 2 | 1 |
| Total T2–T5 | 80 | 2 | 2 | 1 |

**McNemar exato sobre S (estrutura)**

| Conjunto | n | só B0-llada acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T2 | 13 | 0 | 0 | 1 |
| SWPC T3 | 39 | 0 | 0 | 1 |
| SWPC T4 | 28 | 10 | 3 | 0.0923 |
| Total T2–T5 | 80 | 10 | 3 | 0.0923 |

**McNemar exato sobre C (caractere ou palavra nomeada)**

| Conjunto | n | só B0-llada acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T4 | 28 | 1 | 2 | 1 |
| Total T2–T5 | 28 | 1 | 2 | 1 |

**McNemar exato sobre J (julgamento)**

| Conjunto | n | só B0-llada acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T2 | 1 | 0 | 0 | 1 (n < 10: sem conclusão) |
| SWPC T3 | 3 | 1 | 1 | 1 (n < 10: sem conclusão) |
| Total T2–T5 | 4 | 1 | 1 | 1 (n < 10: sem conclusão) |


**McNemar llada_A_esp_s0 × llada_cod_tok_h_s0 (oficial)**


**McNemar exato sobre item inteiro certo (todos os campos)**

| Conjunto | n | só llada_A_esp_s0 acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T2 | 13 | 0 | 0 | 1 |
| SWPC T3 | 39 | 0 | 0 | 1 |
| SWPC T4 | 28 | 0 | 2 | 0.5 |
| Total T2–T5 | 80 | 0 | 2 | 0.5 |

**McNemar exato sobre S (estrutura)**

| Conjunto | n | só llada_A_esp_s0 acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T2 | 13 | 0 | 0 | 1 |
| SWPC T3 | 39 | 0 | 0 | 1 |
| SWPC T4 | 28 | 1 | 3 | 0.625 |
| Total T2–T5 | 80 | 1 | 3 | 0.625 |

**McNemar exato sobre C (caractere ou palavra nomeada)**

| Conjunto | n | só llada_A_esp_s0 acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T4 | 28 | 1 | 3 | 0.625 |
| Total T2–T5 | 28 | 1 | 3 | 0.625 |

**McNemar exato sobre J (julgamento)**

| Conjunto | n | só llada_A_esp_s0 acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T2 | 1 | 0 | 0 | 1 (n < 10: sem conclusão) |
| SWPC T3 | 3 | 1 | 0 | 1 (n < 10: sem conclusão) |
| Total T2–T5 | 4 | 1 | 0 | 1 (n < 10: sem conclusão) |


## Correção sensibilidade (macros 喿 e 叕 da VF011 expandidas)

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


**McNemar B0-llada × llada_cod_tok_h_s0 (sensibilidade (macros 喿 e 叕 da VF011 expandidas))**


**McNemar exato sobre item inteiro certo (todos os campos)**

| Conjunto | n | só B0-llada acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T2 | 13 | 0 | 0 | 1 |
| SWPC T3 | 39 | 0 | 0 | 1 |
| SWPC T4 | 28 | 2 | 2 | 1 |
| Total T2–T5 | 80 | 2 | 2 | 1 |

**McNemar exato sobre S (estrutura)**

| Conjunto | n | só B0-llada acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T2 | 13 | 0 | 0 | 1 |
| SWPC T3 | 39 | 0 | 0 | 1 |
| SWPC T4 | 28 | 10 | 3 | 0.0923 |
| Total T2–T5 | 80 | 10 | 3 | 0.0923 |

**McNemar exato sobre C (caractere ou palavra nomeada)**

| Conjunto | n | só B0-llada acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T4 | 28 | 1 | 2 | 1 |
| Total T2–T5 | 28 | 1 | 2 | 1 |

**McNemar exato sobre J (julgamento)**

| Conjunto | n | só B0-llada acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T2 | 1 | 0 | 0 | 1 (n < 10: sem conclusão) |
| SWPC T3 | 3 | 1 | 1 | 1 (n < 10: sem conclusão) |
| Total T2–T5 | 4 | 1 | 1 | 1 (n < 10: sem conclusão) |


**McNemar llada_A_esp_s0 × llada_cod_tok_h_s0 (sensibilidade (macros 喿 e 叕 da VF011 expandidas))**


**McNemar exato sobre item inteiro certo (todos os campos)**

| Conjunto | n | só llada_A_esp_s0 acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T2 | 13 | 0 | 0 | 1 |
| SWPC T3 | 39 | 0 | 0 | 1 |
| SWPC T4 | 28 | 0 | 2 | 0.5 |
| Total T2–T5 | 80 | 0 | 2 | 0.5 |

**McNemar exato sobre S (estrutura)**

| Conjunto | n | só llada_A_esp_s0 acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T2 | 13 | 0 | 0 | 1 |
| SWPC T3 | 39 | 0 | 0 | 1 |
| SWPC T4 | 28 | 1 | 3 | 0.625 |
| Total T2–T5 | 80 | 1 | 3 | 0.625 |

**McNemar exato sobre C (caractere ou palavra nomeada)**

| Conjunto | n | só llada_A_esp_s0 acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T4 | 28 | 1 | 3 | 0.625 |
| Total T2–T5 | 28 | 1 | 3 | 0.625 |

**McNemar exato sobre J (julgamento)**

| Conjunto | n | só llada_A_esp_s0 acerta | só llada_cod_tok_h_s0 acerta | p |
| --- | --- | --- | --- | --- |
| SWPC T2 | 1 | 0 | 0 | 1 (n < 10: sem conclusão) |
| SWPC T3 | 3 | 1 | 0 | 1 (n < 10: sem conclusão) |
| Total T2–T5 | 4 | 1 | 0 | 1 (n < 10: sem conclusão) |


## Respostas (EN-A e ZH de cada item)

| item | formulação | gabarito | tok_h (original) | certo | A_esp (07/12) |
|---|---|---|---|---|---|
| SWPC-T2-A01 (vazado) | EN-A | `呆 = TB/<口,木>` | `呆 = LR/ <[Wd] , LR/ <[Ss] ,[Ss] > >` | 0 | `呆 = LR/ < 口 , 木 >` |
| SWPC-T3-A01 (vazado) | ZH | `呆 = TB/<口,木>` | `呆 = LR/ <[Ss] ,[Ss] >` | 0 | `呆 = TB/ < 口 , 木 >` |
| SWPC-T2-A02 (vazado) | EN-A | `杏 = TB/<木,口>` | `杏 = LR/ <[Ss] , TB/ <[Ss] ,[Ss] > >` | 0 | `杏 = LR/ < 木 , 介 >` |
| SWPC-T3-A02 (vazado) | ZH | `杏 = TB/<木,口>` | `杏 = LR/ <[Ss] , TB/ <[Ss] ,[Ss] > >` | 0 | `杏 = LR/ < 木 , 瓜 >` |
| SWPC-T2-A03 | EN-A | `旮 = TB‡<九,日>` | `旮 = TB/ <[Jj] ,� >` | 0 | `旮 = TB/ < 日 , 良 >` |
| SWPC-T3-A03 | ZH | `旮 = TB‡<九,日>` | `旮 = TB/ <[Jj] ,� >` | 0 | `旮 = TB/ < 日 , 示 >` |
| SWPC-T2-A04 | EN-A | `旯 = TB/<日,九>` | `旯 = TB/ <[Jj] ,� >` | 0 | `旯 = TB/ < 巾 , 日 >` |
| SWPC-T3-A04 | ZH | `旯 = TB/<日,九>` | `旯 = TB/ <[Jj] ,[Yy] >` | 0 | `旯 = TB/ < 曰 , 已 >` |
| SWPC-T2-A05 (vazado) | EN-A | `含 = TB‡<今,口>` | `含 = LR/ <[Kf] ,今 >` | 0 | `含 = TB/ < 口 , 又 >` |
| SWPC-T3-A05 (vazado) | ZH | `含 = TB‡<今,口>` | `含 = LR/ <[Kf] , TB/ <[La] ,[Kf] > >` | 0 | `含 = TB/ < 口 , 函 >` |
| SWPC-T2-A06 (vazado) | EN-A | `吟 = LR/<口,今>` | `吟 = LR/ <[Kf] , TB/ <咏 ,[Wl] > >` | 0 | `吟 = LR/ < 口 , 今 >` |
| SWPC-T3-A06 (vazado) | ZH | `吟 = LR/<口,今>` | `吟 = LR/ <[Kf] , TB/ <咏 ,[Wl] > >` | 0 | `吟 = LR/ < 口 , 今 >` |
| SWPC-T2-A07 (vazado) | EN-A | `加 = LR/<力,口>` | `加 = LR/ <[En] ,[Kf] >` | 1 | `加 = TB/ < 土 , 口 >` |
| SWPC-T3-A07 (vazado) | ZH | `加 = LR/<力,口>` | `加 = DL <[En] ,[Kf] >` | 0 | `加 = TB/ < 十 , 口 >` |
| SWPC-T2-A08 | EN-A | `叻 = LR/<口,力>` | `叻 = LR/ <[Cc] ,[Cc_4] >` | 0 | `叻 = TB/ < 叕 , 又 >` |
| SWPC-T3-A08 | ZH | `叻 = LR/<口,力>` | `叻 = LR/ <[Cc] ,[Cc_4] >` | 0 | `叻 = TB/ < 叕 , 又 >` |
| SWPC-T2-A09 | EN-A | `犇 = TB/<牛,LR/<牛,牛>>` | `犇 = LR/ <[Qt] ,� >` | 0 | `犇 = LR/ < 犭 , 叕 >` |
| SWPC-T3-A09 | ZH | `犇 = TB/<牛,LR/<牛,牛>>` | `犇 = TB/ <[Qt] ,[Cc_4] >` | 0 | `犇 = LR/ < 犭 , 大 >` |
| SWPC-T2-A10 | EN-A | `猋 = TB/<犬,LR/<犬,犬>>` | `猋 = LR/ <[Qt] ,[Yi] >` | 0 | `猋 = LR/ < 犭 , 叕 >` |
| SWPC-T3-A10 | ZH | `猋 = TB/<犬,LR/<犬,犬>>` | `猋 = LR/ <[Qt] ,[Yi] >` | 0 | `猋 = LR/ < 犭 , 叕 >` |
| SWPC-T2-A11 | EN-A | `骉 = TB/<马,LR/<马,马>>` | `骉 = LR/ <[Cg] ,[Aa] >` | 0 | `骉 = LR/ < 马 , 叕 >` |
| SWPC-T3-A11 | ZH | `骉 = TB/<马,LR/<马,马>>` | `骉 = LR/ <[Cg] ,[Aa] >` | 0 | `骉 = LR/ < 马 , 大 >` |
| SWPC-T2-A12 | EN-A | `毳 = TB/<毛,LR/<毛,毛>>` | `毳 = LR/ <[Xf] ,[Cc_4] >` | 0 | `毳 = DL/ < 辶 , 毛 >` |
| SWPC-T3-A12 | ZH | `毳 = TB/<毛,LR/<毛,毛>>` | `毳 = LR/ <[Xf] ,[Cc_4] >` | 0 | `毳 = DL/ < 毛 , 叕 >` |
| SWPC-T2-A13 | EN-A | `皛 = TB/<白,LR/<白,白>>` | `皛 = TB/ <[Jj] ,[Ws] >` | 0 | `皛 = TB/ < 日 , 白 >` |
| SWPC-T3-A13 | ZH | `皛 = TB/<白,LR/<白,白>>` | `皛 = TB/ <[Ee] ,[It] >` | 0 | `皛 = TB/ < 日 , 白 >` |
| SWPC-T2-A14 | EN-A | `掱 = TB/<手,LR/<手,手>>` | `掱 = LR/ <[Rs] ,[Cc_4] >` | 0 | `掱 = LR/ < 扌 , 叕 >` |
| SWPC-T3-A14 | ZH | `掱 = TB/<手,LR/<手,手>>` | `掱 = LR/ <[Rs] ,[Cc_4] >` | 0 | `掱 = LR/ < 扌 , 叕 >` |
| SWPC-T2-A15 | EN-A | `朤 = TB/<LR/<月,月>,LR/<月,月>>` | `朤 = LR/ <[Jj] , TB/ <[Ll] ,[Ee] > >` | 0 | `朤 = TB/ < 日 , 云 >` |
| SWPC-T3-A15 | ZH | `朤 = TB/<LR/<月,月>,LR/<月,月>>` | `朤 = TB/ <[Jj] ,[Ws] >` | 0 | `朤 = LR/ < 月 , 欠 >` |
| SWPC-T2-A16 (vazado) | EN-A | `燚 = TB/<LR/<火,火>,LR/<火,火>>` | `燚 = LR/ <[Oo] , TB/ <[Oo] ,[Oo] > >` | 0 | `燚 = LR/ < 火 , 叕 >` |
| SWPC-T3-A16 (vazado) | ZH | `燚 = TB/<LR/<火,火>,LR/<火,火>>` | `燚 = LR/ <[Oo] , TB/ <[Oo] ,[Oo] > >` | 0 | `燚 = LR/ < 火 , 亏 >` |
| SWPC-T2-A17 (vazado) | EN-A | `叕 = TB/<LR/<又,又>,LR/<又,又>>` | `叕 = LR/ <[Cc] ,[Cc] >` | 0 | `叕 = LR/ < 又 , 又 >` |
| SWPC-T3-A17 (vazado) | ZH | `叕 = TB/<LR/<又,又>,LR/<又,又>>` | `叕 = LR/ <[Cc] ,[Cc] >` | 0 | `叕 = LR/ < 又 , 又 >` |
| SWPC-T2-A18 | EN-A | `璪 = LR/<王,TB/<TB/<口,LR/<口,口>>,木>>` | `璪 = LR/ <[Gp] , TB/ <[Gp] ,[Yi] > >` | 0 | `璪 = LR/ < 王 , 叕 >` |
| SWPC-T3-A18 | ZH | `璪 = LR/<王,TB/<TB/<口,LR/<口,口>>,木>>` | `璪 = LR/ <[Gp] , TB/ <[Gp] ,[Yi] > >` | 0 | `璪 = LR/ < 王 , 叕 >` |
| SWPC-T2-A19 | EN-A | `缲 = LR/<纟,TB/<TB/<口,LR/<口,口>>,木>>` | `缲 = LR/ <[Xf] , TB/ <[Cc_4] ,[Cc_4] > >` | 0 | `缲 = LR/ < 纟 , 叕 >` |
| SWPC-T3-A19 | ZH | `缲 = LR/<纟,TB/<TB/<口,LR/<口,口>>,木>>` | `缲 = LR/ <[Xf] , TB/ <[Cc_4] ,[Cc_4] > >` | 0 | `缲 = LR/ < 纟 , 叕 >` |
| SWPC-T2-A20 (vazado) | EN-A | `惙 = LR/<忄,TB/<LR/<又,又>,LR/<又,又>>>` | `惙 = DT <� ,[Cc_4] >` | 0 | `惙 = LR/ < 忄 , 又 >` |
| SWPC-T3-A20 (vazado) | ZH | `惙 = LR/<忄,TB/<LR/<又,又>,LR/<又,又>>>` | `惙 = LR/ <[Nj] ,[Cc_4] >` | 0 | `惙 = LR/ < 忄 , 大 >` |
| SWPC-T2-A21 (vazado) | EN-A | `啄 = LR/<口,豕>` | `啄 = LR/ <[Kf] ,啄 >` | 0 | `啄 = LR/ < 口 , 交 >` |
| SWPC-T3-A21 (vazado) | ZH | `啄 = LR/<口,豕>` | `啄 = LR/ <[Kf] , DB <[Qr] ,[Ws] > >` | 0 | `啄 = LR/ < 口 , 交 >` |
| SWPC-T2-A22 (vazado) | EN-A | `藻 = TB/<艹,LR/<氵,TB/<TB/<口,LR/<口,口>>,木>>>` | `藻 = TB/ <[As] , LR/ <[If] ,[Ku] > >` | 0 | `藻 = TB/ < 艹 , 少 >` |
| SWPC-T3-A22 (vazado) | ZH | `藻 = TB/<艹,LR/<氵,TB/<TB/<口,LR/<口,口>>,木>>>` | `藻 = TB/ <[As] , LR/ <[If] ,[Ku] > >` | 0 | `藻 = TB/ < 艹 , 少 >` |
| SWPC-T4-A23 | EN-A | `森 = TB/<木,LR/<木,木>>` | `? = LR/ <[Ss] ,[Ss] >` | 0 | `禾 = TB/ < 木 , 田 >` |
| SWPC-T4-A23 | ZH | `森 = TB/<木,LR/<木,木>>` | `? = TB <[Ss] , LR <[Ss] ,[Ss] >` | 0 | `森 = TB/ < 木 , 目 >` |
| SWPC-T4-A24 | EN-A | `㗊 = TB/<LR/<口,口>,LR/<口,口>>` | `? = ?` | 0 | `? = TB/ < 口 , 口 >` |
| SWPC-T4-A24 | ZH | `㗊 = TB/<LR/<口,口>,LR/<口,口>>` | `? = ?` | 0 | `? = TB/ < 口 , 口 >` |
| SWPC-T4-A25 | EN-A | `畾 = TB/<田,LR/<田,田>>` | `? = TB <[Ll] , LR <[Ll] ,[Ll] > >` | 0 | `曰 = TB/ < 田 , 田 >` |
| SWPC-T4-A25 | ZH | `畾 = TB/<田,LR/<田,田>>` | `畴 = TB <[Ll] , LR/ <[Ll] ,[Ll] > >` | 0 | `日 = TB/ < 田 , 田 >` |
| SWPC-T4-A26 | EN-A | `晶 = TB/<日,LR/<日,日>>` | `? = TB <[Jj] , LR <[Jj] ,[Jj] > >` | 0 | `曰 = TB/ < 日 , 日 >` |
| SWPC-T4-A26 | ZH | `晶 = TB/<日,LR/<日,日>>` | `? = TB <[Jj] , LR <[Jj] ,[Jj] > >` | 0 | `旦 = TB/ < 日 , 十 >` |
| SWPC-T4-A27 | EN-A | `垚 = TB/<土,LR/<土,土>>` | `? = TB <[Ff] , LR <[Ff] ,[Ff] > >` | 0 | `旦 = TB/ < 土 , LR/ < 土 , 土 > >` |
| SWPC-T4-A27 | ZH | `垚 = TB/<土,LR/<土,土>>` | `? = TB <[Ff] , LR <[Ff] ,[Ff] > >` | 0 | `旦 = TB/ < 土 , 土 >` |
| SWPC-T4-A28 | EN-A | `? = TB‡<LR/<口,口>,口>` | `? = TB‡ < LR/ <[Kf] ,[Kf] > ,[Kf] >` | 1 | `? = TB‡ < 口 , 口 >` |
| SWPC-T4-A28 | ZH | `? = TB‡<LR/<口,口>,口>` | `? = TB‡ < LR <[Kf] ,[Kf] > ,[Kf] >` | 0 | `? = TB‡ < 口 , 口 >` |
| SWPC-T4-A29 | EN-A | `? = LR‡<田,田>` | `町 = LR/ <[Ll] ,[Ll] >` | 0 | `曰 = TB/ < 田 , 田 >` |
| SWPC-T4-A29 | ZH | `? = LR‡<田,田>` | `? = LR/ <[Ll] ,[Ll] >` | 0 | `日 = TB/ < 田 , 田 >` |
| SWPC-T2-A30 (vazado) | EN-A | `判断: VALID; 修正: -` | `判断: VALID ⏎ 修正: TB <[Ss] ,[Jj] >` | 0 | `判断: INVALID` |
| SWPC-T3-A30 (vazado) | ZH | `判断: VALID; 修正: -` | `判断: VALID ⏎ 修正: TB/ <[Ss] ,[Jj] >` | 0 | `INVALID` |
| SWPC-T2-A31 (vazado) | EN-A | `判断: INVALID; 修正: TB/<木,日>` | `判断: VALID ⏎ 修正: TB/ <[Jj] ,[Ss] >` | 0 | `判断: INVALID` |
| SWPC-T3-A31 (vazado) | ZH | `判断: INVALID; 修正: TB/<木,日>` | `判断: VALID; 修正: TB/ <[Jj] ,[Ss] >` | 0 | `INVALID` |
| SWPC-T2-A32 (vazado) | EN-A | `判断: INVALID; 修正: LR‡<TB/<立,口>,阝>` | `判断: VALID ⏎ 修正: LR <[Bf] , TB/ <[Uu] ,[Kf] > >` | 0 | `判断: INVALID` |
| SWPC-T3-A32 (vazado) | ZH | `判断: INVALID; 修正: LR‡<TB/<立,口>,阝>` | `判断: VALID ⏎ 修正: LR/ <[Bf] , TB/ <[Uu] ,[Kf] > >` | 0 | `判断: INVALID` |
| SWPC-T2-A33 (vazado) | EN-A | `判断: VALID; 修正: -` | `判断: VALID ⏎ 修正: -` | 1 | `判断: INVALID` |
| SWPC-T3-A33 (vazado) | ZH | `判断: VALID; 修正: -` | `判断: VALID; 修正: LR <[Kf] ,[Wl] >` | 0 | `INVALID` |
| SWPC-T2-A34 | EN-A | `判断: INVALID; 修正: TB/<犬,LR/<犬,犬>>` | `判断: INVALID; 修正: -` | 0 | `判断: INVALID` |
| SWPC-T3-A34 | ZH | `判断: INVALID; 修正: TB/<犬,LR/<犬,犬>>` | `判断: VALID; 修正: -` | 0 | `INVALID` |