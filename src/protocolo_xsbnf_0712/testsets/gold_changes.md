# Mudanças no gabarito em relação ao rascunho (XS-BNF-test-v0.1-draft-d2)

| Item | Caractere/palavra | Rascunho | Usado | Motivo |
| --- | --- | --- | --- | --- |
| A23–A29 | (prompts do T4) | Format: 汉字 = SWPC-BNF expression / character = formula / caractere = expressão | o próprio caractere, depois ' = ', depois a expressão (? no lugar do caractere se não existir) | Versão d2. Na d1, os dois modelos copiavam a palavra genérica do formato como se fosse o nome (汉字 = …, character = …, 字 = …), e o C media o prompt, não o modelo. Só estes prompts mudaram; os gabaritos e os outros itens são idênticos aos da d1. |
| A05 | 含 | TB‡<今,口> | TB‡<今,口> (mantido) | A base tem TB/<今,口>, o que contraria a regra '/ = radical primeiro, ‡ = radical segundo' (o radical 口 está embaixo). Vale a regra; a linha da base deve ser revista. |
| A15 | 朤 | LR/<TB/<月,月>,TB/<月,月>> | TB/<LR/<月,月>,LR/<月,月>> | IDS ⿱朋朋 (dois 朋 empilhados) e a convenção da base para 2×2 (燚, 㗊, 叕 = TB de dois LR). |
| A16 | 燚 | LR/<TB/<火,火>,TB/<火,火>> | TB/<LR/<火,火>,LR/<火,火>> | Base (e IDS ⿱炏炏). |
| A18 | 璪 | LR/<王,TB/<TB/<口,LR/<口,口>>,木>> | igual (forma expandida) | A base trata 喿 como componente primitivo (código Ku); a forma LR/<王,喿> só será aceita se entrar no equivalences.yaml. O mesmo vale para A19 缲 e A22 藻 (base: TB/<艹,LR/<氵,喿>>). |
| A20 | 惙 | LR/<忄,TB/<LR/<又,又>,LR/<又,又>>> | igual | Base LR/<忄,叕> com a macro 叕 (Cc_4) expandida. |
| A21 | 啄 | LR/<口,TB/<LR/<又,又>,LR/<又,又>>> | LR/<口,豕> | Erro no rascunho: 叕 é o componente de 啜, não de 啄 (IDS ⿰口豖; base LR/<口,豕>). Vale a base. Com isso o item deixa de testar recursão; se o professor quiser manter o grupo A3 com quatro itens recursivos, 啜 seria o candidato, mas está na base SWPC. |
| A27 | X=土 | 垙 = TB/<土,LR/<土,土>> | 垚 = TB/<土,LR/<土,土>> | Erro no rascunho: 垙 é ⿰土光; três 土 em triângulo é 垚 (IDS ⿱土𪢴, 𪢴 = ⿰土土). |
| A29 | X=田 | ? = LR‡<田,田> | igual | Mantido. Observação: 畕 (U+7555) existe, mas é ⿱田田 (vertical), então não responde ao modelo LR. |
| B18 | 老师们 | SUF/<PRE/<老,师>,们> | SUF/<SUF/<老,师>,们> | Base: 老师 = SUF/<老,师>. |
| B24 | 马上 | LEX | LEX[MH-LOC/<马,上>] | Base: 马上 = LEX[MH-LOC/<马,上>]. A resposta do item (NO) não muda. |
| B36 | 工程师 | exemplo SUF/<CO/<工,程>,师> | igual | Mantido como no rascunho, mas a base tem 工程师 = SUF/<工程,师> (sem CO interno): vale confirmar com o professor. |
