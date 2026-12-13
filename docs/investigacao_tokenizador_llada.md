# Investigação breve: caractere → token → embedding no LLaDA-8B-Instruct (e a volta)

Dados: 3.212 caracteres compostos do dataset de 17/11 (312 reservados), 588 folhas distintas. Modelo: tokenizador, matriz de entrada `wte` e matriz de saída `ff_out` do LLaDA-8B-Instruct (as duas são separadas, sem pesos compartilhados). Só CPU. Script: `tokinv/analise.py`; números em `tokinv/resultado.json`.

## Resumo

- **O composto chega ao modelo como um identificador opaco.** A embedding carrega o significado, não a forma.
- **O componente semântico aparece um pouco, porque acompanha o significado. O fonético praticamente não aparece.**
- **Não há caminho direto de volta** da embedding do caractere para os tokens dos seus componentes.
- **O tokenizador piora o 2º componente quando ele é dividido em bytes:** no teto, o acerto cai de 79% para 27%.

## 1. Ida: caractere → token

| Conjunto | n | 1 token | Várias peças (bytes UTF-8) |
|---|---|---|---|
| Compostos do treino | 2.900 | 94,2% | 5,8% |
| Compostos reservados | 312 | 95,5% | 4,5% |
| Folhas (componentes) | 588 | 76,2% | 23,8% |
| Componentes semânticos | 257 | 67,7% | 32,3% |
| Componentes fonéticos | 501 | 83,2% | 16,8% |

- **Componentes raros são divididos em bytes**, em especial radicais e formas de extensão (ex.: 艹 vira 2 peças; ⺌, ⺮ e 㐌 viram 3).
- **As peças são bytes UTF-8.** O prefixo comum indica o bloco Unicode, não a forma: ⺌ e ⺮ têm o mesmo prefixo, e 㐌, 㐫, 㐬 e 㐱 também.
- **No prompt**, o caractere vira o mesmo token que isolado em 3.212 de 3.212 casos (`「` e `」` ficam separados).
- **Na resposta com espaços** (`X = LR/ < a , b >`, formato do LLaDA+SWPC), 42% das folhas viram outro token, `ĠX` (espaço + caractere). Isso não é um problema: `ĠX` e `X` são próximos (cosseno 0,43 contra 0,03 ao acaso), e `X` é o vizinho mais próximo de `ĠX` em 100% dos casos.
- **No formato compacto** (`LR/<a,b>`), a vírgula se funde com o 2º componente em 118 de 588 folhas (`,共` vira um token).
- **Tamanho:** a expressão ocupa em mediana 7 tokens no formato compacto e 13 com espaços. As duas cabem na janela de 64.

## 2. Token → embedding

**Cosseno entre o composto e seus componentes** (contra um caractere aleatório; AUC 0,5 = acaso):

| Par | Cosseno | Aleatório | AUC |
|---|---|---|---|
| Composto – 1º componente | 0,053 | 0,045 | 0,54 |
| Composto – 2º componente | 0,048 | 0,042 | 0,52 |
| Composto – semântico | 0,055 | 0,040 | 0,58 |
| Composto – fonético | 0,048 | 0,040 | 0,54 |
| Mesma sílaba, sem componente comum | 0,059 | 0,044 | 0,59 |

**10 vizinhos mais próximos de cada composto:**

| Vizinho tem… | Embedding | Aleatório |
|---|---|---|
| algum componente em comum | 17,5% | 4,9% |
| o mesmo semântico | 11,7% | 2,2% |
| o mesmo fonético | 0,8% | 0,1% |
| a mesma sílaba | 3,1% | 0,4% |

- **Exemplos de vizinhos:**
  - 河 → 桥海沟江树村街湖庙洞
  - 妈 → 爹爸姨孩嫂姐姑婶舅帅
  - 想 → 找说写话问像叹烧动会
  - 唱 → 骂颂诵棋挂抢奏戏…
- **O que os vizinhos mostram:** são vizinhos de sentido (água, família, verbos de fala). O semântico aparece por tabela, e o fonético (青 em 清, 晴, 请) quase nunca.
- **Bate com a sonda por papel** (`sonda/v2res/llada-8b/sonda_papeis.json`):
  - semântico 29,5% contra 6,5% da classe majoritária;
  - fonético 5,0% contra 1,7%;
  - 2º componente 3,9%.
- **Os reservados não são tokens mal treinados.** A norma da embedding acompanha a frequência (ρ = −0,87 com o id), mas a mediana é igual em treino e reservados (8,72 e 8,68).

## 3. Volta: embedding → `ff_out` → token

| Teste | Resultado |
|---|---|
| A embedding de entrada de um caractere, passada pela matriz de saída, devolve o próprio caractere? | top-1 em 0,1%; posição mediana 21.328 de 126.464 |
| …devolve os componentes dele? | posição mediana ≈ 53–58 mil (o acaso é ≈ 63 mil); top-100 em ≤ 0,5% |
| Os 10 vizinhos na entrada e na saída coincidem? | 12,7% |
| A soma das embeddings dos dois componentes aponta para o composto? | posição mediana 683 de 3.030 (acaso 1.515); top-1 em 1%, top-10 em 4,9% |

- **Entrada e saída são espaços diferentes.** Para escrever `共` depois de ler `丛`, o modelo precisa computar o componente nas camadas internas; a consulta à tabela não ajuda.
- **A composição pela soma é fraca.** Ela leva o vetor para a região certa, mas só raramente acerta o caractere.

## 4. Ligação com o modelo ajustado (LLaDA+SWPC, 10 épocas)

**Acerto do 2º componente conforme a tokenização dele:**

| 2º componente | Reservados | Teto |
|---|---|---|
| 1 token (X ou ĠX) | 22/172 = 12,8% | 119/150 = 79,3% |
| Várias peças | 1/40 = 2,5% | 12/45 = 26,7% |
| Fisher | p = 0,09 | p < 10⁻⁹ |

- **Componentes divididos em bytes quase não saem certos, nem no treino.** Mesmo depois de 10 épocas, o modelo não memoriza bem a sequência de bytes certa.
- **A frequência do token não explica os erros:**
  - acerto do 2º componente por tercil do id: frequente 10,3%, médio 10,3%, raro 17,9%;
  - nos erros, o componente previsto é mais frequente que o certo em 51,7%, que é praticamente meio a meio;
  - o previsto e o certo não se parecem na embedding (cosseno 0,035), então os erros não são "quase acertos".

## Leitura

1. **O gargalo está no tipo de informação que o token carrega.** O token do composto é um identificador de sentido. A forma (onde está o fonético, o 2º componente) não está na embedding. A sonda no glifo do diagnóstico anterior lê o 2º componente em 43%; a sonda na embedding, em 3,9%.
2. **Fora do treino, o modelo só acerta o 2º componente por família:** séries com o mesmo componente vistas no ajuste (diagnóstico anterior, teste 2). Isso explica o bom teto e os reservados ruins.
3. **O tokenizador acrescenta uma perda menor e localizada:** cerca de 1 em cada 4 componentes é dividido em bytes sem relação com a forma, e esses quase nunca saem certos.
4. **Ressalva:** os testes olham só a entrada (camada 0) e a saída. O que as camadas internas computam está na sonda por camada (`sonda_camadas.py`), não aqui.
