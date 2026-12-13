# Estrutura de caracteres chineses (SWPC-BNF) num modelo de difusão: LLaDA-8B-Instruct

Projeto do grupo Diffusion (UnB). A pergunta é se o LLaDA-8B-Instruct aprende a decompor caracteres chineses na gramática
SWPC-BNF (operador de disposição + componentes, com o papel semântico/fonético marcado por `/` ou `‡`) e por que o acerto
fora do treino é baixo.

**Hipótese central:** o que o modelo ajustado acerta num caractere novo já está, em boa parte, na embedding de entrada desse
caractere. Uma sonda linear na embedding prevê, item a item, onde o ajuste fino acerta (1º componente e componente
semântico, mesmo controlando a frequência). A forma do caractere (em especial o 2º componente, quase sempre o fonético)
não está na embedding.

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `notebooks/` | os notebooks que rodaram no Colab (L4/A100) e no Kaggle, em ordem |
| `src/` | o código e os dados que cada notebook usa (o conteúdo dos zips, descompactado) |
| `src/*/gerador/` | os scripts que geraram os notebooks e os dados (referência; os caminhos internos são os do ambiente onde foram escritos) |
| `dados/` | planilhas de origem (SWPC 17/11, VF011, SWWC) e a lista dos 312 caracteres reservados |
| `resultados/` | as saídas de cada rodada (respostas, resumos, logs) |
| `analises/` | scripts que calculam, a partir de `resultados/`, os números do relatório e do artigo |
| `docs/` | relatório de 12/12 e análises |

## Notebooks, código e resultados

| Notebook | Código e dados | Resultados | O que mede |
|---|---|---|---|
| `01_sonda_papeis` | `src/sonda_papeis` | `resultados/sonda_papeis_llada` | sonda linear na embedding de entrada do LLaDA: operador, 1º/2º componente, componente semântico e fonético, nos 312 reservados (treinada só fora deles) |
| `02_sonda_modelos` | `src/sonda_modelos`, `src/sonda_papeis` | `resultados/sonda_papeis_modelos` | a mesma sonda em outros modelos, para comparação |
| `03_treino_swpc_swwc` | `src/treino_swpc_swwc` | `resultados/treino_swpc_10ep`, `resultados/treino_swwc` | ajuste fino LoRA do LLaDA no SWPC (10 épocas) e no SWWC; avaliação gulosa nos reservados e em 300 caracteres de treino |
| `04_diagnostico` | `src/diagnostico` | `resultados/diagnostico` | sonda no glifo, acerto por família, "sabe, mas não gera", notação × gabarito |
| `05_codigos` | `src/codigos` | `resultados/codigos_4ep` | braços com códigos de componente como tokens novos (cód, cód-txt, cód-h), 4 épocas |
| `06_protocolo_xsbnf_0712` | `src/protocolo_xsbnf_0712`, `src/xsbnf` | `resultados/protocolo_xsbnf_0712` | protocolo XS-BNF v0.1 (d2): B0 sem treino e LLaDA+SWPC |
| `07_protocolo_tok_h` | `src/protocolo_tok_h` | `resultados/protocolo_tok_h` | o mesmo protocolo com o LLaDA+SWPC-cód-h (revisão do conjunto em `src/protocolo_tok_h/REVISAO.md`) |

Cada notebook espera o zip correspondente (os zips prontos para o Colab/Kaggle estão nos anexos da Release).

## Análises

Rodam só em CPU, a partir da raiz do repositório:

```bash
pip install -r requirements.txt
python analises/sonda_x_ajuste_item_a_item.py        # sonda × ajuste, item a item (relatório, seção 5)
python analises/tokenizacao_x_frequencia.py          # tokenização × frequência do componente (4a)
python analises/parte_composta_de_treino.py          # parte composta = caractere de treino (4c)
python analises/operador_validas_e_profundidade.py   # operador só entre as válidas, profundidade 2×2, IC do 4a
python analises/tokenizador/baixar.py                # ~2 GB: tokenizer, wte, ff_out e ln_f do LLaDA (só o necessário)
python analises/tokenizador/analise.py               # caractere → token → embedding e a volta
```

`tokenizacao_x_frequencia.py` baixa o tokenizador do LLaDA do Hugging Face.

## O que não está aqui

- **Pesos do LLaDA e adaptadores LoRA.** O modelo base é `GSAI-ML/LLaDA-8B-Instruct`. Os adaptadores podem ser publicados à parte, por exemplo no Hugging Face Hub.
- **`ids.txt` (CJKVI IDS) e a fonte Noto Sans SC** usados pelo diagnóstico: estão no zip da Release; fontes originais em https://github.com/cjkvi/cjkvi-ids e https://fonts.google.com/noto/specimen/Noto+Sans+SC.
- **Resultados do Dream**, fora do artigo.
- **Ambiente:** Colab com GPU L4 ou A100 (bf16); a sonda e as análises rodam em CPU.
