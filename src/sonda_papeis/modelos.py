"""Lista de modelos: os que o monitor comparou (mesmos nomes da tabela dele) e os de difusão.
nome: (repositório, caminho do tokenizer.json no repositório ou None, repositório alternativo sem licença a aceitar ou None,
       nome do tensor de embedding quando a detecção automática não acha)"""
MODELOS = {
    # difusão
    "llada-8b-instruct": ("GSAI-ML/LLaDA-8B-Instruct", None, None, None),
    "dream-7b-instruct": ("Dream-org/Dream-v0-Instruct-7B", None, None, None),
    "llada-moe-7b-a1b": ("inclusionAI/LLaDA-MoE-7B-A1B-Instruct", None, None, None),
    "llada2.0-mini": ("inclusionAI/LLaDA2.0-mini-preview", None, None, None),
    # autorregressivos grandes
    "inkling-2-mini": ("thinkingmachines/Inkling-2-Mini", None, None, "model.llm.embed.weight"),
    "gemma-4-31b": ("google/gemma-4-31B", None, None, None),
    "qwen4-35b-a3b": ("Qwen/Qwen4-35B-A3B", "tokenizer-compat/tokenizer.json", None, None),
    "gemma-4-26b-a4b": ("google/gemma-4-26B-A4B", None, None, None),
    "qwen3.8-27b": ("Qwen/Qwen3.8-27B", None, None, None),
    "mistral-7b-instruct-v0.3": ("mistralai/Mistral-7B-Instruct-v0.3", None, None, None),
    "llama-3-8b": ("meta-llama/Meta-Llama-3-8B", None, "unsloth/llama-3-8b", None),
    # pequenos
    "gemma-4-e4b": ("google/gemma-4-E4B", None, None, None),
    "gemma-4-e2b-it": ("google/gemma-4-E2B-it", None, None, None),
    "minerU2.5-1.2b": ("opendatalab/MinerU2.5-2509-1.2B", None, None, None),
    "llama-3.2-1b-instruct": ("meta-llama/Llama-3.2-1B-Instruct", None, "unsloth/Llama-3.2-1B-Instruct", None),
    "tucano-630m": ("TucanoBR/Tucano-630m", None, None, None),
    "tucano-160m": ("TucanoBR/Tucano-160m", None, None, None),
    "teenytinyllama-160m": ("nicholasKluge/TeenyTinyLlama-160m", None, None, None),
    "bart-large-cnn": ("facebook/bart-large-cnn", None, None, None),
    # codificadores e modelos de embedding de frases
    "embeddinggemma": ("google/embeddinggemma-300m", None, "unsloth/embeddinggemma-300m", None),
    "bert-base-chinese": ("google-bert/bert-base-chinese", None, None, None),
    "bert-base-multilingual-cased": ("google-bert/bert-base-multilingual-cased", None, None, None),
    "bert-base-uncased": ("google-bert/bert-base-uncased", None, None, None),
    "labse": ("sentence-transformers/LaBSE", None, None, None),
    "multilingual-e5-small": ("intfloat/multilingual-e5-small", None, None, None),
    "multilingual-minilm-l12": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", None, None, None),
    "all-minilm-l6": ("sentence-transformers/all-MiniLM-L6-v2", None, None, None),
    "deberta-v3-base": ("microsoft/deberta-v3-base", None, None, None),
}
