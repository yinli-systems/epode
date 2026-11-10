"""Few-shot exemplars for gsm_symbolic: the first 5 GSM8K *train* items, the same ones lm-eval's gsm8k (first_n sampler
over the train split) shows a model, so GSM-Symbolic scores are directly comparable to GSM8K scores."""
from functools import lru_cache


@lru_cache(None)
def gsm8k_fewshot():
    from datasets import load_dataset
    d = load_dataset('openai/gsm8k', 'main', split='train')
    return [dict(question=d[i]['question'], answer=d[i]['answer']) for i in range(8)]
