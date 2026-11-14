"""leaderboard_mmlu_pro_q4: the Open LLM Leaderboard MMLU-Pro task (5-shot multiple choice, log-likelihood of the answer
letter) on every 4th test question (question_id % 4 == 0, about 3,000 of 12,032, spread over all 14 categories), with
the same 5 few-shot exemplars as the full task (the first 5 validation questions). For the older dense 7B baselines,
whose full MMLU-Pro costs about 3 GPU hours each (2026-11-14)."""
import string
from functools import lru_cache


def doc_to_text(doc):
    t = f"{doc['question']}\n"
    for i in range(len(doc["options"])):
        t += f"{string.ascii_uppercase[i]}. {doc['options'][i]}\n"
    return t + "Answer:"


def doc_to_choice(doc):
    return [string.ascii_uppercase[i] for i in range(len(doc["options"]))]


def every4(dataset):
    return dataset.filter(lambda d: int(d["question_id"]) % 4 == 0)


@lru_cache(None)
def fewshot5():
    from datasets import load_dataset
    v = load_dataset("TIGER-Lab/MMLU-Pro", split="validation")
    return [dict(v[i]) for i in range(5)]
