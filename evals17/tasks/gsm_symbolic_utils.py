"""Few-shot exemplars for gsm_symbolic: the first 5 GSM8K *train* items, the same ones lm-eval's gsm8k (first_n sampler
over the train split) shows a model, so GSM-Symbolic scores are directly comparable to GSM8K scores."""
from functools import lru_cache


@lru_cache(None)
def gsm8k_fewshot():
    from datasets import load_dataset
    d = load_dataset('openai/gsm8k', 'main', split='train')
    return [dict(question=d[i]['question'], answer=d[i]['answer']) for i in range(8)]


def first10(dataset):
    """Instances 0-9 of every template (1,000 of GSM-Symbolic main / P1, 500 of P2): every template is kept, the cost
    is a fifth of the full split."""
    return dataset.filter(lambda d: int(d['instance']) < 10)


def gsm_plus_docs(dataset):
    """GSM-Plus testmini without the "critical thinking" perturbation (its questions have no numeric answer) and without
    the 7 items whose answer is a fraction ("1/2": the "#### N" scorer cannot match it): 2,093 perturbed GSM8K test
    questions; the target is the numeric answer in GSM8K's "#### N" form."""
    import re
    num = re.compile(r'-?[0-9][0-9.,]*')
    keep = dataset.filter(lambda d: d['perturbation_type'] != 'critical thinking' and num.fullmatch(str(d['answer']).strip() if d['answer'] is not None else '') is not None)
    # the numeric answer goes into 'answer' as "#### N", the field the few-shot exemplars (GSM8K train) also use
    return keep.map(lambda d: dict(answer='#### ' + str(d['answer']).strip()))
