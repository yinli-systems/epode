# Epode-bench pilot code scoring (2026-12-05): identical to the EpodeCode tasks on this pod (lm-eval humaneval's warmed-up
# code_eval object, pass@1 greedy, 20 s per problem), plus a filter that appends every raw completion to PILOT_LOG.
import json
import os
os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
from lm_eval.tasks.humaneval.utils import compute_, build_predictions

TIMEOUT = float(os.environ.get("EPODECODE_TIMEOUT", "20"))


def build_and_log(resps, docs):
    path = os.environ.get('PILOT_LOG')
    if path:
        with open(path, 'a') as f:
            for resp, doc in zip(resps, docs):
                f.write(json.dumps(dict(id=doc['id'], level=doc['level'], family=doc['family'], resp=resp[0]), ensure_ascii=False) + '\n')
    return build_predictions(resps, docs)


def pass_at_k(references, predictions, k=None):
    k = [k] if isinstance(k, int) else (k or [1])
    return compute_.compute(references=references, predictions=predictions, k=k, timeout=TIMEOUT)[0]
