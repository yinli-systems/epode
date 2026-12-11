# EpodeCode lm-eval helpers (main 2026-12-05): same scoring as lm-eval's humaneval task (HF evaluate "code_eval", pass@1 greedy),
# reusing its already warmed-up code_eval object (loading a fresh one here made code_eval's worker fork trip filelock's fork-safety
# audit hook on this pod), but with a 20 s execution timeout per problem because hard/vhard tests include large inputs (the canonical
# solutions need up to about 6 s on a slow CPU; build_codegen.py checks them at 3 s x time_mult).
import os
os.environ.setdefault("HF_ALLOW_CODE_EVAL", "1")
from lm_eval.tasks.humaneval.utils import compute_, build_predictions  # noqa: F401  (build_predictions is used by the yaml filter)
TIMEOUT = float(os.environ.get("EPODECODE_TIMEOUT", "20"))


def pass_at_k(references, predictions, k=None):
    k = [k] if isinstance(k, int) else (k or [1])
    return compute_.compute(references=references, predictions=predictions, k=k, timeout=TIMEOUT)[0]
