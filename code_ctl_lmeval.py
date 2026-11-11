"""Positive control for lm-eval's code tasks: the datasets' own reference solutions go through each task's own
doc_to_target and pass@1 scorer (HF code_eval). Every task must score ~100% before model numbers are reported.
usage: HF_ALLOW_CODE_EVAL=1 code_ctl_lmeval.py   (run with the eval venv)"""
import importlib, sys
from lm_eval.tasks import TaskManager
tm = TaskManager()
SOL = {'humaneval': lambda d: d['prompt'] + d['canonical_solution'], 'humaneval_plus': lambda d: d['prompt'] + d['canonical_solution'],
       'mbpp': lambda d: d['code'], 'mbpp_plus': lambda d: d['code']}
for name, sol in SOL.items():
    t = tm.load_task_or_group([name])[name]
    docs = list(t.test_docs())
    refs = [t.doc_to_target(d) for d in docs]
    preds = [[sol(d)] for d in docs]
    m = dict(t.config.metric_list[0]); fn = m.pop('metric')
    kw = {k: v for k, v in m.items() if k not in ('aggregation', 'higher_is_better')}   # e.g. k: [1] for pass_at_k
    res = fn(references=refs, predictions=preds, **kw)
    print('CODE_CONTROL', name, 'items', len(docs), 'reference solutions pass@1', res, flush=True)
