#!/usr/bin/env python3
"""Prints what lm-eval actually feeds the model for each code / math / short-answer task: the k-shot context of the
first test document, its target, delimiters and stop strings. Reference for build_bench17c.py and fmt_check17c.py.
The output holds test items: it stays on the pod (/opt/data17/fmt_dump17c.json), never in git.
usage: fmt_dump17c.py > /opt/data17/fmt_dump17c.json"""
import json, sys
from lm_eval.tasks import TaskManager, get_task_dict

tm = TaskManager()
names = sorted(tm.all_tasks)
print('CRUX', [n for n in names if 'crux' in n.lower()], file=sys.stderr)
print('MMLU_CONT', [n for n in names if 'mmlu' in n and 'continuation' in n][:4], file=sys.stderr)
print('MATH', [n for n in names if 'minerva' in n][:9], file=sys.stderr)
print('HE/MBPP', [n for n in names if 'humaneval' in n or 'mbpp' in n], file=sys.stderr)
WANT = [('gsm8k', 5), ('gsm8k_cot', None), ('minerva_math_algebra', None), ('mbpp', None), ('mbpp_plus', None), ('humaneval', None), ('humaneval_plus', None),
        ('drop', 3), ('drop', 0), ('triviaqa', 5), ('nq_open', 5), ('cruxeval_output', None), ('cruxeval_input', None)]
out = {}
for name, k in WANT:
    try:
        t = get_task_dict([name], tm)[name]
        if isinstance(t, dict):
            t = list(t.values())[0]
        docs = list(t.test_docs() if t.has_test_docs() else t.validation_docs())
        kk = k if k is not None else (t.config.num_fewshot or 0)
        ctx = t.fewshot_context(docs[0], kk)
        gk = t.config.generation_kwargs or {}
        out[name if (name, k) != ('drop', 0) else 'drop_0shot'] = dict(num_fewshot=kk, description=t.config.description, fewshot_delimiter=t.config.fewshot_delimiter, target_delimiter=t.config.target_delimiter,
                         until=gk.get('until'), max_gen_toks=gk.get('max_gen_toks'), context=ctx, target=str(t.doc_to_target(docs[0]))[:600],
                         fewshot_split=t.config.fewshot_split, n_docs=len(docs))
        print('OK', name, kk, len(ctx), file=sys.stderr)
    except Exception as e:
        print('FAIL', name, type(e).__name__, str(e)[:300], file=sys.stderr)
json.dump(out, sys.stdout, indent=1, ensure_ascii=False)
