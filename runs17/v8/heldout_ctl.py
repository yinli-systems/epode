"""Positive and negative controls for the held-out GSM tasks (2026-11-14): the gold answer of every item, extracted by the
tasks' own strict "#### N" regex and scored by the task's own process_results, must score 1.0; the gold answer plus one
must score 0.0. Also prints item counts, the perturbation mix (GSM-Plus) and one prompt. Downloads the datasets on first use.
usage: heldout_ctl.py"""
import collections, re, sys
from lm_eval.tasks import TaskManager, get_task_dict
tm = TaskManager(include_path='/opt/keyframe-v12-20261106/evals17/tasks')
NAMES = ['gsm8k', 'gsm8k_768', 'gsm_symbolic_1k', 'gsm_symbolic_p1_1k', 'gsm_symbolic_p2_1k', 'gsm_plus_nct']
td = get_task_dict(NAMES, tm); ok_all = True
STRICT = re.compile(r'#### (\-?[0-9\.\,]+)')
for n in NAMES:
    t = td[n]; docs = list(t.test_docs()); pos = neg = 0
    for d in docs:
        tgt = t.doc_to_target(d); m = STRICT.search(tgt)
        if not m: continue
        g = m.group(1)
        pos += t.process_results(d, [g])['exact_match']
        try: wrong = str(float(g.replace(',', '')) + 1)
        except ValueError: wrong = g + '1'
        neg += t.process_results(d, [wrong])['exact_match']
    try:                                             # the full prompt as the harness builds it (few-shot exemplars included)
        ctx = t.fewshot_context(docs[0], num_fewshot=t.config.num_fewshot); assert 'Question:' in ctx
    except Exception as e:
        print(f'CTL {n}: prompt build FAILED: {e!r}'[:300]); pos = -1
    mg = (t.config.generation_kwargs or {}).get('max_gen_toks'); print(f'CTL {n}: max_gen_toks {mg}')
    ok = pos == len(docs) and neg == 0; ok_all &= ok
    extra = ''
    if 'perturbation_type' in docs[0]: extra = ' mix ' + str(dict(collections.Counter(d['perturbation_type'] for d in docs)))
    print(f'CTL {n}: {len(docs)} items, gold {pos}/{len(docs)}, gold+1 {neg} -> {"ok" if ok else "FAILED"}{extra}', flush=True)
print('PROMPT', repr(td['gsm_plus_nct'].doc_to_text(list(td['gsm_plus_nct'].test_docs())[0]))[:300])
print('HELDOUT_CTL', 'ok' if ok_all else 'FAILED')
