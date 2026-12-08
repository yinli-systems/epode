"""mbo39: code_mbpp_orig_m39 = human-written MBPP (google-research-datasets/mbpp full, splits train / validation / prompt,
never test), every reference solution re-run with its 3 asserts in sandbox39, placeholder rules, MBPP lm-eval layout
("You are an expert Python programmer, and here is your task: ... Your code should pass these tests: ... [BEGIN] ...
[DONE]"), 3 tasks per document, decon39 (MBPP test / MBPP+ / HumanEval / LCB ...).  Replaces the KodCode-based MBPP set,
which still read 2-4/20 spec problems after every filter (gpt_pass >= 0.9, DeepSeek spec judge).
usage: mbo39.py"""
import sys, re, random, collections
sys.path.insert(0, '/opt/t18/weak')
import b5_m39 as B
from m39lib import finalize
rows = B.mbpp_rows(); C = B.C; items = []
for r in rows:
    if B.PLACE.search(r['code']) or B.placeholder_body(r['code'], ''): C['mbpp_reject_placeholder'] += 1; continue
    items.append((r['text'], r['test_list'][:3], r['code'].strip().replace('\r', '')))
random.Random(3939).shuffle(items); docs = []
for i in range(0, len(items) - 2, 3):
    g = items[i:i + 3]
    docs.append({'text': '\n'.join(f"You are an expert Python programmer, and here is your task: {q.strip()} Your code should pass these tests:\n\n" + '\n'.join(ts) + f"\n[BEGIN]\n{c}\n[DONE]" for q, ts, c in g), 'qs': [q for q, _, _ in g]})
print('MBO39', dict(C), 'items', len(items), 'docs', len(docs), flush=True)
finalize('code_mbpp_orig_m39', docs)
print('MBO39_DONE', flush=True)
