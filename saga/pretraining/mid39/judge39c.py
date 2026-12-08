"""judge39c: DeepSeek spec-consistency judge for the KodCode-derived code sets (2026-11-16).
code_doc_m39d / code_mbpp_m39d (gpt_pass >= 0.9, sandbox all-pass) still read 2/20 and 4/60 tasks whose prose disagrees
with the tests, or whose code passes the tests but is not a correct general solution.  Every task is judged once
(temperature 0, JSON): consistent = the description alone specifies what the tests check (no contradiction with tests
or examples); correct = the code solves the described problem in general, not only the tests.  Kept iff both.
code_mbpp tasks are re-grouped 3 per document.  -> code_doc_m39e, code_mbpp_m39e
usage: judge39c.py"""
import os, sys, re, json, random, collections
sys.path.insert(0, '/opt/t18/weak')
from decon36 import TOK
from math36 import docs
from ds39 import chat, spent
from m39lib import finalize
from concurrent.futures import ThreadPoolExecutor
P = """You are auditing a Python training example. Read the task description, the tests or examples, and the code.
Return ONLY a JSON object {{"consistent": true/false, "correct": true/false, "issue": "short reason or empty"}}.
consistent: the description alone fully specifies the behaviour the tests and examples check, and nothing in the
description contradicts the tests, examples or stated outputs (stated complexity requirements count).
correct: the code is a correct GENERAL solution of the described problem (not just of the given tests).

EXAMPLE:
{x}"""
def load(name):
    out = []
    for w in (0, 1): out += [TOK.decode(d.tolist()) for d in docs(f'/workspace/kf_data39/out/w{w}/{name}/part_0000.u16')]
    return out
def judge(texts, tag):
    def one(t):
        if spent() > 44.0: return None, 'budget stop at $44'   # report before $45
        r = chat([{'role': 'user', 'content': P.format(x=t[:7000])}], f'code_judge_{tag}', max_tokens=120, json_mode=True)
        try: v = json.loads(r); return bool(v.get('consistent')) and bool(v.get('correct')), (v.get('issue') or '')[:160]
        except Exception: return None, ''
    with ThreadPoolExecutor(24) as ex: return list(ex.map(one, texts))
def main():
    C = collections.Counter()
    D = load('code_doc_m39d'); R = judge(D, 'doc')
    keep = [t for t, (k, _) in zip(D, R) if k]; C['doc_judged'] = sum(k is not None for k, _ in R); C['doc_kept'] = len(keep)
    with open('/opt/t18/weak/m39/code_judge_doc.jsonl', 'w') as f:
        for t, (k, i) in zip(D, R): f.write(json.dumps({'head': t[:200], 'ok': k, 'issue': i}) + '\n')
    print('CODEJ doc', dict(C), 'spent $%.3f' % spent(), flush=True)
    finalize('code_doc_m39e', [{'text': t, 'qs': []} for t in keep])
    M = load('code_mbpp_m39d'); tasks = []
    for d in M:
        tasks += ['You are an expert Python programmer' + x.rstrip('\n') for x in d.split('You are an expert Python programmer')[1:]]
    R = judge(tasks, 'mbpp')
    kt = [t for t, (k, _) in zip(tasks, R) if k]; C['mbpp_tasks'] = len(tasks); C['mbpp_judged'] = sum(k is not None for k, _ in R); C['mbpp_kept'] = len(kt)
    with open('/opt/t18/weak/m39/code_judge_mbpp.jsonl', 'w') as f:
        for t, (k, i) in zip(tasks, R): f.write(json.dumps({'head': t[:200], 'ok': k, 'issue': i}) + '\n')
    random.Random(39).shuffle(kt)
    md = [{'text': '\n'.join(kt[i:i + 3]), 'qs': []} for i in range(0, len(kt) - 2, 3)]
    print('CODEJ mbpp', dict(C), 'spent $%.3f' % spent(), flush=True)
    finalize('code_mbpp_m39e', md)
if __name__ == '__main__':
    main(); print('JUDGE39C_DONE', flush=True)
