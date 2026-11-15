"""judge39d: docstring-accuracy judge for spec_codeconcepts_m39b (2026-11-16).  All doctests pass, but a reader found
3/20 docstrings that misdescribe the code's method ("recursively", "dynamic-programming technique", "a dictionary mapping
characters to word indices") and 1/20 with an unguarded edge case.  Each document judged once (temperature 0, JSON):
accurate = every claim in the docstring and comments about WHAT the code does and HOW (method, data structures,
complexity) is true of the code; correct = the code is correct for all inputs the docstring allows.  Kept iff both.
Stops at $44 spent (report before $45).  -> spec_codeconcepts_m39c
usage: judge39d.py"""
import sys, json, collections
sys.path.insert(0, '/opt/t18/weak')
from decon36 import TOK
from math36 import docs
from ds39 import chat, spent
from m39lib import finalize
from concurrent.futures import ThreadPoolExecutor
P = """You are auditing a Python training example (function, docstring, comments, doctests).
Return ONLY a JSON object {{"accurate": true/false, "correct": true/false, "issue": "short reason or empty"}}.
accurate: every claim in the docstring and comments about what the code does and how it does it (method such as
recursion / dynamic programming / greedy, data structures, complexity) is true of the code as written.
correct: the code is correct for all inputs the docstring allows (edge cases included).

CODE:
{x}"""
def main():
    D = []
    for w in (0, 1): D += [TOK.decode(d.tolist()) for d in docs(f'/workspace/kf_data39/out/w{w}/spec_codeconcepts_m39b/part_0000.u16')]
    def one(t):
        if spent() > 44.0: return None, 'budget stop at $44'
        r = chat([{'role': 'user', 'content': P.format(x=t[:7000])}], 'concepts_judge', max_tokens=120, json_mode=True)
        try: v = json.loads(r); return bool(v.get('accurate')) and bool(v.get('correct')), (v.get('issue') or '')[:160]
        except Exception: return None, ''
    with ThreadPoolExecutor(64) as ex: R = list(ex.map(one, D))
    with open('/opt/t18/weak/m39/concepts_judge.jsonl', 'w') as f:
        for t, (k, i) in zip(D, R): f.write(json.dumps({'head': t[:200], 'ok': k, 'issue': i}) + '\n')
    keep = [t for t, (k, _) in zip(D, R) if k]
    C = collections.Counter(docs=len(D), judged=sum(k is not None for k, _ in R), kept=len(keep))
    print('CONCEPTSJ', dict(C), 'spent $%.3f' % spent(), flush=True)
    finalize('spec_codeconcepts_m39c', [{'text': t, 'qs': []} for t in keep])
if __name__ == '__main__':
    main(); print('JUDGE39D_DONE', flush=True)
