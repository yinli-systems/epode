"""judge39b: reasoning check of omr_m39 (OpenMathReasoning post-think solutions, answers already math-verify checked),
2026-11-15.  A sample reader found 3 of 20 solutions with false or unjustified steps behind correct answers.
N random omr_m39 documents (both workers' reels) judged by the math39_judge prompt (DeepSeek solves first); kept only if
final_correct AND reasoning_valid -> omr_m39j (rates with Wilson 95% intervals in the log).  Budget: N = 8000 ~ $10.
usage: judge39b.py omr <N>"""
import os, sys, json, random
sys.path.insert(0, '/opt/t18/weak')
from decon36 import TOK
from ds39 import chat, spent
from math36 import docs, split
from math39_judge import PROMPT, wilson
from m39lib import finalize
from concurrent.futures import ThreadPoolExecutor
def omr(N, tag=''):
    T = []
    for w in (0, 1): T += [TOK.decode(d.tolist()) for d in docs(f'/workspace/kf_data39/out/w{w}/omr_m39/part_0000.u16')]
    done = set()
    for f in ('/opt/t18/weak/m39/omr_judge.jsonl',) if tag else ():
        for l in open(f): done.add(json.loads(l)['head'])
    T = [t for t in T if t[:300] not in done]
    T = random.Random(3917 + len(tag)).sample(T, min(N, len(T)))
    def one(t):
        p, s = split(t)
        if not s: return None
        r = chat([{'role': 'user', 'content': PROMPT.format(p=p[:4000], s=s[:6000])}], 'omr_judge', max_tokens=1500, json_mode=True)
        try: v = json.loads(r)
        except Exception: return None
        return (bool(v.get('final_correct')), bool(v.get('reasoning_valid')), (v.get('issue') or '')[:200])
    with ThreadPoolExecutor(16) as ex: R = list(ex.map(one, T))
    J = [(t, r) for t, r in zip(T, R) if r is not None]; n = len(J)
    wrong = sum(1 for _, r in J if not r[0]); inval = sum(1 for _, r in J if r[0] and not r[1])
    with open(f'/opt/t18/weak/m39/omr_judge{tag}.jsonl', 'w') as f:
        for t, r in J: f.write(json.dumps({'head': t[:300], 'final_correct': r[0], 'reasoning_valid': r[1], 'issue': r[2]}) + '\n')
    print('OMRJ judged', n, 'wrong_final', wrong, 'wilson', wilson(wrong, n), 'invalid_reasoning', inval, 'wilson', wilson(inval, n), 'spent $%.3f' % spent(), flush=True)
    keep = [t for t, r in J if r[0] and r[1]]
    finalize('omr_m39j' + tag, [{'text': t, 'qs': [split(t)[0]], 'sols': [split(t)[1]]} for t in keep], ng_need=10**9)
if __name__ == '__main__':
    omr(int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else '')
    print('JUDGE39B_DONE', flush=True)
