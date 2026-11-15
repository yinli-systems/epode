"""judge39: two DeepSeek-verified rebuilds approved by the coordinator (2026-11-15).
openr1_m39  B_openr1 (math15_sol, overlap-clean kept docs, bare answers already dropped): N random docs judged with the
            math39_judge prompt (the judge solves first); kept only if final_correct AND reasoning_valid; kept share reported
drop_m39c   DROP train grouped by passage (as drop_m39b, passage-only decon); each question kept only if DeepSeek, given
            passage + question blind, gives the same answer (numbers compared numerically, spans case-insensitively)
usage: judge39.py openr1 <N> | drop"""
import os, sys, re, json, random, collections
os.environ.update(HF_HOME='/opt/hf17', HF_HUB_ENABLE_HF_TRANSFER='0', HF_HUB_DISABLE_XET='1', TOKENIZERS_PARALLELISM='false')
sys.path.insert(0, '/opt/t18/weak')
import numpy as np
from ds39 import chat, spent
from m39lib import finalize
from concurrent.futures import ThreadPoolExecutor
def openr1(N):
    from decon36 import TOK
    from math36 import docs, split
    from math39_judge import PROMPT
    D = docs('/workspace/kf_data36/in/math15_sol/B_openr1.u16'); fl = np.load('/opt/t18/weak/math36/B_openr1_flags.npy')
    ix = [i for i in range(len(D)) if fl[i] == 0]; ix = random.Random(3916).sample(ix, min(N, len(ix)))
    T = [TOK.decode(D[i].tolist()) for i in ix]
    def one(t):
        p, s = split(t)
        r = chat([{'role': 'user', 'content': PROMPT.format(p=p[:4000], s=s[:6000])}], 'openr1_judge', max_tokens=1500, json_mode=True)
        try: v = json.loads(r)
        except Exception: return None
        return bool(v.get('final_correct')) and bool(v.get('reasoning_valid'))
    with ThreadPoolExecutor(16) as ex: R = list(ex.map(one, T))
    keep = [t for t, k in zip(T, R) if k]; judged = sum(1 for k in R if k is not None)
    print('OPENR1 judged', judged, 'kept', len(keep), 'kept_pct %.1f' % (100 * len(keep) / max(1, judged)), 'spent $%.3f' % spent(), flush=True)
    docs_ = []
    for t in keep:
        p, s = split(t); docs_.append({'text': t, 'qs': [p], 'sols': [s]})
    finalize('openr1_m39', docs_, ng_need=10**9)
def num(x):
    try: return float(str(x).replace(',', '').strip().rstrip('.'))
    except Exception: return None
def drop():
    from decon39 import ld
    by = collections.defaultdict(list)
    for r in ld('ucinlp/drop', split='train'): by[r['passage']].append(r)
    jobs = []
    for p, qs in by.items():
        for r in qs[:6]:
            sp = [s for s in r['answers_spans']['spans'] if s]
            if sp: jobs.append((p, r['question'], ', '.join(dict.fromkeys(sp))))
    def one(j):
        p, q, a = j
        out = chat([{'role': 'user', 'content': f"Passage: {p}\nQuestion: {q}\nAnswer with the answer only (a number, a date or a short span)."}], 'drop_blind', max_tokens=30) or ''
        o = out.strip().split('\n')[0]
        if num(a) is not None: return num(o) is not None and abs(num(o) - num(a)) < 1e-6
        A = [x.strip().lower() for x in a.split(',')]; return all(x and x in o.lower() for x in A)
    with ThreadPoolExecutor(24) as ex: R = list(ex.map(one, jobs))
    ok = collections.defaultdict(list)
    for (p, q, a), k in zip(jobs, R):
        if k: ok[p].append((q, a))
    print('DROPC blind agree', sum(R), 'of', len(R), 'spent $%.3f' % spent(), flush=True)
    docs_ = [{'text': f"Passage: {p.strip()}\n" + '\n'.join(f"Question: {q.strip()}\nAnswer: {a}" for q, a in qa), 'qs': []} for p, qa in ok.items()]
    finalize('drop_m39c', docs_)
if __name__ == '__main__':
    if sys.argv[1] == 'openr1': openr1(int(sys.argv[2]))
    else: drop()
    print('JUDGE39_DONE', sys.argv[1], flush=True)
