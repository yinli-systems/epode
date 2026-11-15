# Per-subject MMLU / per-category MMLU-Pro, WinoGrande option bias, HumanEval near-empty bodies (2026-11-15).
import json, glob
from collections import Counter, defaultdict
P = {'35500': '/opt/t18/avg8q/res_avg_35500', '36500': '/opt/t18/avg8q/res_avg_36500',
     'v3536': '/opt/t18/soup2728/full_v_3536/res_avg_27920', 'va9_35': '/opt/t18/soup2728/full_va9_35/res_avg_27930'}
def j(v):
    try: return json.loads(v) if isinstance(v, str) else v
    except Exception: return v
def load(k, pat):
    d = defaultdict(dict)
    for f in glob.glob(P[k] + '/' + pat):
        for l in open(f):
            x = json.loads(l); d[x.get('task')][x['doc_id']] = x
    return d
def lls(x):
    fl = j(x.get('filtered')) or [q[0] for q in j(x['resps'])]
    return [float(z[0]) if isinstance(z, (list, tuple)) else float(z) for z in fl]
def ok(x):
    l = lls(x); p = max(range(len(l)), key=lambda c: l[c]); t = x['target']
    try: return p == int(t)
    except Exception: return None
# MMLU by the four lm-eval categories and the subjects that moved most between v3536 and va9_35
CAT = {}
try:
    import yaml
except Exception: yaml = None
M = {k: load(k, 'mmlu/*.samples.jsonl') for k in P}
subj = sorted(set(t for k in P for t in M[k] if t and t.startswith('mmlu_')))
acc = {k: {} for k in P}
for k in P:
    for t in subj:
        v = M[k].get(t, {})
        if v: acc[k][t] = (100 * sum(bool(ok(x)) for x in v.values()) / len(v), len(v))
print('MMLU subjects', len(subj), {k: round(sum(a * n for a, n in acc[k].values()) / max(1, sum(n for _, n in acc[k].values())), 2) for k in P})
d = sorted(((acc['v3536'][t][0] - acc['va9_35'][t][0], t, acc['v3536'][t][1]) for t in subj if t in acc['v3536'] and t in acc['va9_35']))
print('MMLU v3536 minus va9_35, worst 8:', [(t[5:], round(x, 1), n) for x, t, n in d[:8]])
print('MMLU v3536 minus va9_35, best 8:', [(t[5:], round(x, 1), n) for x, t, n in d[-8:]])
d2 = sorted(((acc['36500'][t][0] - acc['35500'][t][0], t, acc['36500'][t][1]) for t in subj if t in acc['36500'] and t in acc['35500']))
print('MMLU 36500 minus 35500, worst 6:', [(t[5:], round(x, 1), n) for x, t, n in d2[:6]], 'best 6:', [(t[5:], round(x, 1), n) for x, t, n in d2[-6:]])
# MMLU-Pro per category (doc field 'category')
for k in P:
    R = load(k, 'pro/*.samples.jsonl')
    rows = [x for v in R.values() for x in v.values()]
    if not rows: print('PRO', k, 'not ready'); continue
    c = defaultdict(lambda: [0, 0]); pc = Counter()
    for x in rows:
        dd = j(x['doc']); cat = dd.get('category', '?') if isinstance(dd, dict) else '?'
        o = ok(x); c[cat][0] += bool(o); c[cat][1] += 1
        l = lls(x); pc[max(range(len(l)), key=lambda q: l[q])] += 1
    n = len(rows); tot = sum(a for a, _ in c.values())
    print('PRO', k, 'acc', round(100 * tot / n, 2), {cat: round(100 * a / b, 1) for cat, (a, b) in sorted(c.items())})
    print('PRO', k, 'pred letter %', {('ABCDEFGHIJ'[i] if i < 10 else i): round(100 * v / n, 1) for i, v in sorted(pc.items())})
# WinoGrande: target is the index of the right option in lm-eval (doc 'answer' 1/2)
for k in P:
    R = load(k, 'avg8/*.samples.jsonl').get('winogrande', {})
    if not R: continue
    pc = Counter(); g = Counter(); okn = 0
    for x in R.values():
        l = lls(x); p = max(range(len(l)), key=lambda c: l[c]); dd = j(x['doc']); a = int(dd['answer']) - 1
        pc[p] += 1; g[a] += 1; okn += p == a
    print('WINO', k, 'acc', round(100 * okn / len(R), 2), 'pred', dict(pc), 'gold', dict(g))
