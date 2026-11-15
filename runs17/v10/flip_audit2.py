# Per-question audit of every scored task across 35,500 / 36,000 / 36,500 / v_3536 (2026-11-15): accuracy, flips,
# predicted-choice distribution vs gold (position / letter bias), and for HumanEval the failure type of each lost problem.
import json, glob, ast, statistics as S
from collections import Counter, defaultdict
P = {'35500': '/opt/t18/avg8q/res_avg_35500', '36000': '/opt/t18/avg8q/res_avg_36000', '36500': '/opt/t18/avg8q/res_avg_36500',
     'v3536': '/opt/t18/soup2728/full_v_3536/res_avg_27920'}
def j(v):
    try: return json.loads(v) if isinstance(v, str) else v
    except Exception: return v
cache = {}
def load(k):
    if k in cache: return cache[k]
    d = defaultdict(dict)
    for f in glob.glob(P[k] + '/*/*.samples.jsonl'):
        for l in open(f):
            x = json.loads(l); d[x.get('task')][x['doc_id']] = x
    cache[k] = d; return d
def lls(x):
    fl = j(x.get('filtered')) or [q[0] for q in j(x['resps'])]
    return [float(z[0]) if isinstance(z, (list, tuple)) else float(z) for z in fl]
def gold(x):
    t = x['target']
    try: return int(t)
    except Exception: return t
MC = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'openbookqa', 'sciq']
for t in MC:
    D = {k: load(k).get(t, {}) for k in P}
    ids = sorted(set.intersection(*[set(v) for v in D.values() if v])) if all(D.values()) else []
    if not ids: print('MC', t, 'missing in', [k for k in P if not D[k]]); continue
    row = []
    for k in P:
        pred = {}; ok = 0
        for i in ids:
            l = lls(D[k][i]); n = len(l)
            # acc_norm for tasks that report it: normalise by choice length in chars as lm-eval does
            x = D[k][i]
            ch = j(x['doc']) if isinstance(j(x['doc']), dict) else {}
            p = max(range(n), key=lambda c: l[c]); pred[i] = p
            ok += p == gold(x) if isinstance(gold(x), int) else 0
        dist = Counter(pred.values()); g = Counter(gold(D[k][i]) for i in ids)
        row.append(f"{k}: raw-acc {100*ok/len(ids):.1f} pred {dict(sorted(dist.items()))}")
    gd = Counter(gold(D['35500'][i]) for i in ids)
    print('MC', t, 'n', len(ids), 'gold', dict(sorted(gd.items())))
    for r in row: print('   ', r)
    for a, b in (('35500', '36500'), ('36500', 'v3536')):
        rw = wr = 0
        for i in ids:
            g = gold(D[a][i]); la, lb = lls(D[a][i]), lls(D[b][i])
            ca = max(range(len(la)), key=lambda c: la[c]) == g; cb = max(range(len(lb)), key=lambda c: lb[c]) == g
            rw += ca and not cb; wr += cb and not ca
        print(f'    flips {a}->{b}: right->wrong {rw}, wrong->right {wr}')
# HumanEval: lost problems and why
def resp(x):
    r = j(x['resps'])
    while isinstance(r, list): r = r[0]
    return str(r)
H = {k: load(k).get('humaneval', {}) for k in P}
hid = sorted(set.intersection(*[set(v) for v in H.values()]))
pas = lambda x: float(x.get('pass@1', x.get('pass@1,create_test', 0))) > 0.5
for k in P: print('HE', k, 'pass', sum(pas(H[k][i]) for i in hid), '/', len(hid), 'median completion chars', int(S.median(len(resp(H[k][i])) for i in hid)))
for a, b in (('35500', '36500'), ('36500', 'v3536')):
    lost = [i for i in hid if pas(H[a][i]) and not pas(H[b][i])]; gain = [i for i in hid if pas(H[b][i]) and not pas(H[a][i])]
    kinds = Counter()
    for i in lost:
        x = H[b][i]; d = j(x['doc']); code = (d.get('prompt', '') if isinstance(d, dict) else '') + resp(x)
        try: ast.parse(code); kinds['parses, wrong result'] += 1
        except SyntaxError as e: kinds['syntax/indent error'] += 1
        if len(resp(x).strip()) < 20: kinds['(near-)empty body'] += 1
    print(f'HE {a}->{b}: lost {len(lost)} {dict(kinds)}, gained {len(gain)}')
# MMLU: per category and letter bias (35,500 / 36,000 / 36,500 now; v_3536 when ready)
for k in P:
    D = load(k); rows = [x for t, v in D.items() if t and t.startswith('mmlu_') for x in v.values()]
    if not rows: print('MMLU', k, 'not ready'); continue
    pc = Counter(); gc = Counter(); ok = 0
    for x in rows:
        l = lls(x); p = max(range(len(l)), key=lambda c: l[c]); g = gold(x); pc['ABCD'[p]] += 1; gc['ABCD'[g]] += 1; ok += p == g
    n = len(rows)
    print('MMLU', k, 'n', n, 'acc', round(100 * ok / n, 2), 'pred%', {c: round(100 * pc[c] / n, 1) for c in 'ABCD'}, 'gold%', {c: round(100 * gc[c] / n, 1) for c in 'ABCD'})
