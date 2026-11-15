import json, glob, statistics as S, re
P = {'35500': '/opt/t18/avg8q/res_avg_35500', '36500': '/opt/t18/avg8q/res_avg_36500', 'v3536': '/opt/t18/soup2728/full_v_3536/res_avg_27920'}
def load(path, task):
    out = {}
    for f in glob.glob(path + '/*/*.samples.jsonl'):
        for l in open(f):
            x = json.loads(l)
            if x.get('task') == task: out[x['doc_id']] = x
    return out
def j(v):
    try: return json.loads(v) if isinstance(v, str) else v
    except Exception: return v
def lls(x):
    fl = j(x.get('filtered')) or [q[0] for q in j(x['resps'])]
    return [float(z[0]) if isinstance(z, (list, tuple)) else float(z) for z in fl]
B = {k: load(p, 'boolq') for k, p in P.items()}
ids = sorted(set.intersection(*[set(v) for v in B.values()]))
print('BOOLQ items', len(ids))
for a, b in (('35500', '36500'), ('36500', 'v3536')):
    rw = wr = 0; byg = {0: [0, 0], 1: [0, 0]}
    for i in ids:
        ga = int(B[a][i]['target']); la, lb = lls(B[a][i]), lls(B[b][i])
        ca, cb = (la[1] > la[0]) == ga, (lb[1] > lb[0]) == ga
        if ca and not cb: rw += 1; byg[ga][0] += 1
        if cb and not ca: wr += 1; byg[ga][1] += 1
    print(f'BOOLQ {a}->{b}: right->wrong {rw} (gold yes {byg[1][0]}, gold no {byg[0][0]}), wrong->right {wr} (gold yes {byg[1][1]}, gold no {byg[0][1]})')
for k in P:
    m = [lls(B[k][i])[1] - lls(B[k][i])[0] for i in ids]
    print(f'BOOLQ {k}: mean logP(yes)-logP(no) {S.mean(m):+.3f}  median {S.median(m):+.3f}')
G = {k: load(p, 'gsm8k_cot') for k, p in P.items()}
gid = sorted(set.intersection(*[set(v) for v in G.values()]))
def resp(x):
    r = j(x['resps'])
    while isinstance(r, list): r = r[0]
    return str(r)
def ok(x): return float(x.get('exact_match', 0)) > 0.5
lost = [i for i in gid if ok(G['35500'][i]) and not ok(G['36500'][i])]
gain = [i for i in gid if ok(G['36500'][i]) and not ok(G['35500'][i])]
print('GSM8K items', len(gid), 'lost 35500->36500', len(lost), 'gained', len(gain))
L = lambda k, ii: S.median(len(resp(G[k][i])) for i in ii)
print('GSM8K median chars on lost items: 35500', L('35500', lost), '36500', L('36500', lost), 'v3536', L('v3536', lost))
noans = sum('The answer is' not in resp(G['36500'][i]) for i in lost)
nums = lambda t: len(re.findall(r'\d+(?:\.\d+)?', t))
print('GSM8K lost: no final answer phrase', noans, '; median numbers used 35500', S.median(nums(resp(G['35500'][i])) for i in lost), '36500', S.median(nums(resp(G['36500'][i])) for i in lost))
qn = lambda i: j(G['35500'][i]['doc'])
for i in lost[:3]:
    d = qn(i); q = d.get('question', '') if isinstance(d, dict) else ''
    print('EX', i, 'Q:', q[:220].replace('\n', ' '))
    print('  35500:', resp(G['35500'][i])[:330].replace('\n', ' '))
    print('  36500:', resp(G['36500'][i])[:330].replace('\n', ' '))
    print('  gold :', str(G['35500'][i]['target'])[-60:].replace('\n', ' '))
