import json, glob, os
B = '/opt/pretrain_next/evalsci/nlu_bench/results/ll'
T = ['clue_afqmc', 'clue_tnews', 'clue_cmnli', 'clue_ocnli', 'clue_c3', 'clue_wsc', 'clue_csl']
def get(r, t):
    x = r.get(t, {}); return x.get('acc,none', x.get('acc_norm,none'))
rows = {}
for d in sorted(os.listdir(B)):
    f = sorted(glob.glob(f'{B}/{d}/*/results_*.json'))
    if not f: continue
    r = json.load(open(f[-1]))['results']; rows[d] = [get(r, t) for t in T]
for f in sorted(glob.glob('/opt/pretrain_next/dense1b_20261202/zh/step_*.json')):
    r = json.load(open(f))['results']; rows['dense1b_' + os.path.basename(f)[5:-5].lstrip('0')] = [get(r, t) for t in T]
print('model'.ljust(16), *[t[5:].ljust(7) for t in T], 'avg5(no wsc/csl)')
for k, v in rows.items():
    v5 = [x for x in v[:5] if x is not None]
    print(k.ljust(16), *[('%.1f' % (x * 100) if x is not None else '-').ljust(7) for x in v], '%.1f' % (100 * sum(v5) / len(v5)) if v5 else '-')
