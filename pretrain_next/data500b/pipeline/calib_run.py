#!/usr/bin/env python3
"""Calibration harness: run filter_docs.filter_one over pipeline/calib/<group>__<source>.jsonl samples (from calib_sample.py),
print the per-source drop table and write examples per reason to calib_out/<source>.<reason>.txt for reading."""
import collections, glob, json, os, sys, multiprocessing as mp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import filter_docs as F

def one(p):
    src = os.path.basename(p)[:-6]; group, source = src.split('__')
    c = collections.Counter(); ex = collections.defaultdict(list); n = 0; lids = []
    for line in open(p):
        rec = json.loads(line); n += 1
        m = F.pick_mode(rec, 'auto', source)
        r, d, t, qf = F.filter_one(rec, m, set())
        if 'lid' in qf: lids.append(qf['lid'][1])
        r = r or 'KEPT'; c[r] += 1
        if len(ex[r]) < 12: ex[r].append((d, t))
    os.makedirs('calib_out', exist_ok=True)
    for r, v in ex.items():
        with open(f'calib_out/{src}.{r}.txt', 'w') as f:
            for d, t in v:
                f.write('=' * 30 + f' {r} {d} {len(t)}\n' + t[:1200] + ('\n ..... \n' + t[-300:] if len(t) > 1500 else '') + '\n')
    lids.sort()
    return src, n, c, (lids[len(lids)//10] if lids else None)

if __name__ == '__main__':
    F.LID.load()
    files = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'calib', '*.jsonl')))
    if len(sys.argv) > 1: files = [f for f in files if any(k in f for k in sys.argv[1:])]
    with mp.get_context('fork').Pool(24) as pool:
        for src, n, c, l10 in pool.imap(one, files):
            kept = c['KEPT'] / max(1, n)
            print(f'{src:40s} n={n:4d} keep={kept:6.1%} lid_p10={l10}  ' + ' '.join(f'{k}:{v}' for k, v in c.most_common() if k != 'KEPT'), flush=True)
