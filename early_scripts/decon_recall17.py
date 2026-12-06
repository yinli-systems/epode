#!/usr/bin/env python3
"""Positive control for the per-item decontamination rule: real test items embedded in unrelated training text must be
flagged. Variants per item: full copy, first 60% (e.g. question without answer), first 35%.
usage: decon_recall17.py --frac 0.333 --min-win 3"""
import argparse, glob, os, random, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rebuild17 as R
from tokenizers import Tokenizer
ap = argparse.ArgumentParser(); ap.add_argument('--frac', type=float, default=1/3); ap.add_argument('--min-win', type=int, default=3)
ap.add_argument('--per-file', type=int, default=40); a = ap.parse_args()
D = '/opt/data17/reels65'; IDX = np.load(f'{D}/_decon65_index.npy'); ITEMS = np.load(f'{D}/_decon65_items.npy'); NWIN = np.load(f'{D}/_decon65_nwin.npy')
t65 = Tokenizer.from_file(R.T65); rng = random.Random(7)
_t49 = Tokenizer.from_file(R.T49); _a, _cut = R.docs_of(R.domain_files('fwedu13')[3])         # surrounding text: real training
filler = [_t49.decode(np.asarray(_a[_cut[i] + 1:_cut[i + 1]]).tolist())[:1500] for i in range(60)]  # documents (not test data)


def flagged(text):
    x = np.asarray(t65.encode(text, add_special_tokens=False).ids, dtype=np.uint64)
    h = np.unique(R.ngram_hashes(x))
    if not len(h):
        return False
    pos = np.minimum(np.searchsorted(IDX, h), len(IDX) - 1); m = IDX[pos] == h
    if not m.any():
        return False
    it, cnt = np.unique(ITEMS[pos[m]], return_counts=True)
    return bool((cnt >= np.maximum(a.min_win, np.ceil(a.frac * NWIN[it]))).any())


tot = {'full': [0, 0], '60%': [0, 0], '35%': [0, 0]}
print('file'.ljust(16), 'full  60%  35%  (recall %)')
for f in sorted(glob.glob('/opt/evals17/decon/*.txt')):
    lines = [l for l in open(f, errors='ignore').read().splitlines() if len(l) >= 80]
    if not lines:
        continue
    res = {k: [0, 0] for k in tot}
    for l in rng.sample(lines, min(a.per_file, len(lines))):
        pre, post = rng.choice(filler), rng.choice(filler)
        for k, fr in (('full', 1.0), ('60%', .6), ('35%', .35)):
            body = l[:max(40, int(len(l) * fr))]
            ok = flagged(f'{pre}\n\n{body}\n\n{post}'); res[k][0] += ok; res[k][1] += 1; tot[k][0] += ok; tot[k][1] += 1
    print(os.path.basename(f)[:-4].ljust(16), ' '.join(f'{100 * v[0] / max(1, v[1]):4.0f}' for v in res.values()))
print('ALL'.ljust(16), ' '.join(f'{100 * v[0] / max(1, v[1]):4.0f}' for v in tot.values()))
