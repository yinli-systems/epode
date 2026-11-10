#!/usr/bin/env python3
"""Per-domain share of documents a decontamination index would drop, on a fixed sample (the same documents for every
index), with the most frequent matched windows decoded. usage: decon_check17.py idx_a.npy [idx_b.npy] [--docs 2000]"""
import argparse, collections, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rebuild17 as R
from tokenizers import Tokenizer
ap = argparse.ArgumentParser(); ap.add_argument('idx', nargs='+'); ap.add_argument('--docs', type=int, default=2000)
ap.add_argument('--items', default='', help='items.npy,nwin.npy for the last index: per-item rule')
ap.add_argument('--frac', type=float, default=1/3); ap.add_argument('--min-win', type=int, default=3)
ap.add_argument('--domains', default='nccmath16,gen_reason,swallow_code,finemath13,crane_math,code,wiki13,fwedu13,dclm16f,edu_zh,sci_mmlu,bench_gsm')
a = ap.parse_args()
t49, t65 = Tokenizer.from_file(R.T49), Tokenizer.from_file(R.T65)
IDX = [np.load(p) for p in a.idx]
ITEMS, NWIN = (np.load(a.items.split(',')[0]), np.load(a.items.split(',')[1])) if a.items else (None, None)
print('domain'.ljust(16), ' '.join(f'drop%[{os.path.basename(p)[:18]}]' for p in a.idx))
for dom in a.domains.split(','):
    fs = R.domain_files(dom)
    if not fs:
        continue
    f = fs[min(3, len(fs) - 1)]; arr, cut = R.docs_of(f)
    spans = [(cut[i] + 1, cut[i + 1]) for i in range(min(a.docs, len(cut) - 1)) if cut[i + 1] - cut[i] > 1]
    enc = [np.asarray(e.ids, dtype=np.uint64) for e in t65.encode_batch(t49.decode_batch([np.asarray(arr[s:e]).tolist() for s, e in spans], skip_special_tokens=False), add_special_tokens=False)]
    rates = []; last = collections.Counter()
    for k, idx in enumerate(IDX):
        drop = 0
        for x in enc:
            h = R.ngram_hashes(x)
            if len(h):
                pos = np.minimum(np.searchsorted(idx, h), len(idx) - 1); hit = np.flatnonzero(idx[pos] == h)
                if len(hit) and ITEMS is not None and k == len(IDX) - 1:          # per-item rule on the last index
                    mh = np.unique(h[hit])                                         # distinct matched windows
                    it, cnt = np.unique(ITEMS[np.searchsorted(idx, mh)], return_counts=True)
                    if not (cnt >= np.maximum(a.min_win, np.ceil(a.frac * NWIN[it]))).any():
                        continue
                if len(hit):
                    drop += 1
                    if k == len(IDX) - 1:
                        for j in hit[:2]:
                            last[t65.decode(x[j:j + R.N].astype(np.int64).tolist())] += 1
        rates.append(100 * drop / max(1, len(enc)))
    print(dom.ljust(16), ' '.join(f'{r:18.1f}' for r in rates), '  top:', '; '.join(repr(g)[:60] for g, _ in last.most_common(3)))
