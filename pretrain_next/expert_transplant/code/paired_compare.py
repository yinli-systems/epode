#!/usr/bin/env python3
"""Paired document-level comparison of held-out BPB between runs (from eval_branch.py's *_perdoc.npz).
For runs A, B: Δ = BPB(A) - BPB(B) over all 1050 held-out docs (7 domains); SE by a document bootstrap (2000 resamples,
stratified by domain, BPB = -sum lp / ln 2 / sum bytes within the resample; mean over the 7 domain BPBs like the trainer).
This is the held-out-set sampling noise of a difference; training-seed noise is measured separately with a second seed.
usage: paired_compare.py PERDOC.npz [RUN_A RUN_B ...pairs]   (no pairs: every run vs x24q)"""
import sys, math
import numpy as np
z = np.load(sys.argv[1])
doms = sorted({k.split('|')[1] for k in z.files if k.startswith('bytes|')})
runs = sorted({k.split('|')[0] for k in z.files if not k.startswith('bytes|')})
pairs = list(zip(sys.argv[2::2], sys.argv[3::2])) or [(r, 'x24q') for r in runs if r != 'x24q']
rng = np.random.default_rng(0)
idx = {d: [rng.integers(0, len(z[f'bytes|{d}']), len(z[f'bytes|{d}'])) for _ in range(2000)] for d in doms}


def bpb(run, sel=None):
    out = []
    for i, d in enumerate(doms):
        lp, nb = z[f'{run}|{d}'], z[f'bytes|{d}']
        ii = slice(None) if sel is None else sel[d]
        out.append(-lp[ii].sum() / math.log(2) / nb[ii].sum())
    return float(np.mean(out))


for a, b in pairs:
    d0 = bpb(a) - bpb(b)
    bs = [bpb(a, {d: idx[d][k] for d in doms}) - bpb(b, {d: idx[d][k] for d in doms}) for k in range(2000)]
    print(f'{a} - {b}: {d0:+.5f}  (doc-bootstrap SE {np.std(bs):.5f}, 95% [{np.percentile(bs, 2.5):+.5f}, {np.percentile(bs, 97.5):+.5f}])')
