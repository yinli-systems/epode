"""Paired comparison of two ref_bpb result files (per-item log-probs on identical items): BPB of A and B per set, the difference
B-A and a 95% paired bootstrap interval over items (1,000 resamples). Usage: python3 compare_refbpb.py A.json B.json"""
import json
import math
import random
import sys

A, B = (json.load(open(p)) for p in sys.argv[1:3])
ia = {(r['set'], r['id']): r for r in A['items']}
ib = {(r['set'], r['id']): r for r in B['items']}
rng = random.Random(0)
for s in ('math_answer', 'math_solution', 'epodecode'):
    keys = [k for k in ia if k[0] == s and k in ib]
    la = [ia[k]['lp'] for k in keys]
    lb = [ib[k]['lp'] for k in keys]
    nb = [ia[k]['bytes'] for k in keys]
    n = len(keys)

    def bpb(idx, l):
        return -sum(l[i] for i in idx) / math.log(2) / sum(nb[i] for i in idx)

    base = range(n)
    d0 = bpb(base, lb) - bpb(base, la)
    ds = []
    for _ in range(1000):
        idx = [rng.randrange(n) for _ in range(n)]
        ds.append(bpb(idx, lb) - bpb(idx, la))
    ds.sort()
    better = sum(1 for i in base if lb[i] > la[i]) / n
    print(f"{s:14s} n={n:4d} A={bpb(base, la):.4f} B={bpb(base, lb):.4f} B-A={d0:+.4f} "
          f"95%CI[{ds[25]:+.4f},{ds[974]:+.4f}] share_items_better_in_B={better:.2f}")
