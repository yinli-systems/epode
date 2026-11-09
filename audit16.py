#!/usr/bin/env python3
"""Inventory and spot-check the v16 reels: tokens and documents per domain (EOT = 0 starts every document), and K random
documents per domain decoded back to text (first CH characters), so each new source is read before it is mixed.
usage: audit16.py --reels /opt/data16/reels --tokenizer J [--k 4] [--ch 900] > audit.txt
"""
import argparse, glob, json, os, random
import numpy as np
from tokenizers import Tokenizer

ap = argparse.ArgumentParser(); ap.add_argument('--reels', required=True); ap.add_argument('--tokenizer', required=True)
ap.add_argument('--k', type=int, default=4); ap.add_argument('--ch', type=int, default=900); a = ap.parse_args()
tok = Tokenizer.from_file(a.tokenizer); rng = random.Random(16); inv = {}
for d in sorted(x for x in os.listdir(a.reels) if not x.startswith('_') and os.path.isdir(f'{a.reels}/{x}')):
    files = sorted(glob.glob(f'{a.reels}/{d}/*.u16'))
    if not files:
        continue
    toks = sum(os.path.getsize(f) for f in files) // 2
    docs = 0
    for f in files:
        m = np.memmap(f, dtype=np.uint16, mode='r'); docs += int((m == 0).sum())
    inv[d] = dict(files=len(files), tokens=toks, docs=docs, tmp_left=len(glob.glob(f'{a.reels}/{d}/*.tmp')))
    print(f'################ {d}  files={len(files)}  tokens={toks/1e9:.3f}B  docs={docs}  tok/doc={toks/max(docs,1):.0f}')
    for _ in range(a.k):
        f = rng.choice(files); m = np.memmap(f, dtype=np.uint16, mode='r')
        if len(m) < 10:
            continue
        s = rng.randrange(len(m)); starts = np.flatnonzero(m[s:s + 200000] == 0)
        if not len(starts):
            continue
        s += int(starts[0]) + 1; e = np.flatnonzero(m[s:s + 60000] == 0)
        e = s + (int(e[0]) if len(e) else 60000)
        print('---- doc', os.path.basename(f), f'{e - s} tokens'); print(tok.decode(m[s:min(e, s + 600)].tolist())[:a.ch]); print()
print('INVENTORY', json.dumps(inv))
