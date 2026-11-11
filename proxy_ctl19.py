#!/usr/bin/env python3
"""Control stream for the v19 proxy check: tokens drawn from the 0.5B's own mid-training mix (launch_mid14b.sh), in its
bpe49152 ids, written as one uint16 file. Chunks of whole documents are taken at random offsets of random reel files,
in proportion to the mix weights, and shuffled. Reads local reels only; run at low priority.
usage: proxy_ctl19.py <out.u16> [--tokens 160000000]
"""
import argparse, glob, os, random, re
import numpy as np
R = '/opt/keyframe-v12-20261106'
ROOTS = ['/opt/data16/reels', '/opt/data14/reels', '/opt/data14/reels15', '/opt/data13/reels', f'{R}/reels', f'{R}/reels_f']
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--tokens', type=int, default=160_000_000); a = ap.parse_args()
txt = open(f'{R}/launch_mid14b.sh').read()
mix = {}
for line in re.findall(r'^MIX="([^"]+)"', txt, re.M):
    for it in line.replace('$MIX,', '').split(','):
        if '=' in it: d, v = it.split('='); mix[d] = float(v)
tot = sum(mix.values()); rng = random.Random(1419); chunks = []; rep = {}
for d, w in sorted(mix.items()):
    files = [f for r in ROOTS for f in sorted(glob.glob(f'{r}/{d}/*.u16'))]
    if not files: rep[d] = 'MISSING'; continue
    want = int(a.tokens * w / tot); got = 0; sizes = [os.path.getsize(f) for f in files]; tries = 0
    while got < want and tries < 20000:
        tries += 1
        f = rng.choices(files, weights=sizes)[0]; m = np.memmap(f, dtype=np.uint16, mode='r')
        if len(m) < 2000: continue
        s = rng.randrange(max(1, len(m) - 70000)); z = np.flatnonzero(m[s:s + 200000] == 0)
        if not len(z): continue
        s += int(z[0]); e = min(len(m), s + 65536); z2 = np.flatnonzero(m[e - 4096:e] == 0)
        if len(z2): e = e - 4096 + int(z2[-1])
        if e - s < 64: continue
        chunks.append(np.array(m[s:e])); got += e - s
    rep[d] = got
rng.shuffle(chunks)
arr = np.concatenate(chunks + [np.zeros(1, np.uint16)]); arr.tofile(a.out)
print('CTL19', len(arr), 'tokens', {k: (v if isinstance(v, str) else round(v / 1e6, 1)) for k, v in rep.items()}, flush=True)
