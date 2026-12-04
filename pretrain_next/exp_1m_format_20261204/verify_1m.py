#!/usr/bin/env python3
"""verify_1m.py XFER_DIR STATE_JSON REELS_ROOT (experiment pod; 2026-12-04). The 1M-batch arm reads 256 rows per optimizer step
instead of 1024. kf12_reels.MixedReels.next(n) draws the n domain picks with one rng.choice(size=n) call and then reads per-domain rows
in order, so four next(256) calls should consume exactly the rows of one next(1024). This checks it on the rebuilt sparse reels: for every
flagship step, the concatenation of four 256-row draws must have the flagship step's sha256. Exit 1 on any mismatch (then the 1M arm
would NOT see the same data as the 4M arms and must not run)."""
import hashlib, json, os, sys
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, '/opt/keyframe-v12-20261106')
import numpy as np, kf12_reels as R
x, state_json, root = sys.argv[1:4]
man = json.load(open(f'{x}/manifest.json')); shas = json.load(open(f'{x}/step_sha.json'))
reels = R.MixedReels(root, man['mix'], man['seq'], man['seed']); reels.load_state(json.load(open(state_json)))
bad = 0
for s, want in enumerate(shas):
    parts = [reels.next(man['rows_per_step'] // 4).numpy().astype(np.uint16) for _ in range(4)]
    got = hashlib.sha256(np.concatenate(parts, 0).tobytes()).hexdigest(); bad += got != want
print(json.dumps(dict(event='VERIFY_1M_OK' if not bad else 'VERIFY_1M_MISMATCH', steps=len(shas), mismatched=bad)), flush=True)
sys.exit(1 if bad else 0)
