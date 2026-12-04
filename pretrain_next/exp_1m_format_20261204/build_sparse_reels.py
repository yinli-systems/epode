#!/usr/bin/env python3
"""build_sparse_reels.py XFER_DIR STATE_JSON ROOT_OUT (pod vm9 1x B300; 2026-12-04, router-bias fix prep).

Rebuilds the flagship's reels layout under ROOT_OUT as sparse files of the exact original sizes (so kf12_reels sees the same parts,
row counts and permutations) holding only the rows extracted on the flagship pod (extract_rows.py), then VERIFIES: the trainer's reader
restored to the step-4000 state must draw, step by step, batches whose sha256 equals the flagship-side list. Exit code 1 on any mismatch."""
import os, sys, json, hashlib
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, '/opt/keyframe-v12-20261106')
import numpy as np, kf12_reels as R
x, state_json, root = sys.argv[1], sys.argv[2], sys.argv[3]
man = json.load(open(f'{x}/manifest.json')); shas = json.load(open(f'{x}/step_sha.json'))
idx = np.load(f'{x}/index.npy'); rows = np.memmap(f'{x}/rows.u16', dtype=np.uint16, mode='r').reshape(-1, man['seq'] + 1)
assert len(idx) == len(rows) == man['n_steps'] * man['rows_per_step'], (len(idx), len(rows))
RB = (man['seq'] + 1) * 2; fds = {}
for d in man['domains']:
    os.makedirs(f"{root}/{d['name']}", exist_ok=True)
    for name, size in d['files']:
        p = f"{root}/{d['name']}/{name}"
        with open(p, 'wb') as f: f.truncate(size)
for (di, part, local), row in zip(idx.tolist(), rows):
    d = man['domains'][di]; p = f"{root}/{d['name']}/{d['files'][part][0]}"
    if p not in fds: fds[p] = os.open(p, os.O_WRONLY)
    os.pwrite(fds[p], row.tobytes(), local * RB)
for fd in fds.values(): os.fsync(fd); os.close(fd)
reels = R.MixedReels(root, man['mix'], man['seq'], man['seed']); reels.load_state(json.load(open(state_json)))
bad = 0
for s, want in enumerate(shas):
    got = hashlib.sha256(reels.next(man['rows_per_step']).numpy().astype(np.uint16).tobytes()).hexdigest()
    bad += got != want
print(json.dumps(dict(event='sparse_reels_verified' if not bad else 'SPARSE_REELS_MISMATCH', steps=len(shas), mismatched_steps=bad,
                      files_written=len(fds), root=root)), flush=True)
sys.exit(1 if bad else 0)
