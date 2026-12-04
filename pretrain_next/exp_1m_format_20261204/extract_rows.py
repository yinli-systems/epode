#!/usr/bin/env python3
"""extract_rows.py STATE_JSON MIX_TXT N_STEPS OUT_DIR (flagship pod 6zgfv5w12xq9ox; 2026-12-04, router-bias fix prep on the B300).

Why: the single-B300 continuation from the step-4000 checkpoint must read exactly the rows the flagship reads at steps 4001.., so its
loss/data can be checked step by step against the flagship log (and the flagship itself is the old-rule control arm). The full reels
(100 domains) stay here; only the rows those steps read are shipped (~8 KB each, 1024 per step).
How: the trainer's own reader (kf12_reels.MixedReels, seed 20261130, rows of 4097 tokens) is restored to the rank-0 reels state of the
step-4000 shard and drawn N_STEPS x 1024 rows; Domain.read is wrapped to record (domain, part, local row). Writes:
  rows.u16 (rows in draw order), index.npy (domain idx, part, local), manifest.json (kept part files + sizes per domain, mix, seed),
  step_sha.json (sha256 of each step's 1024x4097 uint16 batch). CPU only, no GPU context (CUDA hidden)."""
import os, sys, json, hashlib, time
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, '/opt/keyframe-v12-20261106')
import numpy as np, kf12_reels as R
state_json, mix_txt, n_steps, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
ROOT, SEQ, SEED, ROWS = '/opt/fd1t/reels_s1', 4096, 20261130, 1024
os.makedirs(out, exist_ok=True)
mix = open(mix_txt).read().strip(); state = json.load(open(state_json))
reels = R.MixedReels(ROOT, mix, SEQ, SEED); reels.load_state(state)
assert sum(reels.position.values()) == int(os.environ.get("XSTEP", "4000")) * ROWS, sum(reels.position.values())
dix = {d.name: i for i, d in enumerate(reels.domains)}; rec = []
_read = R.Domain.read
def read(self, index):
    part = int(np.searchsorted(self.ends, index, side='right')); local = index - (int(self.ends[part - 1]) if part else 0)
    rec.append((dix[self.name], part, local)); return _read(self, index)
R.Domain.read = read
t0 = time.time(); shas = []
with open(f'{out}/rows.u16', 'wb') as f:
    for s in range(n_steps):
        b = reels.next(ROWS).numpy()
        assert b.max() < 65536 and b.min() >= 0
        u = b.astype(np.uint16); f.write(u.tobytes()); shas.append(hashlib.sha256(u.tobytes()).hexdigest())
np.save(f'{out}/index.npy', np.asarray(rec, dtype=np.int64))
man = dict(root=ROOT, seq=SEQ, seed=SEED, rows_per_step=ROWS, first_step=int(os.environ.get("XSTEP", "4000")) + 1, n_steps=n_steps, mix=mix,
           domains=[dict(name=d.name, files=[[os.path.basename(p), os.path.getsize(p)] for p in d.files]) for d in reels.domains])
json.dump(man, open(f'{out}/manifest.json', 'w'))
json.dump(shas, open(f'{out}/step_sha.json', 'w'))
print(json.dumps(dict(event='extract_done', steps=n_steps, rows=len(rec), bytes=os.path.getsize(f'{out}/rows.u16'), s=round(time.time() - t0, 1),
                      sha_first=shas[0][:16], sha_last=shas[-1][:16])), flush=True)
