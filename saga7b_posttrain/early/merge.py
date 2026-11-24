"""Weighted average of training checkpoints (same arch). usage: merge.py OUT.pt A.pt:wA B.pt:wB ..."""
import sys, torch
out, specs = sys.argv[1], [(s.rsplit(':', 1)[0], float(s.rsplit(':', 1)[1])) for s in sys.argv[2:]]
tot = sum(w for _, w in specs); base = None; acc = {}
for p, w in specs:
    ck = torch.load(p, map_location='cpu', mmap=True, weights_only=False)
    if base is None: base = ck
    for k, v in ck['model'].items():
        if v.is_floating_point():
            acc[k] = acc.get(k, 0) + v.float() * (w / tot)
sd = {k: (acc[k].to(v.dtype) if k in acc else v) for k, v in base['model'].items()}
torch.save(dict(base, model=sd, mode='merge', merge=specs), out + '.tmp')
import os; os.replace(out + '.tmp', out); print('MERGED', out, specs)
