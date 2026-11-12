#!/usr/bin/env python3
"""Build a restart checkpoint: the model weights of an averaged model (xw20.py file) with the optimizer state, data-stream
state and step of a full training checkpoint.

Why: single checkpoints of this run carry a lot of step noise (the average of the two-worker means of steps 15500, 16000
and 16500 scored avg8 64.81 against 62.0-63.4 for each of them, and the best held-out BPB). Restarting from the average
keeps what was learned and drops the noise. The optimizer buffers are gradient statistics; they stay valid for nearby weights.

usage: make_start21.py <base full checkpoint.pt> <weights.f16.pt> <out.pt>
"""
import sys, torch
base_p, w_p, out_p = sys.argv[1:4]
base = torch.load(base_p, map_location='cpu', weights_only=False, mmap=True)
w = torch.load(w_p, map_location='cpu', weights_only=False, mmap=True)['model']
m = base['model']
assert set(m) == set(w), f'tensor names differ: {sorted(set(m) ^ set(w))[:4]}'
new = {}; moved = 0.0; norm = 0.0
for k, v in m.items():
    x = w[k]
    assert x.shape == v.shape, k
    new[k] = x.to(v.dtype).clone()
    if v.is_floating_point():
        moved += float((new[k].float() - v.float()).pow(2).sum()); norm += float(v.float().pow(2).sum())
out = {k: v for k, v in base.items() if k != 'model'}; out['model'] = new
out['start21'] = dict(base=base_p, weights=w_p, rel_distance_from_base=round((moved / norm) ** .5, 5))
torch.save(out, out_p + '.part')
import os; os.replace(out_p + '.part', out_p)
print('MAKE_START21', out_p, 'step', out['step'], 'keys', sorted(out), 'distance from base', out['start21']['rel_distance_from_base'], 'bytes', os.path.getsize(out_p))
