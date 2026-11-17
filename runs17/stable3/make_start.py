#!/usr/bin/env python3
"""Start checkpoint for the continued pretraining from the best model (mxs, avg8 70.03).

train_text13 --init would restart every domain's reading position at zero and so re-read the rows the model has already
seen. This file therefore builds a --resume checkpoint: weights of mxs (cast to the dtypes of the training checkpoint),
the data positions and optimizer states of the pre-decay training state (stable_35500, same worker), step 0. The LR
warmup of the new run (2,000 steps from zero) lets the stale optimizer momentum wash out before the LR is large.
usage: make_start.py <stable_35500.pt> <mxs.f16.pt> <out step_0000000.pt>
"""
import sys, torch
base, best, out = sys.argv[1:4]
c = torch.load(base, map_location='cpu', mmap=True, weights_only=False)
m = torch.load(best, map_location='cpu', mmap=True, weights_only=False)['model']
assert list(c['model']) == list(m), 'key lists differ'
new = {}
for k, v in c['model'].items():
    assert v.shape == m[k].shape, k
    new[k] = m[k].to(v.dtype) if torch.is_floating_point(v) else v.clone()
k0 = [k for k in new if torch.is_floating_point(new[k]) and new[k].numel() > 1e6][3]
d = (new[k0].float() - c['model'][k0].float()).norm() / c['model'][k0].float().norm()
print('START_CHECK', k0, 'rel diff to stable_35500', round(float(d), 4), 'dtype', new[k0].dtype, 'reels domains', len(c['reels']['position']))
torch.save(dict(model=new, om=c['om'], oa=c['oa'], reels=c['reels'], step=0, cfg=c.get('cfg'), source=dict(weights=best, state=base)), out + '.tmp')
import os; os.replace(out + '.tmp', out); print('START_OK', out, os.path.getsize(out))
