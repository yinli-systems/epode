#!/usr/bin/env python3
"""Lean f16 export for the mid41 evals (2026-11-21): reads the 1,000-step training checkpoints directly (mmap, one tensor at
a time) and writes only two files, so the disk peak is 2 x 14 GB instead of 4 x 14 GB:
  <outdir>/s<S>.f16.pt   the step-S model in f16
  <outdir>/a<S>.f16.pt   the equal-weight mean of the given checkpoints (fp32 sum, stored as f16)
Non-float tensors are taken from the step-S checkpoint and must be equal across inputs.
usage: export41.py <outdir> <S> <ckpt_S.pt> [<older ckpt.pt> ...]"""
import sys, torch
out, S, *ins = sys.argv[1:]
cks = [torch.load(p, map_location='cpu', mmap=True, weights_only=False) for p in ins]
sds = [c['model'] for c in cks]; keys = list(sds[0])
assert all(list(sd) == keys for sd in sds[1:]), 'key lists differ'
single = {}; mean = {}
for k in keys:
    v = sds[0][k]
    if torch.is_floating_point(v):
        single[k] = v.half()
        acc = v.float().clone()
        for sd in sds[1:]: acc += sd[k].float()
        mean[k] = (acc / len(sds)).half()
    else:
        assert all(torch.equal(v, sd[k]) for sd in sds[1:]), f'non-float tensor {k} differs'
        single[k] = v; mean[k] = v
torch.save(dict(model=single, step=cks[0].get('step')), f'{out}/s{S}.f16.pt')
if len(sds) >= 2:
    torch.save(dict(model=mean, step=cks[0].get('step'), mean_of=ins), f'{out}/a{S}.f16.pt')
print('EXPORT41_OK', S, len(sds), 'inputs', flush=True)
