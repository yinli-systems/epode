#!/usr/bin/env python3
"""Merge the per-rank shards of a pair-mode checkpoint (train_text13_pair.py) into one standard checkpoint (CPU only).
Weights: owned fp32 masters from each rank + replicated tensors / buffers from rank 0 -> 'model' exactly as
train_text13.py saves it (keys checked against the owner map). Optimizer state stays per rank (resume uses the shards);
the merged file is for evaluation, export and souping.
usage: merge_pair_ckpt.py RUN/step_0001000.pt OUT.pt
"""
import glob, sys
import torch
base, out = sys.argv[1:3]
shards = sorted(glob.glob(f'{base}.rank*.pt'))
S = [torch.load(f, map_location='cpu', weights_only=False, mmap=True) for f in shards]
world = S[0]['world']
if len(S) != world or sorted(s['rank'] for s in S) != list(range(world)):
    raise SystemExit(f'need {world} shards, found {[f for f in shards]}')
owner = S[0]['owner']; model = {}
for s in S:
    for k, v in s['model'].items():
        if k in model:
            raise SystemExit(f'{k} present in two shards')
        model[k] = v
want = [n for n, r in owner.items()]
missing = [n for n in want if n not in model and not (n == 'head.weight' and 'emb.base.weight' in model)]
if missing:
    raise SystemExit(f'missing tensors: {missing[:5]}')
r0 = next(s for s in S if s['rank'] == 0)
torch.save(dict(model=model, step=r0['step'], cfg=r0.get('cfg'), rope=r0.get('rope'), merged_from=shards), out)
print('MERGED', out, len(model), 'tensors, step', r0['step'])
