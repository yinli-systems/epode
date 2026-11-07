#!/usr/bin/env python3
"""Average model weights (and MoE balancing biases) of several checkpoints into one model-only checkpoint.
usage: avg_ckpt14.py <out.pt> <ckpt> [<ckpt> ...]"""
import sys, torch
out, cks = sys.argv[1], sys.argv[2:]
acc = None
for ck in cks:
    sd = torch.load(ck, map_location='cpu', weights_only=False, mmap=True)['model']
    if acc is None:
        acc = {k: v.float().clone() if v.is_floating_point() else v.clone() for k, v in sd.items()}
    else:
        for k, v in sd.items():
            if v.is_floating_point():
                acc[k] += v.float()
for k, v in acc.items():
    if v.is_floating_point():
        acc[k] = v / len(cks)
ref = torch.load(cks[-1], map_location='cpu', weights_only=False, mmap=True)['model']
torch.save(dict(model={k: acc[k].to(ref[k].dtype) for k in acc}, step=-1, averaged=cks), out)
print('AVG', out, len(cks))
