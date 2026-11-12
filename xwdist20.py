#!/usr/bin/env python3
"""Distance between two exported models (xw20.py export): relative L2 distance |a-b| / |a| overall and per parameter group.
usage: xwdist20.py <a.f16.pt> <b.f16.pt> [...more pairs as a b]"""
import collections, json, sys, torch
torch.set_num_threads(4)


def group(k):
    if 'emb' in k: return 'embedding'
    if k.endswith('router'): return 'router'
    if 'attn' in k or 'att.' in k: return 'attention'
    if 'ffn' in k or 'expert' in k or 'mlp' in k: return 'experts'
    return 'other'


args = sys.argv[1:]
for a, b in zip(args[0::2], args[1::2]):
    A = torch.load(a, map_location='cpu', weights_only=False, mmap=True)['model']; B = torch.load(b, map_location='cpu', weights_only=False, mmap=True)['model']
    d = collections.defaultdict(lambda: [0.0, 0.0, 0])
    for k, v in A.items():
        if not v.is_floating_point(): continue
        x, y = v.float(), B[k].float(); g = d[group(k) if v.dim() >= 2 else 'norms/scalars/biases']
        g[0] += float((x - y).pow(2).sum()); g[1] += float(x.pow(2).sum()); g[2] += v.numel()
    tot = [sum(g[i] for g in d.values()) for i in range(3)]
    out = {k: round((g[0] / g[1]) ** 0.5, 5) for k, g in sorted(d.items())}
    print('XWDIST', a.split('/')[-1], b.split('/')[-1], 'all', round((tot[0] / tot[1]) ** 0.5, 5), json.dumps(out), flush=True)
