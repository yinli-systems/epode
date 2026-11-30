#!/usr/bin/env python3
"""deepopt: deepopt_ns.newton_schulz_dp vs kf17_opt.newton_schulz17 on C's NorMuon shapes (bit equality + time)."""
import json, sys
import torch
sys.path[:0] = ['/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner', '/opt/b300-deepopt-20261120-0830/releases/final24_v3']
from kf17_opt import newton_schulz17
from deepopt_ns import newton_schulz_dp
shapes = {'expert_w13': (160, 768, 3072), 'expert_w2': (80, 3072, 768), 'shared_w2': (1, 3072, 1536), 'dense_w13': (2, 9216, 3072), 'qg': (2, 3072, 3072)}
res = {}
def tm(fn, n=10):
    for _ in range(2): fn()
    ts = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
    ts.sort(); return round(ts[len(ts) // 2], 3)
for name, shp in shapes.items():
    u = (torch.randn(shp, device='cuda') * 1e-3).bfloat16()
    o1, o2 = newton_schulz17(u), newton_schulz_dp(u)
    d = (o1.float() - o2.float()).abs()
    res[name] = dict(bit_identical=bool(torch.equal(o1, o2)), same_layout=o1.stride() == o2.stride(), max_abs=float(d.max()),
                     n_diff=int((d > 0).sum()), ms_orig=tm(lambda: newton_schulz17(u)), ms_dp=tm(lambda: newton_schulz_dp(u)))
print(json.dumps(res, indent=1))
