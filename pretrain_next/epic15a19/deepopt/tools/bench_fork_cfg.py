#!/usr/bin/env python3
"""deepopt: tile configs of the deepopt_fork kernels (forward 2 BF16 outputs / n2 with add + FP32 + 2 BF16; backward 2 BF16 grads
/ n2 with FP32 + 2 BF16 + residual), M = 49152 (micro 12), D = 3072. Prints median us and effective GB/s; checks every config
gives bit-identical outputs to the first (only the tiling changes). One GPU."""
import json, sys, itertools
import torch
sys.path.insert(0, '/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner')
import deepopt_fork as F

M, D = 49152, 3072
x = (torch.randn(M, D, device='cuda') * 1.7).bfloat16(); a = (torch.randn(M, D, device='cuda') * .3).bfloat16()
w = (torch.rand(D, device='cuda') * .6 + .2)
g1, g2 = [torch.randn(M, D, device='cuda').bfloat16() * 1e-3 for _ in range(2)]
g32 = torch.randn(M, D, device='cuda') * 1e-4


def tm(fn, n=15):
    for _ in range(3): fn()
    ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) * 1e3)
    ts.sort(); return ts[len(ts) // 2]


out = dict(fwd_n1={}, fwd_n2={}, bwd_n1={}, bwd_n2={})
ref = {}
for br, wp in itertools.product((1, 2, 4), (4, 8, 16)):
    k = f'br{br}_w{wp}'
    r1 = F._launch_fwd(x, None, w, 2, False, br, wp); r2 = F._launch_fwd(x, a, w, 2, True, br, wp)
    if 'f1' not in ref: ref['f1'], ref['f2'] = r1, r2
    same = bool(torch.equal(r1[2][0], ref['f1'][2][0]) and torch.equal(r2[1], ref['f2'][1]) and torch.equal(r2[2][0], ref['f2'][2][0]))
    t1 = tm(lambda: F._launch_fwd(x, None, w, 2, False, br, wp)); t2 = tm(lambda: F._launch_fwd(x, a, w, 2, True, br, wp))
    out['fwd_n1'][k] = dict(us=round(t1, 1), GBs=round(M * D * 6 / t1 / 1e3, 0), same=same)
    out['fwd_n2'][k] = dict(us=round(t2, 1), GBs=round(M * D * 14 / t2 / 1e3, 0), same=same)
rstd = ref['f1'][3]
for rows, br, wp in itertools.product((4, 8, 16, 32), (1, 2, 4), (8, 16)):
    if br > rows: continue
    k = f'rows{rows}_br{br}_w{wp}'
    b1 = F._launch_bwd(x, w, rstd, [g1, g2], None, None, rows, br, wp); b2 = F._launch_bwd(x, w, rstd, [g1, g2], g32, a, rows, br, wp)
    if 'b1' not in ref: ref['b1'], ref['b2'] = b1, b2
    same = bool(torch.equal(b1[0], ref['b1'][0]) and torch.equal(b2[0], ref['b2'][0]))
    dwd = float((b2[1] - ref['b2'][1]).abs().max())
    t1 = tm(lambda: F._launch_bwd(x, w, rstd, [g1, g2], None, None, rows, br, wp))
    t2 = tm(lambda: F._launch_bwd(x, w, rstd, [g1, g2], g32, a, rows, br, wp))
    out['bwd_n1'][k] = dict(us=round(t1, 1), GBs=round(M * D * 8 / t1 / 1e3, 0), dx_same=same, dw_maxdiff=dwd)
    out['bwd_n2'][k] = dict(us=round(t2, 1), GBs=round(M * D * 14 / t2 / 1e3, 0), dx_same=same)
for kk in out:
    best = min(out[kk], key=lambda c: out[kk][c]['us'])
    out[kk]['best'] = best
print(json.dumps(out, indent=1))
