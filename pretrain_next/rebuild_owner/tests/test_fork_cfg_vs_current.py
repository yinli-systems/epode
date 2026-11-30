#!/usr/bin/env python3
"""deepopt_fork tile configs at the v3 micro-14 shape (M=57344, D=3072) compared BIT-FOR-BIT with the CURRENT production
config (fwd br2_w4, bwd rows32_br1_w16): all outputs (BF16 copies, FP32 copy, rstd; dx and dw for backward), and timing."""
import json, sys, torch
sys.path.insert(0, '/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner')
import deepopt_fork as F
M, D = 57344, 3072
torch.manual_seed(7)
x = (torch.randn(M, D, device='cuda') * 1.7).bfloat16(); a = (torch.randn(M, D, device='cuda') * .3).bfloat16()
w = (torch.rand(D, device='cuda') * .6 + .2)
g1, g2 = [torch.randn(M, D, device='cuda').bfloat16() * 1e-3 for _ in range(2)]
g32 = torch.randn(M, D, device='cuda') * 1e-4
def flat(o):
    if isinstance(o, torch.Tensor): return [o]
    r = []
    for v in o: r += flat(v) if v is not None else []
    return r
def eq(p, q): return len(p) == len(q) and all(torch.equal(u, v) for u, v in zip(p, q))
def tm(fn, n=20):
    for _ in range(3): fn()
    ts = []
    for _ in range(n):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) * 1e3)
    ts.sort(); return round(ts[n // 2], 1)
res = {}
cf = (2, 4)
f1 = flat(F._launch_fwd(x, None, w, 2, False, *cf)); f2 = flat(F._launch_fwd(x, a, w, 2, True, *cf))
for br, wp in ((2, 4), (1, 4), (1, 8), (2, 8), (4, 4)):
    o1 = flat(F._launch_fwd(x, None, w, 2, False, br, wp)); o2 = flat(F._launch_fwd(x, a, w, 2, True, br, wp))
    res[f'fwd_br{br}_w{wp}'] = dict(bit_exact_vs_current=eq(o1, f1) and eq(o2, f2),
        us_n1=tm(lambda: F._launch_fwd(x, None, w, 2, False, br, wp)), us_n2=tm(lambda: F._launch_fwd(x, a, w, 2, True, br, wp)))
rstd = F._launch_fwd(x, None, w, 2, False, *cf)[3]
cb = (32, 1, 16)
b1 = flat(F._launch_bwd(x, w, rstd, [g1, g2], None, None, *cb)); b2 = flat(F._launch_bwd(x, w, rstd, [g1, g2], g32, a, *cb))
for rows, br, wp in ((32, 1, 16), (16, 1, 16), (32, 2, 16), (32, 4, 16), (16, 4, 16), (8, 4, 16), (32, 1, 8)):
    o1 = flat(F._launch_bwd(x, w, rstd, [g1, g2], None, None, rows, br, wp)); o2 = flat(F._launch_bwd(x, w, rstd, [g1, g2], g32, a, rows, br, wp))
    res[f'bwd_rows{rows}_br{br}_w{wp}'] = dict(bit_exact_vs_current=eq(o1, b1) and eq(o2, b2), dx_exact=torch.equal(o1[0], b1[0]) and torch.equal(o2[0], b2[0]),
        us_n1=tm(lambda: F._launch_bwd(x, w, rstd, [g1, g2], None, None, rows, br, wp)), us_n2=tm(lambda: F._launch_bwd(x, w, rstd, [g1, g2], g32, a, rows, br, wp)))
print(json.dumps(res, indent=1))
