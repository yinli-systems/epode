#!/usr/bin/env python3
"""deepopt: CPU-only logic check of deepopt_route / deepopt_fork kernels in the Triton interpreter (TRITON_INTERPRET=1),
small shapes. Route: exact equality with the torch chain. Fork: against an FP64 composition (tolerances), incl. backward."""
import os, sys, json
os.environ['TRITON_INTERPRET'] = '1'
import torch
sys.path.insert(0, '/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner')
import deepopt_route as R
import deepopt_fork as F
torch.manual_seed(0)
res = {}
for name, N, E, k, T in (('r1', 512, 80, 2, 128), ('r2', 384, 80, 2, 128), ('r3', 256, 44, 3, 128)):
    s = torch.sigmoid(torch.randn(N, E)) + torch.randn(E) * .01
    if name == 'r2':
        s = (torch.rand(N, E) * 8).floor() / 8
    a = R.reference(s, k, T); b = R.route_impl(s.contiguous(), k, T)
    same_set = torch.equal(a[0].sort(-1).values, b[0].sort(-1).values)
    rows_a = torch.full((N, E), -1, dtype=torch.int64); rows_b = rows_a.clone(); tok = torch.arange(N).repeat_interleave(k)
    rows_a[tok, a[0].reshape(-1)] = a[2]; rows_b[tok, b[0].reshape(-1)] = b[2]
    res[name] = dict(set=bool(same_set), counts=bool(torch.equal(a[1], b[1])), src=bool(torch.equal(a[3], b[3])),
                     offs=bool(torch.equal(a[4], b[4])), inv_map=bool(torch.equal(rows_a, rows_b)))
M, D = 96, 384
x = (torch.randn(M, D) * 1.5).bfloat16(); a = (torch.randn(M, D) * .3).bfloat16(); w = torch.rand(D) + .3
xm, h32, hb, rstd = F._launch_fwd(x, a, w, 2, True)
xr = (x.float() + a.float()).bfloat16().double()
hr = xr * torch.rsqrt(xr.pow(2).mean(-1, keepdim=True) + F.EPS32) * w.double()
res['fork_fwd'] = dict(xm_exact=bool(torch.equal(xm, xr.bfloat16())), h32_maxrel=float(((h32.double() - hr).abs().max() / hr.abs().max())),
                       hb_eq_h32bf16=bool(torch.equal(hb[0], h32.bfloat16())) and bool(torch.equal(hb[1], h32.bfloat16())))
g1, g2 = torch.randn(M, D).bfloat16(), torch.randn(M, D).bfloat16(); g32 = torch.randn(M, D); gres = torch.randn(M, D).bfloat16()
dx, dw = F._launch_bwd(xm, w, rstd, [g1, g2], g32, gres, 8, 2, 4)
xd = xr.clone().requires_grad_(); wd = w.double().clone().requires_grad_()
hd = xd * torch.rsqrt(xd.pow(2).mean(-1, keepdim=True) + F.EPS32) * wd
(hd * (g1.double() + g2.double() + g32.double())).sum().backward()
dxr = xd.grad + gres.double()
res['fork_bwd'] = dict(dx_maxrel=float((dx.double() - dxr).abs().max() / dxr.abs().max()), dw_maxrel=float((dw.double() - wd.grad).abs().max() / wd.grad.abs().max()))
print(json.dumps(res, indent=1))
