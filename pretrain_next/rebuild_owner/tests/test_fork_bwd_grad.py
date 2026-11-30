#!/usr/bin/env python3
"""deepopt_fork backward: error of dx (BF16 output) and dw against an FP64 reference of the same maths, for the current
config (rows32_br1_w16) and candidates; n1 (2 BF16 grads) and n2 (FP32 + 2 BF16 grads + residual). Reports per-element
max and mean relative error (|dx-ref| / max(|ref|, 1e-6*rms)) and the fraction of elements that differ from the current config."""
import json, sys, torch
sys.path.insert(0, '/opt/pretrain_next/epic15a19_20261129/deepopt/code_owner')
import deepopt_fork as F
M, D = 57344, 3072
res = {}
import os
SEEDS = [int(v) for v in os.environ.get('SEEDS', '7,8').split(',')]
CFGS = [tuple(int(t) for t in c.split('.')) for c in os.environ.get('CFGS', '32.1.16,32.4.16,16.4.16,8.4.16,32.2.16').split(',')]
for seed in SEEDS:
    torch.manual_seed(seed)
    x = (torch.randn(M, D, device='cuda') * 1.7).bfloat16(); a = (torch.randn(M, D, device='cuda') * 1e-3).bfloat16()
    w = (torch.rand(D, device='cuda') * .6 + .2)
    g1, g2 = [torch.randn(M, D, device='cuda').bfloat16() * 1e-3 for _ in range(2)]
    g32 = torch.randn(M, D, device='cuda') * 1e-4
    rstd = F._launch_fwd(x, None, w, 2, False)[3]
    def ref(n2):
        out_dx = torch.empty(M, D, dtype=torch.float64, device='cuda'); dw = torch.zeros(D, dtype=torch.float64, device='cuda')
        for s in range(0, M, 8192):
            xs = x[s:s+8192].double(); r = rstd[s:s+8192].double()[:, None]
            g = g1[s:s+8192].double() + g2[s:s+8192].double() + (g32[s:s+8192].double() if n2 else 0)
            xh = xs * r; gw = g * w.double()
            c = (gw * xh).sum(1, keepdim=True) / D
            dx = r * (gw - xh * c) + (a[s:s+8192].double() if n2 else 0)
            out_dx[s:s+8192] = dx; dw += (g * xh).sum(0)
        return out_dx, dw
    R = {n2: ref(n2) for n2 in (False, True)}
    cur = {}
    for cfg in CFGS:
        for n2 in (False, True):
            dx, dw = F._launch_bwd(x, w, rstd, [g1, g2], g32 if n2 else None, a if n2 else None, *cfg)
            rdx, rdw = R[n2]
            sc = rdx.abs().clamp(min=1e-6 * float(rdx.pow(2).mean().sqrt()))
            e = (dx.double() - rdx).abs() / sc
            k = f'seed{seed}_{"n2" if n2 else "n1"}_rows{cfg[0]}_br{cfg[1]}_w{cfg[2]}'
            if cfg == (32, 1, 16): cur[n2] = dx
            res[k] = dict(dx_rel_max=float(e.max()), dx_rel_mean=float(e.mean()), dx_abs_err_mean=float((dx.double() - rdx).abs().mean()),
                          dw_rel_max=float(((dw.double() - rdw).abs() / rdw.abs().clamp(min=1e-12)).max()),
                          frac_diff_vs_current=float((dx != cur[n2]).float().mean()))
            print(json.dumps({k: res[k]}), flush=True)
