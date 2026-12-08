#!/usr/bin/env python3
"""deepopt: TE MXFP8 recipes for C's o (3072 -> 3072) and sw2 (1536 -> 3072) projections at M = 49152 (micro 12):
current 'mxfp8_fwd' (MXFP8 forward, BF16 dgrad + wgrad) vs 'mxfp8' (MXFP8 forward, dgrad and wgrad, as qg / sw13 / dense use).
Same setup as te_hook_eval: bf16 weights, fuse_wgrad_accumulation into an FP32 main_grad, weight quantised once
(is_first_microbatch=False afterwards). Reports fwd+bwd time (AB/BA) and the error of y / dx / dW against an FP32 reference
(relative L2), next to the same errors of the current recipe. One GPU."""
import json
import torch
import transformer_engine.pytorch as te
from transformer_engine.common import recipe as R

torch.manual_seed(0)
M = 49152
res = {}
for name, K, N in (('o', 3072, 3072), ('sw2', 1536, 3072)):
    w32 = torch.randn(N, K, device='cuda') * (1.0 / K ** .5)
    x32 = torch.randn(M, K, device='cuda')
    g32 = torch.randn(M, N, device='cuda') * 1e-3
    y_ref = x32 @ w32.t(); dx_ref = g32 @ w32; dw_ref = g32.t() @ x32
    out = {}
    lins = {}
    for prec, rec in (('mxfp8_fwd', R.MXFP8BlockScaling(backward_override='high_precision')), ('mxfp8', R.MXFP8BlockScaling())):
        lin = te.Linear(K, N, bias=False, params_dtype=torch.bfloat16, device='cuda', fuse_wgrad_accumulation=True)
        with torch.no_grad():
            lin.weight.copy_(w32.bfloat16())
        lin.weight.main_grad = torch.zeros(N, K, device='cuda', dtype=torch.float32)
        lins[prec] = (lin, rec)

        def run(first, lin=lin, rec=rec):
            x = x32.bfloat16().requires_grad_()
            with te.autocast(enabled=True, recipe=rec):
                y = lin(x, is_first_microbatch=first)
            y.backward(g32.bfloat16())
            return y, x.grad
        lin.weight.main_grad.zero_()
        y, dx = run(True)
        dw = lin.weight.main_grad.clone()
        rel = lambda a, b: float((a.float() - b).norm() / b.norm())
        out[prec] = dict(rel_l2_y=rel(y, y_ref), rel_l2_dx=rel(dx, dx_ref), rel_l2_dw=rel(dw, dw_ref))
    ts = {p: [] for p in lins}
    for r in range(6):
        for prec in (list(lins) if r % 2 == 0 else list(lins)[::-1]):
            lin, rec = lins[prec]
            for _ in range(2):
                x = x32.bfloat16().requires_grad_()
                with te.autocast(enabled=True, recipe=rec):
                    y = lin(x, is_first_microbatch=False)
                y.backward(g32.bfloat16())
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            x = x32.bfloat16().requires_grad_()
            a.record()
            with te.autocast(enabled=True, recipe=rec):
                y = lin(x, is_first_microbatch=False)
            y.backward(g32.bfloat16())
            b.record(); torch.cuda.synchronize(); ts[prec].append(a.elapsed_time(b))
    for p in ts:
        v = sorted(ts[p]); out[p]['fwd_bwd_ms_median'] = round(v[len(v) // 2], 3)
    res[name] = out
print(json.dumps(res, indent=1))
