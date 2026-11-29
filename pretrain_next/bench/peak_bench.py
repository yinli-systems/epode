#!/usr/bin/env python3
"""Achievable peak of this GPU under its power cap: large square BF16 GEMM, FP8 (e4m3, tensorwise scale) GEMM, MXFP8 via
Transformer Engine, and HBM copy bandwidth. These are the denominators for an honest MFU (bench/mfu_report.py).
Run one copy per GPU at the same time (both GPUs loaded, as in training). usage: peak_bench.py OUT.json"""
import json, sys, time
import torch

torch.backends.cuda.matmul.allow_tf32 = False


def bench(fn, sec=8.0):
    for _ in range(5): fn()
    torch.cuda.synchronize(); n, t = 0, time.perf_counter()
    while time.perf_counter() - t < sec:
        for _ in range(10): fn()
        torch.cuda.synchronize(); n += 10
    return (time.perf_counter() - t) / n


out = dict(gpu=torch.cuda.get_device_name())
for S in (8192, 16384):
    a = torch.randn(S, S, device='cuda', dtype=torch.bfloat16); b = torch.randn(S, S, device='cuda', dtype=torch.bfloat16)
    t = bench(lambda: a @ b); out[f'bf16_{S}_tflops'] = round(2 * S ** 3 / t / 1e12, 1)
    a8, b8 = a.to(torch.float8_e4m3fn), b.to(torch.float8_e4m3fn).t().contiguous().t()
    one = torch.ones((), device='cuda')
    t = bench(lambda: torch._scaled_mm(a8, b8, scale_a=one, scale_b=one, out_dtype=torch.bfloat16))
    out[f'fp8_{S}_tflops'] = round(2 * S ** 3 / t / 1e12, 1)
    del a, b, a8, b8
try:
    import transformer_engine.pytorch as te
    from transformer_engine.common import recipe as R
    S = 16384
    lin = te.Linear(S, S, bias=False, params_dtype=torch.bfloat16, device='cuda')
    x = torch.randn(S, S, device='cuda', dtype=torch.bfloat16)
    with torch.no_grad():
        def f():
            with te.autocast(enabled=True, recipe=R.MXFP8BlockScaling()):
                lin(x, is_first_microbatch=False)
        with te.autocast(enabled=True, recipe=R.MXFP8BlockScaling()):
            lin(x, is_first_microbatch=True)
        t = bench(f); out['te_mxfp8_16384_fwd_tflops_incl_act_quant'] = round(2 * S ** 3 / t / 1e12, 1)
except Exception as e:
    out['te_mxfp8'] = f'{type(e).__name__}: {str(e)[:80]}'
x = torch.empty(2 ** 31, device='cuda', dtype=torch.uint8); y = torch.empty_like(x)
t = bench(lambda: y.copy_(x), 4.0); out['hbm_copy_TBps'] = round(2 * x.numel() / t / 1e12, 2)
print(json.dumps(out), flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
