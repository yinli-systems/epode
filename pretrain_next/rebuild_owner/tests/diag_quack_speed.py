#!/usr/bin/env python3
"""Why is rebuilt QuACK slower than Triton? Per key: host wall per call, CUDA-event time (5 calls), and pure GPU
kernel time from torch.profiler (quack gemm kernel vs Triton _gmm_fwd vs bincount/cumsum helpers)."""
import json, sys, time, torch
from torch.profiler import profile, ProfilerActivity
import quack_rowscale as Q, tilemap_adapter as T
from fp8_grouped import quant_rows, gmm_fwd as tg, tile_experts, TILE
dev = 'cuda'; E, k = 80, 2
def layout(NT):
    ci = torch.full((E,), NT * k // E); ci[0] += NT * k - int(ci.sum())
    pc = ((ci + TILE - 1) // TILE * TILE).clamp(min=TILE); Mp = NT * k + TILE * E
    pend = pc.cumsum(0); pend[-1] = Mp
    return Mp, tile_experts(pend.to(torch.int32).to(dev), Mp)
def run(cfg, *a):
    if cfg == 'B': return Q.gmm_fwd(*a)
    o = Q.row_column_scale; Q.row_column_scale = T.GeometryOnly(cfg, o)
    try: return Q.gmm_fwd(*a)
    finally: Q.row_column_scale = o
out = {}
for key, cfg in [('75776,1536,3072,80', 'M256N256'), ('75776,3072,768,80', 'B'), ('75776,768,3072,80', 'M256N256')] + \
        [('75776,768,3072,80', c) for c in ('B', 'N128', 'M256N128', 'CLC_B')]:
    M, N, Kd, _ = map(int, key.split(',')); Mp, te = layout((M - TILE * E) // k)
    aq, sa = quant_rows(torch.randn(Mp, Kd, device=dev).bfloat16()); w = (torch.randn(E * N, Kd, device=dev) * .02).bfloat16()
    bq, sb = quant_rows(w); bq = bq.view(E, N, Kd); sb = sb.view(E, N)
    args = (aq, sa, bq, sb, te)
    for _ in range(3): run(cfg, *args); tg(*args)
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(20): run(cfg, *args)
    host_q = (time.perf_counter() - t0) / 20 * 1e3; torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20): tg(*args)
    host_t = (time.perf_counter() - t0) / 20 * 1e3; torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(10): run(cfg, *args); tg(*args)
        torch.cuda.synchronize()
    ker = {}
    for e in p.key_averages():
        if e.device_type.name == 'CUDA' or getattr(e, 'self_device_time_total', 0):
            ker[e.key[:70]] = round(e.self_device_time_total / 10 / 1e3, 4)
    out[f'{key}|{cfg}'] = dict(host_ms_quack=round(host_q, 3), host_ms_triton=round(host_t, 3), kernels_ms=ker)
    print(json.dumps({f'{key}|{cfg}': out[f'{key}|{cfg}']}), flush=True)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
