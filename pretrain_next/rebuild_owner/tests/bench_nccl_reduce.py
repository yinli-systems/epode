#!/usr/bin/env python3
"""Step-boundary FP32 gradient reduce on 2xB300 as v3 issues it (dist.reduce of contiguous slices of the flat FP32 grad
buffer, dst alternating, ~30 GB per rank), under the NCCL env of the caller. Reports GB/s and ms per 15 GB slice pair and
checks the 2-rank sum bit-exact against a local a+b. usage: torchrun --nproc_per_node=2 bench_nccl_reduce.py TAG"""
import json, os, sys, time, torch, torch.distributed as dist
dist.init_process_group('nccl'); r = dist.get_rank(); torch.cuda.set_device(r)
n = int(os.environ.get('BENCH_ELEMS', str(3_750_000_000)))      # 15 GB fp32 per slice
g = torch.Generator(device='cuda').manual_seed(1000 + r)
x = torch.randn(n, device='cuda', generator=g)
other = torch.randn(n, device='cuda', generator=torch.Generator(device='cuda').manual_seed(1000 + 1 - r))
ref = (x + other) if r == 0 else None
y = x.clone(); dist.reduce(y, dst=0, op=dist.ReduceOp.SUM); torch.cuda.synchronize()
exact = bool(torch.equal(y.view(torch.int32), ref.view(torch.int32))) if r == 0 else None
del other, ref
ts = []
for i in range(6):
    torch.cuda.synchronize(); dist.barrier(); t = time.perf_counter()
    h0 = dist.reduce(x[: n // 2], dst=0, async_op=True); h1 = dist.reduce(x[n // 2:], dst=1, async_op=True); h0.wait(); h1.wait()
    torch.cuda.synchronize(); ts.append(time.perf_counter() - t)
ts = sorted(ts[1:])
if r == 0:
    print(json.dumps(dict(tag=sys.argv[1], env={k: os.environ.get(k) for k in ('NCCL_PROTO', 'NCCL_MIN_NCHANNELS', 'NCCL_MAX_NCHANNELS', 'NCCL_ALGO')},
                          gbytes=n * 4 / 1e9, ms_median=round(ts[len(ts) // 2] * 1e3, 2), GBps=round(n * 4 / 1e9 / ts[len(ts) // 2], 1), sum_bit_exact=exact)), flush=True)
dist.destroy_process_group()
