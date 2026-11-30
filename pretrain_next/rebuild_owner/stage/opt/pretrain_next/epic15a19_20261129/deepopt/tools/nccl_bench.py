#!/usr/bin/env python3
"""deepopt: the step-boundary collectives of the C pair run at their real sizes, under the NCCL env of the caller.
  reduce_scatter (in place) of the FP32 grad flat: 2 x 7,458,521,088 elements
  all_gather (in place) of the FP8 expert payload: 2 x 13,589,544,960 bytes; BF16 working copies: 2 x 663,748,608 elements
Median of 5 after 1 warmup, CUDA events on the current stream. torchrun --nproc_per_node=2 nccl_bench.py TAG"""
import json, os, sys, time
import torch, torch.distributed as dist

tag = sys.argv[1] if len(sys.argv) > 1 else 'default'
rank = int(os.environ['RANK']); torch.cuda.set_device(rank)
dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
G, Q, S = 7458521088, 13589544960, 663748608
flat = torch.ones(2 * G, dtype=torch.float32, device='cuda')
pay = torch.zeros(2 * Q, dtype=torch.uint8, device='cuda')
sfl = torch.zeros(2 * S, dtype=torch.bfloat16, device='cuda')
ops = {
    'reduce_scatter_grad': lambda: dist.reduce_scatter_tensor(flat[rank * G:(rank + 1) * G], flat, op=dist.ReduceOp.SUM),
    'all_gather_payload': lambda: dist.all_gather_into_tensor(pay, pay[rank * Q:(rank + 1) * Q]),
    'all_gather_bf16': lambda: dist.all_gather_into_tensor(sfl, sfl[rank * S:(rank + 1) * S]),
    'reduce_x2_grad_orig': lambda: [dist.reduce(flat[r * G:(r + 1) * G], dst=r, op=dist.ReduceOp.SUM) for r in range(2)],
}
res = {}
for name, fn in ops.items():
    ts = []
    for i in range(6):
        dist.barrier(); torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        if i: ts.append(a.elapsed_time(b))
        if name.startswith('reduce'):
            flat.fill_(1.0)
    ts.sort(); res[name] = dict(median_ms=round(ts[len(ts) // 2], 2), min_ms=round(ts[0], 2), max_ms=round(ts[-1], 2))
if rank == 0:
    env = {k: v for k, v in os.environ.items() if k.startswith('NCCL_')}
    print(json.dumps(dict(event='nccl_bench', tag=tag, env=env, nccl=torch.cuda.nccl.version(), **res)), flush=True)
dist.destroy_process_group()
