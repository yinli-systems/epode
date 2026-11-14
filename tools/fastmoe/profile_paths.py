#!/usr/bin/env python3
"""Where the time goes in one port: torch.profiler top GPU kernels for (a) prefill forward 8 x 2048 and 32 x 512 tokens and
(b) one fused decode step (eager, same kernels as the CUDA graph) at batch 1 and 32 after a 256-token prompt; plus the
graph replay time per step. usage: profile_paths.py <port dir> <ckpt.f16.pt>"""
import sys, time
import torch
from torch.profiler import profile, ProfilerActivity
sys.path.insert(0, sys.argv[1]); import modeling_epode as ME
R = '/opt/keyframe-v12-20261106'; sys.path.insert(1, R)
torch.backends.cuda.enable_cudnn_sdp(False)
import lm_eval17
model = lm_eval17.build_direct(sys.argv[2], R + '/kf7b65_cfg.json').eval()
g = torch.Generator().manual_seed(0)
ids = lambda b, n: torch.randint(1000, 31999, (b, n), generator=g).cuda()

def top(prof, n, reps, tag):
    ka = prof.key_averages()
    attr = 'self_device_time_total' if hasattr(ka[0], 'self_device_time_total') else 'self_cuda_time_total'
    rows = sorted([e for e in ka if getattr(e, attr, 0) > 0], key=lambda e: -getattr(e, attr))
    tot = sum(getattr(e, attr) for e in rows) / reps / 1000
    print(f'PROFILE {tag}: GPU kernel time {tot:.2f} ms per call, {sum(e.count for e in rows) / reps:.0f} kernels per call', flush=True)
    for e in rows[:n]:
        print(f'  {getattr(e, attr) / reps / 1000:8.3f} ms  x{e.count / reps:5.0f}  {e.key[:110]}', flush=True)

with torch.no_grad():
    for b, n in ((8, 2048), (32, 512)):
        x = ids(b, n); model(input_ids=x, use_cache=False); torch.cuda.synchronize()
        t = time.time(); model(input_ids=x, use_cache=False).logits; torch.cuda.synchronize(); wall = time.time() - t
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            model(input_ids=x, use_cache=False); torch.cuda.synchronize()
        print(f'PREFILL {b}x{n}: wall {1000 * wall:.1f} ms, {b * n / wall:.0f} tok/s', flush=True)
        top(prof, 18, 1, f'prefill {b}x{n}')
    for B in (1, 32):
        x = ids(B, 256); am = torch.ones_like(x)
        o = model(input_ids=x, attention_mask=am, use_cache=True, logits_to_keep=1)
        st = model._static_state(x, am, 80, o.past_key_values, o.logits[:, -1].argmax(-1)); del o
        model._fused_prepare()
        for _ in range(3): model._fused_step(st)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(4): model._fused_step(st)
            torch.cuda.synchronize()
        top(prof, 16, 4, f'fused step B={B}')
        gr = torch.cuda.CUDAGraph()
        s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s_): model._fused_step(st)
        torch.cuda.current_stream().wait_stream(s_)
        with torch.cuda.graph(gr): model._fused_step(st)
        for _ in range(3): gr.replay()
        torch.cuda.synchronize(); t = time.time()
        for _ in range(40): gr.replay()
        torch.cuda.synchronize(); dt = (time.time() - t) / 40
        print(f'GRAPH fused step B={B}: {1000 * dt:.2f} ms per step, {B / dt:.0f} tok/s', flush=True)
print('PROFILE_DONE', flush=True)
