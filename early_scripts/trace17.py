#!/usr/bin/env python3
"""Analyze a torch.profiler Chrome trace of training steps: where GPU time goes and where the GPU waits.
  1. GPU busy vs idle over the profiled window (union of all kernel + memcpy intervals), idle gaps by size
  2. GPU time per category (regex on kernel names) and top kernels by total time
  3. achieved model FLOP rate over the window, if --tokens and --flops-per-token are given
usage: trace17.py trace.json [--tokens N --flops-per-token F --peak 2.25e15]"""
import argparse, collections, json, re, sys
ap = argparse.ArgumentParser(); ap.add_argument('trace'); ap.add_argument('--tokens', type=float, default=0); ap.add_argument('--flops-per-token', type=float, default=0)
ap.add_argument('--peak', type=float, default=2.25e15); ap.add_argument('--top', type=int, default=30)
a = ap.parse_args()
ev = json.load(open(a.trace))['traceEvents']
gpu = [e for e in ev if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]
if not gpu:
    sys.exit('no GPU events in trace')
gpu.sort(key=lambda e: e['ts'])
t0, t1 = gpu[0]['ts'], max(e['ts'] + e['dur'] for e in gpu); span = t1 - t0
busy = 0.0; gaps = []; cur_s, cur_e = gpu[0]['ts'], gpu[0]['ts'] + gpu[0]['dur']
for e in gpu[1:]:
    s, d = e['ts'], e['ts'] + e['dur']
    if s > cur_e:
        busy += cur_e - cur_s; gaps.append(s - cur_e); cur_s, cur_e = s, d
    else:
        cur_e = max(cur_e, d)
busy += cur_e - cur_s
print(f'window {span / 1e6:.3f} s   GPU busy {busy / 1e6:.3f} s ({100 * busy / span:.1f}%)   idle {(span - busy) / 1e6:.3f} s')
bins = [(0, 10), (10, 100), (100, 1000), (1000, 10000), (10000, 1e12)]
for lo, hi in bins:
    g = [x for x in gaps if lo <= x < hi]
    print(f'  idle gaps {lo:>6.0f}-{hi:<8.0f} us: {len(g):7d} gaps, {sum(g) / 1e6:7.3f} s')
cats = [('moe grouped GEMM', r'grouped|GroupedGemm|_grouped_mm|ragged'), ('attention (FA4/flash)', r'flash|fmha|attn|FlashAttn'),
        ('dense GEMM', r'gemm|nvjet|xmma|cutlass|sm100_|sm90_|cublas'), ('triton fused', r'^triton_|triton'),
        ('newton-schulz / optimizer', r'foreach|multi_tensor|adam|lerp|Lerp'), ('copy / cast', r'copy|Memcpy|Memset|cast|convert|elementwise_kernel'),
        ('reduction', r'reduce|Reduce|norm'), ('index / scatter / gather', r'index|scatter|gather|histc|sort|Sort|radix|cumsum|nonzero|topk')]
by_cat = collections.Counter(); by_name = collections.Counter(); cnt = collections.Counter()
for e in gpu:
    n = e['name']; by_name[n] += e['dur']; cnt[n] += 1
    for c, pat in cats:
        if re.search(pat, n):
            by_cat[c] += e['dur']; break
    else:
        by_cat['other'] += e['dur']
tot = sum(by_cat.values())
print('\nGPU time by category (sum of kernel durations; overlapping streams can exceed busy time):')
for c, v in by_cat.most_common():
    print(f'  {c:28s} {v / 1e6:8.3f} s  {100 * v / tot:5.1f}%')
print(f'\ntop {a.top} kernels by total time:')
for n, v in by_name.most_common(a.top):
    print(f'  {v / 1e6:7.3f} s  {100 * v / tot:5.1f}%  x{cnt[n]:6d}  avg {v / cnt[n]:8.1f} us  {n[:110]}')
if a.tokens and a.flops_per_token:
    f = a.tokens * a.flops_per_token
    print(f'\nmodel FLOPs {f:.3e} over {span / 1e6:.3f} s: {f / (span / 1e6) / 1e12:.0f} TFLOP/s = {100 * f / (span / 1e6) / a.peak:.1f}% of peak'
          f'   (over GPU-busy time only: {100 * f / (busy / 1e6) / a.peak:.1f}%)')
