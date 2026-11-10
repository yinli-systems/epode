#!/usr/bin/env python3
"""Per-kernel table of a torch.profiler Chrome trace (companion of trace17.py): every GPU kernel by total time, with
calls per optimizer step, mean duration and share, so the memory-bound part of the step can be named kernel by kernel.
usage: trace17b.py trace.json [--steps 4] [--top 70] [--grep REGEX]"""
import argparse, collections, json, re
ap = argparse.ArgumentParser(); ap.add_argument('trace'); ap.add_argument('--steps', type=int, default=4); ap.add_argument('--top', type=int, default=70)
ap.add_argument('--grep', default='')
a = ap.parse_args()
ev = json.load(open(a.trace))['traceEvents']
gpu = [e for e in ev if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]
tot = collections.defaultdict(float); cnt = collections.Counter()
for e in gpu:
    n = e['name']; tot[n] += e['dur']; cnt[n] += 1
allt = sum(tot.values())
KIND = [('gemm_dense', r'nvjet|gemm|cublas|sgemm|xmma'), ('gemm_grouped', r'cutlass|grouped|Gemm'), ('triton_pointwise', r'triton_poi'),
        ('triton_reduction', r'triton_(red|per)'), ('triton_other', r'triton'), ('flash_attn', r'flash|fa4|cute|attention'),
        ('memcpy', r'Memcpy|memcpy|Memset'), ('index_gather', r'index|gather|scatter|take|sort|topk|histc|cumsum'), ('elementwise_aten', r'elementwise|unary|binary|Functor|copy_kernel|fill')]
def kind(n):
    for k, p in KIND:
        if re.search(p, n, re.I):
            return k
    return 'other'
bk = collections.defaultdict(float)
for n, t in tot.items():
    bk[kind(n)] += t
print(f'GPU kernel time {allt / 1e6 / a.steps:.3f} s per step over {a.steps} steps, {len(tot)} distinct kernels')
for k, t in sorted(bk.items(), key=lambda x: -x[1]):
    print(f'  {k:18s} {t / 1e6 / a.steps:7.3f} s/step {100 * t / allt:5.1f}%')
print(f'{"ms/step":>8} {"share":>6} {"calls/step":>10} {"mean_us":>8}  kernel')
rows = sorted(tot.items(), key=lambda x: -x[1])
if a.grep:
    rows = [r for r in rows if re.search(a.grep, r[0], re.I)]
for n, t in rows[:a.top]:
    print(f'{t / 1e3 / a.steps:8.1f} {100 * t / allt:5.1f}% {cnt[n] / a.steps:10.0f} {t / cnt[n]:8.0f}  {n[:150]}')
