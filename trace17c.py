#!/usr/bin/env python3
"""Split a profiled training trace into the forward/backward phase and the optimizer phase (clip + NorMuon with
Newton-Schulz + AdamW + router-bias update), and list the optimizer phase's kernels.
The optimizer phase starts at the first clip_grad_norm kernel (multi_tensor LpNorm) and ends at the next train-only
kernel (MoE gather, FlashAttention forward, fused CE).
usage: trace17c.py trace.json [--steps 4] [--top 25]"""
import argparse, collections, json, re
ap = argparse.ArgumentParser(); ap.add_argument('trace'); ap.add_argument('--steps', type=int, default=4); ap.add_argument('--top', type=int, default=25)
a = ap.parse_args()
ev = json.load(open(a.trace))['traceEvents']
gpu = sorted((e for e in ev if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')), key=lambda e: e['ts'])
OPT = re.compile(r'LpNormFunctor'); TRAIN = re.compile(r'^_gather2|flash_attncuteflash_fwd|^_ce$|^_fwd$')
phase = 'train'; t = collections.defaultdict(float); by = {'train': collections.defaultdict(float), 'opt': collections.defaultdict(float)}
cnt = {'train': collections.Counter(), 'opt': collections.Counter()}; spans = []; start = None
for e in gpu:
    n = e['name']
    if phase == 'train' and OPT.search(n):
        phase = 'opt'; start = e['ts']
    elif phase == 'opt' and TRAIN.search(n):
        phase = 'train'; spans.append((e['ts'] - start) / 1e6)
    t[phase] += e['dur']; by[phase][n] += e['dur']; cnt[phase][n] += 1
tot = sum(t.values())
print(f'GPU kernel time per step: train {t["train"] / 1e6 / a.steps:.3f} s, optimizer {t["opt"] / 1e6 / a.steps:.3f} s ({100 * t["opt"] / tot:.1f}%)')
print('optimizer phase wall spans (s):', [round(s, 3) for s in spans])
print(f'{"ms/step":>8} {"calls/step":>10} {"mean_us":>8}  optimizer-phase kernel')
for n, d in sorted(by['opt'].items(), key=lambda x: -x[1])[:a.top]:
    print(f'{d / 1e3 / a.steps:8.1f} {cnt["opt"][n] / a.steps:10.0f} {d / cnt["opt"][n]:8.0f}  {n[:130]}')
g = lambda rx, ph: sum(d for n, d in by[ph].items() if re.search(rx, n)) / 1e3 / a.steps
print(f'optimizer phase: nvjet GEMM {g("nvjet", "opt"):.1f} ms/step, triton {g("triton", "opt"):.1f}, aten elementwise/other {t["opt"] / 1e3 / a.steps - g("nvjet", "opt") - g("triton", "opt"):.1f}')
print(f'train phase: nvjet GEMM {g("nvjet", "train"):.1f} ms/step')
