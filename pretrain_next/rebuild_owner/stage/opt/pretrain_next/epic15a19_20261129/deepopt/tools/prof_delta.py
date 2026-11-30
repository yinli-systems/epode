#!/usr/bin/env python3
"""deepopt: per-category and per-phase GPU time difference between two analyze_trace.py reports (rank 0, ms per step).
Software-side attribution (kernel-name categories, profiler windows of 2 steps), not a hardware counter measurement.
usage: prof_delta.py BASE.json CAND.json [steps_per_window=2]"""
import json, sys
b = json.load(open(sys.argv[1]))['ranks'][0]; c = json.load(open(sys.argv[2]))['ranks'][0]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 2
cb = {r[0]: r[2] for r in b['categories']}; cc = {r[0]: r[2] for r in c['categories']}
rows = sorted(set(cb) | set(cc), key=lambda k: -(cb.get(k, 0) + cc.get(k, 0)))
print(f"{'category':40s} {'base':>9s} {'cand':>9s} {'delta':>9s}   (ms/step)")
for k in rows:
    x, y = cb.get(k, 0) * 1e3 / n, cc.get(k, 0) * 1e3 / n
    if max(x, y) >= 1:
        print(f"{k:40s} {x:9.1f} {y:9.1f} {y - x:+9.1f}")
print(f"{'span (2 steps -> per step)':40s} {b['span_s']*1e3/n:9.1f} {c['span_s']*1e3/n:9.1f} {(c['span_s']-b['span_s'])*1e3/n:+9.1f}")
print(f"{'summed kernel time':40s} {b['summed_s']*1e3/n:9.1f} {c['summed_s']*1e3/n:9.1f} {(c['summed_s']-b['summed_s'])*1e3/n:+9.1f}")
print(f"{'idle gaps':40s} {b['gap_total_s']*1e3/n:9.1f} {c['gap_total_s']*1e3/n:9.1f} {(c['gap_total_s']-b['gap_total_s'])*1e3/n:+9.1f}")
if 'phases' in b and 'phases' in c:
    print(f"\n{'phase (GPU summed)':40s} {'base':>9s} {'cand':>9s} {'delta':>9s}")
    for k in sorted(set(b['phases']) | set(c['phases'])):
        x = b['phases'].get(k, {}).get('gpu_summed_s', 0) * 1e3 / n; y = c['phases'].get(k, {}).get('gpu_summed_s', 0) * 1e3 / n
        if max(x, y) >= 0.5:
            print(f"{k:40s} {x:9.1f} {y:9.1f} {y - x:+9.1f}")
