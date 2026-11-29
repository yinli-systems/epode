#!/usr/bin/env python3
"""Top GPU kernels by total time per step (name, ms/step, calls/step, mean us). usage: trace_top.py TRACE.json STEPS [N] [--nogemm]"""
import json, sys, collections
t = json.load(open(sys.argv[1])); steps = int(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 60
nog = '--nogemm' in sys.argv
k = [e for e in t['traceEvents'] if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]
tot = sum(e['dur'] for e in k); d = collections.Counter(); c = collections.Counter()
for e in k:
    nm = e['name'][:140]; d[nm] += e['dur']; c[nm] += 1
print('total %.3f s/step' % (tot / steps / 1e6))
for nm, v in d.most_common():
    l = nm.lower()
    if nog and ('nvjet' in l or 'gmm_fwd' in l or 'deep_gemm' in l or 'flash' in l): continue
    print('%7.1f ms %5.2f%% %6d x %7.1f us  %s' % (v / steps / 1e3, 100 * v / tot, c[nm] // steps, v / c[nm], nm)); n -= 1
    if n <= 0: break
