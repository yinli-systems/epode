#!/usr/bin/env python3
"""CPU-side cost per op in a torch.profiler trace: for every thread, top-level cpu_op durations (ops not nested in another op)
summed by name, plus the busy fraction of the thread. Shows where the launch thread / autograd thread spend time.
usage: trace_cpu.py TRACE.json STEPS [N]"""
import json, sys, collections
t = json.load(open(sys.argv[1])); steps = int(sys.argv[2]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 30
ev = [e for e in t['traceEvents'] if e.get('ph') == 'X' and e.get('cat') in ('cpu_op', 'cuda_runtime', 'python_function', 'user_annotation')]
by = collections.defaultdict(list)
for e in ev: by[e['tid']].append(e)
for tid, L in sorted(by.items(), key=lambda kv: -sum(e['dur'] for e in kv[1])):
    L.sort(key=lambda e: (e['ts'], -e['dur'])); top = []; end = -1
    for e in L:
        if e['ts'] >= end: top.append(e); end = e['ts'] + e['dur']
    span = (max(e['ts'] + e['dur'] for e in L) - L[0]['ts'])
    busy = sum(e['dur'] for e in top)
    if busy < 0.05 * span: continue
    print('thread %s: span %.2f s, busy in top-level ops %.2f s (%.0f%%), %d top-level ops/step' % (tid, span / 1e6, busy / 1e6, 100 * busy / span, len(top) // steps))
    c = collections.Counter(); n = collections.Counter()
    for e in top: c[e['name'][:70]] += e['dur']; n[e['name'][:70]] += 1
    for k, v in c.most_common(N):
        print('   %8.1f ms/step %6d x %6.1f us  %s' % (v / steps / 1e3, n[k] // steps, v / n[k], k))
