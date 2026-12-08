#!/usr/bin/env python3
"""Attribute GPU kernel time to the CPU ops that launched them (torch.profiler trace with CPU activity).
For each kernel: runtime launch event (same correlation id) -> stack of enclosing cpu_op events on that thread.
Prints, for kernels matching a name filter (or the top N kernel names), the enclosing-op chains that launched them.
usage: trace_attrib.py TRACE.json STEPS [--match SUBSTR ...] [--depth 4] [--top 25]"""
import json, sys, collections, bisect
a = sys.argv; t = json.load(open(a[1])); steps = int(a[2])
depth = int(a[a.index('--depth') + 1]) if '--depth' in a else 4
top = int(a[a.index('--top') + 1]) if '--top' in a else 25
match = [a[i + 1] for i, x in enumerate(a) if x == '--match']
ev = t['traceEvents']
kern = [e for e in ev if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]
rt = {e['args'].get('correlation'): e for e in ev if e.get('ph') == 'X' and e.get('cat') == 'cuda_runtime' and 'args' in e}
ops = collections.defaultdict(list)
for e in ev:
    if e.get('ph') == 'X' and e.get('cat') in ('cpu_op', 'python_function', 'user_annotation'):
        ops[e['tid']].append(e)
idx = {}
for tid, L in ops.items():
    L.sort(key=lambda e: e['ts']); idx[tid] = ([e['ts'] for e in L], L)
def chain(r):
    ts, L = idx.get(r['tid'], ([], []))
    i = bisect.bisect_right(ts, r['ts']); out = []
    j = i - 1
    while j >= 0 and len(out) < 60:          # walk back, keep the events that enclose the launch
        e = L[j]
        if e['ts'] <= r['ts'] and e['ts'] + e['dur'] >= r['ts'] + r.get('dur', 0):
            out.append(e['name'][:60])
        j -= 1
        if r['ts'] - e['ts'] > 5e6: break
    return out                                # innermost first
tot = collections.Counter(); by = collections.defaultdict(collections.Counter)
for k in kern:
    nm = k['name'][:90]; tot[nm] += k['dur']
names = [n for n, _ in tot.most_common()]
if match:
    names = [n for n in names if any(m.lower() in n.lower() for m in match)]
names = names[:top]
sel = set(names)
for k in kern:
    nm = k['name'][:90]
    if nm not in sel: continue
    r = rt.get(k.get('args', {}).get('correlation'))
    ch = chain(r) if r else ['<no launch event>']
    # drop pure aten leaf wrappers, keep the informative inner levels
    key = ' < '.join(ch[:depth])
    by[nm][key] += k['dur']
for nm in names:
    print('%7.1f ms/step  %s' % (tot[nm] / steps / 1e3, nm))
    for key, d in by[nm].most_common(6):
        print('      %6.1f ms  %s' % (d / steps / 1e3, key))
