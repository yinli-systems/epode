#!/usr/bin/env python3
"""GPU idle-gap analysis of a torch.profiler chrome trace (GPU kernels + memcpy/memset).
Busy = union of all device activity; reports total idle, idle histogram by gap size, and the (previous kernel -> next kernel)
pairs that account for the most idle time. usage: trace_gaps.py TRACE.json [steps]"""
import json, sys, collections
t = json.load(open(sys.argv[1])); steps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
ev = [e for e in t['traceEvents'] if e.get('ph') == 'X' and e.get('cat') in ('kernel', 'gpu_memcpy', 'gpu_memset')]
ev.sort(key=lambda e: e['ts'])
t0 = ev[0]['ts']; t1 = max(e['ts'] + e['dur'] for e in ev)
idle = 0.; end = ev[0]['ts']; prev = ev[0]; gaps = []
for e in ev:
    if e['ts'] > end:
        g = e['ts'] - end; idle += g; gaps.append((g, prev['name'][:70], e['name'][:70], e['ts'] - t0))
    if e['ts'] + e['dur'] >= end:
        end = e['ts'] + e['dur']; prev = e
span = t1 - t0
print('span %.3f s, busy %.3f s, idle %.3f s (%.1f%%), %d device events, %d gaps' % (span / 1e6, (span - idle) / 1e6, idle / 1e6, 100 * idle / span, len(ev), len(gaps)))
hist = collections.Counter(); hn = collections.Counter()
for g, *_ in gaps:
    b = '<5us' if g < 5 else '5-20us' if g < 20 else '20-100us' if g < 100 else '0.1-1ms' if g < 1000 else '1-10ms' if g < 1e4 else '>10ms'
    hist[b] += g; hn[b] += 1
for b in ('<5us', '5-20us', '20-100us', '0.1-1ms', '1-10ms', '>10ms'):
    print('  gaps %-9s n=%7d  idle %.3f s/step' % (b, hn[b] // steps, hist[b] / 1e6 / steps))
pair = collections.Counter(); pn = collections.Counter()
for g, a, b, _ in gaps:
    pair[(a, b)] += g; pn[(a, b)] += 1
print('top idle by (prev -> next), ms/step:')
for (a, b), g in pair.most_common(30):
    print('  %7.1f ms  n=%5d  %s  ->  %s' % (g / 1e3 / steps, pn[(a, b)] // steps, a, b))
print('largest single gaps:')
for g, a, b, at in sorted(gaps, reverse=True)[:15]:
    print('  %8.2f ms at %8.1f ms  %s -> %s' % (g / 1e3, at / 1e3, a, b))
