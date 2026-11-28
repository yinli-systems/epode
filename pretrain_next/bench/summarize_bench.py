#!/usr/bin/env python3
"""Median tok/s (steps > warm), peak memory, last loss, errors of each bench log. usage: summarize_bench.py LOG [LOG ...] [--warm 10]"""
import json, re, statistics, sys
warm = 10; argv = sys.argv[1:]
if '--warm' in argv:
    i = argv.index('--warm'); warm = int(argv[i + 1]); del argv[i:i + 2]
logs = argv
for p in logs:
    head = open(p).readline().strip(); rows = []; err = ''
    for l in open(p):
        if l.startswith('{'):
            try: d = json.loads(l)
            except Exception: continue
            if 'tok_s' in d and d.get('step', 0) > warm: rows.append(d)
        elif re.search(r'Error|error:|Traceback|out of memory', l) and not err: err = l.strip()[:160]
    if rows:
        ts = [r['tok_s'] for r in rows]
        print(json.dumps(dict(name=p.split('/')[-1][:-4], steps=rows[-1]['step'], tok_s_median=int(statistics.median(ts)), peak_gib=max(r['peak_gib'] for r in rows),
                              loss=rows[-1]['loss'], router_cv=rows[-1].get('router_cv'), err=err, cfg=head[6:200])))
    else:
        print(json.dumps(dict(name=p.split('/')[-1][:-4], steps=0, err=err or 'no step lines yet', cfg=head[6:200])))
