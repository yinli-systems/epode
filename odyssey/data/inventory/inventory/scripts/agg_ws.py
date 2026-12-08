#!/usr/bin/env python3
"""Aggregate raw/workspace_bigdata_files.tsv (size, date, path; files >20MB with data-like extensions) by prefix and depth.
usage: agg_ws.py PREFIX DEPTH [TOPN]"""
import sys, collections
pre, depth = sys.argv[1], int(sys.argv[2]); top = int(sys.argv[3]) if len(sys.argv) > 3 else 30
agg = collections.defaultdict(lambda: [0, 0])
for l in open(__file__.rsplit('/scripts/', 1)[0] + '/raw/workspace_bigdata_files.tsv'):
    s, d, p = l.rstrip('\n').split('\t')
    if not p.startswith('/workspace/' + pre): continue
    rest = p[len('/workspace/' + pre):].strip('/').split('/')
    k = '/'.join(rest[:depth]) if len(rest) > depth else '/'.join(rest[:-1]) or rest[0]
    agg[k][0] += int(s); agg[k][1] += 1
for k, (b, n) in sorted(agg.items())[:top]: print(f'{b/1e9:9.2f} GB {n:5d}  {pre}{k}')
