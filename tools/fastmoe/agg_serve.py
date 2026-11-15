#!/usr/bin/env python3
"""Aggregate raw `vllm bench serve` results (one JSON per run, <workload>_r<k>.json) of several server tags into
  runs.csv     one row per run: tag, workload, repeat, every scalar metric (the raw per-run numbers)
  summary.csv  one row per (tag, workload, metric): n, mean, sample std, min, max
Positive control: the mean of a constant series is that constant with std 0 (checked on a synthetic series first).
usage: agg_serve.py <out dir> <serve dir>/<tag> ...   (stdlib only)"""
import csv, glob, json, os, re, statistics, sys

M = ['completed', 'failed', 'request_throughput', 'request_goodput', 'output_throughput', 'total_token_throughput',
     'median_ttft_ms', 'p95_ttft_ms', 'p99_ttft_ms', 'median_tpot_ms', 'p95_tpot_ms', 'p99_tpot_ms',
     'median_itl_ms', 'p95_itl_ms', 'p99_itl_ms', 'median_e2el_ms', 'p95_e2el_ms', 'p99_e2el_ms', 'duration']


def stats(v):
    return len(v), statistics.mean(v), (statistics.stdev(v) if len(v) > 1 else 0.0), min(v), max(v)


assert stats([2.5, 2.5, 2.5])[1:3] == (2.5, 0.0)                 # positive control of the arithmetic
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
runs, groups = [], {}
for d in sys.argv[2:]:
    tag = os.path.basename(d.rstrip('/'))
    for f in sorted(glob.glob(os.path.join(d, '*_r[0-9]*.json'))):
        m = re.match(r'(.+)_r(\d+)\.json$', os.path.basename(f))
        if not m or m.group(1).startswith('q_'):
            continue
        try:
            j = json.load(open(f))
        except Exception:
            continue
        row = {'tag': tag, 'workload': m.group(1), 'repeat': int(m.group(2))}
        row.update({k: j[k] for k in M if isinstance(j.get(k), (int, float))})
        runs.append(row)
        for k in M:
            if isinstance(j.get(k), (int, float)):
                groups.setdefault((tag, m.group(1), k), []).append(float(j[k]))
with open(os.path.join(out, 'runs.csv'), 'w', newline='') as fo:
    w = csv.DictWriter(fo, ['tag', 'workload', 'repeat'] + M); w.writeheader(); w.writerows(runs)
with open(os.path.join(out, 'summary.csv'), 'w', newline='') as fo:
    w = csv.writer(fo); w.writerow(['tag', 'workload', 'metric', 'n', 'mean', 'std', 'min', 'max'])
    for (t, wl, k), v in sorted(groups.items()):
        n, mu, sd, lo, hi = stats(v); w.writerow([t, wl, k, n, round(mu, 3), round(sd, 3), round(lo, 3), round(hi, 3)])
print('AGG %d runs, %d groups -> %s' % (len(runs), len(groups), out), flush=True)
