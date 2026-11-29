#!/usr/bin/env python3
"""deepopt: per-config summary of the 120-step runs (stable window = tok_s windows logged at steps 40..120).
For each config: each run's median / min / max, the pooled median over all its runs' windows, power / SM clock medians,
numerics vs own120_C_m12_tm (steps 1..30), peak memory; ratio of the pooled median to config A's pooled median.
usage: summarize_final.py OUT.json CONFIG=RUN[,RUN...] ..."""
import json, os, statistics, subprocess, sys

REF = '/opt/pretrain_next/epic15a19_20261129/runs/own120_C_m12_tm'
out, pooled = {}, {}
for arg in sys.argv[2:]:
    cfg, runs = arg.split('=')
    rows = []
    for r in runs.split(','):
        if not os.path.exists(os.path.join(r, 'log.jsonl')):
            continue
        d = json.loads(subprocess.check_output([sys.executable, os.path.join(os.path.dirname(__file__), 'compare_deep.py'), REF, r]))['runs'][r]
        win = [v for s, v in d['tok_s_windows'].items() if 40 <= int(s) <= 120]
        rows.append(dict(run=r, stable=d['stable_40_120'], power=d.get('power_stable'), gate_1_30=d['gate_1_30'],
                         numerics_passed=d['numerics_passed'], peak_gib=d['peak_gib'], windows=win))
    allw = [w for x in rows for w in x['windows']]
    out[cfg] = dict(runs=rows, pooled_median=statistics.median(allw) if allw else None, pooled_n=len(allw),
                    pooled_min=min(allw) if allw else None, pooled_max=max(allw) if allw else None)
    pooled[cfg] = out[cfg]['pooled_median']
base = pooled.get('A')
for cfg in out:
    if base and out[cfg]['pooled_median']:
        out[cfg]['vs_A'] = round(out[cfg]['pooled_median'] / base - 1, 4)
json.dump(out, open(sys.argv[1], 'w'), indent=1)
for cfg, v in out.items():
    pw = [x['power'] for x in v['runs'] if x['power']]
    print(f"{cfg:3s} pooled median {v['pooled_median']} (n={v['pooled_n']}, min {v['pooled_min']}, max {v['pooled_max']}) vs A {v.get('vs_A')} | "
          + ' | '.join(f"{os.path.basename(x['run'])}: {x['stable']['median']} [{x['stable']['min']}-{x['stable']['max']}] "
                       f"{'%.0fW/%.0fMHz' % (x['power']['power_w_median'], x['power']['sm_mhz_median']) if x['power'] else ''} "
                       f"gate {'ok' if x['numerics_passed'] else 'FAIL'} peak {x['peak_gib']}" for x in v['runs']))
