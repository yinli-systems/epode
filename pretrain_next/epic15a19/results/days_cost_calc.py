#!/usr/bin/env python3
"""epic15a19: wall-clock days and GPU-hours for a token budget at a measured stable throughput, with stated overhead factors.
usage: days_cost_calc.py TOK_S [TOK_S ...]"""
import json, sys
budgets = {'S2c_433.9B': 433.9e9, '1T': 1e12}
over = {'none': 1.0, 'val+ckpt+restarts_5pct': 1.05, 'plus_long_ctx_stages_est_10pct': 1.10}
out = {}
for t in map(float, sys.argv[1:]):
    r = {}
    for bn, b in budgets.items():
        for on, o in over.items():
            sec = b / t * o
            r[f'{bn}|{on}'] = dict(days=round(sec / 86400, 1), gpu_hours=round(2 * sec / 3600))
    out[str(int(t))] = r
print(json.dumps(out, indent=1))
