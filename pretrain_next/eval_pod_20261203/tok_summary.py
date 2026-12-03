#!/usr/bin/env python3
"""tok_summary.py RUNS_DIR: per run, steps logged, median tok/s of the last half of logged steps, last loss (read only)."""
import json, os, sys, statistics
R = sys.argv[1]
for d in sorted(os.listdir(R), key=lambda x: os.path.getmtime(f"{R}/{x}")):
    p = f"{R}/{d}/log.jsonl"
    if not os.path.exists(p): print(f"{d}\tno-log"); continue
    rows = [json.loads(l) for l in open(p) if '"tok_s"' in l]
    rows = [r for r in rows if "tok_s" in r and "step" in r]
    if not rows: print(f"{d}\tno-steps"); continue
    tail = [r["tok_s"] for r in rows[len(rows)//2:]] if len(rows) > 2 else [rows[-1]["tok_s"]]
    print(f"{d}\tsteps {rows[-1]['step']}\ttok_s_med {int(statistics.median(tail))}\tloss {rows[-1].get('loss')}")
