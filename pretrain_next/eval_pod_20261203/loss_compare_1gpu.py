#!/usr/bin/env python3
"""loss_compare_1gpu.py RUNS_DIR: per run with a log.jsonl: median tok/s (2nd half), and loss_full + data sha of steps 6/10/20/30 (read only)."""
import json, os, sys, statistics
R = sys.argv[1]
for d in sorted(os.listdir(R), key=lambda x: os.path.getmtime(f"{R}/{x}")):
    p = f"{R}/{d}/log.jsonl"
    if not os.path.exists(p): continue
    rows = [json.loads(l) for l in open(p)]
    st = [r for r in rows if "tok_s" in r and "step" in r]
    au = {r["step"]: r for r in rows if r.get("event") == "step_audit"}
    if not st: continue
    tail = [r["tok_s"] for r in st[len(st)//2:]] if len(st) > 2 else [st[-1]["tok_s"]]
    pts = " ".join(f"s{s}={au[s]['loss_full']:.4f}/{au[s]['data_sha256'][:6]}" for s in (6, 10, 20, 30) if s in au)
    print(f"{d}\tsteps {st[-1]['step']}\ttok {int(statistics.median(tail))}\t{pts}")
