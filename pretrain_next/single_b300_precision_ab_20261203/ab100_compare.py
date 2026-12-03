#!/usr/bin/env python3
"""ab100_compare.py (pod vm9; 2026-12-03): compares the ab100 runs step by step against the lossless run: same data (sha256 per step),
loss_full difference (max |d|, mean d over steps 81-100, d at 25/50/75/100), gnorm relative difference, median tok/s. Read only."""
import json, os, statistics
R = "/dev/shm/extreme_1gpu_20261203/runs"
def load(n):
    p = f"{R}/ab100_{n}/log.jsonl"
    if not os.path.exists(p): p = f"/opt/extreme_1gpu_20261203/logs/ab100_{n}.log.jsonl"
    if not os.path.exists(p): return None
    rows = [json.loads(l) for l in open(p)]
    au = {r["step"]: r for r in rows if r.get("event") == "step_audit"}
    tk = [r["tok_s"] for r in rows if "tok_s" in r and "step" in r]
    return au, (int(statistics.median(tk[len(tk)//2:])) if tk else None)
ref = load("lossless")
if not ref: raise SystemExit("no lossless run yet")
ra, rt = ref
print(f"lossless: steps {max(ra)} tok/s {rt} loss@25/50/75/100 = " + " ".join(f"{ra[s]['loss_full']:.4f}" for s in (25, 50, 75, 100) if s in ra))
for n in ("ultra_mxfp8", "nvfp4_sm103"):
    x = load(n)
    if not x: print(f"{n}: not run yet"); continue
    a, t = x; common = sorted(set(a) & set(ra))
    same = all(a[s]["data_sha256"] == ra[s]["data_sha256"] for s in common)
    d = {s: a[s]["loss_full"] - ra[s]["loss_full"] for s in common}
    g = {s: abs(a[s]["gnorm_full"] / ra[s]["gnorm_full"] - 1) for s in common if ra[s]["gnorm_full"]}
    late = [d[s] for s in common if s > 80]
    print(f"{n}: steps {max(a) if a else 0} tok/s {t} same_data {same} max|dloss| {max(abs(v) for v in d.values()):.5f} "
          f"mean dloss(81-100) {statistics.mean(late) if late else float('nan'):+.5f} max gnorm rel {max(g.values()):.4f} | dloss@25/50/75/100 = "
          + " ".join(f"{d[s]:+.4f}" for s in (25, 50, 75, 100) if s in d))
