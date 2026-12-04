#!/usr/bin/env python3
"""compare_np2.py STEP_DIR NP2_DIR (eval pod; 2026-12-04): for every unit JSON in NP2_DIR (fast path) also present in STEP_DIR/units
(regular torch-path eval of the same checkpoint, same shard): doc-weighted mean over the unit's leaf tasks of each main metric, both
paths and the difference, plus wall times (regular: STEP_DIR/progress.log 'name rc=0 GPU g N s'; fast: NP2_DIR/validate.log)."""
import glob, json, os, re, sys
S, N = sys.argv[1:3]
reg_t = {m.group(1): int(m.group(2)) for m in re.finditer(r"(\S+) rc=0 GPU \d+ (\d+) s", open(f"{S}/progress.log").read())}
new_t = {m.group(1): int(m.group(2)) for m in re.finditer(r"V2 (\S+) rc=0 (\d+) s", open(f"{N}/validate.log").read())}
KEYS = ("exact_match,strict-match", "exact_match,flexible-extract", "pass@1,create_test", "acc,none", "acc_norm,none")
def wmean(d):
    acc = {}
    for t, r in d["results"].items():
        n = (d.get("n_samples") or {}).get(t, {}).get("effective")
        if not n: continue
        for k in KEYS:
            if isinstance(r.get(k), (int, float)): a = acc.setdefault(k, [0.0, 0]); a[0] += r[k] * n; a[1] += n
    return {k: (100 * a[0] / a[1], a[1]) for k, a in acc.items() if a[1]}
for p in sorted(glob.glob(f"{N}/*.json")):
    u = os.path.basename(p)[:-5]
    if not os.path.exists(f"{S}/units/{u}.json"): continue
    a, b = wmean(json.load(open(f"{S}/units/{u}.json"))), wmean(json.load(open(p)))
    rows = [f"{k.split(',')[0]}/{k.split(',')[1]} {a[k][0]:.2f}->{b[k][0]:.2f} ({b[k][0]-a[k][0]:+.2f}, n={a[k][1]})" for k in KEYS if k in a and k in b]
    tr, tn = reg_t.get(u), new_t.get(u)
    print(f"CMP {u} time {tr}s -> {tn}s ({(tr / tn if tr and tn else 0):.2f}x) | " + " ; ".join(rows), flush=True)
