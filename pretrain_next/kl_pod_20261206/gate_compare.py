#!/usr/bin/env python3
"""gate_compare.py RUN_LOG_JSONL FLAGSHIP_LOG_JSONL: per step 16001..16010, the single-GPU run's data_sha256 must equal the flagship's (current
save-500 run = the last entry per step) and |loss diff| <= 2e-4 (two flagship runs of the same step already differ by up to 6.6e-5)."""
import json, sys
def load(p):
    d = {}
    for l in open(p):
        try: x = json.loads(l)
        except Exception: continue
        if x.get("event") == "step_audit": d[x["step"]] = x
    return d
a, f = load(sys.argv[1]), load(sys.argv[2]); ok = True; n = 0
for s in range(16001, 16011):
    if s not in a: print(s, "missing in run"); ok = False; continue
    n += 1; same = a[s]["data_sha256"] == f[s]["data_sha256"]; dl = abs(a[s]["loss_full"] - f[s]["loss_full"])
    print(s, "data", "OK" if same else "DIFF", "loss", round(a[s]["loss_full"], 6), round(f[s]["loss_full"], 6), f"d={dl:.2e}",
          "gnorm", round(a[s]["gnorm_full"], 5), round(f[s]["gnorm_full"], 5))
    ok &= same and dl <= 2e-4
print("GATE_PASS" if ok and n == 10 else "GATE_FAIL", n, "steps")
