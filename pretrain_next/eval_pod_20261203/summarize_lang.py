#!/usr/bin/env python3
"""summarize_lang.py RESULTS_STEP_DIR [LABEL] (eval pod; 2026-12-04): BLiMP and LAMBADA from the lblimp0* / lambada0 units.
BLiMP = equal-weight mean of the 67 phenomenon accuracies (the usual BLiMP overall; every phenomenon has 1,000 pairs), shards merged per
phenomenon by doc count. LAMBADA = acc (last word predicted exactly by greedy decoding) and perplexity of the last word. Prints LANG {...}."""
import glob, json, os, sys
O = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(O.rstrip("/"))
acc = {}
for p in sorted(glob.glob(f"{O}/units/lblimp0*.json")):
    d = json.load(open(p))
    for t, r in d["results"].items():
        n = (d.get("n_samples") or {}).get(t, {}).get("effective")
        if n and "acc,none" in r: a = acc.setdefault(t, [0.0, 0]); a[0] += r["acc,none"] * n; a[1] += n
bl = {t: 100 * a[0] / a[1] for t, a in acc.items() if a[1]}
R = dict(label=label, blimp=round(sum(bl.values()) / len(bl), 2) if bl else None, blimp_tasks=len(bl), blimp_pairs=sum(a[1] for a in acc.values()))
if bl:
    s = sorted(bl.items(), key=lambda kv: kv[1]); R["blimp_worst5"] = {k[7:]: round(v, 1) for k, v in s[:5]}; R["blimp_best5"] = {k[7:]: round(v, 1) for k, v in s[-5:]}
for p in glob.glob(f"{O}/units/lambada0*.json"):
    r = json.load(open(p))["results"].get("llambada", {})
    R["lambada_acc"] = round(100 * r["acc,none"], 2) if "acc,none" in r else None
    R["lambada_ppl"] = round(r["perplexity,none"], 3) if "perplexity,none" in r else None
print("LANG", json.dumps(R, ensure_ascii=False))
