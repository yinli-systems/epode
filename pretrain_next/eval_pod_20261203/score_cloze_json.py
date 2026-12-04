#!/usr/bin/env python3
"""score_cloze_json.py RESULT_JSON GROUP_PREFIX (eval pod; 2026-12-04): doc-weighted acc_norm (and acc) over the leaf tasks of one
lm-eval result file, the same way summarize_step.py scores mmlu_cloze5 / cmmlu_cloze5 (lm-eval's group line shows acc only).
GROUP_PREFIX: mmlu_ for mmlu_continuation leaves (names end with _continuation), cmmlu_cloze_ for CMMLU cloze leaves."""
import json, sys
d = json.load(open(sys.argv[1])); pre = sys.argv[2]; res, ns = d["results"], d.get("n_samples") or {}
tot = {"acc_norm,none": [0.0, 0], "acc,none": [0.0, 0]}; n_leaf = 0
for t, r in res.items():
    if not t.startswith(pre) or t in ("mmlu_continuation", "cmmlu_cloze") or "acc_norm,none" not in r: continue
    if pre == "mmlu_" and not t.endswith("_continuation"): continue
    n = (ns.get(t) or {}).get("effective") or 1; n_leaf += 1
    for k in tot: tot[k][0] += r[k] * n; tot[k][1] += n
print("SCORE", sys.argv[1].split("/")[-1], "leaves", n_leaf, "docs", tot["acc,none"][1], {k.split(",")[0]: round(100 * v[0] / v[1], 2) for k, v in tot.items() if v[1]})
