#!/usr/bin/env python3
"""summarize_reason.py RESULTS_STEP_DIR [LABEL].
Reads the reasoning units (rbbh_cot3*, rbbh_fs3*, ragi_logic0, ranli0) under RESULTS_STEP_DIR/units/*.json, merges shards per leaf task
(doc-weighted, n-samples 'effective'), and prints one JSON line REASON {...} with
  bbh_cot   BBH 3-shot CoT, exact match, size-weighted over the 27 tasks (= lm-eval's bbh group number)
  bbh_fs    BBH 3-shot direct answer, same weighting
  agi_logic AGIEval lsat-ar/lr/rc + logiqa-en/zh, acc_norm and acc, size-weighted; also agi_en (4 English subsets) and agi_logiqa_zh
  anli      ANLI r1-r3 acc, size-weighted; per round too
  per_task  every leaf score, for the per-task table."""
import glob, json, os, sys
O = sys.argv[1]; label = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(O.rstrip("/"))
acc = {}                                           # leaf -> metric -> [sum v*n, sum n]
for p in sorted(glob.glob(f"{O}/units/r*.json") + glob.glob(f"{O}/units/mmlupro*.json")):   # 12-04: + MMLU-Pro units
    d = json.load(open(p))
    for t, r in d["results"].items():
        n = (d.get("n_samples") or {}).get(t, {}).get("effective")
        if not n: continue                         # group rows carry no n-samples
        for m, v in r.items():
            if isinstance(v, (int, float)) and "stderr" not in m:
                a = acc.setdefault(t, {}).setdefault(m, [0.0, 0]); a[0] += v * n; a[1] += n
def leaf(t, m):
    a = acc.get(t, {}).get(m); return (100 * a[0] / a[1], a[1]) if a and a[1] else (None, 0)
def pooled(prefix, m, only=None):
    s = n = 0
    for t in acc:
        if t.startswith(prefix) and (only is None or t in only):
            v, k = leaf(t, m)
            if v is not None: s += v * k; n += k
    return (round(s / n, 2), n) if n else (None, 0)
R = dict(label=label)
R["bbh_cot"], R["bbh_cot_n"] = pooled("rbbh_cot_", "exact_match,get-answer")
R["bbh_fs"], R["bbh_fs_n"] = pooled("rbbh_fs_", "exact_match,strip")
R["agi_logic_accnorm"], R["agi_logic_n"] = pooled("ragi_", "acc_norm,none")
R["agi_logic_acc"], _ = pooled("ragi_", "acc,none")
R["agi_en_accnorm"], _ = pooled("ragi_", "acc_norm,none", {"ragi_lsat_ar", "ragi_lsat_lr", "ragi_lsat_rc", "ragi_logiqa_en"})
R["agi_logiqa_zh_accnorm"], _ = pooled("ragi_", "acc_norm,none", {"ragi_logiqa_zh"})
R["anli"], R["anli_n"] = pooled("ranli_", "acc,none")
R["mmlupro"], R["mmlupro_n"] = pooled("lmmlu_pro", "acc,none", {"lmmlu_pro"})                 # letters, leaderboard protocol (Saga history)
R["mmlupro_cloze"], R["mmlupro_cloze_n"] = pooled("lmmlu_pro", "acc_norm,none", {"lmmlu_pro_cloze"})
MAIN = {"rbbh_cot_": "exact_match,get-answer", "rbbh_fs_": "exact_match,strip", "ragi_": "acc_norm,none", "ranli_": "acc,none"}
R["per_task"] = {t: round(v, 2) for t in sorted(acc) for p, m in MAIN.items() if t.startswith(p) for v in [leaf(t, m)[0]] if v is not None}
print("REASON", json.dumps(R, ensure_ascii=False))
