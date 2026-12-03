#!/usr/bin/env python3
"""mmlu_math_subjects.py STEP_DIR... (EVAL pod; 2026-12-03 18:05Z): MMLU cloze 5-shot (option text likelihood, no letter format) on
the math-like subjects, from results already on disk (no GPU). Shards merged doc-weighted, acc_norm."""
import glob, json, sys
SUBJ = ["elementary_mathematics", "high_school_mathematics", "college_mathematics", "abstract_algebra", "high_school_statistics",
        "high_school_physics", "college_physics", "formal_logic"]
for O in sys.argv[1:]:
    acc = {}
    for p in glob.glob(f"{O}/**/mmlu_cloze5*.json", recursive=True):
        d = json.load(open(p)); ns = d.get("n_samples") or {}
        if "results" not in d: continue
        for t, r in d["results"].items():
            v = r.get("acc_norm,none")
            if v is None: continue
            n = (ns.get(t) or {}).get("effective") or 1; a = acc.setdefault(t, [0.0, 0]); a[0] += v * n; a[1] += n
    row = {s: (100 * acc[f"mmlu_{s}_continuation"][0] / acc[f"mmlu_{s}_continuation"][1], acc[f"mmlu_{s}_continuation"][1])
           for s in SUBJ if f"mmlu_{s}_continuation" in acc}
    m5 = [row[s] for s in SUBJ[:5] if s in row]
    tot = sum(v * n for v, n in m5) / max(1, sum(n for v, n in m5))
    print(O.rstrip("/").split("/")[-1], "MATH5", f"{tot:.2f}", " ".join(f"{s}={v:.1f}({n})" for s, (v, n) in row.items()))
