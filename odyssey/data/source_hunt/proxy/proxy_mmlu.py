#!/usr/bin/env python3
"""proxy_mmlu.py ARM....
MMLU on the 90M proxy models: 5-shot letter format ("mmlu", acc + distribution of the predicted letter A-D, the format-prior check that BoolQ
failed) and 5-shot cloze ("mmlu_continuation", acc_norm, the knowledge check). Absolute scores sit near chance at 90M; compare arms with the
two null controls (A2, A3). Output proxy/<ARM>/mmlu.json and one MMLU line per arm."""
import collections, json, os, sys
import lm_eval
P = "/opt/flag_eval/data_hunt/proxy"
for arm in sys.argv[1:]:
    out = f"{P}/{arm}/mmlu.json"
    if os.path.exists(out): print("have", arm); continue
    hf = f"{P}/{arm}/hf"
    r = lm_eval.simple_evaluate(model="hf", model_args=f"pretrained={hf},dtype=bfloat16", tasks=["mmlu", "mmlu_continuation"], num_fewshot=5,
                                batch_size=32, log_samples=True)
    res = r["results"]; R = dict(arm=arm)
    R["mmlu_acc"] = round(100 * res["mmlu"]["acc,none"], 2)
    R["mmlu_cloze_accnorm"] = round(100 * res["mmlu_continuation"].get("acc_norm,none", res["mmlu_continuation"].get("acc,none")), 2)
    pred, gold = collections.Counter(), collections.Counter()
    for t, ss in r["samples"].items():
        if t.startswith("mmlu_continuation") or not t.startswith("mmlu"): continue
        for s in ss:
            ll = [x[0] for x in s["filtered_resps"]]; pred["ABCD"[max(range(len(ll)), key=lambda i: ll[i])]] += 1; gold["ABCD"[s["target"]]] += 1
    n = sum(pred.values()); R["pred_letter_pct"] = {k: round(100 * v / n, 1) for k, v in sorted(pred.items())}
    R["gold_letter_pct"] = {k: round(100 * v / n, 1) for k, v in sorted(gold.items())}
    json.dump(R, open(out, "w"), indent=1); print("MMLU", json.dumps(R), flush=True)
