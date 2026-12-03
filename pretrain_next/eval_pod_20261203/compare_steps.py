#!/usr/bin/env python3
"""compare_steps.py A B [C ...]: per-task scores of evaluated
checkpoints side by side (v4 shards merged doc-weighted; older one-JSON-per-group runs as they are).
v2: any number of columns; a column may be a tag (e.g. avg2000_3000 -> results/step_avg2000_3000);
adds MMLU cloze 5-shot (mmlu_continuation, acc_norm group mean) and avg8 / avg7 (without BoolQ). Two columns keep the old CMP line format."""
import glob, json, os, sys
R = "/opt/flag_eval/results"
def load(step):
    O = f"{R}/step_{int(step):07d}" if step.isdigit() else f"{R}/step_{step}"
    P = glob.glob(f"{O}/units/*.json") or glob.glob(f"{O}/*.json"); acc = {}
    for p in P:
        if os.path.basename(p).startswith("mmlu_cloze0"): continue      # 0-shot cloze is a separate, optional run
        d = json.load(open(p)); ns = d.get("n_samples") or {}
        for t, r in d["results"].items():
            n = (ns.get(t) or {}).get("effective") or 1
            for k, v in r.items():
                if isinstance(v, (int, float)) and "stderr" not in k:
                    a = acc.setdefault(t, {}).setdefault(k, [0.0, 0]); a[0] += v * n; a[1] += n
    return {t: {k: 100 * a[0] / a[1] for k, a in m.items()} for t, m in acc.items()}
cols = sys.argv[1:]; X = [load(c) for c in cols]
G = json.load(open("/opt/flag_eval/task_sizes.json"))["groups"]
for g, key in (("mmlu", "acc,none"), ("cmmlu", "acc,none"), ("mmlu_continuation", "acc_norm,none")):   # group = mean over leaves
    for x in X:
        L = [t for t in G.get(g, []) if key in x.get(t, {})]
        if G.get(g) and len(L) == len(G[g]) and key not in x.get(g, {}):   # only when the run has no group line (keeps SUMMARY numbers)
            x.setdefault(g, {})[key] = sum(x[t][key] for t in L) / len(L)
A8 = [("hellaswag", "acc_norm,none"), ("arc_easy", "acc_norm,none"), ("arc_challenge", "acc_norm,none"), ("piqa", "acc_norm,none"),
      ("openbookqa", "acc_norm,none"), ("sciq", "acc_norm,none"), ("winogrande", "acc,none"), ("boolq", "acc,none")]
for x in X:
    v = [x.get(t, {}).get(k) for t, k in A8]
    if None not in v: x["avg8"] = {"v": sum(v) / 8}; x["avg7_no_boolq"] = {"v": sum(v[:7]) / 7}
rows = A8 + [("avg8", "v"), ("avg7_no_boolq", "v"), ("mmlu", "acc,none"), ("mmlu_continuation", "acc_norm,none"), ("cmmlu", "acc,none"),
       ("gsm8k_cot", "exact_match,strict-match"), ("gsm8k_cot", "exact_match,flexible-extract"), ("humaneval", "pass@1,create_test"), ("mbpp_lf", "pass_at_1,none")]
f = lambda v: "-" if v is None else f"{v:.2f}"
if len(cols) == 2:
    for t, k in rows:
        a, b = X[0].get(t, {}).get(k), X[1].get(t, {}).get(k)
        print(f"CMP {t} {k.split(',')[0]} {f(a)} {f(b)} {'' if a is None or b is None else f'{b - a:+.2f}'}")
else:
    print("TASK\t" + "\t".join(cols))
    for t, k in rows:
        print(f"{t}:{k.split(',')[0]}\t" + "\t".join(f(x.get(t, {}).get(k)) for x in X))
