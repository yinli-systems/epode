#!/usr/bin/env python3
"""summarize_step.py RESULTS_DIR STEP -> one TSV row (header first when SUMMARY.tsv is empty): avg8, MMLU, GSM8K CoT, HumanEval, MBPP, CMMLU.
Called by run_step_eval.sh with stdout appended to results/SUMMARY.tsv.
v2 (12-03 10:00Z): v4 runs write RESULTS_DIR/units/*.json (tasks split into shards by doc index). Per leaf task every metric is the
doc-weighted mean over its shards (n-samples 'effective'); MMLU / CMMLU = doc-weighted mean over their leaf tasks (= lm-eval's group
score, weight_by_size). Older runs (one JSON per group, no units/) are read as before."""
import glob, json, os, sys
O, step = sys.argv[1], sys.argv[2]
TS = json.load(open("/opt/flag_eval/task_sizes.json")); G, SZ = TS["groups"], TS["sizes"]
acc = {}                                   # task -> metric -> [sum(v*n), sum(n)]
def add(res, ns, t, w=None):
    n = (ns or {}).get(t, {}).get("effective") or w or SZ.get(t) or 1   # old one-JSON runs: full task size
    for m, v in res.items():
        if isinstance(v, (int, float)) and "stderr" not in m:
            a = acc.setdefault(t, {}).setdefault(m, [0.0, 0]); a[0] += v * n; a[1] += n
U = sorted(glob.glob(f"{O}/units/*.json"))
for p in [u for u in U if not os.path.basename(u).startswith("mmlu_cloze5")] + sorted(glob.glob(f"{O}/*.json")):   # v4 units + old one-JSON runs
    d = json.load(open(p))
    for t, r in d["results"].items(): add(r, d.get("n_samples"), t)
c5 = {}                                    # 5-shot cloze units kept apart: same leaf task names as the 0-shot units
for p in [u for u in U if os.path.basename(u).startswith("mmlu_cloze5")]:
    d = json.load(open(p))
    for t, r in d["results"].items():
        n = (d.get("n_samples") or {}).get(t, {}).get("effective") or 1
        if "acc_norm,none" in r: a = c5.setdefault(t, [0.0, 0]); a[0] += r["acc_norm,none"] * n; a[1] += n
def m(t, *ks):
    for k in ks:
        a = acc.get(t, {}).get(k)
        if a and a[1]: return 100 * a[0] / a[1]
    return None
def grp(g, k="acc,none"):
    leaves = [t for t in G[g] if k in acc.get(t, {})]
    if len(leaves) == len(G[g]):
        return 100 * sum(acc[t][k][0] for t in leaves) / sum(acc[t][k][1] for t in leaves)
    return None
A = [m(t, "acc_norm,none", "acc,none") for t in ("hellaswag", "arc_easy", "arc_challenge", "piqa", "openbookqa", "sciq")]
A += [m(t, "acc,none") for t in ("winogrande", "boolq")]
row = dict(step=step, avg8=sum(A) / 8 if all(x is not None for x in A) else None, mmlu=grp("mmlu"),
           gsm8k_cot_strict=m("gsm8k_cot", "exact_match,strict-match"), gsm8k_cot_flex=m("gsm8k_cot", "exact_match,flexible-extract"),
           humaneval=m("humaneval", "pass@1,create_test"), mbpp=m("mbpp_lf", "pass_at_1,none", "pass@1,none"), cmmlu=grp("cmmlu"),
           mmlu_cloze=grp("mmlu_continuation", "acc_norm,none"),
           mmlu_cloze5=(100 * sum(c5[t][0] for t in G["mmlu_continuation"]) / sum(c5[t][1] for t in G["mmlu_continuation"])
                        if all(t in c5 for t in G["mmlu_continuation"]) else None),   # leaves carry acc and acc_norm; cloze uses the length-normalised acc_norm (OLMES CF)
           cmmlu_cloze5=grp("cmmlu_cloze", "acc_norm,none") if "cmmlu_cloze" in G else None)   # 12-04: CMMLU cloze 5-shot (own leaf names, no clash with cmmlu)
hdr = "\t".join(row); line = "\t".join("" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v)) for v in row.values())
S = f"{os.path.dirname(O)}/SUMMARY.tsv"
if not os.path.exists(S) or os.path.getsize(S) == 0: print(hdr)
print(line)
