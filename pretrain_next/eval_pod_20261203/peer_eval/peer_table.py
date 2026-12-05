"""peer_table.py RESULTS_DIR [MODEL ...]  (peer-eval pod, 2026-12-05): one row of every benchmark per model from the group json files
(lm-eval 'results') and bpb.json, as JSON lines. Missing groups -> null."""
import glob, json, os, sys
R = sys.argv[1]
models = sys.argv[2:] or sorted(os.path.basename(d) for d in glob.glob(f"{R}/*") if os.path.isdir(d))
def res(m, g):
    f = f"{R}/{m}/{g}.json"
    return json.load(open(f))["results"] if os.path.exists(f) else None
def get(m, g, task, *metrics):
    r = res(m, g)
    if not r or task not in r: return None
    for k in metrics:
        if k in r[task] and isinstance(r[task][k], (int, float)): return round(r[task][k] * (1 if "perplexity" in k else 100), 2)
    return None
def micro(m, g, test, metric):
    """12-05 22:50: size-weighted mean over subtasks (what PEER_SCORES_zh.md and the flagship summary use for the cloze columns)."""
    f = f"{R}/{m}/{g}.json"
    if not os.path.exists(f): return None
    d = json.load(open(f)); r, n = d["results"], d.get("n_samples") or {}
    v = [(x[metric], n[k]["effective"]) for k, x in r.items() if test(k) and metric in x and k in n]
    return round(100 * sum(a * b for a, b in v) / sum(b for _, b in v), 2) if v else None
def mean_tasks(m, g, prefix, metric):
    r = res(m, g)
    if not r: return None
    v = [x[metric] for k, x in r.items() if k.startswith(prefix) and metric in x and isinstance(x[metric], float)]
    return round(100 * sum(v) / len(v), 2) if v else None
for m in models:
    if m.startswith("ab_") or m == "smoke": continue
    a8 = res(m, "avg8")
    A8 = ["arc_easy", "arc_challenge", "piqa", "winogrande", "boolq", "openbookqa", "sciq", "hellaswag"]
    avg8 = None
    if a8 and all(t in a8 for t in A8):
        avg8 = round(100 * sum(a8[t].get("acc_norm,none", a8[t]["acc,none"]) for t in A8) / 8, 2)
    row = dict(model=m, avg8=avg8, mmlu=get(m, "mmlu5", "mmlu", "acc,none"), mmlu_cloze=micro(m, "mmlu_cloze5", lambda k: k.endswith("_continuation") and k != "mmlu_continuation", "acc_norm,none"),
               cmmlu=get(m, "cmmlu0", "cmmlu", "acc,none"), cmmlu_cloze=micro(m, "cmmlu_cloze5", lambda k: k.startswith("cmmlu_cloze_"), "acc_norm,none"),
               gsm8k=get(m, "gsm8k_cot8", "gsm8k_cot", "exact_match,flexible-extract"), he=get(m, "humaneval0", "humaneval", "pass@1,create_test"),
               mbpp=get(m, "mbpp_lf3", "mbpp_lf", "pass_at_1,none"),
               epc_e=get(m, "epodecode0", "epodecode_easy", "pass@1,create_test"), epc_m=get(m, "epodecode0", "epodecode_medium", "pass@1,create_test"),
               epc_h=get(m, "epodecode_hv0", "epodecode_hard", "pass@1,create_test"), epc_vh=get(m, "epodecode_hv0", "epodecode_vhard", "pass@1,create_test"),
               bbh_fs=get(m, "rbbh_fs3", "rbbh_fs", "exact_match,strip", "exact_match,none", "exact_match,get-answer"), bbh_cot=get(m, "rbbh_cot3", "rbbh_cot", "exact_match,get-answer", "exact_match,none"),
               agi_logic=get(m, "ragi_logic0", "ragi_logic", "acc,none"), anli=get(m, "ranli0", "ranli", "acc,none"),
               mmlupro=get(m, "mmlupro5", "lmmlu_pro", "acc,none", "exact_match,custom-extract"), mmlupro_cloze=get(m, "mmluproc5", "lmmlu_pro_cloze", "acc_norm,none", "acc,none"),
               gpqa_d5=get(m, "gpqa0", "gpqa_diamond_letter5", "acc,none"), gpqa_m5=get(m, "gpqa0", "gpqa_main_letter5", "acc,none"),
               sgpqa5=get(m, "supergpqa0", "supergpqa3k_letter5", "acc,none"),
               blimp=get(m, "lblimp0", "lblimp", "acc,none") or mean_tasks(m, "lblimp0", "lblimp_", "acc,none"),
               lambada=get(m, "lambada0", "llambada", "acc,none"), lambada_ppl=get(m, "lambada0", "llambada", "perplexity,none"))
    f = f"{R}/{m}/bpb.json"
    if os.path.exists(f):
        b = json.load(open(f)); row.update(paloma=b["paloma_val_v1"]["headline"], main_v2=b["main_v2"]["headline"], fresh=b["fresh"]["macro"],
                                           ref_math=b["ref_bpb"]["math_answer"], ref_code=b["ref_bpb"]["epodecode"])
    print(json.dumps(row))
