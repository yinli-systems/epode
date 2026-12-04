#!/usr/bin/env python3
"""make_reason_tasks.py.
Writes lm-eval task configs for logical-reasoning sets into /opt/flag_eval/lm_tasks/reason_local/, reading the frozen local copies in
/opt/flag_eval/raw_evals (copied from the 12-01 evalsuite backup; no download). The configs are lm-eval 0.4.13's own (prompts, few-shot
exemplars, answer extraction) with only the data source swapped to the local parquet file and the task renamed:
  rbbh_cot   BIG-Bench Hard, 27 tasks / 6,511 q, 3-shot chain-of-thought (lm-eval bbh_cot_fewshot), exact match on "the answer is ..."
             max_gen_toks 256 instead of 1024 (cost on one A40; the exemplar chains are all far shorter)
  rbbh_fs    BIG-Bench Hard, 3-shot direct answer (lm-eval bbh_fewshot), exact match on the first answer line (whitespace stripped), max 96 tokens
  ragi_logic AGIEval logic subsets, 0-shot multiple choice: lsat-ar, lsat-lr, lsat-rc, logiqa-en, logiqa-zh (2,311 q; acc and acc_norm)
  ranli      ANLI rounds 1-3, 0-shot (3,200 q; acc)
Also adds the four groups and their leaf sizes to /opt/flag_eval/task_sizes.json (backup task_sizes.json.bak_pre_reason_20261204)."""
import glob, json, os, re, shutil
import pyarrow.parquet as pq
T = "/opt/omni-tide-20261102/.venv/lib/python3.12/site-packages/lm_eval/tasks"; R = "/opt/flag_eval/raw_evals"
O = "/opt/flag_eval/lm_tasks/reason_local"; os.makedirs(O, exist_ok=True)
sizes, groups = {}, {}
def dk(path): return f"dataset_name: null\ndataset_kwargs:\n  data_files:\n    test: {path}\n"
def group_yaml(name, leaves, metrics):
    agg = "".join(f"  - metric: {m}\n    aggregation: mean\n    weight_by_size: true\n" + (f"    filter_list: {f}\n" if f else "") for m, f in metrics)
    open(f"{O}/{name}.yaml", "w").write(f"group: {name}\ntask:\n" + "".join(f"  - {x}\n" for x in leaves) + f"aggregate_metric_list:\n{agg}metadata:\n  version: 1.0\n")
    groups[name] = leaves
# ---- BBH (CoT and direct), lm-eval's per-task yaml + template, data source swapped
for kind, src, tmpl, prefix in (("cot", "cot_fewshot", "_cot_fewshot_template_yaml", "rbbh_cot"), ("fs", "fewshot", "_fewshot_template_yaml", "rbbh_fs")):
    t = open(f"{T}/bbh/{src}/{tmpl}").read().replace("dataset_path: SaylorTwift/bbh", "dataset_path: parquet")
    if kind == "cot":
        assert "max_gen_toks: 1024" in t; t = t.replace("max_gen_toks: 1024", "max_gen_toks: 256")
    else:
        assert "generation_kwargs:\n" in t and "filter_list" not in t
        t = t.replace("generation_kwargs:\n", "generation_kwargs:\n  max_gen_toks: 96\n")
        t += 'filter_list:\n  - name: "strip"\n    filter:\n      - function: "regex"\n        regex_pattern: "\\\\S(?:.*\\\\S)?"\n      - function: "take_first"\n'
    open(f"{O}/_r{kind}_template_yaml", "w").write(t); leaves = []
    for p in sorted(glob.glob(f"{T}/bbh/{src}/*.yaml")):
        if os.path.basename(p).startswith("_"): continue
        y = open(p).read(); name = re.search(r"(?m)^dataset_name: ['\"]?([^'\"\s]+)['\"]?\s*$", y).group(1)
        data = f"{R}/bbh/main/{name}/test-00000-of-00001.parquet"; assert os.path.exists(data), data
        y, n = re.subn(r"(?m)^dataset_name: .*\n", dk(data), y); assert n == 1, p
        y, n = re.subn(r"(?m)^include: .*$", f"include: _r{kind}_template_yaml", y); assert n == 1, p   # some files quote it
        y, n = re.subn(r"(?m)^task: \S+\s*$", f"task: {prefix}_{name}", y); assert n == 1, p
        open(f"{O}/{prefix}_{name}.yaml", "w").write(y); leaves.append(f"{prefix}_{name}"); sizes[f"{prefix}_{name}"] = pq.read_table(data).num_rows
    group_yaml(prefix, leaves, [("exact_match", "get-answer" if kind == "cot" else "strip")])
# ---- AGIEval logic subsets (lm-eval agieval aqua-rat.yaml layout, utils.process_results_mcqa)
shutil.copy(f"{T}/agieval/utils.py", f"{O}/utils.py"); base = open(f"{T}/agieval/aqua-rat.yaml").read(); leaves = []
for sub in ("lsat-ar", "lsat-lr", "lsat-rc", "logiqa-en", "logiqa-zh"):
    data = f"{R}/agieval/{sub}/main/data/test-00000-of-00001.parquet"; assert os.path.exists(data), data
    name = "ragi_" + sub.replace("-", "_")
    y = base.replace("task: agieval_aqua_rat", f"task: {name}").replace("dataset_path: hails/agieval-aqua-rat", "dataset_path: parquet")
    y = re.sub(r"(?m)^dataset_name: null\s*\n", dk(data), y); assert f"task: {name}" in y and "dataset_path: parquet" in y and "data_files" in y
    open(f"{O}/{name}.yaml", "w").write(y); leaves.append(name); sizes[name] = pq.read_table(data).num_rows
group_yaml("ragi_logic", leaves, [("acc", None), ("acc_norm", None)])
# ---- ANLI r1-r3 (lm-eval anli_r1.yaml prompt)
leaves = []
for r in (1, 2, 3):
    data = f"{R}/anli/main/plain_text/test_r{r}-00000-of-00001.parquet"; assert os.path.exists(data), data
    open(f"{O}/ranli_r{r}.yaml", "w").write(
        f"task: ranli_r{r}\ndataset_path: parquet\n{dk(data)}output_type: multiple_choice\ntest_split: test\n"
        'doc_to_text: "{{premise}}\\nQuestion: {{hypothesis}} True, False, or Neither?\\nAnswer:"\n'
        "doc_to_target: \"{{['True', 'Neither', 'False'][label]}}\"\ndoc_to_choice:\n  - \"True\"\n  - \"Neither\"\n  - \"False\"\n"
        "metric_list:\n  - metric: acc\n    aggregation: mean\n    higher_is_better: true\nmetadata:\n  version: 1.0\n")
    leaves.append(f"ranli_r{r}"); sizes[f"ranli_r{r}"] = pq.read_table(data).num_rows
group_yaml("ranli", leaves, [("acc", None)])
# ---- task_sizes.json
P = "/opt/flag_eval/task_sizes.json"
if not os.path.exists(P + ".bak_pre_reason_20261204"): shutil.copy(P, P + ".bak_pre_reason_20261204")
S = json.load(open(P)); S["sizes"].update(sizes); S["groups"].update(groups); json.dump(S, open(P, "w"), indent=1)
print("REASON_TASKS", {g: (len(v), sum(sizes[x] for x in v)) for g, v in groups.items()})
