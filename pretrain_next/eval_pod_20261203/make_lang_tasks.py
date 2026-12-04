#!/usr/bin/env python3
"""make_lang_tasks.py.
Pure language-ability tests, lm-eval 0.4.13's own configs with the data source swapped to local files (no download):
  lblimp     BLiMP, 67 English grammar phenomena x 1,000 minimal pairs, 0-shot: acc = P(grammatical sentence) > P(ungrammatical one);
             data = the nyu-mll/blimp parquet already in /opt/hf_home/hub on the eval pod
  llambada   LAMBADA (OpenAI version, 5,153 passages): predict the last word from a long context; acc (greedy last word exact) and perplexity;
             data = /opt/flag_eval/raw_evals/lambada (12-01 evalsuite backup copy)
Writes /opt/flag_eval/lm_tasks/lang_local/ and adds the groups to /opt/flag_eval/task_sizes.json (backup .bak_pre_lang_20261204)."""
import glob, json, os, re, shutil
import pyarrow.parquet as pq
T = "/opt/omni-tide-20261102/.venv/lib/python3.12/site-packages/lm_eval/tasks"; O = "/opt/flag_eval/lm_tasks/lang_local"; os.makedirs(O, exist_ok=True)
BL = glob.glob("/opt/hf_home/hub/datasets--nyu-mll--blimp/snapshots/*")[0]
LA = "/opt/flag_eval/raw_evals/lambada/refs_convert_parquet/en/test/0000.parquet"
sizes, groups = {}, {}
t = open(f"{T}/blimp/_template_yaml").read(); assert "dataset_path: nyu-mll/blimp" in t and "validation_split: train" in t
open(f"{O}/_lblimp_template_yaml", "w").write(t.replace("dataset_path: nyu-mll/blimp", "dataset_path: parquet"))
leaves = []
for p in sorted(glob.glob(f"{T}/blimp/*.yaml")):
    if os.path.basename(p).startswith("_"): continue
    y = open(p).read(); name = re.search(r"(?m)^dataset_name: ['\"]?([^'\"\s]+)['\"]?\s*$", y).group(1)
    data = f"{BL}/{name}/train-00000-of-00001.parquet"; assert os.path.exists(data), data
    y, n1 = re.subn(r"(?m)^dataset_name: .*\n", f"dataset_name: null\ndataset_kwargs:\n  data_files:\n    train: {data}\n", y)
    y, n2 = re.subn(r"(?m)^include: .*$", "include: _lblimp_template_yaml", y)
    y, n3 = re.subn(r"(?m)^task: .*$", f"task: lblimp_{name}", y); assert n1 == n2 == n3 == 1, p
    open(f"{O}/lblimp_{name}.yaml", "w").write(y); leaves.append(f"lblimp_{name}"); sizes[f"lblimp_{name}"] = pq.read_table(data).num_rows
open(f"{O}/lblimp.yaml", "w").write("group: lblimp\ntask:\n" + "".join(f"  - {x}\n" for x in leaves) +
                                    "aggregate_metric_list:\n  - metric: acc\n    aggregation: mean\n    weight_by_size: false\nmetadata:\n  version: 1.0\n")
groups["lblimp"] = leaves
y = open(f"{T}/lambada/lambada_openai.yaml").read()
assert "dataset_path: EleutherAI/lambada_openai" in y and "dataset_name: default" in y
y = y.replace("task: lambada_openai", "task: llambada").replace("dataset_path: EleutherAI/lambada_openai", "dataset_path: parquet")
y = y.replace("dataset_name: default", f"dataset_name: null\ndataset_kwargs:\n  data_files:\n    test: {LA}")
y = re.sub(r"(?m)^tag:\n(  - .*\n)+", "", y)
open(f"{O}/llambada.yaml", "w").write(y); groups["llambada"] = ["llambada"]; sizes["llambada"] = pq.read_table(LA).num_rows
P = "/opt/flag_eval/task_sizes.json"
if not os.path.exists(P + ".bak_pre_lang_20261204"): shutil.copy(P, P + ".bak_pre_lang_20261204")
S = json.load(open(P)); S["sizes"].update(sizes); S["groups"].update(groups); json.dump(S, open(P, "w"), indent=1)
print("LANG_TASKS", {g: (len(v), sum(sizes[x] for x in v)) for g, v in groups.items()})
