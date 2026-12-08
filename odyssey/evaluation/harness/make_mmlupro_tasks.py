#!/usr/bin/env python3
"""make_mmlupro_tasks.py.
MMLU-Pro (12,032 test questions, up to 10 options), data = the TIGER-Lab/MMLU-Pro parquet already in /opt/hf_home/hub (no download):
  lmmlu_pro        lm-eval's leaderboard_mmlu_pro unchanged except the data source: 5-shot (first 5 validation questions), options
                   listed "A. ..", scored on the letter, acc. This is the protocol of Saga's history (v12 'mmlu_pro': s8000 11.85,
                   s14500 12.55, final x24q 32.87). Random = ~10%.
  lmmlu_pro_cloze  same questions and shots, no option list: "question\nAnswer:" and the option TEXTS are scored, acc_norm (like our
                   MMLU / CMMLU cloze) - the knowledge signal while letter answering is still at chance.
Writes /opt/flag_eval/lm_tasks/mmlupro_local/ and adds both to /opt/flag_eval/task_sizes.json (backup .bak_pre_mmlupro_20261204)."""
import glob, json, os, shutil
import pyarrow.parquet as pq
T = "/opt/omni-tide-20261102/.venv/lib/python3.12/site-packages/lm_eval/tasks/leaderboard/mmlu_pro"
O = "/opt/flag_eval/lm_tasks/mmlupro_local"; os.makedirs(O, exist_ok=True)
D = glob.glob("/opt/hf_home/hub/datasets--TIGER-Lab--MMLU-Pro/snapshots/*/data")[0]
TEST, VAL = f"{D}/test-00000-of-00001.parquet", f"{D}/validation-00000-of-00001.parquet"
shutil.copy(f"{T}/utils.py", f"{O}/utils_mmlupro.py")   # own module name: lm_tasks/reason_local also has a utils.py
y = open(f"{T}/mmlu_pro.yaml").read()
assert "dataset_path: TIGER-Lab/MMLU-Pro" in y and "task: leaderboard_mmlu_pro" in y
y = y.replace("task: leaderboard_mmlu_pro", "task: lmmlu_pro")
assert y.count("!function utils.") == 2; y = y.replace("!function utils.", "!function utils_mmlupro.")
y = y.replace(y[y.index("dataset_path:"):y.index("\n", y.index("dataset_path:"))],
              f"dataset_path: parquet\ndataset_kwargs:\n  data_files:\n    test: {TEST}\n    validation: {VAL}")
open(f"{O}/lmmlu_pro.yaml", "w").write(y)
open(f"{O}/utils_mmlupro_cloze.py", "w").write(
    'def doc_to_text(doc):\n    return f"{doc[\'question\']}\\nAnswer:"\n\n\ndef doc_to_choice(doc):\n    return list(doc["options"])\n')
open(f"{O}/lmmlu_pro_cloze.yaml", "w").write(
    f"task: lmmlu_pro_cloze\ndataset_path: parquet\ndataset_kwargs:\n  data_files:\n    test: {TEST}\n    validation: {VAL}\n"
    "test_split: test\nfewshot_split: validation\nfewshot_config:\n  sampler: first_n\noutput_type: multiple_choice\n"
    "doc_to_text: !function utils_mmlupro_cloze.doc_to_text\ndoc_to_choice: !function utils_mmlupro_cloze.doc_to_choice\ndoc_to_target: answer_index\n"
    "metric_list:\n  - metric: acc\n    aggregation: mean\n    higher_is_better: true\n  - metric: acc_norm\n    aggregation: mean\n"
    "    higher_is_better: true\nnum_fewshot: 5\nmetadata:\n  version: 0.1\n")
n = pq.read_table(TEST).num_rows
P = "/opt/flag_eval/task_sizes.json"
if not os.path.exists(P + ".bak_pre_mmlupro_20261204"): shutil.copy(P, P + ".bak_pre_mmlupro_20261204")
S = json.load(open(P)); S["sizes"].update(lmmlu_pro=n, lmmlu_pro_cloze=n); S["groups"].update(lmmlu_pro=["lmmlu_pro"], lmmlu_pro_cloze=["lmmlu_pro_cloze"])
json.dump(S, open(P, "w"), indent=1); print("MMLUPRO_TASKS test", n, "val", pq.read_table(VAL).num_rows)
