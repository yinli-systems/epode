#!/usr/bin/env python3
"""task_sizes.py: number of eval docs of every leaf task we run,
so run_step_eval can split each task into shards by doc index (lm-eval `samples`). Writes /opt/flag_eval/task_sizes.json {task: n_docs}."""
import json, os
from lm_eval.tasks import TaskManager, get_task_dict
tm = TaskManager(include_path="/opt/flag_eval/lm_tasks")
want = ["gsm8k_cot", "mmlu", "cmmlu", "hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "boolq", "openbookqa", "sciq",
        "humaneval", "mbpp_lf", "mmlu_continuation"]   # 12-03 10:30Z: + MMLU cloze (no answer letters)
out, groups = {}, {}
def walk(d, top):
    for k, v in d.items():
        name = getattr(k, "group_name", None) or (k if isinstance(k, str) else str(k))
        if isinstance(v, dict):
            walk(v, top)
        else:
            n = len(list(v.eval_docs)); out[v.config.task] = n; groups.setdefault(top, []).append(v.config.task)
for t in want:
    walk(get_task_dict([t], tm), t)
json.dump(dict(sizes=out, groups=groups), open("/opt/flag_eval/task_sizes.json", "w"), indent=1)
print("TASK_SIZES", {g: (len(v), sum(out[x] for x in v)) for g, v in groups.items()})
