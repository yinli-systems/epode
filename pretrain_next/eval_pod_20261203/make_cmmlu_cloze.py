#!/usr/bin/env python3
"""make_cmmlu_cloze.py OUT_DIR.
lm-eval ships CMMLU only in letter format ("A. .. D. ..\n答案：" scored on the letters A-D), which sits at chance (25.0) for our early
checkpoints, like letter-format MMLU did, while MMLU cloze (mmlu_continuation: "Question: ..\nAnswer:" scored on the answer TEXT) already
moves. This writes the same cloze form for CMMLU: 67 tasks cmmlu_cloze_<subject> + group cmmlu_cloze (doc-weighted), same dataset/splits
(test, few-shot = first n of dev), prompt "问题：{Question}\n答案：", choices = the four option texts, metrics acc / acc_norm (byte-length normalised).
Generated from the installed lm_eval cmmlu yamls so the subject list and descriptions match exactly."""
import glob, os, sys, yaml, lm_eval
src = os.path.join(os.path.dirname(lm_eval.__file__), 'tasks', 'cmmlu'); out = sys.argv[1]; os.makedirs(out, exist_ok=True)
open(f'{out}/_cmmlu_cloze_template_yaml', 'w').write('''dataset_path: haonan-li/cmmlu
test_split: test
fewshot_split: dev
fewshot_config:
  sampler: first_n
output_type: multiple_choice
doc_to_text: "问题：{{Question.strip()}}\\n答案："
doc_to_choice: "{{[A, B, C, D]}}"
doc_to_target: "{{['A', 'B', 'C', 'D'].index(Answer)}}"
metric_list:
  - metric: acc
    aggregation: mean
    higher_is_better: true
  - metric: acc_norm
    aggregation: mean
    higher_is_better: true
metadata:
  version: 1.0
''')
tasks = []
for p in sorted(glob.glob(f'{src}/cmmlu_*.yaml')):
    y = yaml.safe_load(open(p)); name = y['task'].replace('cmmlu_', 'cmmlu_cloze_', 1)
    desc = y.get('description', '').replace('单项选择题，请直接给出正确答案的选项。', '问题（附答案）。')
    yaml.safe_dump({'dataset_name': y['dataset_name'], 'description': desc, 'include': '_cmmlu_cloze_template_yaml', 'task': name},
                   open(f'{out}/{name}.yaml', 'w'), allow_unicode=True, sort_keys=False)
    tasks.append(name)
yaml.safe_dump({'group': 'cmmlu_cloze', 'task': tasks, 'aggregate_metric_list': [{'metric': 'acc', 'weight_by_size': True}, {'metric': 'acc_norm', 'weight_by_size': True}],
                'metadata': {'version': 1.0}}, open(f'{out}/_cmmlu_cloze.yaml', 'w'), allow_unicode=True, sort_keys=False)
print('wrote', len(tasks), 'tasks to', out)
