"""records/saga_v3k.jsonl: the older Saga chat v3 line on pod K (2026-11-23), transcribed from local README.md §3 table
(lines 56-62) and the DPO v4 lessons (lines 64-71). Only runs with a known parent are given a parent."""
import json, os
B = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = 'local:README.md:56-71'
cols = ['ifeval_ps', 'ifeval_rep', 'gsm8k', 'humaneval', 'avg8', 'mmlu', 'mmlu_pro', 'fact_correct', 'fact_wrong', 'fact_idk', 'judge3']
T = {'sft3': [53.79, 28.8, 63.23, 34.76, 70.64, 55.05, 32.51, 12.7, 87.0, 0.3, 3.25],
     'sft4': [56.38, 27.0, 65.81, 36.59, 70.66, 55.33, 33.37, 12.5, 87.3, 0.2, 3.35],
     's4m55': [52.13, 22.7, 72.55, 36.59, 70.96, 55.34, 33.08, 12.5, 87.2, 0.3, 3.29],
     'dpo4': [56.01, None, 63.53, 34.15, 70.75, 55.08, 33.64, 2.7, 43.0, 54.3, 3.28]}
rows = []
for n, v in T.items():
    sc = {k: x for k, x in zip(cols, v) if x is not None}
    r = dict(run_id=f'sagav3k:{n}', family='saga7b', line='saga_v3k', eval_suite='saga_v3k', stage='base', parent=None,
             merge_parents=None, scores=sc, data=None, hp=None, notes='', source=SRC)
    if n == 'sft3': r['notes'] = 'SFT v3 on pod K (older chat line); parent not recorded here -> reference only'
    if n == 'sft4': r['notes'] = 'SFT v4 on pod K; reference only (parent base not in this table)'
    if n == 'dpo4':
        r.update(stage='dpo', parent='sagav3k:sft4', notes='DPO v4 from SFT v4: factual pairs imbalanced (6,715 idk>wrong vs 1,408 '
                 'correct>wrong) -> model refuses: correct 12.5->2.7%, idk 54%; few multi-turn repetition pairs; beta 5; RM prefers fluent-but-wrong')
        r['data'] = dict(dpo_pref_imbalance='refusal: idk>wrong 6715 vs correct>wrong 1408', dpo_refusal_imbalance=1, judge_selected=1,
                         dom_knowledge=0.6, on_policy=1)
        r['hp'] = dict(beta=5.0, loss='dpo', steps=264)
    if n == 's4m55':
        r.update(stage='merge', parent='sagav3k:sft4', merge_parents=[['sagav3k:sft4', 0.5], ['sagav3k:dpo2_unrecorded', 0.5]],
                 notes='SFT v4 x DPO v2 50/50 soup (DPO v2 scores not in the table)')
        r['hp'] = dict(merge_weight=0.5)
    rows.append(r)
open(f'{B}/records/saga_v3k.jsonl', 'w').writelines(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
print(len(rows))
