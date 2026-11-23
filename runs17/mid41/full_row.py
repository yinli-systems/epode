#!/usr/bin/env python3
"""One summary row for score_full22.sh: fast_mc.py mc.json + fulleval7b.py gen{A,B,C}/summary.json (+ the model's lm-eval
gen row in /opt/ev41/res_<name>/gen when genA skipped GSM8K / HumanEval).  usage: full_row.py <dir> <name>"""
import json, os, sys
d, n = sys.argv[1:3]
row = {'name': n}
A8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
p = f'{d}/mc.json'
if os.path.exists(p):
    m = json.load(open(p))
    for t in A8 + ['copa', 'truthfulqa_mc2', 'social_iqa', 'commonsense_qa']:
        if t in m:
            row[t] = m[t].get('acc_norm', m[t]['acc']) if t in ('hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'openbookqa', 'sciq') else m[t]['acc']
    if 'avg8' in m: row['avg8'] = m['avg8']
    for t, k in (('mmlu', 'mmlu_5shot'), ('leaderboard_mmlu_pro', 'mmlu_pro_5shot')):
        if t in m: row[k] = m[t]['acc']
    row['mc_seconds'] = m.get('seconds')
r = {}
for k in ('genA', 'genB', 'genC'):
    p = f'{d}/{k}/summary.json'
    if os.path.exists(p):
        [r.update(v) for v in json.load(open(p)).values()]
p = f'/opt/ev41/res_{n}/gen/summary.json'
if os.path.exists(p):
    for v in json.load(open(p)).values():
        for t, x in v.items():
            r.setdefault(t, x)
PREF = {'gsm8k_cot': ('exact_match,strict-match', 'gsm8k_8shot_cot'), 'humaneval': ('pass@1,create_test', 'humaneval'),
        'humaneval_plus': ('pass@1,create_test', 'humaneval_plus'), 'mbpp': ('pass_at_1,none', 'mbpp_3shot'),
        'mbpp_plus': ('pass_at_1,none', 'mbpp_plus_3shot_basetests'), 'gsm_symbolic': ('exact_match,strict-match', 'gsm_symbolic_5shot'),
        'minerva_math': ('exact_match,none', 'math_4shot'), 'bbh_cot_fewshot': ('exact_match,get-answer', 'bbh_3shot_cot')}
for t, (k, name) in PREF.items():
    if t in r:
        v = r[t].get(k)
        if v is None:                                   # metric/filter name differs: take the first numeric non-stderr value
            v = next((x for kk, x in r[t].items() if isinstance(x, (int, float)) and 'stderr' not in kk and kk != 'sample_len'), None)
            name += '_' + next((kk for kk, x in r[t].items() if x == v), '?').replace(',', '_')
        if v is not None:
            row[name] = round(100 * v, 2)
p = f'{d}/served.jsonl'                                 # served generation (serve_gen22.sh): our serving engine
SV = {('minerva_math', 'exact_match,none'): 'math_4shot', ('minerva_math', 'math_verify,none'): 'math_4shot_verify',
      ('gsm_symbolic', 'exact_match,strict-match'): 'gsm_symbolic_5shot', ('gsm_symbolic', 'exact_match,flexible-extract'): 'gsm_symbolic_5shot_flex',
      ('bbh_cot_fewshot', 'exact_match,get-answer'): 'bbh_3shot_cot', ('gsm8k_cot', 'exact_match,strict-match'): 'served_gsm8k_8shot_cot'}
if os.path.exists(p):
    for l in open(p):
        e = json.loads(l)
        if (e.get('task'), e.get('metric')) in SV:
            row[SV[(e['task'], e['metric'])]] = e['value']
print(json.dumps(row))
