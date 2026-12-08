#!/usr/bin/env python3
"""Test items of benchmarks reported for Saga v2 that /opt/evals17/decon does not hold yet (2026-11-23): COPA, BBH, LogiQA,
MathQA, RACE (lm-eval's race = EleutherAI/race 'high'). One item per line (question / passage + options, whitespace collapsed), the format
decon_scan18.py indexes. Same HF datasets and splits that lm-eval scores.
usage: make_decon_extra.py OUT_DIR"""
import os, re, sys
from datasets import load_dataset
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
clean = lambda s: re.sub(r'\s+', ' ', str(s)).strip()


def dump(name, rows):
    rows = [clean(r) for r in rows if clean(r)]
    open(f'{out}/{name}.txt', 'w').write('\n'.join(rows) + '\n'); print('DECON_EXTRA', name, len(rows), flush=True)


c = []
for sp in ('validation', 'test'):
    for r in load_dataset('aps/super_glue', 'copa', split=sp, trust_remote_code=True):
        c.append(f"{r['premise']} {r['choice1']} {r['choice2']}")
dump('copa', c)
B = ['boolean_expressions', 'causal_judgement', 'date_understanding', 'disambiguation_qa', 'dyck_languages', 'formal_fallacies',
     'geometric_shapes', 'hyperbaton', 'logical_deduction_five_objects', 'logical_deduction_seven_objects',
     'logical_deduction_three_objects', 'movie_recommendation', 'multistep_arithmetic_two', 'navigate', 'object_counting',
     'penguins_in_a_table', 'reasoning_about_colored_objects', 'ruin_names', 'salient_translation_error_detection', 'snarks',
     'sports_understanding', 'temporal_sequences', 'tracking_shuffled_objects_five_objects',
     'tracking_shuffled_objects_seven_objects', 'tracking_shuffled_objects_three_objects', 'web_of_lies', 'word_sorting']
dump('bbh', [r['input'] for t in B for r in load_dataset('SaylorTwift/bbh', t, split='test')])
dump('logiqa', [f"{r['context']} {r['question']} {' '.join(r['options'])}" for sp in ('validation', 'test')
                for r in load_dataset('EleutherAI/logiqa', split=sp, trust_remote_code=True)])
dump('mathqa', [f"{r['Problem']} {r['options']}" for sp in ('validation', 'test') for r in load_dataset('regisss/math_qa', split=sp)])
race = []
for cfg in ('high',):
    for r in load_dataset('EleutherAI/race', cfg, split='test'):
        race.append(r['article'])
        race.append(str(r.get('problems', '')))
dump('race', list(dict.fromkeys(race)))
