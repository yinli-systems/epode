"""Summary rows of the release-folder scores (score_rel.sh outputs, lm-eval --model hf) with the metric choices of the
7B suite (eval41_score.sh / summarize_small.py): avg8 = acc_norm (WinoGrande, BoolQ acc), MMLU / MMLU-Pro acc,
GSM8K exact_match strict-match, HumanEval(+) pass@1 create_test, MBPP(+) pass_at_1.
Runs named *_nb were scored without a BOS token (the convention of every table); the others with BOS (key <model>_bos).
usage: collect_rel.py EVAL_DIR OUT.json"""
import glob, json, os, sys

o, dst = sys.argv[1:3]
A8 = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'winogrande', 'boolq', 'openbookqa', 'sciq']
KEYS = {'mmlu': ('mmlu_5shot', ['acc,none']), 'leaderboard_mmlu_pro': ('mmlu_pro_5shot', ['acc,none']),
        'gsm8k_cot': ('gsm8k_8shot_cot', ['exact_match,strict-match']), 'humaneval': ('humaneval', ['pass@1,create_test']),
        'humaneval_plus': ('humaneval_plus', ['pass@1,create_test']), 'mbpp': ('mbpp', ['pass_at_1,none', 'pass@1,none']),
        'mbpp_plus': ('mbpp_plus', ['pass_at_1,none', 'pass@1,none'])}
rows = {}
for d in sorted(glob.glob(f'{o}/*/DONE')):
    run = os.path.basename(os.path.dirname(d)); model = run.split('_')[0] + ('' if run.endswith('_nb') else '_bos')
    fs = sorted(glob.glob(f'{os.path.dirname(d)}/**/results_*.json', recursive=True))
    if not fs:
        continue                                  # skipped run (marker only)
    f = fs[-1]
    r = json.load(open(f))['results']; row = rows.setdefault(model, {})
    for t in A8:
        if t in r:
            row[t] = round(100 * (r[t]['acc,none'] if t in ('winogrande', 'boolq') else r[t].get('acc_norm,none', r[t]['acc,none'])), 2)
    for t, (name, ks) in KEYS.items():
        for k in ks:
            if t in r and k in r[t]:
                row[name] = round(100 * r[t][k], 2); break
for row in rows.values():
    if all(t in row for t in A8):
        row['avg8'] = round(sum(row[t] for t in A8) / 8, 2)
json.dump(rows, open(dst, 'w'), indent=1); print(json.dumps(rows, indent=1))
