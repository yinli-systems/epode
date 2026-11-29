#!/usr/bin/env python3
"""Per-metric table of fast_mc (avg8 + MMLU) and fulleval (GSM8K CoT 8-shot, HumanEval) results vs the re-measured x24q.
avg8 = mean of acc_norm (hellaswag, arc_c, arc_e, piqa, openbookqa, sciq) and acc (winogrande, boolq), as in
/opt/saga_loop/eval/base_x24q_ref/summary.json (70.89 = 567.14 / 8).
usage: compare_evals.py RESULTS_DIR name1 name2 ... (first name = reference)  -> markdown on stdout, JSON in RESULTS_DIR/compare.json"""
import glob, json, os, sys

D, names = sys.argv[1], sys.argv[2:]
NORM = ['hellaswag', 'arc_challenge', 'arc_easy', 'piqa', 'openbookqa', 'sciq']
ACC = ['winogrande', 'boolq']


def load(n):
    r = {}
    f = f'{D}/fastmc_{n}.json'
    if os.path.exists(f):
        j = json.load(open(f))
        for t in NORM:
            r[t] = j[t]['acc_norm']
        for t in ACC:
            r[t] = j[t]['acc']
        r['avg8'] = round(sum(r[t] for t in NORM + ACC) / 8, 2)
        r['mmlu'] = j['mmlu']['acc']
    for f in glob.glob(f'{D}/gen_{n}/*.json'):
        if f.endswith('summary.json'):
            continue
        j = json.load(open(f))
        for t, m in j['results'].items():
            if t.startswith('gsm8k'):
                r['gsm8k_cot'] = round(100 * m.get('exact_match,strict-match', m.get('exact_match,flexible-extract', float('nan'))), 2)
                r['gsm8k_flex'] = round(100 * m.get('exact_match,flexible-extract', float('nan')), 2)
            if t.startswith('humaneval'):
                r[t] = round(100 * m.get('pass@1,create_test', next(v for k, v in m.items() if k.startswith('pass@1'))), 2)
    return r


rows = {n: load(n) for n in names}
keys = ['avg8', 'mmlu', 'gsm8k_cot', 'gsm8k_flex', 'humaneval'] + NORM + ACC
ref = rows[names[0]]
print('| metric | ' + ' | '.join(names) + ' |'); print('|---' * (len(names) + 1) + '|')
for k in keys:
    if not any(k in r for r in rows.values()):
        continue
    cells = []
    for n in names:
        v = rows[n].get(k)
        if v is None:
            cells.append('—')
        elif n == names[0] or k not in ref:
            cells.append(f'{v:.2f}')
        else:
            cells.append(f'{v:.2f} ({v - ref[k]:+.2f})')
    print(f'| {k} | ' + ' | '.join(cells) + ' |')
json.dump(rows, open(f'{D}/compare.json', 'w'), indent=1)
