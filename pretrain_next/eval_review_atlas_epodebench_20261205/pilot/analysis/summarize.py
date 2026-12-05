"""Summarize pilot generations: code partial-credit file + math log. Usage: python3 summarize.py TAG (run in pilot dir)"""
import collections, json, sys, os
tag = sys.argv[1]
cp = f'results/code_partial_{tag}.jsonl'
if os.path.exists(cp):
    rows = [json.loads(l) for l in open(cp)]
    by = collections.defaultdict(list)
    for r in rows: by[r['level']].append(r)
    for lv in sorted(by):
        rs = by[lv]; ran = [r for r in rs if 'total' in r]
        print(f"code L{lv}: n={len(rs)} all_pass={sum(1 for r in ran if r['passed'] == r['total'])} "
              f"any_test_pass={sum(1 for r in ran if r['passed'] > 0)} mean_test_frac={sum(r['passed'] / r['total'] for r in ran) / len(rs):.3f} "
              f"no_compile={sum(1 for r in rs if r.get('compile') is False)} def_error={sum(1 for r in rs if 'def_error' in r)} "
              f"timeout={sum(1 for r in rs if r.get('timeout'))}")
    print('code error kinds', collections.Counter(k for r in rows for k in (r.get('errors') or {})).most_common(6))
rows = [json.loads(l) for l in open(f'results/gen_{tag}.jsonl')]
rows = [r for r in rows if 'kind' in r]
by = collections.defaultdict(list)
for r in rows: by[r['level']].append(r)
for lv in sorted(by):
    rs = by[lv]
    print(f"math L{lv}: n={len(rs)} correct={sum(r['correct'] for r in rs)} no_answer_phrase={sum(1 for r in rs if r['extracted'] is None)} "
          f"runaway(>1500 chars)={sum(1 for r in rs if len(r['resp']) > 1500)}")
print('math correct ids', [r['id'] for r in rows if r['correct']])
