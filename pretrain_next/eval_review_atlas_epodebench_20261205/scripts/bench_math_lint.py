"""Lint the Epode bench math prompts for rendering artifacts and degenerate instances.
Usage: python3 -I bench_math_lint.py PRIVATE_MATH.jsonl OUT.json
"""
import collections
import json
import re
import sys

priv = [json.loads(l) for l in open(sys.argv[1])]
R = collections.defaultdict(list)
for r in priv:
    p = r['prompt']
    fam = r['family']
    if '**' in p:
        R['python_power_syntax_**'].append(r['id'])
    if re.search(r'(?<![A-Za-z_])1[A-Za-z]_?\d', p) or re.search(r'\+1X_', p):
        R['coefficient_1_rendered_eg_1X_3'].append(r['id'])
    if re.search(r'\b1 (ones|zeros|items|packets|letters|steps|edges|descents|times|days)\b', p):
        R['singular_plural_1_ones'].append(r['id'])
    m = re.search(r'\b([a-z])\(t\)\s*=\s*([^;,.]*)', p)
    if m and re.search(r'\bx\b|x\*\*|\*x', m.group(2)):
        R['function_of_t_written_in_x'].append(r['id'])
    if re.search(r'\*[a-zA-Z(]', p) or re.search(r'\d\*\d', p):
        R['python_multiplication_star'].append(r['id'])
    a = r['answer']
    v = a['value']
    if a['kind'] == 'integer' and v in ('0', '1'):
        R[f'answer_is_{v}'].append(r['id'])
    if a['kind'] == 'rational' and v in ('0', '1'):
        R[f'answer_is_{v}'].append(r['id'])
    if isinstance(v, str) and len(v) > 20:
        R['answer_longer_than_20_chars'].append(r['id'])
fam_ans = collections.defaultdict(collections.Counter)
for r in priv:
    fam_ans[r['family']][json.dumps(r['answer']['value'])] += 1
dup_fams = {f: c.most_common(2) for f, c in fam_ans.items() if c.most_common(1)[0][1] >= 4}
out = {k: dict(n=len(v), families=dict(collections.Counter(next(x['family'] for x in priv if x['id'] == i) for i in v)), examples=v[:6]) for k, v in R.items()}
out['families_with_same_answer_ge4_of_20'] = dup_fams
json.dump(out, open(sys.argv[2], 'w'), indent=1)
for k, v in out.items():
    if k != 'families_with_same_answer_ge4_of_20':
        print(k, v['n'], v['families'], v['examples'][:4])
print('families where one answer value appears >=4 times out of 20:', len(dup_fams), list(dup_fams.items())[:12])
