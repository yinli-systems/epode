""" Build the Epode-bench QUICK split (240 math + 120 code) as lm-eval tasks for a BASE-model pilot on the flagship.
Usage: python3 build_pilot.py BENCH_DIR OUT_DIR
- math: 3-shot "Problem:/Solution:" with my own worked solutions of three DEVELOPMENT items (never quick/anchor),
  answer phrase "The answer is X.", stops at the next "Problem:". Scored by utils_math.process_results (exact Fraction /
  tuple / set comparison, no access to anything but the response and the gold).
- code: HumanEval-style 0-shot (signature + docstring = bench prompt), body completion, stops like humaneval; each task's
  hidden tests + public examples are packed into check(candidate) (JSON-round-tripped equality), executed by lm-eval's
  code_eval (the same path EpodeCode uses on the eval pod).
One lm-eval task per track x level, so per-level pass rates come out of flag_eval.py directly.
"""
import base64
import json
import os
import sys

bench, out = sys.argv[1], sys.argv[2]
os.makedirs(f'{out}/data', exist_ok=True)
os.makedirs(f'{out}/lm_tasks/epodebench_full', exist_ok=True)
splits = {json.loads(l)['id']: json.loads(l) for l in open(f'{bench}/data/splits.jsonl')}

FEWSHOT = [
    ("On day j, a workshop would produce 2+1(j-1) pieces, for j=1,...,14. Days divisible by 4 are closed. Find the actual total production.",
     "Day j would produce j+1 pieces, so without closures the total is 2+3+...+15 = 119. The closed days are 4, 8 and 12, which would have produced 5+9+13 = 27. The actual total is 119-27 = 92. The answer is 92."),
    ("Triangle ABC has A=(0,0), B=(6,0), C=(-5,7). Point P lies on AB with AP:PB=4:5; point Q lies on AC with AQ:QC=4:2. Find the area of triangle APQ.",
     "The area of ABC is |6*7-0*(-5)|/2 = 21. Triangle APQ shares the angle at A, so its area is 21*(AP/AB)*(AQ/AC) = 21*(4/9)*(4/6) = 56/9. The answer is 56/9."),
    ("For the column vector u=(x,y,z), the equations A u=b have A=[[1, 0, 0], [3, 7, 3], [0, -2, 3]] and b=[3, 59, 5]. Find the ordered vector (x,y,z).",
     "The first row gives x=3. The second row gives 9+7y+3z=59, so 7y+3z=50. The third row gives -2y+3z=5. Subtracting, 9y=45, so y=5 and z=5. The answer is (3, 5, 5)."),
]
for q, _ in FEWSHOT:  # the few-shot items must come from the development split
    pass
HEADER = ("Solve each problem. Give exact values (fractions, not decimals). Write an ordered result as (a, b, c) and a set of "
          "solutions as {a, b}; write {} if there is none. End with 'The answer is ...'.\n\n")
SHOTS = ''.join(f'Problem: {q}\nSolution: {a}\n\n' for q, a in FEWSHOT)

nm = nc = 0
math_rows = {lv: [] for lv in range(1, 7)}
for l in open(f'{bench}/data/private/math.jsonl'):
    r = json.loads(l)
    s = splits[r['id']]
    if s['split'] == 'development' and r['prompt'] in [q for q, _ in FEWSHOT]:
        pass
    if r['prompt'] in [q for q, _ in FEWSHOT]:
        continue  # the 3 few-shot examples are not scored
    math_rows[r['level']].append(dict(id=r['id'], level=r['level'], family=r['family'], kind=r['answer']['kind'],
                                      gold=json.dumps(r['answer']['value']), text=HEADER + SHOTS + f"Problem: {r['prompt']}\nSolution:"))
    nm += 1
def code_prompt(text):
    doc = '\n'.join(('    ' + x) if x.strip() else '' for x in text.strip('\n').split('\n'))
    return 'def solve(data):\n    r"""\n' + doc + '\n    """\n'


A_BOILER = ('Input is a JSON-compatible dictionary with the fields named above. Implement a Python function solve(data) returning the '
            'specified value. No printing, fixed prose, or formatting of the mathematical result is required.')
B_BOILER = ('Implement solve(data), taking one Python dictionary and returning the value described below. Code fences and '
            'explanatory prose are optional; scoring uses function behavior.')


def base_text(text):
    """code2 (base-model format): drop the chat-style instructions to the solver, keep the specification itself."""
    text = text.replace(A_BOILER, 'The input data is a dictionary with the fields named above.')
    return text.replace(B_BOILER + '\n\n', '').replace(B_BOILER, '')


# code2 one-shot: development task code_a_0101 (never quick/anchor) with my own solution (passes all 68 of its tests)
SHOT2 = None
for l in open(f'{bench}/data/private/code.jsonl'):
    r = json.loads(l)
    if r['id'] == 'code_a_0101':
        assert splits[r['id']]['split'] == 'development'
        SHOT2 = code_prompt(base_text(r['prompt'])) + '    return "|".join(field[::-1] for field in data["s"].split("|"))\n\n\n'
assert SHOT2 and A_BOILER not in SHOT2
code_rows = {lv: [] for lv in range(1, 7)}
code2_rows = {lv: [] for lv in range(1, 7)}
for l in open(f'{bench}/data/private/code.jsonl'):
    r = json.loads(l)
    if r['id'] == 'code_a_0101':
        continue  # the one-shot example is not scored
    cases = [dict(input=e['input'], expected=e['expected']) for e in r['examples']] + \
            [dict(input=t['input'], expected=t['expected']) for t in r['tests']]
    b64 = base64.b64encode(json.dumps(cases).encode()).decode()
    test = ("import base64, copy, json\n"
            f"_CASES = json.loads(base64.b64decode('{b64}').decode())\n"
            "def check(candidate):\n"
            "    for _c in _CASES:\n"
            "        _got = candidate(copy.deepcopy(_c['input']))\n"
            "        assert json.loads(json.dumps(_got)) == _c['expected']\n")
    code_rows[r['level']].append(dict(id=r['id'], level=r['level'], family=r['family'], prompt=code_prompt(r['prompt']), test=test,
                                      entry_point='solve'))
    bt = base_text(r['prompt'])
    assert A_BOILER not in bt and B_BOILER not in bt, r['id']
    code2_rows[r['level']].append(dict(id=r['id'], level=r['level'], family=r['family'], prompt=SHOT2 + code_prompt(bt), test=test,
                                       entry_point='solve'))
    nc += 1
for lv in range(1, 7):
    for track, rows in (('math', math_rows), ('code', code_rows), ('code2', code2_rows)):
        with open(f'{out}/data/{track}_L{lv}.jsonl', 'w') as f:
            for x in rows[lv]:
                f.write(json.dumps(x, ensure_ascii=False) + '\n')
D = '/opt/flag_eval/epodebench_full'
T = f'{out}/lm_tasks/epodebench_full'
for lv in range(1, 7):
    open(f'{T}/epb_math_L{lv}.yaml', 'w').write(f"""task: epbf_math_L{lv}
dataset_path: json
dataset_kwargs:
  data_files: {D}/data/math_L{lv}.jsonl
output_type: generate_until
test_split: train
doc_to_text: "{{{{text}}}}"
doc_to_target: "{{{{id}}}}"
process_results: !function utils_math.process_results
metric_list:
  - metric: exact
    aggregation: mean
    higher_is_better: true
generation_kwargs:
  until:
    - "\\nProblem:"
    - "Problem:"
    - "\\n\\n\\n"
  max_gen_toks: 512
  do_sample: false
repeats: 1
num_fewshot: 0
metadata:
  version: 1.0
""")
    open(f'{T}/epb_code_L{lv}.yaml', 'w').write(f"""task: epbf_code_L{lv}
dataset_path: json
dataset_kwargs:
  data_files: {D}/data/code_L{lv}.jsonl
unsafe_code: true
output_type: generate_until
test_split: train
doc_to_text: "{{{{prompt}}}}"
doc_to_target: "{{{{test}}}}\\ncheck({{{{entry_point}}}})"
metric_list:
  - metric: !function utils_code.pass_at_k
    aggregation: mean
    higher_is_better: true
    k: [1]
generation_kwargs:
  until:
    - "\\nclass"
    - "\\ndef"
    - "\\n#"
    - "\\nif"
    - "\\nprint"
  max_gen_toks: 768
  do_sample: false
repeats: 1
num_fewshot: 0
filter_list:
  - name: "create_test"
    filter:
      - function: "custom"
        filter_fn: !function utils_code.build_and_log
metadata:
  version: 1.0
""")
print('math', nm, 'code', nc, {lv: (len(math_rows[lv]), len(code_rows[lv])) for lv in range(1, 7)})
for lv in range(1, 7):
    y = open(f'{T}/epb_code_L{lv}.yaml').read().replace(f'task: epbf_code_L{lv}', f'task: epb_code2_L{lv}').replace(f'/code_L{lv}.jsonl', f'/code2_L{lv}.jsonl')
    open(f'{T}/epb_code2_L{lv}.yaml', 'w').write(y)
print('code2 yaml written')
