"""Build the math half of the reference-answer BPB set (ref_bpb v1) from Epode Capability Bench v1, ANCHOR split (1,200 items).
Usage: python3 build_refbpb_math.py BENCH_DIR OUT.jsonl
Context = the pilot's 3-shot "Problem:/Solution:" prompt (3 DEVELOPMENT items with my own worked solutions). Two targets per item:
  math_answer   " The answer is <gold>."  (direct answer, gold formatted as in the few-shot instructions)
  math_solution " <bench reference solution>"  (natural-language worked reasoning ending in the result)
"""
import json, sys
bench, out = sys.argv[1], sys.argv[2]
splits = {json.loads(l)['id']: json.loads(l) for l in open(f'{bench}/data/splits.jsonl')}
FEWSHOT = [
    ("On day j, a workshop would produce 2+1(j-1) pieces, for j=1,...,14. Days divisible by 4 are closed. Find the actual total production.",
     "Day j would produce j+1 pieces, so without closures the total is 2+3+...+15 = 119. The closed days are 4, 8 and 12, which would have produced 5+9+13 = 27. The actual total is 119-27 = 92. The answer is 92."),
    ("Triangle ABC has A=(0,0), B=(6,0), C=(-5,7). Point P lies on AB with AP:PB=4:5; point Q lies on AC with AQ:QC=4:2. Find the area of triangle APQ.",
     "The area of ABC is |6*7-0*(-5)|/2 = 21. Triangle APQ shares the angle at A, so its area is 21*(AP/AB)*(AQ/AC) = 21*(4/9)*(4/6) = 56/9. The answer is 56/9."),
    ("For the column vector u=(x,y,z), the equations A u=b have A=[[1, 0, 0], [3, 7, 3], [0, -2, 3]] and b=[3, 59, 5]. Find the ordered vector (x,y,z).",
     "The first row gives x=3. The second row gives 9+7y+3z=59, so 7y+3z=50. The third row gives -2y+3z=5. Subtracting, 9y=45, so y=5 and z=5. The answer is (3, 5, 5)."),
]
HEADER = ("Solve each problem. Give exact values (fractions, not decimals). Write an ordered result as (a, b, c) and a set of "
          "solutions as {a, b}; write {} if there is none. End with 'The answer is ...'.\n\n")
SHOTS = ''.join(f'Problem: {q}\nSolution: {a}\n\n' for q, a in FEWSHOT)


def fmt(ans):
    k, v = ans['kind'], ans['value']
    if k == 'ordered_list':
        return '(' + ', '.join(v) + ')'
    if k == 'unordered_set':
        return '{' + ', '.join(v) + '}'
    return v


n = 0
with open(out, 'w') as f:
    for l in open(f'{bench}/data/private/math.jsonl'):
        r = json.loads(l)
        if splits[r['id']]['split'] != 'anchor':
            continue
        assert r['prompt'] not in [q for q, _ in FEWSHOT]
        ctx = HEADER + SHOTS + f"Problem: {r['prompt']}\nSolution:"
        base = dict(id=r['id'], level=r['level'], family=r['family'], ctx=ctx)
        f.write(json.dumps(dict(base, set='math_answer', tgt=f" The answer is {fmt(r['answer'])}."), ensure_ascii=False) + '\n')
        f.write(json.dumps(dict(base, set='math_solution', tgt=' ' + r['solution'].strip()), ensure_ascii=False) + '\n')
        n += 1
print('math items', n, 'rows', 2 * n)
