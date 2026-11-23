#!/usr/bin/env python3
"""Generate pt_grpo.py from ace_grpo.py: adds rewards from really running code, and the selected math problems."""
import sys
s = open(sys.argv[1]).read()
R = [
("import ace_sample as S\n", """import ace_sample as S
import multiprocessing as mp, sys as _sys
_sys.path.insert(0, '/opt/keyframe-v12-20261106'); _sys.path.insert(0, '/opt/omni-tide-20261102/specialist_smoke_20261106')
import pt_exec
from verified_mkc import same_math_answer, CODE_FENCE
PT = '/opt/keyframe-v12-20261106/pt'
"""),
("W={k:float(v) for k,v in (z.split('=') for z in a.mix.split(','))}", """def _rows(name, n):
    out = []
    with open(f'{PT}/{name}.jsonl') as f:
        for l in f:
            out.append(json.loads(l))
    random.Random(9).shuffle(out)
    return out[:n]
_seen = set()
POOL['pmath'] = []
for _r in _rows('math', 200000):
    _k = ' '.join(_r['prompt'].lower().split())
    if _k not in _seen and _r.get('final_answer') not in (None, ''):
        _seen.add(_k); POOL['pmath'].append(dict(p=_r['prompt'].strip() + '\\nPut the final answer in \\\\boxed{}.', g=str(_r['final_answer']), k='pmath'))
POOL['code'] = [dict(p=_r['prompt'].strip(), tests=_r['tests'], k='code') for _r in _rows('coder', 60000) if _r.get('tests')]
EXEC = mp.get_context('fork').Pool(16)   # created before CUDA starts, so fork is safe
def code_of(t):
    b = CODE_FENCE.findall(t)
    return b[-1] if b else ''
W={k:float(v) for k,v in (z.split('=') for z in a.mix.split(','))}"""),
("    elif x['k']=='math': r=float(K.math_norm(K.last_boxed(f) or '')==K.math_norm(x['g']))\n", """    elif x['k']=='math': r=float(K.math_norm(K.last_boxed(f) or '')==K.math_norm(x['g']))
    elif x['k']=='pmath': r=float('\\\\boxed' in f and same_math_answer(f,x['g']))
    elif x['k']=='code': r=float(CODE_PASS.get(t,False))
"""),
("    for i,x in enumerate(X):\n        rs=[]\n", """    CODE_PASS={}
    _jobs=[o[i*a.G+j] for i,x in enumerate(X) if x['k']=='code' for j in range(a.G)]
    _xs=[x for x in X if x['k']=='code' for _ in range(a.G)]
    if _jobs:
        _lines=[json.dumps(dict(uid=str(n),code=code_of(t),tests=x['tests'])) for n,(t,x) in enumerate(zip(_jobs,_xs))]
        for (_u,_s),t in zip(EXEC.map(pt_exec.run,_lines),_jobs): CODE_PASS[t]=_s=='pass'
    for i,x in enumerate(X):
        rs=[]
"""),
]
for old, new in R:
    if s.count(old) < 1:
        raise SystemExit('NOT FOUND: ' + old[:70])
    s = s.replace(old, new, 1)
open(sys.argv[2], 'w').write(s)
print('ok')
